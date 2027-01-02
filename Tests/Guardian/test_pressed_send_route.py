# Tests/Guardian/test_pressed_send_route.py
"""TASK-51749: a pressed Console send passes the Guardian check (ADR-204 contract 4).

Enter and the Send button first try ``wiring.receive_console_visible_intent``.
That route hands the turn to the runtime itself, so ``prompt_queue.dispatch``,
the only place that runs the check, never saw a typed message: since PR 3023 a
``block`` or ``redact`` rule did nothing. The other Guardian tests call
``dispatch`` directly and stayed green. These press the real controls of a
mounted Console and read what the model was given.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.widgets import Button

from Tests.UI.test_console_send_acknowledgement import (
    DRAFT,
    build,
    eager_tasks,
    press,
    ready_console,
    until,
)
from Tests.UI.test_console_send_admission_off_pump import _record_notices
from tldw_chatbook import config
from tldw_chatbook.Chat import console_configuration_preparation as prep
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Event_Handlers.Chat_Events import chat_rag_events
from tldw_chatbook.Guardian.check_pipeline import GuardianChecker
from tldw_chatbook.RAG_Search.scope_evidence import LocalRagContextResult
from tldw_chatbook.UI.Console_Modules import wiring

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@contextlib.asynccontextmanager
async def _console(monkeypatch, tmp_path, action: str | None):
    """A ready Console holding ``DRAFT``, with one matching rule for ``action``.

    ``None`` leaves Guardian off. The switch is the profile's own setting and
    the store the one the app opens for it, at a path of this test's.
    """
    path = tmp_path / "guardian.sqlite"
    monkeypatch.setattr(
        "tldw_chatbook.Guardian.settings.guardian_db_path", lambda: path
    )
    assert config.save_setting_to_cli_config("guardian", "enabled", action is not None)
    host, gateway, _timeline = build()
    app = host.app_instance
    given: list[list[str]] = []
    stream = gateway.stream_chat

    async def recording(resolution, messages, **kwargs):
        given.append([row["content"] for row in messages if row["role"] == "user"])
        async for chunk in stream(resolution, messages, **kwargs):
            yield chunk

    gateway.stream_chat = recording
    gateway.validation_release.set()
    received: list[object] = []
    receive = wiring.receive_console_visible_intent

    def witnessed(*args, **kwargs):
        received.append(receive(*args, **kwargs))
        return received[-1]

    monkeypatch.setattr(wiring, "receive_console_visible_intent", witnessed)
    try:
        if action is not None:
            app.get_guardian_db().upsert_rule(
                name="held topic", topic="held", pattern="acknowledge", action=action
            )
        async with host.run_test(size=(160, 45)) as pilot:
            with eager_tasks():
                console, composer = await ready_console(host, pilot, gateway)
                store = console._ensure_console_chat_store()
                session_id = store.active_session_id

                def rows(role: str) -> list[str]:
                    return [
                        message.content
                        for message in store.messages_for_session(session_id)
                        if message.role.value == role
                    ]

                def hits() -> int:
                    with app.guardian_db.connection() as connection:
                        return connection.execute(
                            "SELECT COUNT(*) FROM guardian_alerts"
                        ).fetchone()[0]

                yield SimpleNamespace(
                    host=host,
                    app=app,
                    path=path,
                    given=given,
                    received=received,
                    store=store,
                    session_id=session_id,
                    runtime=console._console_runtime(),
                    composer=composer,
                    rows=rows,
                    hits=hits,
                    sources_on_screen=lambda: [
                        source.label
                        for source in store.workspace_context.staged_sources
                    ],
                    idle=lambda: (
                        not console._console_runtime().has_custodied_turns(session_id)
                    ),
                    send_button=console.query_one("#console-send-message", Button),
                )
    finally:
        if app.guardian_db is not None:
            app.guardian_db.close()


@pytest.mark.parametrize("trigger", ["enter", "button"])
async def test_a_block_rule_holds_a_pressed_send(monkeypatch, tmp_path, trigger):
    async with _console(monkeypatch, tmp_path, "block") as case:
        if trigger == "enter":
            press(case.host, "enter", "\r")
        else:
            case.send_button.press()
        await until(lambda: case.given or case.rows("system"))
        assert case.given == [], "the blocked text reached the model"
        assert case.idle(), "the blocked text started a turn"
        assert case.rows("user") == []
        assert ["held topic" in row for row in case.rows("system")] == [True]
        assert case.composer.draft_text() == DRAFT
        assert case.hits() == 1


@pytest.mark.parametrize("action", ["redact", "notify"])
async def test_a_rule_that_lets_a_pressed_send_go_still_applies(
    monkeypatch, tmp_path, action
):
    sent = DRAFT
    if action == "redact":
        sent = DRAFT.replace("acknowledge", "[redacted: held topic]")
    async with _console(monkeypatch, tmp_path, action) as case:
        press(case.host, "enter", "\r")
        await until(lambda: bool(case.given))
        assert case.given == [[sent]]
        await until(case.idle)
        assert case.rows("user") == [sent]
        assert ["held topic" in row for row in case.rows("system")] == [True]
        assert case.composer.draft_text() == ""
        assert case.hits() == 1


@pytest.mark.parametrize(
    "owner, step",
    [
        pytest.param(GuardianChecker, "check", id="check"),
        pytest.param(prep, "capture_mounted_configuration_owned", id="capture"),
    ],
)
async def test_a_chat_opened_meanwhile_neither_stops_a_send_nor_lends_its_sources(
    monkeypatch, tmp_path, owner, step
):
    """The ordinary route took the staged sources of the chat on screen.

    It sent those, and it refused a send when they changed on the way.
    """
    capture = AsyncMock(return_value=LocalRagContextResult("own source", None))
    monkeypatch.setattr(
        chat_rag_events, "capture_console_staged_evidence_for_chat", capture
    )
    async with _console(monkeypatch, tmp_path, "notify") as case:
        own, other = (
            ConsoleLiveWorkLaunch(source="notes", title=title, payload={})
            for title in ("own", "other")
        )
        case.runtime.stage_console_staged_evidence(own, case.session_id)
        original = getattr(owner, step)

        async def while_another_chat_opens(*args, **kwargs):
            press(case.host, "ctrl+t")
            await until(lambda: case.store.active_session_id != case.session_id)
            case.runtime.stage_console_staged_evidence(other)
            await until(lambda: "own" not in case.sources_on_screen())
            return await original(*args, **kwargs)

        monkeypatch.setattr(owner, step, while_another_chat_opens)
        notices = _record_notices(case.host)
        press(case.host, "enter", "\r")
        await until(lambda: bool(case.given), timeout=30, pending=lambda: notices)
        assert capture.await_args.args[1] is own
        assert case.runtime.snapshot_console_staged_evidence()[0] is other


async def test_a_switch_that_cannot_be_read_leaves_the_send_to_the_dispatch(
    monkeypatch, tmp_path
):
    """The read can reopen config.toml on the app's own pump.

    An error there that nobody catches ends the app, Guardian on or off.
    """
    async with _console(monkeypatch, tmp_path, None) as case:
        read = config.get_cli_setting

        def refused(section, *args):
            if section == "guardian":
                raise OSError("config.toml refused")
            return read(section, *args)

        monkeypatch.setattr(config, "get_cli_setting", refused)
        press(case.host, "enter", "\r")
        await until(lambda: bool(case.given))
        assert case.given == [[DRAFT]]
        assert case.received == [None]


async def test_guardian_off_keeps_the_direct_route_and_builds_nothing(
    monkeypatch, tmp_path
):
    """The control: this Console's Enter does take the direct route."""
    async with _console(monkeypatch, tmp_path, None) as case:
        press(case.host, "enter", "\r")
        await until(lambda: bool(case.given))
        assert case.given == [[DRAFT]]
        assert len(case.received) == 1 and case.received[0], case.received
        assert case.app.guardian_db is None and not case.path.exists()
