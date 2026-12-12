"""A pressed send keeps a draft retyped identically while it is prepared.

077e5bfa09 pinned this on the custom-capture route: a press sends its
captured text, and a draft the user clears and retypes to the same text
meanwhile is the next draft, not the sent one (the pressed rule, owner
decision 2026-11-03, TASK-38689). That route is closed to the app: since
11d71e5db5 ``turn_admission.capture_authority`` refuses any app with a
managed Console runtime, so a press over a non-stock MCP source is refused
("Console preparation source unavailable; Send again.") before any read.
The hold this file used (``HeldMcpRead``: ``get_kill_switch`` replaced on
the service instance, held only for a caller 11d71e5db5 renamed) made the
source non-stock, so it never armed and both cases timed out (TASK-42240;
TASK-42140 found the same for the off-pump tests).

The first test pins the pressed rule on the stock route the app takes,
holding admission's MCP permission read (``HeldNativeMcpRead``). The second
pins what a custom-capture press does now.
"""

from __future__ import annotations

import sys

import pytest

from Tests.UI.test_console_approval_compact_layout import (
    _wait_for_reconciled_console,
)
from Tests.UI.test_console_send_acknowledgement import (
    DRAFT,
    ConsoleComposerBar,
    _wait_for_selector,
    build,
    eager_tasks,
    paint_state,
    press,
    until,
)
from Tests.UI.test_console_send_admission_off_pump import (
    B_DRAFT,
    HeldNativeMcpRead,
    _record_notices,
    _second_tab,
    _sent_or_queued,
)
from Tests.UI.test_console_send_resend_guard import _idle
from Tests.UI.test_console_turn_resend_ui import _select_ready_llamacpp_console

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: The admission read the pressed cases hold: ``read_sources`` inside
#: ``console_snapshot._capture_console_definition_selection``.
ADMISSION_READ = "_capture_console_definition_selection.<locals>.read_sources"


async def _ready_draft(host, pilot, *, hidden_owner: bool):
    """Mount a ready Console holding ``DRAFT`` in tab A, focused."""
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, "#console-native-composer")
    await _wait_for_reconciled_console(console, pilot)
    await _select_ready_llamacpp_console(console, pilot)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    store = console._ensure_console_chat_store()
    session_a = store.active_session_id
    session_b = None
    if hidden_owner:
        session_a, session_b = await _second_tab(console, pilot, ready=True)
        await _wait_for_reconciled_console(console, pilot)
        await _select_ready_llamacpp_console(console, pilot)
    composer.load_draft(DRAFT)
    composer.focus()
    await until(
        lambda: (
            composer.draft_text() == DRAFT
            and store.session_draft(session_a) == DRAFT
            and console._console_visible_draft_session_id == session_a
            and store.active_session_id == session_a
            and host.focused is composer
            and paint_state(host).draft_in_composer
        )
    )
    return console, composer, store, session_a, session_b


async def _wait(predicate, *, seconds: float, state) -> None:
    """``until``, but a timeout names ``state()`` instead of the bare lambda."""
    try:
        await until(predicate, timeout=seconds)
    except AssertionError:
        raise AssertionError(f"timed out after {seconds} s: {state()}") from None


@pytest.mark.parametrize("hidden_owner", [False, True], ids=["visible", "hidden"])
async def test_a_pressed_send_keeps_an_identically_reauthored_draft(
    hidden_owner, monkeypatch
):
    """Clear and retype the sent text during admission: it stays the draft.

    Formerly ``test_custom_capture_keeps_identically_reauthored_pressed_draft``.
    The retyped draft has the captured text but a newer revision, so the
    accepted turn must not commit it as sent; ``[hidden]`` switches to tab B
    before the turn is accepted.
    """
    from tldw_chatbook.MCP.console_snapshot import (
        _CapturedSources,
        standard_console_sources,
    )

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            hold = None
            try:
                console, composer, store, session_a, session_b = await _ready_draft(
                    host, pilot, hidden_owner=hidden_owner
                )
                original_inputs = store.session_input_snapshot(session_a)
                notices = _record_notices(host)
                service = host.app_instance.unified_mcp_service
                hold = HeldNativeMcpRead(service, monkeypatch)
                # The hold takes the first permission read of this service from
                # any caller (console_tool_inventory reads it too), so record
                # whose read that is.
                held = _CapturedSources.read_permission_payload
                callers: list[str] = []

                def recording(capture):
                    if capture.service is service and not callers:
                        callers.append(sys._getframe(1).f_code.co_qualname)
                    return held(capture)

                monkeypatch.setattr(
                    _CapturedSources, "read_permission_payload", recording
                )
                # Both are patched on the class: the press takes the stock
                # route the app takes.
                assert standard_console_sources(service)
                gateway.validation_release.set()
                try:
                    press(host, "enter", "\r")
                    await hold.wait_entered()
                    # The held read is admission's: another caller's read that
                    # landed first fails here, naming that caller.
                    assert callers == [ADMISSION_READ], callers
                    # And it was made before the send was accepted: a hold that
                    # armed only after acceptance finds the draft committed.
                    assert composer.draft_text() == DRAFT
                    assert not hold.timed_out
                    assert gateway.stream_calls == 0
                    press(host, "ctrl+u")
                    await until(lambda: composer.draft_text() == "", timeout=10)
                    for character in DRAFT:
                        press(
                            host,
                            "space" if character == " " else character,
                            character,
                        )
                    await until(
                        lambda: (
                            composer.draft_text() == DRAFT
                            and store.session_draft(session_a) == DRAFT
                            and store.session_input_snapshot(session_a).draft_revision
                            > original_inputs.draft_revision
                        ),
                        timeout=10,
                    )
                    reauthored_revision = store.session_input_snapshot(
                        session_a
                    ).draft_revision
                    assert not hold.timed_out
                    if hidden_owner:
                        press(host, "alt+2")
                        await until(
                            lambda: (
                                console._console_visible_draft_session_id == session_b
                                and composer.draft_text() == B_DRAFT
                            ),
                            timeout=10,
                        )
                finally:
                    hold.release.set()
                # A hang guard: release to provider call took 5.7-22.5 s in 12
                # runs at -n 4 on a loaded Windows host (TASK-42240).
                await _wait(
                    lambda: gateway.stream_calls == 1,
                    seconds=60,
                    state=lambda: {
                        "stream_calls": gateway.stream_calls,
                        "hold_timed_out": hold.timed_out,
                        "hold_thread": hold.thread,
                        "notices": list(notices),
                    },
                )
                await _idle(host, console, pilot, session_a)
                assert not hold.timed_out
                assert _sent_or_queued(console, session_a) == [DRAFT]
                assert gateway.stream_calls == 1
                assert store.session_draft(session_a) == DRAFT, {
                    "stored_a": store.session_draft(session_a),
                    "composer": composer.draft_text(),
                    "reauthored_revision": reauthored_revision,
                    "final_revision": store.session_input_snapshot(
                        session_a
                    ).draft_revision,
                }
                if hidden_owner:
                    assert store.session_draft(session_b) == B_DRAFT
                    assert store.active_session_id == session_b
                    assert console._console_visible_draft_session_id == session_b
                    assert composer.draft_text() == B_DRAFT
                else:
                    assert composer.draft_text() == DRAFT
            finally:
                # No dispose here. The harness's shutdown drains the Console
                # view workers; then conftest's retire_test_app_owners disposes
                # the runtime (app_factory.drain_created_runtimes), so a
                # retirement failure is a teardown error. A dispose here ran
                # before that drain and raised SqliteRetirementIncomplete
                # (AgentRuns) after a passing body in 3 of 24 local runs.
                if hold is not None:
                    hold.release.set()
                gateway.validation_release.set()


async def test_a_custom_capture_press_is_refused_and_keeps_its_draft(monkeypatch):
    """A press over a replaced MCP reader is refused before any read (11d71e5db5).

    ``turn_admission.capture_authority`` refuses any app with a managed
    Console runtime, so the replaced reader never runs, nothing reaches the
    provider, and the pressed draft stays in the composer and the store.
    """
    from tldw_chatbook.MCP.console_snapshot import standard_console_sources

    host, gateway, _timeline = build()
    async with host.run_test(size=(160, 45)) as pilot:
        with eager_tasks():
            try:
                console, composer, store, session_a, _ = await _ready_draft(
                    host, pilot, hidden_owner=False
                )
                notices = _record_notices(host)
                service = host.app_instance.unified_mcp_service
                original = service.get_kill_switch
                reads: list[str] = []

                def replaced_reader(*args, **kwargs):
                    reads.append("get_kill_switch")
                    return original(*args, **kwargs)

                monkeypatch.setattr(
                    service, "get_kill_switch", replaced_reader, raising=False
                )
                assert not standard_console_sources(service)
                gateway.validation_release.set()
                press(host, "enter", "\r")
                refusal = "Console preparation source unavailable; Send again."
                await _wait(
                    lambda: refusal in notices,
                    seconds=30,
                    state=lambda: {
                        "notices": list(notices),
                        "stream_calls": gateway.stream_calls,
                        "replaced_reader_calls": len(reads),
                    },
                )
                await _idle(host, console, pilot, session_a)
                assert reads == []
                assert gateway.stream_calls == 0
                assert _sent_or_queued(console, session_a) == []
                assert composer.draft_text() == DRAFT
                assert store.session_draft(session_a) == DRAFT
            finally:
                gateway.validation_release.set()
