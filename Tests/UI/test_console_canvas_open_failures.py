"""A Canvas that cannot open from the Console is a notice, not an app exit.

An exception that leaves a ``ChatScreen`` handler closes the whole app: the
Console is the content screen, so the handler-error keep-alive finds nothing
live beneath it (TASK-74633, TASK-75319).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from Tests.Performance.test_ui_latency_guardrails import (
    _scratch_env as _populate_selected_profile,
)
from Tests.private_profile import private_profile_test
from Tests.UI.test_console_screen_reuse import (
    _boot_settled,
    _press_until_screen,
)

_CANVAS_ID = "5d0c1f0e-6f3b-4a53-9a55-0d1f5f0f7a11"
_REVISION_ID = "0b0a6f5c-2f0e-4c39-8a53-6d0b6f1f7c22"
_SERVICE_TEXT = "Canvas is unavailable on this conversation branch."
_FIXED_TEXT = (
    "Canvas could not open. The chat may have changed, or Canvas may be turned off."
)


def _card_metadata(message_id: str):
    from tldw_chatbook.Chat.message_metadata import (
        CanvasCardMetadata,
        CanvasCardOriginMetadata,
        MessageMetadata,
    )

    return MessageMetadata(
        canvas_cards=(
            CanvasCardMetadata(
                canvas_id=_CANVAS_ID,
                revision_id=_REVISION_ID,
                title="Launch plan",
                sequence=7,
                digest="a" * 64,
                status="updated",
                origin=CanvasCardOriginMetadata(message_id, "run-7"),
                reopenable=True,
            ),
        )
    )


@pytest.mark.asyncio
@pytest.mark.ui
@pytest.mark.parametrize("canvas", ("off", "unknown"))
@private_profile_test
async def test_canvas_buttons_leave_the_real_app_open(
    monkeypatch, canvas, request
):
    """The card and Retry stay pressable while Canvas is off or the id is gone."""
    _populate_selected_profile(monkeypatch)
    from textual.widgets import Button

    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole

    app = TldwCli()
    # What a real terminal has; headless runs turn it off.
    app._keep_screen_alive_on_handler_error = True
    notices = []
    app.notify = lambda message, **kwargs: notices.append(str(message))
    async with app.run_test(size=(170, 48)) as pilot:
        await _boot_settled(app, pilot)
        await _press_until_screen(pilot, "ctrl+2", "ChatScreen")
        console = app.screen
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        # A saved chat, so an unknown Canvas is looked up rather than refused early.
        assert store.persist_session_if_needed(session.id)
        store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Synthetic answer",
            persist=True,
            message_id="canvas-answer",
            metadata=_card_metadata("canvas-answer"),
        )
        if canvas == "off":
            console._console_runtime()._canvas_enabled_reader = lambda: False
        assert console._console_runtime().canvas_enabled() is (canvas == "unknown")
        await console._sync_native_console_chat_ui()

        async def press(selector, expected):
            for _ in range(200):
                if console.query(selector):
                    break
                await asyncio.sleep(0.05)
                await pilot.pause()
            notices.clear()
            button = console.query_one(selector, Button)
            assert button.disabled is False and button.display is True
            button.press()
            for _ in range(60):
                await asyncio.sleep(0.05)
                await pilot.pause()
                if expected in notices:
                    break
            assert app.return_code is None and console.is_running
            assert expected in notices, notices

        await press(
            "#canvas-open-revision-canvas-answer-0",
            _SERVICE_TEXT if canvas == "unknown" else _FIXED_TEXT,
        )
        await press("#canvas-follow-latest-canvas-answer-0", _FIXED_TEXT)
        console._canvas_last_open_request = (session.id, _CANVAS_ID, None, True)
        await console._show_console_canvas_open_failure("http://127.0.0.1:1/canvas/")
        await press("#console-canvas-retry-open", _FIXED_TEXT)


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("failure", ("service", "other"))
@pytest.mark.parametrize("control", ("card", "retry", "retry-after-switch", "auto-open"))
def test_failed_open_gives_a_notice_without_canvas_source(
    monkeypatch, control, failure
):
    """Each caller shows a safe text and logs only the class and the place."""
    from loguru import logger

    from Tests.UI.test_destination_shells import _build_test_app
    from tldw_chatbook.Canvas.service import CanvasServiceError
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app = _build_test_app()
    screen = ChatScreen(app)
    session = screen._ensure_console_chat_store().ensure_session(title="Canvas")
    screen.app_instance = SimpleNamespace(
        notify=Mock(), call_from_thread=lambda callback: callback()
    )

    async def fail(**_kwargs):
        if failure == "service":
            raise CanvasServiceError("canvas_not_found")
        raise ValueError("<p>secret source</p>")

    screen._open_console_canvas_selection = fail
    logged = []
    sink = logger.add(lambda line: logged.append(str(line)), level="DEBUG")
    try:
        if control == "card":
            event = SimpleNamespace(
                session_id=session.id,
                canvas_id=_CANVAS_ID,
                revision_id=None,
                follow_latest=True,
                stop=Mock(),
                _sender=None,
                control=None,
            )
            asyncio.run(screen.handle_console_canvas_card_open(event))
        elif control.startswith("retry"):
            screen._canvas_last_open_request = (session.id, _CANVAS_ID, None, True)
            if control == "retry-after-switch":  # The recovery card stays on show.
                store = screen._ensure_console_chat_store()
                store.create_session(title="Another chat")
                assert store.active_session_id != session.id
            asyncio.run(
                screen.handle_console_canvas_open_retry(SimpleNamespace(stop=Mock()))
            )
        else:
            monkeypatch.setattr(
                "tldw_chatbook.Canvas.config_policy.get_canvas_config_policy",
                lambda: SimpleNamespace(auto_open_on_create=True),
            )
            screen.run_worker = lambda coroutine, **_kwargs: asyncio.run(coroutine)
            screen._schedule_console_canvas_tool_open(
                session.id, SimpleNamespace(canvas_id=_CANVAS_ID, revision_id=None)
            )
    finally:
        logger.remove(sink)

    screen.app_instance.notify.assert_called_once()
    (text,), options = screen.app_instance.notify.call_args
    assert options == {"severity": "warning", "markup": False}
    assert text == (_SERVICE_TEXT if failure == "service" else _FIXED_TEXT)
    (line,) = [line for line in logged if "Canvas open failed" in line]
    assert ("CanvasServiceError" if failure == "service" else "ValueError") in line
    assert "secret source" not in "".join(logged)


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("switched", (False, True))
def test_a_retry_opens_a_canvas_only_in_its_own_chat(monkeypatch, switched):
    """The recovery card stays on show after a chat switch; Retry then refuses."""
    from Tests.UI.test_destination_shells import _build_test_app
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.UI.Screens import chat_screen

    screen = chat_screen.ChatScreen(_build_test_app())
    store = screen._ensure_console_chat_store()
    session = store.ensure_session(title="Canvas")
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Draw")
    screen._canvas_last_open_request = (session.id, _CANVAS_ID, None, True)
    if switched:
        other = store.create_session(title="Another chat")
        store.append_message(other.id, role=ConsoleMessageRole.USER, content="Hello")
        assert store.active_session_id == other.id
    screen.app_instance = SimpleNamespace(notify=Mock())
    # The authority's first step, and the only one that looks at the chat.
    screen._console_canvas_authority = lambda: SimpleNamespace(
        gateway_scope=lambda *, session_id, **_kwargs: screen._console_canvas_scope(
            session_id
        )
    )
    monkeypatch.setattr(
        screen._console_runtime(), "ensure_canvas_gateway", lambda **_kwargs: object()
    )
    opened = []

    async def open_canvas(_gateway, scope, _app):
        opened.append(scope.session_id)
        return SimpleNamespace(opened=True)

    monkeypatch.setattr(chat_screen, "open_canvas_with_textual", open_canvas)
    asyncio.run(screen.handle_console_canvas_open_retry(SimpleNamespace(stop=Mock())))

    assert opened == ([] if switched else [session.id])
    assert screen.app_instance.notify.call_count == int(switched)
