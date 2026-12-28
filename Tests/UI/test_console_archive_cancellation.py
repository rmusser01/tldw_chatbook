"""Cancellation must preserve keyboard drafts and committed archive recovery."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from Tests.UI.test_console_blocked_send_recovery import (
    _mounted_console,
    _send,
    _until,
)
from tldw_chatbook.Chat import conversation_archive_actions
from tldw_chatbook.UI.Console_Modules import archive


def _show(console, store, session_id):
    """Switch tabs and swap the composer's draft now, not on a later refresh."""
    store.switch_session(session_id)
    console._session._sync_console_session_draft()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "owner_state", ["visible", "background", "closed", "closed-visible"]
)
async def test_cancelled_archive_preflight_restores_only_own_keyboard_draft(
    tmp_path, monkeypatch, owner_state
):
    """A send held in the archive check and then stopped or closed sends nothing.

    Sent through the composer's send action (TASK-45913: the screen's private
    submit coroutine this test used was removed on 2026-09-08). The runtime
    runs the saved chat's archive check inside its turn custody, before the
    composer's draft is taken. Stopping the turn there keeps that chat's
    draft, keys typed since included. Another chat's draft is never touched,
    and closing the chat ends the turn without moving its text anywhere.
    """
    async with _mounted_console(tmp_path, monkeypatch, (160, 45)) as h:
        console, store = h.console, h.store
        await _send(h, "Hello")  # saves the chat, so the archive check runs
        session_id = store.active_session_id
        other = store.create_session(title="Other")
        _show(console, store, session_id)
        entered = asyncio.Event()

        async def blocked_gate(*_args):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(
            conversation_archive_actions, "conversation_send_refusal", blocked_gate
        )
        composer = console._console_composer_or_none()
        composer.load_draft("unsent draft")
        await console._send_console_message_from_visible_action(session_id=session_id)
        # Bounds a hang only; the send reaches the gate in well under a second.
        await asyncio.wait_for(entered.wait(), 30)
        composer.insert_text(" later")
        runtime = console._console_runtime()
        if owner_state in {"background", "closed"}:
            _show(console, store, other.id)
            composer.load_draft("other tab draft")
        if owner_state in {"closed", "closed-visible"}:
            # The tab's close button route, with its loss confirmation accepted.
            async def _accept(_impact):
                return True

            monkeypatch.setattr(console._session, "_confirm_session_close", _accept)
            await console._session._close_console_session_tab(session_id)
        else:
            if owner_state == "background":
                _show(console, store, session_id)
            await console.action_stop_console_run()
        await _until(
            h.pilot,
            lambda: not runtime.has_custodied_turns(session_id),
            timeout=20,
            what="The stopped turn did not retire.",
        )

        assert len(h.calls) == 1, "the stopped send reached the provider"
        if owner_state in {"closed", "closed-visible"}:
            assert all(item.id != session_id for item in store.sessions())
            assert runtime.recoveries_for_session(session_id) == ()
            assert store.active_session_id == other.id
            expected = "other tab draft" if owner_state == "closed" else ""
            assert composer.draft_text() == expected
            assert store.session_draft(other.id) == expected
        else:
            assert store.active_session_id == session_id
            assert composer.draft_text() == "unsent draft later"
            assert store.session_draft(session_id) == "unsent draft later"
            assert store.session_draft(other.id) == (
                "other tab draft" if owner_state == "background" else ""
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("navigate_away", [False, True])
async def test_cancelled_archive_delivers_committed_outcome(monkeypatch, navigate_away):
    started = asyncio.Event()
    complete = asyncio.Event()
    committed = asyncio.Event()
    callbacks = []
    app = SimpleNamespace(notify=Mock())
    screen = SimpleNamespace(
        app_instance=app,
        is_mounted=True,
        _current_console_conversation_id=lambda: "chat-a",
        _workspace=SimpleNamespace(_invalidate_console_persisted_rows_cache=Mock()),
        _sync_console_workspace_context=Mock(),
        _sync_native_console_chat_ui=AsyncMock(),
    )

    async def push_screen(modal, *, callback):
        callbacks.append(callback)

    screen.app = SimpleNamespace(screen=screen, push_screen=push_screen)
    monkeypatch.setattr(
        conversation_archive_actions,
        "local_conversation_service",
        lambda _app: object(),
    )
    monkeypatch.setattr(
        conversation_archive_actions,
        "storage_call",
        AsyncMock(return_value={"version": 3, "title": "Chat"}),
    )

    async def change(*args, **kwargs):
        started.set()
        await complete.wait()
        committed.set()
        return {"changed": {"chat-a": 4}, "failures": {}}

    monkeypatch.setattr(
        conversation_archive_actions, "change_conversation_archive", change
    )
    task = asyncio.create_task(archive.archive_current_conversation(screen))
    await asyncio.wait_for(started.wait(), 5)
    if navigate_away:
        screen.app.screen = object()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    complete.set()
    await asyncio.wait_for(committed.wait(), 5)
    pending = tuple(app._console_archive_completion_tasks)
    if pending:
        await asyncio.wait_for(asyncio.gather(*pending), 5)
    screen._workspace._invalidate_console_persisted_rows_cache.assert_called_once()
    if navigate_away:
        assert not callbacks
        assert "Archived chats" in app.notify.call_args.args[0]
        screen._sync_console_workspace_context.assert_not_called()
        screen._sync_native_console_chat_ui.assert_not_awaited()
    else:
        assert len(callbacks) == 1
        screen._sync_console_workspace_context.assert_called_once()
        screen._sync_native_console_chat_ui.assert_awaited_once()
        await callbacks[0]("undo")
