"""Tests for ConsoleOffscreenReconciler and ADR-385 Rule 5 off-screen poll side effects."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage, ConsoleMessageRole
from tldw_chatbook.Chat.console_image_edit_operations import (
    ImageEditCompletion,
    ImageEditFailureNotice,
    ImageEditOperationRegistry,
)
from tldw_chatbook.Chat.console_offscreen_reconciler import (
    H3_FAILURE_GUIDANCE_COPY,
    ConsoleOffscreenPollDriver,
    ConsoleOffscreenReconciler,
    console_offscreen_reconciler_for_app,
    filter_h3_attachment_from_app_stash,
)
from tldw_chatbook.Chat.console_runtime import attachment_stash
from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard


class _FakeStore:
    """Minimal in-memory ConsoleChatStore stub for off-screen reconciler unit tests."""

    def __init__(self, session_ids: list[str]) -> None:
        self._sessions = [SimpleNamespace(id=sid) for sid in session_ids]
        self.active_session_id = session_ids[0] if session_ids else None
        self._drafts: dict[str, str] = {}
        self._pendings: dict[str, list[SimpleNamespace]] = {}
        self._messages: dict[str, list[ConsoleChatMessage]] = {
            sid: [] for sid in session_ids
        }
        self.merged_generations: list[tuple[str, str]] = []
        self.merged_systems: list[tuple[str, str]] = []
        self.fail_generation_merge = False

    def sessions(self):
        return tuple(self._sessions)

    def remove_session(self, session_id: str) -> None:
        self._sessions = [s for s in self._sessions if s.id != session_id]

    def set_pending(self, session_id: str, attachment_id: str) -> None:
        self._pendings.setdefault(session_id, []).append(
            SimpleNamespace(attachment_id=attachment_id)
        )

    def pending_attachments(self, session_id: str):
        return tuple(self._pendings.get(session_id, ()))

    def consume_pending_attachment(self, session_id: str, attachment_id: str) -> None:
        self._pendings[session_id] = [
            p for p in self._pendings.get(session_id, []) if p.attachment_id != attachment_id
        ]

    def session_draft(self, session_id: str) -> str:
        return self._drafts.get(session_id, "")

    def set_session_draft(self, session_id: str, text: str) -> None:
        self._drafts[session_id] = text

    def messages_for_session(self, session_id: str):
        return tuple(self._messages.get(session_id, ()))

    def merge_persisted_generation_message(self, session_id: str, message_id: str):
        if self.fail_generation_merge:
            raise RuntimeError("transient db error")
        self.merged_generations.append((session_id, message_id))
        msg = ConsoleChatMessage(
            id=f"local-{message_id}",
            role=ConsoleMessageRole.ASSISTANT,
            content="generated",
            persisted_message_id=message_id,
        )
        self._messages.setdefault(session_id, []).append(msg)
        return msg

    def merge_persisted_system_message(
        self, session_id: str, message_id: str, *, allowed_content: frozenset[str]
    ):
        self.merged_systems.append((session_id, message_id))
        copy_text = next(iter(sorted(allowed_content)))
        msg = ConsoleChatMessage(
            id=f"sys-{message_id}",
            role=ConsoleMessageRole.SYSTEM,
            content=copy_text,
            persisted_message_id=message_id,
        )
        self._messages.setdefault(session_id, []).append(msg)
        return msg


def test_console_offscreen_reconciler_imports_without_textual(tmp_path: Path) -> None:
    """ADR-385 Rule 5: off-screen reconciler must remain strictly Textual-free."""
    env = dict(os.environ)
    env["TLDW_DATA_DIR"] = str(tmp_path / "data")
    env["TLDW_CONFIG_DIR"] = str(tmp_path / "config")
    env.pop("TLDW_CLI_CONFIG_PATH", None)
    code = (
        "import sys; "
        "import tldw_chatbook.Chat.console_offscreen_reconciler; "
        "assert not any(m == 'textual' or m.startswith('textual.') for m in sys.modules), "
        "[m for m in sys.modules if m == 'textual' or m.startswith('textual.')]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_offscreen_reconciler_handles_h3_completions_failures_session_drops_and_speech() -> None:
    store = _FakeStore(["s1", "s2"])
    store.set_pending("s1", "att-1")
    store.set_session_draft("s1", "make it brighter")

    app = SimpleNamespace(_console_pending_attachment_stash={})
    stash = attachment_stash(app)
    assert isinstance(stash, dict)
    stash["s1"] = (
        SimpleNamespace(attachment_id="att-1"),
        SimpleNamespace(attachment_id="att-keep"),
    )

    registry = ImageEditOperationRegistry()
    # Seed one completion and one failure notice directly into the registry ledger.
    registry._completions["s1"] = ImageEditCompletion(
        session_id="s1",
        generation="gen-1",
        message_id="msg-1",
        attachment_id="att-1",
        captured_draft="make it brighter",
    )
    registry._failure_notices["s2"] = ImageEditFailureNotice(
        session_id="s2",
        generation="gen-2",
        message_id="err-2",
    )

    reconciler = console_offscreen_reconciler_for_app(app)
    assert console_offscreen_reconciler_for_app(app) is reconciler

    speech_calls: list[str] = []
    reconciler.register_speech_reconciler(lambda: speech_calls.append("checked"))

    # Pass 1 (while hidden, clear_visible_composer=None): hydrates completion + failure,
    # consumes pending attachment, clears store draft, filters app stash, records deferred
    # composer draft clear & dirty_while_hidden.
    res1 = reconciler.reconcile_once(
        store=store,
        registry=registry,
        filter_attachment_stash=lambda sid, aid: filter_h3_attachment_from_app_stash(
            app, sid, aid
        ),
        mark_hidden=True,
    )
    assert res1.any_work is True
    assert res1.speech_reconciled is True
    assert speech_calls == ["checked"]
    assert res1.acked_completions == (("s1", "make it brighter"),)
    assert res1.acked_failure_notices == ("s2",)
    assert store.merged_generations == [("s1", "msg-1")]
    assert store.merged_systems == [("s2", "err-2")]
    assert store.pending_attachments("s1") == ()
    assert store.session_draft("s1") == ""
    assert [p.attachment_id for p in stash["s1"]] == ["att-keep"]
    assert registry.completions() == ()
    assert registry.failure_notices() == ()
    assert reconciler.dirty_while_hidden is True
    assert reconciler.consume_hidden_dirty() is True
    assert reconciler.consume_hidden_dirty() is False
    assert reconciler.consume_pending_composer_draft_clears() == {
        "s1": "make it brighter"
    }
    assert reconciler.consume_pending_composer_draft_clears() == {}

    # Pass 2: dropping session s2 from store prunes it from registry.
    registry.drop_session = MagicMock(wraps=registry.drop_session)
    store.remove_session("s2")
    res2 = reconciler.reconcile_once(
        store=store,
        registry=registry,
        mark_hidden=True,
    )
    assert res2.dropped_sessions == ("s2",)
    registry.drop_session.assert_called_once_with("s2")
    assert reconciler.consume_hidden_dirty() is True


def test_offscreen_reconciler_retains_completion_on_transient_failure() -> None:
    store = _FakeStore(["s1"])
    store.fail_generation_merge = True
    registry = ImageEditOperationRegistry()
    registry._completions["s1"] = ImageEditCompletion(
        session_id="s1",
        generation="gen-1",
        message_id="msg-1",
        attachment_id="att-1",
        captured_draft="draft",
    )
    reconciler = ConsoleOffscreenReconciler()
    res = reconciler.reconcile_h3_image_edit_state(store, registry, mark_hidden=True)
    assert res.any_work is False
    assert len(registry.completions()) == 1
    assert reconciler.dirty_while_hidden is False


def test_offscreen_poll_driver_runs_only_while_chat_is_suppressed() -> None:
    async def _run() -> None:
        guard = ConsoleShellRouteGuard()
        store = _FakeStore(["s1"])
        store.set_pending("s1", "att-1")
        store.set_session_draft("s1", "prompt")
        registry = ImageEditOperationRegistry()
        reconciler = ConsoleOffscreenReconciler()
        speech_ticks = 0

        def _speech() -> None:
            nonlocal speech_ticks
            speech_ticks += 1

        reconciler.register_speech_reconciler(_speech)

        driver = ConsoleOffscreenPollDriver(
            route_guard=guard,
            reconciler=reconciler,
            read_store=lambda: store,
            read_registry=lambda: registry,
            interval_seconds=0.02,
        )
        driver.start()
        try:
            # While Textual owns chat, background driver stays completely idle.
            await asyncio.sleep(0.05)
            assert driver.is_polling is False
            assert speech_ticks == 0

            # Flip chat to Ratatui: driver wakes immediately and reconciles H3 + speech.
            registry._completions["s1"] = ImageEditCompletion(
                session_id="s1",
                generation="gen-9",
                message_id="msg-9",
                attachment_id="att-1",
                captured_draft="prompt",
            )
            assert guard.flip_route("chat") is True
            assert driver.is_polling is True
            for _ in range(30):
                if not registry.completions() and speech_ticks >= 1:
                    break
                await asyncio.sleep(0.02)
            assert registry.completions() == ()
            assert store.merged_generations == [("s1", "msg-9")]
            assert speech_ticks >= 1
            assert reconciler.dirty_while_hidden is True

            # Roll back chat to Textual: driver stops polling cleanly.
            guard.rollback_route("chat")
            await asyncio.sleep(0.05)
            assert driver.is_polling is False
            ticks_after_stop = speech_ticks
            await asyncio.sleep(0.06)
            assert speech_ticks == ticks_after_stop
        finally:
            await driver.aclose()
            assert driver.is_polling is False

    asyncio.run(_run())


def test_offscreen_poll_driver_rejects_invalid_interval() -> None:
    guard = ConsoleShellRouteGuard()
    reconciler = ConsoleOffscreenReconciler()
    for bad in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            ConsoleOffscreenPollDriver(
                route_guard=guard,
                reconciler=reconciler,
                read_store=lambda: None,
                read_registry=lambda: None,
                interval_seconds=bad,  # type: ignore[arg-type]
            )


def test_chat_screen_rollback_applies_deferred_composer_clear_and_resumes_sync() -> None:
    """When chat rolls back from Ratatui to Textual, ChatScreen catches up hidden work."""
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    app = SimpleNamespace(_shell_route_guard=guard)
    reconciler = console_offscreen_reconciler_for_app(app)
    # Simulate an H3 completion that ran while Ratatui owned chat.
    store = _FakeStore(["s1"])
    store.set_pending("s1", "att-1")
    store.set_session_draft("s1", "brighten sky")
    registry = ImageEditOperationRegistry()
    registry._completions["s1"] = ImageEditCompletion(
        session_id="s1",
        generation="gen-5",
        message_id="msg-5",
        attachment_id="att-1",
        captured_draft="brighten sky",
    )
    reconciler.reconcile_once(store=store, registry=registry, mark_hidden=True)
    assert reconciler.dirty_while_hidden is True

    composer = MagicMock()
    composer.draft_text.return_value = "brighten sky"

    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController

    class _TestScreen(ChatScreen):
        @property
        def app_instance(self):
            return app

        @property
        def _console_chat_store(self):
            return store

    test_screen = _TestScreen.__new__(_TestScreen)
    test_screen._console_transcript_poll_asked = False
    test_screen._console_transcript_poll_needed = MagicMock(return_value=False)
    test_screen._stop_console_transcript_sync_timer = MagicMock()
    test_screen._start_console_transcript_sync_timer = MagicMock()
    test_screen._message = MagicMock()
    test_screen._workspace = MagicMock()
    test_screen._fleet = MagicMock()

    image_ctrl = ConsoleImageController.__new__(ConsoleImageController)
    image_ctrl.app_instance = app
    image_ctrl._screen = test_screen
    image_ctrl._current_console_chat_store_fn = lambda: store
    image_ctrl._console_composer_or_none = lambda: composer
    image_ctrl._console_visible_draft_session_id_fn = lambda: "s1"
    test_screen._image = image_ctrl

    guard.rollback_route("chat")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)

    composer.clear_draft.assert_called_once()
    test_screen._message.reconcile_console_speech_context.assert_called_once()
    test_screen._workspace._invalidate_console_persisted_rows_cache.assert_called_once()
    test_screen._start_console_transcript_sync_timer.assert_called_once()
    test_screen._fleet._maybe_start_console_fleet_survivor_tick.assert_called_once()
    assert reconciler.dirty_while_hidden is False
    # Ensure H3_FAILURE_GUIDANCE_COPY stays aligned with ConsoleImageController.
    assert ConsoleImageController._H3_FAILURE_GUIDANCE_COPY == H3_FAILURE_GUIDANCE_COPY
