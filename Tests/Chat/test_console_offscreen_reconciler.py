"""Tests for ConsoleOffscreenReconciler and ADR-385 Rule 5 off-screen poll side effects."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_image_edit_operations import (
    ImageEditCompletion,
    ImageEditFailureNotice,
    ImageEditOperationRegistry,
)
from tldw_chatbook.Chat.console_offscreen_reconciler import (
    H3_FAILURE_GUIDANCE_COPY,
    MAX_PENDING_COMPOSER_DRAFT_CLEARS,
    ConsoleOffscreenPollDriver,
    ConsoleOffscreenReconciler,
    console_offscreen_reconciler_for_app,
    filter_h3_attachment_from_app_stash,
)
from tldw_chatbook.Chat.console_runtime import attachment_stash
from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
from tldw_chatbook.Web_Server.external_shell_host import AppConsoleShellBridge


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
        self.refuse_consume_attachment = False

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
        if self.refuse_consume_attachment:
            return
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


async def _publish_completion_via_public_api(
    registry: ImageEditOperationRegistry,
    *,
    session_id: str,
    message_id: str,
    attachment_id: str,
    captured_draft: str,
) -> ImageEditCompletion:
    published: list[ImageEditCompletion] = []

    async def _runner(generation: str) -> None:
        completion = ImageEditCompletion(
            session_id=session_id,
            generation=generation,
            message_id=message_id,
            attachment_id=attachment_id,
            captured_draft=captured_draft,
        )
        assert registry.publish_completion(completion) is True
        published.append(completion)

    op = registry.start(
        session_id=session_id,
        attachment_id=attachment_id,
        captured_draft=captured_draft,
        cancel_event=threading.Event(),
        runner=_runner,
    )
    assert op is not None
    await op.task
    return published[0]


async def _publish_failure_via_public_api(
    registry: ImageEditOperationRegistry,
    *,
    session_id: str,
    message_id: str,
) -> ImageEditFailureNotice:
    published: list[ImageEditFailureNotice] = []

    async def _runner(generation: str) -> None:
        notice = ImageEditFailureNotice(
            session_id=session_id,
            generation=generation,
            message_id=message_id,
        )
        assert registry.publish_failure_notice(notice) is True
        published.append(notice)

    op = registry.start(
        session_id=session_id,
        attachment_id="att-fail",
        captured_draft="",
        cancel_event=threading.Event(),
        runner=_runner,
    )
    assert op is not None
    await op.task
    return published[0]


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


@pytest.mark.asyncio
async def test_offscreen_reconciler_h3_completions_failures_session_drops_and_speech() -> None:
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
    await _publish_completion_via_public_api(
        registry,
        session_id="s1",
        message_id="msg-1",
        attachment_id="att-1",
        captured_draft="make it brighter",
    )
    await _publish_failure_via_public_api(
        registry,
        session_id="s2",
        message_id="err-2",
    )

    reconciler = console_offscreen_reconciler_for_app(app)
    assert console_offscreen_reconciler_for_app(app) is reconciler

    speech_calls: list[str] = []

    def _bad_speech() -> None:
        raise RuntimeError("speech hiccup")

    reconciler.register_speech_reconciler(_bad_speech)
    reconciler.register_speech_reconciler(lambda: speech_calls.append("checked"))

    # Pass 1 (while hidden, clear_visible_composer=None): hydrates completion + failure,
    # consumes pending attachment, clears store draft, filters app stash, records deferred
    # composer draft clear & dirty_while_hidden, and continues past raising speech callback.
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
    # Filtering the last attachment pops the session key completely.
    filter_h3_attachment_from_app_stash(app, "s1", "att-keep")
    assert "s1" not in stash
    assert registry.completions() == ()
    assert registry.failure_notices() == ()
    assert reconciler.consume_hidden_dirty() is True
    assert reconciler.consume_hidden_dirty() is False
    assert reconciler.peek_pending_composer_draft_clear("s1") == "make it brighter"
    assert reconciler.ack_pending_composer_draft_clear("s1", "wrong") is False
    assert reconciler.ack_pending_composer_draft_clear("s1", "make it brighter") is True
    assert reconciler.peek_pending_composer_draft_clear("s1") is None

    # Pass 2: dropping session s2 from same store prunes it from registry.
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

    # Replacing store with a new instance resets known_session_ids without dropping old sessions.
    registry.drop_session.reset_mock()
    new_store = _FakeStore(["s-fresh"])
    res3 = reconciler.reconcile_once(
        store=new_store,
        registry=registry,
        mark_hidden=True,
    )
    assert res3.dropped_sessions == ()
    registry.drop_session.assert_not_called()


@pytest.mark.asyncio
async def test_offscreen_reconciler_partial_failures_wrong_existing_and_lru_eviction() -> None:
    store = _FakeStore(["s1"])
    store.set_pending("s1", "att-1")
    store.set_session_draft("s1", "user edited draft")
    registry = ImageEditOperationRegistry()
    comp = await _publish_completion_via_public_api(
        registry,
        session_id="s1",
        message_id="msg-1",
        attachment_id="att-1",
        captured_draft="original draft",
    )
    reconciler = ConsoleOffscreenReconciler()

    # Transient merge failure keeps completion pending.
    store.fail_generation_merge = True
    assert reconciler.reconcile_h3_image_edit_state(store, registry, mark_hidden=True).any_work is False
    assert len(registry.completions()) == 1

    # Refused attachment consume keeps completion pending.
    store.fail_generation_merge = False
    store.refuse_consume_attachment = True
    assert reconciler.cleanup_h3_completion_in_store(store, comp) is False

    # clear_visible_composer returning False or raising keeps completion pending.
    store.refuse_consume_attachment = False
    assert (
        reconciler.cleanup_h3_completion_in_store(
            store, comp, clear_visible_composer=lambda _c: False
        )
        is False
    )
    assert (
        reconciler.cleanup_h3_completion_in_store(
            store,
            comp,
            clear_visible_composer=lambda _c: (_ for _ in ()).throw(RuntimeError("ui")),
        )
        is False
    )
    # Non-matching draft in store is preserved (never clobbered).
    assert store.session_draft("s1") == "user edited draft"

    # Existing message with wrong role or wrong content is NOT treated as valid failure guidance.
    store._messages["s1"].append(
        ConsoleChatMessage(
            id="wrong-role",
            role=ConsoleMessageRole.ASSISTANT,
            content=next(iter(H3_FAILURE_GUIDANCE_COPY)),
            persisted_message_id="bad-1",
        )
    )
    store._messages["s1"].append(
        ConsoleChatMessage(
            id="wrong-copy",
            role=ConsoleMessageRole.SYSTEM,
            content="unrelated system text",
            persisted_message_id="bad-2",
        )
    )
    assert (
        reconciler.merge_h3_failure_notice_in_store(
            store,
            ImageEditFailureNotice(session_id="s1", generation="g1", message_id="bad-1"),
        )
        is False
    )
    assert (
        reconciler.merge_h3_failure_notice_in_store(
            store,
            ImageEditFailureNotice(session_id="s1", generation="g2", message_id="bad-2"),
        )
        is False
    )

    # LRU eviction on deferred composer clears: updating sid-0 refreshes its recency
    # so sid-1 is evicted first when exceeding MAX_PENDING_COMPOSER_DRAFT_CLEARS.
    for idx in range(MAX_PENDING_COMPOSER_DRAFT_CLEARS):
        reconciler._record_deferred_composer_draft_clear(f"sid-{idx}", f"draft-{idx}")
    reconciler._record_deferred_composer_draft_clear("sid-0", "draft-0-updated")
    reconciler._record_deferred_composer_draft_clear("sid-overflow", "draft-overflow")
    assert reconciler.peek_pending_composer_draft_clear("sid-0") == "draft-0-updated"
    assert reconciler.peek_pending_composer_draft_clear("sid-1") is None
    assert reconciler.peek_pending_composer_draft_clear("sid-overflow") == "draft-overflow"
    # Empty-draft completion removes any stale entry for that session.
    reconciler._record_deferred_composer_draft_clear("sid-0", "")
    assert reconciler.peek_pending_composer_draft_clear("sid-0") is None


@pytest.mark.asyncio
async def test_offscreen_poll_driver_lifecycle_restart_cross_thread_and_bridge() -> None:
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
        await asyncio.sleep(0.05)
        assert driver.is_polling is False
        assert speech_ticks == 0

        await _publish_completion_via_public_api(
            registry,
            session_id="s1",
            message_id="msg-9",
            attachment_id="att-1",
            captured_draft="prompt",
        )
        # Flip chat from another thread to exercise call_soon_threadsafe path.
        flip_thread = threading.Thread(target=lambda: guard.flip_route("chat"))
        flip_thread.start()
        flip_thread.join()

        for _ in range(30):
            if not registry.completions() and speech_ticks >= 1:
                break
            await asyncio.sleep(0.02)
        assert driver.is_polling is True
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

        # Driver can be closed and cleanly restarted on the same bridge instance.
        await driver.aclose()
        assert driver.is_polling is False
        driver.start()
        guard.flip_route("chat")
        await asyncio.sleep(0.05)
        assert driver.is_polling is True
    finally:
        await driver.aclose()
        assert driver.is_polling is False

    # Closed-loop notification does not raise.
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    driver._started = True
    driver._closed = False
    driver._loop = closed_loop
    driver._on_route_guard_changed(frozenset({"chat"}))


@pytest.mark.asyncio
async def test_app_console_shell_bridge_wires_offscreen_poll_driver() -> None:
    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    store = _FakeStore(["s1"])
    store.set_pending("s1", "att-b")
    store.set_session_draft("s1", "bridge draft")
    registry = ImageEditOperationRegistry()
    await _publish_completion_via_public_api(
        registry,
        session_id="s1",
        message_id="msg-bridge",
        attachment_id="att-b",
        captured_draft="bridge draft",
    )
    app = SimpleNamespace(
        console_runtime=SimpleNamespace(chat_store=store),
        console_image_edit_operations=registry,
        served_canvas_control=None,
    )
    fake_client = SimpleNamespace(host_identity=None)
    fake_bridge = SimpleNamespace(
        client=fake_client,
        start=AsyncMock(),
        close=AsyncMock(),
        bind_buffer_handler=MagicMock(),
    )
    adapter = AppConsoleShellBridge(app, fake_bridge, guard, poll_interval=0.02)
    adapter._publisher = SimpleNamespace(attach=MagicMock(), aclose=AsyncMock())
    await adapter.start()
    try:
        for _ in range(30):
            if not registry.completions():
                break
            await asyncio.sleep(0.02)
        assert registry.completions() == ()
        assert store.merged_generations == [("s1", "msg-bridge")]
        assert adapter._offscreen_poll_driver.is_polling is True
    finally:
        await adapter.close()
        assert adapter._offscreen_poll_driver.is_polling is False
        assert guard.owns_route("chat") is False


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


@pytest.mark.asyncio
async def test_multisession_rollback_unrelated_route_noop_torndown_and_hidden_speech_gate() -> None:
    """Verify multi-session deferred composer clears, unrelated route no-op, teardown guard, and hidden speech gate."""
    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController
    from tldw_chatbook.UI.Console_Modules.message import ConsoleMessageController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    app = SimpleNamespace(_shell_route_guard=guard)
    reconciler = console_offscreen_reconciler_for_app(app)

    store = _FakeStore(["s1", "s2"])
    store.active_session_id = "s2"
    store.set_pending("s1", "att-1")
    store.set_pending("s2", "att-2")
    store.set_session_draft("s1", "draft one")
    store.set_session_draft("s2", "draft two")
    registry = ImageEditOperationRegistry()
    await _publish_completion_via_public_api(
        registry,
        session_id="s1",
        message_id="msg-1",
        attachment_id="att-1",
        captured_draft="draft one",
    )
    await _publish_completion_via_public_api(
        registry,
        session_id="s2",
        message_id="msg-2",
        attachment_id="att-2",
        captured_draft="draft two",
    )

    # While hidden, direct _reconcile_h3_image_edit_completions must NOT touch composer.
    composer = MagicMock()
    composer.draft_text.return_value = "draft two"

    class _TestScreen(ChatScreen):
        @property
        def app_instance(self):
            return app

        @property
        def _console_chat_store(self):
            return store

    test_screen = _TestScreen.__new__(_TestScreen)
    test_screen._console_chat_route_was_suppressed = True
    test_screen._console_transcript_poll_asked = False
    test_screen._console_transcript_poll_needed = MagicMock(return_value=False)
    test_screen._stop_console_transcript_sync_timer = MagicMock()
    test_screen._start_console_transcript_sync_timer = MagicMock()
    test_screen._message = MagicMock()
    test_screen._workspace = MagicMock()
    test_screen._fleet = MagicMock()

    visible_session = {"id": "s1"}  # Deliberate mid-switch mismatch while s2 is active
    composer_state: dict[str, object] = {"widget": composer}

    image_ctrl = ConsoleImageController.__new__(ConsoleImageController)
    image_ctrl.app_instance = app
    image_ctrl._screen = test_screen
    image_ctrl._current_console_chat_store_fn = lambda: store
    image_ctrl._console_composer_or_none = lambda: composer_state["widget"]
    image_ctrl._console_visible_draft_session_id_fn = lambda: visible_session["id"]
    image_ctrl._h3_image_edit_registry = lambda: registry
    test_screen._image = image_ctrl

    image_ctrl._reconcile_h3_image_edit_completions(store)
    composer.clear_draft.assert_not_called()
    assert reconciler.dirty_while_hidden is True
    assert reconciler.peek_pending_composer_draft_clear("s1") == "draft one"
    assert reconciler.peek_pending_composer_draft_clear("s2") == "draft two"

    # Hidden speech state sync must mark hidden-dirty and NOT schedule _sync_native_console_chat_ui.
    msg_ctrl = ConsoleMessageController.__new__(ConsoleMessageController)
    msg_ctrl.app_instance = app
    msg_ctrl._screen = test_screen
    sync_spy = MagicMock()
    test_screen._sync_native_console_chat_ui = sync_spy
    reconciler.consume_hidden_dirty()
    msg_ctrl._schedule_console_speech_state_sync()
    sync_spy.assert_not_called()
    assert reconciler.dirty_while_hidden is True

    # Rollback with mid-switch mismatch (active=s2, visible=s1): s2 deferred clear is NOT dropped!
    guard.rollback_route("chat")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)
    composer.clear_draft.assert_not_called()
    assert reconciler.peek_pending_composer_draft_clear("s2") == "draft two"
    assert reconciler.peek_pending_composer_draft_clear("s1") == "draft one"
    test_screen._message.reconcile_console_speech_context.assert_called_once()
    test_screen._workspace._invalidate_console_persisted_rows_cache.assert_called_once()
    test_screen._start_console_transcript_sync_timer.assert_called_once()
    test_screen._fleet._maybe_start_console_fleet_survivor_tick.assert_called_once()

    # Temporary composer=None or exception retains deferred clear; aligned composer clears s2
    # while leaving s1 intact until the user switches back to s1.
    visible_session["id"] = "s2"
    composer_state["widget"] = None
    assert image_ctrl._apply_deferred_h3_composer_draft_clears(store) is False
    assert reconciler.peek_pending_composer_draft_clear("s2") == "draft two"

    composer_state["widget"] = composer
    assert image_ctrl._apply_deferred_h3_composer_draft_clears(store) is True
    composer.clear_draft.assert_called_once()
    assert reconciler.peek_pending_composer_draft_clear("s2") is None
    assert reconciler.peek_pending_composer_draft_clear("s1") == "draft one"

    # Switching to s1 now clears s1's deferred draft too.
    store.active_session_id = "s1"
    visible_session["id"] = "s1"
    composer.draft_text.return_value = "draft one"
    assert image_ctrl._apply_deferred_h3_composer_draft_clears(store) is True
    assert composer.clear_draft.call_count == 2
    assert reconciler.peek_pending_composer_draft_clear("s1") is None

    # Unrelated route change ("logs") while Textual owns "chat" is a complete no-op.
    test_screen._message.reconcile_console_speech_context.reset_mock()
    test_screen._workspace._invalidate_console_persisted_rows_cache.reset_mock()
    test_screen._start_console_transcript_sync_timer.reset_mock()
    test_screen._fleet._maybe_start_console_fleet_survivor_tick.reset_mock()
    guard.flip_route("logs")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)
    guard.rollback_route("logs")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)
    test_screen._message.reconcile_console_speech_context.assert_not_called()
    test_screen._workspace._invalidate_console_persisted_rows_cache.assert_not_called()
    test_screen._start_console_transcript_sync_timer.assert_not_called()
    test_screen._fleet._maybe_start_console_fleet_survivor_tick.assert_not_called()

    # Torn-down screen ignores route-guard notifications completely.
    guard.flip_route("chat")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)
    test_screen._closing = True
    guard.rollback_route("chat")
    test_screen._on_shell_route_guard_changed(guard.flipped_routes)
    test_screen._start_console_transcript_sync_timer.assert_not_called()
    test_screen._fleet._maybe_start_console_fleet_survivor_tick.assert_not_called()
