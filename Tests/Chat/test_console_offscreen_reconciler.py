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
        "bad = [m for m in sys.modules if m == 'textual' or m.startswith('textual.') "
        "or m == 'tldw_chatbook.UI' or m.startswith('tldw_chatbook.UI.') "
        "or m == 'tldw_chatbook.Widgets' or m.startswith('tldw_chatbook.Widgets.')]; "
        "assert not bad, bad"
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


def test_slice2_run_settled_edge_detection_seeding_and_rollback_heap_refreeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slice 2: hidden active->idle run-settled fires listeners, survives rollback reset, and triggers refreeze."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
    from tldw_chatbook.Chat.console_offscreen_reconciler import (
        console_runtime_has_active_run,
    )
    from tldw_chatbook.UI.Console_Modules import transcript as transcript_mod
    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    state = {
        "status": ConsoleRunStatus.IDLE,
        "in_flight": 0,
        "custodied": False,
        "delivering": set(),
        "review_pending": 0,
    }
    controller = SimpleNamespace(
        run_state=SimpleNamespace(status=ConsoleRunStatus.IDLE),
        in_flight_run_count=lambda: state["in_flight"],
        fleet_wake=SimpleNamespace(delivering_conversation_ids=lambda: state["delivering"]),
    )
    runtime = SimpleNamespace(
        chat_controller=controller,
        has_custodied_turns=lambda: state["custodied"],
        change_review_coordinator=SimpleNamespace(
            publication_signal=SimpleNamespace(
                snapshot=lambda: SimpleNamespace(pending=state["review_pending"])
            )
        ),
    )

    assert console_runtime_has_active_run(runtime) is False
    controller.run_state.status = ConsoleRunStatus.STREAMING
    assert console_runtime_has_active_run(runtime) is True
    controller.run_state.status = ConsoleRunStatus.IDLE
    state["in_flight"] = 1
    assert console_runtime_has_active_run(runtime) is True
    state["in_flight"] = 0
    state["custodied"] = True
    assert console_runtime_has_active_run(runtime) is True
    state["custodied"] = False
    state["delivering"] = {"conv-1"}
    assert console_runtime_has_active_run(runtime) is True
    state["delivering"] = set()
    state["review_pending"] = 2
    assert console_runtime_has_active_run(runtime) is True
    state["review_pending"] = 0
    assert console_runtime_has_active_run(runtime) is False

    reconciler = ConsoleOffscreenReconciler()
    settled_events: list[str] = []
    reconciler.register_run_settled_listener(
        lambda: (_ for _ in ()).throw(RuntimeError("listener boom"))
    )
    reconciler.register_run_settled_listener(lambda: settled_events.append("settled"))

    # First observation of idle runtime must NOT false-fire run_settled.
    assert reconciler.reconcile_run_settled(runtime, mark_hidden=True) is False
    assert settled_events == []
    assert reconciler.run_settled_while_hidden is False

    # Active -> idle fires registered listeners with exception isolation & marks hidden dirty.
    state["in_flight"] = 1
    assert reconciler.reconcile_run_settled(runtime, mark_hidden=True) is False
    state["in_flight"] = 0
    assert reconciler.reconcile_run_settled(runtime, mark_hidden=True) is True
    assert settled_events == ["settled"]
    assert reconciler.run_settled_while_hidden is True
    assert reconciler.dirty_while_hidden is True

    # Resetting tracking across rollback prevents stale active bit from false-firing later.
    state["in_flight"] = 1
    reconciler.seed_run_activity(runtime)
    reconciler.reset_run_activity_tracking()
    state["in_flight"] = 0
    assert reconciler.reconcile_run_settled(runtime, mark_hidden=True) is False
    assert settled_events == ["settled"]

    # Rollback catch-up triggers request_console_heap_refreeze(screen, "run_settled").
    refreeze_calls: list[tuple[object, str]] = []
    monkeypatch.setattr(
        transcript_mod,
        "request_console_heap_refreeze",
        lambda scr, reason: refreeze_calls.append((scr, reason)),
    )
    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    app = SimpleNamespace(_shell_route_guard=guard, _console_offscreen_reconciler=reconciler)

    class _TestScreen(ChatScreen):
        @property
        def app_instance(self):
            return app

        @property
        def _console_chat_store(self):
            return None

    screen = _TestScreen.__new__(_TestScreen)
    screen._console_chat_route_was_suppressed = True
    screen._console_transcript_poll_asked = False
    screen._console_transcript_poll_needed = MagicMock(return_value=False)
    screen._stop_console_transcript_sync_timer = MagicMock()
    screen._start_console_transcript_sync_timer = MagicMock()
    screen._message = MagicMock()
    screen._workspace = MagicMock()
    screen._fleet = MagicMock()
    img_ctrl = ConsoleImageController.__new__(ConsoleImageController)
    img_ctrl.app_instance = app
    img_ctrl._screen = screen
    img_ctrl._apply_deferred_h3_composer_draft_clears = MagicMock(return_value=False)
    screen._image = img_ctrl

    transcript_mod.attach_console_offscreen_callbacks(screen)
    # Trigger another settled edge while hidden to prove workspace invalidation fires live.
    state["in_flight"] = 1
    reconciler.seed_run_activity(runtime)
    state["in_flight"] = 0
    assert reconciler.reconcile_run_settled(runtime, mark_hidden=True) is True
    screen._workspace._invalidate_console_persisted_rows_cache.assert_called_once()

    guard.rollback_route("chat")
    screen._on_shell_route_guard_changed(guard.flipped_routes)
    assert refreeze_calls == [(screen, "run_settled")]
    assert reconciler.run_settled_while_hidden is False

    transcript_mod.detach_console_offscreen_callbacks(screen)
    state["in_flight"] = 1
    reconciler.seed_run_activity(runtime)
    state["in_flight"] = 0
    screen._workspace._invalidate_console_persisted_rows_cache.reset_mock()
    reconciler.reconcile_run_settled(runtime, mark_hidden=True)
    screen._workspace._invalidate_console_persisted_rows_cache.assert_not_called()


def test_slice2_session_settings_ensure_and_core_state_reconciler() -> None:
    """Slice 2: ensures blank session / missing settings respecting ordered resume, and runs core-state hooks."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_session_settings import (
        blank_console_session_settings,
    )

    reconciler = ConsoleOffscreenReconciler()
    core_calls: list[str] = []
    reconciler.register_core_state_reconciler(
        lambda: (_ for _ in ()).throw(RuntimeError("core hiccup"))
    )
    reconciler.register_core_state_reconciler(lambda: core_calls.append("ok"))

    store = ConsoleChatStore()
    defaults = blank_console_session_settings({})

    # Ordered resume pending (or raising) skips blank session creation.
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: defaults,
            ordered_resume_pending=lambda: True,
            mark_hidden=True,
        )
        is False
    )
    assert store.active_session_id is None
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: defaults,
            ordered_resume_pending=lambda: (_ for _ in ()).throw(RuntimeError("bad")),
            mark_hidden=True,
        )
        is False
    )
    assert store.active_session_id is None

    # Without pending ordered resume, reconcile_once creates an active session with defaults + runs core-state.
    res = reconciler.reconcile_once(
        store=store,
        registry=None,
        build_default_settings=lambda: defaults,
        ordered_resume_pending=lambda: False,
        mark_hidden=True,
    )
    assert res.session_settings_ensured is True
    assert res.core_state_reconciled is True
    assert res.any_work is True
    assert core_calls == ["ok"]
    assert store.active_session_id is not None
    active = next(
        (s for s in store.sessions() if s.id == store.active_session_id), None
    )
    assert active is not None and active.settings is not None

    # Second pass is a no-op for settings (already populated).
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: defaults,
            mark_hidden=True,
        )
        is False
    )

    # Active session with settings=None gets repaired via replace_session_settings.
    active.settings = None
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: defaults,
            mark_hidden=True,
        )
        is True
    )
    assert active.settings is not None


@pytest.mark.asyncio
async def test_slice2_poll_driver_seeds_active_run_on_flip_and_fires_settled() -> None:
    """Slice 2: a run already active before chat flips to Ratatui triggers run_settled when it finishes off-screen."""
    guard = ConsoleShellRouteGuard()
    reconciler = ConsoleOffscreenReconciler()
    settled: list[str] = []
    reconciler.register_run_settled_listener(lambda: settled.append("done"))

    busy = {"count": 1}
    runtime = SimpleNamespace(
        chat_controller=SimpleNamespace(
            run_state=SimpleNamespace(status=None),
            in_flight_run_count=lambda: busy["count"],
        ),
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )

    driver = ConsoleOffscreenPollDriver(
        route_guard=guard,
        reconciler=reconciler,
        read_store=lambda: None,
        read_registry=lambda: None,
        read_runtime=lambda: runtime,
        interval_seconds=0.02,
    )
    driver.start()
    try:
        # Flip chat while run is already active -> driver seeds active=True synchronously.
        guard.flip_route("chat")
        busy["count"] = 0
        for _ in range(30):
            if settled:
                break
            await asyncio.sleep(0.02)
        assert settled == ["done"]
        assert reconciler.run_settled_while_hidden is True
    finally:
        await driver.aclose()


@pytest.mark.asyncio
async def test_slice2_carbon_r1_races_isolation_generation_and_cross_thread_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Carbon R1 invariants: epoch race, unlocked listeners, phase isolation, default generation, and cross-thread rollback."""
    from tldw_chatbook.Chat.console_chat_store import (
        ConsoleChatStore,
        follows_saved_defaults,
    )
    from tldw_chatbook.Chat.console_session_settings import (
        blank_console_session_settings,
    )
    from tldw_chatbook.UI.Console_Modules import transcript as transcript_mod
    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    reconciler = ConsoleOffscreenReconciler()

    # 1. Epoch race: reset_run_activity_tracking() firing while reconcile_run_settled probes
    #    must prevent the stale active sample from committing and false-firing later.
    entered_probe = threading.Event()
    release_probe = threading.Event()

    def _blocking_in_flight() -> int:
        entered_probe.set()
        release_probe.wait(timeout=2.0)
        return 1

    racy_runtime = SimpleNamespace(
        chat_controller=SimpleNamespace(
            run_state=SimpleNamespace(status=None),
            in_flight_run_count=_blocking_in_flight,
        ),
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )
    t = threading.Thread(
        target=lambda: reconciler.reconcile_run_settled(racy_runtime, mark_hidden=True)
    )
    t.start()
    assert entered_probe.wait(timeout=2.0)
    reconciler.reset_run_activity_tracking()
    release_probe.set()
    t.join(timeout=2.0)
    assert reconciler._was_run_active is None

    # 2. run_settled listeners run OUTSIDE _reconcile_lock (can call reconcile_* without deadlock),
    #    and probe exceptions inside console_runtime_has_active_run never crash ticks.
    listener_reentered = {"ok": False}

    def _reentrant_listener() -> None:
        # Acquire _reconcile_lock from another thread would deadlock if held; verify non-blocking acquire!
        acquired = reconciler._reconcile_lock.acquire(blocking=False)
        if acquired:
            reconciler._reconcile_lock.release()
            listener_reentered["ok"] = True

    reconciler.register_run_settled_listener(_reentrant_listener)
    busy = {"v": 1}
    probe_rt = SimpleNamespace(
        chat_controller=SimpleNamespace(
            run_state=SimpleNamespace(status=None),
            in_flight_run_count=lambda: busy["v"],
            fleet_wake=SimpleNamespace(
                delivering_conversation_ids=lambda: (_ for _ in ()).throw(
                    RuntimeError("set changed size during iteration")
                )
            ),
        ),
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )
    reconciler.seed_run_activity(probe_rt)
    busy["v"] = 0
    assert reconciler.reconcile_run_settled(probe_rt, mark_hidden=True) is True
    assert listener_reentered["ok"] is True
    reconciler.unregister_run_settled_listener(_reentrant_listener)

    # Owner swap (rt1 active -> rt2 idle) and mark_hidden=False do not false-fire or mark hidden.
    reconciler.consume_run_settled_while_hidden()
    reconciler.consume_hidden_dirty()
    busy["v"] = 1
    reconciler.seed_run_activity(probe_rt)
    rt2 = SimpleNamespace(chat_controller=None, has_custodied_turns=lambda: False)
    assert reconciler.reconcile_run_settled(rt2, mark_hidden=False) is False
    assert reconciler.run_settled_while_hidden is False

    # 3. new_chat_default_generation > 0 preserved on off-screen blank session creation,
    #    dangling active_session_id and build_default_settings()->None are safe no-ops.
    store = ConsoleChatStore()
    defaults = blank_console_session_settings({})
    assert (
        reconciler.reconcile_active_session_settings(
            store, build_default_settings=lambda: None
        )
        is False
    )
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: defaults,
            read_default_generation=lambda: 7,
            mark_hidden=True,
        )
        is True
    )
    created = next(s for s in store.sessions() if s.id == store.active_session_id)
    assert created.new_chat_default_generation == 7
    assert follows_saved_defaults(store, created, 7) is True
    store.active_session_id = "dangling-missing-id"
    assert (
        reconciler.reconcile_active_session_settings(
            store, build_default_settings=lambda: defaults
        )
        is False
    )

    # 4. reconcile_once isolates phase failures: raising build_default_settings still runs run_settled & H3.
    settled_after_err: list[str] = []
    reconciler.register_run_settled_listener(lambda: settled_after_err.append("ok"))
    busy["v"] = 1
    reconciler.seed_run_activity(probe_rt)
    busy["v"] = 0
    store.active_session_id = None
    res = reconciler.reconcile_once(
        store=store,
        registry=None,
        runtime=probe_rt,
        build_default_settings=lambda: (_ for _ in ()).throw(RuntimeError("cfg err")),
        mark_hidden=True,
    )
    assert res.session_settings_ensured is False
    assert res.run_settled is True
    assert settled_after_err == ["ok"]

    # 5. Cross-thread rollback marshals on_shell_route_guard_changed via app.call_from_thread,
    #    and failed request_console_heap_refreeze retains run_settled_while_hidden for retry.
    marshaled: list[tuple[object, object]] = []
    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    app = SimpleNamespace(
        _shell_route_guard=guard,
        _console_offscreen_reconciler=reconciler,
        _thread_id=threading.get_ident(),
        call_from_thread=lambda fn, *a: marshaled.append((fn, a)),
    )

    class _TestScreen(ChatScreen):
        @property
        def app_instance(self):
            return app

        @property
        def _console_chat_store(self):
            return None

    screen = _TestScreen.__new__(_TestScreen)
    screen._console_chat_route_was_suppressed = True
    screen._console_transcript_poll_asked = False
    screen._console_transcript_poll_needed = MagicMock(return_value=False)
    screen._stop_console_transcript_sync_timer = MagicMock()
    screen._start_console_transcript_sync_timer = MagicMock()
    screen._message = MagicMock()
    screen._workspace = MagicMock()
    screen._fleet = MagicMock()
    img_ctrl = ConsoleImageController.__new__(ConsoleImageController)
    img_ctrl.app_instance = app
    img_ctrl._screen = screen
    img_ctrl._apply_deferred_h3_composer_draft_clears = MagicMock(return_value=False)
    screen._image = img_ctrl

    transcript_mod.attach_console_shell_route_guard(screen)
    # Off-thread rollback marshals instead of mutating timers off-loop.
    worker = threading.Thread(target=lambda: guard.rollback_route("chat"))
    worker.start()
    worker.join(timeout=2.0)
    assert len(marshaled) == 1
    assert marshaled[0][0] is transcript_mod.on_shell_route_guard_changed

    # If request_console_heap_refreeze raises, run_settled_while_hidden stays True!
    monkeypatch.setattr(
        transcript_mod,
        "request_console_heap_refreeze",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("timer failed")),
    )
    with pytest.raises(RuntimeError, match="timer failed"):
        transcript_mod.apply_console_offscreen_run_settled_catchup(screen)
    assert reconciler.run_settled_while_hidden is True

    # Replacing screen._workspace before detach still cleanly unregisters the ORIGINAL bound callback.
    orig_ws = screen._workspace
    screen._workspace = MagicMock()
    transcript_mod.detach_console_shell_route_guard(screen)
    orig_ws._invalidate_console_persisted_rows_cache.reset_mock()
    busy["v"] = 1
    reconciler.seed_run_activity(probe_rt)
    busy["v"] = 0
    reconciler.reconcile_run_settled(probe_rt, mark_hidden=True)
    orig_ws._invalidate_console_persisted_rows_cache.assert_not_called()

    # 6. AppConsoleShellBridge wires read_runtime -> run_settled end-to-end.
    bridge_guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    bridge_reconciler = ConsoleOffscreenReconciler()
    bridge_settled: list[str] = []
    bridge_reconciler.register_run_settled_listener(lambda: bridge_settled.append("bridge"))
    bridge_busy = {"v": 1}
    bridge_rt = SimpleNamespace(
        chat_store=None,
        chat_controller=SimpleNamespace(
            run_state=SimpleNamespace(status=None),
            in_flight_run_count=lambda: bridge_busy["v"],
        ),
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )
    bridge_app = SimpleNamespace(
        console_runtime=bridge_rt,
        _console_offscreen_reconciler=bridge_reconciler,
        served_canvas_control=None,
    )
    fake_bridge = SimpleNamespace(
        client=SimpleNamespace(host_identity=None),
        start=AsyncMock(),
        close=AsyncMock(),
        bind_buffer_handler=MagicMock(),
    )
    adapter = AppConsoleShellBridge(bridge_app, fake_bridge, bridge_guard, poll_interval=0.02)
    adapter._publisher = SimpleNamespace(attach=MagicMock(), aclose=AsyncMock())
    await adapter.start()
    try:
        bridge_busy["v"] = 0
        for _ in range(30):
            if bridge_settled:
                break
            await asyncio.sleep(0.02)
        assert bridge_settled == ["bridge"]
    finally:
        await adapter.close()


def test_slice3_stale_default_convergence_and_persona_invariant() -> None:
    """Slice 3: pristine active sessions converge onto fresh config defaults off-screen while preserving personas and user work."""
    from dataclasses import replace

    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleMessageRole,
        ConsoleWorkspaceContext,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_session_settings import (
        blank_console_session_settings,
    )

    reconciler = ConsoleOffscreenReconciler()
    store = ConsoleChatStore()
    cfg_v1 = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "openai_api": {"model": "gpt-4o-mini"},
    }
    cfg_v2 = {
        "chat_defaults": {"provider": "anthropic", "model": "claude-3-7-sonnet"},
        "anthropic_api": {"model": "claude-3-7-sonnet"},
    }

    # Creating a blank session aligns workspace_id with read_workspace_context().
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            build_default_settings=lambda: blank_console_session_settings(cfg_v1),
            read_default_generation=lambda: 2,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-project"
            ),
            mark_hidden=True,
        )
        is True
    )
    active = next(s for s in store.sessions() if s.id == store.active_session_id)
    assert active.workspace_id == "ws-project"
    assert active.new_chat_default_generation == 2
    assert active.settings is not None
    assert active.settings.provider == "openai"
    assert reconciler.consume_hidden_dirty() is True

    # Identical config is a no-op; read_app_config returning None is a safe no-op.
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            read_default_generation=lambda: 2,
            read_app_config=lambda: None,
            mark_hidden=True,
        )
        is False
    )
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            read_default_generation=lambda: 2,
            read_app_config=lambda: cfg_v1,
            mark_hidden=True,
        )
        is False
    )

    # Pristine session converges onto newly saved cfg_v2 defaults and marks hidden dirty.
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            read_default_generation=lambda: 2,
            read_app_config=lambda: cfg_v2,
            mark_hidden=True,
        )
        is True
    )
    assert active.settings.provider == "anthropic"
    assert active.settings.model == "claude-3-7-sonnet"
    assert reconciler.consume_hidden_dirty() is True

    # Second pass after convergence is a no-op.
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            read_default_generation=lambda: 2,
            read_app_config=lambda: cfg_v2,
            mark_hidden=True,
        )
        is False
    )

    # Generation bump excludes sessions created under an older explicit-default generation.
    assert (
        reconciler.reconcile_active_session_settings(
            store,
            read_default_generation=lambda: 3,
            read_app_config=lambda: cfg_v1,
            mark_hidden=True,
        )
        is False
    )
    assert active.settings.provider == "anthropic"

    # Persona session converges provider/model while preserving persona identity fields.
    persona_store = ConsoleChatStore()
    p_defaults = blank_console_session_settings(cfg_v1)
    p_settings = replace(
        p_defaults,
        system_prompt="You are Aria, the studio archivist.",
        character_label="Aria",
        persona_memory_mode="workspace",
    )
    p_session = persona_store.ensure_session(
        settings=p_settings,
        canonical_settings_baseline=p_settings,
    )
    p_session.assistant_kind = "persona"
    p_session.persona_memory_mode = "workspace"
    assert (
        reconciler.reconcile_active_session_settings(
            persona_store,
            read_default_generation=lambda: 0,
            read_app_config=lambda: cfg_v2,
            mark_hidden=True,
        )
        is True
    )
    assert p_session.settings is not None
    assert p_session.settings.provider == "anthropic"
    assert p_session.settings.model == "claude-3-7-sonnet"
    assert p_session.settings.system_prompt == "You are Aria, the studio archivist."
    assert p_session.settings.character_label == "Aria"
    assert p_session.settings.persona_memory_mode == "workspace"

    # Session with user work never converges off-screen.
    persona_store.append_message(
        p_session.id, role=ConsoleMessageRole.USER, content="hello"
    )
    assert (
        reconciler.reconcile_active_session_settings(
            persona_store,
            read_default_generation=lambda: 0,
            read_app_config=lambda: cfg_v1,
            mark_hidden=True,
        )
        is False
    )
    assert p_session.settings.provider == "anthropic"


def test_slice3_provider_workspace_and_agent_runtime_core_sync() -> None:
    """Slice 3: off-screen core sync updates workspace, provider selection, and agent_runtime gate with change detection."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleWorkspaceContext
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_session_settings import (
        blank_console_session_settings,
    )

    reconciler = ConsoleOffscreenReconciler()
    store = ConsoleChatStore()
    cfg: dict[str, object] = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "openai_api": {"model": "gpt-4o-mini"},
        "console": {"agent_runtime": True},
    }

    selection_updates: list[object] = []
    runtime_updates: list[tuple[bool, object]] = []
    bridge_a = object()
    bridge_b = object()

    class _FakeController:
        def __init__(self) -> None:
            self._agent_runtime_enabled = True
            self._agent_bridge = bridge_a

        def update_provider_selection(self, selection: object) -> None:
            selection_updates.append(selection)
            self.provider = selection.provider
            self.model = selection.explicit_model
            self.configured_model = selection.configured_model
            self.base_url = selection.base_url
            self.temperature = selection.temperature
            self.top_p = selection.top_p
            self.min_p = selection.min_p
            self.top_k = selection.top_k
            self.max_tokens = selection.max_tokens
            self.seed = selection.seed
            self.presence_penalty = selection.presence_penalty
            self.frequency_penalty = selection.frequency_penalty
            self.reasoning_effort = selection.reasoning_effort
            self.reasoning_summary = selection.reasoning_summary
            self.verbosity = selection.verbosity
            self.thinking_effort = selection.thinking_effort
            self.thinking_budget_tokens = selection.thinking_budget_tokens
            self.streaming = selection.streaming
            self.system_prompt = selection.system_prompt

        def update_agent_runtime(self, *, enabled: bool, bridge: object) -> None:
            runtime_updates.append((enabled, bridge))
            self._agent_runtime_enabled = enabled
            self._agent_bridge = bridge

    ctrl = _FakeController()
    runtime = SimpleNamespace(chat_controller=ctrl, agent_bridge=bridge_a)

    # Ordered resume pending (no active session) preserves store.workspace_context instead of clobbering.
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=runtime,
            read_app_config=lambda: cfg,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-registry"
            ),
            ordered_resume_pending=lambda: True,
            mark_hidden=True,
        )
        is True
    )
    assert store.workspace_context.active_workspace_id == "global"
    assert len(selection_updates) == 1
    assert ctrl.provider == "openai"
    assert runtime_updates == []  # already matched (True, bridge_a)

    # Second identical pass is a complete no-op.
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=runtime,
            read_app_config=lambda: cfg,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-registry"
            ),
            ordered_resume_pending=lambda: True,
            mark_hidden=True,
        )
        is False
    )
    assert len(selection_updates) == 1

    # Create a session bound to ws-session: per-session workspace wins over registry workspace.
    defaults = blank_console_session_settings(cfg)
    session = store.ensure_session(
        workspace_id="ws-session",
        settings=defaults,
        canonical_settings_baseline=defaults,
    )
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=runtime,
            read_app_config=lambda: cfg,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-registry"
            ),
            mark_hidden=True,
        )
        is True
    )
    assert store.workspace_context.active_workspace_id == "ws-session"

    # Flipping [console] agent_runtime to False and swapping bridge updates controller off-screen.
    cfg["console"] = {"agent_runtime": False}
    runtime.agent_bridge = bridge_b
    reconciler.consume_hidden_dirty()
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=runtime,
            read_app_config=lambda: cfg,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-registry"
            ),
            mark_hidden=True,
        )
        is True
    )
    assert runtime_updates == [(False, bridge_b)]
    assert ctrl._agent_runtime_enabled is False
    assert ctrl._agent_bridge is bridge_b
    assert reconciler.dirty_while_hidden is True

    # Dangling active_session_id and missing session settings are safe no-ops.
    session.settings = None
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store, runtime=runtime, read_app_config=lambda: cfg
        )
        is False
    )
    store.active_session_id = "missing-session"
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store, runtime=runtime, read_app_config=lambda: cfg
        )
        is False
    )

    # reconcile_once isolates provider_runtime errors so run_settled still runs.
    settled: list[str] = []
    reconciler.register_run_settled_listener(lambda: settled.append("ok"))
    busy = {"v": 1}
    rt_err = SimpleNamespace(
        chat_controller=SimpleNamespace(
            run_state=SimpleNamespace(status=None),
            in_flight_run_count=lambda: busy["v"],
        ),
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )
    reconciler.seed_run_activity(rt_err)
    busy["v"] = 0
    res = reconciler.reconcile_once(
        store=store,
        registry=None,
        runtime=rt_err,
        read_app_config=lambda: (_ for _ in ()).throw(RuntimeError("cfg read boom")),
        mark_hidden=True,
    )
    assert res.provider_runtime_synced is False
    assert res.run_settled is True
    assert settled == ["ok"]


@pytest.mark.asyncio
async def test_slice3_poll_driver_cold_config_warmup_and_backoff() -> None:
    """Slice 3: cold config triggers one coalesced off-loop warm-up and backs off when config stays cold."""
    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    reconciler = ConsoleOffscreenReconciler()
    warmup_calls = {"count": 0}
    started = threading.Event()
    release = threading.Event()
    still_cold = {"v": True}

    def _warm() -> None:
        warmup_calls["count"] += 1
        started.set()
        release.wait(timeout=2.0)

    driver = ConsoleOffscreenPollDriver(
        route_guard=guard,
        reconciler=reconciler,
        read_store=lambda: None,
        read_registry=lambda: None,
        is_app_config_cold=lambda: still_cold["v"],
        warm_app_config=_warm,
        interval_seconds=0.02,
    )
    driver.start()
    try:
        # Wait for the single coalesced off-loop warm-up to start; multiple poll ticks must not launch a second one.
        for _ in range(30):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        await asyncio.sleep(0.08)
        assert warmup_calls["count"] == 1

        # Release warm-up while config remains cold -> backoff prevents hot-looping on unparseable config.
        release.set()
        await asyncio.sleep(0.08)
        assert warmup_calls["count"] == 1
    finally:
        await driver.aclose()


@pytest.mark.asyncio
async def test_slice3_app_console_shell_bridge_wires_convergence_core_sync_and_workspace_memo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slice 3: AppConsoleShellBridge wires warm config, memoized workspace, ordered resume, convergence, and core sync."""
    from tldw_chatbook import config as tldw_config
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Navigation.pending_handoff_store import (
        ConsoleConversationResumeIntent,
        HandoffChannel,
        PendingHandoffStore,
    )
    from tldw_chatbook.Web_Server.external_shell_host import (
        AppConsoleShellBridge,
        _AppWorkspaceContextReader,
        _read_warm_console_app_config,
    )
    from tldw_chatbook.Workspaces import DEFAULT_WORKSPACE_ID

    # 1. _AppWorkspaceContextReader memoizes read-only get_active_workspace() by mutation_generation.
    ws_state = {"gen": 1, "active": SimpleNamespace(workspace_id="ws-alpha"), "calls": 0}

    class _FakeRegistry:
        @property
        def mutation_generation(self) -> int:
            return ws_state["gen"]

        def get_active_workspace(self):
            ws_state["calls"] += 1
            return ws_state["active"]

    ws_app = SimpleNamespace(workspace_registry_service=_FakeRegistry())
    reader = _AppWorkspaceContextReader(ws_app)
    assert reader.read().active_workspace_id == "ws-alpha"
    assert reader.read().active_workspace_id == "ws-alpha"
    assert ws_state["calls"] == 1
    ws_state["gen"] = 2
    ws_state["active"] = None
    assert reader.read().active_workspace_id == DEFAULT_WORKSPACE_ID
    assert ws_state["calls"] == 2

    # 2. _read_warm_console_app_config defers when disk-loaded cache is cold or locked, and reads fresh when warm.
    disk_app = SimpleNamespace(app_config={"general": {}, "logging": {}, "api_settings": {"default_api": "openai"}})
    monkeypatch.setattr(tldw_config, "_warm_config_cache_hit", lambda: None)
    assert _read_warm_console_app_config(disk_app) is None

    fresh_map = {"general": {}, "logging": {}, "api_settings": {"default_api": "anthropic"}}
    monkeypatch.setattr(tldw_config, "_warm_config_cache_hit", lambda: fresh_map)
    monkeypatch.setattr(tldw_config, "_settings_cache_hit", lambda _p: fresh_map)
    monkeypatch.setattr(tldw_config, "load_settings", lambda: fresh_map)
    assert _read_warm_console_app_config(disk_app) is fresh_map

    # 3. End-to-end AppConsoleShellBridge off-screen driver wiring.
    store = ConsoleChatStore()
    pending_handoffs = PendingHandoffStore()
    pending_handoffs.stage(
        HandoffChannel.CONSOLE_CONVERSATION_RESUME,
        ConsoleConversationResumeIntent(conversation_id="conv-123"),
    )
    bridge_obj = object()
    ctrl_updates: list[tuple[str, object]] = []

    class _FakeBridgeController:
        def __init__(self) -> None:
            self._agent_runtime_enabled = True
            self._agent_bridge = bridge_obj

        def update_provider_selection(self, selection: object) -> None:
            ctrl_updates.append(("selection", selection.provider))
            self.provider = selection.provider
            self.model = selection.explicit_model
            self.configured_model = selection.configured_model
            self.base_url = selection.base_url
            self.temperature = selection.temperature
            self.top_p = selection.top_p
            self.min_p = selection.min_p
            self.top_k = selection.top_k
            self.max_tokens = selection.max_tokens
            self.seed = selection.seed
            self.presence_penalty = selection.presence_penalty
            self.frequency_penalty = selection.frequency_penalty
            self.reasoning_effort = selection.reasoning_effort
            self.reasoning_summary = selection.reasoning_summary
            self.verbosity = selection.verbosity
            self.thinking_effort = selection.thinking_effort
            self.thinking_budget_tokens = selection.thinking_budget_tokens
            self.streaming = selection.streaming
            self.system_prompt = selection.system_prompt

        def update_agent_runtime(self, *, enabled: bool, bridge: object) -> None:
            ctrl_updates.append(("agent_runtime", enabled))
            self._agent_runtime_enabled = enabled
            self._agent_bridge = bridge

    ctrl = _FakeBridgeController()
    rt = SimpleNamespace(
        chat_store=store,
        chat_controller=ctrl,
        agent_bridge=bridge_obj,
        has_custodied_turns=lambda: False,
        change_review_coordinator=None,
    )
    app_cfg: dict[str, object] = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "openai_api": {"model": "gpt-4o-mini"},
        "console": {"agent_runtime": True},
    }
    ws_state["gen"] = 3
    ws_state["active"] = SimpleNamespace(workspace_id="ws-beta")
    bridge_app = SimpleNamespace(
        app_config=app_cfg,
        console_new_chat_default_generation=4,
        pending_handoffs=pending_handoffs,
        workspace_registry_service=_FakeRegistry(),
        console_runtime=rt,
        _console_offscreen_reconciler=ConsoleOffscreenReconciler(),
        served_canvas_control=None,
    )
    fake_bridge = SimpleNamespace(
        client=SimpleNamespace(host_identity=None),
        start=AsyncMock(),
        close=AsyncMock(),
        bind_buffer_handler=MagicMock(),
    )
    guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    adapter = AppConsoleShellBridge(bridge_app, fake_bridge, guard, poll_interval=0.02)
    adapter._publisher = SimpleNamespace(attach=MagicMock(), aclose=AsyncMock())

    # While CONSOLE_CONVERSATION_RESUME is pending, tick_once must NOT create an orphan blank session
    # and must keep store.workspace_context on "global".
    adapter._offscreen_poll_driver.tick_once()
    assert store.active_session_id is None
    assert store.workspace_context.active_workspace_id == "global"

    # Once the resume intent is cleared, tick_once creates the blank session in ws-beta with generation=4.
    pending_handoffs.clear_pending(HandoffChannel.CONSOLE_CONVERSATION_RESUME)
    res1 = adapter._offscreen_poll_driver.tick_once()
    assert res1.session_settings_ensured is True
    assert res1.provider_runtime_synced is True
    assert store.active_session_id is not None
    session = next(s for s in store.sessions() if s.id == store.active_session_id)
    assert session.workspace_id == "ws-beta"
    assert session.new_chat_default_generation == 4
    assert store.workspace_context.active_workspace_id == "ws-beta"
    assert ctrl.provider == "openai"

    # Mutating app_config (default provider + agent_runtime=False) converges pristine session and updates controller!
    app_cfg["chat_defaults"] = {"provider": "anthropic", "model": "claude-3-7-sonnet"}
    app_cfg["anthropic_api"] = {"model": "claude-3-7-sonnet"}
    app_cfg["console"] = {"agent_runtime": False}
    res2 = adapter._offscreen_poll_driver.tick_once()
    assert res2.session_settings_ensured is True
    assert res2.provider_runtime_synced is True
    assert session.settings is not None
    assert session.settings.provider == "anthropic"
    assert ctrl.provider == "anthropic"
    assert ctrl._agent_runtime_enabled is False


@pytest.mark.asyncio
async def test_slice3_neon_r1_fixes_policy_blocks_dual_cache_in_flight_spans_and_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every Neon R1 fix: staged_sources preservation, dual-cache warm-up, single-pass convergence,
    in-flight handoff claims, agent_bridge=None propagation, settings_revision_held spans, lock contention,
    TOCTOU guard, endpoint_policy/identity_session, and warm-up cancellation/exception backoff."""
    from tldw_chatbook import config as tldw_config
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleStagedSource,
        ConsoleWorkspaceContext,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
    from tldw_chatbook.Chat.console_session_settings import (
        blank_console_session_settings,
    )
    from tldw_chatbook.UI.Console_Modules.session import settings_revision_held
    from tldw_chatbook.UI.Navigation.pending_handoff_store import (
        ConsoleConversationResumeIntent,
        ConsoleFirstChatIntent,
        HandoffChannel,
        PendingHandoffStore,
    )
    from tldw_chatbook.Web_Server.external_shell_host import (
        AppConsoleShellBridge,
        _is_console_ordered_resume_pending,
        _read_warm_console_app_config,
        _warm_console_app_config,
    )

    reconciler = ConsoleOffscreenReconciler()

    # (a) Critical #1: staged_sources, has_policy_blocks, active_run_id, and handoff_id
    #     are preserved across off-screen ticks AND runtime staged evidence is projected + released.
    store = ConsoleChatStore()
    cfg_openai = {
        "chat_defaults": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "user_display_name": "Capt. Picard",
        },
        "openai_api": {"model": "gpt-4o-mini"},
        "console": {"agent_runtime": True},
    }
    defaults = blank_console_session_settings(cfg_openai)
    store.ensure_session(
        workspace_id="ws-target",
        settings=defaults,
        canonical_settings_baseline=defaults,
    )
    blocked_src = ConsoleStagedSource(
        source_id="doc-99",
        label="Other Workspace Secret",
        source_type="note",
        workspace_id="ws-other",
    )
    initial_ws = ConsoleWorkspaceContext(
        active_workspace_id="ws-target",
        staged_sources=(blocked_src,),
        active_run_id="run-42",
        handoff_id="hoff-7",
    )
    store.set_workspace_context(initial_ws)
    assert store.workspace_context.has_policy_blocks is True

    set_ws_calls: list[ConsoleWorkspaceContext] = []
    orig_set_ws = store.set_workspace_context

    def _spy_set_ws(ctx: ConsoleWorkspaceContext) -> None:
        set_ws_calls.append(ctx)
        orig_set_ws(ctx)

    monkeypatch.setattr(store, "set_workspace_context", _spy_set_ws)

    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-registry"
            ),
            mark_hidden=True,
        )
        is False
    )
    assert set_ws_calls == []  # No spurious workspace_changed invalidation
    assert store.workspace_context == initial_ws
    assert store.workspace_context.has_policy_blocks is True

    # Runtime-owned staged evidence launch projects into staged_sources and clears on release (rev > 0, launch=None).
    launch = ConsoleLiveWorkLaunch(
        source="library",
        title="Cross-Workspace Brief",
        payload={"workspace_id": "ws-other", "source_id": "brief-1"},
    )
    evidence_state: dict[str, object] = {"launch": launch, "rev": 1}
    ev_runtime = SimpleNamespace(
        chat_controller=None,
        snapshot_console_staged_evidence=lambda _sid=None: (
            evidence_state["launch"],
            evidence_state["rev"],
            None,
        ),
    )
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=ev_runtime,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-target"
            ),
        )
        is True
    )
    assert len(store.workspace_context.staged_sources) == 1
    assert store.workspace_context.staged_sources[0].source_id == "brief-1"
    assert store.workspace_context.has_policy_blocks is True
    assert store.workspace_context.active_run_id == "run-42"
    assert store.workspace_context.handoff_id == "hoff-7"

    # Explicit release on runtime clears staged_sources while keeping active_run_id/handoff_id.
    evidence_state["launch"] = None
    evidence_state["rev"] = 2
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=ev_runtime,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-target"
            ),
        )
        is True
    )
    assert store.workspace_context.staged_sources == ()
    assert store.workspace_context.active_run_id == "run-42"

    # Switching off-screen from Session A (with runtime staged launch) to Session B (never
    # staged, returning (None, 0, None)) clears staged_sources instead of leaking A -> B,
    # whereas a raising snapshot probe still preserves prev_ws.staged_sources.
    sess_a_id = store.active_session_id
    sess_b = store.create_session(
        workspace_id="ws-b",
        settings=defaults,
        canonical_settings_baseline=defaults,
        activate=False,
    )
    by_session = {sess_a_id: (launch, 1, None), sess_b.id: (None, 0, None)}
    multi_rt = SimpleNamespace(
        chat_controller=None,
        snapshot_console_staged_evidence=lambda sid=None: by_session.get(
            sid, (None, 0, None)
        ),
    )
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=multi_rt,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-target"
            ),
        )
        is True
    )
    assert len(store.workspace_context.staged_sources) == 1
    assert store.workspace_context.has_policy_blocks is True

    # Probe error preserves prev_ws.staged_sources safely.
    err_rt = SimpleNamespace(
        chat_controller=None,
        snapshot_console_staged_evidence=lambda _sid=None: (_ for _ in ()).throw(
            RuntimeError("probe err")
        ),
    )
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=err_rt,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-target"
            ),
        )
        is False
    )
    assert len(store.workspace_context.staged_sources) == 1

    # Switch to Session B whose runtime snapshot is (None, 0, None): staged_sources must clear.
    store.switch_session(sess_b.id)
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            store,
            runtime=multi_rt,
            read_app_config=lambda: cfg_openai,
            read_workspace_context=lambda: ConsoleWorkspaceContext(
                active_workspace_id="ws-b"
            ),
        )
        is True
    )
    assert store.workspace_context.active_workspace_id == "ws-b"
    assert store.workspace_context.staged_sources == ()
    assert store.workspace_context.has_policy_blocks is False

    # (b) Critical #2: _warm_console_app_config warms BOTH _CONFIG_CACHE and _SETTINGS_CACHE,
    #     and _read_warm_console_app_config returns _settings_cache_hit directly & defers under lock contention.
    warm_calls: list[str] = []
    monkeypatch.setattr(
        tldw_config,
        "load_cli_config_and_ensure_existence",
        lambda: warm_calls.append("cli") or {},
    )
    monkeypatch.setattr(
        tldw_config,
        "load_settings",
        lambda: warm_calls.append("settings") or {},
    )
    _warm_console_app_config()
    assert warm_calls == ["cli", "settings"]

    disk_app = SimpleNamespace(
        app_config={"general": {}, "logging": {}, "chat_defaults": {"provider": "openai"}}
    )
    fresh_settings = {
        "general": {},
        "logging": {},
        "chat_defaults": {"provider": "anthropic"},
    }
    # Even if load_settings() would raise if invoked, warm hit returns _settings_cache_hit directly.
    monkeypatch.setattr(tldw_config, "_warm_config_cache_hit", lambda: fresh_settings)
    monkeypatch.setattr(
        tldw_config, "_settings_cache_hit", lambda _p: fresh_settings
    )
    monkeypatch.setattr(
        tldw_config,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("must not call load_settings on warm hit")),
    )
    assert _read_warm_console_app_config(disk_app) is fresh_settings

    # Contended _settings_rebuild_lock() on another thread causes immediate non-blocking None return.
    lock_held = threading.Event()
    release_lock = threading.Event()
    rebuild_lock = tldw_config._settings_rebuild_lock()

    def _hold_lock() -> None:
        with rebuild_lock:
            lock_held.set()
            release_lock.wait(timeout=2.0)

    holder = threading.Thread(target=_hold_lock)
    holder.start()
    assert lock_held.wait(timeout=2.0)
    try:
        assert _read_warm_console_app_config(disk_app) is None
    finally:
        release_lock.set()
        holder.join(timeout=2.0)

    # (c) Important #3 & #6: single-pass blank-session creation + immediate convergence onto fresh config
    #     AND settings_revision_held honors off-screen convergence spans (including merged in-screen + off-screen).
    cfg_anthropic = {
        "chat_defaults": {"provider": "anthropic", "model": "claude-3-7-sonnet"},
        "anthropic_api": {"model": "claude-3-7-sonnet"},
    }
    sp_store = ConsoleChatStore()
    sp_reconciler = ConsoleOffscreenReconciler()
    assert (
        sp_reconciler.reconcile_active_session_settings(
            sp_store,
            build_default_settings=lambda: blank_console_session_settings(cfg_openai),
            read_app_config=lambda: cfg_anthropic,
            mark_hidden=True,
        )
        is True
    )
    sp_session = next(s for s in sp_store.sessions() if s.id == sp_store.active_session_id)
    assert sp_session.settings is not None
    assert sp_session.settings.provider == "anthropic"
    assert sp_session.settings.model == "claude-3-7-sonnet"

    rev_before = sp_store.session_settings_revision(sp_session.id)
    assert (
        sp_reconciler.reconcile_active_session_settings(
            sp_store,
            read_app_config=lambda: cfg_openai,
            mark_hidden=True,
        )
        is True
    )
    rev_after = sp_store.session_settings_revision(sp_session.id)
    assert rev_after > rev_before
    # Contiguous span merged creation-time convergence (0 -> 1) with second convergence (1 -> 2).
    assert sp_reconciler.default_convergence_span(sp_session.id) == (0, rev_after)
    fake_session_ctrl = SimpleNamespace(
        _default_convergences={},
        app_instance=SimpleNamespace(_console_offscreen_reconciler=sp_reconciler),
    )
    assert settings_revision_held(fake_session_ctrl, sp_store, sp_session.id, 0) is True
    assert settings_revision_held(fake_session_ctrl, sp_store, sp_session.id, rev_before) is True
    # After a real user edit bumps revision past the convergence span, older revisions are NOT held.
    sp_store.replace_session_settings(
        sp_session.id,
        blank_console_session_settings(cfg_anthropic),
        mark_user_work=True,
    )
    assert settings_revision_held(fake_session_ctrl, sp_store, sp_session.id, rev_before) is False

    # Contiguous and non-contiguous (in_screen, offscreen) convergence span merging.
    merge_store = SimpleNamespace(session_settings_revision=lambda _sid: 3)
    contiguous_reconciler = ConsoleOffscreenReconciler()
    contiguous_reconciler._record_default_convergence_span("s-merge", 1, 3)
    contiguous_ctrl = SimpleNamespace(
        _default_convergences={"s-merge": (0, 1)},
        app_instance=SimpleNamespace(_console_offscreen_reconciler=contiguous_reconciler),
    )
    assert settings_revision_held(contiguous_ctrl, merge_store, "s-merge", 0) is True
    assert settings_revision_held(contiguous_ctrl, merge_store, "s-merge", 2) is True

    disjoint_reconciler = ConsoleOffscreenReconciler()
    disjoint_reconciler._record_default_convergence_span("s-gap", 2, 3)
    disjoint_ctrl = SimpleNamespace(
        _default_convergences={"s-gap": (0, 1)},
        app_instance=SimpleNamespace(_console_offscreen_reconciler=disjoint_reconciler),
    )
    assert settings_revision_held(disjoint_ctrl, merge_store, "s-gap", 0) is False
    assert settings_revision_held(disjoint_ctrl, merge_store, "s-gap", 2) is True

    # (d) Important #4: in_flight CONSOLE_CONVERSATION_RESUME claim, CONSOLE_FIRST_CHAT, and character target.
    handoffs = PendingHandoffStore()
    handoffs.stage(
        HandoffChannel.CONSOLE_CONVERSATION_RESUME,
        ConsoleConversationResumeIntent(conversation_id="conv-in-flight"),
    )
    claim = handoffs.claim(HandoffChannel.CONSOLE_CONVERSATION_RESUME)
    assert claim is not None
    assert handoffs.has_pending(HandoffChannel.CONSOLE_CONVERSATION_RESUME) is False
    assert handoffs.has_pending_or_in_flight(HandoffChannel.CONSOLE_CONVERSATION_RESUME) is True
    h_app = SimpleNamespace(pending_handoffs=handoffs, screen_stack=[])
    assert _is_console_ordered_resume_pending(h_app) is True
    handoffs.acknowledge(claim)
    assert _is_console_ordered_resume_pending(h_app) is False

    handoffs.stage(
        HandoffChannel.CONSOLE_FIRST_CHAT,
        ConsoleFirstChatIntent(
            session_id="sess-1", provider="openai", model="gpt-4o", config_revision=1
        ),
    )
    assert _is_console_ordered_resume_pending(h_app) is True
    handoffs.clear_pending(HandoffChannel.CONSOLE_FIRST_CHAT)
    h_app.screen_stack = [SimpleNamespace(_pending_character_conversation_target="char-9")]
    assert _is_console_ordered_resume_pending(h_app) is True

    # (e) Important #5: runtime.agent_bridge = None teardown propagates to controller.
    old_bridge = object()
    teardown_calls: list[tuple[bool, object]] = []
    td_ctrl = SimpleNamespace(
        _agent_runtime_enabled=True,
        _agent_bridge=old_bridge,
        update_provider_selection=lambda _sel: None,
        update_agent_runtime=lambda *, enabled, bridge: (
            teardown_calls.append((enabled, bridge)),
            setattr(td_ctrl, "_agent_runtime_enabled", enabled),
            setattr(td_ctrl, "_agent_bridge", bridge),
        ),
    )
    td_runtime = SimpleNamespace(chat_controller=td_ctrl, agent_bridge=None)
    td_store = ConsoleChatStore()
    td_store.ensure_session(settings=defaults, canonical_settings_baseline=defaults)
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            td_store, runtime=td_runtime, read_app_config=lambda: cfg_openai
        )
        is True
    )
    assert teardown_calls == [(True, None)]
    assert td_ctrl._agent_bridge is None

    # Also verify AppConsoleShellBridge._offscreen_poll_driver propagates runtime.agent_bridge = None.
    td_ctrl2 = SimpleNamespace(
        _agent_runtime_enabled=True,
        _agent_bridge=old_bridge,
        update_provider_selection=lambda _sel: None,
        update_agent_runtime=lambda *, enabled, bridge: (
            setattr(td_ctrl2, "_agent_runtime_enabled", enabled),
            setattr(td_ctrl2, "_agent_bridge", bridge),
        ),
    )
    td_app = SimpleNamespace(
        app_config=cfg_openai,
        console_runtime=SimpleNamespace(
            chat_store=td_store, chat_controller=td_ctrl2, agent_bridge=None
        ),
        _console_offscreen_reconciler=ConsoleOffscreenReconciler(),
        served_canvas_control=None,
    )
    td_adapter = AppConsoleShellBridge(
        td_app,
        SimpleNamespace(
            client=SimpleNamespace(host_identity=None),
            start=AsyncMock(),
            close=AsyncMock(),
            bind_buffer_handler=MagicMock(),
        ),
        ConsoleShellRouteGuard(frozenset({"chat"})),
        poll_interval=0.05,
    )
    td_adapter._offscreen_poll_driver.tick_once()
    assert td_ctrl2._agent_bridge is None

    # (f) TOCTOU guard: concurrent user edit during read_app_config() aborts convergence cleanly.
    toctou_store = ConsoleChatStore()
    toctou_session = toctou_store.ensure_session(
        settings=defaults, canonical_settings_baseline=defaults
    )
    user_edited = blank_console_session_settings(
        {"chat_defaults": {"provider": "mistral", "model": "mistral-large"}}
    )

    def _racy_read_cfg():
        toctou_store.replace_session_settings(
            toctou_session.id, user_edited, mark_user_work=True
        )
        return cfg_anthropic

    assert (
        reconciler.reconcile_active_session_settings(
            toctou_store, read_app_config=_racy_read_cfg, mark_hidden=True
        )
        is False
    )
    assert toctou_session.settings is not None
    assert toctou_session.settings.provider == "mistral"

    # (g) Identity session + global_user_name derived from already-read app_config + endpoint_policy.
    from tldw_chatbook.Chat.console_chat_models import ConsoleEndpointProvenance
    from tldw_chatbook.Chat.console_session_endpoint_policy import (
        ConsoleEphemeralEndpointPolicy,
    )

    id_store = ConsoleChatStore()
    id_session = id_store.ensure_session(
        settings=defaults, canonical_settings_baseline=defaults
    )
    id_session.assistant_kind = "character"
    id_session.character_name = "Data"
    id_session.character_system_template = "Greet {{user}} warmly."
    id_session.ephemeral_endpoint_policy = ConsoleEphemeralEndpointPolicy(
        provider=defaults.provider,
        model=defaults.model,
        base_url="http://127.0.0.1:8080/v1",
    )
    captured_selections: list[object] = []
    id_ctrl = SimpleNamespace(
        _agent_runtime_enabled=True,
        _agent_bridge=None,
        update_provider_selection=lambda sel: captured_selections.append(sel),
        update_agent_runtime=lambda *, enabled, bridge: None,
    )
    assert (
        reconciler.reconcile_provider_and_runtime_state(
            id_store, controller=id_ctrl, read_app_config=lambda: cfg_openai
        )
        is True
    )
    assert len(captured_selections) == 1
    assert "Capt. Picard" in captured_selections[0].system_prompt
    assert (
        captured_selections[0].endpoint_provenance
        is ConsoleEndpointProvenance.EPHEMERAL_SESSION
    )
    assert captured_selections[0].configured_endpoint_fallback_allowed is False

    # (h) Warm-up exception backoff + clean cancellation on rollback/aclose.
    fail_calls = {"n": 0}
    driver_guard = ConsoleShellRouteGuard(frozenset({"chat"}))
    driver = ConsoleOffscreenPollDriver(
        route_guard=driver_guard,
        reconciler=ConsoleOffscreenReconciler(),
        read_store=lambda: None,
        read_registry=lambda: None,
        is_app_config_cold=lambda: True,
        warm_app_config=lambda: (
            fail_calls.__setitem__("n", fail_calls["n"] + 1),
            (_ for _ in ()).throw(RuntimeError("parse error")),
        ),
        interval_seconds=0.02,
    )
    driver.start()
    try:
        await asyncio.sleep(0.08)
        assert fail_calls["n"] == 1
        driver_guard.rollback_route("chat")
        await asyncio.sleep(0.02)
        assert driver.is_polling is False
    finally:
        await driver.aclose()
    assert driver._config_warmup_backoff_until == 0.0


