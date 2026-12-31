"""Tests for Console audio notification runtime, controller, and interrupt integration (ADR-383)."""

from __future__ import annotations

import ast
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from Tests.Chat.console_interrupt_test_bindings import (
    make_interrupt_host as InterruptRoundHost,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunState,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_runtime import (
    CONSOLE_VIEW_HOOK_SLOTS,
    ConsoleRuntime,
    is_console_audio_busy,
)


class _FakeApp:
    """Minimal app stand-in supporting bell, thread marshalling, and focus flags."""

    def __init__(
        self,
        *,
        headless: bool = False,
        app_focus: bool = True,
        thread_id: int | None = None,
    ) -> None:
        self.is_headless = headless
        self.app_focus = app_focus
        self._thread_id = threading.get_ident() if thread_id is None else thread_id
        self.bells = 0
        self.bell_via_marshal = 0
        self.app_config: dict[str, object] = {}

    def call_from_thread(self, fn, *args, **kwargs):
        bells_before = self.bells
        result = fn(*args, **kwargs)
        if self.bells > bells_before:
            self.bell_via_marshal += 1
        return result

    def bell(self) -> None:
        self.bells += 1


class _FakeDispatcher:
    """Deterministic stand-in for ConsoleAudioNotificationDispatcher."""

    def __init__(self, *, played: bool = True) -> None:
        self.calls: list[dict[str, object]] = []
        self.shutdown_calls = 0
        self._played = played

    def notify(
        self,
        kind: str,
        *,
        settings,
        bell_callback=None,
        is_headless: bool = False,
    ):
        self.calls.append(
            {
                "kind": kind,
                "settings": settings,
                "bell_callback": bell_callback,
                "is_headless": is_headless,
            }
        )
        return SimpleNamespace(
            played=self._played,
            backend=settings.mode,
            reason="dispatched" if self._played else "skipped",
            message="ok",
        )

    def shutdown(self, timeout: float = 1.0) -> None:
        self.shutdown_calls += 1


def _patch_audio_config(
    monkeypatch,
    audio_cfg: dict[str, object] | None,
    *,
    interrupt_bell: bool = True,
    env: str | None = None,
) -> None:
    """Patch both config.get_cli_setting and controller.get_cli_setting + env var."""
    import tldw_chatbook.Chat.console_chat_controller as ccc
    import tldw_chatbook.config as config_mod

    if env is None:
        monkeypatch.delenv("TLDW_CONSOLE_AUDIO_NOTIFICATIONS", raising=False)
    else:
        monkeypatch.setenv("TLDW_CONSOLE_AUDIO_NOTIFICATIONS", env)
    monkeypatch.delenv("TLDW_CONSOLE_INTERRUPT_BELL", raising=False)

    def _fake_get_cli_setting(section: str, key: str = None, default=None):
        if section == "console" and key == "audio_notifications":
            return audio_cfg
        if section == "console" and key == "interrupt_bell":
            return interrupt_bell
        return default

    monkeypatch.setattr(config_mod, "get_cli_setting", _fake_get_cli_setting)
    monkeypatch.setattr(ccc, "get_cli_setting", _fake_get_cli_setting)


def _make_runtime_and_controller(
    *,
    app: _FakeApp | None = None,
    attached: bool = True,
    view_visible: bool | None = True,
    dispatcher: _FakeDispatcher | None = None,
):
    """Build a ConsoleRuntime + ensured ConsoleChatController wired for audio tests."""
    app_obj = app if app is not None else _FakeApp()
    runtime = ConsoleRuntime(app_obj, canvas_enabled_reader=lambda: False)
    if dispatcher is not None:
        runtime._audio_notification_dispatcher = dispatcher
    store = ConsoleChatStore()
    runtime.set_chat_store(store)
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=None,
    )
    if attached:
        view = SimpleNamespace(
            app=app_obj,
            _console_dictation_state="idle",
            _console_realtime=None,
            console_view_hooks=lambda: {},
        )
        runtime.view = view
        controller.set_pending_approval = lambda payload: None
        controller.park_pending_approval = lambda session_id: None
    else:
        runtime.view = None
        controller.set_pending_approval = None
        controller.park_pending_approval = None
    controller._interrupt_host.view_visible = view_visible
    return runtime, controller, app_obj


# ---------------------------------------------------------------------------
# 1. Background tab COMPLETED / FAILED fires run_finished / run_failed
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_background_tab_completed_and_failed_fire_once_without_disturbing_toasts(
    monkeypatch,
) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "unfocused"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=True, view_visible=True, dispatcher=dispatcher
    )
    outcomes: list[tuple[str, ConsoleRunStatus]] = []
    controller.notify_run_outcome = lambda sid, status: outcomes.append((sid, status))

    active = controller.store.ensure_session().id
    bg_ok = controller.new_session().id
    bg_fail = controller.new_session().id
    controller.store.switch_session(active)

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "working"), session_id=bg_ok
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=bg_ok
    )
    # Defensive duplicate terminal stamp must NOT re-fire.
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=bg_ok
    )

    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "working"), session_id=bg_fail
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "boom"), session_id=bg_fail
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.FAILED, "boom"), session_id=bg_fail
    )

    assert [c["kind"] for c in dispatcher.calls] == ["run_finished", "run_failed"]
    assert outcomes == [
        (bg_ok, ConsoleRunStatus.COMPLETED),
        (bg_fail, ConsoleRunStatus.FAILED),
    ]


# ---------------------------------------------------------------------------
# 2. Active tab focus gating + always policy + headless + bell thread safety
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_active_tab_focus_policy_gating(monkeypatch) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "unfocused"})
    dispatcher = _FakeDispatcher()
    app = _FakeApp(app_focus=True)
    runtime, controller, _ = _make_runtime_and_controller(
        app=app, attached=True, view_visible=True, dispatcher=dispatcher
    )
    active = controller.store.ensure_session().id

    # Visible Console + focused terminal -> silent.
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=active
    )
    assert dispatcher.calls == []

    # Another screen / modal covers Console -> view_visible=False -> fires.
    controller._interrupt_host.view_visible = False
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=active
    )
    assert [c["kind"] for c in dispatcher.calls] == ["run_finished"]

    # Console visible again, terminal window blurred -> app_focus=False -> fires.
    controller._interrupt_host.view_visible = True
    app.app_focus = False
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=active
    )
    assert [c["kind"] for c in dispatcher.calls] == ["run_finished", "run_finished"]

    # Console detached (runtime.view is None), app_focus=True -> fires.
    app.app_focus = True
    saved_view = runtime.view
    runtime.view = None
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=active
    )
    assert len(dispatcher.calls) == 3

    # Attached & focused, but focus_policy="always" -> fires.
    runtime.view = saved_view
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "done"), session_id=active
    )
    assert len(dispatcher.calls) == 4


@pytest.mark.unit
def test_headless_skips_and_bell_callback_marshals_off_ui_thread(monkeypatch) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    headless_dispatcher = _FakeDispatcher()
    headless_runtime, _ctrl, _app = _make_runtime_and_controller(
        app=_FakeApp(headless=True),
        attached=False,
        view_visible=False,
        dispatcher=headless_dispatcher,
    )
    assert headless_runtime.handle_console_audio_event("run_finished", "s1") is False
    assert headless_dispatcher.calls == []

    # Verify UI-thread-safe bell_callback: direct on UI thread, marshalled from worker.
    dispatcher = _FakeDispatcher()
    app = _FakeApp(headless=False)
    runtime, _ctrl2, _ = _make_runtime_and_controller(
        app=app, attached=False, view_visible=False, dispatcher=dispatcher
    )
    assert runtime.handle_console_audio_event("run_finished", "s1") is True
    bell_cb = dispatcher.calls[0]["bell_callback"]
    assert callable(bell_cb)

    # Calling on the UI thread calls app.bell() directly (not call_from_thread).
    bell_cb()
    assert app.bells == 1
    assert app.bell_via_marshal == 0

    # Calling from a worker thread marshals through app.call_from_thread(app.bell).
    worker_errors: list[BaseException] = []

    def _worker() -> None:
        try:
            bell_cb()
        except BaseException as exc:  # noqa: BLE001
            worker_errors.append(exc)

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(timeout=2.0)
    assert worker_errors == []
    assert app.bells == 2
    assert app.bell_via_marshal == 1


# ---------------------------------------------------------------------------
# 3. STOPPED never fires, nor BLOCKED without a response to recover
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_stopped_blocked_and_idle_never_fire(monkeypatch) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=True, view_visible=False, dispatcher=dispatcher
    )
    active = controller.store.ensure_session().id
    bg = controller.new_session().id
    controller.store.switch_session(active)

    for sid in (active, bg):
        for terminal in (
            ConsoleRunStatus.STOPPED,
            ConsoleRunStatus.BLOCKED,
            ConsoleRunStatus.IDLE,
        ):
            controller._set_run_state(
                ConsoleRunState(ConsoleRunStatus.STREAMING, "run"), session_id=sid
            )
            controller._set_run_state(
                ConsoleRunState(terminal, "ended"), session_id=sid
            )

    assert dispatcher.calls == []


# ---------------------------------------------------------------------------
# 4. Queued prompt chain coalesces to one run_finished at chain terminal
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_queued_prompt_chain_coalesces_to_single_terminal_audio_event(
    monkeypatch,
) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=True, view_visible=True, dispatcher=dispatcher
    )
    active = controller.store.ensure_session().id
    bg = controller.new_session().id
    controller.store.switch_session(active)

    # Simulate an active prompt queue chain suppressing intermediate completions.
    eligible_by_session = {active: False, bg: False}
    monkeypatch.setattr(
        controller,
        "activity_for",
        lambda sid: SimpleNamespace(
            terminal_notification_eligible=eligible_by_session.get(sid, True)
        ),
    )

    for sid in (active, bg):
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "turn 1"), session_id=sid
        )
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED, "turn 1 done"), session_id=sid
        )
    assert dispatcher.calls == []

    # Queue chain finishes: eligibility flips True and _publish_queue_chain_terminal fires once.
    eligible_by_session[active] = True
    eligible_by_session[bg] = True
    controller._publish_queue_chain_terminal(active, ConsoleRunStatus.COMPLETED, "out-1")
    controller._publish_queue_chain_terminal(bg, ConsoleRunStatus.FAILED, "out-2")
    controller._publish_queue_chain_terminal(bg, ConsoleRunStatus.STOPPED, "out-3")

    assert [c["kind"] for c in dispatcher.calls] == ["run_finished", "run_failed"]


# ---------------------------------------------------------------------------
# 5. Interrupt rounds mapping, stale/revoked suppression, 3-arg compatibility
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("round_kind", "expected_audio_kind"),
    [
        ("question", "ask_user"),
        ("approval", "needs_approval"),
        ("skill_install", "needs_approval"),
        ("skill_script", "needs_approval"),
        ("worktree_merge", "needs_approval"),
        ("chat_create", "needs_approval"),
    ],
)
def test_interrupt_round_kinds_map_correctly(
    monkeypatch, round_kind: str, expected_audio_kind: str
) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=True, view_visible=True, dispatcher=dispatcher
    )
    session_id = controller.store.ensure_session().id

    if round_kind in controller._interrupt_host.registries:
        with controller._interrupt_host.lock:
            controller._interrupt_host.registries[round_kind]["r1"] = {
                "event": threading.Event(),
                "session_id": session_id,
                "revoked": False,
            }
        controller.on_pending_rounds_changed(
            1, round_kind, True, session_id=session_id, round_id="r1"
        )
    else:
        # chat_create uses a non-host registry; also verify round_id=None path with live round.
        with controller._interrupt_host.lock:
            controller._interrupt_host.registries["approval"]["r-live"] = {
                "event": threading.Event(),
                "session_id": session_id,
            }
        controller.on_pending_rounds_changed(
            1, round_kind, True, session_id=session_id, round_id=None
        )

    assert [c["kind"] for c in dispatcher.calls] == [expected_audio_kind]


@pytest.mark.unit
def test_interrupt_round_suppresses_stale_and_revoked_round_ids(monkeypatch) -> None:
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    session_id = controller.store.ensure_session().id

    # Register another live round so pending_total() > 0 while checking stale/revoked IDs.
    with controller._interrupt_host.lock:
        controller._interrupt_host.registries["question"]["r-other"] = {
            "event": threading.Event(),
            "session_id": session_id,
            "revoked": False,
        }
        controller._interrupt_host.registries["question"]["r-revoked"] = {
            "event": threading.Event(),
            "session_id": session_id,
            "revoked": True,
        }

    # Stale round_id (already popped) -> suppressed.
    controller.on_pending_rounds_changed(
        2, "question", True, session_id=session_id, round_id="r-gone"
    )
    # Revoked round_id -> suppressed.
    controller.on_pending_rounds_changed(
        2, "question", True, session_id=session_id, round_id="r-revoked"
    )
    # Teardown (raised=False) -> never fires.
    controller.on_pending_rounds_changed(
        2, "question", False, session_id=session_id, round_id="r-other"
    )
    assert dispatcher.calls == []

    # Live round_id -> fires.
    controller.on_pending_rounds_changed(
        2, "question", True, session_id=session_id, round_id="r-other"
    )
    assert [c["kind"] for c in dispatcher.calls] == ["ask_user"]


@pytest.mark.unit
def test_run_round_forwards_session_and_round_id_and_keeps_3arg_doubles_working(
    monkeypatch,
) -> None:
    # 1. Legacy 3-arg test double stays unbroken via TypeError fallback.
    seen_3arg: list[tuple[int, str, bool]] = []

    class _LegacySeams:
        app = _FakeApp()
        store = ConsoleChatStore()
        set_pending_approval = None
        park_pending_approval = None

        @staticmethod
        def _is_session_cancelled(session_id, *, cancel_event=None, visit_event=None):
            return False

        @staticmethod
        def on_pending_rounds_changed(total, kind, raised):
            seen_3arg.append((total, kind, raised))

    host = InterruptRoundHost(_LegacySeams())
    state = {"event": threading.Event(), "session_id": "s1"}
    state["event"].set()
    host.run_round(
        "question",
        "r-legacy",
        {"round_id": "r-legacy", "session_id": "s1"},
        state,
        session_id="s1",
        owning_session_id="s1",
        deadline=None,
        is_parked=False,
    )
    assert seen_3arg == [(1, "question", True), (0, "question", False)]

    # 2. Full controller run_round delivers owning_session_id & round_id to audio hook.
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "unfocused"})
    dispatcher = _FakeDispatcher()
    _runtime, controller, _app = _make_runtime_and_controller(
        attached=True, view_visible=True, dispatcher=dispatcher
    )
    active = controller.store.ensure_session().id
    bg = controller.new_session().id
    controller.store.switch_session(active)

    bg_state = {"event": threading.Event(), "session_id": bg}
    orig_notify = dispatcher.notify

    def _notify_and_resolve(*args, **kwargs):
        res = orig_notify(*args, **kwargs)
        bg_state["event"].set()
        return res

    dispatcher.notify = _notify_and_resolve  # type: ignore[method-assign]
    failsafe = threading.Timer(1.0, bg_state["event"].set)
    failsafe.start()
    try:
        controller._interrupt_host.run_round(
            "question",
            "r-bg",
            {"round_id": "r-bg", "session_id": bg},
            bg_state,
            session_id=bg,
            owning_session_id=bg,
            deadline=None,
            is_parked=True,
        )
    finally:
        failsafe.cancel()
    # Background tab round fires ask_user even when Console is visible & focused.
    assert [c["kind"] for c in dispatcher.calls] == ["ask_user"]


# ---------------------------------------------------------------------------
# 6. Legacy interrupt_bell suppression & preservation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_legacy_interrupt_bell_suppressed_when_audio_enabled_and_preserved_when_disabled(
    monkeypatch,
) -> None:
    # A. audio_notifications enabled, ask_user=False -> NO legacy bell and NO audio chime.
    _patch_audio_config(
        monkeypatch,
        {"enabled": True, "mode": "chime", "ask_user": False},
        interrupt_bell=True,
    )
    dispatcher = _FakeDispatcher()
    _runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    with controller._interrupt_host.lock:
        controller._interrupt_host.registries["question"]["r1"] = {
            "event": threading.Event(),
            "session_id": "s1",
        }
    controller.on_pending_rounds_changed(
        1, "question", True, session_id="s1", round_id="r1"
    )
    assert app.bells == 0
    assert dispatcher.calls == []

    # B. audio_notifications enabled, speech busy suppresses chime -> STILL no legacy bell.
    _patch_audio_config(
        monkeypatch,
        {"enabled": True, "mode": "chime", "suppress_during_speech": True},
        interrupt_bell=True,
    )
    dispatcher_busy = _FakeDispatcher()
    runtime_busy, controller_busy, app_busy = _make_runtime_and_controller(
        attached=True, view_visible=False, dispatcher=dispatcher_busy
    )
    runtime_busy.view._console_dictation_state = "recording"
    with controller_busy._interrupt_host.lock:
        controller_busy._interrupt_host.registries["approval"]["r2"] = {
            "event": threading.Event(),
            "session_id": "s1",
        }
    controller_busy.on_pending_rounds_changed(
        1, "approval", True, session_id="s1", round_id="r2"
    )
    assert app_busy.bells == 0
    assert dispatcher_busy.calls == []

    # C. audio_notifications disabled -> legacy interrupt_bell preserved unchanged.
    _patch_audio_config(
        monkeypatch,
        {"enabled": False},
        interrupt_bell=True,
    )
    dispatcher_off = _FakeDispatcher()
    _runtime_off, controller_off, app_off = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher_off
    )
    with controller_off._interrupt_host.lock:
        controller_off._interrupt_host.registries["approval"]["r3"] = {
            "event": threading.Event(),
            "session_id": "s1",
        }
    controller_off.on_pending_rounds_changed(
        1, "approval", True, session_id="s1", round_id="r3"
    )
    assert app_off.bells == 1
    assert dispatcher_off.calls == []


# ---------------------------------------------------------------------------
# 7. is_console_audio_busy() inspects live sources with zero imports/singletons
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_is_console_audio_busy_checks_all_sources_without_importing_audio(
    monkeypatch,
) -> None:
    monkeypatch.delitem(sys.modules, "tldw_chatbook.TTS.audio_player", raising=False)
    monkeypatch.delitem(sys.modules, "tldw_chatbook.Audio.streaming_sink", raising=False)
    had_sounddevice = "sounddevice" in sys.modules
    if not had_sounddevice:
        monkeypatch.delitem(sys.modules, "sounddevice", raising=False)

    view = SimpleNamespace(_console_dictation_state="idle", _console_realtime=None)
    runtime = SimpleNamespace(view=view)

    # Idle with unloaded modules -> False, and nothing imported!
    assert is_console_audio_busy(runtime) is False
    assert "tldw_chatbook.TTS.audio_player" not in sys.modules
    assert "tldw_chatbook.Audio.streaming_sink" not in sys.modules
    if not had_sounddevice:
        assert "sounddevice" not in sys.modules

    # 1. TTS audio_player: None singleton -> False (does not instantiate).
    fake_tts = ModuleType("tldw_chatbook.TTS.audio_player")
    fake_tts._audio_player_instance = None
    monkeypatch.setitem(sys.modules, "tldw_chatbook.TTS.audio_player", fake_tts)
    assert is_console_audio_busy(runtime) is False
    assert fake_tts._audio_player_instance is None

    # Active TTS player -> True; idle player -> False.
    fake_tts._audio_player_instance = SimpleNamespace(is_playing=lambda: True)
    assert is_console_audio_busy(runtime) is True
    fake_tts._audio_player_instance = SimpleNamespace(is_playing=lambda: False)
    assert is_console_audio_busy(runtime) is False

    # 2. Streaming sink: _LIVE_SINK non-None under _LIVE_SINK_LOCK -> True.
    fake_sink = ModuleType("tldw_chatbook.Audio.streaming_sink")
    fake_sink._LIVE_SINK_LOCK = threading.Lock()
    fake_sink._LIVE_SINK = object()
    monkeypatch.setitem(sys.modules, "tldw_chatbook.Audio.streaming_sink", fake_sink)
    assert is_console_audio_busy(runtime) is True
    fake_sink._LIVE_SINK = None
    assert is_console_audio_busy(runtime) is False

    # 3. Dictation active -> True.
    view._console_dictation_state = "recording"
    assert is_console_audio_busy(runtime) is True
    view._console_dictation_state = "idle"
    assert is_console_audio_busy(runtime) is False

    # 4. Realtime voice session active -> True.
    view._console_realtime = object()
    assert is_console_audio_busy(runtime) is True
    view._console_realtime = None
    assert is_console_audio_busy(runtime) is False


@pytest.mark.unit
def test_suppress_during_speech_toggle_respected(monkeypatch) -> None:
    dispatcher = _FakeDispatcher()
    runtime, _ctrl, _app = _make_runtime_and_controller(
        attached=True, view_visible=False, dispatcher=dispatcher
    )
    runtime.view._console_realtime = object()

    _patch_audio_config(
        monkeypatch,
        {"enabled": True, "focus_policy": "always", "suppress_during_speech": True},
    )
    assert runtime.handle_console_audio_event("run_finished", "s1") is False
    assert dispatcher.calls == []

    _patch_audio_config(
        monkeypatch,
        {"enabled": True, "focus_policy": "always", "suppress_during_speech": False},
    )
    assert runtime.handle_console_audio_event("run_finished", "s1") is True
    assert [c["kind"] for c in dispatcher.calls] == ["run_finished"]


# ---------------------------------------------------------------------------
# 8. Runtime lifecycle: dispose shutdown, view detach survival, boot budget
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispose_calls_dispatcher_shutdown_and_notify_survives_view_detach(
    monkeypatch,
) -> None:
    dispatcher = _FakeDispatcher()
    runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )

    # notify_audio_event is runtime-owned and NOT in CONSOLE_VIEW_HOOK_SLOTS.
    assert "notify_audio_event" not in {slot.name for slot in CONSOLE_VIEW_HOOK_SLOTS}
    assert controller.notify_audio_event == runtime.handle_console_audio_event

    # Attaching and detaching a view must leave notify_audio_event bound.
    view = SimpleNamespace(
        app=app,
        console_view_hooks=lambda: {
            slot.name: None for slot in CONSOLE_VIEW_HOOK_SLOTS
        },
    )
    runtime.attach_view(view)
    assert controller.notify_audio_event == runtime.handle_console_audio_event
    runtime.detach_view(view)
    assert controller.notify_audio_event == runtime.handle_console_audio_event

    # Dispose shuts down the audio notification dispatcher and blocks later events.
    await runtime.dispose()
    assert dispatcher.shutdown_calls == 1
    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    assert runtime.handle_console_audio_event("run_finished", "s1") is False
    assert dispatcher.calls == []


@pytest.mark.unit
def test_disabled_audio_notifications_never_import_audio_module(monkeypatch) -> None:
    _patch_audio_config(monkeypatch, {"enabled": False}, interrupt_bell=True)
    monkeypatch.delitem(
        sys.modules, "tldw_chatbook.Utils.audio_notifications", raising=False
    )
    monkeypatch.delitem(
        sys.modules, "tldw_chatbook.Chat.console_audio_notifications", raising=False
    )
    runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=None
    )

    assert runtime.handle_console_audio_event("run_finished", "s1") is False
    active = controller.store.ensure_session().id
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "Working"), session_id=active
    )
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED, "Done"), session_id=active
    )
    controller._publish_queue_chain_terminal(
        active, ConsoleRunStatus.COMPLETED, "out-disabled"
    )
    assert "tldw_chatbook.Utils.audio_notifications" not in sys.modules
    assert "tldw_chatbook.Chat.console_audio_notifications" not in sys.modules

    with controller._interrupt_host.lock:
        controller._interrupt_host.registries["approval"]["r1"] = {
            "event": threading.Event(),
            "session_id": "s1",
        }
    controller.on_pending_rounds_changed(
        1, "approval", True, session_id="s1", round_id="r1"
    )
    assert app.bells == 1
    assert "tldw_chatbook.Utils.audio_notifications" not in sys.modules

    # Also verify no top-level import of audio_notifications in the Chat modules.
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "tldw_chatbook/Chat/console_runtime.py",
        "tldw_chatbook/Chat/console_chat_controller.py",
        "tldw_chatbook/Chat/console_prompt_queue_coordinator.py",
        "tldw_chatbook/Chat/console_interrupt_rounds.py",
        "tldw_chatbook/Chat/console_audio_notifications.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "audio_notifications" not in alias.name, rel
            elif isinstance(node, ast.ImportFrom):
                assert "audio_notifications" not in (node.module or ""), rel
                for alias in node.names:
                    assert "audio_notifications" not in alias.name, rel


@pytest.mark.unit
def test_set_chat_controller_wires_audio_and_disposed_bell_guard() -> None:
    from tldw_chatbook.Chat.console_audio_notifications import build_audio_bell_callback

    app = _FakeApp(headless=False)
    runtime = ConsoleRuntime(app, canvas_enabled_reader=lambda: False)
    store = ConsoleChatStore()
    runtime.set_chat_store(store)
    controller = ConsoleChatController(store=store, provider_gateway=None)
    assert controller.notify_audio_event is None

    runtime.set_chat_controller(controller)
    assert controller.notify_audio_event == runtime.handle_console_audio_event

    bell_cb = build_audio_bell_callback(runtime)
    assert callable(bell_cb)
    bell_cb()
    assert app.bells == 1

    runtime._disposed = True
    bell_cb()
    assert app.bells == 1


@pytest.mark.unit
def test_request_chat_create_confirm_fires_needs_approval_and_suppresses_legacy_bell(
    monkeypatch,
) -> None:
    _patch_audio_config(
        monkeypatch, {"enabled": True, "focus_policy": "always"}, interrupt_bell=True
    )
    dispatcher = _FakeDispatcher()
    _runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    session = controller.store.ensure_session()
    mounted: list[dict[str, object] | None] = []
    controller.set_pending_chat_create = mounted.append

    decision_box: dict[str, object] = {}

    def _run_confirm() -> None:
        decision_box["result"] = controller.request_chat_create_confirm(
            {
                "tool": "fork_chat",
                "title": "Forked branch",
                "opening_prompt": "continue",
                "instructions": "",
            },
            session_id=session.id,
        )

    worker = threading.Thread(target=_run_confirm, daemon=True)
    worker.start()
    try:
        deadline = threading.Event()
        import time

        end = time.monotonic() + 5.0
        while time.monotonic() < end and not controller.pending_chat_create_ids():
            deadline.wait(0.01)
        round_ids = controller.pending_chat_create_ids()
        assert len(round_ids) == 1
        end = time.monotonic() + 5.0
        while time.monotonic() < end and not dispatcher.calls:
            deadline.wait(0.01)
        assert [c["kind"] for c in dispatcher.calls] == ["needs_approval"]
        assert app.bells == 0
    finally:
        for rid in controller.pending_chat_create_ids():
            controller.resolve_pending_chat_create(True, False, rid)
        worker.join(timeout=5.0)

    assert decision_box["result"] == {"allow": True, "remember": False}
    assert dispatcher.calls == [dispatcher.calls[0]]


@pytest.mark.asyncio
async def test_begin_hook_review_marshals_live_needs_approval_and_skips_settled(
    monkeypatch,
) -> None:
    import asyncio

    _patch_audio_config(
        monkeypatch, {"enabled": True, "focus_policy": "always"}, interrupt_bell=True
    )
    dispatcher = _FakeDispatcher()
    runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    session = controller.store.ensure_session()
    owner = runtime.ensure_hook_permissions()
    snapshot = SimpleNamespace(rows=())
    loop = asyncio.get_running_loop()

    ans_live = controller._interrupt_host.begin_hook_review(
        session.id,
        "review-live",
        1,
        snapshot,
        waiting_for_send=True,
        owner=owner,
        loop=loop,
    )
    await asyncio.sleep(0)
    assert [c["kind"] for c in dispatcher.calls] == ["needs_approval"]
    assert app.bells == 0
    controller._interrupt_host._cancel_hook_review_exact("review-live", 1)
    await asyncio.sleep(0)
    assert ans_live.done()

    # If settled/revoked before loop callback runs, no audio notification fires.
    ans_settled = controller._interrupt_host.begin_hook_review(
        session.id,
        "review-settled",
        2,
        snapshot,
        waiting_for_send=True,
        owner=owner,
        loop=loop,
    )
    controller._interrupt_host._cancel_hook_review_exact("review-settled", 2)
    await asyncio.sleep(0)
    assert ans_settled.done()
    assert len(dispatcher.calls) == 1
    assert app.bells == 0
    await runtime.dispose()


@pytest.mark.asyncio
async def test_bell_callback_uses_nonblocking_loop_and_skips_after_dispose(
    monkeypatch,
) -> None:
    import asyncio

    from tldw_chatbook.Chat.console_audio_notifications import (
        build_audio_bell_callback,
    )

    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    app = _FakeApp(headless=False)
    runtime, _ctrl, _ = _make_runtime_and_controller(
        app=app, attached=False, view_visible=False, dispatcher=_FakeDispatcher()
    )
    bell_cb = build_audio_bell_callback(runtime)
    assert callable(bell_cb)

    # Worker thread schedules via loop.call_soon_threadsafe without blocking on call_from_thread.
    done = threading.Event()

    def _worker() -> None:
        bell_cb()
        done.set()

    t = threading.Thread(target=_worker)
    t.start()
    assert done.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert app.bell_via_marshal == 0
    await asyncio.sleep(0)
    assert app.bells == 1

    # Once disposed, scheduled bells are dropped even if queued before loop tick.
    await runtime.dispose()
    bell_cb()
    await asyncio.sleep(0)
    assert app.bells == 1


@pytest.mark.asyncio
async def test_begin_hook_review_does_not_ring_legacy_bell_when_audio_disabled(
    monkeypatch,
) -> None:
    import asyncio

    _patch_audio_config(monkeypatch, {"enabled": False}, interrupt_bell=True)
    dispatcher = _FakeDispatcher()
    runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    session = controller.store.ensure_session()
    owner = runtime.ensure_hook_permissions()
    snapshot = SimpleNamespace(rows=())
    loop = asyncio.get_running_loop()

    ans = controller._interrupt_host.begin_hook_review(
        session.id,
        "review-disabled",
        1,
        snapshot,
        waiting_for_send=True,
        owner=owner,
        loop=loop,
    )
    await asyncio.sleep(0)
    assert dispatcher.calls == []
    assert app.bells == 0
    controller._interrupt_host._cancel_hook_review_exact("review-disabled", 1)
    await asyncio.sleep(0)
    assert ans.done()
    await runtime.dispose()


@pytest.mark.unit
def test_event_is_set_suppresses_stale_chat_create_and_interrupt_round(
    monkeypatch,
) -> None:
    from tldw_chatbook.Chat.console_audio_notifications import (
        apply_interrupt_round_audio_attention,
    )
    from tldw_chatbook.Chat.console_chat_models import CONSOLE_PENDING_QUESTION_KIND

    _patch_audio_config(monkeypatch, {"enabled": True, "focus_policy": "always"})
    dispatcher = _FakeDispatcher()
    runtime, controller, app = _make_runtime_and_controller(
        attached=False, view_visible=False, dispatcher=dispatcher
    )
    host = controller._interrupt_host
    resolved_event = threading.Event()
    resolved_event.set()
    with host.lock:
        host.registries[CONSOLE_PENDING_QUESTION_KIND]["q-resolved"] = {
            "event": resolved_event,
            "revoked": False,
            "settled": False,
        }
    apply_interrupt_round_audio_attention(
        host,
        app,
        total=1,
        kind=CONSOLE_PENDING_QUESTION_KIND,
        raised=True,
        session_id="s1",
        round_id="q-resolved",
        current=1,
    )
    assert dispatcher.calls == []
    with host.lock:
        host.registries[CONSOLE_PENDING_QUESTION_KIND].pop("q-resolved", None)

    chat_create_kind = host.read_global_CONSOLE_PENDING_CHAT_CREATE_KIND()
    chat_create_lock = host.read_controller__pending_chat_create_lock()
    chat_create_rounds = host.read_controller__pending_chat_create_rounds()
    with chat_create_lock:
        chat_create_rounds["cc-resolved"] = {
            "event": resolved_event,
            "revoked": False,
        }
    apply_interrupt_round_audio_attention(
        host,
        app,
        total=1,
        kind=chat_create_kind,
        raised=True,
        session_id="s1",
        round_id="cc-resolved",
        current=1,
    )
    assert dispatcher.calls == []
    with chat_create_lock:
        chat_create_rounds.pop("cc-resolved", None)
