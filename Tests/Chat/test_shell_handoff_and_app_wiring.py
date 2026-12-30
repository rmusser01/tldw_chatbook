"""ADR-385 Step 5 tests: TldwCli external shell wiring, ChatScreen poll suppression, and handoff protocol."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_FIXTURE_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "shell"


@pytest.mark.unit
def test_shell_handoff_protocol_fixtures_and_validation() -> None:
    """Shared JSON fixtures under Tests/fixtures/protocol/shell/ validate strictly in Python."""
    for name in (
        "shell_handoff_request.json",
        "shell_handoff_response_accepted.json",
        "shell_handoff_response_refused.json",
        "shell_handoff_returned.json",
    ):
        raw_bytes = (SHELL_FIXTURE_DIR / name).read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
        msg = decode_control_frame(raw_bytes)
        assert msg.version == CONTROL_PROTOCOL_VERSION
        framed = encode_control_frame(msg)
        assert json.loads(framed[4:].decode("utf-8")) == raw

    # Reject uppercase/invalid destination, control chars in late_keys, invalid handoff_id,
    # and accepted/destination mismatches.
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.request",
            "req-bad-dest",
            None,
            {"handoff_id": "ho-1", "destination": "Settings!"},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.request",
            "req-bad-key",
            None,
            {"handoff_id": "ho-1", "destination": "settings", "late_keys": ["\x1b[31m"]},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.response",
            "req-bad-resp-1",
            None,
            {"handoff_id": "ho-1", "accepted": True},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.response",
            "req-bad-resp-2",
            None,
            {"handoff_id": "ho-1", "accepted": False, "destination": "settings"},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.returned",
            "req-bad-ret",
            None,
            {"handoff_id": "ho-1", "return_destination": "LOGS"},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "health.response",
            "req-bad-health",
            None,
            {"status": "ok", "handoff_supported": None},
        )
    # Nullable return_destination is valid (means return to prior active view).
    nullable = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "shell.handoff.returned",
        "req-null-ret",
        None,
        {"handoff_id": "ho-1", "return_destination": None},
    )
    assert nullable.payload["return_destination"] is None


@pytest.mark.unit
def test_external_shell_launch_detection_isolation_and_secret_scrubbing() -> None:
    """ADR-385 Rules 4 & 6: external shell mode scrubs secrets and never hijacks textual-serve."""
    from tldw_chatbook.Chat.console_shell_host import (
        capture_external_shell_launch,
        is_external_shell_launch,
    )

    base_control = {
        "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
        "CHATBOOK_CANVAS_CONTROL_PORT": "54321",
        "CHATBOOK_CANVAS_CONTROL_CHILD_ID": "child-1",
        "CHATBOOK_CANVAS_CONTROL_SECRET": "s" * 48,
        "CHATBOOK_CANVAS_CONTROL_VERSION": str(CONTROL_PROTOCOL_VERSION),
    }

    assert is_external_shell_launch({"CHATBOOK_SHELL_PID": "1234"}) is False
    assert is_external_shell_launch(dict(base_control)) is False
    assert (
        is_external_shell_launch(
            {**base_control, "CHATBOOK_SERVED_CHILD": "1", "CHATBOOK_SHELL_PID": "1234"}
        )
        is False
    )

    env = {
        **base_control,
        "CHATBOOK_SHELL_PID": "9876",
        "CHATBOOK_SHELL_FLIPPED_ROUTES": "console,logs",
        "UNRELATED_KEEP": "yes",
    }
    fake_app = SimpleNamespace()
    assert capture_external_shell_launch(fake_app, env) is True
    for key in (*base_control, "CHATBOOK_SHELL_FLIPPED_ROUTES"):
        assert key not in env
    assert env["UNRELATED_KEEP"] == "yes"
    assert fake_app._shell_route_guard.owns_route("chat") is True
    assert fake_app._shell_route_guard.owns_route("logs") is True
    assert fake_app._external_shell_launch_env is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_chat_screen_suppresses_hidden_console_poll_and_auto_resumes_on_rollback() -> None:
    """ADR-385 Rule 5: ChatScreen suppresses timers while flipped and auto-resumes via listener."""
    from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    guard = ConsoleShellRouteGuard(frozenset({"chat", "logs"}))

    class _FakeTimer:
        def __init__(self, cb) -> None:
            self.cb = cb
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True

    created_timers: list[_FakeTimer] = []

    screen = ChatScreen.__new__(ChatScreen)
    screen.app_instance = SimpleNamespace(_shell_route_guard=guard)
    screen._console_transcript_sync_timer = None
    screen._console_transcript_poll_asked = False
    screen._record_ui_timer_created = lambda _name: None
    screen._record_ui_timer_stopped = lambda _name: None
    screen._console_transcript_poll_needed = lambda: False  # type: ignore[method-assign]
    env_polled: list[bool] = []
    screen._is_active_console_screen = lambda: True  # type: ignore[method-assign]
    screen._console_environment_owner = SimpleNamespace(poll_tick=lambda: env_polled.append(True))

    def _fake_set_interval(_interval, cb):
        timer = _FakeTimer(cb)
        created_timers.append(timer)
        return timer

    screen.set_interval = _fake_set_interval  # type: ignore[method-assign]
    guard.add_change_listener(screen._on_shell_route_guard_changed)

    # 1. While shell owns "chat", starting the 0.2 s timer is suppressed (yet records poll_asked),
    # and secondary Environment poll is also suppressed.
    assert screen._shell_suppresses_console_poll() is True
    screen._start_console_transcript_sync_timer()
    assert created_timers == []
    assert screen._console_transcript_poll_asked is True
    screen._poll_console_environment()
    assert env_polled == []

    # 2. Instant rollback AUTOMATICALLY resumes the 0.2 s timer via route-guard listener
    # (without requiring any manual _start_console_transcript_sync_timer call).
    guard.rollback_route("chat")
    assert len(created_timers) == 1
    assert screen._console_transcript_sync_timer is created_timers[0]
    assert created_timers[0].stopped is False
    screen._poll_console_environment()
    assert env_polled == [True]

    # 3. Dynamic re-flip stops the timer immediately via listener.
    guard.flip_route("console")
    assert created_timers[0].stopped is True
    assert screen._console_transcript_sync_timer is None

    guard.remove_change_listener(screen._on_shell_route_guard_changed)
    guard.release_all()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_live_app_external_shell_lifecycle_real_suspend_handoff_and_startup_gate() -> None:
    """End-to-end: suspend_textual_host_for_shell hold, _await_served_control_start, handoff, return-before-event, reset survival."""
    from tldw_chatbook.app_served import _await_served_control_start
    from tldw_chatbook.Canvas.profiles import (
        load_application_profile_snapshot,
        runtime_snapshot_id,
    )
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_remote_models import (
        ConsoleEventBuffer,
        ConsoleHostIdentity,
    )
    from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_shell_host import capture_external_shell_launch
    from tldw_chatbook.Web_Server.external_shell_host import (
        start_external_shell_host,
        stop_external_shell_host,
    )
    from tldw_chatbook.Logs.shell_host_bridge import _build_demo_logs_service
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    profile_snap = load_application_profile_snapshot()
    snap_id = runtime_snapshot_id(profile_snap)

    store = ConsoleChatStore()
    session = store.create_session(title="Live App Wiring")
    store.active_session_id = session.id
    controller = ConsoleChatController(store=store, provider_gateway=None)
    runtime = ConsoleRuntime(SimpleNamespace())  # type: ignore[arg-type]
    runtime._chat_store = store
    runtime._chat_controller = controller

    def _ensure_projection(identity):
        if runtime._remote_projection is None:
            runtime._remote_projection = ConsoleRemoteProjection(
                runtime,
                ConsoleHostIdentity.model_validate(identity),
                ConsoleEventBuffer(limit=64),
            )
        return runtime._remote_projection

    runtime.ensure_remote_projection = _ensure_projection  # type: ignore[method-assign]
    logs_service, _records = _build_demo_logs_service()

    # Track real suspend/batch_update/hidden lifecycle order!
    lifecycle_log: list[str] = []
    navigated_screens: list[str] = []

    @contextlib.contextmanager
    def _batch_update():
        lifecycle_log.append("batch_enter")
        try:
            yield
        finally:
            lifecycle_log.append("batch_exit")

    @contextlib.contextmanager
    def _suspend():
        lifecycle_log.append("suspend_enter")
        try:
            yield
        finally:
            lifecycle_log.append("suspend_exit")

    async def _handle_nav(msg: NavigateToScreen) -> None:
        handoff = getattr(fake_app, "_external_shell_handoff", None)
        if handoff is not None and await handoff.maybe_return_for_navigation(msg.screen_name):
            return
        navigated_screens.append(msg.screen_name)

    fake_driver = SimpleNamespace(can_suspend=True)
    fake_app = SimpleNamespace(
        _canvas_profile_snapshot=profile_snap,
        _driver=fake_driver,
        _persistent_log_handler=None,
        _shutting_down=False,
        _exit=False,
        _external_shell_mode=False,
        _served_canvas_mode=False,
        _close_boot_worker_gate=lambda _reason: None,
        services=SimpleNamespace(platform=SimpleNamespace(logs_service=logs_service)),
        console_runtime=runtime,
        served_canvas_control=None,
        served_canvas_handler=MagicMock(),
        batch_update=_batch_update,
        suspend=_suspend,
        set_presentation_hidden=lambda hidden: lifecycle_log.append(f"hidden:{hidden}"),
        handle_screen_navigation=_handle_nav,
        exit=lambda: setattr(fake_app, "_exit", True),
    )

    broker = CanvasControlBroker(runtime_snapshot_id=snap_id, max_queued_events=2)
    await broker.start()
    try:
        launch = broker.issue_child("app-step5-host")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_PID"] = "4242"
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "chat,logs"

        fake_app._external_shell_mode = capture_external_shell_launch(fake_app, env)
        assert fake_app._external_shell_mode is True
        assert start_external_shell_host(fake_app, after_refresh=False) is True
        assert fake_app._external_shell_launch_env is None

        # _await_served_control_start waits on _external_shell_start_task (Carbon I4).
        assert await _await_served_control_start(fake_app) is True
        # Textual must already be held in hidden suspend before authenticating!
        assert lifecycle_log[:3] == ["hidden:True", "batch_enter", "suspend_enter"]
        assert fake_app._external_shell_handoff.is_shown is False

        # 1. health.response honestly advertises handoff_supported=True.
        health = await broker.request("app-step5-host", "health.request", {}, timeout=5.0)
        assert health.payload == {"status": "ok", "handoff_supported": True}

        # 2. Shell-owned destination is declined with matching handoff_id.
        declined = await broker.request(
            "app-step5-host",
            "shell.handoff.request",
            {"handoff_id": "ho-1", "destination": "console"},
            timeout=5.0,
        )
        assert declined.payload == {
            "handoff_id": "ho-1",
            "accepted": False,
            "reason": "already_owned_by_shell",
        }

        # 3. Unmigrated destination ("settings") resumes Textual and navigates via NavigateToScreen.
        accepted = await broker.request(
            "app-step5-host",
            "shell.handoff.request",
            {"handoff_id": "ho-2", "destination": "settings", "late_keys": ["down"]},
            timeout=5.0,
        )
        assert accepted.payload == {
            "handoff_id": "ho-2",
            "accepted": True,
            "destination": "settings",
        }
        assert navigated_screens == ["settings"]
        assert fake_app._external_shell_handoff.is_shown is True
        assert "suspend_exit" in lifecycle_log
        assert "hidden:False" in lifecycle_log

        # 4. User navigates back to "chat" inside Textual -> re-suspends FIRST, then emits returned.
        pre_return_suspends = lifecycle_log.count("suspend_enter")
        await fake_app.handle_screen_navigation(NavigateToScreen("chat"))
        assert lifecycle_log.count("suspend_enter") == pre_return_suspends + 1
        assert fake_app._external_shell_handoff.is_shown is False

        # Immediately flood ConsoleEventBuffer with reset_required overflow AFTER returned
        # to prove dedicated lifecycle queue never drops shell.handoff.returned (Carbon I5).
        for seq in range(1, 6):
            await fake_app._external_shell_bridge.bridge.client.send_relay_event(
                "console.changed", {"sequence": seq, "reset_required": True}
            )
        # Let broker reader ingest the full burst before calling next_event().
        await asyncio.sleep(0.05)

        seen_returned = None
        for _ in range(10):
            evt = await broker.next_event("app-step5-host", timeout=5.0)
            if evt.message_type == "shell.handoff.returned":
                seen_returned = evt
                break
        assert seen_returned is not None
        assert seen_returned.payload["handoff_id"] == "ho-2"
        assert seen_returned.payload["return_destination"] == "console"

        await stop_external_shell_host(fake_app)
        assert fake_app._external_shell_bridge is None
        assert fake_app._external_shell_handoff is None
        assert fake_app.served_canvas_control is None
    finally:
        await broker.aclose()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_headless_app_omits_handoff_supported_and_partial_env_fails_closed() -> None:
    """Apps without suspend+navigation omit handoff_supported; corrupted env fails _await_served_control_start."""
    from tldw_chatbook.app_served import _await_served_control_start
    from tldw_chatbook.Canvas.profiles import (
        load_application_profile_snapshot,
        runtime_snapshot_id,
    )
    from tldw_chatbook.Chat.console_shell_host import capture_external_shell_launch
    from tldw_chatbook.Web_Server.external_shell_host import (
        start_external_shell_host,
        stop_external_shell_host,
    )
    from tldw_chatbook.Logs.shell_host_bridge import _build_demo_logs_service

    profile_snap = load_application_profile_snapshot()
    snap_id = runtime_snapshot_id(profile_snap)
    logs_service, _records = _build_demo_logs_service()

    # 1. Headless app (no suspend/batch_update/handle_screen_navigation) -> handoff_supported omitted.
    broker = CanvasControlBroker(runtime_snapshot_id=snap_id)
    await broker.start()
    try:
        launch = broker.issue_child("headless-app-1")
        env = {**dict(launch.environment), "CHATBOOK_SHELL_PID": "1111"}
        headless_app = SimpleNamespace(
            _canvas_profile_snapshot=profile_snap,
            _persistent_log_handler=None,
            _shutting_down=False,
            _exit=False,
            _external_shell_mode=False,
            _served_canvas_mode=False,
            _close_boot_worker_gate=lambda _reason: None,
            services=SimpleNamespace(platform=SimpleNamespace(logs_service=logs_service)),
            console_runtime=None,
            served_canvas_control=None,
            exit=lambda: setattr(headless_app, "_exit", True),
        )
        headless_app._external_shell_mode = capture_external_shell_launch(headless_app, env)
        assert start_external_shell_host(headless_app, after_refresh=False) is True
        assert await _await_served_control_start(headless_app) is True

        health = await broker.request("headless-app-1", "health.request", {}, timeout=5.0)
        assert health.payload == {"status": "ok"}

        await stop_external_shell_host(headless_app)
    finally:
        await broker.aclose()

    # 2. Partial/corrupted spawn env fails closed in _await_served_control_start (Carbon I4).
    retired: list[bool] = []
    bad_app = SimpleNamespace(
        _canvas_profile_snapshot=profile_snap,
        _persistent_log_handler=None,
        _shutting_down=False,
        _exit=False,
        _external_shell_mode=False,
        _served_canvas_mode=False,
        _close_boot_worker_gate=lambda _reason: None,
        services=SimpleNamespace(platform=SimpleNamespace(logs_service=logs_service)),
        console_runtime=None,
        served_canvas_control=None,
        exit=lambda: retired.append(True),
    )
    bad_env = {
        "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
        "CHATBOOK_SHELL_PID": "2222",
    }
    bad_app._external_shell_mode = capture_external_shell_launch(bad_app, bad_env)
    assert bad_app._external_shell_mode is True
    assert start_external_shell_host(bad_app, after_refresh=False) is True
    assert await _await_served_control_start(bad_app) is False
    if bad_app._external_shell_lifetime_task is not None:
        await asyncio.gather(bad_app._external_shell_lifetime_task, return_exceptions=True)
    assert retired == [True]
    await stop_external_shell_host(bad_app)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_navigation_mixin_admitted_path_intercepts_return_to_shell_and_hold_error_fails_closed() -> None:
    """Carbon R2 #1 & #2: real NavigationMixin._run_admitted_screen_navigation intercepts return; re-suspend error fails closed."""
    from tldw_chatbook.app_navigation import NavigationMixin
    from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
    from tldw_chatbook.Web_Server.external_shell_host import (
        AppTerminalHandoffController,
    )
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    class _DummyNavApp(NavigationMixin):
        def __init__(self) -> None:
            self._driver = SimpleNamespace(can_suspend=True)
            self._suspend_count = 0
            self.fail_next_suspend = False
            self.locked_nav_calls: list[str] = []

        @contextlib.contextmanager
        def batch_update(self):
            yield

        @contextlib.contextmanager
        def suspend(self):
            self._suspend_count += 1
            if self.fail_next_suspend:
                raise RuntimeError("driver suspend failed")
            yield

        async def _handle_screen_navigation_locked(self, message: NavigateToScreen) -> bool:
            self.locked_nav_calls.append(message.screen_name)
            return True

    app = _DummyNavApp()
    guard = ConsoleShellRouteGuard(frozenset({"chat", "logs"}))
    controller = AppTerminalHandoffController(app, guard)
    returned_events: list[tuple[str, str | None]] = []
    closed_adapter: list[bool] = []

    class _FakeAdapter:
        async def return_to_shell(self, handoff_id, return_destination=None, **_kwargs):
            returned_events.append((handoff_id, return_destination))

        async def close(self):
            closed_adapter.append(True)

    controller.attach_adapter(_FakeAdapter())  # type: ignore[arg-type]
    app._external_shell_handoff = controller

    await controller.start_hidden_hold()
    assert app._suspend_count == 1

    # Hand off to "settings" -> navigates via real NavigationMixin._run_admitted_screen_navigation!
    accepted, reason = await controller.handle_handoff("ho-nav-1", "settings", [])
    assert (accepted, reason) == (True, None)
    assert app.locked_nav_calls == ["settings"]
    assert controller.is_shown is True

    # Real TldwCli._dispatch_screen_navigation calls _run_admitted_screen_navigation directly:
    # navigating to "chat" must intercept BEFORE acquiring lock, re-suspend, and emit returned!
    completions: list[bool] = []
    msg = NavigateToScreen("chat")
    msg.report_completion = completions.append  # type: ignore[method-assign]
    await app._run_admitted_screen_navigation(msg)
    assert completions == [True]
    assert app.locked_nav_calls == ["settings"]  # never entered Textual screen lock for "chat"
    assert app._suspend_count == 2
    assert returned_events == [("ho-nav-1", "console")]

    # Carbon R2 #2: if re-entering suspend fails on return_to_shell, NEVER emit shell.handoff.returned;
    # close the control adapter and raise fail-closed!
    accepted2, _ = await controller.handle_handoff("ho-nav-2", "library", [])
    assert accepted2 is True
    app.fail_next_suspend = True
    with pytest.raises(RuntimeError, match="failed to re-suspend Textual"):
        await controller.return_to_shell("logs")
    assert returned_events == [("ho-nav-1", "console")]  # ho-nav-2 was NEVER emitted!
    assert closed_adapter == [True]
    await controller.aclose()
