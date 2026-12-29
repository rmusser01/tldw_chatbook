"""ADR-385 Step 5 tests: TldwCli external shell wiring, ChatScreen poll suppression, and handoff protocol."""

from __future__ import annotations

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

    # Reject uppercase / invalid characters in destination and control chars in late_keys.
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.request",
            "req-bad-dest",
            None,
            {"destination": "Settings!"},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.request",
            "req-bad-key",
            None,
            {"destination": "settings", "late_keys": ["\x1b[31m"]},
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "shell.handoff.returned",
            "req-bad-ret",
            None,
            {"return_destination": "LOGS"},
        )
    # Nullable return_destination is valid (means return to prior active view).
    nullable = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "shell.handoff.returned",
        "req-null-ret",
        None,
        {"return_destination": None},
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

    # Native launch (no control vars) -> False.
    assert is_external_shell_launch({"CHATBOOK_SHELL_PID": "1234"}) is False
    # Control vars without shell markers -> textual-serve path, not external shell.
    assert is_external_shell_launch(dict(base_control)) is False
    # CHATBOOK_SERVED_CHILD always keeps textual-serve path even if a shell marker exists.
    assert (
        is_external_shell_launch(
            {**base_control, "CHATBOOK_SERVED_CHILD": "1", "CHATBOOK_SHELL_PID": "1234"}
        )
        is False
    )

    # Real tldw-shell launch -> True + immediate scrubbing from mutable environment.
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
async def test_chat_screen_suppresses_hidden_console_poll_while_shell_owns_chat_and_resumes_on_rollback() -> None:
    """ADR-385 Rule 5: ChatScreen's 0.2 s transcript sync timer stays paused while shell owns chat."""
    from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    guard = ConsoleShellRouteGuard(frozenset({"chat", "logs"}))
    listener_events: list[frozenset[str]] = []
    guard.add_change_listener(listener_events.append)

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

    def _fake_set_interval(_interval, cb):
        timer = _FakeTimer(cb)
        created_timers.append(timer)
        return timer

    screen.set_interval = _fake_set_interval  # type: ignore[method-assign]

    # 1. While shell owns "chat", starting the 0.2 s timer is a no-op.
    assert screen._shell_suppresses_console_poll() is True
    screen._start_console_transcript_sync_timer()
    assert created_timers == []
    assert screen._console_transcript_sync_timer is None

    # 2. Instant rollback hands "chat" back to Textual -> timer starts normally.
    guard.rollback_route("chat")
    assert listener_events == [frozenset({"logs"})]
    assert screen._shell_suppresses_console_poll() is False
    screen._start_console_transcript_sync_timer()
    assert len(created_timers) == 1
    assert screen._console_transcript_sync_timer is created_timers[0]
    assert created_timers[0].stopped is False

    # 3. Dynamic re-flip while timer is ticking stops the timer on its very next tick.
    guard.flip_route("console")
    assert listener_events[-1] == frozenset({"chat", "logs"})
    await created_timers[0].cb()
    assert created_timers[0].stopped is True
    assert screen._console_transcript_sync_timer is None

    guard.release_all()
    assert listener_events[-1] == frozenset()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_live_app_external_shell_lifecycle_handoff_and_shutdown() -> None:
    """End-to-end start_external_shell_host -> health -> shell.handoff -> returned -> stop."""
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
    from tldw_chatbook.Chat.console_shell_host import (
        capture_external_shell_launch,
        start_external_shell_host,
        stop_external_shell_host,
    )
    from tldw_chatbook.Logs.shell_host_bridge import _build_demo_logs_service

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

    opened_destinations: list[str] = []
    exited = False

    def _exit() -> None:
        nonlocal exited
        exited = True

    fake_driver = SimpleNamespace(can_suspend=True)
    fake_app = SimpleNamespace(
        _canvas_profile_snapshot=profile_snap,
        _driver=fake_driver,
        _persistent_log_handler=None,
        _shutting_down=False,
        _exit=False,
        _close_boot_worker_gate=lambda _reason: None,
        services=SimpleNamespace(platform=SimpleNamespace(logs_service=logs_service)),
        console_runtime=runtime,
        served_canvas_control=None,
        served_canvas_handler=MagicMock(),
        open_destination=opened_destinations.append,
        exit=_exit,
    )

    broker = CanvasControlBroker(runtime_snapshot_id=snap_id)
    await broker.start()
    try:
        launch = broker.issue_child("app-step5-host")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_PID"] = "4242"
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "chat,logs"

        assert capture_external_shell_launch(fake_app, env) is True
        assert "CHATBOOK_CANVAS_CONTROL_SECRET" not in env
        assert start_external_shell_host(fake_app, after_refresh=False) is True
        # Launch secret dict is consumed immediately on start.
        assert fake_app._external_shell_launch_env is None

        await broker.wait_connected("app-step5-host", timeout=5.0)
        # Wait briefly for start_task done_callback to settle.
        if fake_app._external_shell_start_task is not None:
            await fake_app._external_shell_start_task

        # 1. health.response advertises handoff_supported=True.
        health = await broker.request("app-step5-host", "health.request", {}, timeout=5.0)
        assert health.payload == {"status": "ok", "handoff_supported": True}

        # 2. Shell-owned destination is declined.
        declined = await broker.request(
            "app-step5-host",
            "shell.handoff.request",
            {"destination": "console"},
            timeout=5.0,
        )
        assert declined.payload["accepted"] is False
        assert declined.payload["reason"] == "already_owned_by_shell"

        # 3. Unmigrated destination ("settings") succeeds and invokes app.open_destination.
        accepted = await broker.request(
            "app-step5-host",
            "shell.handoff.request",
            {"destination": "settings", "late_keys": ["down"]},
            timeout=5.0,
        )
        assert accepted.payload == {"accepted": True, "destination": "settings"}
        assert opened_destinations == ["settings"]

        # 4. Host emits shell.handoff.returned back to parent broker.
        await fake_app._external_shell_bridge.return_to_shell(
            "console", late_keys=["r"], reason="user_switched_destination"
        )
        returned = None
        for _ in range(5):
            evt = await broker.next_event("app-step5-host", timeout=5.0)
            if evt.message_type == "shell.handoff.returned":
                returned = evt
                break
        assert returned is not None
        assert returned.payload["return_destination"] == "console"
        assert returned.payload["late_keys"] == ["r"]

        # 5. Web/non-suspendable driver refuses handoff cleanly (ADR-385 Rule 3).
        fake_driver.can_suspend = False
        refused = await broker.request(
            "app-step5-host",
            "shell.handoff.request",
            {"destination": "library"},
            timeout=5.0,
        )
        assert refused.payload == {"accepted": False, "reason": "driver_cannot_suspend"}

        await stop_external_shell_host(fake_app)
        assert fake_app._external_shell_bridge is None
        assert fake_app.served_canvas_control is None
        assert fake_app._shell_route_guard.flipped_routes == frozenset()
        assert exited is False
    finally:
        await broker.aclose()
