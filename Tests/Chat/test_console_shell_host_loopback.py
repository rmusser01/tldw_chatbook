"""ADR-385 Step 3 tests: Textual-free Console shell host and Rust<->Python Console loopback."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_RS_DIR = REPO_ROOT / "shell-rs"


@pytest.mark.unit
def test_console_shell_host_runs_without_textual_app_and_touches_zero_profile_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADR-385 Step 3: DemoConsoleHost runs with no Textual App and zero profile file I/O."""
    import asyncio

    from tldw_chatbook.Canvas.control_protocol import CONTROL_PROTOCOL_VERSION, ControlMessage
    from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity
    from tldw_chatbook.Chat.console_shell_host import DemoConsoleHost

    probe_dir = tmp_path / "host_probe"
    probe_dir.mkdir()
    for var in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TLDW_DATA_DIR"):
        monkeypatch.setenv(var, str(probe_dir))
    monkeypatch.chdir(probe_dir)

    identity = ConsoleHostIdentity(server_epoch="epoch-unit-1", console_id="console-unit-1")
    host = DemoConsoleHost(identity, seed_demo=True)
    try:
        snap_req = ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "console.snapshot.request",
            "req-snap-1",
            1_900_000_000_000,
            {"request": {}},
        )
        snap_resp = asyncio.run(host.handle_control_message(snap_req))
        snap = snap_resp.payload["snapshot"]
        assert len(snap["chats"]) == 1
        assert snap["chats"][0]["live"] is True
        assert host.seed_message_id is not None
        assert host.runtime._remote_receipts is host.receipts
        assert list(probe_dir.iterdir()) == []
    finally:
        asyncio.run(host.aclose())


@pytest.mark.unit
def test_demo_console_host_receipts_and_db_lifecycle_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DemoConsoleHost round-trips ticket->command->receipt and always closes AgentRunsDB."""
    import asyncio

    from tldw_chatbook.Canvas.control_protocol import CONTROL_PROTOCOL_VERSION, ControlMessage
    from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity, ConsoleTarget
    from tldw_chatbook.Chat.console_shell_host import DemoConsoleHost
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    async def _exercise_receipts() -> None:
        identity = ConsoleHostIdentity(server_epoch="epoch-rcpt-1", console_id="console-rcpt-1")
        host = DemoConsoleHost(identity, seed_demo=True)
        try:
            target = ConsoleTarget(
                server_epoch=identity.server_epoch,
                console_id=identity.console_id,
                session_id=host.session.id,
                incarnation_id=host.session.incarnation_id,
            ).model_dump(mode="json", exclude_none=True)
            targeted_resp = await host.handle_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "console.snapshot.request",
                    "req-snap-target",
                    1_900_000_000_000,
                    {"request": {"target": target}},
                )
            )
            revs = targeted_resp.payload["snapshot"]["chats"][0]["expected_revisions"]
            send_payload = {
                "text": "hello via AgentRunsDB",
                "expected_revisions": revs,
            }

            ticket_resp = await host.handle_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "console.ticket.request",
                    "req-ticket",
                    1_900_000_000_001,
                    {
                        "request": {
                            "action": "send",
                            "target": target,
                            "payload": send_payload,
                        }
                    },
                )
            )
            ticket = ticket_resp.payload["ticket"]

            cmd_resp = await host.handle_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "console.command.request",
                    "req-cmd",
                    1_900_000_000_002,
                    {
                        "request": {
                            "ticket": ticket["token"],
                            "payload": send_payload,
                        }
                    },
                )
            )
            assert cmd_resp.payload["receipt"]["state"] in {"pending", "accepted", "completed"}

            rcpt_resp = await host.handle_control_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "console.receipt.request",
                    "req-rcpt",
                    1_900_000_000_003,
                    {"request": {"command_id": ticket["command_id"]}},
                )
            )
            assert rcpt_resp.payload["receipt"]["command_id"] == ticket["command_id"]

            # Verify aclose() still closes self._db even if commands.aclose() raises.
            closed_flags: list[bool] = []
            orig_close = host._db.close

            def _tracked_close() -> None:
                closed_flags.append(True)
                orig_close()

            async def _boom() -> None:
                raise RuntimeError("simulated cancel/error during commands.aclose")

            monkeypatch.setattr(host._db, "close", _tracked_close)
            monkeypatch.setattr(host.commands, "aclose", _boom)
            with pytest.raises(RuntimeError, match="simulated cancel/error"):
                await host.aclose()
            assert closed_flags == [True]
        finally:
            host._db.close()

    asyncio.run(_exercise_receipts())

    # Verify partial __init__ failure still closes self._db.
    init_closed: list[bool] = []
    orig_agent_close = AgentRunsDB.close

    def _spy_close(self: AgentRunsDB) -> None:
        init_closed.append(True)
        orig_agent_close(self)

    def _fail_receipts(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom during init")

    monkeypatch.setattr(AgentRunsDB, "close", _spy_close)
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_shell_host.ConsoleRemoteReceipts",
        _fail_receipts,
    )
    with pytest.raises(RuntimeError, match="boom during init"):
        DemoConsoleHost(
            ConsoleHostIdentity(server_epoch="epoch-fail", console_id="console-fail"),
            seed_demo=True,
        )
    assert init_closed == [True]


def _run_cargo_loopback_test(test_target: str) -> None:
    """Run a cross-language Rust<->Python cargo integration test with CHATBOOK_LOOPBACK_PYTHON."""
    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        candidate = Path.home() / ".cargo" / "bin" / "cargo"
        if candidate.is_file():
            cargo_bin = str(candidate)
    if cargo_bin is None or not (SHELL_RS_DIR / "Cargo.toml").is_file():
        pytest.skip("Rust cargo toolchain or shell-rs crate not available in this environment")

    env = dict(os.environ)
    env["CHATBOOK_LOOPBACK_PYTHON"] = sys.executable
    cargo_bin_dir = Path(cargo_bin).parent
    env["PATH"] = f"{cargo_bin_dir}{os.pathsep}{env.get('PATH', '')}"
    if not env.get("CARGO_HOME") and cargo_bin_dir.name == "bin":
        cargo_home = cargo_bin_dir.parent
        env["CARGO_HOME"] = str(cargo_home)
        rustup_candidate = cargo_home.parent / ".rustup"
        if not env.get("RUSTUP_HOME") and rustup_candidate.is_dir():
            env["RUSTUP_HOME"] = str(rustup_candidate)

    proc = subprocess.run(
        [
            cargo_bin,
            "test",
            "--locked",
            "--test",
            test_target,
            "--",
            "--nocapture",
        ],
        cwd=str(SHELL_RS_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Rust<->Python {test_target} failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert f"skipping {test_target}" not in proc.stderr


@pytest.mark.loopback_network
def test_rust_shell_and_python_console_host_q6_loopback_end_to_end() -> None:
    """Execute the real cross-language Rust parent <-> Python Console host loopback test."""
    _run_cargo_loopback_test("python_rust_console_loopback")


@pytest.mark.unit
def test_console_shell_route_guard_enforces_one_owner_and_rollback() -> None:
    """ADR-385 Rule 5: flipped routes canonicalize aliases, have one owner, and roll back."""
    from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard

    guard = ConsoleShellRouteGuard.from_environment(
        {"CHATBOOK_SHELL_FLIPPED_ROUTES": "console, LOGS, coding, unknown_route"}
    )
    assert guard.flipped_routes == frozenset({"chat", "logs"})
    assert guard.owns_route("chat") is True
    assert guard.owns_route("CONSOLE") is True
    assert guard.owns_route("coding") is True
    assert guard.owns_route("logs") is True
    assert guard.owns_route("settings") is False
    assert guard.should_suppress_textual_screen_poll("console") is True
    assert guard.should_suppress_textual_screen_poll("settings") is False

    # Instant rollback hands the route back to Textual.
    guard.rollback_route("CONSOLE")
    assert guard.owns_route("chat") is False
    assert guard.should_suppress_textual_screen_poll("chat") is False

    assert guard.flip_route("console") is True
    assert guard.owns_route("chat") is True
    assert guard.flip_route("library") is False

    guard.release_all()
    assert guard.flipped_routes == frozenset()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_app_console_shell_bridge_wires_real_console_runtime_and_logs_over_one_channel() -> None:
    """AppConsoleShellBridge serves logs.* + console.*, binds buffer_handler, scrubs env, and restores app."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tldw_chatbook.Canvas.control_protocol import CanvasControlBroker
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
    from tldw_chatbook.Chat.console_remote_models import (
        ConsoleEventBuffer,
        ConsoleHostIdentity,
    )
    from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Web_Server.external_shell_host import AppConsoleShellBridge
    from tldw_chatbook.Logs.shell_host_bridge import _build_demo_logs_service

    store = ConsoleChatStore()
    session = store.create_session(title="App Bridge Chat")
    store.active_session_id = session.id
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="Ready")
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
    fake_app = SimpleNamespace(
        console_runtime=runtime,
        served_canvas_control=None,
        served_canvas_handler=MagicMock(),
    )
    logs_service, _records = _build_demo_logs_service()

    class _FakeBufferHandler:
        def __init__(self) -> None:
            self.listeners: list = []

        def add_record_listener(self, cb) -> None:
            self.listeners.append(cb)

        def remove_record_listener(self, cb) -> None:
            if cb in self.listeners:
                self.listeners.remove(cb)

        def emit_live(self, level: str, name: str, formatted: str, sequence: int) -> None:
            for cb in list(self.listeners):
                cb(level, name, formatted, sequence)

    fake_buffer_handler = _FakeBufferHandler()

    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        launch = broker.issue_child("app-shell-bridge-1")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "console,logs"

        # Invalid poll_interval is rejected up front.
        with pytest.raises(ValueError, match="poll_interval"):
            AppConsoleShellBridge.from_environment(
                fake_app,
                dict(env),
                logs_service=logs_service,
                runtime_snapshot_id=snapshot_id,
                poll_interval=0.0,
                scrub_environment=False,
            )

        adapter = AppConsoleShellBridge.from_environment(
            fake_app,
            env,
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            buffer_handler=fake_buffer_handler,
        )
        assert adapter is not None
        # Control secrets + flipped routes env var must be scrubbed from mutable env.
        assert "CHATBOOK_CANVAS_CONTROL_SECRET" not in env
        assert "CHATBOOK_SHELL_FLIPPED_ROUTES" not in env
        assert adapter.route_guard.owns_route("chat") is True
        await adapter.start()
        try:
            await broker.wait_connected("app-shell-bridge-1", timeout=5.0)
            assert len(fake_buffer_handler.listeners) == 1
            assert getattr(fake_app, "_shell_route_guard", None) is adapter.route_guard

            # Live log record pushed via bound buffer_handler reaches broker as `logs.changed`.
            fake_buffer_handler.emit_live(
                "ERROR",
                "tldw.app.bridge",
                "2026-12-29 14:00:00 - tldw.app.bridge - ERROR - live bound record",
                5,
            )
            logs_evt = None
            for _ in range(5):
                evt = await broker.next_event("app-shell-bridge-1", timeout=5.0)
                if evt.message_type == "logs.changed":
                    logs_evt = evt
                    break
            assert logs_evt is not None
            assert logs_evt.payload["error_count"] >= 1

            logs_resp = await broker.request(
                "app-shell-bridge-1", "logs.snapshot.request", {"reseed": True}, timeout=5.0
            )
            assert logs_resp.payload["total_buffered"] == 4

            console_resp = await broker.request(
                "app-shell-bridge-1", "console.snapshot.request", {"request": {}}, timeout=5.0
            )
            chats = console_resp.payload["snapshot"]["chats"]
            assert len(chats) == 1
            assert chats[0]["title"] == "App Bridge Chat"

            target = {
                "server_epoch": chats[0]["server_epoch"],
                "console_id": chats[0]["console_id"],
                "session_id": session.id,
                "incarnation_id": session.incarnation_id,
            }
            tail_resp = await broker.request(
                "app-shell-bridge-1",
                "console.reply_tail.request",
                {"request": {"target": target, "message_id": msg.id, "after_offset": 0}},
                timeout=5.0,
            )
            assert tail_resp.payload["tail"]["delta"] == "Ready"

            # ADR-385 Rule 8: second bridge cannot attach while `served_canvas_control` is occupied.
            launch2 = broker.issue_child("app-shell-bridge-2")
            adapter2 = AppConsoleShellBridge.from_environment(
                fake_app,
                dict(launch2.environment),
                logs_service=logs_service,
                runtime_snapshot_id=snapshot_id,
            )
            assert adapter2 is not None
            with pytest.raises(RuntimeError, match="already attached"):
                await adapter2.start()
        finally:
            await adapter.close()
            assert adapter.route_guard.flipped_routes == frozenset()
            assert fake_app.served_canvas_control is None
            assert not hasattr(fake_app, "_shell_route_guard")
            assert fake_buffer_handler.listeners == []
    finally:
        await broker.aclose()


@pytest.mark.loopback_network
def test_rust_shell_router_and_python_unified_host_loopback_end_to_end() -> None:
    """Execute the real cross-language Rust ShellAppState <-> Python Console+Logs host test."""
    _run_cargo_loopback_test("python_rust_shell_router_loopback")


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_q6_event_on_append_beats_timer_poll_latency_benchmark() -> None:
    """ADR-385 Rule 9: Q6 event-on-append delivery latency is far below unbiased timer-poll baseline."""
    import importlib.util

    bench_path = REPO_ROOT / "scripts" / "benchmark_console_q6_latency.py"
    spec = importlib.util.spec_from_file_location("benchmark_console_q6_latency", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    result = await mod.run_benchmark(
        chunks=6,
        chunk_interval_ms=5.0,
        timer_poll_interval_s=0.25,
    )
    q6_ms = result["q6_event_on_append"]["median_ms"]
    timer_ms = result["timer_poll_baseline"]["median_ms"]
    assert q6_ms < 50.0, f"Q6 median latency unexpectedly high: {q6_ms} ms"
    assert timer_ms > q6_ms * 3.0, (
        f"expected Q6 ({q6_ms} ms) to beat timer poll ({timer_ms} ms) by >3x"
    )
