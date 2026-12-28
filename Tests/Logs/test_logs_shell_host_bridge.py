"""ADR-385 Step 4 tests: LogsShellHostBridge, guarded suspend, and Python<->Rust loopback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import CanvasControlBroker
from tldw_chatbook.Logging_Config import LogsBufferHandler
from tldw_chatbook.Logs.protocol import LogsCommandResponse, LogsSnapshotResponse
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    _build_demo_logs_service,
    suspend_textual_host_for_shell,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_RS_DIR = REPO_ROOT / "shell-rs"


@pytest.mark.unit
def test_from_environment_is_opt_in_and_returns_none_without_shell_env() -> None:
    service, _records = _build_demo_logs_service()
    assert (
        LogsShellHostBridge.from_environment(
            {},
            logs_service=service,
            runtime_snapshot_id="a" * 64,
        )
        is None
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_suspend_textual_host_for_shell_enforces_exact_visibility_order() -> None:
    """Rule 3 ordering: hide before hold; release suspend+batch BEFORE showing."""
    events: list[str] = []

    class _FakeApp:
        def set_presentation_hidden(self, hidden: bool) -> None:
            events.append(f"hidden:{hidden}")

        @contextlib.contextmanager
        def batch_update(self):
            events.append("batch:enter")
            try:
                yield
            finally:
                events.append("batch:exit")

        @contextlib.contextmanager
        def suspend(self):
            events.append("suspend:enter")
            try:
                yield
            finally:
                events.append("suspend:exit")

    async with suspend_textual_host_for_shell(_FakeApp()):
        events.append("shell:active")

    assert events == [
        "hidden:True",
        "batch:enter",
        "suspend:enter",
        "shell:active",
        "suspend:exit",
        "batch:exit",
        "hidden:False",
    ]


@pytest.mark.loopback_network
def test_logs_shell_host_bridge_full_lifecycle_and_buffer_push() -> None:
    """Full loopback lifecycle: auth, health, snapshot, commands, live LogsBufferHandler push, shutdown."""

    async def scenario() -> None:
        fake_app = SimpleNamespace(
            _log_buffer=deque(maxlen=100),
            _log_records=deque(maxlen=100),
            _current_logs_window=None,
            _current_log_widget=None,
        )
        buf_handler = LogsBufferHandler(fake_app)  # type: ignore[arg-type]

        persisted: dict[str, str] = {"last_level_chip": "info", "last_filter": ""}
        from tldw_chatbook.Utils.logs_service import LogsViewService

        service = LogsViewService(
            read_buffer_snapshot=buf_handler.snapshot_records,
            read_all_lines=buf_handler.snapshot_all_lines,
            read_setting=lambda _s, k, default=None: persisted.get(k, default),
            save_settings=lambda u: persisted.update(u.get("logs", {})),
        )

        # Emit an initial record before attaching.
        rec0 = logging.LogRecord(
            name="tldw.boot",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="initial boot record",
            args=(),
            exc_info=None,
        )
        buf_handler.emit(rec0)

        broker = CanvasControlBroker(runtime_snapshot_id="b" * 64, max_queued_events=4)
        await broker.start()
        launch = broker.issue_child("logs-bridge-1")

        shutdown_called: list[bool] = []
        bridge = LogsShellHostBridge.from_environment(
            launch.environment,
            logs_service=service,
            runtime_snapshot_id="b" * 64,
            on_shutdown=lambda: shutdown_called.append(True),
        )
        assert bridge is not None
        bridge.bind_buffer_handler(buf_handler)
        try:
            await bridge.start()

            health = await broker.request("logs-bridge-1", "health.request", {}, timeout=5.0)
            assert health.payload == {"status": "ok"}

            snap_msg = await broker.request(
                "logs-bridge-1", "logs.snapshot.request", {"reseed": True}, timeout=5.0
            )
            snap = LogsSnapshotResponse.from_control_message(snap_msg)
            assert snap.total_buffered == 1
            assert "initial boot record" in snap.rendered[0].message

            # Live emit through LogsBufferHandler pushes coalesced logs.changed.
            for idx in range(5):
                rec = logging.LogRecord(
                    name="tldw.live",
                    level=logging.ERROR if idx == 4 else logging.INFO,
                    pathname=__file__,
                    lineno=1,
                    msg=f"live burst {idx}",
                    args=(),
                    exc_info=None,
                )
                buf_handler.emit(rec)

            evt = await broker.next_event("logs-bridge-1", timeout=5.0)
            assert evt.message_type == "logs.changed"
            assert evt.payload["total_buffered"] == 6
            assert evt.payload["error_count"] == 1

            cmd_msg = await broker.request(
                "logs-bridge-1",
                "logs.command.request",
                {"action": "set_level", "level_chip": "error", "persist": True},
                timeout=5.0,
            )
            cmd = LogsCommandResponse.from_control_message(cmd_msg)
            assert cmd.accepted is True
            assert cmd.persisted is True
            assert persisted["last_level_chip"] == "error"
            assert cmd.snapshot is not None and cmd.snapshot.rendered_count == 1

            shutdown_msg = await broker.request(
                "logs-bridge-1", "shutdown.request", {}, timeout=5.0
            )
            assert shutdown_msg.payload == {"status": "shutting_down"}
            assert bridge.shutdown_requested is True
            assert shutdown_called == [True]
        finally:
            await bridge.close()
            await broker.aclose()

    asyncio.run(scenario())


@pytest.mark.loopback_network
def test_rust_shell_broker_and_python_host_bridge_end_to_end() -> None:
    """Execute the real cross-language Rust parent <-> Python child TCP loopback test."""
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
    # conftest.py isolates HOME per test; keep CARGO_HOME/RUSTUP_HOME on the real toolchain
    # so cargo reuses cached crates and installed toolchains without network access.
    if not env.get("CARGO_HOME") and cargo_bin_dir.name == "bin":
        cargo_home = cargo_bin_dir.parent
        env["CARGO_HOME"] = str(cargo_home)
        rustup_candidate = cargo_home.parent / ".rustup"
        if not env.get("RUSTUP_HOME") and rustup_candidate.is_dir():
            env["RUSTUP_HOME"] = str(rustup_candidate)

    proc = subprocess.run(
        [cargo_bin, "test", "--test", "python_rust_loopback", "--", "--nocapture"],
        cwd=str(SHELL_RS_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Rust<->Python loopback failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "skipping python_rust_loopback" not in proc.stderr
