"""ADR-385 Step 4 tests: LogsShellHostBridge, guarded suspend, and Python<->Rust loopback."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import shutil
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import CanvasControlBroker
from tldw_chatbook.Logging_Config import LogsBufferHandler
from tldw_chatbook.Logs.protocol import LogsCommandResponse, LogsSnapshotResponse
from tldw_chatbook.Logs.shell_host_bridge import (
    _CONTROL_ENV_KEYS,
    LogsShellHostBridge,
    _build_demo_logs_service,
    suspend_textual_host_for_shell,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_RS_DIR = REPO_ROOT / "shell-rs"


@pytest.mark.unit
def test_from_environment_is_opt_in_and_scrubs_secret_from_mutable_env() -> None:
    service, _records = _build_demo_logs_service()
    assert (
        LogsShellHostBridge.from_environment(
            {},
            logs_service=service,
            runtime_snapshot_id="a" * 64,
        )
        is None
    )

    mutable_env = {
        "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
        "CHATBOOK_CANVAS_CONTROL_PORT": "12345",
        "CHATBOOK_CANVAS_CONTROL_CHILD_ID": "logs-scrub-1",
        "CHATBOOK_CANVAS_CONTROL_SECRET": "s" * 48,
        "CHATBOOK_CANVAS_CONTROL_VERSION": "3",
        "UNRELATED_KEY": "keep-me",
    }
    bridge = LogsShellHostBridge.from_environment(
        mutable_env,
        logs_service=service,
        runtime_snapshot_id="a" * 64,
    )
    assert bridge is not None
    # All five control env vars are scrubbed immediately so child processes never inherit them.
    for key in _CONTROL_ENV_KEYS:
        assert key not in mutable_env
    assert mutable_env["UNRELATED_KEY"] == "keep-me"


@pytest.mark.unit
def test_shell_host_bridge_imports_zero_textual_modules() -> None:
    """ADR-385 Rule 5: Logs host bridge must stay strictly Textual-free."""
    probe = """
import sys
import tldw_chatbook.Logs.shell_host_bridge  # noqa: F401
textual_mods = [m for m in sys.modules if m == "textual" or m.startswith("textual.")]
assert not textual_mods, f"unexpected textual imports: {textual_mods}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_suspend_textual_host_for_shell_resumes_on_exception_and_cancellation() -> None:
    """Carbon C3: faithful Textual App.suspend (NO try/finally) must still resume on error/cancel."""
    events: list[str] = []

    class _FaithfulTextualApp:
        def __init__(self, *, can_suspend: bool = True) -> None:
            self._driver = SimpleNamespace(can_suspend=can_suspend)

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
            # Mirror Textual 8.x App.suspend(): NO try/finally around yield,
            # and redirects stdout/stderr to sys.__stdout__/sys.__stderr__.
            events.append("suspend:enter")
            with contextlib.redirect_stdout(sys.__stdout__), contextlib.redirect_stderr(
                sys.__stderr__
            ):
                yield
            events.append("suspend:resume_application_mode")

    # 1. Normal flow preserves quiet-start stdout redirection inside suspend.
    quiet_buf = io.StringIO()
    with contextlib.redirect_stdout(quiet_buf):
        async with suspend_textual_host_for_shell(_FaithfulTextualApp()):
            print("quiet-line")
            events.append("shell:active")
    assert quiet_buf.getvalue() == "quiet-line\n"
    assert events == [
        "hidden:True",
        "batch:enter",
        "suspend:enter",
        "shell:active",
        "suspend:resume_application_mode",
        "batch:exit",
        "hidden:False",
    ]

    # 2. Body exception still runs suspend:resume_application_mode before batch:exit & hidden:False.
    events.clear()
    with pytest.raises(ValueError, match="boom"):
        async with suspend_textual_host_for_shell(_FaithfulTextualApp()):
            raise ValueError("boom")
    assert events == [
        "hidden:True",
        "batch:enter",
        "suspend:enter",
        "suspend:resume_application_mode",
        "batch:exit",
        "hidden:False",
    ]

    # 3. asyncio.CancelledError also resumes the driver cleanly before re-raising.
    events.clear()
    with pytest.raises(asyncio.CancelledError):
        async with suspend_textual_host_for_shell(_FaithfulTextualApp()):
            raise asyncio.CancelledError()
    assert events == [
        "hidden:True",
        "batch:enter",
        "suspend:enter",
        "suspend:resume_application_mode",
        "batch:exit",
        "hidden:False",
    ]

    # 4. WebDriver (can_suspend=False) fails BEFORE toggling presentation_hidden.
    events.clear()
    with pytest.raises(RuntimeError, match="does not support suspend"):
        async with suspend_textual_host_for_shell(_FaithfulTextualApp(can_suspend=False)):
            pass
    assert events == []


@pytest.mark.loopback_network
def test_logs_shell_host_bridge_full_lifecycle_worker_thread_push_and_disconnect() -> None:
    """Full loopback: auth, health, snapshot, commands, worker-thread push, shutdown, disconnect."""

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
            dict(launch.environment),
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

            # Emit from a foreign worker thread (Carbon C4: must marshal onto loop thread).
            worker_errors: list[BaseException] = []

            def _worker_emit() -> None:
                try:
                    for idx in range(5):
                        rec = logging.LogRecord(
                            name="tldw.worker",
                            level=logging.ERROR if idx == 4 else logging.INFO,
                            pathname=__file__,
                            lineno=1,
                            msg=f"worker burst {idx}",
                            args=(),
                            exc_info=None,
                        )
                        buf_handler.emit(rec)
                except BaseException as exc:  # noqa: BLE001
                    worker_errors.append(exc)

            worker = threading.Thread(target=_worker_emit)
            worker.start()
            worker.join(timeout=5.0)
            assert not worker_errors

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
            await asyncio.wait_for(bridge.wait_until_done(), timeout=2.0)
            assert bridge.shutdown_requested is True
            assert shutdown_called == [True]
        finally:
            await bridge.close()
            await broker.aclose()

    asyncio.run(scenario())


@pytest.mark.loopback_network
def test_logs_shell_host_bridge_wait_until_done_exits_on_abrupt_parent_disconnect() -> None:
    """ADR-385 Rule 2 parent loss: abrupt broker disconnect unblocks wait_until_done."""

    async def scenario() -> None:
        service, _records = _build_demo_logs_service()
        broker = CanvasControlBroker(runtime_snapshot_id="c" * 64, max_queued_events=4)
        await broker.start()
        launch = broker.issue_child("logs-parent-loss")
        bridge = LogsShellHostBridge.from_environment(
            dict(launch.environment),
            logs_service=service,
            runtime_snapshot_id="c" * 64,
        )
        assert bridge is not None
        try:
            await bridge.start()
            await broker.revoke_child("logs-parent-loss")
            await asyncio.wait_for(bridge.wait_until_done(), timeout=2.0)
            assert bridge.shutdown_requested is False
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
    if not env.get("CARGO_HOME") and cargo_bin_dir.name == "bin":
        cargo_home = cargo_bin_dir.parent
        env["CARGO_HOME"] = str(cargo_home)
        rustup_candidate = cargo_home.parent / ".rustup"
        if not env.get("RUSTUP_HOME") and rustup_candidate.is_dir():
            env["RUSTUP_HOME"] = str(rustup_candidate)

    proc = subprocess.run(
        [cargo_bin, "test", "--locked", "--test", "python_rust_loopback", "--", "--nocapture"],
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
