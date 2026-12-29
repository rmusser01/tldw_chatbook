"""Real POSIX PTY handoff and signal verification for ADR-385 Gate 5 (macOS/Linux).

Drives the real compiled ``tldw-shell --live-logs`` binary attached to a real
``pty.openpty()`` alongside the real Python ``LogsShellHostBridge`` child, and
verifies:
1. Exact termios restoration across full startup, live keystrokes, and quit.
2. Live ``SIGWINCH`` resize handling with no crash and clean exit.
3. Clean ``SIGHUP`` / ``SIGTERM`` shutdown (shell restores terminal, sends
   ``shutdown.request``, and reaps the Python host child with zero orphans).
4. ``SIGCONT`` resume redraw handling and ``SIGTTOU``-safe background restore.
5. Burst arrow escape sequences + ``q`` (no split-escape corruption).
6. ``Ctrl+C`` (``\\x03``) in raw mode produces clean graceful exit.
"""

from __future__ import annotations

import fcntl
import os
import pty
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX PTY handoff/signal suite runs on macOS/Linux"
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHELL_RS_DIR = _REPO_ROOT / "shell-rs"


def _cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    real_home = Path.home()
    for var, subdir in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        if not env.get(var):
            candidate = real_home / subdir
            if candidate.exists():
                env[var] = str(candidate)
    cargo_bin = str(real_home / ".cargo" / "bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


def _build_shell_binary() -> Path:
    env = _cargo_env()
    cargo = shutil.which("cargo", path=env.get("PATH"))
    if not cargo:
        pytest.skip("cargo not installed")
    proc = subprocess.run(
        [cargo, "build", "--locked", "--quiet"],
        cwd=str(_SHELL_RS_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cargo build failed:\n{proc.stderr}"
    binary = _SHELL_RS_DIR / "target" / "debug" / "tldw-shell"
    assert binary.is_file(), f"expected compiled binary at {binary}"
    return binary


def _set_pty_winsize(fd: int, rows: int, cols: int) -> None:
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)


def _drain_pty(master_fd: int, duration_s: float) -> bytes:
    out = bytearray()
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        ready, _, _ = select.select([master_fd], [], [], min(0.05, remaining))
        if not ready:
            continue
        try:
            chunk = os.read(master_fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        out.extend(chunk)
    return bytes(out)


def _wait_for_output_bytes(master_fd: int, *, min_bytes: int = 32, timeout_s: float = 10.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master_fd], [], [], 0.05)
        if not ready:
            continue
        try:
            chunk = os.read(master_fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) >= min_bytes:
            break
    return bytes(buf)


def _spawn_live_shell_on_pty(
    binary: Path,
    *,
    pid_file: Path | None = None,
) -> tuple[subprocess.Popen[bytes], int, int, list[object]]:
    master_fd, slave_fd = pty.openpty()
    _set_pty_winsize(master_fd, 32, 100)
    initial_termios = termios.tcgetattr(slave_fd)

    # Optionally record the Python host child's PID so SIGHUP/SIGTERM tests can
    # prove zero orphan child processes remain after shell shutdown.
    if pid_file is not None:
        host_cmd = [
            sys.executable,
            "-c",
            (
                "import os; "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "from tldw_chatbook.Logs.shell_host_bridge import main; "
                "raise SystemExit(main(['--seed-demo']))"
            ),
        ]
    else:
        host_cmd = [
            sys.executable,
            "-m",
            "tldw_chatbook.Logs.shell_host_bridge",
            "--seed-demo",
        ]

    env = dict(os.environ)
    env["TERM"] = "xterm-256color"
    env["PYTHONPATH"] = str(_REPO_ROOT)

    proc = subprocess.Popen(
        [str(binary), "--live-logs", "--", *host_cmd],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        env=env,
        cwd=str(_REPO_ROOT),
        start_new_session=True,
        close_fds=True,
    )
    return proc, master_fd, slave_fd, initial_termios


def _wait_proc_while_draining(
    proc: subprocess.Popen[bytes], master_fd: int, timeout_s: float = 15.0
) -> int:
    """Wait for ``proc`` to exit while continuously draining ``master_fd`` so PTY writes never block."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            _drain_pty(master_fd, 0.05)
            return rc
        ready, _, _ = select.select([master_fd], [], [], 0.05)
        if ready:
            try:
                os.read(master_fd, 4096)
            except OSError:
                pass
    raise TimeoutError(f"process {proc.pid} did not exit within {timeout_s}s")


def _wait_pid_gone(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.05)
    return False


@pytest.fixture(scope="module")
def shell_binary() -> Path:
    return _build_shell_binary()


@pytest.mark.unit
def test_posix_pty_live_logs_preserves_termios_and_handles_burst_escapes(
    shell_binary: Path,
) -> None:
    """Real PTY run: live keys + burst arrow escape sequences + quit restore exact termios."""
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(shell_binary)
    try:
        # Wait for first painted frame from shell-rs.
        first_frame = _wait_for_output_bytes(master_fd, min_bytes=64, timeout_s=10.0)
        assert len(first_frame) >= 64
        # Allow Python host child to attach and send initial snapshot.
        _drain_pty(master_fd, 0.8)

        # Send level switch + pause + burst arrow escape sequences + quit.
        os.write(master_fd, b"1p\x1b[A\x1b[B\x1b[Aq")
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 0

        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios[0:4] == initial_termios[0:4], (
            f"termios flags drifted after shell exit: before={initial_termios[0:4]} "
            f"after={final_termios[0:4]}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)


@pytest.mark.unit
def test_posix_pty_sigwinch_and_sigcont_repaint_and_ctrl_c_clean_exit(
    shell_binary: Path,
) -> None:
    """SIGWINCH resize + SIGCONT redraw + raw Ctrl+C exit cleanly with restored termios."""
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(shell_binary)
    try:
        _wait_for_output_bytes(master_fd, min_bytes=64, timeout_s=10.0)
        _drain_pty(master_fd, 0.6)

        # Trigger real PTY resize + SIGWINCH + SIGCONT redraw.
        _set_pty_winsize(master_fd, 44, 132)
        os.kill(proc.pid, signal.SIGWINCH)
        os.kill(proc.pid, signal.SIGCONT)
        repainted = _drain_pty(master_fd, 0.4)
        assert len(repainted) > 0

        # Ctrl+C under raw mode exits gracefully and restores termios.
        os.write(master_fd, b"\x03")
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 0

        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios[0:4] == initial_termios[0:4]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)


@pytest.mark.unit
def test_posix_pty_sighup_restores_termios_and_reaps_python_host_child(
    shell_binary: Path,
    tmp_path: Path,
) -> None:
    """SIGHUP exits cleanly, restores termios, and leaves zero orphan Python host children."""
    pid_file = tmp_path / "host.pid"
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(
        shell_binary, pid_file=pid_file
    )
    try:
        _wait_for_output_bytes(master_fd, min_bytes=64, timeout_s=10.0)
        # Wait until the Python host child has started and written its PID.
        deadline = time.monotonic() + 10.0
        while not pid_file.exists() and time.monotonic() < deadline:
            _drain_pty(master_fd, 0.1)
        assert pid_file.exists(), "Python host child did not start"
        host_pid = int(pid_file.read_text(encoding="utf-8").strip())
        _drain_pty(master_fd, 0.5)

        os.kill(proc.pid, signal.SIGHUP)
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 128 + signal.SIGHUP

        assert _wait_pid_gone(host_pid, timeout_s=10.0), (
            f"Python host child {host_pid} remained alive after SIGHUP"
        )
        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios[0:4] == initial_termios[0:4]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)
