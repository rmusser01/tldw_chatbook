"""Real POSIX PTY handoff and signal verification for ADR-385 Gate 5 (macOS/Linux).

Drives the real compiled ``tldw-shell --live-logs`` binary attached to a real
``pty.openpty()`` alongside the real Python ``LogsShellHostBridge`` child, and
verifies:
1. Exact full ``termios`` restoration (including ``c_cc`` / ``VMIN`` / ``VTIME``)
   across post-attach live keystrokes, burst arrow escape sequences, and quit.
2. Isolated ``SIGWINCH`` resize and isolated ``SIGCONT`` redraw after draining
   idle output, plus raw ``Ctrl+C`` clean shutdown.
3. Clean ``SIGHUP`` and ``SIGTERM`` shutdown (shell restores full ``termios``,
   exits ``128 + sig``, forwards ``CHATBOOK_SHELL_PID`` & ``CHATBOOK_SHELL_START_HIDDEN=1``,
   and reaps the Python host child with zero orphans).
4. Background process-group ``SIGTTOU`` safety when ``tcsetpgrp`` moves the
   controlling PTY's foreground group away from ``tldw-shell`` before exit.
"""

from __future__ import annotations

import fcntl
import json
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

pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32",
        reason="POSIX PTY handoff/signal suite runs on macOS/Linux",
    ),
    pytest.mark.integration,
    pytest.mark.loopback_network,
]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHELL_RS_DIR = _REPO_ROOT / "shell-rs"
#: Marker rendered by `shell-rs` ONLY after Python `--seed-demo` attaches & sends its snapshot.
_ATTACHED_MARKER = b"1 error in buffer"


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


def _wait_for_pty_marker(
    master_fd: int, marker: bytes, *, timeout_s: float = 15.0
) -> bytes:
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
        if marker in buf:
            return bytes(buf)
    raise AssertionError(
        f"PTY did not render marker {marker!r} within {timeout_s}s; tail={bytes(buf[-240:])!r}"
    )


def _spawn_live_shell_on_pty(
    binary: Path,
    *,
    meta_file: Path | None = None,
) -> tuple[subprocess.Popen[bytes], int, int, list[object]]:
    master_fd, slave_fd = pty.openpty()
    try:
        _set_pty_winsize(master_fd, 32, 100)
        initial_termios = termios.tcgetattr(slave_fd)

        if meta_file is not None:
            host_cmd = [
                sys.executable,
                "-c",
                (
                    "import json, os; "
                    f"open({str(meta_file)!r}, 'w').write(json.dumps({{"
                    "'pid': os.getpid(), "
                    "'shell_pid': os.environ.get('CHATBOOK_SHELL_PID'), "
                    "'start_hidden': os.environ.get('CHATBOOK_SHELL_START_HIDDEN')"
                    "})); "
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
    except BaseException:
        os.close(master_fd)
        os.close(slave_fd)
        raise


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


def test_posix_pty_live_logs_preserves_full_termios_and_handles_burst_escapes(
    shell_binary: Path,
) -> None:
    """Post-attach live keys + burst arrow escapes + quit restore exact full termios (including c_cc)."""
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(shell_binary)
    try:
        _wait_for_pty_marker(master_fd, _ATTACHED_MARKER, timeout_s=15.0)
        _drain_pty(master_fd, 0.1)

        # Send level switch + pause + burst arrow escape sequences + quit.
        os.write(master_fd, b"1p\x1b[A\x1b[B\x1b[Aq")
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 0

        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios == initial_termios, (
            f"termios drifted after shell exit: before={initial_termios} after={final_termios}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)


def test_posix_pty_isolated_sigwinch_and_sigcont_repaint_and_ctrl_c_clean_exit(
    shell_binary: Path,
) -> None:
    """SIGWINCH resize, isolated SIGCONT repaint, and raw Ctrl+C exit cleanly with full termios restore."""
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(shell_binary)
    try:
        _wait_for_pty_marker(master_fd, _ATTACHED_MARKER, timeout_s=15.0)
        _drain_pty(master_fd, 0.15)

        # 1. Isolated SIGWINCH resize repaint.
        _set_pty_winsize(master_fd, 44, 132)
        os.kill(proc.pid, signal.SIGWINCH)
        resized = _drain_pty(master_fd, 0.35)
        assert len(resized) > 0, "SIGWINCH must trigger repaint"

        # Wait until screen is completely idle before testing SIGCONT independently.
        _drain_pty(master_fd, 0.25)

        # 2. Isolated SIGCONT redraw on an idle screen.
        os.kill(proc.pid, signal.SIGCONT)
        resumed = _drain_pty(master_fd, 0.35)
        assert len(resumed) > 0, "SIGCONT must trigger a fresh full redraw"

        # 3. Ctrl+C under raw mode exits gracefully and restores full termios.
        os.write(master_fd, b"\x03")
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 0

        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios == initial_termios
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_posix_pty_termination_signal_restores_termios_propagates_env_and_reaps_child(
    shell_binary: Path,
    tmp_path: Path,
    sig: signal.Signals,
) -> None:
    """SIGHUP/SIGTERM exits 128+sig, restores full termios, verifies CHATBOOK_SHELL_* env, and reaps child."""
    meta_file = tmp_path / f"host-{sig.name}.json"
    proc, master_fd, slave_fd, initial_termios = _spawn_live_shell_on_pty(
        shell_binary, meta_file=meta_file
    )
    try:
        _wait_for_pty_marker(master_fd, _ATTACHED_MARKER, timeout_s=15.0)
        assert meta_file.exists(), "Python host child did not write metadata"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        host_pid = int(meta["pid"])
        assert meta["shell_pid"] == str(proc.pid)
        assert meta["start_hidden"] == "1"
        _drain_pty(master_fd, 0.1)

        os.kill(proc.pid, sig)
        exit_code = _wait_proc_while_draining(proc, master_fd, timeout_s=15.0)
        assert exit_code == 128 + sig

        assert _wait_pid_gone(host_pid, timeout_s=10.0), (
            f"Python host child {host_pid} remained alive after {sig.name}"
        )
        final_termios = termios.tcgetattr(slave_fd)
        assert final_termios == initial_termios
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        os.close(master_fd)
        os.close(slave_fd)


def test_posix_pty_background_pgrp_restore_does_not_stop_on_sigttou(
    shell_binary: Path,
) -> None:
    """When another process group holds the PTY foreground, shell exit restores termios without stopping on SIGTTOU."""
    helper = f"""
import fcntl, os, pty, select, signal, struct, subprocess, sys, termios, time

master_fd, slave_fd = pty.openpty()
fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 100, 0, 0))
initial_termios = termios.tcgetattr(slave_fd)

# Run inside a new session with slave_fd as its controlling terminal.
os.setsid()
fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
signal.signal(signal.SIGTTOU, signal.SIG_IGN)

env = dict(os.environ, TERM="xterm-256color", PYTHONPATH={str(_REPO_ROOT)!r})
proc = subprocess.Popen(
    [{str(shell_binary)!r}, "--demo"],
    stdin=slave_fd,
    stdout=slave_fd,
    stderr=slave_fd,
    env=env,
    process_group=0,
    close_fds=True,
)
# Give proc the foreground group first so ratatui::init() enters raw mode cleanly.
os.tcsetpgrp(slave_fd, proc.pid)

buf = bytearray()
deadline = time.monotonic() + 10.0
while time.monotonic() < deadline and len(buf) < 64:
    if select.select([master_fd], [], [], 0.05)[0]:
        buf.extend(os.read(master_fd, 4096))

# Move foreground process group back to this session leader so `proc` is now BACKGROUNDED.
os.tcsetpgrp(slave_fd, os.getpgrp())

# Ask the backgrounded shell to terminate via SIGTERM; without SIGTTOU handling in
# restore_terminal_safely(), tcsetattr inside ratatui::restore() would stop `proc` (SIGTTOU).
os.kill(proc.pid, signal.SIGTERM)
deadline = time.monotonic() + 10.0
rc = None
while time.monotonic() < deadline:
    rc = proc.poll()
    if rc is not None:
        break
    if select.select([master_fd], [], [], 0.05)[0]:
        try:
            os.read(master_fd, 4096)
        except OSError:
            pass
if rc is None:
    proc.kill()
    proc.wait()
    raise SystemExit("backgrounded shell hung/stopped on SIGTTOU")
assert rc == 128 + signal.SIGTERM, f"expected {{128 + signal.SIGTERM}}, got {{rc}}"
final_termios = termios.tcgetattr(slave_fd)
assert final_termios == initial_termios, f"termios mismatch: {{final_termios}} != {{initial_termios}}"
os.close(master_fd)
os.close(slave_fd)
"""
    proc = subprocess.run(
        [sys.executable, "-c", helper],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
