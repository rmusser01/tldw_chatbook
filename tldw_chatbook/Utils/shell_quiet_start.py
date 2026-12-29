"""ADR-385 Rule 2 & Gate 3: quiet startup, pre-show terminal handoff, and shell watch.

This module is rank-0 kernel code (stdlib-only at module scope) so it can be
imported at the very first line of ``tldw-cli`` and ``python -m tldw_chatbook.app``
before ``Backup_Recovery``, ``config``, ``DB``, or ``textual`` are ever loaded.

Outside shell mode (when none of ``CHATBOOK_SHELL_START_HIDDEN``,
``CHATBOOK_SHELL_START_LOG``, ``CHATBOOK_SHELL_PID``, or
``CHATBOOK_SHELL_TERM_ANSWERED`` are set), every entry point in this module is
an explicit no-op.
"""

from __future__ import annotations

import _thread
import contextlib
import ctypes
import io
import os
import signal
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TextIO

#: Environment contract shared between the parent Rust shell and Python host.
ENV_START_HIDDEN = "CHATBOOK_SHELL_START_HIDDEN"
ENV_START_LOG = "CHATBOOK_SHELL_START_LOG"
ENV_TERM_ANSWERED = "CHATBOOK_SHELL_TERM_ANSWERED"
ENV_TERM_SIXEL = "CHATBOOK_SHELL_TERM_SIXEL"
ENV_TERM_TGP = "CHATBOOK_SHELL_TERM_TGP"
ENV_TERM_CELL = "CHATBOOK_SHELL_TERM_CELL"
ENV_TERM_SIZE = "CHATBOOK_SHELL_TERM_SIZE"
ENV_TERM_START_MODES = "CHATBOOK_SHELL_TERM_START_MODES"
ENV_SHELL_PID = "CHATBOOK_SHELL_PID"
ENV_SHELL_LOSS_EXIT_S = "CHATBOOK_SHELL_LOSS_EXIT_S"

#: Process exit codes reserved for shell-managed lifecycle transitions (ADR-385 Rule 2).
EXIT_SHELL_LOST = 75
EXIT_RECOVERY_RESTART_REQUESTED = 76

#: Default bounded graceful-shutdown grace after parent shell loss (ADR-385 Rule 2).
DEFAULT_SHELL_LOSS_EXIT_S = 120.0

#: Bounded in-memory cap for direct ``sys.__stdout__`` writes held while hidden.
_MAX_HELD_CONSOLE_CHARS = 8 * 1024 * 1024

#: Terminal reset sequence written if the parent shell vanishes before the app takes over.
MODE_RESET = (
    "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1006l\x1b[?2004l"
    "\x1b[?1004l\x1b[<u\x1b[?25h\x1b[?1049l\x1b[0m"
)


@dataclass(frozen=True)
class ShellTerminalImageCapabilities:
    """Terminal image capabilities probed once by the parent shell (ADR-385 Q8)."""

    terminal_answered: bool
    sixel: bool
    tgp: bool
    cell_width: int
    cell_height: int
    cell_from_terminal: bool


@dataclass(frozen=True)
class PreShowTerminalHandoff:
    """Callbacks registered by a shell transport bridge for pre-show terminal leases.

    The shell yields terminal ownership in ``acquire(reason)`` and reclaims it
    in ``release(reason)``. The host performs password prompting or recovery UI
    directly on the terminal; the shell never receives credentials (ADR-385 Rule 1).
    """

    acquire: Callable[[str], None]
    release: Callable[[str], None]


@dataclass
class QuietStartState:
    """Process-global quiet-start state captured during ``activate_quiet_start``."""

    active: bool = False
    start_hidden: bool = False
    log_path: str | None = None
    log_stream: TextIO | None = None
    log_is_devnull: bool = False
    log_open_error: str | None = None
    original_stdout: TextIO | None = None
    original_stderr: TextIO | None = None
    console_stream: HeldConsoleStream | None = None
    shell_pid: int | None = None
    start_console_modes: tuple[int, int] | None = None
    watch_thread: threading.Thread | None = None


class HeldConsoleStream:
    """Proxy for ``sys.__stdout__`` that holds direct console writes while hidden.

    Libraries such as ``textual_image`` write Kitty graphics escape sequences
    directly to ``sys.__stdout__`` outside Textual's driver. While the shell
    owns the terminal (``hidden=True``), those writes are held in order up to
    ``_MAX_HELD_CONSOLE_CHARS`` (latching overflow so later chunks cannot tear
    an escape sequence) and flushed atomically when Textual shows its screen.
    Writes from the registered ``driver_thread`` or while visible pass through.
    """

    def __init__(self, real: TextIO, *, max_chars: int = _MAX_HELD_CONSOLE_CHARS) -> None:
        self._real = real
        self._max_chars = max(1, int(max_chars))
        self._lock = threading.Lock()
        self.hidden: bool = True
        self.driver_thread: int | None = None
        self._held: list[str] = []
        self._overflowed: bool = False
        self.held_chars: int = 0
        self.held_writes: int = 0
        self.dropped_chars: int = 0
        self.released_writes: int = 0
        self.released_chars: int = 0

    @property
    def real_stream(self) -> TextIO:
        """Underlying unwrapped console stream."""
        return self._real

    def _write_locked(self, data: str) -> int:
        if not self.hidden or threading.get_ident() == self.driver_thread:
            return self._real.write(data)
        self.held_writes += 1
        if self._overflowed or self.held_chars + len(data) > self._max_chars:
            # Latch overflow until next show so partial trailing escape chunks
            # cannot form torn/unterminated APC sequences.
            self._overflowed = True
            self.dropped_chars += len(data)
        else:
            self._held.append(data)
            self.held_chars += len(data)
        return len(data)

    def write(self, data: str) -> int:
        with self._lock:
            return self._write_locked(data)

    def writelines(self, lines: Iterable[str]) -> None:
        with self._lock:
            for line in lines:
                self._write_locked(line)

    def flush(self) -> None:
        with self._lock:
            if not self.hidden or threading.get_ident() == self.driver_thread:
                self._real.flush()

    def release_for_show(self) -> list[str]:
        """Mark visible and drain held console writes in exact emission order."""
        with self._lock:
            held = self._held
            self._held = []
            self._overflowed = False
            self.released_writes += len(held)
            self.released_chars += self.held_chars
            self.held_chars = 0
            self.hidden = False
            return held

    def release_and_flush_for_show(self) -> int:
        """Atomically flush all held chunks to the real stream and mark visible.

        Call after Textual switches to its alternate screen so no concurrent
        write can race ahead of held chunks.
        """
        with self._lock:
            held = self._held
            self._held = []
            self._overflowed = False
            count = len(held)
            self.released_writes += count
            self.released_chars += self.held_chars
            self.held_chars = 0
            if held:
                for chunk in held:
                    self._real.write(chunk)
                self._real.flush()
            self.hidden = False
            return count

    def flush_held_to_real(self, chunks: list[str]) -> None:
        """Write previously drained chunks to the real console stream."""
        if not chunks:
            return
        with self._lock:
            for chunk in chunks:
                self._real.write(chunk)
            self._real.flush()

    def hide(self) -> None:
        """Re-engage holding while the host is hidden behind the shell."""
        self.set_hidden(True)

    def set_hidden(self, hidden: bool) -> bool:
        """Atomically update hidden state and return the previous value."""
        with self._lock:
            previous = self.hidden
            self.hidden = bool(hidden)
            return previous

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


_STATE_LOCK = threading.Lock()
_STATE = QuietStartState()
_APP_WATCH_HANDOFF = threading.Event()
_PRE_SHOW_HANDOFF: PreShowTerminalHandoff | None = None
_PRE_SHOW_DEPTH = 0
_RECOVERY_RESTART_HANDLER: Callable[[Any], None] | None = None
_WIN32_KERNEL32: Any = None


def is_shell_start_requested(env: Mapping[str, str] | None = None) -> bool:
    """Return True if any shell quiet-start environment signal is present."""
    source = os.environ if env is None else env
    if (source.get("CHATBOOK_SERVED_CHILD") or "").strip() == "1":
        return False
    return (
        source.get(ENV_START_HIDDEN) == "1"
        or bool((source.get(ENV_START_LOG) or "").strip())
        or parse_shell_pid(source) is not None
    )


def is_shell_managed(env: Mapping[str, str] | None = None) -> bool:
    """Return True when the process is running under a parent ratatui shell.

    Explicitly excludes ``textual-serve`` web children (``CHATBOOK_SERVED_CHILD=1``)
    and never keys on ``CHATBOOK_CANVAS_CONTROL_PORT`` alone because served mode
    reuses that transport without a ratatui parent shell (ADR-385 Rules 3 & 8).
    """
    source = os.environ if env is None else env
    if (source.get("CHATBOOK_SERVED_CHILD") or "").strip() == "1":
        return False
    with _STATE_LOCK:
        active = _STATE.active
    return active or is_shell_start_requested(source)


def parse_shell_pid(env: Mapping[str, str] | None = None) -> int | None:
    """Parse positive integer ``CHATBOOK_SHELL_PID``, returning None if unset/invalid."""
    source = os.environ if env is None else env
    raw = (source.get(ENV_SHELL_PID) or "").strip()
    if not raw or not raw.isdigit():
        return None
    pid = int(raw)
    return pid if pid > 0 else None


def parse_shell_loss_exit_seconds(env: Mapping[str, str] | None = None) -> float:
    """Parse bounded shutdown deadline on shell loss (default 120 s per ADR-385 Rule 2)."""
    source = os.environ if env is None else env
    raw = (source.get(ENV_SHELL_LOSS_EXIT_S) or "").strip()
    if not raw:
        return DEFAULT_SHELL_LOSS_EXIT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_SHELL_LOSS_EXIT_S
    if value <= 0.0 or value != value:
        return DEFAULT_SHELL_LOSS_EXIT_S
    return min(value, 600.0)


def parse_shell_term_size(env: Mapping[str, str] | None = None) -> tuple[int, int] | None:
    """Parse ``CHATBOOK_SHELL_TERM_SIZE`` (``COLSxROWS``) into positive ``(cols, rows)``."""
    source = os.environ if env is None else env
    raw = (source.get(ENV_TERM_SIZE) or "").strip()
    cols_s, sep, rows_s = raw.partition("x")
    if not sep or not cols_s.isdigit() or not rows_s.isdigit():
        return None
    cols, rows = int(cols_s), int(rows_s)
    if cols <= 0 or rows <= 0:
        return None
    return (cols, rows)


def parse_shell_start_console_modes(
    env: Mapping[str, str] | None = None,
) -> tuple[int, int] | None:
    """Parse ``CHATBOOK_SHELL_TERM_START_MODES`` (``IN_MODE,OUT_MODE``) for Windows restore."""
    source = os.environ if env is None else env
    raw = (source.get(ENV_TERM_START_MODES) or "").strip()
    in_s, sep, out_s = raw.partition(",")
    if not sep or not in_s.strip().isdigit() or not out_s.strip().isdigit():
        return None
    return (int(in_s.strip()), int(out_s.strip()))


def parse_shell_image_capabilities(
    env: Mapping[str, str] | None = None,
) -> ShellTerminalImageCapabilities | None:
    """Parse shell-probed image capabilities (ADR-385 Q8), or None if unset."""
    source = os.environ if env is None else env
    answered_raw = source.get(ENV_TERM_ANSWERED)
    if answered_raw is None:
        return None
    width_s, sep, height_s = (source.get(ENV_TERM_CELL) or "").strip().partition("x")
    known = bool(
        sep
        and width_s.isdigit()
        and height_s.isdigit()
        and int(width_s) > 0
        and int(height_s) > 0
    )
    cell_width, cell_height = (int(width_s), int(height_s)) if known else (10, 20)
    return ShellTerminalImageCapabilities(
        terminal_answered=answered_raw.strip() == "1",
        sixel=(source.get(ENV_TERM_SIXEL) or "").strip() == "1",
        tgp=(source.get(ENV_TERM_TGP) or "").strip() == "1",
        cell_width=cell_width,
        cell_height=cell_height,
        cell_from_terminal=known,
    )


def _open_owner_only_append(path: str) -> TextIO:
    """Open ``path`` for UTF-8 line-buffered append with strict owner-only guards.

    Rejects NUL bytes, symlinks (``O_NOFOLLOW``), FIFOs/non-regular files,
    hard-linked files (``st_nlink > 1``), and foreign-owned files, and tightens
    pre-existing file permissions to ``0o600`` on POSIX (ADR-029).
    """
    if "\x00" in path:
        raise ValueError("NUL byte in CHATBOOK_SHELL_START_LOG path")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    for attr in ("O_CLOEXEC", "O_NOFOLLOW", "O_NONBLOCK", "O_NOCTTY"):
        flag = getattr(os, attr, 0)
        if flag:
            flags |= flag
    fd = os.open(path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("CHATBOOK_SHELL_START_LOG must be a regular file")
        if hasattr(os, "geteuid"):
            if st.st_uid != os.geteuid():
                raise PermissionError("CHATBOOK_SHELL_START_LOG is not owned by current user")
            if st.st_nlink != 1:
                raise PermissionError("CHATBOOK_SHELL_START_LOG must not be hard-linked")
            if stat.S_IMODE(st.st_mode) != 0o600 and hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", encoding="utf-8", errors="replace", buffering=1, newline="\n")
    except Exception:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def _get_win32_kernel32() -> Any:
    """Return a private typed ``kernel32`` WinDLL with 64-bit-safe HANDLE signatures."""
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is not None:
        return _WIN32_KERNEL32
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        return None
    from ctypes import wintypes

    k32 = win_dll_cls("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetStdHandle.argtypes = [wintypes.DWORD]
    k32.GetStdHandle.restype = wintypes.HANDLE
    k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetConsoleMode.restype = wintypes.BOOL
    _WIN32_KERNEL32 = k32
    return k32


def _is_posix_zombie(pid: int) -> bool:
    """On Linux, return True if ``/proc/<pid>/stat`` reports state ``Z`` (zombie)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
            data = fh.read()
        rparen = data.rfind(")")
        if rparen == -1:
            return False
        fields = data[rparen + 2 :].split()
        return bool(fields) and fields[0] == "Z"
    except OSError:
        return False


def _is_parent_shell_alive(
    shell_pid: int,
    *,
    initial_ppid: int | None = None,
    win32_kernel32: Any = None,
) -> bool:
    """Return True if ``shell_pid`` still exists as our live parent/process."""
    if shell_pid <= 0:
        return False
    if sys.platform == "win32" or win32_kernel32 is not None:
        k32 = win32_kernel32 if win32_kernel32 is not None else _get_win32_kernel32()
        if k32 is None:
            return True
        synchronize = 0x00100000
        handle = k32.OpenProcess(synchronize, False, int(shell_pid))
        if not handle:
            return False
        try:
            wait_result = k32.WaitForSingleObject(handle, 0)
            # WAIT_TIMEOUT (0x102) => still running; WAIT_OBJECT_0 (0) => exited.
            return wait_result == 0x00000102
        finally:
            k32.CloseHandle(handle)

    # POSIX: detect reparenting to PID 1 / subreaper even if PID was recycled or
    # parent exited just before initial_ppid was sampled.
    current_ppid = os.getppid()
    if initial_ppid is not None and initial_ppid == shell_pid and current_ppid != shell_pid:
        return False
    if current_ppid == 1 and shell_pid != 1:
        return False
    try:
        os.kill(shell_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    if _is_posix_zombie(shell_pid):
        return False
    return True


def _restore_windows_console_modes(modes: tuple[int, int]) -> bool:
    """Restore saved Win32 input/output console modes (ADR-385 Rules 2 & 3)."""
    k32 = _get_win32_kernel32()
    if k32 is None:
        return False
    in_mode, out_mode = modes
    ok = True
    for std_id, mode in ((-10 & 0xFFFFFFFF, in_mode), (-11 & 0xFFFFFFFF, out_mode)):
        handle = k32.GetStdHandle(std_id)
        if not handle or handle == ctypes.c_void_p(-1).value:
            ok = False
            continue
        if not k32.SetConsoleMode(handle, mode):
            ok = False
    return ok


def restore_terminal_modes_safely(stream: TextIO | None = None) -> bool:
    """Best-effort terminal mode reset that never hangs on background ``SIGTTOU``.

    Uses per-thread ``signal.pthread_sigmask`` (restoring the caller's exact
    prior mask) on POSIX so it is safe to call from background watchdog threads.
    On Windows classic ``conhost.exe``, enables ``ENABLE_VIRTUAL_TERMINAL_PROCESSING``
    before writing ``MODE_RESET``, then restores shell-supplied ``start_modes``
    in ``finally`` (ADR-385 Rules 2 & 3).
    """
    with _STATE_LOCK:
        start_modes = _STATE.start_console_modes

    if sys.platform == "win32" and start_modes is not None:
        # Ensure VT processing (0x0004) is active while MODE_RESET is emitted.
        with contextlib.suppress(Exception):
            _restore_windows_console_modes((start_modes[0], start_modes[1] | 0x0004))

    target = stream
    if target is None:
        candidates: list[Any] = [sys.__stdout__, sys.__stderr__]
        for candidate in candidates:
            raw = (
                candidate.real_stream
                if isinstance(candidate, HeldConsoleStream)
                else candidate
            )
            if raw is None:
                continue
            try:
                if raw.isatty():
                    target = raw
                    break
            except Exception:  # noqa: BLE001 -- fall back to first non-None candidate
                continue
        if target is None:
            raw0 = sys.__stdout__
            target = raw0.real_stream if isinstance(raw0, HeldConsoleStream) else raw0
    if target is None:
        if sys.platform == "win32" and start_modes is not None:
            with contextlib.suppress(Exception):
                _restore_windows_console_modes(start_modes)
        return False

    has_pthread_sigmask = hasattr(signal, "pthread_sigmask") and hasattr(signal, "SIGTTOU")
    prev_mask: set[int] | None = None
    if has_pthread_sigmask:
        with contextlib.suppress(OSError, ValueError):
            prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
    try:
        target.write(MODE_RESET)
        target.flush()
        return True
    except Exception:  # noqa: BLE001 -- best-effort terminal cleanup on shell loss
        return False
    finally:
        if prev_mask is not None:
            with contextlib.suppress(OSError, ValueError):
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        if sys.platform == "win32" and start_modes is not None:
            with contextlib.suppress(Exception):
                _restore_windows_console_modes(start_modes)


def _watch_shell_from_start(
    shell_pid: int,
    *,
    exit_grace_s: float,
    poll_interval_s: float = 0.05,
    initial_ppid: int | None = None,
    on_shell_loss: Callable[[], None] | None = None,
    force_exit_fn: Callable[[int], Any] = os._exit,
    interrupt_fn: Callable[[], None] = _thread.interrupt_main,
) -> None:
    """Watch ``shell_pid`` from earliest import until the app hands off the watch.

    If the parent shell exits before the running app's control-channel watch
    takes over, restores terminal modes first, interrupts the main thread so
    ordinary bounded shutdown can run, and enforces ``EXIT_SHELL_LOST`` after
    ``exit_grace_s``.
    """
    while not _APP_WATCH_HANDOFF.is_set():
        if not _is_parent_shell_alive(shell_pid, initial_ppid=initial_ppid):
            break
        _APP_WATCH_HANDOFF.wait(poll_interval_s)

    if _APP_WATCH_HANDOFF.is_set():
        return

    if on_shell_loss is not None:
        with contextlib.suppress(Exception):
            on_shell_loss()
    else:
        restore_terminal_modes_safely()

    with contextlib.suppress(Exception):
        interrupt_fn()

    deadline = time.monotonic() + max(0.0, exit_grace_s)
    while not _APP_WATCH_HANDOFF.is_set():
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            force_exit_fn(EXIT_SHELL_LOST)
            return
        _APP_WATCH_HANDOFF.wait(min(0.05, remaining))


def handoff_shell_watch_to_app() -> None:
    """Disarm the early import-time shell watcher once the live app takes over."""
    _APP_WATCH_HANDOFF.set()


def activate_quiet_start(
    env: Mapping[str, str] | None = None,
    *,
    start_watch: bool = True,
) -> QuietStartState:
    """Activate ADR-385 Rule 2 quiet start idempotently if shell env vars are set.

    - Redirects ``sys.stdout`` and ``sys.stderr`` to ``CHATBOOK_SHELL_START_LOG``
      (owner-only ``0o600`` regular file on POSIX), or to ``os.devnull`` when
      ``CHATBOOK_SHELL_START_HIDDEN=1`` has no log path or log open fails, so
      nothing can ever write to the parent shell's terminal before first show.
    - Wraps ``sys.__stdout__`` in :class:`HeldConsoleStream` when
      ``CHATBOOK_SHELL_START_HIDDEN=1``.
    - Starts the early parent-shell watchdog daemon when ``CHATBOOK_SHELL_PID``
      is set.
    """
    source = os.environ if env is None else env
    with _STATE_LOCK:
        if _STATE.active:
            return _STATE
        if not is_shell_start_requested(source):
            return _STATE

        _APP_WATCH_HANDOFF.clear()
        start_hidden = source.get(ENV_START_HIDDEN) == "1"
        log_path = (source.get(ENV_START_LOG) or "").strip() or None

        _STATE.original_stdout = sys.stdout
        _STATE.original_stderr = sys.stderr
        _STATE.start_hidden = start_hidden
        _STATE.start_console_modes = parse_shell_start_console_modes(source)

        redirect_stream: TextIO | None = None
        if log_path:
            try:
                redirect_stream = _open_owner_only_append(log_path)
                _STATE.log_path = log_path
                _STATE.log_is_devnull = False
                _STATE.log_open_error = None
            except Exception as exc:  # noqa: BLE001 -- fail-quiet to devnull when hidden
                _STATE.log_open_error = type(exc).__name__
                if not start_hidden:
                    raise
        if redirect_stream is None and start_hidden:
            redirect_stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
            _STATE.log_is_devnull = True

        if redirect_stream is not None:
            _STATE.log_stream = redirect_stream
            sys.stdout = redirect_stream
            sys.stderr = redirect_stream

        if start_hidden and sys.__stdout__ is not None:
            if isinstance(sys.__stdout__, HeldConsoleStream):
                _STATE.console_stream = sys.__stdout__
            else:
                held = HeldConsoleStream(sys.__stdout__)
                _STATE.console_stream = held
                sys.__dict__["__stdout__"] = held

        shell_pid = parse_shell_pid(source)
        _STATE.shell_pid = shell_pid
        if start_watch and shell_pid is not None:
            initial_ppid = os.getppid() if sys.platform != "win32" else None
            grace_s = parse_shell_loss_exit_seconds(source)
            watcher = threading.Thread(
                target=_watch_shell_from_start,
                kwargs={
                    "shell_pid": shell_pid,
                    "exit_grace_s": grace_s,
                    "initial_ppid": initial_ppid,
                },
                daemon=True,
                name="chatbook-shell-watch-start",
            )
            watcher.start()
            _STATE.watch_thread = watcher

        _STATE.active = True
        return _STATE


def get_quiet_start_state() -> QuietStartState:
    """Return the current process quiet-start state snapshot."""
    with _STATE_LOCK:
        return _STATE


def is_stderr_redirected_to_start_log() -> bool:
    """Return True when quiet start redirected ``sys.stderr`` to a disk start log."""
    with _STATE_LOCK:
        return (
            _STATE.active
            and _STATE.log_stream is not None
            and not _STATE.log_is_devnull
            and sys.stderr is _STATE.log_stream
        )


def seed_textual_image_capabilities(
    env: Mapping[str, str] | None = None,
    *,
    fallback_when_missing: bool = False,
) -> tuple[bool, str]:
    """Seed ``textual_image`` from shell-probed capabilities (ADR-385 Q8).

    Supports both ``textual-image 0.9+`` (``_terminal.probe_terminal._result``)
    and ``textual-image 0.6–0.8`` (``_terminal.get_cell_size._result`` + non-TTY
    ``textual_image.renderable`` import followed by explicit ``renderable.Image``
    selection). Must run BEFORE ``textual_image.widget`` is imported so no escape
    query or stdin capture ever touches the shell's terminal.

    Returns:
        ``(True, "seeded" | "seeded_v08")`` on success, else ``(False, reason)``
        where reason is ``"not_provided"``, ``"missing_dependency"``, or
        ``"unsupported_seam"``.
    """
    caps = parse_shell_image_capabilities(env)
    if caps is None:
        if not fallback_when_missing:
            return False, "not_provided"
        caps = ShellTerminalImageCapabilities(
            terminal_answered=False,
            sixel=False,
            tgp=False,
            cell_width=10,
            cell_height=20,
            cell_from_terminal=False,
        )

    try:
        from textual_image import _terminal  # type: ignore[import-not-found]
    except ImportError:
        return False, "missing_dependency"

    cell_cls = getattr(_terminal, "CellSize", None)
    caps_cls = getattr(_terminal, "TerminalCapabilities", None)
    probe_fn = getattr(_terminal, "probe_terminal", None)
    if callable(cell_cls) and callable(caps_cls) and probe_fn is not None:
        try:
            cell = cell_cls(caps.cell_width, caps.cell_height)
            answer = caps_cls(cell, sixel=caps.sixel, tgp=caps.tgp)
            probe_fn._result = answer  # type: ignore[attr-defined]
            return True, "seeded"
        except Exception:  # noqa: BLE001 -- fail-safe if upstream changes private signature
            return False, "unsupported_seam"

    # textual-image 0.6.x–0.8.x seam: seed get_cell_size._result and import
    # textual_image.renderable with sys.__stdout__ temporarily non-TTY so neither
    # sixel.query_terminal_support() nor tgp.query_terminal_support() runs.
    get_cell_size_fn = getattr(_terminal, "get_cell_size", None)
    if callable(cell_cls) and callable(get_cell_size_fn):
        try:
            get_cell_size_fn._result = cell_cls(caps.cell_width, caps.cell_height)  # type: ignore[attr-defined]
            saved_dunder_stdout = sys.__stdout__
            sys.__dict__["__stdout__"] = io.StringIO()
            try:
                import importlib

                renderable: Any = importlib.import_module("textual_image.renderable")
            finally:
                sys.__dict__["__stdout__"] = saved_dunder_stdout

            if caps.sixel and hasattr(renderable, "SixelImage"):
                renderable.Image = renderable.SixelImage
            elif caps.tgp and hasattr(renderable, "TGPImage"):
                renderable.Image = renderable.TGPImage
            elif hasattr(renderable, "HalfcellImage"):
                renderable.Image = renderable.HalfcellImage
            else:
                return False, "unsupported_seam"
            return True, "seeded_v08"
        except Exception:  # noqa: BLE001 -- fail-safe if upstream changes private signature
            return False, "unsupported_seam"

    return False, "unsupported_seam"


def register_pre_show_terminal_handoff(
    handoff: PreShowTerminalHandoff | None,
) -> PreShowTerminalHandoff | None:
    """Register (or clear) the shell's pre-show terminal handoff callbacks."""
    global _PRE_SHOW_HANDOFF
    with _STATE_LOCK:
        previous = _PRE_SHOW_HANDOFF
        _PRE_SHOW_HANDOFF = handoff
        return previous


@contextlib.contextmanager
def request_pre_show_terminal(reason: str) -> Iterator[None]:
    """Borrow the terminal from the parent shell for pre-show unlock or recovery.

    Outside shell mode (when neither quiet start nor a handoff handler is active),
    this context manager is a zero-overhead no-op.

    Under hidden shell mode (``start_hidden=True``), FAILS CLOSED with
    ``RuntimeError("pre_show_terminal_handoff_unavailable")`` if no
    :class:`PreShowTerminalHandoff` has been registered, so the host can never
    race the parent ratatui shell for stdin or leak master-password keystrokes
    (ADR-385 Rules 1–3).
    """
    global _PRE_SHOW_DEPTH
    with _STATE_LOCK:
        handoff = _PRE_SHOW_HANDOFF
        active = _STATE.active
        start_hidden = _STATE.start_hidden
        if not active and handoff is None:
            noop = True
            fail_closed = False
        elif start_hidden and handoff is None:
            noop = False
            fail_closed = True
        else:
            noop = False
            fail_closed = False
            nested = _PRE_SHOW_DEPTH > 0
            _PRE_SHOW_DEPTH += 1
            saved_stdout = sys.stdout
            saved_stderr = sys.stderr
            console_stream = _STATE.console_stream
            prior_hidden = False
            real_stdout = (
                console_stream.real_stream
                if console_stream is not None
                else (_STATE.original_stdout or sys.__stdout__)
            )
            real_stderr = _STATE.original_stderr or sys.__stderr__

    if noop:
        yield
        return
    if fail_closed:
        raise RuntimeError("pre_show_terminal_handoff_unavailable")

    acquired = False
    toggled_console = False
    try:
        if not nested:
            if handoff is not None:
                handoff.acquire(reason)
                acquired = True
            if console_stream is not None:
                prior_hidden = console_stream.set_hidden(False)
                toggled_console = True
            if active and _STATE.log_stream is not None:
                if real_stdout is not None:
                    sys.stdout = real_stdout
                if real_stderr is not None:
                    sys.stderr = real_stderr
        yield
    finally:
        with _STATE_LOCK:
            _PRE_SHOW_DEPTH = max(0, _PRE_SHOW_DEPTH - 1)
            closing_outer = _PRE_SHOW_DEPTH == 0
        if closing_outer:
            if active and _STATE.log_stream is not None:
                for stream in (real_stdout, real_stderr):
                    if stream is not None:
                        with contextlib.suppress(Exception):
                            stream.flush()
                sys.stdout = saved_stdout
                sys.stderr = saved_stderr
            if toggled_console and console_stream is not None:
                console_stream.set_hidden(prior_hidden)
            if acquired and handoff is not None:
                handoff.release(reason)


def register_shell_recovery_restart_handler(
    handler: Callable[[Any], None] | None,
) -> Callable[[Any], None] | None:
    """Register (or clear) the shell handler for ``RecoveryRestart`` (ADR-385 Rule 2)."""
    global _RECOVERY_RESTART_HANDLER
    with _STATE_LOCK:
        previous = _RECOVERY_RESTART_HANDLER
        _RECOVERY_RESTART_HANDLER = handler
        return previous


def dispatch_shell_recovery_restart(request: Any) -> bool:
    """Hand a validated ``RecoveryRestart`` to the parent shell if a handler is active.

    Raises:
        RuntimeError: When running under a parent shell (``is_shell_managed()``)
            with no registered restart handler, failing closed rather than
            spawning an unmanaged recovery TUI onto terminal fds ``0/1/2``.

    Returns:
        True when the shell handler accepted the restart request (caller should
        exit with ``EXIT_RECOVERY_RESTART_REQUESTED``); False outside shell mode.
    """
    with _STATE_LOCK:
        handler = _RECOVERY_RESTART_HANDLER
    if handler is None:
        if is_shell_managed():
            raise RuntimeError("shell_recovery_restart_handler_unavailable")
        return False
    handler(request)
    return True


def _reset_quiet_start_for_tests() -> None:
    """Reset process-global quiet-start state (test helper only)."""
    global _PRE_SHOW_HANDOFF, _PRE_SHOW_DEPTH, _RECOVERY_RESTART_HANDLER
    _APP_WATCH_HANDOFF.set()
    with _STATE_LOCK:
        if _STATE.log_stream is not None:
            with contextlib.suppress(Exception):
                _STATE.log_stream.close()
        if _STATE.original_stdout is not None:
            sys.stdout = _STATE.original_stdout
        if _STATE.original_stderr is not None:
            sys.stderr = _STATE.original_stderr
        if _STATE.console_stream is not None and sys.__stdout__ is _STATE.console_stream:
            sys.__dict__["__stdout__"] = _STATE.console_stream.real_stream
        _STATE.active = False
        _STATE.start_hidden = False
        _STATE.log_path = None
        _STATE.log_stream = None
        _STATE.log_is_devnull = False
        _STATE.log_open_error = None
        _STATE.original_stdout = None
        _STATE.original_stderr = None
        _STATE.console_stream = None
        _STATE.shell_pid = None
        _STATE.start_console_modes = None
        _STATE.watch_thread = None
        _PRE_SHOW_HANDOFF = None
        _PRE_SHOW_DEPTH = 0
        _RECOVERY_RESTART_HANDLER = None
