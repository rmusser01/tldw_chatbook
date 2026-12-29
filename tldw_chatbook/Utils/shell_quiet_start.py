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
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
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
    original_stdout: TextIO | None = None
    original_stderr: TextIO | None = None
    console_stream: HeldConsoleStream | None = None
    shell_pid: int | None = None
    watch_thread: threading.Thread | None = None


class HeldConsoleStream:
    """Proxy for ``sys.__stdout__`` that holds direct console writes while hidden.

    Libraries such as ``textual_image`` write Kitty graphics escape sequences
    directly to ``sys.__stdout__`` outside Textual's driver. While the shell
    owns the terminal (``hidden=True``), those writes are held in order up to
    ``_MAX_HELD_CONSOLE_CHARS`` and flushed only when Textual shows its screen.
    Writes from the registered ``driver_thread`` or while visible pass through.
    """

    def __init__(self, real: TextIO, *, max_chars: int = _MAX_HELD_CONSOLE_CHARS) -> None:
        self._real = real
        self._max_chars = max(1, int(max_chars))
        self._lock = threading.Lock()
        self.hidden: bool = True
        self.driver_thread: int | None = None
        self._held: list[str] = []
        self.held_chars: int = 0
        self.held_writes: int = 0
        self.dropped_chars: int = 0
        self.released_writes: int = 0
        self.released_chars: int = 0

    @property
    def real_stream(self) -> TextIO:
        """Underlying unwrapped console stream."""
        return self._real

    def write(self, data: str) -> int:
        with self._lock:
            if not self.hidden or threading.get_ident() == self.driver_thread:
                return self._real.write(data)
            self.held_writes += 1
            if self.held_chars + len(data) > self._max_chars:
                self.dropped_chars += len(data)
            else:
                self._held.append(data)
                self.held_chars += len(data)
            return len(data)

    def flush(self) -> None:
        with self._lock:
            if not self.hidden or threading.get_ident() == self.driver_thread:
                self._real.flush()

    def release_for_show(self) -> list[str]:
        """Mark visible and drain held console writes in exact emission order."""
        with self._lock:
            held = self._held
            self._held = []
            self.released_writes += len(held)
            self.released_chars += self.held_chars
            self.held_chars = 0
            self.hidden = False
            return held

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


def is_shell_start_requested(env: Mapping[str, str] | None = None) -> bool:
    """Return True if any shell quiet-start environment signal is present."""
    source = os.environ if env is None else env
    return (
        source.get(ENV_START_HIDDEN) == "1"
        or bool((source.get(ENV_START_LOG) or "").strip())
        or parse_shell_pid(source) is not None
    )


def is_shell_managed(env: Mapping[str, str] | None = None) -> bool:
    """Return True when the process is running under a parent ratatui shell."""
    source = os.environ if env is None else env
    return is_shell_start_requested(source) or bool(
        (source.get("CHATBOOK_CANVAS_CONTROL_PORT") or "").strip()
    )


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
    """Open ``path`` for UTF-8 line-buffered append with mode ``0o600`` on POSIX."""
    if "\x00" in path:
        raise ValueError("NUL byte in CHATBOOK_SHELL_START_LOG path")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(path, flags, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8", errors="replace", buffering=1)


def _is_parent_shell_alive(shell_pid: int, *, initial_ppid: int | None = None) -> bool:
    """Return True if ``shell_pid`` still exists as our live parent/process."""
    if shell_pid <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is None:
            return True
        synchronize = 0x00100000
        handle = kernel32.kernel32.OpenProcess(synchronize, False, int(shell_pid))
        if not handle:
            return False
        try:
            wait_result = kernel32.kernel32.WaitForSingleObject(handle, 0)
            # WAIT_TIMEOUT (0x102) => still running; WAIT_OBJECT_0 (0) => exited.
            return wait_result == 0x00000102
        finally:
            kernel32.kernel32.CloseHandle(handle)

    # POSIX: if our parent PID was shell_pid and changed (reparented to PID 1 / subreaper),
    # the shell has already exited even if the OS immediately recycled the PID.
    if initial_ppid is not None and initial_ppid == shell_pid and os.getppid() != shell_pid:
        return False
    try:
        os.kill(shell_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def restore_terminal_modes_safely(stream: TextIO | None = None) -> bool:
    """Best-effort terminal mode reset that never blocks on background SIGTTOU."""
    target = stream
    if target is None:
        raw = sys.__stdout__
        target = raw.real_stream if isinstance(raw, HeldConsoleStream) else raw
    if target is None:
        return False

    prev_sigttou = None
    has_sigttou = hasattr(signal, "SIGTTOU")
    if has_sigttou and threading.current_thread() is threading.main_thread():
        with contextlib.suppress(OSError, ValueError):
            prev_sigttou = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    try:
        target.write(MODE_RESET)
        target.flush()
        return True
    except Exception:  # noqa: BLE001 -- best-effort terminal cleanup on shell loss
        return False
    finally:
        if prev_sigttou is not None and has_sigttou:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(signal.SIGTTOU, prev_sigttou)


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
      (owner-only ``0o600`` on POSIX), keeping ``sys.__stdout__``/``sys.__stderr__``
      pointing at the real terminal for Textual on first show.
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

        if log_path:
            stream = _open_owner_only_append(log_path)
            _STATE.log_path = log_path
            _STATE.log_stream = stream
            sys.stdout = stream
            sys.stderr = stream

        if start_hidden and sys.__stdout__ is not None:
            if isinstance(sys.__stdout__, HeldConsoleStream):
                _STATE.console_stream = sys.__stdout__
            else:
                held = HeldConsoleStream(sys.__stdout__)
                _STATE.console_stream = held
                setattr(sys, "__stdout__", held)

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


def seed_textual_image_capabilities(
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Seed ``textual_image._terminal`` from shell-probed capabilities (ADR-385 Q8).

    Must run BEFORE ``textual_image.widget`` or ``textual_image.renderable`` is
    imported so ``textual_image`` never writes an escape query to the terminal
    or blocks reading stdin while the parent shell owns the terminal.

    Returns:
        ``(True, "seeded")`` on success, else ``(False, reason)`` where reason is
        one of ``"not_provided"``, ``"missing_dependency"``, or ``"unsupported_seam"``.
    """
    caps = parse_shell_image_capabilities(env)
    if caps is None:
        return False, "not_provided"
    try:
        from textual_image import _terminal  # type: ignore[import-not-found]
    except ImportError:
        return False, "missing_dependency"

    cell_cls = getattr(_terminal, "CellSize", None)
    caps_cls = getattr(_terminal, "TerminalCapabilities", None)
    probe_fn = getattr(_terminal, "probe_terminal", None)
    if not (callable(cell_cls) and callable(caps_cls) and probe_fn is not None):
        return False, "unsupported_seam"

    try:
        cell = cell_cls(caps.cell_width, caps.cell_height)
        answer = caps_cls(cell, sixel=caps.sixel, tgp=caps.tgp)
        probe_fn._result = answer  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 -- fail-safe if upstream changes private signature
        return False, "unsupported_seam"
    return True, "seeded"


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

    Under shell mode:
    1. Calls ``handoff.acquire(reason)`` (if registered) so the shell yields the
       terminal.
    2. Restores ``sys.stdout`` / ``sys.stderr`` to the real console streams and
       unhides ``HeldConsoleStream`` so ``getpass`` / prompts / ``RecoveryApp``
       talk directly to the user's terminal without exposing credentials to the shell.
    3. Re-engages quiet-start redirection and calls ``handoff.release(reason)`` in
       ``finally`` (even on ``KeyboardInterrupt`` or exception).
    """
    global _PRE_SHOW_DEPTH
    with _STATE_LOCK:
        handoff = _PRE_SHOW_HANDOFF
        active = _STATE.active
        if not active and handoff is None:
            noop = True
        else:
            noop = False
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

    Returns:
        True when the shell handler accepted the restart request (caller should
        exit with ``EXIT_RECOVERY_RESTART_REQUESTED`` so the shell launches the
        fresh recovery process as its own child); False when no shell handler is
        registered.
    """
    with _STATE_LOCK:
        handler = _RECOVERY_RESTART_HANDLER
    if handler is None:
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
            setattr(sys, "__stdout__", _STATE.console_stream.real_stream)
        _STATE.active = False
        _STATE.start_hidden = False
        _STATE.log_path = None
        _STATE.log_stream = None
        _STATE.original_stdout = None
        _STATE.original_stderr = None
        _STATE.console_stream = None
        _STATE.shell_pid = None
        _STATE.watch_thread = None
        _PRE_SHOW_HANDOFF = None
        _PRE_SHOW_DEPTH = 0
        _RECOVERY_RESTART_HANDLER = None
