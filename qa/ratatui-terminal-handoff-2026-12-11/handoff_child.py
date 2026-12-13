"""Child side of the terminal-handoff spike: a mixin for a Textual App.

The app connects to the shell's control channel, suspends its driver, and
resumes when the shell asks for the legacy UI.

Environment:
    HANDOFF_ADDR   host:port of the shell's control channel
    HANDOFF_TOKEN  per-launch secret
    HANDOFF_GUARD  none | batch | driver | both  (how repaints are held back while hidden)
    HANDOFF_QUIT   resume | direct               (how a quit while hidden is done)
    HANDOFF_LATE   forward | drop | deliver      (keys Textual reads after the user asked
                   for the shell: hand them to the shell in order, drop them, or let
                   them reach the hidden UI as Textual would)
    HANDOFF_SWALLOW  1 = the older name for HANDOFF_LATE=drop
    HANDOFF_HELD   0 = do not look for a key Textual's stopped input thread was
                   still holding (an Escape pressed alone waits there for ESCDELAY)
    HANDOFF_DRAIN  both | stop | 0   (read what is still in the console's input
                   buffer when this UI stops reading and when it starts again;
                   "stop" does only the first)
    HANDOFF_KEYLOG   1 = log every key and where it went
    HANDOFF_SHELL_PID  the shell's process id, set by the shell. The host ends when
                   that process does (ADR-385 rule 2)
    HANDOFF_LIFETIME   0 = do not end with the shell, as before (control run)
    HANDOFF_SHELL_LOSS_EXIT_S  how long the host may take to stop once the shell is
                   gone before it is ended from a thread (default 5)
    HANDOFF_TERMINAL_FIRST  0 = put the terminal back only after Textual has stopped
                   (control run). Without it the terminal goes back first, and
                   the shutdown, which may be slow, comes after
    HANDOFF_SIGINT  app | ignore   (a Ctrl+C that arrives as a signal: "app" keeps
                   the application's own rule, a bounded graceful exit on the
                   first signal and an immediate exit on the second; where the
                   app has no handler of its own, as the minimal children have
                   none, a stand-in for that rule is used. "ignore" counts the
                   signal and does nothing, as this spike first did: control run)
    HANDOFF_START_HIDDEN  1 = the shell is on screen first (ADR-385 rule 2, Q8):
                   Textual's driver does not start, and its writes are dropped
                   and counted, until the first show. Set by the shell
    HANDOFF_TERM_SIZE  COLSxROWS, the terminal's size as the shell found it; a
                   host that starts hidden cannot ask
    HANDOFF_TERM_START_MODES  IN,OUT, the console modes the session began with;
                   the shell has changed them by the time the host starts
    HANDOFF_START_LOG  where Python's stdout and stderr go (see quiet_start.py)
    HANDOFF_UI_CRASH_REPORT  0 = say nothing to the shell when the UI crashes and
                   end with the code the entry point gives, as before (control
                   run). Otherwise the host tells the shell at the crash
                   ("ui_crashed") and again when Textual has stopped writing to
                   the terminal ("ui_stopped"), and its process ends with
                   Textual's return code for a crash (see ui_crash_exit_code)
    HANDOFF_CRASH_LOCALS  1 = after a quiet start keep Textual's own traceback
                   in the host's log. It prints the local variables of every
                   frame, and the log is a file on disk. Otherwise the log gets
                   a plain traceback, with no variable's value
    HANDOFF_TEST_UI_CRASH  test only: WHEN[:SECONDS], an unhandled exception on
                   the UI thread that long after: "shown" (the first show),
                   "first-show" (while the first show is being made), "hidden"
                   (the first hide after a show), "never-shown" (the host's
                   first report, before any show)
    HANDOFF_TEST_SLOW_CRASH_EXIT_S  test only: after a crash, block the UI thread
                   this long before Textual's run returns, as a slow shutdown would
    HANDOFF_TEST_SLOW_SIGNAL_EXIT_S  test only: block the UI thread this long before
                   the exit a first signal asked for, as a slow shutdown would
    HANDOFF_TEST_STALL_S  test only: block the UI thread this long once the shell is
                   gone, before anything else, to try that bound
    HANDOFF_TEST_SLOW_EXIT_S  test only: block the UI thread this long after the
                   terminal was put back, as a slow shutdown would
    HANDOFF_TEST_NO_CHANNEL_WATCH  test only: 1 = do not act on the control channel's
                   end, to try the watch on the shell's process alone
    HANDOFF_WINRESIZE  1 = apply the TASK-40260 resize fix here (the minimal child only)
    HANDOFF_CHILD_LOG  JSON-lines log path
"""

from __future__ import annotations

import _thread
import asyncio
import atexit
import contextlib
import json
import os
import signal
import sys
import threading
import time
import traceback

import quiet_start  # first: nothing written to the terminal before the first show

import textual
from textual import events
from textual.app import SuspendNotSupported

GUARD = os.environ.get("HANDOFF_GUARD", "both")  # "none" freezes the app: see README
QUIT_MODE = os.environ.get("HANDOFF_QUIT", "resume")
ADDR = os.environ.get("HANDOFF_ADDR", "")
TOKEN = os.environ.get("HANDOFF_TOKEN", "")
LOG_PATH = os.environ.get("HANDOFF_CHILD_LOG")
RESIZE_ON_RESUME = os.environ.get("HANDOFF_RESIZE_ON_RESUME", "0") == "1"
WINRESIZE = os.environ.get("HANDOFF_WINRESIZE", "1") == "1"
LATE = os.environ.get("HANDOFF_LATE") or (
    "drop" if os.environ.get("HANDOFF_SWALLOW", "0") == "1" else "forward")
KEYLOG = os.environ.get("HANDOFF_KEYLOG", "0") == "1"
HELD = os.environ.get("HANDOFF_HELD", "1") == "1"
DRAIN = os.environ.get("HANDOFF_DRAIN", "both")
# Keys with no character, by Windows virtual-key code, under Textual's names.
VK_KEYS = {0x26: "up", 0x28: "down", 0x25: "left", 0x27: "right", 0x24: "home", 0x23: "end",
           0x21: "pageup", 0x22: "pagedown", 0x2D: "insert", 0x2E: "delete",
           **{0x70 + n: f"f{n + 1}" for n in range(12)}}
VK_SPACE = 0x20
# How long the hidden report waits for the keys Textual had already read.
LATE_READ_TIMEOUT_S = 2.0
LIFETIME = os.environ.get("HANDOFF_LIFETIME", "1") == "1"
# A Ctrl+C that arrives as a signal (owner's decision, 2026-12-12): the host
# keeps the application's own rule. See Utils/app_shutdown.py (TASK-19561).
SIGINT_RULE = os.environ.get("HANDOFF_SIGINT", "app")
# The shell was there first and holds the terminal (ADR-385 rule 2, Q8):
# Textual must not touch the terminal until the shell first asks for it.
START_HIDDEN = os.environ.get("HANDOFF_START_HIDDEN", "0") == "1"
# The terminal's size as the shell saw it ("COLSxROWS"): the host does not ask.
_columns, _, _rows = os.environ.get("HANDOFF_TERM_SIZE", "").partition("x")
START_SIZE = ((int(_columns), int(_rows))
              if _columns.isdigit() and _rows.isdigit() and int(_columns) and int(_rows)
              else None)
EXIT_SIGINT = 130  # the application's exit code for SIGINT
TEST_SLOW_SIGNAL_EXIT_S = float(os.environ.get("HANDOFF_TEST_SLOW_SIGNAL_EXIT_S", "0") or 0)
SHELL_PID = int(os.environ.get("HANDOFF_SHELL_PID") or 0)
SHELL_LOSS_EXIT_S = float(os.environ.get("HANDOFF_SHELL_LOSS_EXIT_S") or 5.0)
TERMINAL_FIRST = os.environ.get("HANDOFF_TERMINAL_FIRST", "1") == "1"
TEST_STALL_S = float(os.environ.get("HANDOFF_TEST_STALL_S") or 0.0)
TEST_SLOW_EXIT_S = float(os.environ.get("HANDOFF_TEST_SLOW_EXIT_S") or 0.0)
TEST_NO_CHANNEL_WATCH = os.environ.get("HANDOFF_TEST_NO_CHANNEL_WATCH") == "1"
# A crash of the UI (an exception nothing handled: Textual prints it and its
# run returns). After a quiet start the shell cannot see that print, and the
# application's entry point ends with code 0 all the same.
UI_CRASH_REPORT = os.environ.get("HANDOFF_UI_CRASH_REPORT", "1") == "1"
CRASH_LOCALS = os.environ.get("HANDOFF_CRASH_LOCALS", "0") == "1"
TEST_UI_CRASH, _, _crash_after = os.environ.get("HANDOFF_TEST_UI_CRASH", "").partition(":")
TEST_UI_CRASH_AFTER_S = float(_crash_after or 0.0)
TEST_SLOW_CRASH_EXIT_S = float(os.environ.get("HANDOFF_TEST_SLOW_CRASH_EXIT_S") or 0.0)
_ui_crash_code = 0
# The host's exit code when it stops because the shell is gone.
EXIT_SHELL_LOST = 75
# Everything either program can have left on in the terminal: Textual's mouse,
# paste and focus reports and its Kitty key protocol, colours, the alternate
# screen and a hidden cursor.
MODE_RESET = ("\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1006l\x1b[?2004l"
              "\x1b[?1004l\x1b[<u\x1b[0m")
# Leaving the alternate screen also puts the cursor back where it was when
# the screen was entered, so it is written once and not repeated.
LEAVE_SCREEN = "\x1b[?1049l"
SHOW_CURSOR = "\x1b[?25h"

_log_lock = threading.Lock()


def ui_crash_exit_code() -> int:
    """For a host's entry point, once its run has returned.

    Textual's return code if the UI crashed (1), else 0. The entry point ends
    the process with it: the shell then learns of the crash from the exit code
    even if no message reached it.
    """
    return _ui_crash_code if UI_CRASH_REPORT else 0


def log(**record: object) -> None:
    if not LOG_PATH:
        return
    record["t"] = time.time_ns()
    with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


# Written on every exit of the interpreter that runs its exit handlers. A
# process that was ended, or that called os._exit, does not write it.
atexit.register(lambda: log(kind="interpreter_exit"))


def _console_modes() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        from textual.drivers import win32

        return win32.get_console_mode(sys.__stdin__), win32.get_console_mode(sys.__stdout__)
    except Exception:  # noqa: BLE001 - no console: nothing to put back
        return None


def _start_modes() -> tuple[int, int] | None:
    """The console modes the session began with: what this process puts back
    if the shell is lost.

    With the shell first (ADR-385 rule 2, Q8) the console is already in the
    shell's raw mode when this process starts, so reading them here would
    give the wrong answer (and did: eight of eight shell-loss runs left the
    console in the shell's mode). The shell says what it found at its start.
    Without that, this process is the first on the terminal and reads them.
    """
    told_in, _, told_out = os.environ.get("HANDOFF_TERM_START_MODES", "").partition(",")
    if told_in.isdigit() and told_out.isdigit():
        return int(told_in), int(told_out)
    return _console_modes()


START_MODES = _start_modes()


def restore_terminal_after_shell_loss(leave_screen: bool = True) -> bool:
    """Put the terminal back as far as this process can; the shell cannot any more.

    Safe from any thread, and with Textual's driver in any state: it writes to
    the real stdout, not through the driver. leave_screen is False when the
    alternate screen has been left already.
    """
    if sys.platform != "win32" or START_MODES is None:
        return False
    try:
        from textual.drivers import win32

        out = sys.__stdout__
        # The sequences are read only with this output mode on.
        win32.set_console_mode(
            out, START_MODES[1] | win32.ENABLE_VIRTUAL_TERMINAL_PROCESSING)
        out.write(MODE_RESET + (LEAVE_SCREEN if leave_screen else "") + SHOW_CURSOR)
        out.flush()
        win32.set_console_mode(sys.__stdin__, START_MODES[0])
        win32.set_console_mode(out, START_MODES[1])
        return True
    except Exception as error:  # noqa: BLE001 - there may be no terminal left
        log(kind="terminal_restore_failed", error=repr(error))
        return False


def process_state(pid: int, wait_ms: int | None) -> str:
    """Wait for a process to end: "ended", "running" or "unopened".

    ``wait_ms`` None waits without limit. "unopened" means Windows gave no
    handle: the process is gone and nothing holds it, or it is not ours to see.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    synchronize = 0x00100000
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return "unopened"
    try:
        waited = kernel32.WaitForSingleObject(handle, 0xFFFFFFFF if wait_ms is None else wait_ms)
        return "ended" if waited == 0 else "running"
    finally:
        kernel32.CloseHandle(handle)


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:  # noqa: BLE001 - optional evidence only
        return None


# The parser of Textual's Windows input thread, newest last. Textual keeps it
# in a local of the thread's run(); this is the only way to reach it afterwards.
_INPUT_PARSERS: list[object] = []


def track_input_parser() -> None:
    """Keep hold of the parser Textual's Windows input thread creates.

    An Escape pressed alone is held in that parser for ESCDELAY (100 ms) in case
    a sequence follows. If the thread stops first, Textual never reports the key.
    With the parser in reach, ``HandoffMixin._held_keys`` can still read it.
    This leans on Textual 8.2.8's private names; a product version belongs in
    the app's own Windows driver adapter.
    """
    if sys.platform != "win32":
        return
    from textual.drivers import win32

    base = win32.XTermParser
    if getattr(base, "handoff_tracked", False):
        return

    class TrackedParser(base):  # type: ignore[misc, valid-type]
        handoff_tracked = True

        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            _INPUT_PARSERS[:] = [self]

    win32.XTermParser = TrackedParser  # type: ignore[misc]


@contextlib.contextmanager
def _quiet_streams():  # type: ignore[no-untyped-def]
    """While hidden, Python's two streams stay on the start log. Textual's
    ``suspend`` points them at the console, for a program that is given the
    terminal; here the terminal is the shell's."""
    if quiet_start.FILE is None:
        yield
        return
    with contextlib.redirect_stdout(quiet_start.FILE), \
            contextlib.redirect_stderr(quiet_start.FILE):
        yield


# Set when the application's own watch on the shell has taken over.
_APP_WATCHES = threading.Event()


def _watch_shell_from_the_start() -> None:
    """Thread, from this process's start, with the shell first.

    The shell holds the terminal while this process starts. If the shell is
    lost then, nobody else can put the terminal back, and the application has
    no UI and no watch of its own yet: without this, the host went on
    starting, stayed hidden and never ended. The terminal goes back first,
    and the start then ends by the application's own rule for a Ctrl+C signal
    (the path a start stopped by the user takes), within the bound a lost
    shell has everywhere else.
    """
    state = process_state(SHELL_PID, None)
    if state == "running" or _APP_WATCHES.is_set():
        return
    noticed = time.perf_counter()
    log(kind="shell_lost_at_start", state=state)
    restored = restore_terminal_after_shell_loss(leave_screen=True)
    log(kind="terminal_put_back_first", restored=restored, was_hidden=True, at="start",
        ms=round((time.perf_counter() - noticed) * 1000.0, 1),
        modes=list(_console_modes() or ()))
    _thread.interrupt_main()
    time.sleep(SHELL_LOSS_EXIT_S)
    log(kind="shell_lost_forced_exit", how="start", after_s=SHELL_LOSS_EXIT_S)
    os._exit(EXIT_SHELL_LOST)


if START_HIDDEN and LIFETIME and SHELL_PID and sys.platform == "win32":
    threading.Thread(target=_watch_shell_from_the_start, daemon=True,
                     name="spike-shell-watch-start").start()


class LateKeysRead(events.Event, bubble=False):
    """Marks, in the app's queue, the end of the keys Textual's input thread read."""


class HandoffMixin:
    """Add BEFORE the App class in the base list. Bind a key to ``to_shell``."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        # Marks of the start, for the runs that interrupt it.
        log(kind="app_init")
        super().__init__(*args, **kwargs)
        log(kind="app_init_done")
        self._n = 0
        self._handoff_suspended = False
        self._hold_running = False
        self._show = asyncio.Event()
        self._quit_requested = False
        self._keys = 0
        self._keys_while_suspended = 0
        self._swallowed = 0
        # Keys read after the user asked for the shell (see _begin_hide).
        self._late_capture = False
        self._late_open = False
        self._late_keys: list[dict[str, object]] = []
        self._late_read = asyncio.Event()
        self._late_seen = 0
        self._late_forwarded = 0
        self._late_read_timeouts = 0
        self._late_stragglers = 0
        self._late_wait_max_ms = 0.0
        self._late_held = 0
        # From Textual's input thread stopping to the console leaving Textual's
        # input mode: a key that arrives in between is stored the way Textual
        # reads keys, and the shell is the one that reads it.
        self._t_input_stopped = 0.0
        self._mode_gap_ms = 0.0
        self._mode_gap_max_ms = 0.0
        self._console_in_before: int | None = None
        self._drained: list[events.Key] = []
        self._late_drained = 0
        self._arrival_drained = 0
        self._returned = 0
        self._returned_delivered = 0
        self._returned_ids: set[int] = set()
        self._resizes = 0
        self._mouse = 0
        self._suspended_writes = 0
        self._dropped_writes = 0
        self._hidden_count = 0
        self._after_refresh_while_hidden = 0
        self._t_hide_req = 0
        self._last_tick = time.monotonic()
        self._max_gap_ms = 0.0
        self._heartbeat = time.monotonic()
        self._channel_writer: asyncio.StreamWriter | None = None
        # Lifetimes: the shell is the parent, and this process ends with it.
        self._shell_gone = ""
        self._t_shell_gone = 0.0
        self._terminal_back_first = False
        self._quit_asked = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ctrl_c_signals = 0
        self._app_sigint = None  # the application's own SIGINT handler, if it has one
        # Hidden start: Textual's driver has not been started, and is not
        # until the first show. Everything it would write is dropped.
        self._skip_driver_start = START_HIDDEN
        self._dropped_before_first_show = 0
        # A crash of the UI: what was raised, and when. Once Textual's driver
        # has stopped after one, this UI writes nothing more to the terminal.
        self._ui_crash: str | None = None
        self._t_ui_crash = 0.0
        self._driver_done = False
        self._dropped_after_stop = 0
        self._test_crash_set = False

    # -- driver: count (and, by guard, drop) writes made while suspended
    def get_driver_class(self):  # type: ignore[no-untyped-def]
        base = super().get_driver_class()  # type: ignore[misc]
        app = self
        if LATE == "forward" and HELD:
            track_input_parser()

        class CountingDriver(base):  # type: ignore[misc, valid-type]
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)
                if app._skip_driver_start and self._size is None and START_SIZE:
                    self._size = START_SIZE  # told by the shell, not asked for

            def write(self, data: str) -> None:
                if app._driver_done:
                    app._dropped_after_stop += 1
                    return  # after a crash: the shell has been told it may draw
                if app._skip_driver_start:
                    app._dropped_before_first_show += 1
                    return  # no writer thread yet, and the terminal is the shell's
                if app._handoff_suspended:
                    app._suspended_writes += 1
                    if GUARD in ("driver", "both"):
                        app._dropped_writes += 1
                        return
                super().write(data)

            def disable_input(self) -> None:
                if app._skip_driver_start:
                    return  # never started: no input thread, and nothing to read
                super().disable_input()  # Textual's input thread is joined in here
                app._t_input_stopped = time.perf_counter()
                if app._late_capture and LATE == "forward" and DRAIN in ("both", "stop"):
                    app._drain_at_stop()

            def stop_application_mode(self) -> None:
                super().stop_application_mode()
                app._after_driver_stop(self)

            def close(self) -> None:
                super().close()
                app._note_mode_reset()
                if app._ui_crash is not None and TEST_SLOW_CRASH_EXIT_S:
                    log(kind="test_slow_crash_exit", s=TEST_SLOW_CRASH_EXIT_S)
                    time.sleep(TEST_SLOW_CRASH_EXIT_S)  # a shutdown that takes long

            def start_application_mode(self) -> None:
                if app._skip_driver_start:
                    # No console mode set, no escape written, no input thread.
                    log(kind="driver_start_skipped")
                    return
                restore = None
                if sys.platform == "win32":
                    restore = app._drain_at_start()
                super().start_application_mode()
                log(kind="driver_started")
                if restore is not None:
                    # Textual would put back the modes it found, and it found
                    # the input mode already changed by _drain_at_start.
                    self._restore_console = restore
                if sys.platform == "win32" and WINRESIZE:
                    # Same fix the real app applies (TASK-40260): Textual 8.2.8
                    # drops ENABLE_WINDOW_INPUT, so resizes are never reported.
                    from textual.drivers import win32

                    win32.set_console_mode(
                        sys.__stdin__,
                        win32.get_console_mode(sys.__stdin__) | win32.ENABLE_WINDOW_INPUT,
                    )

        return CountingDriver

    def handoff_start(self) -> None:
        """Call from on_mount."""
        self._loop = asyncio.get_running_loop()
        renderable = sys.modules.get("textual_image.renderable")
        image = getattr(renderable, "Image", None)
        log(kind="host_start_facts", start_hidden=START_HIDDEN,
            quiet=quiet_start.FILE is not None,
            # Each kind of image is a class named Image in a module of its own.
            image_class=None if image is None else image.__module__.rsplit(".", 1)[-1],
            console_modes=list(_console_modes() or ()))
        self.run_worker(self._channel(), group="channel", exit_on_error=False)  # type: ignore[attr-defined]
        threading.Thread(target=self._watchdog, daemon=True, name="spike-watchdog").start()
        if LIFETIME and SHELL_PID and sys.platform == "win32":
            _APP_WATCHES.set()
            threading.Thread(target=self._watch_shell, daemon=True,
                             name="spike-shell-watch").start()

    # -- lifetimes (ADR-385 rule 2): the shell is the parent
    def run(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        """Textual's run, with a Ctrl+C signal counted on its way to the
        application's rule, and the terminal put back afterwards if the shell
        is gone."""
        previous = None
        log(kind="run_enter")
        if threading.current_thread() is threading.main_thread():
            # Between the two programs nobody reads keys. If the console is in
            # its start mode there, Windows sends a Ctrl+C to every program on
            # it as a signal. The shell keeps that mode off, so a typed Ctrl+C
            # is a key. A signal that arrives all the same was sent on purpose,
            # and the application's own rule answers it: a bounded graceful
            # exit, and an immediate one on a second signal.
            current = signal.getsignal(signal.SIGINT)
            if callable(current) and current is not signal.default_int_handler:
                self._app_sigint = current
            previous = signal.signal(signal.SIGINT, self._on_ctrl_c_signal)
        try:
            return super().run(*args, **kwargs)  # type: ignore[misc]
        except BaseException as error:
            log(kind="run_raised", error=repr(error)[:300])
            raise
        finally:
            if self._ui_crash is not None:
                global _ui_crash_code
                _ui_crash_code = int(getattr(self, "return_code", None) or 1)
            streams = [type(sys.stdout).__name__, type(sys.stderr).__name__]
            if quiet_start.FILE is not None and UI_CRASH_REPORT:
                # An app that ended while hidden leaves Textual's print capture
                # in Python's two streams (see _print_error_renderables). What
                # the host prints from here on belongs in its log again.
                sys.stdout = sys.stderr = quiet_start.FILE
            log(kind="streams_after_run", found=streams)
            # Textual's own word on how its run ended: 1 after a crash of the UI.
            log(kind="run_returned", shell_gone=bool(self._shell_gone),
                return_code=getattr(self, "return_code", None), ui_crash=self._ui_crash,
                ms_after_crash=(round((time.perf_counter() - self._t_ui_crash) * 1000.0, 1)
                                if self._ui_crash is not None else None),
                dropped_after_stop=self._dropped_after_stop)
            if previous is not None:
                # The application's handler again for the rest of its own
                # shutdown; a child without one has nothing left to interrupt.
                signal.signal(signal.SIGINT, self._app_sigint or signal.SIG_IGN)
            self._after_run()

    # -- a crash of the UI
    def _handle_exception(self, error: Exception) -> None:
        """Textual's sink for an exception nothing handled; the app exits after it.

        Textual prints the traceback when it has shut down. After a quiet start
        that print goes to the host's log, so the shell is told here, at once.
        """
        if self._ui_crash is None:
            first_line = str(error).strip().splitlines()[:1]
            self._ui_crash = (f"{type(error).__name__}: {first_line[0][:200]}" if first_line
                              else type(error).__name__)
            self._t_ui_crash = time.perf_counter()
            log(kind="ui_crashed", error=self._ui_crash, suspended=self._handoff_suspended,
                never_shown=self._skip_driver_start, reported=UI_CRASH_REPORT)
            if UI_CRASH_REPORT:
                # The shell first: writing the traceback took a third of a
                # second in one run of the full application.
                self._send_from_any_thread(event="ui_crashed", error=self._ui_crash,
                                           suspended=self._handoff_suspended,
                                           never_shown=self._skip_driver_start,
                                           t=time.time_ns())
            if quiet_start.FILE is not None and UI_CRASH_REPORT:
                # Written now, plainly: Textual prints its own traceback only
                # when its shutdown has finished, and a host that is ended
                # before that would leave nothing behind.
                in_log = False
                with contextlib.suppress(Exception):
                    quiet_start.FILE.write("The UI crashed (an exception nothing handled):\n"
                                           + "".join(traceback.format_exception(error)))
                    quiet_start.FILE.flush()
                    in_log = True
                log(kind="ui_crash_traceback", in_log=in_log,
                    ms=round((time.perf_counter() - self._t_ui_crash) * 1000.0, 1))
        super()._handle_exception(error)  # type: ignore[misc]

    def _fatal_error(self) -> None:
        """Textual renders its traceback here, with every frame's local variables.

        On a terminal that is what Textual shows today. After a quiet start the
        print goes to a file, where a variable's value (a key, a message) would
        stay. The plain traceback is in the log already, so Textual's is left out.
        """
        renderables = self._exit_renderables  # type: ignore[attr-defined]
        before = len(renderables)
        super()._fatal_error()  # type: ignore[misc]
        if quiet_start.FILE is not None and UI_CRASH_REPORT and not CRASH_LOCALS:
            left_out = len(renderables) - before
            del renderables[before:]
            log(kind="textual_traceback_left_out", renderables=left_out)

    def _print_error_renderables(self) -> None:
        """Textual's own print of the traceback, at the end of its shutdown.

        It goes to ``sys.stderr``. Textual points that at its print capture
        while it runs, and ``suspend`` points it at the console; a crash while
        hidden unwinds the two out of order and leaves the capture in place,
        so the traceback was printed nowhere. With a quiet start it belongs in
        the host's log, wherever the two left ``sys.stderr``.
        """
        if quiet_start.FILE is None or not UI_CRASH_REPORT:
            super()._print_error_renderables()  # type: ignore[misc]
            return
        with contextlib.redirect_stdout(quiet_start.FILE), \
                contextlib.redirect_stderr(quiet_start.FILE):
            super()._print_error_renderables()  # type: ignore[misc]

    def _after_driver_stop(self, driver: object) -> None:
        """Textual's driver has left application mode. After a crash that was
        its last word on the terminal: say so, so the shell can draw while the
        rest of the shutdown runs."""
        if self._ui_crash is None or self._driver_done or not UI_CRASH_REPORT:
            return
        writer = getattr(driver, "_writer_thread", None)
        joined = False
        if writer is not None and writer.is_alive():
            writer.stop()  # joins it: everything Textual queued is written
            joined = True
        self._driver_done = True
        ms = round((time.perf_counter() - self._t_ui_crash) * 1000.0, 1)
        log(kind="ui_stopped", ms_after_crash=ms, writer_joined=joined,
            suspended=self._handoff_suspended, modes=list(_console_modes() or ()))
        self._send_from_any_thread(event="ui_stopped", ms_after_crash=ms, t=time.time_ns())

    def _send_from_any_thread(self, **message: object) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        if threading.get_ident() == getattr(self, "_thread_id", None):
            self._send(**message)
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(lambda: self._send(**message))

    def _arm_test_crash(self) -> None:
        self._test_crash_set = True
        log(kind="test_crash_armed", when=TEST_UI_CRASH, after_s=TEST_UI_CRASH_AFTER_S)
        if TEST_UI_CRASH_AFTER_S > 0:
            self.set_timer(TEST_UI_CRASH_AFTER_S, self._test_crash)  # type: ignore[attr-defined]
        else:
            self.call_later(self._test_crash)  # type: ignore[attr-defined]

    def _test_crash(self) -> None:
        raise RuntimeError(f"test: the UI crashes ({TEST_UI_CRASH})")

    def _on_ctrl_c_signal(self, signum: int, frame: object) -> None:
        self._ctrl_c_signals += 1
        total = self._ctrl_c_signals

        def note(did: str) -> None:
            log(kind="ctrl_c_signal", suspended=self._handoff_suspended, total=total, did=did)

        if SIGINT_RULE == "ignore":
            note("ignored")
            return
        if self._app_sigint is not None:
            note("the application's own rule")
            self._app_sigint(signum, frame)  # may raise SystemExit or end the process
            return
        # A stand-in for the application's rule, for a child that has none.
        if total > 1:
            note("ended at once (second signal)")
            os._exit(EXIT_SIGINT)
        loop = self._loop
        if loop is None or loop.is_closed():
            note("unwound (no app yet)")
            raise SystemExit(EXIT_SIGINT)
        note("exit asked")
        loop.call_soon_threadsafe(self._exit_on_signal)

    def _exit_on_signal(self) -> None:
        if TEST_SLOW_SIGNAL_EXIT_S:
            time.sleep(TEST_SLOW_SIGNAL_EXIT_S)  # a slow shutdown; a signal still gets in
        log(kind="signal_exit_asked", suspended=self._handoff_suspended)
        self.exit(return_code=EXIT_SIGINT)  # type: ignore[attr-defined]

    def _watch_shell(self) -> None:
        """Thread: wait for the shell's process to end. Works with a stalled loop."""
        state = process_state(SHELL_PID, None)
        if state != "ended":
            # The channel is still watched (see _channel).
            log(kind="shell_watch_failed", state=state)
            return
        self._shell_lost_from_thread("process")

    def _shell_lost_from_thread(self, how: str) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._shell_lost, how)
        self._exit_deadline(how)

    def _exit_deadline(self, how: str) -> None:
        """Thread: the bound on the shutdown. Ends the process if it is still here."""
        time.sleep(SHELL_LOSS_EXIT_S)
        log(kind="shell_lost_forced_exit", how=how, after_s=SHELL_LOSS_EXIT_S)
        restore_terminal_after_shell_loss(leave_screen=not self._terminal_back_first)
        os._exit(EXIT_SHELL_LOST)

    def _shell_lost(self, how: str) -> None:
        """UI thread: the shell is gone. Stop reading, put the terminal back, stop."""
        if self._shell_gone or not LIFETIME:
            return
        self._shell_gone = how
        self._t_shell_gone = time.perf_counter()
        # Not a show: the hooks for coming back on screen must not run.
        self._quit_requested = True
        log(kind="shell_lost", how=how, suspended=self._handoff_suspended,
            hiding=self._hold_running, asked_to_quit=self._quit_asked)
        if how != "process":
            # The process watch has its own bound; this path needs one too.
            threading.Thread(target=self._exit_deadline, args=(how,), daemon=True,
                             name="spike-shell-loss-bound").start()
        if TEST_STALL_S:
            time.sleep(TEST_STALL_S)  # a UI thread that is stuck
        if TERMINAL_FIRST:
            self._put_terminal_back_first()
        if TEST_SLOW_EXIT_S:
            time.sleep(TEST_SLOW_EXIT_S)  # a shutdown that takes long
        log(kind="shell_lost_exit_asked")
        # No resume: nobody is there to look at this UI.
        self.exit(return_code=EXIT_SHELL_LOST)  # type: ignore[attr-defined]

    def _put_terminal_back_first(self) -> None:
        """UI thread. Rule 2's order: the terminal goes back, then the shutdown runs.

        The shutdown may take long (the application allows itself 120 s so
        that a write is not cut off), and the terminal's owner has its prompt
        back already.
        """
        started = time.perf_counter()
        # Never shown (a hidden start): the screen that is up is the shell's.
        was_hidden = self._handoff_suspended or self._skip_driver_start
        driver = getattr(self, "_driver", None)
        if not was_hidden and driver is not None:
            # Textual holds the terminal: it stops reading and leaves the
            # alternate screen itself, as it does for a hide.
            try:
                driver.suspend_application_mode()
            except Exception as error:  # noqa: BLE001 - the repair below still runs
                log(kind="driver_stop_failed", error=repr(error))
        # From here on Textual's writes are dropped (see CountingDriver), and
        # its driver must not set the console modes again when it closes.
        self._handoff_suspended = True
        if driver is not None:
            driver._restore_console = None
        restored = restore_terminal_after_shell_loss(leave_screen=was_hidden)
        self._terminal_back_first = restored
        log(kind="terminal_put_back_first", restored=restored, was_hidden=was_hidden,
            ms=round((time.perf_counter() - self._t_shell_gone) * 1000.0, 1),
            took_ms=round((time.perf_counter() - started) * 1000.0, 1),
            modes=list(_console_modes() or ()))
        with contextlib.suppress(Exception):
            sys.__stderr__.write("The shell ended. The terminal was put back; "
                                 "the host is stopping.\n")
            sys.__stderr__.flush()

    def _after_run(self) -> None:
        if not self._shell_gone and LIFETIME and self._shell_gone_at_exit():
            self._shell_gone = "seen at exit"
            self._t_shell_gone = time.perf_counter()
        if not self._shell_gone:
            return  # the shell is there: it puts the terminal back (rule 3)
        first = self._terminal_back_first
        restored = restore_terminal_after_shell_loss(leave_screen=not first)
        log(kind="stopped_after_shell_loss", how=self._shell_gone, terminal_restored=restored,
            terminal_first=first,
            stop_ms=round((time.perf_counter() - self._t_shell_gone) * 1000.0, 1),
            modes=list(_console_modes() or ()))
        if first:
            return  # the line was printed when the terminal went back
        with contextlib.suppress(Exception):
            sys.__stderr__.write("The shell ended, so the host has stopped. "
                                 "The terminal was put back.\n")
            sys.__stderr__.flush()

    def _shell_gone_at_exit(self) -> bool:
        """The app stopped for another reason: is the shell still there?"""
        if self._quit_asked or not SHELL_PID or sys.platform != "win32":
            return False
        # "unopened" counts as gone: a second repair by a living shell is harmless.
        return process_state(SHELL_PID, 0) != "running"

    def handoff_beat(self) -> int:
        """Call from the app's ticker; returns the tick number."""
        now = time.monotonic()
        gap_ms = (now - self._last_tick) * 1000.0
        self._last_tick = now
        self._heartbeat = now
        if self._n > 5:
            self._max_gap_ms = max(self._max_gap_ms, gap_ms)
        self._n += 1
        if self._handoff_suspended:
            # Does work chained on "after the next refresh" still run while hidden?
            self.call_after_refresh(self._count_after_refresh)  # type: ignore[attr-defined]
        if self._n % 5 == 0:
            self._send(event="tick", **self._stats())
            log(kind="stats", **self._stats())
        return self._n

    def _count_after_refresh(self) -> None:
        if self._handoff_suspended:
            self._after_refresh_while_hidden += 1

    def _stats(self) -> dict[str, object]:
        queue_depth = -1
        writer = getattr(self._driver, "_writer_thread", None)  # type: ignore[attr-defined]
        if writer is not None:
            queue_depth = writer._queue.qsize()
        size = self.size  # type: ignore[attr-defined]
        return {
            "n": self._n,
            "suspended": self._handoff_suspended,
            "dropped_before_first_show": self._dropped_before_first_show,
            "keys": self._keys,
            "keys_while_suspended": self._keys_while_suspended,
            "swallowed": self._swallowed,
            "late": LATE,
            "late_seen": self._late_seen,
            "late_forwarded": self._late_forwarded,
            "late_read_timeouts": self._late_read_timeouts,
            "late_stragglers": self._late_stragglers,
            "late_wait_max_ms": self._late_wait_max_ms,
            "late_held": self._late_held,
            "late_drained": self._late_drained,
            "arrival_drained": self._arrival_drained,
            "drain": DRAIN,
            "mode_gap_max_ms": self._mode_gap_max_ms,
            "returned": self._returned,
            "returned_delivered": self._returned_delivered,
            "resizes": self._resizes,
            "mouse": self._mouse,
            "size": [size.width, size.height],
            "suspended_writes": self._suspended_writes,
            "dropped_writes": self._dropped_writes,
            "writer_queue": queue_depth,
            "hidden_count": self._hidden_count,
            "after_refresh_while_hidden": self._after_refresh_while_hidden,
            "max_gap_ms": round(self._max_gap_ms, 1),
            "ctrl_c_signals": self._ctrl_c_signals,
            "rss_mb": _rss_mb(),
            # Which widget has the keyboard: lets a driver find a control by Tab.
            "focus": getattr(getattr(self, "focused", None), "id", None),
        }

    def _watchdog(self) -> None:
        """Dump the UI thread's stack once if the event loop stops ticking."""
        main_id = threading.main_thread().ident
        reported = False
        while True:
            time.sleep(0.25)
            stalled = time.monotonic() - self._heartbeat
            if stalled > 1.5 and not reported and self._n > 5:
                reported = True
                frame = sys._current_frames().get(main_id)
                stack = "".join(traceback.format_stack(frame)) if frame else "?"
                log(kind="loop_stalled", stalled_s=round(stalled, 2), stack=stack, n=self._n)

    # -- input accounting
    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, LateKeysRead):
            self._late_read.set()
            return
        if isinstance(event, events.Key) and not event.is_forwarded:
            # Each press comes here once (it is "forwarded" when it bubbles back).
            if id(event) in self._returned_ids:
                # The shell gave this key back: it was typed after the key that
                # asked for this UI again.
                self._returned_ids.discard(id(event))
                self._returned_delivered += 1
                if KEYLOG:
                    log(kind="key", where="returned", key=event.key)
            else:
                self._keys += 1
                if self._handoff_suspended:
                    self._keys_while_suspended += 1
                if self._late_capture:
                    # Typed after the user asked for the shell, but read by
                    # Textual's input thread before it stopped. The user is
                    # no longer typing at this UI.
                    self._late_seen += 1
                    if LATE == "forward":
                        self._take_late_key(event)
                        return
                    if LATE == "drop":
                        self._swallowed += 1
                        return
                if KEYLOG:
                    log(kind="key", where="ui", key=event.key)
        elif isinstance(event, events.Resize):
            self._resizes += 1
        elif isinstance(event, events.MouseEvent) and not event.is_forwarded:
            self._mouse += 1
        await super().on_event(event)  # type: ignore[misc]

    # -- keys read after the user asked for the shell
    def _take_late_key(self, event: events.Key) -> None:
        entry: dict[str, object] = {"key": event.key, "char": event.character}
        if KEYLOG:
            log(kind="key", where="late", key=event.key)
        if self._late_open:
            self._late_keys.append(entry)
            return
        # After the hidden report. Textual's input thread is stopped by then,
        # so this is not expected; the key is still not lost.
        self._late_stragglers += 1
        self._late_forwarded += 1
        self._send(event="late_keys", keys=[entry])

    async def _collect_late_keys(self) -> tuple[list[dict[str, object]], dict[str, object]]:
        """Wait until every key Textual has read is in ``_late_keys``; return them.

        Call with the driver suspended: the input thread is joined, so it reads
        nothing more. What it read before is still on its way here, through
        ``run_coroutine_threadsafe(app._post_message(key))``. The marker takes
        the same route, so it is queued behind every such key, and the app
        handles its queue in order.
        """
        if LATE != "forward" or not self._late_capture:
            self._late_open = False
            return [], {}
        started = time.perf_counter()
        self._late_read.clear()
        asyncio.run_coroutine_threadsafe(
            self._post_message(LateKeysRead()),  # type: ignore[attr-defined]
            asyncio.get_running_loop())
        timed_out = False
        try:
            await asyncio.wait_for(self._late_read.wait(), LATE_READ_TIMEOUT_S)
        except asyncio.TimeoutError:
            timed_out = True
            self._late_read_timeouts += 1
        keys, self._late_keys = self._late_keys, []
        self._late_open = False
        # Then what was still in the console's buffer when the thread stopped,
        # and last what its parser still held.
        drained, self._drained = self._drained, []
        self._late_drained += len(drained)
        held = self._held_keys()
        self._late_held += len(held)
        for where, batch in (("drained", drained), ("held", held)):
            for event in batch:
                self._keys += 1
                self._late_seen += 1
                keys.append({"key": event.key, "char": event.character})
                if KEYLOG:
                    log(kind="key", where=where, key=event.key)
        self._late_forwarded += len(keys)
        wait_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self._late_wait_max_ms = max(self._late_wait_max_ms, wait_ms)
        return keys, {"late_wait_ms": wait_ms, "late_timed_out": timed_out}

    # -- keys left in the console's input buffer at a switch
    #
    # The console stores each key, when it is typed, in the form its input mode
    # asks for at that moment. Under Textual's mode an Up arrow is stored as the
    # three characters ESC [ A, and Enter as a bare carriage return with no key
    # code; under the shell's mode each is one key record. A key typed just
    # before a switch is still in the buffer in the old form when the other
    # program starts to read, and that program reads it as something else.
    # So whoever changes the mode reads what was typed before the change.

    def _note_mode_reset(self) -> None:
        if self._t_input_stopped:
            gap = (time.perf_counter() - self._t_input_stopped) * 1000.0
            self._mode_gap_ms = round(gap, 3)
            self._mode_gap_max_ms = max(self._mode_gap_max_ms, self._mode_gap_ms)
            self._t_input_stopped = 0.0

    def _drain_at_stop(self) -> None:
        """Right after Textual's input thread stopped: take what it did not read.

        The input mode goes back first, so that keys typed from now on are
        stored the shell's way and wait in the buffer for the shell. What is in
        the buffer at that point was typed before, and is handed over with the
        other late keys (``_collect_late_keys``).
        """
        if sys.platform != "win32" or self._console_in_before is None:
            return
        from textual.drivers import win32

        win32.set_console_mode(sys.__stdin__, self._console_in_before)
        self._note_mode_reset()
        parser = _INPUT_PARSERS[-1] if _INPUT_PARSERS else None
        self._drained.extend(self._read_pending_keys(parser))

    def _drain_at_start(self):  # type: ignore[no-untyped-def]
        """Just before Textual starts to read: take what the shell did not read.

        Returns what puts the console modes back as they are now, for the
        driver to call when it closes.
        """
        from textual.drivers import win32

        mode_in = win32.get_console_mode(sys.__stdin__)
        mode_out = win32.get_console_mode(sys.__stdout__)
        self._console_in_before = mode_in
        if LATE != "forward" or DRAIN != "both":
            return None
        # Keys typed from now on are stored Textual's way.
        win32.set_console_mode(sys.__stdin__, mode_in | win32.ENABLE_VIRTUAL_TERMINAL_INPUT)
        for event in self._read_pending_keys(None):
            self._arrival_drained += 1
            self.post_message(event)  # type: ignore[attr-defined]

        def restore() -> None:
            win32.set_console_mode(sys.__stdin__, mode_in)
            win32.set_console_mode(sys.__stdout__, mode_out)

        return restore

    def _read_pending_keys(self, parser: object | None) -> list[events.Key]:
        """Read every key now in the console's input buffer, in either form.

        ``parser`` is the stopped input thread's parser, so that a sequence it
        had begun is completed; without one a new parser is used and flushed.
        """
        from ctypes import byref, wintypes

        from textual._xterm_parser import XTermParser
        from textual.drivers import win32

        handle = wintypes.HANDLE(win32.GetStdHandle(win32.STD_INPUT_HANDLE))
        pending = wintypes.DWORD(0)
        win32.KERNEL32.GetNumberOfConsoleInputEvents(handle, byref(pending))
        own_parser = parser is None
        if own_parser:
            parser = XTermParser()
        keys: list[events.Key] = []

        def take(tokens) -> None:  # type: ignore[no-untyped-def]
            keys.extend(token for token in tokens if isinstance(token, events.Key))

        def release_held() -> None:
            # An Escape the parser is still holding was typed before whatever
            # comes next, so it is given up first.
            if not own_parser and not HELD:
                return  # the control run that leaves a held key alone
            if getattr(parser, "_timeout_time", None) is not None:
                parser._timeout_time = 0.0  # type: ignore[union-attr]
                take(parser.tick())  # type: ignore[union-attr]

        try:
            take(parser.tick())  # type: ignore[union-attr]
            if pending.value:
                records = (win32.INPUT_RECORD * pending.value)()
                read = wintypes.DWORD(0)
                win32.KERNEL32.ReadConsoleInputW(handle, byref(records), pending.value,
                                                 byref(read))
                text: list[str] = []

                def feed() -> None:
                    if text:
                        take(parser.feed(  # type: ignore[union-attr]
                            "".join(text).encode("utf-16", "surrogatepass").decode("utf-16")))
                        text.clear()

                for record in records[: read.value]:
                    if record.EventType != 0x0001:  # only key records
                        continue
                    key = record.Event.KeyEvent
                    if not key.bKeyDown:
                        continue
                    code = key.wVirtualKeyCode
                    if key.dwControlKeyState and code == 0:
                        continue  # as Textual's own reader does
                    char = key.uChar.UnicodeChar
                    if char != "\x00" or code in (0, VK_SPACE):
                        text.append(char)
                    elif code in VK_KEYS:
                        feed()
                        release_held()
                        keys.append(events.Key(VK_KEYS[code], None))
                    # else a modifier on its own: nothing was typed
                feed()
            if own_parser:
                release_held()  # the stopped thread's parser is left to _held_keys
        except Exception as error:  # noqa: BLE001 - never fail the handoff over this
            log(kind="drain_failed", error=repr(error))
        return keys

    def _held_keys(self) -> list[events.Key]:
        """Keys the stopped input thread's parser was still holding.

        Call only with the driver suspended: the thread is joined then, and
        nothing else touches its parser.
        """
        if not HELD or not _INPUT_PARSERS:
            return []
        parser = _INPUT_PARSERS[-1]
        if getattr(parser, "_timeout_time", None) is None:
            return []
        try:
            parser._timeout_time = 0.0  # type: ignore[attr-defined]
            return [token for token in parser.tick()  # type: ignore[attr-defined]
                    if isinstance(token, events.Key)]
        except Exception as error:  # noqa: BLE001 - never fail the handoff over this
            log(kind="held_keys_failed", error=repr(error))
            return []

    def _begin_show(self, returned: list[dict[str, object]]) -> None:
        """The shell asked for this UI. ``returned`` are late keys it did not use.

        They were typed after the key that asked for this UI, so they belong
        here, ahead of anything this UI reads once its driver is back.
        """
        self._late_capture = False
        for entry in returned:
            character = entry.get("char")
            event = events.Key(str(entry.get("key")),
                               character if isinstance(character, str) else None)
            self._returned_ids.add(id(event))
            self.post_message(event)  # type: ignore[attr-defined]
        self._returned += len(returned)
        self._show.set()

    # -- control channel
    def _send(self, **message: object) -> None:
        writer = self._channel_writer
        if writer is None or writer.is_closing():
            return
        writer.write((json.dumps(message) + "\n").encode("utf-8"))

    async def _channel(self) -> None:
        host, port = ADDR.rsplit(":", 1)
        try:
            reader, writer = await asyncio.open_connection(host, int(port))
        except OSError as error:
            # Nobody listens: the shell went while this process was starting.
            log(kind="channel_never_opened", error=type(error).__name__)
            self._shell_lost("connect")
            return
        self._channel_writer = writer
        driver_bases = [cls.__name__ for cls in type(self._driver).__mro__[1:3]]  # type: ignore[attr-defined]
        self._send(event="hello", token=TOKEN, pid=os.getpid(), guard=GUARD,
                   quit_mode=QUIT_MODE, textual=textual.__version__,
                   driver="/".join(driver_bases), app=type(self).__name__)
        self._begin_hide("boot")
        ended = "closed"
        while True:
            try:
                line = await reader.readline()
            except (ConnectionError, OSError) as error:
                # A shell that is ended, not one that exits, resets the
                # connection: this is the usual way its loss shows here.
                ended = type(error).__name__
                break
            if not line:
                break
            message = json.loads(line)
            command = message.get("cmd")
            if command == "show":
                self._begin_show(message.get("keys") or [])
            elif command == "hide":
                self._begin_hide("shell")
            elif command == "report":
                self._send(event="report", **self._stats())
            elif command == "quit":
                self._quit_asked = True
                self._quit()
        log(kind="channel_ended", how=ended, asked_to_quit=self._quit_asked)
        if self._quit_asked or TEST_NO_CHANNEL_WATCH:
            return
        if LIFETIME:
            # The shell never closes the channel while it lives.
            self._shell_lost(f"channel {ended}")
        elif ended == "closed":
            self._quit()
        # else, as before this was built: the failed read ended this worker
        # and nothing else noticed.

    def _quit(self) -> None:
        log(kind="quit", suspended=self._handoff_suspended, mode=QUIT_MODE)
        if self._handoff_suspended and QUIT_MODE == "resume":
            self._quit_requested = True
            self._show.set()
            return
        self.exit()  # type: ignore[attr-defined]

    def action_to_shell(self) -> None:
        self._begin_hide("key")

    def _begin_hide(self, reason: str) -> None:
        if self._hold_running:
            return
        self._hold_running = True
        if LATE != "deliver" and not self._skip_driver_start:
            # From this moment the user is typing at the shell.
            self._late_capture = True
            self._late_open = True
            self._late_keys = []
        self._t_hide_req = time.time_ns()
        self.run_worker(self._hold_hidden(reason), group="handoff", exit_on_error=False)  # type: ignore[attr-defined]

    async def _hold_hidden(self, reason: str) -> None:
        """Keep the driver suspended until the shell asks for the legacy UI."""
        if self._shell_gone:
            self._hold_running = False
            return  # the shell went while this hide was waiting to start
        self._show.clear()
        guard = (self.batch_update() if GUARD in ("batch", "both")  # type: ignore[attr-defined]
                 else contextlib.nullcontext())
        t_resume = 0
        # Hidden start: Textual has read nothing, so there are no late keys.
        never_shown = self._skip_driver_start
        try:
            with guard, self.suspend(), _quiet_streams():  # type: ignore[attr-defined]
                self._handoff_suspended = True
                self._hidden_count += 1
                if never_shown:
                    self._late_open = False
                    late, late_facts = [], {"late_wait_ms": 0.0, "late_timed_out": False}
                else:
                    late, late_facts = await self._collect_late_keys()
                self._send(event="hidden", reason=reason, t_req=self._t_hide_req,
                           t=time.time_ns(), late_keys=late, **late_facts)
                log(kind="hidden", reason=reason, late=len(late),
                    mode_gap_ms=self._mode_gap_ms, late_drained=self._late_drained,
                    **late_facts)
                self.handoff_hidden()
                if not self._test_crash_set and TEST_UI_CRASH == (
                        "never-shown" if reason == "boot" else "hidden"):
                    self._arm_test_crash()
                try:
                    await self._show.wait()
                finally:
                    # With the shell gone this UI never draws again: its
                    # writes stay dropped until the process ends.
                    self._handoff_suspended = bool(self._shell_gone)
                    t_resume = time.time_ns()
                    if (self._show.is_set() and not self._quit_requested
                            and not self._shell_gone):
                        # The first show: from here Textual may start its driver.
                        self._skip_driver_start = False
                    if not self._quit_requested:
                        self.handoff_showing()
        except SuspendNotSupported as error:
            log(kind="suspend_not_supported", error=repr(error))
        finally:
            self._hold_running = False
            self._late_capture = False
            self._late_open = False
        if self._quit_requested:
            self.exit()  # type: ignore[attr-defined]
            return
        if RESIZE_ON_RESUME or never_shown:
            # The first show after a hidden start: the size was the shell's
            # word, and the window may have changed since.
            import shutil

            from textual.geometry import Size

            now = Size(*shutil.get_terminal_size())
            if RESIZE_ON_RESUME or now != self.size:  # type: ignore[attr-defined]
                self.post_message(events.Resize(now, now))  # type: ignore[attr-defined]
        if TEST_UI_CRASH == "first-show" and not self._test_crash_set:
            self._arm_test_crash()
        self.refresh(layout=True)  # type: ignore[attr-defined]
        self.call_after_refresh(self._announce_shown, t_resume)  # type: ignore[attr-defined]

    def handoff_hidden(self) -> None:
        """Hook: the app has just been hidden. Runs on the UI thread."""

    def handoff_showing(self) -> None:
        """Hook: the app is about to be shown again. Not called for a quit."""

    def _announce_shown(self, t_resume: int) -> None:
        self._send(event="shown", t_resume=t_resume, t=time.time_ns(), **self._stats())
        size = self.size  # type: ignore[attr-defined]
        log(kind="shown", size=[size.width, size.height])
        if TEST_UI_CRASH == "shown" and not self._test_crash_set:
            self._arm_test_crash()
