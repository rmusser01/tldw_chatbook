"""Helper for checking the terminal handoff by hand in a real terminal window.

    python hand_check.py run <name>      start the shell and the Textual child in THIS window
    python hand_check.py follow <name>   in a second window: print, live, what each side reads
    python hand_check.py summary <name>  the same after the run
    python hand_check.py kill <name> --target host|shell|launcher --when now|to-shell|to-textual
    python hand_check.py signal <name>   send the run's window a Ctrl+C SIGNAL (not a key)
    python hand_check.py modes           the console modes of this window

Logs go to hand-runs/<name>/ beside this file (git ignores them). Standard
library only; Windows only. The steps are in HAND_CHECKS.md.

``run`` adds nothing to the handoff: it notes the console modes, starts the
shell exactly as the README's by-hand command does (with the key logs on),
waits, and notes the modes again. It also counts Ctrl+C signals that reach
this window, which only happens while the console is in its start mode. If a
parent had told the console's programs to ignore Ctrl+C, it undoes that, so
that a run under a test harness behaves like a window started by hand
(HAND_CHECK_KEEP_CTRL_C_IGNORED=1 leaves it).

``kill`` ends one process of a run, either at once or timed to land in the
middle of a switch (a hand cannot hit a tenth of a second). It ends only a
process that the run's own logs name and that was started with the run.

``signal`` sends a Ctrl+C signal to every program in the run's window, as a
program that wants to stop them would. No key is typed. The host answers it
with the application's own rule (a graceful exit; a second signal ends it at
once) and the shell ends when the host does.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
# HAND_CHECK_RUNS moves the logs elsewhere (used to try this helper under a pseudo-terminal).
RUNS = Path(os.environ.get("HAND_CHECK_RUNS") or SPIKE / "hand-runs")
SHELL_EXE = SPIKE / "shell-rs" / "target" / "release" / "shell-rs.exe"
CHILDREN = {"late": "child_late.py", "min": "child_min.py"}
SLOW_SWITCH_MS = 300.0

IN_FLAGS = {0x1: "PROCESSED_INPUT", 0x2: "LINE_INPUT", 0x4: "ECHO_INPUT", 0x8: "WINDOW_INPUT",
            0x10: "MOUSE_INPUT", 0x20: "INSERT_MODE", 0x40: "QUICK_EDIT", 0x80: "EXTENDED_FLAGS",
            0x100: "AUTO_POSITION", 0x200: "VIRTUAL_TERMINAL_INPUT"}
OUT_FLAGS = {0x1: "PROCESSED_OUTPUT", 0x2: "WRAP_AT_EOL", 0x4: "VIRTUAL_TERMINAL_PROCESSING",
             0x8: "DISABLE_NEWLINE_AUTO_RETURN", 0x10: "LVB_GRID_WORLDWIDE"}

KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None


# -- Windows: console modes and processes ------------------------------------

def _console_mode(name: str) -> int | None:
    """The mode of this window's input ("CONIN$") or output ("CONOUT$") buffer."""
    KERNEL32.CreateFileW.restype = wintypes.HANDLE
    KERNEL32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.HANDLE]
    handle = KERNEL32.CreateFileW(name, 0x80000000 | 0x40000000, 0x1 | 0x2, None, 3, 0, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        return None
    try:
        mode = wintypes.DWORD()
        if not KERNEL32.GetConsoleMode(wintypes.HANDLE(handle), ctypes.byref(mode)):
            return None
        return mode.value
    finally:
        KERNEL32.CloseHandle(wintypes.HANDLE(handle))


def console_modes() -> list[int | None]:
    return [_console_mode("CONIN$"), _console_mode("CONOUT$")]


def mode_text(modes: list[int | None] | None) -> str:
    if not modes or len(modes) != 2:
        return "unknown"
    return " ".join(f"{label}={'none' if value is None else f'0x{value:04x}'}"
                    for label, value in zip(("in", "out"), modes))


def flag_names(value: int | None, names: dict[int, str]) -> str:
    if value is None:
        return "no console"
    return ", ".join(name for bit, name in names.items() if value & bit) or "none"


class _ProcessEntry(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]


def processes() -> dict[int, tuple[int, str]]:
    """Every process now: pid -> (parent pid, program name)."""
    KERNEL32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snapshot = KERNEL32.CreateToolhelp32Snapshot(0x2, 0)
    found: dict[int, tuple[int, str]] = {}
    entry = _ProcessEntry()
    entry.dwSize = ctypes.sizeof(_ProcessEntry)
    more = KERNEL32.Process32FirstW(wintypes.HANDLE(snapshot), ctypes.byref(entry))
    while more:
        found[entry.th32ProcessID] = (entry.th32ParentProcessID, entry.szExeFile)
        more = KERNEL32.Process32NextW(wintypes.HANDLE(snapshot), ctypes.byref(entry))
    KERNEL32.CloseHandle(wintypes.HANDLE(snapshot))
    return found


def created_ns(pid: int) -> int | None:
    """When a process was started (Unix time, ns), or None if it cannot be read."""
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    handle = KERNEL32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not KERNEL32.GetProcessTimes(wintypes.HANDLE(handle), *map(ctypes.byref, times)):
            return None
        ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return (ticks - 116444736000000000) * 100
    finally:
        KERNEL32.CloseHandle(wintypes.HANDLE(handle))


def watch_handle(pid: int) -> int | None:
    """A handle that can be waited on for the process's end, or None."""
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    return KERNEL32.OpenProcess(0x00100000, False, pid) or None


def ended_within(handle: int | None, seconds: float) -> bool:
    """Wait for a process to end, at most this long. Without a handle: it is gone."""
    if handle is None:
        return True
    KERNEL32.WaitForSingleObject.restype = wintypes.DWORD
    return KERNEL32.WaitForSingleObject(wintypes.HANDLE(handle), int(seconds * 1000)) == 0


def terminate(pid: int) -> bool:
    """End a process the way Task Manager's "End task" does: no warning to it."""
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    handle = KERNEL32.OpenProcess(0x0001, False, pid)
    if not handle:
        return False
    try:
        return bool(KERNEL32.TerminateProcess(wintypes.HANDLE(handle), 1))
    finally:
        KERNEL32.CloseHandle(wintypes.HANDLE(handle))


# Runs in a process of its own: it leaves its console for the run's, sends
# Ctrl+C to every program there, and ignores the signal itself. It prints when
# it sent each one, on a clock that all processes share (perf_counter is
# system-wide on Windows).
SIGNAL_HELPER = r"""
import ctypes, json, sys, time
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
pid, times, gap_s = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]) / 1000.0
kernel32.FreeConsole()
if not kernel32.AttachConsole(pid):
    print(json.dumps({"error": "AttachConsole failed: %d" % ctypes.get_last_error()}))
    raise SystemExit(2)
kernel32.SetConsoleCtrlHandler(None, True)
sent, ok = [], []
for number in range(times):
    if number:
        time.sleep(gap_s)
    ok.append(bool(kernel32.GenerateConsoleCtrlEvent(0, 0)))
    sent.append(time.perf_counter_ns())
# Report first: if the run's console closes while this process is still on it,
# Windows ends this process too.
print(json.dumps({"sent": sent, "ok": ok}), flush=True)
time.sleep(0.1)  # Windows delivers on threads of its own: stay until it has
kernel32.FreeConsole()
"""


MODES_HELPER = r"""
import ctypes, json, sys
from ctypes import wintypes
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
kernel32.FreeConsole()
if not kernel32.AttachConsole(int(sys.argv[1])):
    print(json.dumps({"error": "AttachConsole failed: %d" % ctypes.get_last_error()}))
    raise SystemExit(2)
modes = []
for name in ("CONIN$", "CONOUT$"):
    handle = kernel32.CreateFileW(name, 0x80000000 | 0x40000000, 0x1 | 0x2, None, 3, 0, None)
    mode = wintypes.DWORD()
    ok = kernel32.GetConsoleMode(wintypes.HANDLE(handle), ctypes.byref(mode))
    modes.append(mode.value if ok else None)
kernel32.FreeConsole()
print(json.dumps({"modes": modes}), flush=True)
"""


def console_modes_of(console_pid: int) -> list[int | None] | None:
    """The input and output modes of the window that process is on, read by a
    helper that joins the window for a moment and has left it on return."""
    done = subprocess.run([sys.executable, "-I", "-c", MODES_HELPER, str(console_pid)],
                          capture_output=True, text=True, creationflags=0x08000000,
                          check=False)
    try:
        return json.loads(done.stdout.strip().splitlines()[-1]).get("modes")
    except (IndexError, ValueError):
        return None


def start_ctrl_c_signal(console_pid: int, times: int = 1,
                        gap_ms: float = 0.0) -> subprocess.Popen:
    """Send Ctrl+C, as a signal, to every program on that process's console."""
    return subprocess.Popen(
        [sys.executable, "-I", "-c", SIGNAL_HELPER, str(console_pid), str(times), str(gap_ms)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        creationflags=0x08000000)  # no window of its own


def signal_and_watch(console_pid: int, watch: dict[str, int], times: int, gap_ms: float,
                     wait_s: float) -> dict:
    """Send the signal and time, from the first one, how long each process lived on."""
    handles = {role: watch_handle(pid) for role, pid in watch.items()}
    helper = start_ctrl_c_signal(console_pid, times, gap_ms)
    ended_ns: dict[str, int] = {}
    deadline = time.perf_counter() + wait_s
    while time.perf_counter() < deadline and len(ended_ns) < len(handles):
        for role, handle in handles.items():
            if role not in ended_ns and ended_within(handle, 0):
                ended_ns[role] = time.perf_counter_ns()
        time.sleep(0.0005)
    for handle in handles.values():
        if handle is not None:
            KERNEL32.CloseHandle(wintypes.HANDLE(handle))
    said = helper.communicate(timeout=15)[0].strip().splitlines()
    try:
        report = json.loads(said[-1])
    except (IndexError, ValueError):
        report = {"error": " ".join(said)[:300] or "the helper said nothing"}
    if report.get("error") or not report.get("sent"):
        return {"error": report.get("error") or "nothing was sent"}
    first = report["sent"][0]
    return {"sent": len(report["sent"]), "delivered": all(report["ok"]),
            "gap_ms": gap_ms if len(report["sent"]) > 1 else None,
            "gone_ms": {role: (round((ended_ns[role] - first) / 1e6, 1)
                               if role in ended_ns else None) for role in watch}}


# -- logs ---------------------------------------------------------------------

class Tail:
    """New complete JSON lines of a log file since the last call."""

    def __init__(self, path: Path, source: str, from_end: bool = False) -> None:
        self.path, self.source, self.rest = path, source, b""
        self.pos = path.stat().st_size if from_end and path.exists() else 0

    def read(self) -> list[dict]:
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self.pos)
                data = handle.read()
        except OSError:
            return []
        self.pos += len(data)
        *lines, self.rest = (self.rest + data).split(b"\n")
        records = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            record["_from"] = self.source
            records.append(record)
        return records


def run_dir(name: str) -> Path:
    return RUNS / name


def tails(run: Path) -> list[Tail]:
    return [Tail(run / "shell.jsonl", "shell"), Tail(run / "child.jsonl", "host"),
            Tail(run / "run.jsonl", "run")]


def note(run: Path, **record: object) -> None:
    record["t"] = time.time_ns()
    with open(run / "run.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class Story:
    """Turns the two programs' log records into lines a person can check."""

    def __init__(self, out=print) -> None:  # type: ignore[no-untyped-def]
        self.out = out
        self.t0: int | None = None
        self.start_modes: list[int] | None = None
        self.end_modes: list[int] | None = None
        self.shell_code: object = None
        self.host_pid: int | None = None
        self.to_shell_ms: list[float] = []
        self.to_textual_ms: list[float] = []
        self.keys = {"console": 0, "forwarded": 0, "ui": 0, "returned": 0,
                     "late": 0, "drained": 0, "held": 0}
        self.dropped = 0
        self.stragglers = 0
        self.marker_timeouts = 0
        self.trouble: list[str] = []
        self.hidden_changes: list[str] = []
        self.shell_stats: dict = {}
        self.host_stats: dict = {}
        self.typed_since_stats = 0
        self.mouse_line_at = {"shell": 0.0, "host": 0.0}
        self.mouse_printed = {"shell": 0, "host": 0}
        self.wrapper_end: dict | None = None
        self.wrapper_start: dict | None = None
        # Lifetimes and Ctrl+C (ADR-385 rules 2 and 3)
        self.signals = {"shell": 0, "host": 0}
        self.ended_at_boot = ""
        self.shell_lost: dict | None = None
        self.host_stopped: dict | None = None
        self.terminal_first: dict | None = None
        self.host_code: object = None
        self.restored_from: object = None
        self.killed: dict | None = None
        self.signalled: dict | None = None
        # The shell on screen first (ADR-385 rule 2, Q8)
        self.shell_first = False
        self.term_asked: dict | None = None
        self.attached: dict | None = None
        self.start_stops: list[dict] = []
        self.own_signals = 0  # stop signals the shell sent and has not seen arrive yet
        self.lost_at_start: dict | None = None
        self.last_lines: dict | None = None
        # A crash of the host's UI
        self.ui_crash: dict | None = None
        self.crash_screen: dict | None = None
        self.crash_shown: dict | None = None
        self.end_signals = 0

    def line(self, record: dict, who: str, text: str) -> None:
        stamp = record.get("t", 0)
        if self.t0 is None:
            self.t0 = stamp
        self.out(f"{(stamp - self.t0) / 1e9:8.3f}  {who:<8} {text}")

    def feed(self, records: list[dict]) -> None:
        for record in sorted(records, key=lambda item: item.get("t", 0)):
            handler = {"shell": self._shell, "host": self._host, "run": self._run}[record["_from"]]
            handler(record, record.get("kind"))

    # -- the wrapper's own notes
    def _run(self, record: dict, kind: str | None) -> None:
        if kind == "wrapper_start":
            self.wrapper_start = record
        elif kind == "wrapper_end":
            self.wrapper_end = record
        elif kind == "killed":
            self.killed = record
            self.line(record, "KILL", f"{record.get('target')} pid {record.get('pid')} ended "
                      f"({record.get('when')}; {record.get('detail')})")
            for role, gone_ms in (record.get("others_gone_ms") or {}).items():
                self.line(record, "KILL", f"   {role} gone {gone_ms:.0f} ms later"
                          if gone_ms is not None else f"   {role} STILL RUNNING")
        elif kind == "signal_sending":
            self.signalled = record  # the signals that follow were sent on purpose
            self.line(record, "SIGNAL", f"sending Ctrl+C as a signal, {record.get('times')} "
                      "time(s)")
        elif kind == "signalled":
            self.signalled = record
            for role, gone_ms in (record.get("gone_ms") or {}).items():
                self.line(record, "SIGNAL", f"   {role} gone {gone_ms:.0f} ms after the first"
                          if gone_ms is not None else f"   {role} STILL RUNNING")

    @staticmethod
    def _answer_text(record: dict) -> str:
        if record.get("ctrl_c_typed"):
            return "Ctrl+C was typed while the shell asked the terminal about images"
        if not record.get("answered"):
            return (f"the terminal did not answer the shell's questions about images within "
                    f"{record.get('took_ms', 0):.0f} ms")
        cell = record.get("cell")
        return (f"the terminal answered in {record.get('took_ms', 0):.1f} ms: Sixel "
                f"{'yes' if record.get('sixel') else 'no'}, Kitty graphics "
                f"{'yes' if record.get('tgp') else 'no'}, cell "
                + (f"{cell[0]}x{cell[1]} pixels" if cell else "size not given"))

    # -- the shell's log
    def _shell(self, record: dict, kind: str | None) -> None:
        if kind == "start":
            self.start_modes = [record.get("orig_in"), record.get("orig_out")]
            width, height = record.get("size", [0, 0])
            self.line(record, "shell", f"started; console modes {mode_text(self.start_modes)}; "
                      f"window {width}x{height}")
        elif kind == "hello":
            text = (f"connected: pid {record.get('pid')}, Textual {record.get('textual')}, "
                    f"{record.get('boot_ms', 0):.0f} ms after it was started")
            self.line(record, "host", text if record.get("ok") else text + "  TOKEN REFUSED")
        elif kind == "handoff_to_shell":
            late = record.get("late_keys") or 0
            if record.get("reason") == "boot":
                if not self.shell_first:  # shell first: it has been on screen all along
                    self.line(record, "SWITCH", "shell on screen (start)")
                return
            total = float(record.get("total_ms") or 0.0)
            self.to_shell_ms.append(total)
            text = (f"shell on screen {total:.0f} ms after Ctrl+B"
                    f" (late keys in the host's report: {late}")
            if record.get("late_wait_ms") is not None:
                text += f"; it waited {record['late_wait_ms']} ms for them"
            text += ")"
            if record.get("late_timed_out"):
                self.marker_timeouts += 1
                text += "  THE HOST'S WAIT TIMED OUT"
            self.line(record, "SWITCH", text + self._slow(total))
        elif kind == "released_terminal":
            if record.get("reason") == "to_legacy":
                left = record.get("left_in")
                processed = ("" if left is None else
                             "; Ctrl+C is a SIGNAL until Textual reads" if left & 0x1 else
                             "; Ctrl+C stays a key")
                self.line(record, "shell", "gave up the terminal (l)" + processed)
            else:
                self.line(record, "shell", "left its own screen (exit)")
        elif kind == "ctrl_c_signal" and self.own_signals > 0:
            # The signal the shell sent the host to stop its start reaches
            # every program on the console, the shell too.
            self.own_signals -= 1
            self.line(record, "shell", "its own stop signal to the host arrived here as well")
        elif kind == "ctrl_c_signal":
            self.signals["shell"] += int(record.get("count") or 1)
            text = (f"Ctrl+C arrived as a SIGNAL, not a key ({record.get('count')}, shell state "
                    f"{record.get('state')}); left to the host")
            if self.signalled:
                self.line(record, "shell", text)
            else:
                self._trouble(record, "shell", text)
        elif kind == "ended_at_boot":
            self.ended_at_boot = str(record.get("why") or "")
            self.line(record, "shell", f"ended the session before the host's first report "
                      f"({record.get('why')})")
        elif kind == "handoff_to_legacy":
            total = float(record.get("total_ms") or 0.0)
            self.to_textual_ms.append(total)
            size = record.get("size") or [0, 0]
            self.line(record, "SWITCH", f"Textual on screen {total:.0f} ms after l; "
                      f"size {size[0]}x{size[1]}" + self._slow(total))
        elif kind == "key":
            source = record.get("src")
            self.keys["forwarded" if source == "forwarded" else "console"] += 1
            where = "from the host's report" if source == "forwarded" else "read from the console"
            self.line(record, "key", f"at the shell:  {str(record.get('key')):<12} ({where})")
        elif kind == "unmapped_key":
            self.dropped += 1
            self.line(record, "key", f"DROPPED: the shell has no name for {record.get('entry')}")
        elif kind == "late_keys_after_hidden":
            self.stragglers += int(record.get("count") or 0)
            self.line(record, "key", f"{record.get('count')} late key(s) AFTER the host's report")
        elif kind == "child_ticks_stopped" and self.ui_crash:
            self.line(record, "shell", "the host's reports stopped (it is shutting down "
                      "after the crash)")
        elif kind == "child_ticks_stopped":
            self._trouble(record, "shell", f"the host stopped ticking for "
                          f"{record.get('silent_s', 0):.1f} s (shell state {record.get('state')})")
        elif kind == "channel_closed":
            self.line(record, "shell", f"control channel closed (shell state {record.get('state')})")
        elif kind == "child_exited":
            self.line(record, "shell", f"its child exited with code {record.get('code')} "
                      f"(shell state {record.get('state')})")
        elif kind in ("child_quit_timeout", "child_never_connected"):
            self._trouble(record, "shell", kind.replace("_", " "))
        elif kind == "took_terminal" and record.get("reason") == "start":
            self.shell_first = True
            self.line(record, "SWITCH", "shell on screen before the host is started; first "
                      f"frame {record.get('first_frame_ms', 0):.1f} ms after the shell began")
        elif kind == "term_asked":
            self.term_asked = record
            self.line(record, "shell", self._answer_text(record))
        elif kind == "host_attached":
            self.attached = record
            self.line(record, "SWITCH", "the host has reported; it took "
                      f"{record.get('after_ms', 0) / 1000.0:.1f} s, and the shell read "
                      f"{record.get('keys', 0)} keys meanwhile")
        elif kind == "stop_at_start":
            self.start_stops.append(record)
            if record.get("signal_sent"):
                self.own_signals += 1
            self.line(record, "shell", "stop asked while the host starts ("
                      + ("a key" if record.get("why") == "key" else "a Ctrl+C signal") + ")")
        elif kind == "ui_crashed":
            self.ui_crash = record
            self.line(record, "shell", f"THE HOST'S UI CRASHED: {record.get('error')} "
                      f"(the shell's state: {record.get('state')})")
        elif kind == "ending":
            self.crash_screen = record
            how = "took the terminal" if record.get("took_terminal") else "held the terminal"
            self.line(record, "SWITCH", f"shell on screen with the crash; it {how} "
                      f"{record.get('ms_after_crash_heard', 0):.0f} ms after it heard")
        elif kind == "end_signal":
            self.end_signals += 1
            if record.get("signal_sent"):
                self.own_signals += 1
            self.line(record, "shell", "Ctrl+C on the crash screen: a Ctrl+C signal sent to "
                      f"the host ({record.get('signals_sent')})")
        elif kind == "end_wait_over":
            self._trouble(record, "shell", "the host did not end within "
                          f"{record.get('waited_s', 0):.0f} s of the crash and was ended")
        elif kind == "ui_crash_shown":
            self.crash_shown = record
            self.line(record, "shell", "printed the crash and the last "
                      f"{record.get('lines_shown')} lines of the host's log")
        elif kind == "host_last_lines_shown":
            self.last_lines = record
            self.line(record, "shell", f"showed the last {record.get('lines_shown')} lines of "
                      "the host's start log")
        elif kind == "quit_requested":
            self.line(record, "shell", "quit asked (q)")
        elif kind == "after_child_exit":
            owned = "had" if record.get("owns_terminal") else "did NOT have"
            self.line(record, "shell", f"after its child exited: console modes "
                      f"{mode_text(record.get('modes'))}; the shell {owned} the terminal")
        elif kind == "exit":
            self.end_modes = record.get("modes")
            self.shell_code = record.get("code")
            self.host_code = record.get("host_code")
            self.restored_from = record.get("restored_from")
            same = "same as at the start" if self.end_modes == self.start_modes else \
                "DIFFERENT from the start"
            self.line(record, "shell", f"put the terminal back; exit code {record.get('code')} "
                      f"(the host's: {record.get('host_code')}); console modes "
                      f"{mode_text(self.end_modes)}: {same}")
        elif kind == "stats":
            previous, self.shell_stats = self.shell_stats, record
            if previous and record.get("size") != previous.get("size"):
                width, height = record.get("size", [0, 0])
                self.line(record, "shell", f"window is now {width}x{height}")
            self._mouse(record, "shell", int(record.get("mouse") or 0))

    # -- the Textual host's log
    def _host(self, record: dict, kind: str | None) -> None:
        if kind == "start":
            self.host_pid = record.get("pid")
            self.line(record, "host", f"started: pid {record.get('pid')}, "
                      f"late keys: {record.get('late', 'forward')}")
        elif kind == "key":
            where, key = record.get("where"), str(record.get("key"))
            if where in self.keys:
                self.keys[str(where)] += 1
            if where == "ui":
                if key != "ctrl+b":
                    self.typed_since_stats += 1
                self.line(record, "key", f"at Textual:    {key}")
            elif where == "returned":
                self.typed_since_stats += 1
                self.line(record, "key", f"at Textual:    {key:<12} (given back by the shell)")
            else:
                how = {"late": "read by Textual after Ctrl+B",
                       "drained": "was in the console's buffer when Textual stopped",
                       "held": "an Escape Textual was still holding"}.get(str(where), str(where))
                self.line(record, "", f"   host kept for the shell: {key:<12} ({how})")
        elif kind == "hidden":
            self.line(record, "", f"   host hidden ({record.get('reason')})")
        elif kind == "shown":
            pass  # the shell's handoff_to_legacy line says it
        elif kind == "quit":
            hidden = "hidden" if record.get("suspended") else "on screen"
            self.line(record, "host", f"asked to quit while {hidden}")
        elif kind == "exit":
            self.line(record, "host", "left its run loop")
        elif kind == "shell_lost_at_start":
            self.lost_at_start = record
            self.line(record, "host", "THE SHELL IS GONE while the host starts; ending the start")
        elif kind == "shell_lost":
            self.shell_lost = record
            hidden = "hidden" if record.get("suspended") else "on screen"
            self.line(record, "host", f"THE SHELL IS GONE ({record.get('how')}); Textual was "
                      f"{hidden}; stopping")
        elif kind == "terminal_put_back_first":
            self.terminal_first = record
            done = "put the terminal back" if record.get("restored") else \
                "COULD NOT put the terminal back"
            self.line(record, "host", f"{done} {record.get('ms')} ms after noticing, before "
                      "its shutdown")
        elif kind == "stopped_after_shell_loss":
            self.host_stopped = record
            put_back = "put the terminal back" if record.get("terminal_restored") else \
                "COULD NOT put the terminal back"
            self.line(record, "host", f"stopped {record.get('stop_ms')} ms after it noticed; "
                      f"{put_back}; console modes {mode_text(record.get('modes'))}")
        elif kind == "shell_lost_forced_exit":
            self._trouble(record, "host", f"did not stop within {record.get('after_s')} s of the "
                          "shell's end and was ended from a thread")
        elif kind == "ui_crashed":
            hidden = ("never shown" if record.get("never_shown")
                      else "hidden" if record.get("suspended") else "on screen")
            self.line(record, "host", f"its UI crashed ({hidden}): {record.get('error')}")
        elif kind == "ui_stopped":
            self.line(record, "host", "Textual left the terminal "
                      f"{record.get('ms_after_crash')} ms after the crash")
        elif kind == "ctrl_c_signal" and self.end_signals:
            # Asked for on the shell's crash screen; the host answers by its own rule.
            self.line(record, "host", f"the Ctrl+C signal the shell sent: {record.get('did')}")
        elif kind == "ctrl_c_signal":
            self.signals["host"] += 1
            text = f"Ctrl+C arrived as a SIGNAL, not a key; {record.get('did') or 'ignored'}"
            if self.signalled:
                self.line(record, "host", text)
            else:
                self._trouble(record, "host", text)
        elif kind in ("terminal_restore_failed", "shell_watch_failed"):
            self._trouble(record, "host", f"{kind.replace('_', ' ')}: "
                          f"{record.get('error') or record.get('state')}")
        elif kind == "loop_stalled" and self.ui_crash:
            self.line(record, "host", f"its shutdown after the crash held the UI thread for "
                      f"{record.get('stalled_s')} s")
        elif kind == "loop_stalled":
            self._trouble(record, "host", f"event loop stalled for {record.get('stalled_s')} s")
        elif kind in ("drain_failed", "held_keys_failed", "suspend_not_supported"):
            self._trouble(record, "host", f"{kind.replace('_', ' ')}: {record.get('error')}")
        elif kind == "stats":
            self._host_stats(record)

    def _host_stats(self, record: dict) -> None:
        previous, self.host_stats = self.host_stats, record
        typed, self.typed_since_stats = self.typed_since_stats, 0
        if not previous:
            return
        was_hidden, hidden = bool(previous.get("suspended")), bool(record.get("suspended"))
        if hidden and was_hidden:
            when, counts = "WHILE HIDDEN", True
        elif hidden:
            # Up to a quarter second before Ctrl+B is in this window too.
            when, counts = "AT THE SWITCH TO THE SHELL", typed == 0
            if not counts:
                when += " (keys typed just before Ctrl+B explain it)"
        elif was_hidden:
            when, counts = "at the switch to Textual", False
        else:
            when, counts = "on screen", False
        for name, label in (("field", "Textual's field"), ("focus", "Textual's focus")):
            if name in record and record.get(name) != previous.get(name):
                text = f"{label}: {previous.get(name)!r} -> {record.get(name)!r}  [{when}]"
                self.line(record, "host", text)
                if counts:
                    self.hidden_changes.append(text)
        if record.get("size") != previous.get("size"):
            width, height = record.get("size", [0, 0])
            self.line(record, "host", f"Textual's size is now {width}x{height}")
        self._mouse(record, "host", int(record.get("mouse") or 0))

    # -- shared
    def _slow(self, total_ms: float) -> str:
        return "  <-- SLOW" if total_ms > SLOW_SWITCH_MS else ""

    def _trouble(self, record: dict, who: str, text: str) -> None:
        self.trouble.append(text)
        self.line(record, who, "TROUBLE: " + text)

    def _mouse(self, record: dict, who: str, total: int) -> None:
        """Mouse reports seen, at most one line a second."""
        if total == self.mouse_printed[who]:
            return
        stamp = record.get("t", 0) / 1e9
        if stamp - self.mouse_line_at[who] < 1.0:
            return
        side = "the shell" if who == "shell" else "Textual"
        self.line(record, "mouse", f"{side} has now seen {total} mouse reports "
                  f"(+{total - self.mouse_printed[who]})")
        self.mouse_line_at[who], self.mouse_printed[who] = stamp, total

    def summary(self) -> list[str]:
        def times(values: list[float]) -> str:
            if not values:
                return "none"
            slow = [f"{value:.0f}" for value in values if value > SLOW_SWITCH_MS]
            text = (f"{len(values)}; median {statistics.median(values):.0f} ms, "
                    f"slowest {max(values):.0f} ms")
            return text + (f"; over {SLOW_SWITCH_MS:.0f} ms: {', '.join(slow)}" if slow else "")

        keys = self.keys
        lines = [
            "Summary",
            f"  switches to the shell:  {times(self.to_shell_ms)}",
            f"  switches to Textual:    {times(self.to_textual_ms)}",
            f"  keys at the shell:      {keys['console']} read from the console, "
            f"{keys['forwarded']} from the host's report",
            f"  keys at Textual:        {keys['ui']} typed there, "
            f"{keys['returned']} given back by the shell",
            f"  late keys the host kept for the shell: {keys['late']} read by Textual, "
            f"{keys['drained']} from the console's buffer, {keys['held']} held Escape",
            f"  must be 0:  dropped by the shell {self.dropped};  late after the report "
            f"{self.stragglers};  wait timed out {self.marker_timeouts};  "
            f"Textual's field or focus changed after Ctrl+B {len(self.hidden_changes)};  "
            f"Ctrl+C as a signal {self.signals['shell']} (shell) {self.signals['host']} (host)",
        ]
        lines += [f"      {text}" for text in self.hidden_changes]
        shell_mouse = int(self.shell_stats.get("mouse") or 0)
        host_mouse = int(self.host_stats.get("mouse") or 0)
        lines.append(f"  mouse reports:          the shell {shell_mouse}, Textual {host_mouse};  "
                     f"resizes: the shell {self.shell_stats.get('resize', 0)}, "
                     f"Textual {self.host_stats.get('resizes', 0)}")
        if self.start_modes is None:
            lines.append("  console modes:          no start record from the shell")
        elif self.end_modes is None:
            lines.append(f"  console modes:          start {mode_text(self.start_modes)}; the shell "
                         "wrote no exit record (it was ended, or is still running)")
        else:
            same = "the same" if self.end_modes == self.start_modes else "DIFFERENT"
            lines.append(f"  console modes (shell):  start {mode_text(self.start_modes)}; "
                         f"at its exit {mode_text(self.end_modes)}: {same}")
        if self.wrapper_start and self.wrapper_end:
            before, after = self.wrapper_start.get("modes"), self.wrapper_end.get("modes")
            same = "the same" if before == after else "DIFFERENT"
            lines.append(f"  console modes (window): before {mode_text(before)}; "
                         f"after {mode_text(after)}: {same}")
            signals = self.wrapper_end.get("ctrl_c_signals", 0)
            if signals:
                lines.append(f"  Ctrl+C arrived as a signal {signals} time(s) at this helper: "
                             + ("sent on purpose" if self.signalled else
                                "the shell sent it to the host, and every program in the "
                                "window gets it" if self.end_signals or self.start_stops else
                                "the console was in its start mode when it was typed"))
            left = self.wrapper_end.get("left_running") or []
            lines.append("  still running after the shell ended: "
                         + (", ".join(left) if left else "nothing"))
        if self.shell_lost:
            stopped = self.host_stopped
            first = self.terminal_first
            lines.append("  the shell was lost:     the host noticed ("
                         f"{self.shell_lost.get('how')})"
                         + (f", put the terminal back {first.get('ms')} ms later"
                            if first and first.get("restored") else "")
                         + " and "
                         + (f"stopped {stopped.get('stop_ms')} ms after noticing; terminal put "
                            f"back: {'yes' if stopped.get('terminal_restored') else 'NO'}"
                            if stopped else "DID NOT LOG ITS STOP"))
        elif self.lost_at_start:
            first = self.terminal_first
            lines.append("  the shell was lost while the host started: the host noticed"
                         + (f", put the terminal back {first.get('ms')} ms later"
                            if first and first.get("restored") else ", DID NOT put the terminal back")
                         + " and ended its start")
        elif self.killed and self.killed.get("target") == "shell":
            lines.append("  the shell was lost:     THE HOST DID NOT NOTICE")
        if self.signalled:
            gone = self.signalled.get("gone_ms") or {}
            lines.append("  a Ctrl+C signal was sent on purpose "
                         f"({self.signalled.get('sent') or self.signalled.get('times')}): "
                         + ", ".join(f"{role} gone {ms:.0f} ms later" if ms is not None
                                     else f"{role} STILL RUNNING" for role, ms in gone.items()))
        if self.shell_first:
            asked = self.term_asked
            lines.append("  the shell was first:    "
                         + (self._answer_text(asked) if asked else "it did not ask the terminal")
                         + (f"; the host reported after {self.attached.get('after_ms', 0) / 1000.0:.1f} s"
                            if self.attached else "; the host never reported"))
            if self.start_stops:
                lines.append(f"  the start was stopped:  asked {len(self.start_stops)} time(s); "
                             f"the host's exit code was {self.host_code}")
            if self.last_lines:
                lines.append("  the shell showed the host's last "
                             f"{self.last_lines.get('lines_shown')} log lines (the host ended "
                             + ("while it was starting)" if self.last_lines.get("at_start")
                                else "by itself)"))
        if self.ui_crash:
            screen, shown = self.crash_screen, self.crash_shown
            lines.append(f"  the host's UI crashed:  {self.ui_crash.get('error')}")
            lines.append("    the shell "
                         + (("took the terminal and showed it" if screen.get("took_terminal")
                             else "showed it on its own screen") if screen
                            else "did NOT show it while the host shut down")
                         + (f"; afterwards it printed the error and {shown.get('lines_shown')} "
                            "log lines" if shown else "; afterwards it printed NOTHING")
                         + f"; exit codes {self.shell_code} (shell), {self.host_code} (host)"
                         + (f"; Ctrl+C on that screen {self.end_signals} time(s)"
                            if self.end_signals else ""))
        if self.ended_at_boot.startswith("ctrl_c"):
            lines.append("  Ctrl+C before the first screen ended the run, as it should; the "
                         "shell put the terminal back")
        elif self.ended_at_boot:
            lines.append(f"  the shell ended the run before the host's first report "
                         f"({self.ended_at_boot}); it put the terminal back")
        elif self.host_code not in (None, 0):
            lines.append(f"  the host ended with exit code {self.host_code} while the shell's "
                         f"state was {self.restored_from}; the shell put the terminal back")
        for text in self.trouble:
            lines.append(f"  TROUBLE: {text}")
        return lines


# -- commands -----------------------------------------------------------------

def run_tree(run: Path) -> dict[str, int]:
    """The run's processes that are alive now: host, launcher and shell, by the logs."""
    host = None
    for record in Tail(run / "child.jsonl", "host").read():
        if record.get("kind") == "start":
            host = record.get("pid")
    if not isinstance(host, int):
        return {}
    table = processes()
    if host not in table or not table[host][1].lower().startswith("python"):
        return {}
    started = None
    for record in Tail(run / "shell.jsonl", "shell").read():
        if record.get("kind") == "start":
            started = record.get("t")
    born = created_ns(host)
    if started is None or born is None or not started - 5e9 < born < started + 300e9:
        return {}  # another process has this number now
    tree = {"host": host}
    pid = host
    for _ in range(3):
        parent = table.get(pid, (0, ""))[0]
        name = table.get(parent, (0, ""))[1].lower()
        if name == "shell-rs.exe":
            tree["shell"] = parent
            break
        if name.startswith("python") and pid == host:
            tree["launcher"] = parent  # the virtual environment's python.exe starts the real one
        pid = parent
    return tree


def cmd_run(args: argparse.Namespace) -> int:
    run = run_dir(args.name)
    if run.exists() and any(run.iterdir()):
        print(f"{run} already has files. Use a new name for each run.")
        return 2
    shell_exe = Path(args.shell_exe) if args.shell_exe else SHELL_EXE
    if not shell_exe.exists():
        print(f"{shell_exe} is missing. Build it first:\n  cargo build --release --manifest-path "
              f"{SPIKE / 'shell-rs' / 'Cargo.toml'}")
        return 2
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(HANDOFF_KEYLOG="1", HANDOFF_CHILD_LOG=str(run / "child.jsonl"), PYTHONUTF8="1")
    if args.late:
        env["HANDOFF_LATE"] = args.late
    if args.shell_first:
        env["HANDOFF_SHELL_FIRST"] = "1"
    for item in args.env or []:
        key, _, value = item.partition("=")
        env[key] = value
    argv = [str(shell_exe), str(run / "shell.jsonl"), "--", sys.executable, "-u",
            str(SPIKE / CHILDREN[args.child])]
    before = console_modes()
    settings = {key: value for key, value in env.items()
                if key.startswith("HANDOFF_") and key not in ("HANDOFF_TOKEN", "HANDOFF_CHILD_LOG")}
    note(run, kind="wrapper_start", modes=before, child=args.child, settings=settings)
    print(f"run {args.name}: console modes before: {mode_text(before)}")
    print("l = Textual, Ctrl+B = back to the shell, q (in the shell) = quit")
    signals: list[int] = []
    signal.signal(signal.SIGINT, lambda *_: signals.append(time.time_ns()))
    if os.environ.get("HAND_CHECK_KEEP_CTRL_C_IGNORED") != "1":
        # A parent can tell every program on its console to ignore Ctrl+C, and
        # test harnesses do. A window started by hand has not; behave like it.
        KERNEL32.SetConsoleCtrlHandler(None, False)
    process = subprocess.Popen(argv, env=env)
    tree: dict[str, int] = {}
    while process.poll() is None:
        if "shell" not in tree:
            tree = run_tree(run) or tree
        time.sleep(0.05)
    # The host may outlive the shell for a moment (it puts the terminal back).
    deadline = time.monotonic() + 8.0
    left: list[str] = []
    while time.monotonic() < deadline:
        table = processes()
        left = [f"{role} pid {pid}" for role, pid in tree.items()
                if role != "shell" and pid in table and table[pid][1].lower().startswith("python")]
        if not left:
            break
        time.sleep(0.1)
    after = console_modes()
    note(run, kind="wrapper_end", shell_code=process.returncode, modes=after,
         ctrl_c_signals=len(signals), left_running=left)
    print()
    print(f"run {args.name}: the shell ended with code {process.returncode}")
    print(f"console modes after:  {mode_text(after)}  "
          f"({'the same as before' if after == before else 'DIFFERENT from before'})")
    story = Story(out=lambda _line: None)
    for tail in tails(run):
        story.feed(tail.read())
    print("\n".join(story.summary()))
    return 0


def cmd_follow(args: argparse.Namespace) -> int:
    run = run_dir(args.name)
    story = Story()
    sources = tails(run)
    print(f"following {run}  (Ctrl+C stops)")
    try:
        while True:
            batch: list[dict] = []
            for tail in sources:
                batch.extend(tail.read())
            story.feed(batch)
            if story.wrapper_end is not None and not args.keep:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print("\n".join(story.summary()))
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    run = run_dir(args.name)
    if not run.exists():
        print(f"{run} does not exist")
        return 2
    story = Story(out=(lambda _line: None) if args.short else print)
    batch: list[dict] = []
    for tail in tails(run):
        batch.extend(tail.read())
    story.feed(batch)
    print("\n".join(story.summary()))
    return 0


def cmd_modes(_args: argparse.Namespace) -> int:
    mode_in, mode_out = console_modes()
    print(f"console modes: {mode_text([mode_in, mode_out])}")
    print(f"  in:  {flag_names(mode_in, IN_FLAGS)}")
    print(f"  out: {flag_names(mode_out, OUT_FLAGS)}")
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    run = run_dir(args.name)
    tree = run_tree(run)
    if args.target not in tree:
        print(f"no running {args.target} found for run {args.name}: {tree or 'the run is not up'}")
        return 2
    pid = tree[args.target]
    print(f"run {args.name}: " + ", ".join(f"{role} pid {number}" for role, number in tree.items()))
    delay_ms = 0.0 if args.when == "now" else args.delay_ms
    shell_log = Tail(run / "shell.jsonl", "shell", from_end=True)
    done_kind = "took_terminal" if args.when == "to-shell" else "handoff_to_legacy"
    seen = None  # when this helper saw the switch begin
    finished = False
    if args.when != "now":
        if delay_ms is None:
            delay_ms = 40.0 if args.when == "to-shell" else 2.0
        host_log = Tail(run / "child.jsonl", "host", from_end=True)
        what = "press Ctrl+B in Textual" if args.when == "to-shell" else "press l in the shell"
        print(f"armed: {what}; {args.target} pid {pid} is ended {delay_ms:g} ms into that switch "
              "(Ctrl+C here cancels)")
        try:
            while seen is None:
                if args.when == "to-shell":
                    begun = any((record.get("kind"), record.get("where"), record.get("key"))
                                == ("key", "ui", "ctrl+b") for record in host_log.read())
                else:
                    begun = any((record.get("kind"), record.get("reason"))
                                == ("released_terminal", "to_legacy")
                                for record in shell_log.read())
                if begun:
                    seen = time.perf_counter()
                else:
                    time.sleep(0.001)
        except KeyboardInterrupt:
            print("cancelled; nothing was ended")
            return 1
        while time.perf_counter() < seen + delay_ms / 1000.0:
            time.sleep(0.0005)
        # Had the switch already been logged as finished? Read just before the end.
        finished = any(record.get("kind") == done_kind for record in shell_log.read())
    watched = {role: watch_handle(number) for role, number in tree.items() if number != pid}
    ended = terminate(pid)
    t_ended = time.perf_counter()
    if not ended:
        print(f"could not end pid {pid} (already gone?)")
        return 1
    # How long each other process of the run lived on (the host's own bound
    # for stopping after the shell's end is 5 s).
    others_gone_ms: dict[str, float | None] = {}
    for role, handle in watched.items():
        left = max(0.0, 8.0 - (time.perf_counter() - t_ended))
        gone = ended_within(handle, left)
        others_gone_ms[role] = round((time.perf_counter() - t_ended) * 1000.0, 1) if gone else None
        if handle is not None:
            KERNEL32.CloseHandle(wintypes.HANDLE(handle))
    detail = "at once"
    if seen is not None:
        detail = f"{(t_ended - seen) * 1000.0:.1f} ms after this helper saw the switch begin"
        detail += ("; THE SWITCH HAD ALREADY FINISHED, so this was not mid-switch"
                   if finished else "; the switch had not finished")
    note(run, kind="killed", target=args.target, pid=pid, when=args.when, detail=detail,
         mid_switch=None if seen is None else not finished, others_gone_ms=others_gone_ms)
    print(f"ended {args.target} pid {pid} {detail}")
    for role, gone_ms in others_gone_ms.items():
        print(f"  {role} pid {tree[role]}: "
              + (f"gone {gone_ms:.0f} ms later" if gone_ms is not None
                 else "STILL RUNNING 8 s later"))
    print("Now look at the first window and answer the questions under 'After a kill'.")
    return 0


def cmd_signal(args: argparse.Namespace) -> int:
    run = run_dir(args.name)
    tree = run_tree(run)
    if "shell" not in tree:
        print(f"no running shell found for run {args.name}: {tree or 'the run is not up'}")
        return 2
    print(f"run {args.name}: " + ", ".join(f"{role} pid {number}" for role, number in tree.items()))
    note(run, kind="signal_sending", times=args.times)
    result = signal_and_watch(tree["shell"], tree, args.times, args.gap_ms, args.wait_s)
    if result.get("error"):
        print(f"could not send the signal: {result['error']}")
        return 1
    note(run, kind="signalled", **result)
    print(f"sent Ctrl+C as a signal to the run's window, {result['sent']} time(s)")
    for role, gone_ms in result["gone_ms"].items():
        print(f"  {role} pid {tree[role]}: "
              + (f"gone {gone_ms:.0f} ms after the first signal" if gone_ms is not None
                 else f"STILL RUNNING {args.wait_s:g} s later"))
    print("Now look at the first window: the prompt must be back and the terminal usable.")
    return 0


def main() -> int:
    if sys.platform != "win32":
        print("hand_check.py is for Windows: it reads the Windows console.")
        return 2
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="start the shell and the Textual child in this window")
    run.add_argument("name", help="a new name for this run, such as wt-1")
    run.add_argument("--child", default="late", choices=sorted(CHILDREN))
    run.add_argument("--late", default=None, choices=["forward", "drop", "deliver"])
    run.add_argument("--env", action="append", help="NAME=value for both programs")
    run.add_argument("--shell-exe", default=None)
    run.add_argument("--shell-first", action="store_true",
                     help="ADR-385 Q8: the shell draws first, and the host leaves the "
                          "terminal alone until its first show")
    run.set_defaults(call=cmd_run)
    follow = commands.add_parser("follow", help="print what each side reads, live")
    follow.add_argument("name")
    follow.add_argument("--keep", action="store_true", help="do not stop when the run ends")
    follow.set_defaults(call=cmd_follow)
    summary = commands.add_parser("summary", help="the same, after the run")
    summary.add_argument("name")
    summary.add_argument("--short", action="store_true", help="only the totals")
    summary.set_defaults(call=cmd_summary)
    kill = commands.add_parser("kill", help="end one process of a run")
    kill.add_argument("name")
    kill.add_argument("--target", required=True, choices=["host", "shell", "launcher"])
    kill.add_argument("--when", required=True, choices=["now", "to-shell", "to-textual"])
    kill.add_argument("--delay-ms", type=float, default=None,
                      help="how far into the switch (default 40 toward the shell, 2 toward Textual)")
    kill.set_defaults(call=cmd_kill)
    sig = commands.add_parser("signal", help="send the run's window a Ctrl+C signal")
    sig.add_argument("name")
    sig.add_argument("--times", type=int, default=1, help="2 = a second signal after --gap-ms")
    sig.add_argument("--gap-ms", type=float, default=300.0)
    sig.add_argument("--wait-s", type=float, default=8.0,
                     help="how long to wait for the run's programs to end")
    sig.set_defaults(call=cmd_signal)
    modes = commands.add_parser("modes", help="the console modes of this window")
    modes.set_defaults(call=cmd_modes)
    args = parser.parse_args()
    return args.call(args)


if __name__ == "__main__":
    raise SystemExit(main())
