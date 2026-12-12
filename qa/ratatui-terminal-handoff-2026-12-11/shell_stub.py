"""Stand-in for the ratatui shell in the terminal-handoff spike (Windows).

It does what a ratatui + crossterm shell does on Windows, with the same
console calls: raw input mode through SetConsoleMode, input through
ReadConsoleInputW records, output as VT sequences on the alternate screen.
It spawns the legacy child on the SAME console and trades the terminal with
it over a loopback control channel.

Usage: python shell_stub.py <shell_log> -- <child command...>

Keys while the shell owns the terminal:
    l  hand the terminal to the legacy UI
    q  quit (asks the child to exit first)
    anything else is counted

Late keys: the legacy UI reports, with "hidden", the keys it read after the
user asked for the shell. They are handled here, in order, before anything is
read from the console. If one of them is ``l``, the rest go back to the legacy
UI with "show". HANDOFF_KEYLOG=1 logs every key handled and where it came from.
"""

from __future__ import annotations

import ctypes
import json
import os
import secrets
import select
import socket
import subprocess
import sys
import time
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetStdHandle.restype = wintypes.HANDLE
k32.GetStdHandle.argtypes = [wintypes.DWORD]
k32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
k32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
k32.GetNumberOfConsoleInputEvents.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]

STD_INPUT_HANDLE = wintypes.DWORD(-10 & 0xFFFFFFFF)
STD_OUTPUT_HANDLE = wintypes.DWORD(-11 & 0xFFFFFFFF)

ENABLE_PROCESSED_INPUT = 0x0001
ENABLE_LINE_INPUT = 0x0002
ENABLE_ECHO_INPUT = 0x0004
ENABLE_WINDOW_INPUT = 0x0008
ENABLE_MOUSE_INPUT = 0x0010
ENABLE_EXTENDED_FLAGS = 0x0080
ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200
ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004

KEY_EVENT = 0x0001
MOUSE_EVENT = 0x0002
VK_NAMES = {0x0D: "enter", 0x09: "tab", 0x1B: "escape", 0x08: "backspace", 0x2E: "delete",
            0x26: "up", 0x28: "down", 0x25: "left", 0x27: "right", 0x24: "home", 0x23: "end"}
WINDOW_BUFFER_SIZE_EVENT = 0x0004


class COORD(ctypes.Structure):
    _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]


class KEY_EVENT_RECORD(ctypes.Structure):
    _fields_ = [
        ("bKeyDown", wintypes.BOOL),
        ("wRepeatCount", wintypes.WORD),
        ("wVirtualKeyCode", wintypes.WORD),
        ("wVirtualScanCode", wintypes.WORD),
        ("uChar", wintypes.WCHAR),
        ("dwControlKeyState", wintypes.DWORD),
    ]


class MOUSE_EVENT_RECORD(ctypes.Structure):
    _fields_ = [
        ("dwMousePosition", COORD),
        ("dwButtonState", wintypes.DWORD),
        ("dwControlKeyState", wintypes.DWORD),
        ("dwEventFlags", wintypes.DWORD),
    ]


class WINDOW_BUFFER_SIZE_RECORD(ctypes.Structure):
    _fields_ = [("dwSize", COORD)]


class _EVENT(ctypes.Union):
    _fields_ = [
        ("KeyEvent", KEY_EVENT_RECORD),
        ("MouseEvent", MOUSE_EVENT_RECORD),
        ("WindowBufferSizeEvent", WINDOW_BUFFER_SIZE_RECORD),
    ]


class INPUT_RECORD(ctypes.Structure):
    _fields_ = [("EventType", wintypes.WORD), ("Event", _EVENT)]


class SMALL_RECT(ctypes.Structure):
    _fields_ = [("Left", wintypes.SHORT), ("Top", wintypes.SHORT),
                ("Right", wintypes.SHORT), ("Bottom", wintypes.SHORT)]


class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):
    _fields_ = [("dwSize", COORD), ("dwCursorPosition", COORD), ("wAttributes", wintypes.WORD),
                ("srWindow", SMALL_RECT), ("dwMaximumWindowSize", COORD)]


class Shell:
    def __init__(self, log_path: str, child_cmd: list[str]) -> None:
        self.log_path = log_path
        self.child_cmd = child_cmd
        self.hin = k32.GetStdHandle(STD_INPUT_HANDLE)
        self.hout = k32.GetStdHandle(STD_OUTPUT_HANDLE)
        self.orig_in, self.orig_out = self.modes()
        self.raw_in = (
            (self.orig_in & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT
                              | ENABLE_VIRTUAL_TERMINAL_INPUT))
            | ENABLE_WINDOW_INPUT | ENABLE_MOUSE_INPUT | ENABLE_EXTENDED_FLAGS
        )
        self.raw_out = self.orig_out | ENABLE_VIRTUAL_TERMINAL_PROCESSING
        self.state = "BOOT"
        self.owns_terminal = False
        self.keys = 0
        self.keys_by_state: dict[str, int] = {}
        self.mouse_events = 0
        self.resize_events = 0
        self.other_events = 0
        self.last_tick: dict[str, object] = {}
        self.last_tick_at = time.monotonic()
        self.max_tick_gap_ms = 0.0
        self.frames = 0
        self.t_show_sent = 0
        self.cycles = 0
        self.frozen_logged = False
        self.key_log = os.environ.get("HANDOFF_KEYLOG") == "1"
        self.late_keys: list[dict[str, object]] = []
        self.forwarded = 0
        self.returned = 0
        self.stragglers = 0

    # -- plumbing
    def log(self, **record: object) -> None:
        record["t"] = time.time_ns()
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def modes(self) -> tuple[int, int]:
        mode_in = wintypes.DWORD()
        mode_out = wintypes.DWORD()
        k32.GetConsoleMode(self.hin, ctypes.byref(mode_in))
        k32.GetConsoleMode(self.hout, ctypes.byref(mode_out))
        return mode_in.value, mode_out.value

    def size(self) -> tuple[int, int]:
        info = CONSOLE_SCREEN_BUFFER_INFO()
        k32.GetConsoleScreenBufferInfo(self.hout, ctypes.byref(info))
        return (info.srWindow.Right - info.srWindow.Left + 1,
                info.srWindow.Bottom - info.srWindow.Top + 1)

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    # -- terminal ownership (what ratatui::init / ratatui::restore do)
    def take_terminal(self, reason: str) -> None:
        seen_in, seen_out = self.modes()
        k32.SetConsoleMode(self.hin, self.raw_in)
        k32.SetConsoleMode(self.hout, self.raw_out)
        self.write("\x1b[?1049h\x1b[?25l")
        self.owns_terminal = True
        self.state = "SHELL"
        self.draw()
        self.log(kind="took_terminal", reason=reason, seen_in=seen_in, seen_out=seen_out,
                 size=list(self.size()), cycles=self.cycles)

    def release_terminal(self, reason: str) -> None:
        self.write("\x1b[?25h\x1b[?1049l")
        k32.SetConsoleMode(self.hin, self.orig_in)
        k32.SetConsoleMode(self.hout, self.orig_out)
        self.owns_terminal = False
        self.log(kind="released_terminal", reason=reason)

    def draw(self) -> None:
        width, height = self.size()
        tick = self.last_tick
        lines = [
            f"SHELL-STUB frame={self.frames} state={self.state} size={width}x{height}",
            f"child tick n={tick.get('n')} suspended={tick.get('suspended')} "
            f"writer_queue={tick.get('writer_queue')} dropped={tick.get('dropped_writes')}",
            f"shell keys={self.keys} forwarded={self.forwarded} mouse={self.mouse_events} "
            f"resize={self.resize_events} "
            f"cycles={self.cycles}",
            "keys: l = legacy UI, q = quit",
        ]
        out = ["\x1b[H\x1b[2J"]
        for row, line in enumerate(lines, start=1):
            out.append(f"\x1b[{row};1H{line[: max(1, width - 1)]}")
        self.write("".join(out))
        self.frames += 1

    def read_console(self) -> list[tuple[str, str]]:
        """Drain pending console input records; return (character, name) per key."""
        chars: list[tuple[str, str]] = []
        pending = wintypes.DWORD()
        k32.GetNumberOfConsoleInputEvents(self.hin, ctypes.byref(pending))
        if not pending.value:
            return chars
        records = (INPUT_RECORD * pending.value)()
        read = wintypes.DWORD()
        k32.ReadConsoleInputW(self.hin, records, pending.value, ctypes.byref(read))
        for record in records[: read.value]:
            if record.EventType == KEY_EVENT:
                key = record.Event.KeyEvent
                if key.bKeyDown:
                    if key.uChar in ("", "\x00") and key.wVirtualKeyCode not in VK_NAMES:
                        continue  # a modifier on its own: nothing was typed
                    self.keys += 1
                    self.keys_by_state[self.state] = self.keys_by_state.get(self.state, 0) + 1
                    chars.append((key.uChar, self.console_name(key)))
            elif record.EventType == MOUSE_EVENT:
                self.mouse_events += 1
            elif record.EventType == WINDOW_BUFFER_SIZE_EVENT:
                self.resize_events += 1
            else:
                self.other_events += 1
        return chars

    @staticmethod
    def console_name(key: KEY_EVENT_RECORD) -> str:
        """One name for a console key, the same one Textual uses."""
        char = key.uChar
        if char and char.isprintable():
            return char
        if key.wVirtualKeyCode in VK_NAMES:
            return VK_NAMES[key.wVirtualKeyCode]
        if char and 1 <= ord(char) <= 26:
            return "ctrl+" + chr(ord(char) + 96)
        return f"vk{key.wVirtualKeyCode}"

    def take_late_key(self, entry: dict[str, object]) -> str:
        """Count a key the legacy UI read late; return the character the shell acts on."""
        char = entry.get("char")
        name = char if isinstance(char, str) and len(char) == 1 and char.isprintable() \
            else str(entry.get("key"))
        self.keys += 1
        self.forwarded += 1
        self.keys_by_state[self.state] = self.keys_by_state.get(self.state, 0) + 1
        if self.key_log:
            self.log(kind="key", src="forwarded", key=name)
        return name

    # -- main
    def run(self) -> int:
        server = socket.create_server(("127.0.0.1", 0))
        port = server.getsockname()[1]
        token = secrets.token_hex(16)
        env = dict(os.environ, HANDOFF_ADDR=f"127.0.0.1:{port}", HANDOFF_TOKEN=token)
        self.log(kind="start", orig_in=self.orig_in, orig_out=self.orig_out,
                 raw_in=self.raw_in, raw_out=self.raw_out, size=list(self.size()))
        t_spawn = time.time_ns()
        child = subprocess.Popen(self.child_cmd, env=env)
        server.settimeout(120)
        conn, _ = server.accept()
        conn.setblocking(False)
        buffer = b""
        hello_ok = False
        last_stats = 0.0
        last_frame = 0.0
        quitting_at = 0.0
        exit_code = 0

        while True:
            readable, _, _ = select.select([conn], [], [], 0.01)
            if readable:
                try:
                    data = conn.recv(65536)
                except (BlockingIOError, ConnectionError):
                    data = b"" if child.poll() is not None else None
                if data == b"":
                    self.log(kind="channel_closed", state=self.state)
                    break
                if data:
                    buffer += data
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                message = json.loads(line)
                event = message.get("event")
                if event == "hello":
                    hello_ok = message.get("token") == token
                    self.log(kind="hello", ok=hello_ok, boot_ms=(time.time_ns() - t_spawn) / 1e6,
                             **{k: v for k, v in message.items() if k != "token"})
                    if not hello_ok:
                        child.kill()
                        return 3
                elif event == "tick":
                    now = time.monotonic()
                    gap = (now - self.last_tick_at) * 1000.0
                    if self.last_tick:
                        self.max_tick_gap_ms = max(self.max_tick_gap_ms, gap)
                    self.last_tick_at = now
                    self.last_tick = message
                    self.frozen_logged = False
                elif event == "hidden":
                    t_seen = time.time_ns()
                    self.take_terminal(str(message.get("reason")))
                    t_frame = time.time_ns()
                    late = message.get("late_keys") or []
                    self.late_keys.extend(late)
                    self.log(kind="handoff_to_shell", reason=message.get("reason"),
                             child_suspend_ms=(message["t"] - message["t_req"]) / 1e6,
                             total_ms=(t_frame - message["t_req"]) / 1e6,
                             channel_ms=(t_seen - message["t"]) / 1e6, late_keys=len(late),
                             late_wait_ms=message.get("late_wait_ms"),
                             late_timed_out=message.get("late_timed_out"))
                elif event == "late_keys":
                    # After "hidden": not expected. Handled, and counted.
                    late = message.get("keys") or []
                    self.stragglers += len(late)
                    self.late_keys.extend(late)
                    self.log(kind="late_keys_after_hidden", state=self.state, count=len(late))
                elif event == "shown":
                    self.cycles += 1
                    self.log(kind="handoff_to_legacy",
                             total_ms=(message["t"] - self.t_show_sent) / 1e6,
                             child_resume_ms=(message["t"] - message["t_resume"]) / 1e6,
                             size=message.get("size"), cycle=self.cycles)
                elif event == "report":
                    self.log(kind="child_report", **message)

            now = time.monotonic()
            if self.last_tick and now - self.last_tick_at > 2.0 and not self.frozen_logged:
                self.frozen_logged = True
                self.log(kind="child_ticks_stopped", state=self.state,
                         silent_s=round(now - self.last_tick_at, 2), last=self.last_tick)

            if self.state == "SHELL" and not quitting_at:
                # Late keys first: they were typed before anything that is
                # still in the console's buffer.
                action = ""
                while self.late_keys and not action:
                    name = self.take_late_key(self.late_keys.pop(0))
                    action = name if name in ("l", "q") else ""
                unread: list[dict[str, object]] = []
                if not action:
                    batch = self.read_console()
                    for index, (char, name) in enumerate(batch):
                        if self.key_log:
                            self.log(kind="key", src="console", key=name)
                        if char in ("l", "q"):
                            action = char
                            # This stand-in reads every waiting record at once,
                            # so what came behind the `l` is given back too.
                            unread = [{"key": later_name,
                                       "char": later if later.isprintable() else None}
                                      for later, later_name in batch[index + 1:]]
                            break
                if action == "l":
                    self.state = "LEGACY"
                    self.release_terminal("to_legacy")
                    # Late keys typed after this `l` belong to the legacy UI.
                    rest, self.late_keys = self.late_keys + unread, []
                    self.returned += len(rest)
                    self.t_show_sent = time.time_ns()
                    conn.sendall((json.dumps({"cmd": "show", "keys": rest}) + "\n").encode())
                elif action == "q":
                    quitting_at = now
                    self.log(kind="quit_requested", state=self.state,
                             late_keys_discarded=len(self.late_keys))
                    self.late_keys = []
                    conn.sendall(b'{"cmd":"quit"}\n')
                if self.state == "SHELL" and now - last_frame > 0.1:
                    last_frame = now
                    self.draw()

            if now - last_stats > 0.25:
                last_stats = now
                self.log(kind="stats", state=self.state, keys=self.keys,
                         keys_by_state=self.keys_by_state, forwarded=self.forwarded,
                         returned=self.returned, unmapped=0, stragglers=self.stragglers,
                         mouse=self.mouse_events,
                         resize=self.resize_events, other=self.other_events,
                         max_tick_gap_ms=round(self.max_tick_gap_ms, 1),
                         child_n=self.last_tick.get("n"), cycles=self.cycles,
                         modes=list(self.modes()), size=list(self.size()))

            if child.poll() is not None:
                self.log(kind="child_exited", code=child.returncode, state=self.state)
                break
            if quitting_at and now - quitting_at > 15:
                self.log(kind="child_quit_timeout")
                child.kill()
                exit_code = 4
                break

        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            exit_code = 4
        self.log(kind="after_child_exit", code=child.returncode, modes=list(self.modes()),
                 owns_terminal=self.owns_terminal)
        if self.owns_terminal:
            self.release_terminal("exit")
        else:
            k32.SetConsoleMode(self.hin, self.orig_in)
            k32.SetConsoleMode(self.hout, self.orig_out)
        self.log(kind="exit", modes=list(self.modes()), code=exit_code)
        print("SHELL-STUB-EXITED")
        return exit_code


if __name__ == "__main__":
    separator = sys.argv.index("--")
    raise SystemExit(Shell(sys.argv[1], sys.argv[separator + 1:]).run())
