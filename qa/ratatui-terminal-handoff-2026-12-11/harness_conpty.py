"""Drive the handoff spike under a Windows pseudo-terminal (ConPTY) and measure it.

Run with an interpreter that has pywinpty and pyte:

    python harness_conpty.py --python <project python> --out <dir> --scenario main --guard driver

Scenarios:
    freeze   hold the child hidden and report whether its event loop keeps running
    main     long hidden hold, key routing, resize, N handoff cycles, type-ahead, quit from shell
    quitleg  hand over to the legacy UI and quit from there
    latekeys keys typed right after the return key: the shell must get every one, in
             the order typed, and none may reach the hidden legacy UI (child_late.py)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

import pyte
from winpty import PtyProcess

SPIKE = Path(__file__).resolve().parent
# Keys other than characters: what is written to the terminal, and the name
# both programs give the key.
NAMED_KEYS = [("\r", "enter"), ("\t", "tab"), ("\x1b[A", "up"), ("\x01", "ctrl+a"), ("z", "z")]
LETTERS = "abcdefghijkmnoprstuvwxyz"  # no l and no q: the shell acts on those


def load(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return records


def summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {"n": len(ordered), "median_ms": round(statistics.median(ordered), 1),
            "p95_ms": round(p95, 1), "max_ms": round(ordered[-1], 1),
            "min_ms": round(ordered[0], 1)}


class StepFailed(RuntimeError):
    pass


# What a program asks a terminal about images: Kitty graphics, the size of a
# cell in pixels, and the primary attributes (which say whether it has Sixel).
# The last one is the pseudo-terminal's own: where the cursor is. It asks that
# when a program reads the screen's state after writing something the
# pseudo-terminal passed on without knowing it (the Kitty question), and it
# holds all output for up to 0.5 s until the terminal has answered.
QUESTION = re.compile(r"\x1b_Gi=(\d+)[^\x1b]*\x1b\\|\x1b\[16t|\x1b\[0?c|\x1b\[6n")
# A Kitty graphics message: its control part, then (optionally) its payload.
KITTY_MESSAGE = re.compile(r"\x1b_G([^;\x1b]*)(?:;[^\x1b]*)?\x1b\\")
# The lines the ratatui shell draws while the host starts (shell first).
SHELL_LINES = ("SHELL-STUB ratatui frame=", "host starting for ", "host stopping for ",
               "shell keys=", "keys: q or Ctrl+C = stop the start",
               # ... and after a crash of the host's UI, while the host shuts down.
               "the application's UI crashed: ", "host shutting down for ",
               "keys: Ctrl+C = ask the host to end now",
               # ... and with the host attached.
               "child tick n=", "keys: l = legacy UI, q = quit")


def no_paths(line: str) -> str:
    return re.sub(r"[A-Za-z]:[\\/][^\s\"']*", "<path>", line)


# Stays for a while after the shell has ended, as a terminal's own shell does.
ROOT_WRAPPER = ("import subprocess, sys, time; code = subprocess.call(sys.argv[1:]); "
                "time.sleep(40); raise SystemExit(code)")
# The same, for runs in which a Ctrl+C signal must be able to arrive. The tool
# that starts this harness tells every program it starts to ignore Ctrl+C; a
# window started by hand has not. This undoes it for the programs below, and
# lives through the signal itself.
ROOT_WRAPPER_CTRL_C = (
    "import ctypes, signal, subprocess, sys, time; "
    "signal.signal(signal.SIGINT, lambda *_: None); "
    "ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False); "
    "code = subprocess.call(sys.argv[1:]); time.sleep(40); raise SystemExit(code)")


class Harness:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dir = Path(args.out) / args.label
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shell_log = self.dir / "shell.jsonl"
        self.child_log = self.dir / "child.jsonl"
        for path in (self.shell_log, self.child_log):
            if path.exists():
                path.unlink()
        self.rows, self.cols = 40, 120
        self.screen = pyte.Screen(self.cols, self.rows)
        self.stream = pyte.Stream(self.screen)
        self.lock = threading.Lock()
        self.legacy_text: list[int] = []
        self.shell_text: list[int] = []
        self.left_screen: list[int] = []  # when a program left the alternate screen
        self.ending_text: list[int] = []  # the shell's frame after a crash of the host's UI
        self.bytes_out = 0
        self.pending: list[str] = []
        self.feed_errors = 0
        self.proc: PtyProcess | None = None
        # ADR-385 rule 2 (Q8): the shell draws first, and the host leaves the
        # terminal alone until its first show.
        self.shell_first = bool(getattr(args, "shell_first", False))
        # Which terminal this harness plays when a program asks it something.
        # "none": a terminal that answers nothing, as in every earlier run.
        self.answers = getattr(args, "terminal_answers", None) or "none"
        self.questions: dict[str, list[int]] = {"kitty": [], "cell": [], "attrs": [],
                                                "cursor": []}
        self.answered = 0
        self._question_tail = ""
        # Kitty graphics messages that are not questions: picture data,
        # placements and deletions, each with the time it was written.
        self.image_writes: list[tuple[int, str]] = []
        self.entered_screen: list[int] = []  # when a program entered the alternate screen
        self._kitty_tail = ""
        # --raw-out: every chunk the programs wrote to the terminal, with its time.
        self.raw_log = (open(self.dir / "terminal-out.jsonl", "w", encoding="utf-8",  # noqa: SIM115
                             buffering=1)
                        if getattr(args, "raw_out", False) else None)
        self.child_pid: int | None = None
        self.results: dict[str, object] = {
            "label": args.label, "scenario": args.scenario, "guard": args.guard,
            "quit_mode": args.quit_mode, "child": args.child, "late": getattr(args, "late", None) or "forward",
        }

    # -- process
    def spawn(self) -> None:
        env = dict(os.environ)
        if env.get("TERM") == "dumb":
            env.pop("TERM")
        env.update(
            HANDOFF_GUARD=self.args.guard,
            HANDOFF_QUIT=self.args.quit_mode,
            HANDOFF_CHILD_LOG=str(self.child_log),
            HANDOFF_RESIZE_ON_RESUME="1" if self.args.resize_on_resume else "0",
            PYTHONUNBUFFERED="1",
            PYTHONUTF8="1",
        )
        if self.shell_first:
            env["HANDOFF_SHELL_FIRST"] = "1"
        if getattr(self.args, "late", None):
            env["HANDOFF_LATE"] = self.args.late
        if self.args.scenario in ("latekeys", "uicrash"):
            env["HANDOFF_KEYLOG"] = "1"
        for item in self.args.env or []:
            key, _, value = item.partition("=")
            env[key] = value
        child_cmd = [self.args.python, "-u", *self.args.child_args.split("|")]
        if self.args.shell_exe:
            argv = [self.args.shell_exe, str(self.shell_log), "--", *child_cmd]
        else:
            argv = [self.args.python, "-u", str(SPIKE / "shell_stub.py"), str(self.shell_log),
                    "--", *child_cmd]
        if getattr(self.args, "root_wrapper", False):
            # A waiting process in front of the shell, as a terminal's own
            # shell is in a window. Without it the shell is the
            # pseudo-terminal's first process, and ending it closes the
            # console under the host.
            wrapper = (ROOT_WRAPPER_CTRL_C if self.args.root_wrapper == "ctrl-c"
                       else ROOT_WRAPPER)
            argv = [self.args.python, "-u", "-c", wrapper, *argv]
        self.results["argv"] = argv
        self.t_spawn = time.time_ns()
        self.proc = PtyProcess.spawn(argv, dimensions=(self.rows, self.cols), env=env,
                                     cwd=self.args.cwd or str(SPIKE))
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc is not None
        while True:
            try:
                data = self.proc.read(65536)
            except EOFError:
                return
            except Exception:  # noqa: BLE001 - the pty closed under us
                return
            if not data:
                time.sleep(0.005)
                continue
            now = time.time_ns()
            if self.raw_log is not None:
                self.raw_log.write(json.dumps({"t": now, "data": data}) + "\n")
            with self.lock:
                self.bytes_out += len(data)
                if (self.args.real_marker or "TEXTUAL-LEGACY") in data:
                    self.legacy_text.append(now)
                if "SHELL-STUB" in data:
                    self.shell_text.append(now)
                if "\x1b[?1049l" in data:
                    self.left_screen.append(now)
                if "\x1b[?1049h" in data:
                    self.entered_screen.append(now)
                if "state=ENDING" in data:
                    self.ending_text.append(now)
                # Parsed lazily in screen_text(): parsing here would slow the
                # read loop and push back on the programs under test.
                self.pending.append(data)
            self._terminal_part(data, now)
            self._kitty_part(data, now)

    def _kitty_part(self, data: str, now: int) -> None:
        """Note the Kitty graphics messages that carry or place a picture."""
        text = self._kitty_tail + data
        end = 0
        for match in KITTY_MESSAGE.finditer(text):
            end = match.end()
            control = match.group(1)
            keys = dict(item.partition("=")[::2] for item in control.split(",") if item)
            action = keys.get("a", "t")
            if action == "q":
                continue  # a question about support, counted elsewhere
            kind = {"p": "placement", "d": "deletion"}.get(action, "data")
            with self.lock:
                self.image_writes.append((now, kind))
        start = text.find("\x1b_G", end)
        # An unfinished message is kept for the next chunk (a picture's part
        # is up to 4096 characters of payload).
        self._kitty_tail = text[start:][-16384:] if start >= 0 else text[-2:]

    def image_writes_between(self, start: int, end: int) -> dict:
        with self.lock:
            found = [kind for stamp, kind in self.image_writes if start <= stamp <= end]
        return {kind: found.count(kind) for kind in sorted(set(found))}

    def _terminal_part(self, data: str, now: int) -> None:
        """Count the questions programs ask the terminal, and answer them in
        the order asked, as the terminal named by --terminal-answers would.
        The pseudo-terminal asks for the attributes once itself, at its start,
        and keeps that answer to itself."""
        text = self._question_tail + data
        counted = len(self._question_tail)
        for match in QUESTION.finditer(text):
            if match.end() <= counted:
                continue  # seen with the chunk before
            asked = match.group(0)
            if asked.startswith("\x1b_G") and "a=q" not in asked:
                continue  # a picture's data, not a question
            if asked.startswith("\x1b_G"):
                kind = "kitty"
                reply = f"\x1b_Gi={match.group(1)};OK\x1b\\" if self.answers == "kitty" else ""
            elif asked.endswith("t"):
                kind, reply = "cell", "\x1b[6;20;10t"
            elif asked.endswith("n"):
                kind, reply = "cursor", ""
                if self.answers != "none":
                    self.screen_text()  # brings the screen up to this chunk
                    with self.lock:
                        reply = f"\x1b[{self.screen.cursor.y + 1};{self.screen.cursor.x + 1}R"
            else:
                kind = "attrs"
                reply = "\x1b[?62;4c" if self.answers == "sixel" else "\x1b[?62c"
            self.questions[kind].append(now)
            if self.answers != "none" and reply and self.proc is not None:
                self.proc.write(reply)
                self.answered += 1
        self._question_tail = text[-80:]

    def env_set(self, name: str) -> str | None:
        """A setting given to the two programs with --env."""
        for item in self.args.env or []:
            key, _, value = item.partition("=")
            if key == name:
                return value
        return None

    def foreign_lines(self) -> list[str]:
        """Lines on screen that the shell did not draw."""
        return [line.strip() for line in self.screen_text().splitlines()
                if line.strip() and not line.strip().startswith(SHELL_LINES)]

    def attached(self) -> list[dict]:
        """The host has reported, and the shell holds the terminal."""
        return self.shell("host_attached") if self.shell_first else self.shell("took_terminal")

    def watch_start(self, stop=None) -> dict:
        """Shell first: watch the terminal while the host starts.

        Samples the screen for lines the shell did not draw, types a key per
        sample (all of them must be read by the shell), and reads the console
        modes the shell saw four times a second (its stats records). Ends when
        the host has attached, or when ``stop`` says so.
        """
        first = self.wait(lambda: self.shell("took_terminal"), 30,
                          "the shell's first frame")[0]
        seen = self.wait(lambda: self.shell_text[:1], 10,
                         "the shell's first frame in the terminal output")[0]
        shell_modes = [first["set_in"], first["set_out"]]
        type_keys = bool(getattr(self.args, "start_keys", False))
        every = float(getattr(self.args, "sample_every", 0.25) or 0.25)
        cycle = ["x", "\x1b[A", "\r", "y", "\x1b[B", "\t"]
        samples, typed, typed_while_asked = 0, 0, 0
        foreign: dict[str, int] = {}
        deadline = time.monotonic() + self.args.boot_timeout
        while (not self.attached() and time.monotonic() < deadline
               and self.proc is not None and self.proc.isalive()
               and not self.shell("exit") and not (stop and stop())):
            samples += 1
            for line in self.foreign_lines():
                foreign.setdefault(no_paths(line)[:160], samples)
            if type_keys:
                asking = (self.env_set("HANDOFF_ASK_TERMINAL") != "0"
                          and not self.shell("term_asked"))
                # While the shell asks, a plain letter: an arrow is three
                # characters in the input mode a question needs. Each key is
                # written whole, as a terminal sends it.
                self.proc.write("x" if asking else cycle[typed % len(cycle)])
                typed += 1
            time.sleep(every)
        asked = (self.shell("term_asked") or [{}])[0]
        attach = (self.shell("host_attached") or [{}])[0]
        if type_keys and attach:
            typed_while_asked = int(asked.get("typed") or 0)
            try:
                self.wait(lambda: (self.shell_stats().get("keys") or 0) + typed_while_asked
                          >= typed, 5, "the shell to read every key typed during the start")
            except StepFailed:
                pass  # reported below as a count that does not add up
        stats = [r for r in self.shell("stats") if r.get("state") == "STARTING"]
        host = load(self.child_log)
        start_log = Path(str(self.shell_log) + ".host-start.log")
        start_lines = (start_log.read_text(encoding="utf-8", errors="replace").splitlines()
                       if start_log.exists() else [])
        facts = next((r for r in host if r.get("kind") == "host_start_facts"), {})
        told = next((r for r in host if r.get("kind") == "image_answer"), {})
        shell_keys = self.shell_stats().get("keys") if attach else None
        while_starting = ((self.shell_stats().get("keys_by_state") or {}).get("STARTING") or 0)
        return {
            # The shell's own clock, from the start of its main to its first frame.
            "first_frame_ms": round(float(first.get("first_frame_ms") or 0), 1),
            # This harness's clock: from starting the shell to the frame's text.
            "first_frame_seen_ms": round((seen - self.t_spawn) / 1e6, 1),
            "host_attached_ms": attach.get("after_ms") and round(attach["after_ms"], 1),
            "frames_before_attach": attach.get("frames"),
            "terminal_played": self.answers,
            "shell_asked": {k: asked.get(k) for k in
                            ("answered", "sixel", "tgp", "cell", "took_ms", "typed")} or None,
            "questions_on_the_wire": {k: len(v) for k, v in self.questions.items()},
            "keys_typed": typed, "keys_read_by_shell": shell_keys,
            # Read by the shell before the host attached (the rest, if any,
            # went to another reader of the same console).
            "keys_read_while_starting": while_starting,
            "attached_within_the_watch": bool(attach),
            "keys_read_while_asking": typed_while_asked,
            "all_keys_read": (typed == (shell_keys or 0) + typed_while_asked
                              if type_keys and attach else None),
            "screen_samples": samples, "lines_not_the_shells": len(foreign),
            "lines_not_the_shells_examples": list(foreign)[:8],
            "shell_modes": shell_modes, "mode_samples": len(stats),
            "mode_samples_not_the_shells": sorted({tuple(r["modes"]) for r in stats
                                                   if r["modes"] != shell_modes}),
            "mode_samples_by_input_mode": {
                str(mode): sum(1 for r in stats if r["modes"][0] == mode)
                for mode in sorted({r["modes"][0] for r in stats})},
            "modes_at_attach": attach.get("modes"),
            "host_driver_start_skipped": any(r.get("kind") == "driver_start_skipped"
                                             for r in host),
            "textual_started_before_attach": any(
                r.get("kind") == "driver_started" and r["t"] < (attach.get("t") or 0)
                for r in host),
            "host_saw_modes_at_mount": facts.get("console_modes"),
            "host_quiet": facts.get("quiet"), "image_class": facts.get("image_class"),
            "image_answer_told": {k: told.get(k) for k in
                                  ("told", "terminal_answered", "sixel", "tgp", "cell",
                                   "cell_from_terminal")} if told else None,
            "start_log_lines": len(start_lines),
        }

    def watch_hidden(self, seconds: float, type_keys: bool = True, stop=None) -> dict:
        """Shell first, the host attached and never shown: watch the terminal.

        The host may be laying out and rendering its screen now (see
        HANDOFF_FIRST_FRAME). Nothing of that may reach the terminal: every
        line on screen is the shell's, every key typed is read by the shell,
        and the console's modes stay the shell's. Ends after ``seconds``, or
        sooner when ``stop`` says so.
        """
        every = float(getattr(self.args, "sample_every", 0.25) or 0.25)
        cycle = ["x", "\x1b[A", "\r", "y", "\x1b[B", "\t"]
        start = time.time_ns()
        keys_before = self.shell_stats().get("keys") or 0
        wire_before = self.first_after(self.legacy_text, 0)
        samples, typed = 0, 0
        foreign: dict[str, int] = {}
        end = time.monotonic() + seconds
        while (time.monotonic() < end and self.proc is not None and self.proc.isalive()
               and not (stop and stop())):
            samples += 1
            for line in self.foreign_lines():
                foreign.setdefault(no_paths(line)[:160], samples)
            if type_keys:
                self.proc.write(cycle[typed % len(cycle)])
                typed += 1
            # In short steps, so that a stop is seen soon after it holds.
            step_end = time.monotonic() + every
            while time.monotonic() < step_end and not (stop and stop()):
                time.sleep(0.01)
        stopped = time.time_ns()
        read = 0
        if type_keys:
            try:
                self.wait(lambda: (self.shell_stats().get("keys") or 0) - keys_before >= typed,
                          5, "the shell to read every key typed while the host is hidden")
            except StepFailed:
                pass  # reported below as a count that does not add up
            read = (self.shell_stats().get("keys") or 0) - keys_before
        stats = [r for r in self.shell("stats")
                 if r.get("state") == "SHELL" and start <= r["t"] <= stopped]
        took = self.shell("took_terminal")[0]
        shell_modes = [took["set_in"], took["set_out"]]
        host = load(self.child_log)
        return {
            "seconds": round((stopped - start) / 1e9, 2), "screen_samples": samples,
            # A library's own writes to the console's stream (Kitty pictures).
            "image_writes_on_the_wire": self.image_writes_between(0, stopped),
            "lines_not_the_shells": len(foreign),
            "lines_not_the_shells_examples": list(foreign)[:8],
            "keys_typed": typed, "keys_read_by_shell": read,
            "all_keys_read": typed == read if type_keys else None,
            "mode_samples": len(stats),
            "mode_samples_not_the_shells": sorted({tuple(r["modes"]) for r in stats
                                                   if r["modes"] != shell_modes}),
            # The application's own text in the terminal output so far: none.
            "application_text_on_the_wire": (wire_before is not None
                                             or self.first_after(self.legacy_text, 0) is not None),
            "textual_started": any(r.get("kind") == "driver_started" for r in host),
        }

    def screen_text(self) -> str:
        with self.lock:
            pending, self.pending = self.pending, []
            for data in pending:
                try:
                    self.stream.feed(data)
                except Exception:  # noqa: BLE001 - pyte does not know every sequence
                    self.feed_errors += 1
            return "\n".join(line.rstrip() for line in self.screen.display)

    def resize(self, rows: int, cols: int) -> None:
        assert self.proc is not None
        self.proc.setwinsize(rows, cols)
        with self.lock:
            self.screen.resize(rows, cols)
        self.rows, self.cols = rows, cols

    def type(self, text: str, pace: float = 0.003) -> None:
        assert self.proc is not None
        for char in text:
            self.proc.write(char)
            if pace:
                time.sleep(pace)

    def kill_tree(self) -> None:
        if self.proc is not None and self.proc.isalive():
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                           capture_output=True, check=False)

    # -- observations
    def shell(self, kind: str) -> list[dict]:
        return [record for record in load(self.shell_log) if record.get("kind") == kind]

    def shell_stats(self) -> dict:
        records = self.shell("stats")
        return records[-1] if records else {}

    def child_stats(self) -> dict:
        records = [r for r in load(self.child_log) if r.get("kind") == "stats"]
        return records[-1] if records else {}

    def child_keys(self) -> list[dict]:
        """The child's key log (HANDOFF_KEYLOG=1): each key and where it went."""
        return [r for r in load(self.child_log) if r.get("kind") == "key"]

    def child_stats_after(self, stamp: int, timeout: float = 5.0) -> dict:
        """The child's first report written after ``stamp`` (it reports every 5 ticks)."""
        def fresh() -> dict | None:
            stats = self.child_stats()
            return stats if stats.get("t", 0) > stamp else None
        return self.wait(fresh, timeout, "a fresh report from the child")

    def wait(self, predicate, timeout: float, what: str):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            if self.proc is not None and not self.proc.isalive() and not self.args.allow_exit:
                break
            time.sleep(0.02)
        tail_shell = load(self.shell_log)[-6:]
        tail_child = load(self.child_log)[-4:]
        raise StepFailed(
            f"timed out after {timeout}s waiting for {what}\n--- screen ---\n{self.screen_text()}\n"
            f"--- shell log tail ---\n{json.dumps(tail_shell)[:3000]}\n"
            f"--- child log tail ---\n{json.dumps(tail_child)[:3000]}"
        )

    def count_between(self, stamps: list[int], start: int, end: int) -> int:
        with self.lock:
            return sum(1 for stamp in stamps if start <= stamp <= end)

    def first_after(self, stamps: list[int], start: int) -> int | None:
        with self.lock:
            for stamp in stamps:
                if stamp >= start:
                    return stamp
        return None

    # -- steps shared by scenarios
    def boot(self) -> None:
        self.spawn()
        if self.shell_first:
            self.results["start"] = self.watch_start()
        took = self.wait(self.attached, self.args.boot_timeout,
                         "the host's first report, with the shell holding the terminal")
        self.results["boot_to_shell_ms"] = round((took[0]["t"] - self.t_spawn) / 1e6, 1)
        took = self.shell("took_terminal")
        hello = self.shell("hello")
        self.results["hello"] = {k: hello[0].get(k) for k in
                                 ("boot_ms", "guard", "quit_mode", "textual", "driver", "app",
                                  "pid")}
        self.child_pid = hello[0].get("pid")
        start = self.shell("start")[0]
        self.results["shell"] = start.get("shell", "python-stub")
        # between_in: the input mode the ratatui shell leaves between the two
        # programs (processed input off, so Ctrl+C stays a key). The stand-in
        # shell puts the start mode back there and logs none.
        self.results["console_modes"] = {"orig_in": start["orig_in"], "orig_out": start["orig_out"],
                                         "between_in": start.get("between_in"),
                                         "raw_in": start.get("raw_in") or took[0].get("set_in"),
                                         "raw_out": start.get("raw_out") or took[0].get("set_out")}
        self.wait(lambda: "SHELL-STUB" in self.screen_text(), 10, "the shell frame on screen")

    def to_legacy(self) -> dict:
        before = len(self.shell("handoff_to_legacy"))
        sent = time.time_ns()
        self.type("l", pace=0)
        record = self.wait(lambda: len(self.shell("handoff_to_legacy")) > before
                           and self.shell("handoff_to_legacy")[before],
                           self.args.step_timeout, "the legacy UI to report shown")
        seen = self.wait(lambda: self.first_after(self.legacy_text, sent), 10,
                         "legacy text in the terminal output")
        return {"sent": sent, "internal_ms": record["total_ms"],
                "resume_ms": record["child_resume_ms"], "observed_ms": (seen - sent) / 1e6,
                "size": record.get("size"), "t_shown": record["t"]}

    def to_shell(self) -> dict:
        before = len(self.shell("handoff_to_shell"))
        sent = time.time_ns()
        self.type("\x02", pace=0)
        record = self.wait(lambda: len(self.shell("handoff_to_shell")) > before
                           and self.shell("handoff_to_shell")[before],
                           self.args.step_timeout, "the shell to retake the terminal")
        seen = self.wait(lambda: self.first_after(self.shell_text, sent), 10,
                         "shell text in the terminal output")
        took = self.shell("took_terminal")[-1]
        return {"sent": sent, "internal_ms": record["total_ms"],
                "suspend_ms": record["child_suspend_ms"], "observed_ms": (seen - sent) / 1e6,
                "seen_modes": [took["seen_in"], took["seen_out"]], "t_took": record["t"]}

    def finish(self, expect_shell_code: int = 0) -> None:
        assert self.proc is not None
        self.args.allow_exit = True
        self.wait(lambda: self.shell("exit"), 30, "the shell's exit record")
        deadline = time.monotonic() + 10
        while self.proc.isalive() and time.monotonic() < deadline:
            time.sleep(0.05)
        exit_record = self.shell("exit")[-1]
        after_child = self.shell("after_child_exit")[-1]
        modes = self.results["console_modes"]
        self.results["exit"] = {
            "shell_alive_after": self.proc.isalive(),
            "shell_exit_status": self.proc.exitstatus,
            "shell_code_logged": exit_record["code"],
            "child_code": after_child["code"],
            "modes_after_child_exit": after_child["modes"],
            "final_modes": exit_record["modes"],
            "final_modes_equal_original": exit_record["modes"] == [modes["orig_in"], modes["orig_out"]],
            "child_exit_logged": any(r.get("kind") == "exit" for r in load(self.child_log)),
        }
        if self.child_pid:
            listing = subprocess.run(["tasklist", "/FI", f"PID eq {self.child_pid}", "/NH"],
                                     capture_output=True, text=True, check=False).stdout
            self.results["exit"]["child_process_left_running"] = str(self.child_pid) in listing

    # -- scenarios
    def scenario_freeze(self) -> None:
        self.boot()
        hold = self.args.hold
        start_n = self.child_stats().get("n", 0)
        time.sleep(hold)
        stats = self.child_stats()
        stalled = [r for r in load(self.child_log) if r.get("kind") == "loop_stalled"]
        stopped = self.shell("child_ticks_stopped")
        self.results["hidden_hold"] = {
            "seconds": hold,
            "child_ticks_during_hold": stats.get("n", 0) - start_n,
            "expected_ticks": int(hold / 0.05),
            "writer_queue": stats.get("writer_queue"),
            "suspended_writes": stats.get("suspended_writes"),
            "event_loop_stalled": bool(stalled),
            "shell_saw_ticks_stop": bool(stopped),
            "stall_stack_tail": stalled[0]["stack"].strip().splitlines()[-8:] if stalled else None,
            "stalled_at_tick": stalled[0]["n"] if stalled else None,
        }
        if stalled:
            # Can it still come back? Ask for the legacy UI.
            sent = time.time_ns()
            self.type("l", pace=0)
            time.sleep(5)
            self.results["hidden_hold"]["recovers_on_show"] = bool(
                self.first_after(self.legacy_text, sent))
            self.kill_tree()
            return
        self.type("q", pace=0)
        self.finish()

    def scenario_main(self) -> None:
        args = self.args
        self.boot()
        took0 = self.shell("took_terminal")[0]["t"]

        # 1. long hold while hidden: the child keeps "streaming"
        start_stats = self.child_stats()
        hold_start = time.time_ns()
        time.sleep(args.hold)
        hold_end = time.time_ns()
        stats = self.child_stats()
        stalled = [r for r in load(self.child_log) if r.get("kind") == "loop_stalled"]
        self.results["hidden_hold"] = {
            "seconds": args.hold,
            "child_ticks_during_hold": stats.get("n", 0) - start_stats.get("n", 0),
            "expected_ticks": int(args.hold / 0.05),
            "child_max_tick_gap_ms": stats.get("max_gap_ms"),
            "writer_queue": stats.get("writer_queue"),
            "suspended_writes": stats.get("suspended_writes"),
            "dropped_writes": stats.get("dropped_writes"),
            "event_loop_stalled": bool(stalled),
            "shell_saw_ticks_stop": bool(self.shell("child_ticks_stopped")),
            "legacy_text_chunks_while_hidden": self.count_between(
                self.legacy_text, took0 + 300_000_000, hold_end),
            "rss_mb_start": start_stats.get("rss_mb"),
            "after_refresh_callbacks_run_while_hidden": stats.get("after_refresh_while_hidden"),
            "rss_mb_end": stats.get("rss_mb"),
            "shell_frames_seen": self.count_between(self.shell_text, hold_start, hold_end),
        }
        if stalled:
            self.results["hidden_hold"]["stall_stack_tail"] = (
                stalled[0]["stack"].strip().splitlines()[-8:])
            self.kill_tree()
            raise StepFailed("the child's event loop stalled while hidden")

        # 2. keys typed while the shell owns the terminal
        shell_keys0 = self.shell_stats().get("keys", 0)
        child_keys0 = self.child_stats().get("keys", 0)
        self.type("x" * args.keys)
        self.wait(lambda: self.shell_stats().get("keys", 0) - shell_keys0 >= args.keys, 10,
                  f"{args.keys} keys to reach the shell")
        time.sleep(0.5)
        self.results["keys_while_shell_owns"] = {
            "typed": args.keys,
            "shell_received": self.shell_stats().get("keys", 0) - shell_keys0,
            "child_received": self.child_stats().get("keys", 0) - child_keys0,
        }

        # 2b. mouse reports while the shell owns the terminal (SGR press + release)
        probe_keys_shell = self.mouse_probe("shell")

        # 3. resize while hidden, then hand over
        self.resize(30, 100)
        try:
            self.wait(lambda: self.shell_stats().get("size") == [100, 30], 5,
                      "the shell to follow a resize")
        except StepFailed:
            pass
        self.results["resize_while_hidden"] = {"to": [100, 30],
                                               "shell_size": self.shell_stats().get("size")}
        to_legacy: list[dict] = []
        to_shell: list[dict] = []
        leaks_while_shell = 0
        leaks_while_legacy = 0
        typed_shell = args.keys + probe_keys_shell
        typed_child = 0
        seen_modes: set[tuple[int, int]] = set()
        last_took = self.shell("took_terminal")[-1]["t"]
        for cycle in range(args.cycles):
            before_l = time.time_ns()
            leaks_while_shell += self.count_between(self.legacy_text, last_took + 300_000_000,
                                                    before_l)
            step = self.to_legacy()
            typed_shell += 1
            to_legacy.append(step)
            if cycle == 0:
                time.sleep(0.5)
                self.results["resize_while_hidden"]["legacy_size_at_shown"] = step["size"]
                self.results["resize_while_hidden"]["legacy_size_after_0_5s"] = (
                    self.child_stats().get("size"))
                typed_child += self.mouse_probe("legacy")
                self.resize(35, 110)
                try:
                    self.wait(lambda: self.child_stats().get("size") == [110, 35], 5,
                              "the legacy UI to follow a resize while visible")
                    followed = True
                except StepFailed:
                    followed = False
                self.results["resize_while_visible"] = {
                    "to": [110, 35], "legacy_followed": followed,
                    "legacy_size": self.child_stats().get("size")}
            child_keys = self.child_stats().get("keys", 0)
            self.type("abcde")
            typed_child += 5
            self.wait(lambda: self.child_stats().get("keys", 0) - child_keys >= 5, 10,
                      "5 keys to reach the legacy UI")
            before_b = time.time_ns()
            leaks_while_legacy += self.count_between(self.shell_text, step["t_shown"] + 300_000_000,
                                                     before_b)
            back = self.to_shell()
            typed_child += 1
            to_shell.append(back)
            seen_modes.add(tuple(back["seen_modes"]))
            last_took = back["t_took"]
            if cycle == 0:
                time.sleep(0.4)
                self.results["resize_while_visible"]["shell_size_after_return"] = (
                    self.shell_stats().get("size"))
            shell_keys = self.shell_stats().get("keys", 0)
            self.type("zzzzz")
            typed_shell += 5
            self.wait(lambda: self.shell_stats().get("keys", 0) - shell_keys >= 5, 10,
                      "5 keys to reach the shell")

        # 4. type-ahead across the handoff: nothing may be lost
        ahead_sent = 0
        for _ in range(args.ahead_cycles):
            before = len(self.shell("handoff_to_legacy"))
            self.type("labcde", pace=0)
            ahead_sent += 6
            self.wait(lambda: len(self.shell("handoff_to_legacy")) > before, args.step_timeout,
                      "shown during type-ahead")
            time.sleep(0.15)
            before = len(self.shell("handoff_to_shell"))
            self.type("\x02fghij", pace=0)
            ahead_sent += 6
            self.wait(lambda: len(self.shell("handoff_to_shell")) > before, args.step_timeout,
                      "hidden during type-ahead")
            time.sleep(0.15)
        time.sleep(0.8)
        shell_final, child_final = self.shell_stats(), self.child_stats()
        shell_total = shell_final.get("keys", 0)
        child_total = child_final.get("keys", 0)
        # A late key is read by the legacy UI and handled by the shell, so it is
        # in both totals. Count each key once, where it was read from the console.
        shell_forwarded = shell_final.get("forwarded") or 0
        shell_read = shell_total - shell_forwarded
        modes = self.results["console_modes"]
        self.results["handoff"] = {
            "cycles": args.cycles,
            "shell_to_legacy_internal": summarize([s["internal_ms"] for s in to_legacy]),
            "shell_to_legacy_observed": summarize([s["observed_ms"] for s in to_legacy]),
            "legacy_resume_part": summarize([s["resume_ms"] for s in to_legacy]),
            "legacy_to_shell_internal": summarize([s["internal_ms"] for s in to_shell]),
            "legacy_to_shell_observed": summarize([s["observed_ms"] for s in to_shell]),
            "legacy_suspend_part": summarize([s["suspend_ms"] for s in to_shell]),
            "channel_and_shell_take_part": summarize(
                [s["internal_ms"] - s["suspend_ms"] for s in to_shell]),
            "legacy_text_chunks_while_shell_owns": leaks_while_shell,
            "shell_text_chunks_while_legacy_owns": leaks_while_legacy,
            "modes_shell_found_on_return": sorted(seen_modes),
            "modes_found_equal_released": seen_modes == {
                (modes.get("between_in") or modes["orig_in"], modes["orig_out"])},
        }
        self.results["key_routing"] = {
            "typed_to_shell": typed_shell, "typed_to_legacy": typed_child,
            "type_ahead_sent": ahead_sent,
            "total_sent": typed_shell + typed_child + ahead_sent,
            "shell_received": shell_read, "legacy_received": child_total,
            "total_received": shell_read + child_total,
            "lost": typed_shell + typed_child + ahead_sent - shell_read - child_total,
            "legacy_keys_while_suspended": child_final.get("keys_while_suspended"),
            "legacy_keys_swallowed": child_final.get("swallowed"),
            "late_mode": child_final.get("late"),
            "late_keys_seen_by_legacy": child_final.get("late_seen"),
            "late_keys_forwarded": child_final.get("late_forwarded"),
            "late_keys_handled_by_shell": shell_forwarded,
            "late_keys_returned_to_legacy": shell_final.get("returned"),
            "late_keys_returned_delivered": child_final.get("returned_delivered"),
            "late_read_timeouts": child_final.get("late_read_timeouts"),
            "late_stragglers": child_final.get("late_stragglers"),
            "late_wait_max_ms": child_final.get("late_wait_max_ms"),
            "input_stop_to_mode_reset_ms": summarize(
                [r["mode_gap_ms"] for r in load(self.child_log)
                 if r.get("kind") == "hidden" and r.get("mode_gap_ms")]),
            "late_wait_ms": summarize([r["late_wait_ms"] for r in self.shell("handoff_to_shell")
                                       if r.get("late_wait_ms") is not None]),
            "shell_unmapped_keys": shell_final.get("unmapped"),
            "shell_mouse_events": self.shell_stats().get("mouse"),
            "shell_other_events": self.shell_stats().get("other"),
        }
        final = self.child_stats()
        self.results["child_final"] = {k: final.get(k) for k in
                                       ("n", "hidden_count", "suspended_writes", "dropped_writes",
                                        "writer_queue", "max_gap_ms", "rss_mb",
                                        "after_refresh_while_hidden")}

        # 5. quit from the shell while the legacy UI is hidden
        quit_at = time.time_ns()
        self.type("q", pace=0)
        self.finish()
        self.results["exit"]["legacy_text_chunks_after_quit"] = self.count_between(
            self.legacy_text, quit_at, time.time_ns())

    def mouse_probe(self, owner: str) -> int:
        """Send 5 mouse clicks as SGR reports; return keys the owner counted for them."""
        shell0, child0 = self.shell_stats(), self.child_stats()
        for _ in range(5):
            self.type("\x1b[<0;10;5M\x1b[<0;10;5m", pace=0)
            time.sleep(0.02)
        time.sleep(0.7)
        shell1, child1 = self.shell_stats(), self.child_stats()
        result = {
            "clicks_sent": 5,
            "shell_mouse_events": shell1.get("mouse", 0) - shell0.get("mouse", 0),
            "legacy_mouse_events": (child1.get("mouse") or 0) - (child0.get("mouse") or 0),
            "shell_keys_from_reports": shell1.get("keys", 0) - shell0.get("keys", 0),
            "legacy_keys_from_reports": child1.get("keys", 0) - child0.get("keys", 0),
        }
        self.results[f"mouse_while_{owner}_owns"] = result
        return result["shell_keys_from_reports" if owner == "shell" else "legacy_keys_from_reports"]

    # -- late keys
    def late_burst(self, units: list[str], pace: float, expect: list[str]) -> dict:
        """With the legacy UI on screen: press the return key, then type ``units``."""
        key_index = len(self.shell("key"))
        hand_index = len(self.shell("handoff_to_shell"))
        child_index = len(self.child_keys())
        assert self.proc is not None
        self.proc.write("\x02")
        for unit in units:
            if pace:
                time.sleep(pace)
            self.proc.write(unit)
        record = self.wait(lambda: len(self.shell("handoff_to_shell")) > hand_index
                           and self.shell("handoff_to_shell")[hand_index],
                           self.args.step_timeout, "the shell to retake the terminal")
        try:
            self.wait(lambda: len(self.shell("key")) - key_index >= len(expect),
                      self.args.key_wait,
                      "the keys typed after the return key to reach the shell")
            complete = True
        except StepFailed:
            complete = False
        time.sleep(0.3)  # a key handled twice would show up here
        got = self.shell("key")[key_index:]
        names = [key["key"] for key in got]
        sources = [key["src"] for key in got]
        first_console = sources.index("console") if "console" in sources else len(sources)
        child_keys = self.child_keys()[child_index:]
        return {
            "pace_ms": round(pace * 1000, 1), "typed": expect, "shell_saw": names,
            "in_order": names == expect, "complete": complete,
            "forwarded": sources.count("forwarded"), "from_console": sources.count("console"),
            "forwarded_after_console": "forwarded" in sources[first_console:],
            "reached_legacy_ui": [r["key"] for r in child_keys if r.get("where") == "ui"
                                  and r["key"] != "ctrl+b"],
            "legacy_read_late": [r["key"] for r in child_keys
                                 if r.get("where") in ("late", "drained", "held")],
            "return_ms": round(record["total_ms"], 1),
            "suspend_ms": round(record["child_suspend_ms"], 1),
            "late_wait_ms": record.get("late_wait_ms"),
            "late_timed_out": record.get("late_timed_out"),
            "t_done": time.time_ns(),
        }

    def type_visible(self, text: str, field: str) -> str:
        """Type into the legacy UI's field while it is on screen; return the new text."""
        self.type(text)
        field += text
        self.wait(lambda: self.child_stats().get("field") == field, 10,
                  f"{text!r} in the legacy UI's field")
        return field

    def scenario_latekeys(self) -> None:
        args = self.args
        self.boot()
        paces = [0.0, 0.004, 0.012, 0.03]
        field = ""     # what the legacy UI's field holds
        expected = ""  # what it should hold: only what was typed for the legacy UI
        rows: list[dict] = []
        for cycle in range(args.cycles):
            self.to_legacy()
            field = self.type_visible(f"v{cycle % 10}", field)
            expected += f"v{cycle % 10}"
            burst = f"{cycle % 100:02d}" + "".join(
                LETTERS[(cycle * 5 + i * 7) % len(LETTERS)] for i in range(args.burst - 2))
            row = self.late_burst(list(burst), paces[cycle % len(paces)], list(burst))
            row["field_after"] = self.child_stats_after(row["t_done"]).get("field")
            row["field_unchanged"] = row["field_after"] == field
            field = row["field_after"] if row["field_after"] is not None else field
            rows.append(row)

        # Keys that are not characters, at two paces so that both routes are likely.
        named: list[dict] = []
        for pace in (0.0, 0.03, 0.0, 0.03):
            self.to_legacy()
            row = self.late_burst([unit for unit, _ in NAMED_KEYS], pace,
                                  [name for _, name in NAMED_KEYS])
            row["field_after"] = self.child_stats_after(row["t_done"]).get("field")
            row["field_unchanged"] = row["field_after"] == field
            field = row["field_after"] if row["field_after"] is not None else field
            named.append(row)

        # Keys that are not characters, typed right at each switch. The console
        # stores a key in the form asked for by the program that owns it at that
        # instant, and the other program may be the one that reads it.
        switches: list[dict] = []
        for pace in [0.0, 0.002, 0.006] * args.switch_rounds:
            child_index = len(self.child_keys())
            shown_index = len(self.shell("handoff_to_legacy"))
            assert self.proc is not None
            self.proc.write("l")
            for unit in ("\x1b[A", "k"):
                if pace:
                    time.sleep(pace)
                self.proc.write(unit)
            self.wait(lambda: len(self.shell("handoff_to_legacy")) > shown_index,
                      args.step_timeout, "the legacy UI shown for a switch-time key")
            try:
                # "returned" = read by the shell behind the `l` and given back.
                self.wait(lambda: len([r for r in self.child_keys()[child_index:]
                                       if r.get("where") in ("ui", "returned")]) >= 2,
                          args.key_wait, "the keys typed behind l to reach the legacy UI")
            except StepFailed:
                pass
            time.sleep(0.3)
            legacy_saw = [r["key"] for r in self.child_keys()[child_index:]
                          if r.get("where") in ("ui", "returned")]
            field = self.child_stats_after(time.time_ns()).get("field") or field
            expected += "k"
            row = self.late_burst(["\x1b[A"] * 6 + ["m"], pace, ["up"] * 6 + ["m"])
            switches.append({
                "pace_ms": round(pace * 1000, 1),
                "to_legacy_typed": ["l", "up", "k"], "legacy_saw": legacy_saw,
                "to_legacy_ok": legacy_saw == ["up", "k"],
                "to_shell_typed": row["typed"], "shell_saw": row["shell_saw"],
                "to_shell_ok": row["in_order"], "forwarded": row["forwarded"],
                "from_console": row["from_console"],
            })

        # Many arrows with no pause behind the return key: some land after
        # Textual's input thread has stopped and before the console leaves
        # Textual's input mode.
        floods: list[dict] = []
        for _ in range(args.floods):
            self.to_legacy()
            row = self.late_burst(["\x1b[A"] * args.flood + ["m"], 0.0,
                                  ["up"] * args.flood + ["m"])
            floods.append({
                "typed": f"{args.flood} up arrows and m", "complete": row["complete"],
                "in_order": row["in_order"], "forwarded": row["forwarded"],
                "from_console": row["from_console"],
                "shell_saw_other_than_typed": [name for name in row["shell_saw"]
                                               if name not in ("up", "m")][:30],
                "ups_seen": row["shell_saw"].count("up"), "return_ms": row["return_ms"],
            })

        # A late `l`: the user asked for the shell and at once for the legacy UI
        # again. What was typed after the `l` belongs to the legacy UI.
        bounces: list[dict] = []
        for number in range(args.bounces):
            self.to_legacy()
            field = self.type_visible(f"b{number % 10}", field)
            key_index = len(self.shell("key"))
            shown_index = len(self.shell("handoff_to_legacy"))
            shell0, child0 = self.shell_stats(), self.child_stats()
            self.type("\x02xylpw", pace=0.004 if number % 2 else 0)
            self.wait(lambda: len(self.shell("handoff_to_legacy")) > shown_index,
                      args.step_timeout, "the legacy UI shown again after a late l")
            try:
                self.wait(lambda: self.child_stats().get("field") == field + "pw",
                          args.key_wait,
                          "the keys typed after the late l in the legacy UI's field")
            except StepFailed:
                pass
            time.sleep(0.3)
            got = self.shell("key")[key_index:]
            shell1 = self.shell_stats()
            child1 = self.child_stats_after(time.time_ns())
            bounces.append({
                "pace_ms": 4.0 if number % 2 else 0.0,
                "typed": ["ctrl+b", "x", "y", "l", "p", "w"],
                "shell_saw": [key["key"] for key in got],
                "shell_sources": [key["src"] for key in got],
                "field_before": field, "field_after": child1.get("field"),
                "field_ok": child1.get("field") == field + "pw",
                "returned_by_shell": (shell1.get("returned") or 0) - (shell0.get("returned") or 0),
                "returned_delivered": (child1.get("returned_delivered") or 0)
                - (child0.get("returned_delivered") or 0),
                "shell_state": shell1.get("state"),
            })
            expected += f"b{number % 10}pw"
            field = child1.get("field") or field
            self.to_shell()

        # Escape pressed alone as the last late key. Textual's parser holds a lone
        # escape for a moment to see whether a sequence follows; this shows what
        # becomes of it when the input thread stops meanwhile. Reported, not judged.
        escapes: list[dict] = []
        for _ in range(args.escapes):
            self.to_legacy()
            # Control: the same key with the legacy UI on screen and staying there.
            child_index = len(self.child_keys())
            assert self.proc is not None
            self.proc.write("\x1b")
            time.sleep(0.7)
            control = [r["key"] for r in self.child_keys()[child_index:] if r.get("where") == "ui"]
            key_index = len(self.shell("key"))
            row = self.late_burst(["a", "b", "\x1b"], 0.0, ["a", "b", "escape"])
            time.sleep(0.7)
            row["escape_alone_on_screen_reached_legacy_ui"] = control
            row["shell_saw_within_1s"] = [key["key"] for key in self.shell("key")[key_index:]]
            row["escape_arrived"] = "escape" in row["shell_saw_within_1s"]
            escapes.append(row)

        # Escape and then an arrow right behind the return key. What the legacy
        # UI makes of the same keys on screen is recorded beside it.
        escape_arrows: list[dict] = []
        for pace in [0.0, 0.004, 0.012][:args.escapes]:
            self.to_legacy()
            child_index = len(self.child_keys())
            assert self.proc is not None
            for unit in ("\x1b", "\x1b[A", "z"):
                if pace:
                    time.sleep(pace)
                self.proc.write(unit)
            time.sleep(0.7)
            control = [r["key"] for r in self.child_keys()[child_index:] if r.get("where") == "ui"]
            field = self.child_stats_after(time.time_ns()).get("field") or field
            expected += "z"
            row = self.late_burst(["\x1b", "\x1b[A", "z"], pace, control)
            row["same_keys_on_screen_reached_legacy_ui"] = control
            row["same_as_on_screen"] = row["shell_saw"] == control
            escape_arrows.append(row)

        shell_final = self.shell_stats()
        child_final = self.child_stats_after(time.time_ns())
        by_pace: dict[str, dict] = {}
        for row in rows:
            entry = by_pace.setdefault(str(row["pace_ms"]), {"cycles": 0, "forwarded": 0,
                                                             "from_console": 0, "return_ms": []})
            entry["cycles"] += 1
            entry["forwarded"] += row["forwarded"]
            entry["from_console"] += row["from_console"]
            entry["return_ms"].append(row["return_ms"])
        for entry in by_pace.values():
            entry["return_ms"] = summarize(entry["return_ms"])
        checked = rows + named
        self.results["late_keys"] = {
            "cycles": len(rows), "keys_per_cycle": args.burst,
            "all_complete": all(row["complete"] for row in checked),
            "all_in_order": all(row["in_order"] for row in checked),
            "any_forwarded_after_console": any(row["forwarded_after_console"] for row in checked),
            "any_reached_legacy_ui": any(row["reached_legacy_ui"] for row in checked),
            "all_fields_unchanged": all(row["field_unchanged"] for row in checked),
            "keys_typed_late": sum(len(row["typed"]) for row in checked),
            "forwarded": sum(row["forwarded"] for row in checked),
            "from_console": sum(row["from_console"] for row in checked),
            "by_pace": by_pace,
            "return_ms": summarize([row["return_ms"] for row in rows]),
            "suspend_ms": summarize([row["suspend_ms"] for row in rows]),
            "late_wait_ms": summarize([row["late_wait_ms"] for row in checked
                                       if row["late_wait_ms"] is not None]),
            "late_read_timeouts": child_final.get("late_read_timeouts"),
            "late_stragglers": child_final.get("late_stragglers"),
            "input_stop_to_mode_reset_ms": summarize(
                [r["mode_gap_ms"] for r in load(self.child_log)
                 if r.get("kind") == "hidden" and r.get("mode_gap_ms")]),
            "shell_unmapped_keys": shell_final.get("unmapped"),
            "legacy_late_forwarded": child_final.get("late_forwarded"),
            "legacy_late_held": child_final.get("late_held"),
            "shell_forwarded": shell_final.get("forwarded"),
            "shell_returned": shell_final.get("returned"),
            "legacy_returned_delivered": child_final.get("returned_delivered"),
            "final_field": child_final.get("field"), "expected_field": expected,
            "final_field_as_expected": child_final.get("field") == expected,
        }
        self.results["late_keys_rows"] = [
            {k: v for k, v in row.items() if k != "t_done"} for row in rows]
        self.results["late_named_keys"] = [
            {k: v for k, v in row.items() if k != "t_done"} for row in named]
        self.results["switch_time_keys"] = {
            "rows": switches,
            "to_legacy_ok": sum(1 for row in switches if row["to_legacy_ok"]),
            "to_shell_ok": sum(1 for row in switches if row["to_shell_ok"]),
            "cases": len(switches),
        }
        self.results["late_flood"] = floods
        self.results["late_bounce"] = bounces
        self.results["late_lone_escape"] = [
            {k: v for k, v in row.items() if k != "t_done"} for row in escapes]
        self.results["late_escape_then_arrow"] = [
            {k: v for k, v in row.items() if k != "t_done"} for row in escape_arrows]
        self.type("q", pace=0)
        self.finish()

    # -- shell first (ADR-385 rule 2, Q8)
    def scenario_start(self) -> None:
        """A start with the shell on screen first, then the first show of the
        legacy UI, keys into it, back to the shell, and a quit."""
        self.boot()
        if getattr(self.args, "start_only", False):
            time.sleep(0.5)
            self.results["screen_after_attach"] = [no_paths(line)[:120]
                                                   for line in self.foreign_lines()][:8]
            self.type("q", pace=0)
            self.finish()
            return
        shown = self.to_legacy()
        host = load(self.child_log)
        self.results["first_show"] = {
            "internal_ms": shown["internal_ms"], "observed_ms": round(shown["observed_ms"], 1),
            "size": shown["size"],
            "textual_starts": sum(1 for r in host if r.get("kind") == "driver_started")}
        if "field" in self.child_stats():
            self.results["first_show"]["typed_into_field"] = self.type_visible("abc", "")
        back = self.to_shell()
        self.results["back_to_shell"] = {"internal_ms": back["internal_ms"],
                                         "observed_ms": round(back["observed_ms"], 1)}
        # What Textual tried to write before its first show, all of it dropped.
        self.results["first_show"]["host_writes_dropped_before"] = self.child_stats_after(
            back["t_took"]).get("dropped_before_first_show")
        self.type("q", pace=0)
        self.finish()

    def scenario_firstshow(self) -> None:
        """Shell first, the minimal child: its first show, with the first
        screen made while hidden or at the show (HANDOFF_FIRST_FRAME), and
        what a library that writes to the console's stream itself does in the
        meantime (HANDOFF_TEST_IMAGE). Then a hide and a second show."""
        self.boot()
        attached = time.time_ns()
        before = float(getattr(self.args, "before_show", 0.0) or 0.0)
        if before > 0:
            self.results["while_hidden"] = self.watch_hidden(before)

        def host(kind: str) -> list[dict]:
            return [r for r in load(self.child_log) if r.get("kind") == kind]

        asked = time.time_ns()
        shown = self.to_legacy()
        time.sleep(1.0)
        screen = self.screen_text()
        after_show = time.time_ns()
        entered = self.first_after(self.entered_screen, asked)
        first_text = self.first_after(self.legacy_text, asked)
        prepared = (host("first_frame_prepared") or [None])[0]
        released = (host("console_stream_released") or [None])[0]
        with self.lock:
            image_times = [stamp for stamp, kind in self.image_writes
                           if kind != "deletion" and stamp >= asked]
        self.results["first_show"] = {
            "before_show_s": before,
            "first_frame_mode": self.env_set("HANDOFF_FIRST_FRAME") or "settled",  # the host's default
            "console_stream_mode": self.env_set("HANDOFF_CONSOLE_STREAM") or "hold",
            "test_image": self.env_set("HANDOFF_TEST_IMAGE"),
            "internal_ms": shown["internal_ms"], "resume_ms": shown["resume_ms"],
            "observed_ms": round(shown["observed_ms"], 1), "size": shown["size"],
            "legacy_text_on_screen": "TEXTUAL-LEGACY" in screen,
            "prepared": prepared and {k: prepared.get(k) for k in
                                      ("mode", "ended", "ms", "frames", "frames_in_all",
                                       "layout_ms", "paint_ms", "dropped", "dropped_chars",
                                       "console_stream")},
            "shell_heard_prepared": [{k: r.get(k) for k in ("ended", "ms", "state")}
                                     for r in self.shell("host_prepared")],
            # A library's own writes to the console's stream (Kitty pictures).
            "image_writes_before_the_show": self.image_writes_between(0, asked),
            "image_writes_after_the_show": self.image_writes_between(asked, after_show),
            "image_data_after_textual_entered_its_screen": (
                None if not image_times or entered is None else min(image_times) >= entered),
            "image_data_before_first_text": (
                None if not image_times or first_text is None
                else min(image_times) <= first_text),
            "console_stream_released": released and {k: released.get(k)
                                                     for k in ("writes", "chars")},
            "host_cpu_note": "minimal child: a 20 Hz ticker repaints all the time",
        }
        self.results["first_show"]["attach_to_key_s"] = round((asked - attached) / 1e9, 2)
        back = self.to_shell()
        time.sleep(0.5)
        again = self.to_legacy()
        time.sleep(0.5)
        self.results["second_show"] = {"internal_ms": again["internal_ms"],
                                       "observed_ms": round(again["observed_ms"], 1)}
        back = self.to_shell()
        stats = self.child_stats_after(back["t_took"])
        self.results["first_show"]["host_writes_dropped_before"] = stats.get(
            "dropped_before_first_show")
        self.results["host_first_screen_then"] = stats.get("first_screen")
        self.type("q", pace=0)
        self.finish()

    def scenario_startstop(self) -> None:
        """Shell first: stop a start. A typed Ctrl+C or q is a key at the
        shell, which sends the host a Ctrl+C signal and waits for its exit."""
        import hand_check

        args = self.args
        args.allow_exit = True
        self.spawn()
        self.wait(lambda: self.shell("took_terminal"), 30, "the shell's first frame")
        start = self.shell("start")[0]
        shell_pid = int(start["pid"])

        def host(kind: str) -> list[dict]:
            return [r for r in load(self.child_log) if r.get("kind") == kind]

        if args.stop_at != "ask":
            self.wait(lambda: host("start"), args.boot_timeout, "the host's start")
            time.sleep(float(args.stop_at))
        watch = {"shell": shell_pid}
        if host("start"):
            self.child_pid = int(host("start")[0]["pid"])
            watch["host"] = self.child_pid
        handles = {role: hand_check.watch_handle(pid) for role, pid in watch.items()}
        state_then = self.shell_stats().get("state") or "STARTING"
        sent = time.perf_counter_ns()
        if args.stop_how == "sent":
            helper = hand_check.start_ctrl_c_signal(shell_pid)
            assert helper.stdout is not None
            report = json.loads(helper.stdout.readline() or "{}")
            sent = int((report.get("sent") or [sent])[0])
        else:
            self.type("q" if args.stop_how == "q" else "\x03", pace=0)
        gone: dict[str, float] = {}
        foreign: dict[str, int] = {}
        second_ms = None
        next_look = 0.0
        deadline = time.perf_counter() + 90.0
        while len(gone) < len(handles) and time.perf_counter() < deadline:
            for role, handle in handles.items():
                if role not in gone and hand_check.ended_within(handle, 0):
                    gone[role] = round((time.perf_counter_ns() - sent) / 1e6, 1)
            since = (time.perf_counter_ns() - sent) / 1e9
            if args.stop_how == "typed-twice" and second_ms is None and since >= args.second_after:
                second_ms = round(since * 1000, 1)
                self.type("\x03", pace=0)
            if not gone and time.perf_counter() > next_look:
                next_look = time.perf_counter() + 0.2
                lines = self.foreign_lines()
                if not self.shell("child_exited"):  # the shell's screen was still up
                    for line in lines:
                        foreign.setdefault(no_paths(line)[:160], 1)
            time.sleep(0.0005)
        for handle in handles.values():
            if handle is not None:
                hand_check.KERNEL32.CloseHandle(hand_check.wintypes.HANDLE(handle))
        time.sleep(0.8)
        shell_log = load(self.shell_log)
        shell_exit = next((r for r in reversed(shell_log) if r.get("kind") == "exit"), {})
        waited = shell_exit.get("waited_ms")
        lines = [line.strip() for line in self.screen_text().splitlines() if line.strip()]
        start_log = Path(str(self.shell_log) + ".host-start.log")
        start_lines = [line for line in (start_log.read_text(encoding="utf-8", errors="replace")
                                         if start_log.exists() else "").splitlines()
                       if line.strip()]
        self.results["stop"] = {
            "how": args.stop_how, "at": args.stop_at, "shell_state_then": state_then,
            "gone_ms": {role: gone.get(role) for role in watch},
            "second_ctrl_c_at_ms": second_ms,
            "stop_records": [{k: r.get(k) for k in ("why", "signal_sent", "signals_sent")}
                             for r in shell_log if r.get("kind") == "stop_at_start"],
            "signals_at_shell": shell_exit.get("ctrl_c_signals"),
            "signals_sent_by_shell": shell_exit.get("stop_signals_sent"),
            "host_did": [r.get("did") for r in host("ctrl_c_signal")],
            "host_was_started": shell_exit.get("host_started", True),
            "shell_code": shell_exit.get("code"), "host_code": shell_exit.get("host_code"),
            "stopped_at_start": shell_exit.get("stopped_at_start"),
            "host_left_by_itself": shell_exit.get("host_left_by_itself"),
            "shell_waited_ms": None if waited is None else round(waited, 1),
            "console_modes_after": shell_exit.get("modes"),
            "console_modes_as_at_start":
                shell_exit.get("modes") == [start["orig_in"], start["orig_out"]],
            "lines_not_the_shells_while_stopping": len(foreign),
            "lines_not_the_shells_examples": list(foreign)[:6],
            "shell_said": [no_paths(line[line.index("shell-rs:"):])[:200]
                           for line in lines if "shell-rs:" in line][-2:],
            "start_log_tail": [no_paths(line)[:160] for line in start_lines[-3:]],
        }
        left = [role for role in watch if role not in gone]
        self.results["stop"]["left_running"] = left
        if left and self.child_pid:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.child_pid)],
                           capture_output=True, check=False)

    def scenario_startloss(self) -> None:
        """Shell first: the shell is ended while the host starts. The shell
        held the terminal, and the host has shown nothing yet."""
        import hand_check

        args = self.args
        args.allow_exit = True
        self.spawn()
        self.wait(lambda: self.shell("took_terminal"), 30, "the shell's first frame")
        start = self.shell("start")[0]
        shell_pid = int(start["pid"])

        def host(kind: str) -> list[dict]:
            return [r for r in load(self.child_log) if r.get("kind") == kind]

        self.wait(lambda: host("start"), args.boot_timeout, "the host's start")
        time.sleep(float(args.stop_at))
        self.child_pid = int(host("start")[0]["pid"])
        handle = hand_check.watch_handle(self.child_pid)
        assert self.proc is not None
        wrapper_pid = self.proc.pid  # stays on the console after the two programs
        ended = time.perf_counter_ns()
        wall = time.time_ns()
        hand_check.terminate(shell_pid)
        gone = None
        deadline = time.perf_counter() + 150.0  # the application's own bound is 120 s
        while gone is None and time.perf_counter() < deadline:
            if hand_check.ended_within(handle, 0):
                gone = round((time.perf_counter_ns() - ended) / 1e6, 1)
            time.sleep(0.001)
        if handle is not None:
            hand_check.KERNEL32.CloseHandle(hand_check.wintypes.HANDLE(handle))
        time.sleep(0.5)
        modes_after = hand_check.console_modes_of(wrapper_pid)
        records = load(self.child_log)
        back = next((r for r in records if r.get("kind") == "terminal_put_back_first"), None)
        left = [stamp for stamp in self.left_screen if stamp >= wall]
        self.results["shell_lost_at_start"] = {
            "s_after_the_host_started": float(args.stop_at),
            "host_gone_ms": gone,
            "host_noticed": next((str(r.get("kind")) for r in records if r.get("t", 0) >= wall
                                  and str(r.get("kind")).startswith("shell_lost")), None),
            "terminal_put_back_ms": None if back is None else round((back["t"] - wall) / 1e6, 1),
            "alternate_screen_left_ms": round((left[0] - wall) / 1e6, 1) if left else None,
            "console_modes_at_start": [start["orig_in"], start["orig_out"]],
            "console_modes_after": modes_after,
            "console_modes_as_at_start": modes_after == [start["orig_in"], start["orig_out"]],
            "host_log_after": [str(r.get("kind")) for r in records if r.get("t", 0) >= wall
                               and r.get("kind") not in ("stats", "key", "poll")][:10],
            "host_left_running": gone is None,
        }
        if gone is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.child_pid)],
                           capture_output=True, check=False)

    def scenario_startfail(self) -> None:
        """Shell first: the host ends while it starts. It had no terminal to
        print to, so the shell shows what it wrote on its way out."""
        self.args.allow_exit = True
        self.spawn()
        shell_exit = self.wait(lambda: self.shell("exit"), self.args.boot_timeout,
                               "the shell's exit")[-1]
        time.sleep(0.8)
        start = self.shell("start")[0]
        failed = (self.shell("host_last_lines_shown") or [{}])[0]
        lines = [line.strip() for line in self.screen_text().splitlines() if line.strip()]
        self.results["start_failure"] = {
            "shell_code": shell_exit.get("code"), "host_code": shell_exit.get("host_code"),
            "failed_at_start": shell_exit.get("failed_at_start"),
            "ended_after_s": round((shell_exit["t"] - start["t"]) / 1e9, 2),
            "lines_shown": failed.get("lines_shown"),
            "lines_in_start_log": failed.get("lines_in_start_log"),
            "shell_said_so": any("the host ended while it was starting" in line
                                 for line in lines),
            "error_on_screen": any("the host fails while it starts" in line for line in lines),
            "screen_tail": [no_paths(line)[:160] for line in lines][-8:],
            "console_modes_after": shell_exit.get("modes"),
            "console_modes_as_at_start":
                shell_exit.get("modes") == [start["orig_in"], start["orig_out"]],
        }

    def scenario_uicrash(self) -> None:
        """The host's UI crashes after its first report (HANDOFF_TEST_UI_CRASH):
        on screen, while its first show is being made, hidden after a show, or
        before any show. What the shell shows, and how the session ends."""
        import hand_check

        args = self.args
        when, _, after = (self.env_set("HANDOFF_TEST_UI_CRASH") or "").partition(":")
        if when not in ("shown", "first-show", "hidden", "never-shown"):
            raise StepFailed("uicrash needs --env HANDOFF_TEST_UI_CRASH=WHEN[:SECONDS]")
        self.boot()
        start = self.shell("start")[0]
        assert self.proc is not None
        wrapper_pid = self.proc.pid  # stays on the console after the two programs
        args.allow_exit = True

        def host(kind: str) -> list[dict]:
            return [r for r in load(self.child_log) if r.get("kind") == kind]

        asked_show = None
        if when != "never-shown":
            asked_show = time.time_ns()
            self.type("l", pace=0)
            self.wait(lambda: self.shell("handoff_to_legacy") or host("ui_crashed"),
                      args.step_timeout, "the first show, or the crash")
        if when == "hidden":
            time.sleep(float(getattr(args, "shown_for", 1.0)))
            self.to_shell()
        crash = self.wait(lambda: host("ui_crashed"), args.step_timeout + float(after or 0),
                          "the crash of the host's UI")[0]
        t_crash = crash["t"]
        # While the host shuts down: what is on the screen, and who reads keys.
        end_keys = int(getattr(args, "end_keys", 0) or 0)
        ctrl_c = int(getattr(args, "end_ctrlc", 0) or 0)
        ctrl_c_at = float(getattr(args, "end_ctrlc_at", 1.0))
        cycle = ["x", "\x1b[A", "\r", "y", "\x1b[B", "\t"]
        typed, sent_ctrl_c, samples = 0, [], 0
        # Per line the shell did not draw: in how many samples, first and last
        # seen (seconds into the shell's screen).
        foreign: dict[str, list[float]] = {}
        deadline = time.monotonic() + 150.0  # the application's own bound is 120 s
        while not self.shell("exit") and time.monotonic() < deadline:
            # From the shell's first frame of that screen on the wire: before
            # it, this harness's picture still holds what was there last.
            if self.shell("ending") and self.first_after(self.ending_text, t_crash):
                since = (time.time_ns() - self.shell("ending")[0]["t"]) / 1e9
                found = self.foreign_lines()
                if self.shell("after_child_exit"):
                    # The host has gone since: the shell is leaving that screen
                    # and printing its last lines, which are not part of it.
                    break
                samples += 1
                for line in found:
                    seen = foreign.setdefault(no_paths(line)[:160], [0, round(since, 2), 0.0])
                    seen[0] += 1
                    seen[2] = round(since, 2)
                if typed < end_keys and since > 0.2:
                    self.proc.write(cycle[typed % len(cycle)])
                    typed += 1
                if len(sent_ctrl_c) < ctrl_c and since > ctrl_c_at + len(sent_ctrl_c) * 1.0:
                    sent_ctrl_c.append(time.time_ns())
                    self.proc.write("\x03")
            time.sleep(0.05)
        shell_exit = self.wait(lambda: self.shell("exit"), 150, "the shell's exit")[-1]
        time.sleep(0.8)
        modes_after = hand_check.console_modes_of(wrapper_pid)
        records = load(self.child_log)
        lines = [line.strip() for line in self.screen_text().splitlines() if line.strip()]
        ending = (self.shell("ending") or [{}])[0]
        heard = (self.shell("ui_crashed") or [{}])[0]
        stopped = next((r for r in records if r.get("kind") == "ui_stopped"), {})
        returned = next((r for r in records if r.get("kind") == "run_returned"), {})
        gone = (self.shell("child_exited") or self.shell("after_child_exit") or [{}])[0]
        shown = (self.shell("ui_crash_shown") or self.shell("host_last_lines_shown") or [{}])[0]
        seen_ending = self.first_after(self.ending_text, t_crash)
        left = [stamp for stamp in self.left_screen if stamp >= t_crash]

        start_log_path = Path(str(self.shell_log) + ".host-start.log")
        start_log_text = (start_log_path.read_text(encoding="utf-8", errors="replace")
                          if start_log_path.exists() else "")

        def after_crash(stamp: object) -> float | None:
            return round((int(stamp) - t_crash) / 1e6, 1) if stamp else None

        listing = subprocess.run(["tasklist", "/FI", f"PID eq {self.child_pid}", "/NH"],
                                 capture_output=True, text=True, check=False).stdout
        self.results["ui_crash"] = {
            "when": when, "after_s": float(after or 0), "error": crash.get("error"),
            "host_reports": crash.get("reported"),
            "traceback_written_ms": next((r.get("ms") for r in records
                                          if r.get("kind") == "ui_crash_traceback"), None),
            "shown_before_the_crash": any(r["t"] < t_crash
                                          for r in self.shell("handoff_to_legacy")),
            "show_asked_ms_before_crash": (round((t_crash - asked_show) / 1e6, 1)
                                           if asked_show else None),
            "shell_heard_ms": after_crash(heard.get("t")),
            "shell_state_when_heard": heard.get("state"),
            "textual_stopped_ms": stopped.get("ms_after_crash"),
            "ending_screen": bool(ending), "ending_from": ending.get("from"),
            "shell_took_terminal_for_it": ending.get("took_terminal"),
            "ending_logged_ms": after_crash(ending.get("t")),
            "ending_seen_on_terminal_ms": after_crash(seen_ending),
            "console_modes_seen_at_ending": ending.get("seen"),
            "console_modes_set_at_ending": ending.get("set"),
            "retaken_after_textual_stopped": len(self.shell("ending_retaken")),
            "run_returned_ms": returned.get("ms_after_crash"),
            "host_writes_dropped_after_stop": returned.get("dropped_after_stop"),
            "host_gone_ms": after_crash(gone.get("t")),
            "shell_gone_ms": after_crash(shell_exit.get("t")),
            "alternate_screen_left_ms": [after_crash(stamp) for stamp in left][:4],
            "shell_code": shell_exit.get("code"), "host_code": shell_exit.get("host_code"),
            "killed_after_crash": shell_exit.get("killed_after_crash"),
            "shell_said_crashed": any("the application's UI crashed" in line for line in lines),
            "error_on_screen": any(str(crash.get("error")) in line for line in lines),
            "log_lines_shown": shown.get("lines_shown"),
            "lines_in_start_log": shown.get("lines_in_start_log"),
            # Rich titles the box of a frame's variables "locals".
            "local_variables_in_start_log": ("locals \u2500" in start_log_text
                                             if start_log_path.exists() else None),
            "plain_traceback_in_start_log": ("The UI crashed (an exception nothing handled)"
                                             in start_log_text),
            "screen_after": [no_paths(line)[:170] for line in lines][-18:],
            "screen_samples_while_ending": samples,
            "lines_not_the_shells_while_ending": len(foreign),
            "lines_not_the_shells_examples": list(foreign)[:6],
            "lines_not_the_shells_samples_first_last_s": [foreign[line] for line in
                                                          list(foreign)[:6]],
            "last_sample_with_such_a_line_s": max((seen[2] for seen in foreign.values()),
                                                  default=None),
            "keys_typed_while_ending": typed,
            # The shell's own count at its exit; a key typed later than that
            # stays in the console's buffer for whoever reads next.
            "keys_read_while_ending": (shell_exit.get("keys_by_state") or {}).get("ENDING"),
            "ctrl_c_typed_while_ending": len(sent_ctrl_c),
            "ctrl_c_typed_ms": [after_crash(stamp) for stamp in sent_ctrl_c],
            "end_signals_sent_by_shell": shell_exit.get("end_signals_sent"),
            "host_on_ctrl_c": [str(r.get("did")) for r in records
                               if r.get("kind") == "ctrl_c_signal" and r["t"] >= t_crash],
            "console_modes_at_start": [start["orig_in"], start["orig_out"]],
            "console_modes_at_shell_exit": shell_exit.get("modes"),
            "console_modes_after": modes_after,
            "console_modes_as_at_start": modes_after == [start["orig_in"], start["orig_out"]],
            "host_log_after": [str(r.get("kind")) for r in records if r.get("t", 0) >= t_crash
                               and r.get("kind") not in ("stats", "key", "poll")][:12],
            "host_left_running": str(self.child_pid) in listing,
        }

    def scenario_quitleg(self) -> None:
        self.boot()
        self.to_legacy()
        time.sleep(0.5)
        self.type("\x11", pace=0)  # ctrl+q, Textual's quit binding
        self.finish()

    def run(self) -> int:
        code = 0
        try:
            getattr(self, f"scenario_{self.args.scenario}")()
        except StepFailed as failure:
            self.results["failed"] = str(failure)
            code = 1
        finally:
            self.results["bytes_out"] = self.bytes_out
            self.results["pyte_feed_errors"] = self.feed_errors
            self.results["shell_ticks_stopped_records"] = len(self.shell("child_ticks_stopped"))
            self.results["shell_max_tick_gap_ms"] = self.shell_stats().get("max_tick_gap_ms")
            self.kill_tree()
            (self.dir / "results.json").write_text(json.dumps(self.results, indent=2),
                                                   encoding="utf-8")
        print(json.dumps(self.results, indent=2))
        return code


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--shell-exe", default=None, help="the ratatui shell; default is the stub")
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--shell-first", action="store_true",
                        help="ADR-385 Q8: the shell draws first; the host starts hidden")
    parser.add_argument("--terminal-answers", default="none",
                        choices=["none", "plain", "sixel", "kitty"],
                        help="which terminal this harness plays when it is asked about images")
    parser.add_argument("--start-keys", action="store_true",
                        help="shell first: type a key per sample while the host starts")
    parser.add_argument("--raw-out", action="store_true",
                        help="keep every chunk written to the terminal (terminal-out.jsonl)")
    parser.add_argument("--sample-every", type=float, default=0.25)
    parser.add_argument("--start-only", action="store_true",
                        help="start: quit once the host has attached")
    parser.add_argument("--stop-at", default="1.0",
                        help="startstop: seconds after the host's start, or 'ask' "
                             "(while the shell asks the terminal)")
    parser.add_argument("--stop-how", default="typed",
                        choices=["typed", "q", "sent", "typed-twice"])
    parser.add_argument("--second-after", type=float, default=1.0,
                        help="typed-twice: seconds between the two Ctrl+C")
    parser.add_argument("--scenario", default="main",
                        choices=["freeze", "main", "quitleg", "latekeys", "start",
                                 "startstop", "startfail", "startloss", "uicrash",
                                 "firstshow"])
    parser.add_argument("--before-show", type=float, default=0.0,
                        help="firstshow: seconds between the host's first report and the l")
    parser.add_argument("--shown-for", type=float, default=1.0,
                        help="uicrash, hidden: seconds on screen before the hide")
    parser.add_argument("--end-keys", type=int, default=0,
                        help="uicrash: keys to type while the shell shows the crash")
    parser.add_argument("--end-ctrlc", type=int, default=0,
                        help="uicrash: Ctrl+C presses while the shell shows the crash")
    parser.add_argument("--end-ctrlc-at", type=float, default=1.0,
                        help="uicrash: seconds into that screen for the first Ctrl+C")
    parser.add_argument("--late", default=None, choices=["forward", "drop", "deliver"],
                        help="what the legacy UI does with keys it reads after the return key")
    parser.add_argument("--burst", type=int, default=10, help="latekeys: keys per cycle")
    parser.add_argument("--bounces", type=int, default=4, help="latekeys: late-l cases")
    parser.add_argument("--escapes", type=int, default=3, help="latekeys: lone-escape cases")
    parser.add_argument("--floods", type=int, default=3, help="latekeys: arrow floods")
    parser.add_argument("--flood", type=int, default=150, help="latekeys: arrows per flood")
    parser.add_argument("--switch-rounds", type=int, default=2,
                        help="latekeys: rounds of three arrow-at-the-switch cases")
    parser.add_argument("--guard", default="driver", choices=["none", "batch", "driver", "both"])
    parser.add_argument("--quit-mode", default="resume", choices=["resume", "direct"])
    parser.add_argument("--child", default="minimal")
    parser.add_argument("--child-args", default=str(SPIKE / "child_min.py"),
                        help="child argv after the interpreter, separated by |")
    parser.add_argument("--cwd", default=None)
    parser.add_argument("--env", action="append")
    parser.add_argument("--real-marker", default="")
    parser.add_argument("--hold", type=float, default=20.0)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--ahead-cycles", type=int, default=10)
    parser.add_argument("--keys", type=int, default=50)
    parser.add_argument("--boot-timeout", type=float, default=60.0)
    parser.add_argument("--step-timeout", type=float, default=20.0)
    parser.add_argument("--key-wait", type=float, default=5.0,
                        help="latekeys: seconds to wait for typed keys to be logged")
    parser.add_argument("--resize-on-resume", action="store_true")
    args = parser.parse_args()
    args.allow_exit = False
    if args.scenario in ("startstop", "startloss", "uicrash"):
        # A waiting process in front that lets Ctrl+C signals through, as a
        # window started by hand does.
        args.root_wrapper = "ctrl-c"
    return Harness(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
