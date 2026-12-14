"""Drive the real Chatbook app through a streaming turn across terminal handoffs.

Run with the interpreter that has pywinpty and pyte:

    python live_turn.py --python <project python> --shell-exe <shell-rs.exe> \
        --profile <private profile dir> --out <dir> --label <name> --scenario stream

Scenarios:
    look      boot, show the app, send one short turn, print the screens (no handoff)
    idle      no turn running: the app's CPU use on screen and hidden
    visible   one streamed turn with the app on screen throughout (the control)
    stream    one streamed turn; the app is hidden and shown again while it streams,
              and is hidden when the stream ends
    approval  a turn whose tool call needs approval; the app is hidden while it waits
    lateenter a draft is in the composer; the user presses the return key and at once
              Enter. With --late deliver (Textual's own behaviour) the hidden app gets
              that Enter; with --late forward the shell does.
    shellloss the shell is ended, with no warning, while a reply streams (ADR-385 rule 2):
              how long until the application is gone, and what it left. The app is on
              screen at that moment, or hidden with --hide-first.
    sigint    a Ctrl+C is sent as a signal, on purpose, while a reply streams. The
              application answers with its own rule (a bounded graceful exit) and
              the shell ends when it has. On screen, or hidden with --hide-first.
    ctrlcflood  Ctrl+C written every 4 ms across switches, toward the shell and
              toward the application: does any arrive as a signal, and where do
              the keys go. --env HANDOFF_PROCESSED_BETWEEN=1 is the control.
    bootsigint  Ctrl+C is typed before the first screen, at a chosen moment of the
              application's start (--signal-after child+3, init+0.5, driver+1: seconds
              after the host started, after it began to build the app, after Textual
              took the terminal). --signal-how sent sends a signal whatever the mode.
    startagain  a second start on the profile of an interrupted one (same --profile):
              the application comes up, takes a turn and saves it.
              Does the application leave by itself, how long does the shell wait, and
              what is left in the profile.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

import hand_check
from harness_conpty import SPIKE, Harness, StepFailed, load, no_paths, summarize
from profile_window import ProfileWindows

SENTINEL = "STREAM-END-7F3A"
FIRST_WORD = re.compile(r"\bw0\b")
KEYS = {"enter": "\r", "tab": "\t", "alt+a": "\x1ba"}


def first_words(text: str) -> int:
    """How many replies on screen show their first word."""
    return len(FIRST_WORD.findall(text))


class LiveHarness(Harness):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.stub_log = self.dir / "provider.jsonl"
        self.port_file = self.dir / "provider.port"
        for path in (self.stub_log, self.port_file):
            if path.exists():
                path.unlink()
        self.stub: subprocess.Popen | None = None
        self.shots: list[dict] = []
        self.windows = (ProfileWindows(self.dir, args.py_spy, args.py_spy_mode)
                        if args.phases or args.py_spy else None)

    # -- provider stand-in
    def start_provider(self) -> str:
        argv = [sys.executable, "-u", str(SPIKE / "stub_provider.py"), "--log", str(self.stub_log),
                "--port-file", str(self.port_file), "--tokens", str(self.args.tokens),
                "--interval", str(self.args.interval)]
        if self.args.tool_name:
            argv += ["--tool-name", self.args.tool_name, "--tool-args", self.args.tool_args,
                     "--tool-delay", str(self.args.tool_delay)]
        if getattr(self.args, "provider_nodelay", False):
            argv.append("--nodelay")
        if getattr(self.args, "provider_chunked", False):
            argv.append("--chunked")
        self.results["provider_chunked"] = bool(getattr(self.args, "provider_chunked", False))
        if getattr(self.args, "trace", False):
            argv.append("--log-chunks")
        self.results["provider_nodelay"] = bool(getattr(self.args, "provider_nodelay", False))
        self.stub = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.port_file.exists() and self.port_file.read_text().strip():
                return f"http://127.0.0.1:{self.port_file.read_text().strip()}"
            time.sleep(0.05)
        raise StepFailed("the provider stand-in did not start")

    def provider(self, kind: str) -> list[dict]:
        return [record for record in load(self.stub_log) if record.get("kind") == kind]

    def stop_provider(self) -> None:
        if self.stub is not None and self.stub.poll() is None:
            self.stub.kill()

    # -- observations
    def shot(self, name: str) -> str:
        text = self.screen_text()
        self.shots.append({"name": name, "t": time.time_ns(), "text": text})
        (self.dir / f"screen-{len(self.shots):02d}-{name}.txt").write_text(text, encoding="utf-8")
        return text

    def child_cpu(self) -> float | None:
        try:
            times = psutil.Process(self.child_pid).cpu_times()
        except (psutil.Error, TypeError):
            return None
        return times.user + times.system

    def show_app(self) -> dict:
        """Ask the shell for the legacy UI; do not rely on a text marker."""
        before = len(self.shell("handoff_to_legacy"))
        sent = time.time_ns()
        self.type("l", pace=0)
        record = self.wait(lambda: len(self.shell("handoff_to_legacy")) > before
                           and self.shell("handoff_to_legacy")[before],
                           self.args.step_timeout, "the app to report shown")
        seen = self.wait(lambda: self.first_after(self.legacy_text, sent), 30,
                         "the app's own text in the terminal output")
        return {"sent": sent, "internal_ms": record["total_ms"],
                "resume_ms": record["child_resume_ms"],
                "observed_ms": round((seen - sent) / 1e6, 1), "size": record.get("size")}

    def child_window(self, start: int, end: int) -> dict:
        """What the app's own log says about a stretch of time (nanosecond stamps)."""
        stats = [r for r in load(self.child_log) if r.get("kind") == "stats"]
        inside = [r for r in stats if start <= r["t"] <= end]
        gaps = [(b["t"] - a["t"]) / 1e6 for a, b in zip(inside, inside[1:])]
        if not inside:
            return {"records": 0}
        first, last = inside[0], inside[-1]
        return {
            "records": len(inside),
            "seconds": round((last["t"] - first["t"]) / 1e9, 2),
            "ticks": last["n"] - first["n"],
            "poll_ticks": (last["poll_ticks"] - first["poll_ticks"]
                           if "poll_ticks" in first else None),
            "max_report_gap_ms": round(max(gaps), 1) if gaps else None,  # nominal 250
            "writes_held_back": last["dropped_writes"] - first["dropped_writes"],
            "after_refresh_callbacks": (last["after_refresh_while_hidden"]
                                        - first["after_refresh_while_hidden"]),
            "rss_mb": last.get("rss_mb"),
        }

    def focused_after(self, stamp: int) -> str | None:
        """The app's focused widget id, from a report made after ``stamp``."""
        def newer() -> dict | None:
            stats = self.child_stats()
            return stats if stats and stats["t"] > stamp + 150_000_000 else None

        return self.wait(newer, 15, "a fresh report from the app").get("focus")

    def focus_control(self, widget_id: str) -> list[str | None]:
        """Alt+A opens the pending approval; Tab until the wanted control has focus."""
        stamp = time.time_ns()
        self.type(KEYS["alt+a"], pace=0)
        trail = [self.focused_after(stamp)]
        while not str(trail[-1] or "").startswith(widget_id):
            if len(trail) > 8:
                raise StepFailed(f"could not reach {widget_id} by Tab; focus went {trail}")
            stamp = time.time_ns()
            self.type(KEYS["tab"], pace=0)
            trail.append(self.focused_after(stamp))
        return trail

    def provider_done(self, request_no: int) -> dict | None:
        return next((r for r in self.provider("done") if r.get("n") == request_no), None)

    def words_sent(self, request_no: int) -> int:
        return max((r["sent"] for r in self.provider("progress") if r.get("n") == request_no),
                   default=0)

    def provider_first(self, request_no: int) -> dict | None:
        return next((r for r in self.provider("first_chunk") if r.get("n") == request_no), None)

    def warm_up(self) -> None:
        """One short turn first: the first send on a new profile pays one-time costs."""
        before = len(self.provider("post"))
        self.results["warmup_send"] = self.send_prompt("[short] warm up")
        done = self.wait(lambda: self.provider_done(before + 1), 120,
                         "the provider to finish the warm-up reply")
        self.wait_screen(f"{SENTINEL}-{before + 1}", 120,
                         "the warm-up reply's last line on screen")
        self.results["warmup_done_to_last_line_ms"] = round((time.time_ns() - done["t"]) / 1e6, 1)
        time.sleep(3.0)
        self.shot("after-warmup")

    def check_database(self, needle: str) -> dict:
        """After the app has exited, read what it saved (read-only)."""
        import sqlite3

        root = Path(self.args.profile)
        found = list(root.rglob("tldw_chatbook_ChaChaNotes.db"))
        if not found:
            return {"database": None}
        connection = sqlite3.connect(f"file:{found[0].as_posix()}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                "select sender, length(content), content from messages order by rowid").fetchall()
            notes = connection.execute("select title from notes where deleted = 0").fetchall()
        finally:
            connection.close()
        replies = [row for row in rows if row[0] != "user"]
        return {
            "messages": len(rows),
            "replies_with_last_line": sum(1 for row in replies if SENTINEL in (row[2] or "")),
            "longest_reply_chars": max((row[1] or 0 for row in replies), default=0),
            "reply_has_needle": any(needle in (row[2] or "") for row in replies),
            "notes": [title for (title,) in notes],
        }

    def hide_app(self) -> dict:
        step = self.to_shell()
        return {"sent": step["sent"], "internal_ms": step["internal_ms"],
                "suspend_ms": step["suspend_ms"], "observed_ms": step["observed_ms"]}

    def wait_screen(self, needle: str, timeout: float, what: str) -> str:
        self.wait(lambda: needle in self.screen_text(), timeout, what)
        return self.screen_text()

    def send_prompt(self, text: str, before_enter=None) -> dict:
        """Type a prompt, press Enter, and wait until the provider has the request."""
        before = len(self.provider("post"))
        self.type(text, pace=0.01)
        time.sleep(0.5)
        self.shot("typed")
        if before_enter is not None:
            before_enter()
        sent = time.time_ns()
        self.type("\r", pace=0)
        post = self.wait(lambda: len(self.provider("post")) > before
                         and self.provider("post")[before],
                         self.args.send_timeout, "the provider to receive the request")
        return {"sent": sent, "enter_to_request_ms": round((post["t"] - sent) / 1e6, 1),
                "stream": post["stream"], "tools": post["tools"], "messages": post["messages"]}

    def app_args(self) -> None:
        url = self.start_provider()
        self.args.child_args = "|".join([str(SPIKE / "child_full.py"), "--profile",
                                         self.args.profile, "--provider-url", url,
                                         *sum((["--set", item] for item in self.args.set), [])])
        self.results["child"] = "full-app"

    def boot_app(self) -> None:
        self.app_args()
        self.boot()
        self.results["boot_to_shell_ms_note"] = "spawn to the shell owning the terminal"

    def quit_from_shell(self) -> None:
        self.type("q", pace=0)
        self.finish()

    # -- scenarios
    def scenario_look(self) -> None:
        self.boot_app()
        self.results["show"] = self.show_app()
        time.sleep(self.args.settle)
        self.shot("shown")
        self.results["send"] = self.send_prompt("hello there")
        time.sleep(2.0)
        self.shot("streaming")
        self.wait(lambda: self.provider("done"), 120, "the provider to finish the stream")
        time.sleep(2.0)
        self.shot("after-stream")
        self.results["sentinel_on_screen"] = SENTINEL in self.screen_text()
        self.results["hide"] = self.hide_app()
        self.quit_from_shell()

    def _start(self) -> None:
        self.boot_app()
        self.results["machine_cpu_percent_at_boot"] = psutil.cpu_percent(interval=1.0)
        self.results["first_show"] = self.show_app()
        time.sleep(self.args.settle)
        self.shot("shown")
        self.warm_up()

    def _streamed_turn(self, hide: bool) -> None:
        self._start()
        last_word = f"w{self.args.tokens - 1} "
        request_no = len(self.provider("post")) + 1
        last_line = f"{SENTINEL}-{request_no}"
        psutil.cpu_percent(interval=None)
        cpu_before = self.child_cpu()
        phases: dict[str, dict] = {}
        windows = self.windows

        def at_enter() -> None:
            if windows:
                phases["type"] = windows.close()
                windows.open("send", self.child_pid)

        shown_before = first_words(self.screen_text())
        if windows:
            windows.open("type", self.child_pid)
        self.results["send"] = self.send_prompt("long reply please", before_enter=at_enter)
        if windows:
            phases["send"] = windows.close()
        first = self.wait(lambda: self.provider_first(request_no), 60,
                          "the provider to start the reply")
        cycles: list[dict] = []
        visible = True
        t_last_hide = 0
        if hide:
            if self.args.max_cycles:
                time.sleep(self.args.visible_hold)
            # Come and go for the first part of the reply, then leave and stay
            # away, so that the reply ends while the app is hidden.
            while (self.provider_done(request_no) is None and len(cycles) < self.args.max_cycles
                   and self.words_sent(request_no) < self.args.cycle_until * self.args.tokens):
                away = self.hide_app()
                visible = False
                t_hidden = time.time_ns()
                time.sleep(self.args.hidden_hold)
                if self.provider_done(request_no) is not None:
                    cycles.append({"hide": away,
                                   "hidden": self.child_window(t_hidden, time.time_ns())})
                    break
                hidden = self.child_window(t_hidden, time.time_ns())
                back = self.show_app()
                visible = True
                cycles.append({"hide": away, "hidden": hidden, "show": back})
                time.sleep(self.args.visible_hold)
            if visible and self.provider_done(request_no) is None:
                cycles.append({"hide": self.hide_app()})
                visible = False
                t_last_hide = time.time_ns()
        if windows:
            windows.open("stream", self.child_pid, stacks=True)
        if not hide:
            try:
                t_first = self.wait(lambda: first_words(self.screen_text()) > shown_before
                                    and time.time_ns(), 30, "the reply's first word on screen")
                self.results["provider_first_to_screen_ms"] = round(
                    (t_first - first["t"]) / 1e6, 1)
            except StepFailed:
                self.results["provider_first_to_screen_ms"] = None
        done = self.wait(lambda: self.provider_done(request_no), 180,
                         "the provider to finish the reply")
        if t_last_hide:
            self.results["hidden_until_stream_end"] = self.child_window(t_last_hide, done["t"])
        cpu_after = self.child_cpu()
        if windows:
            phases["stream"] = windows.close()
            self.results["profile"] = phases
            self.results["main_thread"] = next(
                (r.get("main_thread") for r in load(self.child_log) if r.get("kind") == "start"),
                None)
        stream_s = (done["t"] - first["t"]) / 1e9
        self.results["stream"] = {
            "provider_seconds": round(stream_s, 2),
            "words": self.args.tokens,
            "app_cpu_seconds": (round(cpu_after - cpu_before, 2)
                                if cpu_before is not None and cpu_after is not None else None),
            "machine_cpu_percent": psutil.cpu_percent(interval=None),
            "app_window": self.child_window(first["t"], done["t"]),
        }
        self.results["cycles"] = cycles
        if hide:
            self.results["hidden_when_stream_ended"] = not visible
            self.results["handoffs_during_stream"] = {
                "to_shell_ms": summarize([c["hide"]["observed_ms"] for c in cycles]),
                "to_app_ms": summarize([c["show"]["observed_ms"] for c in cycles if "show" in c]),
            }
            if not visible and self.args.no_return:
                # Never show the app again: quit from the shell while hidden.
                time.sleep(self.args.after_done_hold)
                self.results["poll"] = [r for r in load(self.child_log) if r.get("kind") == "poll"]
                self.results["returned"] = False
                self.quit_from_shell()
                self.results["saved"] = self.check_database(last_word.strip())
                return
            if not visible:
                t_wait = time.time_ns()
                time.sleep(self.args.after_done_hold)
                self.results["hidden_after_stream_end"] = self.child_window(t_wait, time.time_ns())
                back = self.show_app()
                self.results["show_after_stream_end"] = back
                t_last = self.wait(lambda: (last_line in self.screen_text() and last_word in
                                            self.screen_text()) and time.time_ns(), 120,
                                   "the reply's last line on screen after the return")
                self.results["return_to_last_line_ms"] = round((t_last - back["sent"]) / 1e6, 1)
                visible = True
        else:
            t_last = self.wait(lambda: (last_line in self.screen_text() and last_word in
                                        self.screen_text()) and time.time_ns(), 120,
                               "the reply's last line on screen")
            self.results["provider_done_to_last_line_ms"] = round((t_last - done["t"]) / 1e6, 1)
        time.sleep(3.0)
        text = self.shot("final")
        self.results["final_screen"] = {
            "last_word": last_word.strip() in text, "last_line": last_line in text,
            "still_says_streaming": "Streaming" in text,
        }
        self.results["poll"] = [r for r in load(self.child_log) if r.get("kind") == "poll"]
        self.results["hide_before_quit"] = self.hide_app()
        self.quit_from_shell()
        self.results["saved"] = self.check_database(last_word.strip())

    def scenario_idle(self) -> None:
        """The app's own cost with no turn running: on screen, hidden, on screen."""
        self._start()
        idle: dict[str, dict] = {}
        for name, hidden in (("visible", False), ("hidden", True), ("visible_again", False)):
            if hidden:
                self.hide_app()
            start = time.time_ns()
            cpu_before = self.child_cpu()
            psutil.cpu_percent(interval=None)
            time.sleep(self.args.idle_hold)
            cpu_after = self.child_cpu()
            idle[name] = {
                "seconds": self.args.idle_hold,
                "app_cpu_seconds": (round(cpu_after - cpu_before, 2)
                                    if cpu_before is not None and cpu_after is not None else None),
                "machine_cpu_percent": psutil.cpu_percent(interval=None),
                "app": self.child_window(start, time.time_ns()),
            }
            if hidden:
                self.show_app()
        self.results["idle"] = idle
        self.results["hide_before_quit"] = self.hide_app()
        self.quit_from_shell()

    def scenario_visible(self) -> None:
        self._streamed_turn(hide=False)

    def scenario_stream(self) -> None:
        self._streamed_turn(hide=True)

    def scenario_approval(self) -> None:
        self._start()
        request_no = len(self.provider("post")) + 1
        self.results["send"] = self.send_prompt("please save a note")
        self.results["tool_offered"] = self.args.tool_name in self.results["send"]["tools"]
        if self.args.hide_first:
            # Leave before the call arrives: the approval is raised while hidden.
            self.results["hide"] = self.hide_app()
        called = self.wait(lambda: self.provider_done(request_no), 120,
                           "the provider to send the tool call")
        if not self.args.hide_first:
            time.sleep(4.0)
            text = self.shot("card-before-hide")
            self.results["card_before_hide"] = self.args.card_text in text
            self.results["hide"] = self.hide_app()
        t_hidden = time.time_ns()
        time.sleep(self.args.pending_hold)
        self.results["pending_while_hidden"] = {
            "seconds_since_call": round((time.time_ns() - called["t"]) / 1e9, 1),
            "provider_requests": len(self.provider("post")),
            "run_still_waiting": len(self.provider("post")) == request_no,
            "app": self.child_window(t_hidden, time.time_ns()),
        }
        back = self.show_app()
        self.results["show"] = back
        t_card = self.wait(lambda: self.args.card_text in self.screen_text() and time.time_ns(),
                           60, "the approval card on screen after the return")
        self.results["return_to_card_ms"] = round((t_card - back["sent"]) / 1e6, 1)
        time.sleep(1.0)
        self.shot("card-after-return")
        if self.args.approve:
            trail = self.focus_control(self.args.approve_id)
            sent = time.time_ns()
            self.type(KEYS["enter"], pace=0)
            answer = self.wait(lambda: len(self.provider("post")) > request_no
                               and self.provider("post")[request_no], 60,
                               "the provider to receive the tool result")
            self.results["approve"] = {
                "focus_trail": trail,
                "approve_to_next_request_ms": round((answer["t"] - sent) / 1e6, 1),
                "tool_result_sent": answer["has_tool_result"],
            }
            self.wait(lambda: self.provider_done(request_no + 1), 60,
                      "the provider to finish the closing reply")
            self.wait_screen(f"{SENTINEL}-{request_no + 1}", 60,
                             "the closing reply's last line on screen")
        time.sleep(2.0)
        self.shot("final")
        self.results["poll"] = [r for r in load(self.child_log) if r.get("kind") == "poll"]
        self.results["hide_before_quit"] = self.hide_app()
        self.quit_from_shell()
        self.results["saved"] = self.check_database(SENTINEL)

    def scenario_lateenter(self) -> None:
        self._start()
        posts = len(self.provider("post"))
        draft = "[short] late enter draft"
        self.type(draft, pace=0.01)
        time.sleep(0.5)
        self.results["draft_on_screen_before"] = draft in self.shot("draft-typed")
        key_index = len(self.shell("key"))
        hand_index = len(self.shell("handoff_to_shell"))
        child_index = len(self.child_keys())
        assert self.proc is not None
        sent = time.time_ns()
        self.proc.write("\x02")
        self.proc.write("\r")
        record = self.wait(lambda: len(self.shell("handoff_to_shell")) > hand_index
                           and self.shell("handoff_to_shell")[hand_index],
                           self.args.step_timeout, "the shell to retake the terminal")
        # Long enough for a send to reach the provider (0.6 to 3 s when warm).
        time.sleep(self.args.late_hold)
        got = self.shell("key")[key_index:]
        child_keys = self.child_keys()[child_index:]
        requests_hidden = len(self.provider("post")) - posts
        self.results["late_enter"] = {
            "mode": self.child_stats().get("late"),
            "typed": ["ctrl+b", "enter"],
            "provider_requests_while_hidden": requests_hidden,
            "shell_saw": [key["key"] for key in got],
            "shell_sources": [key["src"] for key in got],
            "reached_app_ui": [r["key"] for r in child_keys if r.get("where") == "ui"
                               and r["key"] != "ctrl+b"],
            "app_read_late": [r["key"] for r in child_keys
                              if r.get("where") in ("late", "drained", "held")],
            "return_ms": round(record["total_ms"], 1),
            "suspend_ms": round(record["child_suspend_ms"], 1),
            "late_wait_ms": record.get("late_wait_ms"),
            "late_timed_out": record.get("late_timed_out"),
            "held_hidden_s": round((time.time_ns() - sent) / 1e9, 1),
        }
        self.results["show_after"] = self.show_app()
        time.sleep(self.args.settle)
        text = self.shot("after-return")
        self.results["late_enter"]["draft_still_in_composer"] = draft in text
        if requests_hidden == 0:
            # The draft must still be the user's to send.
            pressed = time.time_ns()
            self.type("\r", pace=0)
            post = self.wait(lambda: len(self.provider("post")) > posts
                             and self.provider("post")[posts],
                             self.args.send_timeout, "the provider to receive the draft")
            self.results["late_enter"]["enter_after_return_ms"] = round(
                (post["t"] - pressed) / 1e6, 1)
        self.wait(lambda: self.provider_done(posts + 1), 120, "the provider to finish the reply")
        time.sleep(3.0)
        self.shot("after-reply")
        self.results["hide_before_quit"] = self.hide_app()
        self.quit_from_shell()
        self.results["saved"] = self.check_database(SENTINEL)

    def scenario_shellloss(self) -> None:
        self._start()
        request_no = len(self.provider("post")) + 1
        self.results["send"] = self.send_prompt("long reply please")
        self.wait(lambda: self.provider_first(request_no), 60, "the provider to start the reply")
        time.sleep(self.args.visible_hold)
        if self.args.hide_first:
            self.results["hide"] = self.hide_app()
            time.sleep(self.args.hidden_hold)
        # The shell is not the pseudo-terminal's first process here (see
        # main): its process id is in its own start record.
        shell_pid = next(record.get("pid") for record in load(self.shell_log)
                         if record.get("kind") == "start")
        host, shell = psutil.Process(self.child_pid), psutil.Process(int(shell_pid))
        assert shell.name().lower().startswith("shell-rs"), shell.name()
        launcher = host.parent()
        cpu_before = self.child_cpu()
        words = self.words_sent(request_no)
        streaming = self.provider_done(request_no) is None
        self.shot("before-shell-ended")
        self.args.allow_exit = True
        started = time.perf_counter()
        shell.kill()  # TerminateProcess: the shell gets no chance to do anything
        gone_ms: dict[str, float | None] = {}
        exit_codes: dict[str, int | None] = {}
        for name, process in (("host", host), ("launcher", launcher)):
            try:
                if process is not None:
                    exit_codes[name] = process.wait(
                        timeout=max(0.1, 25.0 - (time.perf_counter() - started)))
                gone_ms[name] = round((time.perf_counter() - started) * 1000.0, 1)
            except psutil.TimeoutExpired:
                gone_ms[name] = None
        time.sleep(0.5)
        records = load(self.child_log)
        child = {record.get("kind"): record for record in records}
        lost, stopped = child.get("shell_lost", {}), child.get("stopped_after_shell_loss", {})
        after_loss = [str(record.get("kind")) for record in records
                      if lost and record.get("t", 0) >= lost.get("t", 0)
                      and record.get("kind") not in ("stats", "key")]
        self.results["shell_loss"] = {
            "app_was": "hidden" if self.args.hide_first else "on screen",
            "shell_was_the_pseudo_terminals_first_process": not self.args.root_wrapper,
            "reply_was_streaming": streaming, "words_sent_at_the_end": words,
            "of_words": self.args.tokens,
            "host_gone_ms": gone_ms.get("host"), "launcher_gone_ms": gone_ms.get("launcher"),
            "host_exit_code": exit_codes.get("host"),
            "launcher_exit_code": exit_codes.get("launcher"),
            "host_log_after_the_loss": after_loss,
            "run_raised": child.get("run_raised", {}).get("error"),
            "host_noticed_by": lost.get("how"),
            "terminal_back_first_ms": child.get("terminal_put_back_first", {}).get("ms"),
            "console_modes_then": child.get("terminal_put_back_first", {}).get("modes"),
            "host_stop_ms": stopped.get("stop_ms"),
            "terminal_restored_by_host": stopped.get("terminal_restored"),
            "console_modes_after": stopped.get("modes"),
            "console_modes_at_start": [self.results["console_modes"]["orig_in"],
                                       self.results["console_modes"]["orig_out"]],
            "ended_by_the_bound": "shell_lost_forced_exit" in child,
            "host_cpu_seconds_before": cpu_before,
            "screen_after": [line for line in self.screen_text().splitlines() if line.strip()][-6:],
        }
        if gone_ms.get("host") is None:
            # Not ours to leave behind: end the application this run started.
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.child_pid)],
                           capture_output=True, check=False)
        self.results["saved"] = self.check_database(SENTINEL)

    def _signals(self) -> dict:
        """Ctrl+C signals and keys, from the two programs' own logs."""
        shell_log, host_log = load(self.shell_log), load(self.child_log)
        shell_exit = next((r for r in reversed(shell_log) if r.get("kind") == "exit"), {})
        at_host = [r for r in host_log if r.get("kind") == "ctrl_c_signal"]
        return {
            "signals_at_shell": max(
                int(shell_exit.get("ctrl_c_signals") or 0),
                sum(int(r.get("count") or 0) for r in shell_log
                    if r.get("kind") == "ctrl_c_signal")),
            "signals_at_host": len(at_host),
            "host_did": [r.get("did") for r in at_host],
            "keys_at_shell": sum(1 for r in shell_log if r.get("kind") == "key"
                                 and r.get("key") == "ctrl+c"),
            "keys_at_app": sum(1 for r in host_log if r.get("kind") == "key"
                               and r.get("key") == "ctrl+c"
                               and r.get("where") in ("ui", "returned")),
            "between_in": next((r.get("between_in") for r in shell_log
                                if r.get("kind") == "start"), None),
        }

    def _session_end(self) -> dict:
        """How the session ended, from the shell's log."""
        shell_exit = (self.shell("exit") or [{}])[-1]
        after_child = (self.shell("after_child_exit") or [{}])[-1]
        modes = self.results["console_modes"]
        return {"shell_code": shell_exit.get("code"), "host_code": after_child.get("code"),
                "shell_state_then": shell_exit.get("restored_from"),
                "console_modes_after": shell_exit.get("modes"),
                "console_modes_as_at_start":
                    shell_exit.get("modes") == [modes["orig_in"], modes["orig_out"]]}

    def scenario_sigint(self) -> None:
        self._start()
        request_no = len(self.provider("post")) + 1
        self.results["send"] = self.send_prompt("long reply please")
        self.wait(lambda: self.provider_first(request_no), 60, "the provider to start the reply")
        time.sleep(self.args.visible_hold)
        if self.args.hide_first:
            self.results["hide"] = self.hide_app()
            time.sleep(self.args.hidden_hold)
        shell_pid = int(next(record.get("pid") for record in load(self.shell_log)
                             if record.get("kind") == "start"))
        host = psutil.Process(self.child_pid)
        launcher = host.parent()
        assert psutil.Process(shell_pid).name().lower().startswith("shell-rs")
        words = self.words_sent(request_no)
        streaming = self.provider_done(request_no) is None
        self.shot("before-signal")
        self.args.allow_exit = True
        watch = {"host": host.pid, "shell": shell_pid}
        if launcher is not None and launcher.pid != shell_pid:
            watch["launcher"] = launcher.pid
        # The application's own bound for a graceful exit is 120 s.
        sent = hand_check.signal_and_watch(shell_pid, watch, self.args.signal_times, 300.0, 130.0)
        time.sleep(0.5)
        records = load(self.child_log)
        first = next((r for r in records if r.get("kind") == "ctrl_c_signal"), None)
        self.results["signal"] = {
            "app_was": "hidden" if self.args.hide_first else "on screen",
            "reply_was_streaming": streaming, "words_sent_at_the_end": words,
            "of_words": self.args.tokens, **sent, **self._signals(), **self._session_end(),
            "host_log_after_the_signal": [
                str(r.get("kind")) for r in records
                if first and r.get("t", 0) >= first.get("t", 0)
                and r.get("kind") not in ("stats", "key")][:14],
            "run_raised": next((r.get("error") for r in records
                                if r.get("kind") == "run_raised"), None),
        }
        if (sent.get("gone_ms") or {}).get("host") is None:
            # Not ours to leave behind: end the application this run started.
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.child_pid)],
                           capture_output=True, check=False)
        self.results["saved"] = self.check_database(SENTINEL)

    def _profile_after(self) -> dict:
        """What an interrupted start left in the private profile (read-only)."""
        import sqlite3

        root = Path(self.args.profile)
        databases = []
        for found in sorted(root.rglob("*.db")):
            entry: dict[str, object] = {"name": found.name, "bytes": found.stat().st_size}
            for suffix in ("-wal", "-journal"):
                side = found.with_name(found.name + suffix)
                if side.exists():
                    entry[suffix.strip("-") + "_bytes"] = side.stat().st_size
            try:
                connection = sqlite3.connect(f"file:{found.as_posix()}?mode=ro", uri=True)
                try:
                    entry["integrity_check"] = connection.execute(
                        "pragma integrity_check").fetchone()[0]
                    entry["tables"] = connection.execute(
                        "select count(*) from sqlite_master where type = 'table'").fetchone()[0]
                finally:
                    connection.close()
            except sqlite3.Error as error:
                entry["error"] = str(error)[:120]
            databases.append(entry)
        said = []
        for log in sorted(root.rglob("*.log")):
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if "signal" in line.lower() or "KeyboardInterrupt" in line:
                    said.append(self._no_paths(line.split(" - ")[-1].split("|")[-1].strip())[:200])
        return {"databases": databases, "application_log_on_the_signal": said[-6:]}

    @staticmethod
    def _no_paths(line: str) -> str:
        return no_paths(line)

    def scenario_start(self) -> None:
        """Shell first: the application's start with the shell on screen, then
        a show, a turn that is saved, a hide and a quit (the start facts are
        recorded by ``boot``)."""
        if self.args.start_only:
            self.boot_app()
            time.sleep(1.0)
            self.shot("attached")
            self.results["screen_after_attach"] = [no_paths(line)[:120]
                                                   for line in self.foreign_lines()][:8]
            self.quit_from_shell()
            return
        self.scenario_startagain()

    def scenario_startfail(self) -> None:
        self.app_args()
        super().scenario_startfail()

    def scenario_startloss(self) -> None:
        """Shell first: the shell is ended while the full application starts
        (--stop-at: seconds after the host process began)."""
        self.app_args()
        super().scenario_startloss()
        records = load(self.child_log)
        began = next((r["t"] for r in records if r.get("kind") == "start"), None)
        names = {"app_entry": "its main entered", "app_init": "app build began",
                 "app_init_done": "app built", "run_enter": "run entered",
                 "driver_start_skipped": "Textual's start skipped", "hidden": "first report"}
        lost = next((r["t"] for r in records
                     if str(r.get("kind")).startswith("shell_lost")), None)
        result = self.results["shell_lost_at_start"]
        result["host_phases_s_after_it_began"] = {
            names[r["kind"]]: round((r["t"] - began) / 1e9, 2)
            for r in records if r.get("kind") in names and began is not None
            and (lost is None or r["t"] <= lost)}
        result["host_raised"] = next((str(r.get("error"))[:120] for r in records
                                      if r.get("kind") in ("entry_raised", "run_raised")), None)
        self.results["profile_after"] = self._profile_after()

    def scenario_uicrash(self) -> None:
        """The full application's UI crashes after its first report
        (--env HANDOFF_TEST_UI_CRASH=WHEN[:SECONDS])."""
        self.app_args()
        super().scenario_uicrash()
        records = load(self.child_log)
        crash = next((r["t"] for r in records if r.get("kind") == "ui_crashed"), None)
        names = {"ui_stopped": "Textual stopped", "run_returned": "run returned",
                 "exit_code_passed_on": "exit code passed on", "exit": "entry point left"}
        self.results["ui_crash"]["host_marks_ms_after_crash"] = {
            names[r["kind"]]: round((r["t"] - crash) / 1e6, 1)
            for r in records if r.get("kind") in names and crash is not None and r["t"] >= crash}
        self.results["profile_after"] = self._profile_after()

    def scenario_bootsigint(self) -> None:
        self.app_args()
        self.args.allow_exit = True
        self.spawn()

        def child(kind: str) -> list[dict]:
            return [r for r in load(self.child_log) if r.get("kind") == kind]

        # Marks of the application's start, in order. "entry": it begins its
        # own main (it installs its signal handlers there). "init" to
        # "initdone": it builds the app, where databases are made or migrated.
        # "driver": Textual has taken the terminal. "hello": first report.
        marks = {"shell": lambda: self.shell("start"), "child": lambda: child("start"),
                 "config": lambda: child("config_saved"), "entry": lambda: child("app_entry"),
                 "init": lambda: child("app_init"), "initdone": lambda: child("app_init_done"),
                 "run": lambda: child("run_enter"),
                 # Shell first: Textual's start is skipped until the first show.
                 "driver": lambda: child("driver_started") or child("driver_start_skipped"),
                 "hello": lambda: self.shell("hello")}
        mark, _, delay = self.args.signal_after.partition("+")
        self.wait(marks[mark], self.args.boot_timeout, f"the start mark '{mark}'")
        until = time.perf_counter() + float(delay or 0)
        while time.perf_counter() < until:
            time.sleep(0.001)
        start = self.shell("start")[0]
        self.results["console_modes"] = {"orig_in": start["orig_in"], "orig_out": start["orig_out"],
                                         "between_in": start.get("between_in")}
        shell_pid = int(start["pid"])
        watch = {"shell": shell_pid}
        started = child("start")
        if started:
            self.child_pid = int(started[0]["pid"])
            watch["host"] = self.child_pid
            launcher = psutil.Process(self.child_pid).parent()
            if launcher is not None and launcher.pid != shell_pid:
                watch["launcher"] = launcher.pid
        else:
            for process in psutil.Process(shell_pid).children():
                watch["launcher"] = process.pid
        handles = {role: hand_check.watch_handle(pid) for role, pid in watch.items()}
        modes_before = hand_check.console_modes_of(shell_pid)
        wall = time.time_ns()
        if self.args.signal_how == "sent":
            helper = hand_check.start_ctrl_c_signal(shell_pid)
            assert helper.stdout is not None
            report = json.loads(helper.stdout.readline() or "{}")
            sent = int((report.get("sent") or [time.perf_counter_ns()])[0])
        else:
            sent = time.perf_counter_ns()
            self.type("q" if self.args.signal_how == "q" else "\x03", pace=0)
        gone: dict[str, float] = {}
        lived_on = False
        second_ms = None
        foreign: dict[str, int] = {}
        next_look = time.perf_counter() + 0.25
        deadline = time.perf_counter() + 135.0  # the application's own bound is 120 s
        while len(gone) < len(handles) and time.perf_counter() < deadline:
            for role, handle in handles.items():
                if role not in gone and hand_check.ended_within(handle, 0):
                    gone[role] = round((time.perf_counter_ns() - sent) / 1e6, 1)
            since = (time.perf_counter_ns() - sent) / 1e9
            if (self.args.signal_how == "typed-twice" and second_ms is None
                    and since >= self.args.second_after):
                second_ms = round(since * 1000, 1)
                self.type("\x03", pace=0)
            if not gone and time.perf_counter() > next_look:
                next_look = time.perf_counter() + 0.25
                if self.shell_first:
                    lines = self.foreign_lines()
                    if not self.shell("child_exited"):  # the shell's screen was still up
                        for line in lines:
                            foreign.setdefault(no_paths(line)[:160], 1)
                    if self.attached() and not self.shell("stop_at_start"):
                        lived_on = True
                        break
                elif self.shell("took_terminal"):
                    lived_on = True  # the start went on to the shell's first screen
                    break
            time.sleep(0.0005)
        quit_ms: dict[str, float] = {}
        if lived_on:
            time.sleep(1.0)
            self.shot("lived-on")
            asked = time.perf_counter_ns()
            self.type("q", pace=0)
            until = time.perf_counter() + 60.0
            while len(quit_ms) < len(handles) and time.perf_counter() < until:
                for role, handle in handles.items():
                    if role not in quit_ms and hand_check.ended_within(handle, 0):
                        quit_ms[role] = round((time.perf_counter_ns() - asked) / 1e6, 1)
                time.sleep(0.001)
        for handle in handles.values():
            if handle is not None:
                hand_check.KERNEL32.CloseHandle(hand_check.wintypes.HANDLE(handle))
        time.sleep(0.8)
        self.shot("after")
        shell_log, records = load(self.shell_log), load(self.child_log)
        shell_exit = next((r for r in reversed(shell_log) if r.get("kind") == "exit"), {})
        after_child = next((r for r in reversed(shell_log)
                            if r.get("kind") == "after_child_exit"), {})
        waited = shell_exit.get("waited_ms")
        t0 = start["t"]
        phases = {}
        for name, kind, source in (
                ("host started", "start", records), ("imports done", "config_saved", records),
                ("its main entered", "app_entry", records), ("app build began", "app_init", records),
                ("app built", "app_init_done", records), ("run entered", "run_enter", records),
                ("Textual took the terminal", "driver_started", records),
                ("Textual's start skipped", "driver_start_skipped", records),
                ("first report", "hello", shell_log),
                ("host attached", "host_attached", shell_log),
                ("shell took the terminal", "took_terminal", shell_log)):
            stamp = next((r["t"] for r in source if r.get("kind") == kind), None)
            if stamp is not None:
                phases[name] = round((stamp - t0) / 1e9, 2)
        telling = ("Traceback", "KeyboardInterrupt", "SystemExit", "shell-rs:", "Error",
                   "signal", "Signal")
        lines = [line for line in self.screen_text().splitlines() if line.strip()]
        signals = self._signals()
        self.results["boot_signal"] = {
            "after_mark": self.args.signal_after, "how": self.args.signal_how,
            "s_after_the_shell_started": round((wall - t0) / 1e9, 2),
            "start_phases_s": phases,
            "console_modes_just_before": modes_before,
            "processed_input_was_on": None if not modes_before or modes_before[0] is None
            else bool(modes_before[0] & 0x1),
            "signals_at_shell": signals["signals_at_shell"],
            "signals_at_host_after_run": signals["signals_at_host"],
            "host_did": signals["host_did"],
            "ctrl_c_keys_at_app": signals["keys_at_app"],
            "ctrl_c_keys_at_shell": signals["keys_at_shell"],
            "start_went_on": lived_on,
            "gone_ms": {role: gone.get(role) for role in watch},
            "gone_ms_after_q": {role: quit_ms.get(role) for role in watch} if lived_on else None,
            "shell_ended_why": next((r.get("why") for r in shell_log
                                     if r.get("kind") == "ended_at_boot"), None),
            # Shell first: how the shell came to stop the start, and what it did.
            "shell_first": self.shell_first,
            "second_ctrl_c_at_ms": second_ms,
            "stop_records": [{k: r.get(k) for k in ("why", "signal_sent", "signals_sent")}
                             for r in shell_log if r.get("kind") == "stop_at_start"],
            "signals_sent_by_shell": shell_exit.get("stop_signals_sent"),
            "stopped_at_start": shell_exit.get("stopped_at_start"),
            "lines_not_the_shells_before_the_end": len(foreign) if self.shell_first else None,
            "lines_not_the_shells_examples": list(foreign)[:6],
            "terminal_questions_on_the_wire": {k: len(v) for k, v in self.questions.items()},
            "shell_said": [no_paths(line[line.index("shell-rs:"):])[:200] for line in lines
                           if "shell-rs:" in line][-2:],
            "shell_code": shell_exit.get("code"),
            "host_code": shell_exit.get("host_code", after_child.get("code")),
            "host_left_by_itself": shell_exit.get("host_left_by_itself"),
            "shell_waited_ms": None if waited is None else round(waited, 1),
            "console_modes_after": shell_exit.get("modes"),
            "console_modes_as_at_start":
                shell_exit.get("modes") == [start["orig_in"], start["orig_out"]],
            "host_log_after": [str(r.get("kind")) for r in records
                               if r.get("t", 0) >= wall
                               and r.get("kind") not in ("stats", "key", "poll")][:12],
            "host_main_raised": next((self._no_paths(str(r.get("error")))[:200] for r in records
                                      if r.get("kind") in ("entry_raised", "run_raised")), None),
            "screen_lines_after": len(lines),
            "screen_said": [self._no_paths(line.strip())[:160] for line in lines
                            if any(word in line for word in telling)][-8:],
            **self._profile_after(),
        }
        left = [role for role in watch if role not in gone and role not in quit_ms]
        self.results["boot_signal"]["left_running"] = left
        if left and self.child_pid:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.child_pid)],
                           capture_output=True, check=False)

    def scenario_startagain(self) -> None:
        """A second start on a profile whose first start was interrupted: does
        the application come up, take a turn and save it?"""
        self.boot_app()
        self.results["show"] = self.show_app()
        time.sleep(self.args.settle)
        self.shot("shown")
        self.results["send"] = self.send_prompt("hello there")
        self.wait(lambda: self.provider("done"), 120, "the provider to finish the stream")
        time.sleep(2.0)
        self.shot("after-stream")
        self.results["sentinel_on_screen"] = SENTINEL in self.screen_text()
        self.results["hide"] = self.hide_app()
        self.quit_from_shell()
        self.results["saved"] = self.check_database(SENTINEL)
        self.results["profile_after"] = self._profile_after()
        self.results["session_end"] = self._session_end()

    def _host_marks(self, name: str, index: int = 0) -> dict:
        """What the host laid out and rendered in one stretch (its "marks")."""
        found = [r for r in load(self.child_log)
                 if r.get("kind") == "marks" and r.get("name") == name]
        if len(found) <= index:
            return {}
        record = found[index]
        marks = record.get("marks") or []
        at = {m[0]: m[1] for m in reversed(marks) if len(m) == 2}
        work = [m for m in marks if len(m) == 4]
        first_frame = next((m for m in work if m[0] == "frame"), None)
        return {
            **{k: record.get(k) for k in
               ("closed", "ms", "cpu_ms", "frames", "frame_ms", "layouts", "layout_ms",
                "paint_ms", "first_frame", "never_shown", "held_early", "screen",
                "frames_before", "layouts_before", "frame_ms_before", "layout_ms_before",
                "dropped_before_first_show", "dropped_chars_before_first_show")},
            "at_ms": at,
            "first_frame_at_ms": first_frame and [first_frame[1], first_frame[2], first_frame[3]],
            "longest": sorted(([m[2], m[0], m[1], m[3]] for m in work), reverse=True)[:6],
        }

    def scenario_firstshow(self) -> None:
        """Shell first: the application's first show, and a second one.

        ``--before-show`` seconds pass between the host's first report and the
        ``l``; the terminal is watched for that long. Then a hide, a second
        show (a repaint: the comparison), a turn that is saved, and a quit.
        """
        self.boot_app()
        self.results["machine_cpu_percent_at_boot"] = psutil.cpu_percent(interval=None)
        cpu_at_report = self.child_cpu()
        reported = time.time_ns()
        until_prepared = bool(self.args.until_prepared)
        if self.shell_first and self.args.before_show > 0:
            self.results["while_hidden"] = self.watch_hidden(
                self.args.before_show,
                stop=(lambda: self.shell("host_prepared")) if until_prepared else None)
        elif self.args.before_show > 0:
            time.sleep(self.args.before_show)
        if self.args.resize_hidden:
            # The window changes size while the host is hidden: the screen it
            # prepared was laid out for the size the shell told it at the start.
            columns, _, rows = self.args.resize_hidden.partition("x")
            self.resize(int(rows), int(columns))
            time.sleep(1.0)
        cpu_before_show = self.child_cpu()
        asked = time.time_ns()
        first = self.show_app()
        time.sleep(3.0)
        cpu_after_show = self.child_cpu()
        self.shot("shown")
        records = load(self.child_log)
        prepared = next((r for r in records if r.get("kind") == "first_frame_prepared"), None)
        heard = next(iter(self.shell("host_prepared")), None)
        released = next((r for r in records if r.get("kind") == "console_stream_released"), None)
        started = next((r for r in records if r.get("kind") == "driver_started"), None)
        hello = next((r for r in records if r.get("kind") == "host_start_facts"), None)
        self.results["first_show"] = {
            **first,
            "before_show_s": self.args.before_show,
            "first_frame_mode": self.env_set("HANDOFF_FIRST_FRAME") or "settled",  # the host's default
            # Textual's driver start, on the host's clock, after the key.
            "textual_started_ms": started and round((started["t"] - asked) / 1e6, 1),
            "host_cpu_s_report_to_key": (None if None in (cpu_at_report, cpu_before_show)
                                         else round(cpu_before_show - cpu_at_report, 2)),
            "host_cpu_s_key_to_3s_after": (None if None in (cpu_before_show, cpu_after_show)
                                           else round(cpu_after_show - cpu_before_show, 2)),
            "mount_to_key_s": hello and round((asked - hello["t"]) / 1e9, 2),
            "report_to_key_s": round((asked - reported) / 1e9, 2),
            "until_prepared": until_prepared,
            # The host's first report to its word that the first screen is made.
            "shell_heard_prepared_after_report_ms": heard and round(
                (heard["t"] - self.shell("host_attached")[0]["t"]) / 1e6, 1),
            "prepared_before_the_key": bool(heard) and heard["t"] <= asked,
            "resized_while_hidden": self.args.resize_hidden or None,
            "image_writes_before_the_show": self.image_writes_between(0, asked),
            "console_stream": prepared and prepared.get("console_stream"),
            "console_stream_released": released and {k: released.get(k)
                                                     for k in ("writes", "chars")},
            "screen_size_then": [self.cols, self.rows],
            "prepared": prepared and {k: prepared.get(k) for k in
                                      ("mode", "ended", "ms", "frames", "frames_in_all",
                                       "layouts_in_all", "frame_ms", "layout_ms", "paint_ms",
                                       "dropped",
                                       "dropped_chars", "screen")},
            "host_before": self._host_marks("start"),
            "host": self._host_marks("show"),
        }
        self.results["hide"] = self.hide_app()
        time.sleep(2.0)
        second = self.show_app()
        time.sleep(3.0)
        self.results["second_show"] = {**second, "host": self._host_marks("show", 1)}
        self.results["send"] = self.send_prompt("hello there")
        self.wait(lambda: self.provider("done"), 120, "the provider to finish the stream")
        time.sleep(2.0)
        self.shot("after-stream")
        self.results["sentinel_on_screen"] = SENTINEL in self.screen_text()
        self.results["hide_2"] = self.hide_app()
        self.quit_from_shell()
        self.results["saved"] = self.check_database(SENTINEL)
        self.results["profile_after"] = self._profile_after()
        self.results["session_end"] = self._session_end()

    def scenario_ctrlcflood(self) -> None:
        self._start()
        self.args.allow_exit = True

        def ended() -> bool:
            return bool(self.shell("exit")) or not self.proc.isalive()

        written = {"toward_shell": 0, "toward_app": 0}
        survived, ended_in = 0, None
        try:
            for number in range(1, self.args.flood_rounds + 1):
                ended_in = f"round {number}, toward the shell"
                before = len(self.shell("handoff_to_shell"))
                self.type("\x02", pace=0)
                for _ in range(40):
                    self.type("\x03", pace=0)
                    written["toward_shell"] += 1
                    time.sleep(0.004)
                self.wait(lambda: len(self.shell("handoff_to_shell")) > before or ended(),
                          self.args.step_timeout, "the shell, or the end")
                time.sleep(0.8)
                if ended():
                    break
                ended_in = f"round {number}, toward the application"
                before = len(self.shell("handoff_to_legacy"))
                self.type("l", pace=0)
                for _ in range(20):
                    self.type("\x03", pace=0)
                    written["toward_app"] += 1
                    time.sleep(0.004)
                self.wait(lambda: len(self.shell("handoff_to_legacy")) > before or ended(),
                          self.args.step_timeout, "the application, or the end")
                time.sleep(1.2)
                if ended():
                    break
                survived, ended_in = number, None
        except StepFailed as failure:
            self.results["flood_stopped_by"] = str(failure)[:300]
        time.sleep(1.0)
        stats = self.child_stats()
        self.results["flood"] = {
            "rounds": self.args.flood_rounds, "rounds_survived": survived, "ended_in": ended_in,
            "ctrl_c_written": written, **self._signals(),
            "app_max_loop_gap_ms": stats.get("max_gap_ms"),
        }
        if ended():
            self.results["flood"].update(self._session_end())
            self.results["flood"]["host_left_running"] = psutil.pid_exists(self.child_pid or 0)
            return
        self.results["hide"] = self.hide_app()
        self.quit_from_shell()

    def run(self) -> int:
        try:
            code = super().run()
        finally:
            self.stop_provider()
        return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--shell-exe", default=None)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--scenario", default="look",
                        choices=["look", "idle", "visible", "stream", "approval", "lateenter",
                                 "sigint", "ctrlcflood", "bootsigint", "startagain",
                                 "shellloss", "start", "startfail", "startloss", "uicrash",
                                 "firstshow"])
    parser.add_argument("--shown-for", type=float, default=1.0,
                        help="uicrash, hidden: seconds on screen before the hide")
    parser.add_argument("--end-keys", type=int, default=0,
                        help="uicrash: keys to type while the shell shows the crash")
    parser.add_argument("--end-ctrlc", type=int, default=0,
                        help="uicrash: Ctrl+C presses while the shell shows the crash")
    parser.add_argument("--end-ctrlc-at", type=float, default=1.0,
                        help="uicrash: seconds into that screen for the first Ctrl+C")
    parser.add_argument("--late", default=None, choices=["forward", "drop", "deliver"],
                        help="what the app does with keys it reads after the return key")
    parser.add_argument("--late-hold", type=float, default=8.0,
                        help="lateenter: seconds hidden after the late Enter")
    parser.add_argument("--idle-hold", type=float, default=20.0)
    parser.add_argument("--guard", default="both", choices=["none", "batch", "driver", "both"])
    parser.add_argument("--quit-mode", default="resume", choices=["resume", "direct"])
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--tool-name", default="")
    parser.add_argument("--tool-args", default="{}")
    parser.add_argument("--tool-delay", type=float, default=0.0)
    parser.add_argument("--provider-chunked", action="store_true",
                        help="the provider stand-in streams with chunked transfer encoding")
    parser.add_argument("--provider-nodelay", action="store_true")
    parser.add_argument("--hide-first", action="store_true",
                        help="approval: leave for the shell before the tool call arrives; "
                             "shellloss: the app is hidden when the shell is ended")
    parser.add_argument("--pending-hold", type=float, default=30.0)
    parser.add_argument("--card-text", default="Allow once")
    parser.add_argument("--approve", action="store_true",
                        help="approval: after the return, allow the call from the keyboard")
    parser.add_argument("--approve-id", default="approval-fast-approve",
                        help="start of the widget id of the card's Allow once button")
    parser.add_argument("--visible-hold", type=float, default=1.5)
    parser.add_argument("--hidden-hold", type=float, default=2.0)
    parser.add_argument("--after-done-hold", type=float, default=3.0)
    parser.add_argument("--max-cycles", type=int, default=12,
                        help="stream: 0 hides the app for the whole reply")
    parser.add_argument("--cycle-until", type=float, default=0.55,
                        help="stream: share of the reply during which the app comes and goes")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--no-return", action="store_true",
                        help="after a reply that ended hidden, quit without showing the app")
    parser.add_argument("--phases", action="store_true",
                        help="record CPU per phase and per thread for the long turn")
    parser.add_argument("--py-spy", default=None,
                        help="py-spy executable: also sample stacks while the reply streams")
    parser.add_argument("--py-spy-mode", default="idle", choices=["idle", "gil"])
    parser.add_argument("--env", action="append")
    parser.add_argument("--signal-times", type=int, default=1,
                        help="sigint: 2 sends a second signal 300 ms after the first")
    parser.add_argument("--flood-rounds", type=int, default=5)
    parser.add_argument("--signal-after", default="init+1",
                        help="bootsigint: a start mark (shell, child, config, entry, init, "
                             "initdone, run, driver, hello), plus seconds")
    parser.add_argument("--signal-how", default="typed",
                        choices=["typed", "sent", "typed-twice", "q"],
                        help="bootsigint: Ctrl+C written as a key press (twice, for the "
                             "application's hard exit), or sent as a signal; q: the shell's "
                             "other stop key (shell first)")
    parser.add_argument("--stop-at", default="3.0",
                        help="startloss: seconds after the host process began")
    parser.add_argument("--raw-out", action="store_true",
                        help="keep every chunk written to the terminal, with its time")
    parser.add_argument("--start-only", action="store_true",
                        help="start: quit once the host has attached")
    parser.add_argument("--second-after", type=float, default=1.0,
                        help="typed-twice: seconds between the two Ctrl+C")
    parser.add_argument("--shell-first", action="store_true",
                        help="ADR-385 Q8: the shell draws first; the host starts hidden")
    parser.add_argument("--terminal-answers", default="none",
                        choices=["none", "plain", "sixel", "kitty"],
                        help="which terminal this harness plays when it is asked about images")
    parser.add_argument("--start-keys", action="store_true",
                        help="shell first: type a key per sample while the host starts")
    parser.add_argument("--sample-every", type=float, default=0.5)
    parser.add_argument("--no-root-wrapper", action="store_true",
                        help="shellloss: start the shell as the pseudo-terminal's first process")
    parser.add_argument("--before-show", type=float, default=0.0,
                        help="firstshow: seconds between the host's first report and the l")
    parser.add_argument("--until-prepared", action="store_true",
                        help="firstshow: press l as soon as the host says its first screen "
                             "is made (--before-show is then the longest wait)")
    parser.add_argument("--resize-hidden", default="",
                        help="firstshow: COLSxROWS, resize the window before the first show")
    parser.add_argument("--settle", type=float, default=6.0)
    parser.add_argument("--boot-timeout", type=float, default=240.0)
    parser.add_argument("--step-timeout", type=float, default=60.0)
    parser.add_argument("--send-timeout", type=float, default=60.0)
    args = parser.parse_args()
    args.allow_exit = False
    args.child = "full-app"
    args.child_args = ""
    args.cwd = None
    args.real_marker = "Console"  # on the app's tab bar and header, never in the shell's frame
    args.resize_on_resume = False
    # shellloss: a waiting process in front of the shell, so that ending the
    # shell does not close the console (--no-root-wrapper shows what that does).
    args.root_wrapper = args.scenario == "shellloss" and not args.no_root_wrapper
    if args.scenario in ("sigint", "ctrlcflood", "bootsigint", "startloss", "uicrash"):
        # A waiting process in front that lets Ctrl+C signals through, as a
        # window started by hand does; and the logs of every key.
        args.root_wrapper = "ctrl-c"
        args.env = [*(args.env or []), "HANDOFF_KEYLOG=1"]
    if args.scenario == "bootsigint" and not any(
            item.startswith("HANDOFF_BOOT_EXIT_WAIT_S=") for item in args.env or []):
        # The shell waits for the host's own exit as long as the application's
        # own bound allows (120 s by default), not the spike's 5 s.
        args.env = [*(args.env or []), "HANDOFF_BOOT_EXIT_WAIT_S=120"]
    if args.scenario in ("shellloss", "startloss") and not any(
            item.startswith("HANDOFF_SHELL_LOSS_EXIT_S=") for item in args.env or []):
        # ADR-385 rule 2: the host's bound is the shutdown bound the
        # application already has (120 s by default), not the spike's 5 s.
        args.env = [*(args.env or []), "HANDOFF_SHELL_LOSS_EXIT_S=120"]
    harness = LiveHarness(args)
    return harness.run()


if __name__ == "__main__":
    raise SystemExit(main())
