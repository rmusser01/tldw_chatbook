"""Drive the handoff spike under a Windows pseudo-terminal (ConPTY) and measure it.

Run with an interpreter that has pywinpty and pyte:

    python harness_conpty.py --python <project python> --out <dir> --scenario main --guard driver

Scenarios:
    freeze   hold the child hidden and report whether its event loop keeps running
    main     long hidden hold, key routing, resize, N handoff cycles, type-ahead, quit from shell
    quitleg  hand over to the legacy UI and quit from there
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import pyte
from winpty import PtyProcess

SPIKE = Path(__file__).resolve().parent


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
        self.bytes_out = 0
        self.pending: list[str] = []
        self.feed_errors = 0
        self.proc: PtyProcess | None = None
        self.results: dict[str, object] = {
            "label": args.label, "scenario": args.scenario, "guard": args.guard,
            "quit_mode": args.quit_mode, "child": args.child,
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
        for item in self.args.env or []:
            key, _, value = item.partition("=")
            env[key] = value
        child_cmd = [self.args.python, "-u", *self.args.child_args.split("|")]
        if self.args.shell_exe:
            argv = [self.args.shell_exe, str(self.shell_log), "--", *child_cmd]
        else:
            argv = [self.args.python, "-u", str(SPIKE / "shell_stub.py"), str(self.shell_log),
                    "--", *child_cmd]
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
            with self.lock:
                self.bytes_out += len(data)
                if (self.args.real_marker or "TEXTUAL-LEGACY") in data:
                    self.legacy_text.append(now)
                if "SHELL-STUB" in data:
                    self.shell_text.append(now)
                # Parsed lazily in screen_text(): parsing here would slow the
                # read loop and push back on the programs under test.
                self.pending.append(data)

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
        took = self.wait(lambda: self.shell("took_terminal"), self.args.boot_timeout,
                         "the shell to take the terminal after the child's first hide")
        self.results["boot_to_shell_ms"] = round((took[0]["t"] - self.t_spawn) / 1e6, 1)
        hello = self.shell("hello")
        self.results["hello"] = {k: hello[0].get(k) for k in
                                 ("boot_ms", "guard", "quit_mode", "textual", "driver", "app",
                                  "pid")}
        self.child_pid = hello[0].get("pid")
        start = self.shell("start")[0]
        self.results["shell"] = start.get("shell", "python-stub")
        self.results["console_modes"] = {"orig_in": start["orig_in"], "orig_out": start["orig_out"],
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
        shell_total = self.shell_stats().get("keys", 0)
        child_total = self.child_stats().get("keys", 0)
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
            "modes_found_equal_released": seen_modes == {(modes["orig_in"], modes["orig_out"])},
        }
        self.results["key_routing"] = {
            "typed_to_shell": typed_shell, "typed_to_legacy": typed_child,
            "type_ahead_sent": ahead_sent,
            "total_sent": typed_shell + typed_child + ahead_sent,
            "shell_received": shell_total, "legacy_received": child_total,
            "total_received": shell_total + child_total,
            "lost": typed_shell + typed_child + ahead_sent - shell_total - child_total,
            "legacy_keys_while_suspended": self.child_stats().get("keys_while_suspended"),
            "legacy_keys_swallowed": self.child_stats().get("swallowed"),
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
    parser.add_argument("--scenario", default="main", choices=["freeze", "main", "quitleg"])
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
    parser.add_argument("--resize-on-resume", action="store_true")
    args = parser.parse_args()
    args.allow_exit = False
    return Harness(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
