"""Drive the ratatui Console view through the same streamed turn and measure it.

The client (``shell-rs/src/bin/console.rs``) owns the terminal and starts
``child_host.py``, the headless engine behind a loopback channel. No Textual
application runs. The turn is the one ``live_turn.py`` and ``floor_turn.py``
run: a short warm-up, then a 400-word reply at 20 words a second.

Run with the interpreter that has pywinpty, pyte and psutil:

    python client_turn.py --python <project python> --client-exe <console.exe> \
        --profile <private profile dir> --out <dir> --label <name>
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time

import psutil

from harness_conpty import SPIKE, StepFailed, load
from live_turn import SENTINEL, LiveHarness, first_words


def stage_times(sent: list[int], trace: dict) -> dict:
    """How long each word of a reply spent between one stage and the next.

    ``sent`` holds the provider's send time for each word; ``trace`` is the
    host's record (``child_host.py --trace``). A word counts as past a stage
    once the stage has handled its last character.
    """
    def running(marks: list, size) -> list[tuple[int, int]]:
        total, out = 0, []
        for mark in marks:
            total += size(mark)
            out.append((mark[0], total))
        return out

    stages = {
        "http_line": running(trace["http"], lambda mark: mark[1]),
        "gate_in": running(trace["gate"], lambda mark: mark[1]),
        "gate_out": running(trace["gate"], lambda mark: mark[2]),
        "host_sent": [(mark[0], mark[1] + mark[2]) for mark in trace["emit"]],
    }

    def when(stage: list[tuple[int, int]], chars: int) -> int | None:
        return next((t for t, total in stage if total >= chars), None)

    names = ["provider_to_http_line", "http_line_to_gate", "held_by_gate", "gate_to_host_sent"]
    rows, total = [], 0
    for index, t_sent in enumerate(sent):
        total += len(f"w{index} ")
        times = [t_sent] + [when(stage, total - 1) for stage in stages.values()]
        if None in times:
            continue
        rows.append([(later - earlier) / 1e6 for earlier, later in zip(times, times[1:])]
                    + [(times[-1] - times[0]) / 1e6])
    if not rows:
        return {"words": 0}

    def spread(column: int) -> dict:
        values = [row[column] for row in rows]
        return {"mean": round(statistics.fmean(values), 1),
                "median": round(statistics.median(values), 1),
                "max": round(max(values), 1)}

    arrivals = [mark[0] for mark in trace["http"]]
    groups = 1 + sum(1 for earlier, later in zip(arrivals, arrivals[1:])
                     if later - earlier > 5_000_000)
    return {
        "words": len(rows),
        "library": trace.get("library"),
        "http_lines": len(arrivals),
        "http_arrival_groups": groups,  # lines less than 5 ms apart count as one arrival
        "first_word_ms": dict(zip(names + ["provider_to_host_sent"],
                                  [round(value, 1) for value in rows[0]])),
        "all_words_ms": {name: spread(column)
                         for column, name in enumerate(names + ["provider_to_host_sent"])},
    }


class ClientHarness(LiveHarness):
    def client(self, kind: str) -> list[dict]:
        return [r for r in load(self.shell_log) if r.get("kind") == kind]

    def host(self, kind: str) -> list[dict]:
        return [r for r in load(self.child_log) if r.get("kind") == kind]

    @staticmethod
    def cpu(pid: int) -> float:
        times = psutil.Process(pid).cpu_times()
        return times.user + times.system

    def client_counters(self) -> dict:
        records = self.client("stats")
        return records[-1] if records else {}

    def boot_client(self) -> None:
        url = self.start_provider()
        child = [str(SPIKE / "child_host.py"), "--profile", self.args.profile,
                 "--provider-url", url]
        if self.args.delta_interval is not None:
            child += ["--delta-interval", str(self.args.delta_interval)]
        if self.args.trace:
            child.append("--trace")
        child += sum((["--set", item] for item in self.args.set), [])
        self.args.child_args = "|".join(child)
        self.spawn()
        first = self.wait(lambda: "RATATUI-CONSOLE" in self.screen_text() and time.time_ns(), 30,
                          "the client's first frame")
        ready = self.wait(lambda: self.client("ready"), self.args.boot_timeout,
                          "the host to be ready for a turn")[0]
        self.wait(lambda: "RATATUI-CONSOLE ready" in self.screen_text(), 10,
                  "the ready status on screen")
        start = self.client("start")[0]
        self.client_pid = start["pid"]
        self.host_pid = self.host("start")[0]["pid"]
        self.child_pid = self.host_pid
        host_ready = self.host("ready")[0]
        self.results.update({
            "launch_to_first_frame_ms": round((first - self.t_spawn) / 1e6, 1),
            "launch_to_ready_ms": round((ready["t"] - self.t_spawn) / 1e6, 1),
            "size": start["size"],
            "host": {k: host_ready.get(k) for k in
                     ("modules", "textual_modules", "textual_app_loaded", "delta_interval")},
            "machine_cpu_percent_at_boot": psutil.cpu_percent(interval=1.0),
        })

    def turn(self, prompt: str, profiled: bool = False) -> dict:
        windows = self.windows if profiled else None
        phases: dict[str, dict] = {}
        request_no = len(self.provider("post")) + 1
        last_line = f"{SENTINEL}-{request_no}"
        turns = len(self.host("turn_done"))
        psutil.cpu_percent(interval=None)
        marks = {"start": (self.cpu(self.host_pid), self.cpu(self.client_pid))}
        before = self.client_counters()
        shown_before = first_words(self.screen_text())

        if windows:
            windows.open("type", self.host_pid)
        self.type(prompt, pace=0.01)
        self.wait(lambda: prompt in self.screen_text(), 10, "the typed prompt on screen")
        time.sleep(0.5)
        self.shot("typed")
        marks["typed"] = (self.cpu(self.host_pid), self.cpu(self.client_pid))
        if windows:
            phases["type"] = windows.close()
            windows.open("send", self.host_pid)
        sent = time.time_ns()
        self.type("\r", pace=0)
        post = self.wait(lambda: len(self.provider("post")) >= request_no
                         and self.provider("post")[request_no - 1], self.args.send_timeout,
                         "the provider to receive the request")
        marks["at_provider"] = (self.cpu(self.host_pid), self.cpu(self.client_pid))
        if windows:
            phases["send"] = windows.close()
            windows.open("stream", self.host_pid, stacks=True)
        first = self.wait(lambda: self.provider_first(request_no), 60,
                          "the provider to start the reply")
        t_first = self.wait(lambda: first_words(self.screen_text()) > shown_before
                            and time.time_ns(), 60, "the reply's first word on screen")
        done = self.wait(lambda: self.provider_done(request_no), 180,
                         "the provider to finish the reply")
        marks["provider_done"] = (self.cpu(self.host_pid), self.cpu(self.client_pid))
        load_percent = psutil.cpu_percent(interval=None)
        if windows:
            phases["stream"] = windows.close()
        last_word = f"w{11 if '[short]' in prompt else self.args.tokens - 1}"
        t_last = self.wait(lambda: (last_line in self.screen_text()
                                    and last_word in self.screen_text()) and time.time_ns(), 120,
                           "the reply's last line on screen")
        t_status = self.wait(lambda: "RATATUI-CONSOLE done" in self.screen_text()
                             and time.time_ns(), 60, "the done status on screen")
        finished = self.wait(lambda: len(self.host("turn_done")) > turns
                             and self.host("turn_done")[turns], 60,
                             "the host to report the turn finished")
        marks["settled"] = (self.cpu(self.host_pid), self.cpu(self.client_pid))
        time.sleep(0.4)  # one more of the client's 250 ms counter records
        after = self.client_counters()

        def used(start: str, end: str) -> dict:
            return {"host": round(marks[end][0] - marks[start][0], 2),
                    "client": round(marks[end][1] - marks[start][1], 2)}

        words = self.client("first_words_drawn")
        words = words[turns] if len(words) > turns else None
        placeholder = self.client("first_delta_drawn")
        placeholder = placeholder[turns] if len(placeholder) > turns else None
        deltas = after.get("deltas", 0) - before.get("deltas", 0)
        shown_ms = after.get("delta_shown_ms_total", 0.0) - before.get("delta_shown_ms_total", 0.0)
        frames = after.get("frames", 0) - before.get("frames", 0)
        host_frames = after.get("host_frames", 0) - before.get("host_frames", 0)
        draw_us = after.get("draw_us_total", 0) - before.get("draw_us_total", 0)
        lag_ms = after.get("lag_ms_total", 0.0) - before.get("lag_ms_total", 0.0)
        result = {
            "enter_to_request_ms": round((post["t"] - sent) / 1e6, 1),
            "tools": post["tools"],
            "provider_seconds": round((done["t"] - first["t"]) / 1e9, 2),
            "provider_first_to_screen_ms": round((t_first - first["t"]) / 1e6, 1),
            "provider_done_to_last_line_ms": round((t_last - done["t"]) / 1e6, 1),
            "provider_done_to_done_status_ms": round((t_status - done["t"]) / 1e6, 1),
            "provider_done_to_turn_done_ms": round((finished["t"] - done["t"]) / 1e6, 1),
            "cpu_seconds": {
                "typing": used("start", "typed"),
                "send": used("typed", "at_provider"),
                "reply": used("at_provider", "provider_done"),
                "after_reply": used("provider_done", "settled"),
                "turn": used("start", "settled"),
            },
            "machine_cpu_percent": load_percent,
            "delta_events": finished["delta_events"], "delta_chars": finished["delta_chars"],
            "client": {
                "frames": frames,
                "draw_ms_total": round(draw_us / 1e3, 1),
                "draw_ms_mean": round(draw_us / 1e3 / frames, 2) if frames else None,
                "draw_ms_max_so_far": round(after.get("draw_us_max", 0) / 1e3, 2),
                "host_frames": host_frames,
                "host_to_client_ms_mean": round(lag_ms / host_frames, 2) if host_frames else None,
                "host_to_client_ms_max_so_far": round(after.get("lag_ms_max", 0.0), 2),
                "delta_sent_to_drawn_ms_mean": round(shown_ms / deltas, 2) if deltas else None,
                "delta_sent_to_drawn_ms_max_so_far": round(after.get("delta_shown_ms_max", 0.0), 2),
            },
            # Where the first word's delay went: the engine, then the client.
            "first_words": words and {
                "provider_first_to_host_sent_ms": round((words["t_host"] - first["t"]) / 1e6, 1),
                "host_sent_to_drawn_ms": round(words["ms_after_host"], 2),
            },
            "first_delta": placeholder and {
                "chars": placeholder.get("chars"), "preview": placeholder.get("preview"),
                "provider_first_to_host_sent_ms": round(
                    (placeholder["t_host"] - first["t"]) / 1e6, 1),
            },
        }
        if windows:
            self.results["profile"] = phases
            self.results["main_thread"] = self.host("start")[0].get("main_thread")
        if self.args.trace:
            marks = self.wait(lambda: len(self.host("trace")) > turns
                              and self.host("trace")[turns], 10, "the host's trace record")
            result["trace"] = stage_times(done.get("chunk_t") or [], marks)
        return result

    def idle(self) -> dict:
        psutil.cpu_percent(interval=None)
        host, client = self.cpu(self.host_pid), self.cpu(self.client_pid)
        time.sleep(self.args.idle_hold)
        return {"seconds": self.args.idle_hold,
                "host_cpu_seconds": round(self.cpu(self.host_pid) - host, 2),
                "client_cpu_seconds": round(self.cpu(self.client_pid) - client, 2),
                "machine_cpu_percent": psutil.cpu_percent(interval=None)}

    def quit_client(self) -> None:
        assert self.proc is not None
        self.args.allow_exit = True
        self.type("\x11", pace=0)  # ctrl+q
        exit_record = self.wait(lambda: self.client("exit"), 60, "the client's exit record")[-1]
        deadline = time.monotonic() + 10
        while self.proc.isalive() and time.monotonic() < deadline:
            time.sleep(0.05)
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {self.host_pid}", "/NH"],
                                 capture_output=True, text=True, check=False).stdout
        self.results["exit"] = {
            "client_alive_after": self.proc.isalive(),
            "client_code": exit_record["code"],
            "child_code": exit_record["child_code"],
            "host_exit_logged": bool(self.host("exit")),
            "host_process_left_running": str(self.host_pid) in listing,
        }
        self.results["client_totals"] = {k: exit_record.get(k) for k in
                                         ("frames", "draw_us_total", "draw_us_max", "keys",
                                          "host_frames", "deltas", "chars", "lag_ms_max")}
        rows = (self.host("messages") or [{"value": []}])[0]["value"]
        self.results["saved"] = {
            "messages": len(rows),
            "replies_with_last_line": sum(1 for row in rows if SENTINEL in row["tail"]),
            "longest_reply_chars": max((row["chars"] for row in rows), default=0),
        }
        sent = (self.host("exit") or [{}])[0]
        self.results["channel"] = {"frames_sent": sent.get("frames_sent"),
                                   "bytes_sent": sent.get("bytes_sent")}

    def run(self) -> int:
        code = 0
        try:
            self.boot_client()
            self.shot("ready")
            self.results["warmup"] = self.turn("[short] warm up")
            time.sleep(3.0)
            self.shot("after-warmup")
            self.results["stream"] = self.turn("long reply please", profiled=True)
            self.results["stream"]["words"] = self.args.tokens
            text = self.shot("final")
            self.results["final_screen"] = {
                "last_word": f"w{self.args.tokens - 1}" in text,
                "last_line": f"{SENTINEL}-2" in text,
            }
            time.sleep(3.0)
            self.results["idle"] = self.idle()
            self.results["rss_mb"] = {
                "host": round(psutil.Process(self.host_pid).memory_info().rss / 1e6, 1),
                "client": round(psutil.Process(self.client_pid).memory_info().rss / 1e6, 1),
            }
            self.quit_client()
        except (StepFailed, psutil.Error) as failure:
            self.results["failed"] = str(failure)
            code = 1
        finally:
            self.results["bytes_out"] = self.bytes_out
            self.results["pyte_feed_errors"] = self.feed_errors
            self.kill_tree()
            self.stop_provider()
            (self.dir / "results.json").write_text(json.dumps(self.results, indent=2),
                                                   encoding="utf-8")
        print(json.dumps(self.results, indent=2))
        return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--client-exe", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--delta-interval", type=float, default=None,
                        help="seconds between the host's delta scans; the engine's own is 0.5")
    parser.add_argument("--idle-hold", type=float, default=20.0)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--phases", action="store_true",
                        help="record the host's CPU per stretch and per thread")
    parser.add_argument("--py-spy", default=None,
                        help="py-spy executable: also sample the host's stacks during the reply")
    parser.add_argument("--py-spy-mode", default="idle", choices=["idle", "gil"])
    parser.add_argument("--trace", action="store_true",
                        help="time the reply's text at each stage inside the host")
    parser.add_argument("--provider-nodelay", action="store_true",
                        help="the provider stand-in sets TCP_NODELAY")
    parser.add_argument("--provider-chunked", action="store_true",
                        help="the provider stand-in streams with chunked transfer encoding")
    parser.add_argument("--env", action="append")
    parser.add_argument("--boot-timeout", type=float, default=240.0)
    parser.add_argument("--send-timeout", type=float, default=60.0)
    args = parser.parse_args()
    args.shell_exe = args.client_exe
    args.scenario, args.child, args.child_args = "client", "host", ""
    args.guard, args.quit_mode, args.resize_on_resume = "both", "resume", False
    args.tool_name, args.cwd, args.real_marker = "", None, "RATATUI-CONSOLE"
    args.allow_exit = False
    return ClientHarness(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
