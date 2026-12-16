"""Measure the streamed turn with no terminal UI at all (the floor).

Runs ``child_headless.py`` against the same provider stand-in and measures
the same window as ``live_turn.py``: from handing the prompt over to the
provider's last word. No pseudo-terminal is involved.

    python floor_turn.py --python <project python> --profile <private profile dir> \
        --out <dir> --label <name>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

from harness_conpty import SPIKE, load
from profile_window import ProfileWindows

SENTINEL = "STREAM-END-7F3A"


class Failed(RuntimeError):
    pass


class Floor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dir = Path(args.out) / args.label
        self.dir.mkdir(parents=True, exist_ok=True)
        self.child_log = self.dir / "child.jsonl"
        self.stub_log = self.dir / "provider.jsonl"
        self.port_file = self.dir / "provider.port"
        for path in (self.child_log, self.stub_log, self.port_file):
            if path.exists():
                path.unlink()
        self.results: dict[str, object] = {"label": args.label, "scenario": "headless",
                                           "child": "headless-engine"}
        self.stub: subprocess.Popen | None = None
        self.child: subprocess.Popen | None = None
        self.pid: int | None = None
        self.windows = (ProfileWindows(self.dir, args.py_spy, args.py_spy_mode)
                        if args.phases or args.py_spy else None)

    def child_records(self, kind: str) -> list[dict]:
        return [r for r in load(self.child_log) if r.get("kind") == kind]

    def provider(self, kind: str, request_no: int | None = None) -> list[dict]:
        return [r for r in load(self.stub_log) if r.get("kind") == kind
                and (request_no is None or r.get("n") == request_no)]

    def wait(self, predicate, timeout: float, what: str):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            if self.child is not None and self.child.poll() is not None:
                break
            time.sleep(0.02)
        output = self.dir / "child.out"
        tail = output.read_text(encoding="utf-8", errors="replace")[-3000:] if output.exists() else ""
        raise Failed(f"timed out after {timeout}s waiting for {what}\n--- child output ---\n{tail}"
                     f"\n--- child log tail ---\n{json.dumps(load(self.child_log)[-5:])[:2000]}")

    def cpu(self) -> float:
        times = psutil.Process(self.pid).cpu_times()
        return times.user + times.system

    def kill_interpreter(self) -> None:
        """A venv launcher's interpreter is its child: stop that one too, if it is ours."""
        try:
            process = psutil.Process(self.pid)
            if any("child_headless.py" in part for part in process.cmdline()):
                process.kill()
        except (psutil.Error, TypeError, ValueError):
            pass

    def command(self, text: str) -> None:
        assert self.child is not None and self.child.stdin is not None
        self.child.stdin.write((text + "\n").encode("utf-8"))
        self.child.stdin.flush()

    def start(self) -> None:
        self.stub = subprocess.Popen(
            [sys.executable, "-u", str(SPIKE / "stub_provider.py"), "--log", str(self.stub_log),
             "--port-file", str(self.port_file), "--tokens", str(self.args.tokens),
             "--interval", str(self.args.interval)], stdin=subprocess.DEVNULL)
        self.wait(lambda: self.port_file.exists() and self.port_file.read_text().strip(), 15,
                  "the provider stand-in")
        url = f"http://127.0.0.1:{self.port_file.read_text().strip()}"
        output = open(self.dir / "child.out", "wb")
        spawned = time.time_ns()
        self.child = subprocess.Popen(
            [self.args.python, "-u", str(SPIKE / "child_headless.py"), "--profile",
             self.args.profile, "--provider-url", url, "--log", str(self.child_log)],
            stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT)
        ready = self.wait(lambda: self.child_records("ready"), self.args.boot_timeout,
                          "the headless engine to be ready")[0]
        self.pid = self.child_records("start")[0]["pid"]
        self.results["launch_to_ready_ms"] = round((ready["t"] - spawned) / 1e6, 1)
        self.results["ready"] = {k: ready.get(k) for k in
                                 ("modules", "textual_modules", "textual_app_loaded")}
        self.results["machine_cpu_percent_at_boot"] = psutil.cpu_percent(interval=1.0)

    def turn(self, prompt: str, profiled: bool = False) -> dict:
        windows = self.windows if profiled else None
        phases: dict[str, dict] = {}
        request_no = len(self.provider("post")) + 1
        turns = len(self.child_records("turn_done"))
        psutil.cpu_percent(interval=None)
        cpu_before = self.cpu()
        if windows:
            windows.open("send", self.pid)
        sent = time.time_ns()
        self.command(f"send {prompt}")
        post = self.wait(lambda: self.provider("post", request_no), 60,
                         "the provider to receive the request")[0]
        if windows:
            phases["send"] = windows.close()
            windows.open("stream", self.pid, stacks=True)
        first = self.wait(lambda: self.provider("first_chunk", request_no), 60,
                          "the provider to start the reply")[0]
        done = self.wait(lambda: self.provider("done", request_no), 180,
                         "the provider to finish the reply")[0]
        cpu_after = self.cpu()
        load_percent = psutil.cpu_percent(interval=None)
        if windows:
            phases["stream"] = windows.close()
            self.results["profile"] = phases
            self.results["main_thread"] = self.child_records("start")[0].get("main_thread")
        finished = self.wait(lambda: len(self.child_records("turn_done")) > turns
                             and self.child_records("turn_done")[turns], 120,
                             "the engine to report the turn finished")
        return {
            "send_to_request_ms": round((post["t"] - sent) / 1e6, 1),
            "tools": post["tools"],
            "provider_seconds": round((done["t"] - first["t"]) / 1e9, 2),
            "app_cpu_seconds": round(cpu_after - cpu_before, 2),
            "machine_cpu_percent": load_percent,
            "provider_done_to_turn_done_ms": round((finished["t"] - done["t"]) / 1e6, 1),
            "delta_events": finished["delta_events"], "delta_chars": finished["delta_chars"],
        }

    def idle(self) -> dict:
        psutil.cpu_percent(interval=None)
        cpu_before = self.cpu()
        time.sleep(self.args.idle_hold)
        return {"seconds": self.args.idle_hold,
                "app_cpu_seconds": round(self.cpu() - cpu_before, 2),
                "machine_cpu_percent": psutil.cpu_percent(interval=None)}

    def run(self) -> int:
        code = 0
        try:
            self.start()
            self.results["warmup"] = self.turn("[short] warm up")
            time.sleep(3.0)
            self.results["stream"] = self.turn("long reply please", profiled=True)
            self.results["stream"]["words"] = self.args.tokens
            time.sleep(5.0)
            self.results["idle"] = self.idle()
            self.results["rss_mb"] = round(psutil.Process(self.pid).memory_info().rss / 1e6, 1)
            self.command("quit")
            assert self.child is not None
            self.child.wait(timeout=60)
            messages = self.child_records("messages")
            rows = messages[0]["value"] if messages else []
            self.results["saved"] = {
                "messages": len(rows),
                "replies_with_last_line": sum(1 for row in rows if SENTINEL in row["tail"]),
                "longest_reply_chars": max((row["chars"] for row in rows), default=0),
            }
            self.results["exit"] = {"child_code": self.child.returncode,
                                    "child_exit_logged": bool(self.child_records("exit"))}
            events = [r["type"] for r in self.child_records("event")]
            self.results["events"] = {name: events.count(name) for name in sorted(set(events))}
        except (Failed, subprocess.TimeoutExpired) as failure:
            self.results["failed"] = str(failure)
            code = 1
        finally:
            for process in (self.child, self.stub):
                if process is not None and process.poll() is None:
                    process.kill()
            self.kill_interpreter()
            (self.dir / "results.json").write_text(json.dumps(self.results, indent=2),
                                                   encoding="utf-8")
        print(json.dumps(self.results, indent=2))
        return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tokens", type=int, default=400)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--idle-hold", type=float, default=20.0)
    parser.add_argument("--boot-timeout", type=float, default=240.0)
    parser.add_argument("--phases", action="store_true",
                        help="record CPU per phase and per thread for the long turn")
    parser.add_argument("--py-spy", default=None,
                        help="py-spy executable: also sample stacks while the reply streams")
    parser.add_argument("--py-spy-mode", default="idle", choices=["idle", "gil"])
    return Floor(parser.parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
