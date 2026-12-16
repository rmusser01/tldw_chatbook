"""Summarize a profiled run: CPU per phase and thread, and what the busy threads ran.

    python stack_summary.py <run dir> [--top 25] [--min-cpu 0.3] [--json <file>]
                            [--callees <part of a function label>]

Reads ``results.json`` (the ``profile`` section ``profile_window.py`` wrote) and
the raw py-spy stacks beside it.

The operating system's CPU time per thread is taken as the truth. The stacks
only say how a thread's CPU time divides: samples whose innermost function is
a wait are dropped, and the rest are scaled to that thread's CPU time, so the
figures printed are CPU-seconds over the whole phase. The samples are not
used as a clock: py-spy holds the process still while it reads about sixty
threads, which here was about half of the time.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2]).replace("\\", "/")
THREAD = re.compile(r"^thread \((0x[0-9a-fA-F]+|\d+)\): (.*)$")
FRAME = re.compile(r"^(.*) \((.*):(\d+)\)$")

# Innermost functions that mean "this thread is waiting", by file suffix and name.
WAITS = {
    ("asyncio/windows_events.py", "IocpProactor._poll"),
    ("selectors.py", "SelectSelector.select"),
    ("selectors.py", "SelectSelector._select"),
    ("threading.py", "Condition.wait"),
    ("threading.py", "Thread._wait_for_tstate_lock"),
    ("concurrent/futures/thread.py", "_worker"),
    ("socket.py", "SocketIO.readinto"),
    ("socket.py", "socket.accept"),
    ("ssl.py", "SSLSocket.read"),
    ("queue.py", "Queue.get"),
    ("child_headless.py", "_stdin_lines"),
    ("handoff_child.py", "HandoffMixin._watchdog"),
    ("handoff_child.py", "HandoffMixin._control_reader"),
    ("textual/drivers/win32.py", "EventMonitor.run"),
    ("textual/drivers/_writer_thread.py", "WriterThread.run"),
}

# Frames that only pass control along; skipped when naming what started the work.
PLUMBING = ("asyncio/", "concurrent/", "threading.py", "contextlib.py", "contextvars",
            "<frozen", "runpy.py", "functools.py", "textual/app.py", "textual/message_pump.py",
            "textual/_callback.py", "textual/timer.py", "textual/_context.py",
            "textual/worker.py", "textual/_work_decorator.py", "textual/widget.py",
            "textual/dom.py", "textual/screen.py", "textual/events.py", "textual/reactive.py",
            "textual/signal.py", "textual/await_complete.py", "textual/await_remove.py",
            "qa/", "tldw_chatbook/app.py", "tldw_chatbook/app_entry.py")
# What a busy sample is counted under: the first row whose text is in any frame's label.
GROUPS = (
    ("Console run poll (every 0.2 s)", "_start_console_transcript_sync_timer.<locals>._poll_transcript"),
    ("Console sync started elsewhere", "ChatScreen._sync_native_console_chat_ui"),
    ("the spike's own beat and log", "handoff_child.py:"),
    ("screen update timer (arrange and render)", "textual/screen.py:Screen._on_timer_update"),
    ("other timers", "textual/timer.py:Timer._run"),
    ("workers", "textual/worker.py:Worker._run"),
    ("message handlers", "textual/message_pump.py:MessagePump._process_messages"),
    ("event-loop wake-ups from other threads", "BaseProactorEventLoop._loop_self_reading"),
    ("provider stream check (storage admission)", "LLM_Calls/recovery_review.py:"),
    ("provider stream, the rest", "ConsoleProviderGateway._stream_generic_chat"),
)
THIRD_PARTY = {"textual", "rich", "loguru", "markdown_it", "httpx", "httpcore", "pydantic",
               "pydantic_core", "anyio", "h11", "tiktoken", "psutil", "qa"}


def short(path: str) -> str:
    """A path with nothing local in it: from the package or repository root."""
    path = path.replace("\\", "/")
    if "/site-packages/" in path:
        return path.rsplit("/site-packages/", 1)[1]
    if path.startswith(REPO):
        return path[len(REPO):].lstrip("/")
    for mark in ("/Lib/", "/lib/"):
        if mark in path:
            return path.rsplit(mark, 1)[1]
    return path.rsplit("/", 1)[-1]


def package(path: str) -> str:
    if path.startswith("tldw_chatbook/"):
        parts = path.split("/")
        return "/".join(parts[:2]) if len(parts) > 2 else path
    head = path.split("/", 1)[0]
    return head if head in THIRD_PARTY else "python standard library"


def is_wait(frame: tuple[str, str]) -> bool:
    return any(frame[0].endswith(suffix) and frame[1] == name for suffix, name in WAITS)


def label(frame: tuple[str, str]) -> str:
    return f"{frame[0]}:{frame[1]}"


def load_raw(path: Path) -> dict[str, dict]:
    """Per native thread id: its name and its stacks, innermost frame first."""
    threads: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        body, _, count = line.rpartition(" ")
        parts = body.split(";")
        head = THREAD.match(parts[0])
        if not head or not count.isdigit():
            continue
        native = str(int(head.group(1), 0))
        frames = []
        for part in parts[1:]:
            match = FRAME.match(part)
            frames.append((short(match.group(2)), match.group(1)) if match else ("?", part))
        entry = threads.setdefault(native, {"name": head.group(2), "stacks": []})
        entry["stacks"].append((frames[::-1], int(count)))
    return threads


def thread_tables(stacks: list, cpu: float, mode: str, top: int, callees: str | None) -> dict:
    total = sum(count for _, count in stacks)
    busy = [(frames, count) for frames, count in stacks
            if frames and (mode == "gil" or not is_wait(frames[0]))]
    busy_n = sum(count for _, count in busy)
    out: dict[str, object] = {"samples": total, "busy_samples": busy_n}
    if not busy_n:
        return out
    each = cpu / busy_n
    leaf_package: Counter[str] = Counter()
    own: Counter[str] = Counter()
    inclusive: Counter[str] = Counter()
    started: Counter[str] = Counter()
    below: Counter[str] = Counter()
    groups: Counter[str] = Counter()
    for frames, count in busy:
        labels = [label(frame) for frame in frames]
        groups[next((title for title, text in GROUPS if any(text in item for item in labels)),
                    "everything else")] += count
        leaf_package[package(frames[0][0])] += count
        own[label(frames[0])] += count
        for name in {label(frame) for frame in frames}:
            inclusive[name] += count
        outer = next((frame for frame in reversed(frames)
                      if not frame[0].startswith(PLUMBING)), frames[0])
        started[label(outer)] += count
        if callees:
            # The frame the named function called, for the outermost match.
            hits = [i for i, frame in enumerate(frames) if callees in label(frame)]
            if hits:
                i = hits[-1]
                below[label(frames[i - 1]) if i else "(itself)"] += count

    def table(counter: Counter[str], limit: int) -> list[list]:
        return [[round(count * each, 2), key] for key, count in counter.most_common(limit)]

    out.update(groups=table(groups, 12), own_by_package=table(leaf_package, 12),
               started_by=table(started, top),
               own=table(own, top), inclusive=table(inclusive, top * 2))
    if callees:
        out["callees"] = table(below, top)
    return out


def summarize_run(folder: Path, top: int, min_cpu: float, callees: str | None) -> dict:
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    summary: dict[str, object] = {"label": results.get("label"),
                                  "scenario": results.get("scenario"), "phases": {}}
    for name, window in (results.get("profile") or {}).items():
        entry: dict[str, object] = {"seconds": window["seconds"],
                                    "cpu_seconds": window["cpu_seconds"]}
        spy = window.get("stacks") or {}
        raw = load_raw(folder / spy["file"]) if spy.get("file") else {}
        if spy:
            entry["stacks"] = {key: spy[key] for key in ("mode", "seconds", "rate")}
        rows = []
        for native, cpu in window["threads"].items():
            info = raw.get(native)
            row: dict[str, object] = {
                "name": info["name"] if info else
                "MainThread" if native == str(results.get("main_thread")) else "?",
                "cpu_seconds": cpu}
            if info and cpu >= min_cpu:
                row.update(thread_tables(info["stacks"], cpu, spy["mode"], top, callees))
            rows.append(row)
        entry["threads"] = rows
        summary["phases"][name] = entry  # type: ignore[index]
    return summary


def show(summary: dict) -> None:
    print(f"== {summary['label']} ({summary['scenario']})")
    for name, phase in summary["phases"].items():
        print(f"\n-- phase {name}: {phase['seconds']} s, {phase['cpu_seconds']} CPU-s"
              f"  stacks {phase.get('stacks')}")
        for thread in phase["threads"]:
            print(f"   thread {thread['name']}: {thread['cpu_seconds']} CPU-s"
                  + (f" ({thread['busy_samples']} of {thread['samples']} samples busy)"
                     if "samples" in thread else ""))
            for title in ("groups", "own_by_package", "started_by", "callees", "own",
                          "inclusive"):
                for seconds, key in thread.get(title, []):
                    print(f"      {title:14} {seconds:6.2f}  {key}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--min-cpu", type=float, default=0.3)
    parser.add_argument("--phase", help="print only this phase")
    parser.add_argument("--callees", help="also list what a function called, by part of its label")
    parser.add_argument("--json")
    args = parser.parse_args()
    summary = summarize_run(Path(args.run), args.top, args.min_cpu, args.callees)
    if args.phase:
        summary["phases"] = {args.phase: summary["phases"][args.phase]}
    show(summary)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
