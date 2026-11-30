#!/usr/bin/env python3
"""Run one hybrid UI lane runner: its census-ordered streams at once (TASK-43400).

Hybrid mode (owner decision 2026-11-30; `UI_LANE_MODE=hybrid`, and the
nightly) runs most census entries as `HYBRID_STREAMS` pytest processes at once
on each runner. Each stream is one pytest process over its own census-ordered
subsequence (`hybrid_deal` in check_ui_pr_gate_census.py), with the lane's
flags, its own `--basetemp` and `--junitxml`. No pytest-xdist: inside a
stream the plugin set and the order are the serial lane's (TASK-32908).

Every output line of stream N goes to this job's log as `[stream N] <line>`,
so GitHub's timestamps time each stream as one sequence, and the shard replay
and `scripts/ui_lane_durations.py` split the log back into streams.

The job fails if any stream fails. After all streams finish, each test file
that failed in a stream (at most `MAX_RERUN_FILES`) runs again alone,
serially, with the same entries. A file that passes then is reported as a
serial-list candidate: a warning annotation, a job-summary line, and a
`CANDIDATE_MARK` line `scripts/ui_lane_serial_candidates.py` reads. It is
never added to the list here, and the re-run never turns the job green.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "check_ui_pr_gate_census", REPO_ROOT / "scripts" / "check_ui_pr_gate_census.py"
)
_checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_checker)

#: The lane's pytest flags, as the serial shards pass them.
PYTEST_FLAGS = ["--timeout=180", "--durations=0", "--durations-min=0", "--tb=short"]
STREAM_TAG = "[stream {}] "
RERUN_TAG = "[rerun] "
CANDIDATE_TITLE = "Serial-list candidate"
CANDIDATE_MARK = "ui-lane serial-list candidate: "
#: Serial re-runs after a red stream, so a broad red does not double the job.
MAX_RERUN_FILES = 5
_FAILED = re.compile(r"^(?:FAILED|ERROR) (Tests/UI/[^\s:]+\.py)(?:::(\S+))?")


def failed_tests(lines: list[str]) -> dict[str, list[str]]:
    """Test files and test names pytest's short summary reports as failed or
    errored, in the order reported."""
    failed: dict[str, list[str]] = {}
    for line in lines:
        match = _FAILED.match(line)
        if match:
            tests = failed.setdefault(match.group(1), [])
            name = match.group(2) or "(collection or setup)"
            if name not in tests:
                tests.append(name)
    return failed


def candidate_line(path: str, tests: list[str], stream: int, runner: int) -> str:
    """The machine-readable line for a serial-list candidate."""
    return f"{CANDIDATE_MARK}{path} | {', '.join(tests)} | stream {stream} | runner {runner}"


def _pump(source, tag: str, sink: list[str], lock: threading.Lock) -> None:
    for raw in iter(source.readline, ""):
        line = raw.rstrip("\n")
        sink.append(line)
        with lock:
            sys.stdout.write(f"{tag}{line}\n")
            sys.stdout.flush()
    source.close()


def run_tagged(commands: list[tuple[str, list[str]]], cwd: Path) -> tuple[list[int], list[list[str]]]:
    """Run each (tag, argv) at once; print every output line with its tag.

    Returns:
        Each command's exit code and its output lines, in command order.
    """
    lock = threading.Lock()
    outputs: list[list[str]] = [[] for _ in commands]
    procs, pumps = [], []
    for (tag, argv), sink in zip(commands, outputs, strict=True):
        proc = subprocess.Popen(
            argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace", bufsize=1,
        )
        pump = threading.Thread(target=_pump, args=(proc.stdout, tag, sink, lock))
        pump.start()
        procs.append(proc)
        pumps.append(pump)
    codes = [proc.wait() for proc in procs]
    for pump in pumps:
        pump.join()
    return codes, outputs


def _annotate(path: str, tests: list[str], stream: int, runner: int) -> None:
    message = (
        f"{path}: {', '.join(tests)} failed in parallel stream {stream} of runner "
        f"{runner} and passed when run alone, serially, in the same job. Consider "
        "listing it in scripts/ui_lane_serial_only.txt (this run stays red)."
    )
    print(f"::warning title={CANDIDATE_TITLE}::{message}")
    print(candidate_line(path, tests, stream, runner))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(f"- **{CANDIDATE_TITLE}:** {message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runner", type=int, required=True, help="this runner's index")
    parser.add_argument("--work", type=Path, default=Path(os.environ.get("RUNNER_TEMP", "/tmp")))
    args = parser.parse_args(argv)

    entries = _checker.read_census(_checker.CENSUS_PATH)
    streams, _ = _checker.hybrid_deal(
        entries,
        _checker.read_durations(),
        set(_checker.read_serial_only()),
        layout=_checker.read_layouts().get("hybrid"),
    )
    mine = streams[args.runner]
    if not all(mine):
        print("::error::A hybrid stream is empty; bare pytest would collect the whole tree.")
        return 2
    commands = []
    for index, stream in enumerate(mine):
        print(f"Runner {args.runner + 1}/{len(streams)}, stream {index}: {len(stream)} Tests/UI entries.")
        commands.append(
            (
                STREAM_TAG.format(index),
                [
                    sys.executable, "-m", "pytest", *stream, *PYTEST_FLAGS,
                    f"--basetemp={args.work / f'pytest-stream-{index}'}",
                    f"--junitxml={args.work / f'ui-stream-{index}.xml'}",
                ],
            )
        )
    codes, outputs = run_tagged(commands, REPO_ROOT)
    print(f"Stream exit codes: {codes}")

    def rerun(targets: list[str]) -> int:
        (code,), _ = run_tagged(
            [(RERUN_TAG, [sys.executable, "-m", "pytest", *targets, *PYTEST_FLAGS,
                          f"--basetemp={args.work / 'pytest-rerun'}"])],
            REPO_ROOT,
        )
        return code

    for path, tests, stream in serial_candidates(mine, codes, outputs, rerun):
        _annotate(path, tests, stream, args.runner)
    return 1 if any(codes) else 0


def serial_candidates(streams, codes, outputs, rerun):
    """The files that failed in a stream and passed alone, re-run serially.

    For each red stream, each test file its summary reports failed runs again
    through `rerun` with that stream's entries of the file, at most
    `MAX_RERUN_FILES` files in all. Never changes whether the job passes.

    Returns:
        (path, failed tests, stream) for each file whose re-run passed.
    """
    found, reruns = [], 0
    for index, (code, lines) in enumerate(zip(codes, outputs, strict=True)):
        if not code:
            continue
        for path, tests in failed_tests(lines).items():
            if reruns >= MAX_RERUN_FILES:
                print(f"More than {MAX_RERUN_FILES} files failed: no further serial re-runs.")
                return found
            reruns += 1
            targets = [entry for entry in streams[index] if entry.split("::", 1)[0] == path]
            if targets and rerun(targets) == 0:
                found.append((path, tests, index))
    return found


if __name__ == "__main__":
    raise SystemExit(main())
