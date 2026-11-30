#!/usr/bin/env python3
"""Run one hybrid UI lane runner: its census-ordered streams at once (TASK-43400).

Hybrid mode (owner decision 2026-11-30; `UI_LANE_MODE=hybrid`, and the
nightly) runs most census entries as `HYBRID_STREAMS` pytest processes at once
on each runner. Each stream is one pytest process over its own census-ordered
subsequence (`stored_hybrid_deal` in check_ui_pr_gate_census.py), with the
lane's flags, its own `--basetemp`, `--junitxml` and TMPDIR, and no inherited
TLDW_TEST_CONFIG_ROOT, so each stream's conftest makes its own config root.
No pytest-xdist: inside a stream the order is the serial lane's and the
plugin set is too, less the cache provider (TASK-32908). Each stream runs in
its own session; one still running at `STREAM_DEADLINE_MINUTES` is killed
with its process group and reported (`::error::stream N timed out ...`).

Every output line of stream N goes to this job's log as `[stream N] <line>`,
so GitHub's timestamps time each stream as one sequence, and the shard replay
and `scripts/ui_lane_durations.py` split the log back into streams.

The job fails if any stream fails. After all streams finish, each test file
that failed in a stream (at most `MAX_RERUN_FILES`, and none after
`RUNNER_DEADLINE_MINUTES`) runs again alone, serially, with the same entries.
A file that passes then is reported at once as a serial-list candidate: a
warning annotation naming the run's event and branch, a job-summary line, and
a `CANDIDATE_MARK` line `scripts/ui_lane_serial_candidates.py` reads. It may
be a timing race or state leaked from a stream predecessor. It is never added
to the list here, and the re-run never turns the job green.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "check_ui_pr_gate_census", REPO_ROOT / "scripts" / "check_ui_pr_gate_census.py"
)
_checker = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_checker)

#: The lane's pytest flags, as the serial shards pass them.
PYTEST_FLAGS = ["--timeout=180", "--durations=0", "--durations-min=0", "--tb=short"]
#: Added for streams and re-runs only: four processes in one checkout would
#: race on .pytest_cache (review minor 4). No Tests/UI test uses the cache.
ISOLATION_FLAGS = ["-p", "no:cacheprovider"]
#: Inherited variables that would make concurrent streams share a config
#: root: without them each stream's Tests/conftest.py makes its own.
SHARED_ENV = ("TLDW_TEST_CONFIG_ROOT", "TLDW_TEST_CONFIG_ROOT_OWNER")
STREAM_TAG = "[stream {}] "
RERUN_TAG = "[rerun] "
CANDIDATE_TITLE = "Serial-list candidate"
CANDIDATE_MARK = "ui-lane serial-list candidate: "
#: Serial re-runs after a red stream, so a broad red does not double the job.
MAX_RERUN_FILES = 5
#: A stream still running this long after the start is killed with its
#: process group, so the job reports which one hung, keeps its junit and
#: uploads it, instead of dying at the job cap (45 min; Tests/CI pins
#: setup + this <= cap - 4).
STREAM_DEADLINE_MINUTES = 39
#: No serial re-run starts, and any still running is killed, this long after
#: the start (Tests/CI pins setup + this <= cap - 1).
RUNNER_DEADLINE_MINUTES = 42
#: The exit code reported for a process killed at its deadline (as timeout(1)).
TIMEOUT_CODE = 124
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


def run_context() -> str:
    """Which code the run tested: its event and branch (a pull request's
    candidate may come from that pull request's own change)."""
    event = os.environ.get("GITHUB_EVENT_NAME", "local")
    branch = os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME", "unknown")
    return f"{event} on {branch}"


def candidate_line(path: str, tests: list[str], stream: int, runner: int, context: str) -> str:
    """The machine-readable line for a serial-list candidate."""
    return (
        f"{CANDIDATE_MARK}{path} | {', '.join(tests)} | stream {stream} | runner {runner}"
        f" | {context}"
    )


def stream_env(work: Path, index: int, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for stream `index`: no shared config root, and its
    own TMPDIR (so its config root, basetemp and temp files are its own)."""
    env = dict(os.environ if base is None else base)
    for name in SHARED_ENV:
        env.pop(name, None)
    tmp = work / f"tmp-stream-{index}"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    return env


def _pump(source, tag: str, sink: list[str], lock: threading.Lock) -> None:
    for raw in iter(source.readline, ""):
        line = raw.rstrip("\n")
        sink.append(line)
        with lock:
            sys.stdout.write(f"{tag}{line}\n")
            sys.stdout.flush()
    source.close()


def _kill_group(proc: subprocess.Popen, grace: float = 10.0) -> None:
    """TERM, then KILL, the process's whole group (pytest and its children)."""
    if os.name != "posix":
        proc.kill()
        proc.wait()
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue
    proc.wait()


def run_tagged(
    commands: list[tuple[str, list[str]]],
    cwd: Path,
    envs: list[dict[str, str] | None] | None = None,
    deadline: float | None = None,
    join_timeout: float = 30.0,
) -> tuple[list[int], list[list[str]]]:
    """Run each (tag, argv) at once, each in its own session; print every
    output line with its tag.

    A process still running at `deadline` (a `time.monotonic()` value) is
    killed with its process group and reported as timed out. After a process
    exits its output pump gets `join_timeout` seconds, so a leaked grandchild
    holding the pipe open cannot hang the job.

    Returns:
        Each command's exit code (`TIMEOUT_CODE` when killed) and its output
        lines, in command order.
    """
    lock = threading.Lock()
    outputs: list[list[str]] = [[] for _ in commands]
    procs, pumps = [], []
    for index, ((tag, argv), sink) in enumerate(zip(commands, outputs, strict=True)):
        proc = subprocess.Popen(
            argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace", bufsize=1, start_new_session=True,
            env=(envs[index] if envs else None),
        )
        pump = threading.Thread(target=_pump, args=(proc.stdout, tag, sink, lock), daemon=True)
        pump.start()
        procs.append(proc)
        pumps.append(pump)
    codes = []
    for (tag, _), proc in zip(commands, procs, strict=True):
        try:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            codes.append(proc.wait(timeout=left))
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            name = tag.strip(" []")
            print(f"::error::{name} timed out at its deadline; its process group was killed.")
            codes.append(TIMEOUT_CODE)
    for (tag, _), pump in zip(commands, pumps, strict=True):
        pump.join(join_timeout)
        if pump.is_alive():
            print(f"::warning::{tag.strip(' []')} left its output open after exiting; not waiting for it.")
    return codes, outputs


def _annotate(path: str, tests: list[str], stream: int, runner: int, context: str) -> None:
    message = (
        f"{path}: {', '.join(tests)} failed in parallel stream {stream} of runner {runner} "
        f"({context}) and passes alone, serially, in the same job; it may be a timing "
        "race or state leaked from a stream predecessor. Consider listing it in "
        "scripts/ui_lane_serial_only.txt through a reviewed PR (this run stays red)."
    )
    print(f"::warning title={CANDIDATE_TITLE}::{message}")
    print(candidate_line(path, tests, stream, runner, context))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(f"- **{CANDIDATE_TITLE}:** {message}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runner", type=int, required=True, help="this runner's index")
    parser.add_argument("--work", type=Path, default=Path(os.environ.get("RUNNER_TEMP", "/tmp")))
    args = parser.parse_args(argv)
    started = time.monotonic()

    entries = _checker.read_census(_checker.CENSUS_PATH)
    streams, _ = _checker.stored_hybrid_deal(entries)
    _checker.check_index("runner", args.runner, len(streams))
    mine = streams[args.runner]
    if not all(mine):
        print("::error::A hybrid stream is empty; bare pytest would collect the whole tree.")
        return 2
    commands, envs = [], []
    for index, stream in enumerate(mine):
        print(f"Runner {args.runner + 1}/{len(streams)}, stream {index}: {len(stream)} Tests/UI entries.")
        commands.append(
            (
                STREAM_TAG.format(index),
                [
                    sys.executable, "-m", "pytest", *stream, *PYTEST_FLAGS, *ISOLATION_FLAGS,
                    f"--basetemp={args.work / f'pytest-stream-{index}'}",
                    f"--junitxml={args.work / f'ui-stream-{index}.xml'}",
                ],
            )
        )
        envs.append(stream_env(args.work, index))
    codes, outputs = run_tagged(
        commands, REPO_ROOT, envs, deadline=started + STREAM_DEADLINE_MINUTES * 60
    )
    print(f"Stream exit codes: {codes}")
    runner_deadline = started + RUNNER_DEADLINE_MINUTES * 60
    context = run_context()

    def rerun(targets: list[str]) -> int:
        (code,), _ = run_tagged(
            [(RERUN_TAG, [sys.executable, "-m", "pytest", *targets, *PYTEST_FLAGS, *ISOLATION_FLAGS,
                          f"--basetemp={args.work / 'pytest-rerun'}"])],
            REPO_ROOT,
            [stream_env(args.work, "rerun")],
            deadline=runner_deadline,
        )
        return code

    serial_candidates(
        mine, codes, outputs, rerun,
        on_candidate=lambda path, tests, stream: _annotate(path, tests, stream, args.runner, context),
        deadline=runner_deadline,
    )
    return 1 if any(codes) else 0


def serial_candidates(streams, codes, outputs, rerun, on_candidate=None, deadline=None, clock=time.monotonic):
    """The files that failed in a stream and passed alone, re-run serially.

    For each red stream (a timed-out one too), each test file its summary
    reports failed runs again through `rerun` with that stream's entries of
    the file, at most `MAX_RERUN_FILES` files in all, and none once `deadline`
    (a `clock()` value) has passed. Each candidate is reported through
    `on_candidate` as soon as its re-run passes. Never changes whether the
    job passes.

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
            if deadline is not None and clock() >= deadline:
                print("The runner's deadline has passed: no further serial re-runs.")
                return found
            reruns += 1
            targets = [entry for entry in streams[index] if entry.split("::", 1)[0] == path]
            if targets and rerun(targets) == 0:
                found.append((path, tests, index))
                if on_candidate is not None:
                    on_candidate(path, tests, index)
    return found


if __name__ == "__main__":
    raise SystemExit(main())
