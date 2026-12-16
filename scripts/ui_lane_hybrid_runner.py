#!/usr/bin/env python3
"""Run one hybrid UI lane runner: its census-ordered streams at once (TASK-43400).

Hybrid mode (owner decision 2026-11-30; `UI_LANE_MODE=hybrid`, and the
nightly) runs most census entries as `HYBRID_STREAMS` pytest processes at once
on each runner. Each stream is one pytest process over its own census-ordered
subsequence (`stored_hybrid_deal` in check_ui_pr_gate_census.py), with the
lane's flags, its own `--basetemp`, `--junitxml` and TMPDIR, and no inherited
TLDW_TEST_CONFIG_ROOT, so each stream's conftest makes its own config root.
No pytest-xdist: inside a stream the order is the serial lane's and the
plugin set is too, less the cache provider (TASK-32908) and plus the report
plugin below (`REPORT_FLAGS`). Each stream runs in
its own session. The deadlines count from the job's start, which the
workflow's first step stamps in `JOB_START_ENV`. A stream still running
`STOP_BUDGET_SECONDS` before `STREAM_DEADLINE_MINUTES` is stopped with its
process group (SIGINT, so pytest writes its junit and short summary, then
TERM, then KILL) and reported (`::error::stream N timed out ...`).

A stopped stream may never print its summary: a SIGINT that lands in an
asyncio test cancels that test, which then fails, and pytest runs on until
the TERM (TASK-46192). So each stream and re-run loads this module as a
pytest plugin (`REPORT_FLAGS`), which prints every failure the moment it
happens, and a stopped stream is judged only on what it printed before its
stop: those failures are annotated and re-run, and nothing after the stop is.

Every output line of stream N goes to this job's log as `[stream N] <line>`,
so GitHub's timestamps time each stream as one sequence, and the shard replay
and `scripts/ui_lane_durations.py` split the log back into streams.

The job fails if any stream fails. After all streams finish, each test file
that failed in a stream (at most `MAX_RERUN_FILES`, and none in the last
`STOP_BUDGET_SECONDS` before `RUNNER_DEADLINE_MINUTES`) runs again alone,
serially, with the same entries.
A file that passes then is reported at once as a serial-list candidate: a
warning annotation naming the run's event and branch, a job-summary line, and
a `CANDIDATE_MARK` line `scripts/ui_lane_serial_candidates.py` reads. It may
be a timing race or state leaked from a stream predecessor. It is never added
to the list here, and the re-run never turns the job green.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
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
#: Added for streams and re-runs: this module as a pytest plugin
#: (`pytest_runtest_logreport` below). The streams run from the repository
#: root, where `scripts.*` imports as the tests already import it.
REPORT_FLAGS = ["-p", "scripts.ui_lane_hybrid_runner"]
#: Inherited variables that would make concurrent streams share a config
#: root: without them each stream's Tests/conftest.py makes its own.
SHARED_ENV = ("TLDW_TEST_CONFIG_ROOT", "TLDW_TEST_CONFIG_ROOT_OWNER")
STREAM_TAG = "[stream {}] "
RERUN_TAG = "[rerun] "
CANDIDATE_TITLE = "Serial-list candidate"
CANDIDATE_MARK = "ui-lane serial-list candidate: "
#: Serial re-runs after a red stream, so a broad red does not double the job.
MAX_RERUN_FILES = 5
#: The workflow's first step writes the job's start here (epoch seconds), so
#: the deadlines count from the job's start rather than this script's, which
#: begins after checkout and the install (review of 2026-11-30, minor 3).
JOB_START_ENV = "UI_LANE_JOB_START"
#: The hybrid job's cap (Tests/CI pins it to the workflow's): a stamp older
#: than this is not this job's, and is ignored.
JOB_CAP_MINUTES = 45
#: How long a stopped process group gets after SIGINT, and again after
#: SIGTERM, before SIGKILL.
STOP_GRACE_SECONDS = 10.0
#: How long, in all, the output pumps get once their processes are gone.
JOIN_SECONDS = 30.0
#: What a stop can take: both graces, then the pumps (`run_tagged`).
STOP_BUDGET_SECONDS = 2 * STOP_GRACE_SECONDS + JOIN_SECONDS
#: How long the pumps get, before a stop, to read lines already in a pipe:
#: those were printed before the stop. Taken out of the pumps' join time.
SETTLE_SECONDS = 0.5
#: Every stream has been stopped and its output read this long after the
#: job's start. One still running `STOP_BUDGET_SECONDS` earlier is stopped
#: with its process group (`stop_groups`): SIGINT first, so pytest can still
#: write its junit. The serial re-runs read the FAILED lines the report
#: plugin printed before the stop (`run_tagged`). The job then reports which
#: stream hung and uploads its junit instead of dying at the job cap
#: (Tests/CI pins "Set up job" + this <= cap - 4).
STREAM_DEADLINE_MINUTES = 39
#: Every serial re-run has returned this long after the job's start: none
#: starts in the last `STOP_BUDGET_SECONDS` before it (Tests/CI pins "Set up
#: job" + this <= cap - 1).
RUNNER_DEADLINE_MINUTES = 42
#: The exit code reported for a process killed at its deadline (as timeout(1)).
TIMEOUT_CODE = 124
_FAILED = re.compile(r"^(?:FAILED|ERROR) (Tests/UI/[^\s:]+\.py)(?:::(\S+))?")


def failed_tests(lines: list[str]) -> dict[str, list[str]]:
    """Test files and test names reported as failed or errored, in the order
    reported, from `FAILED`/`ERROR` lines: the report plugin's, printed as
    each failure happens, and pytest's short summary's."""
    failed: dict[str, list[str]] = {}
    for line in lines:
        match = _FAILED.match(line)
        if match:
            tests = failed.setdefault(match.group(1), [])
            name = match.group(2) or "(collection or setup)"
            if name not in tests:
                tests.append(name)
    return failed


# The pytest plugin each stream and re-run loads (REPORT_FLAGS).
_config = None


def pytest_configure(config) -> None:
    global _config
    _config = config  # its terminal reporter registers after this hook runs


def pytest_runtest_logreport(report) -> None:
    """Print a failure as it happens: the line pytest's short summary would
    print (which `failed_tests` reads) and its traceback."""
    terminal = _config.pluginmanager.get_plugin("terminalreporter") if _config else None
    if not report.failed or terminal is None:
        return
    crash = getattr(report.longrepr, "reprcrash", None)
    message = crash.message.splitlines()[0] if crash is not None and crash.message else ""
    word = "FAILED" if report.when == "call" else "ERROR"
    headline = f"{word} {report.nodeid}" + (f" - {message}" if message else "")
    # `write`, not `write_line`: the reporter keeps its current file, so the
    # file's next results continue below without a repeated header.
    terminal.write(f"\n{headline}\n{report.longreprtext}\n", flush=True)


def job_start(env: dict[str, str] | None = None) -> float:
    """The job's start as a `time.monotonic()` value: `JOB_START_ENV`'s epoch
    stamp, or now when it is missing (a local run), unreadable, or older
    than the job's cap (0, say, or a stamp left by an earlier job)."""
    raw = (os.environ if env is None else env).get(JOB_START_ENV, "")
    now = time.monotonic()
    if not raw:
        return now
    try:
        age = max(0.0, time.time() - float(raw))
    except ValueError:
        age = math.nan
    if not age <= JOB_CAP_MINUTES * 60:  # also refuses NaN
        print(f"::warning::{JOB_START_ENV}={raw!r} is not this job's start; the deadlines count from now.")
        return now
    return now - age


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


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass  # the group is already empty
    except PermissionError:
        # macOS refuses a group whose only member is the unreaped leader
        # (Linux signals it); a live leader's refusal is real.
        if proc.poll() is None:
            raise


def _exited_by(proc: subprocess.Popen, until: float) -> bool:
    try:
        proc.wait(timeout=max(0.0, until - time.monotonic()))
    except subprocess.TimeoutExpired:
        return False
    return True


def stop_groups(procs: list[subprocess.Popen], grace: float = STOP_GRACE_SECONDS) -> None:
    """Stop each process with its whole group (pytest and its children), all
    at once, within about `2 * grace` seconds.

    SIGINT first: pytest usually stops at the running test and still writes
    its junit and its summary (exit 2), though an asyncio test may instead
    fail and let pytest run on (TASK-46192). Then SIGTERM to the groups still
    led by a live process. Then SIGKILL to every group, always: a child that ignores
    the signals, or that its leader left behind, would otherwise outlive the
    stream and could hold its output open (review of 2026-11-30, minor 1).
    """
    if os.name != "posix":
        for proc in procs:
            proc.kill()
            proc.wait()
        return
    running = list(procs)
    for sig in (signal.SIGINT, signal.SIGTERM):
        for proc in running:
            _signal_group(proc, sig)
        until = time.monotonic() + grace
        running = [proc for proc in running if not _exited_by(proc, until)]
        if not running:
            break
    for proc in procs:
        _signal_group(proc, signal.SIGKILL)
    for proc in procs:
        proc.wait()


def run_tagged(
    commands: list[tuple[str, list[str]]],
    cwd: Path,
    envs: list[dict[str, str] | None] | None = None,
    deadline: float | None = None,
    join_timeout: float = JOIN_SECONDS,
    grace: float = STOP_GRACE_SECONDS,
    settle: float = SETTLE_SECONDS,
) -> tuple[list[int], list[list[str]]]:
    """Run each (tag, argv) at once, each in its own session; print every
    output line with its tag.

    Returns by `deadline` (a `time.monotonic()` value), when called at least
    `2 * grace + join_timeout` before it: the processes still running then
    are stopped together with their process groups (`stop_groups`) and
    reported as timed out, and the output pumps get `join_timeout` seconds
    in all, never past `deadline`, so a grandchild that left its group
    holding a pipe open cannot hang the job.

    A stopped command is judged on the lines it printed before its stop
    (its later lines are still printed): a SIGINT can fail the test it
    interrupts. Before the stop the pumps get `settle` seconds (out of their
    join time) to read lines already in a pipe, and a command that exits in
    that time is not stopped: it keeps its own exit code (a stream that had
    finished its tests and was still exiting, TASK-46192). The failures a
    stopped command had reported are annotated.

    Returns:
        Each command's exit code (`TIMEOUT_CODE` when killed) and its output
        lines (for a stopped one, those before its stop), in command order.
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
    cutoff = None if deadline is None else deadline - 2 * grace - join_timeout
    codes: list[int | None] = []
    for proc in procs:
        try:
            left = None if cutoff is None else max(0.0, cutoff - time.monotonic())
            codes.append(proc.wait(timeout=left))
        except subprocess.TimeoutExpired:
            codes.append(None)
    names = [tag.strip(" []") for tag, _ in commands]

    def say(line: str) -> None:  # whole lines only: the pumps may still be printing
        with lock:
            print(line, flush=True)

    late = [index for index, code in enumerate(codes) if code is None]
    if late:  # lines still in a pipe were printed before the stop: read them first
        left = settle if deadline is None else min(settle, deadline - 2 * grace - time.monotonic())
        time.sleep(max(0.0, left))
        for index in late:  # one that exited meanwhile keeps its own exit code
            codes[index] = procs[index].poll()
        late = [index for index in late if codes[index] is None]
    seen = {index: len(outputs[index]) for index in late}
    for index in late:
        say(f"{names[index]} passed its deadline; stopping it.")
    stop_groups([procs[index] for index in late], grace)
    for index in late:
        say(f"::error::{names[index]} timed out at its deadline; it was stopped with its process group.")
        codes[index] = TIMEOUT_CODE
    joined_by = time.monotonic() + join_timeout
    if deadline is not None:
        joined_by = min(joined_by, deadline)
    for name, pump in zip(names, pumps, strict=True):
        pump.join(max(0.0, joined_by - time.monotonic()))
        if pump.is_alive():
            say(f"::warning::{name} left its output open after exiting; not waiting for it.")
    for index in late:
        outputs[index] = outputs[index][: seen[index]]  # a new list: a live pump keeps the old one
        failed = [f"{path}::{test}" for path, tests in failed_tests(outputs[index]).items() for test in tests]
        if failed:
            say(f"::error::{names[index]} reported these failures before its deadline: {', '.join(failed)}")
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
    started = job_start()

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
                    sys.executable, "-m", "pytest", *stream, *PYTEST_FLAGS, *ISOLATION_FLAGS, *REPORT_FLAGS,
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
            [(RERUN_TAG, [sys.executable, "-m", "pytest", *targets, *PYTEST_FLAGS, *ISOLATION_FLAGS, *REPORT_FLAGS,
                          f"--basetemp={args.work / 'pytest-rerun'}"])],
            REPO_ROOT,
            [stream_env(args.work, "rerun")],
            deadline=runner_deadline,
        )
        return code

    serial_candidates(
        mine, codes, outputs, rerun,
        on_candidate=lambda path, tests, stream: _annotate(path, tests, stream, args.runner, context),
        # A re-run started later could not be stopped and read by the deadline.
        deadline=runner_deadline - STOP_BUDGET_SECONDS,
    )
    return 1 if any(codes) else 0


def serial_candidates(streams, codes, outputs, rerun, on_candidate=None, deadline=None, clock=time.monotonic):
    """The files that failed in a stream and passed alone, re-run serially.

    For each red stream (a timed-out one too, judged on the lines it printed
    before its stop), each test file its output reports failed (`failed_tests`)
    runs again through `rerun` with that stream's entries of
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
