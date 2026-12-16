"""TASK-43400 hybrid mode: concurrent census-ordered streams plus serial shards.

Owner decision 2026-11-30: most census entries run as HYBRID_STREAMS pytest
processes at once on each of HYBRID_RUNNERS runners; the files in
scripts/ui_lane_serial_only.txt run on serial shards exactly as the serial
lane runs them. The mode is gated on the repository variable UI_LANE_MODE
(and always on for the nightly), and a parallel failure is never retried to
green.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load("check_ui_pr_gate_census")
runner = _load("ui_lane_hybrid_runner")
candidates = _load("ui_lane_serial_candidates")
recorder = _load("ui_lane_durations")

#: Measured 2026-11-29: setup and teardown per job, and one pytest collection
#: (four run at once on a runner, so it is charged at the contention too).
SETUP_MINUTES, COLLECTION_MINUTES, TEARDOWN_MINUTES = 51 / 60, 48 / 60, 6 / 60


def _jobs():
    return yaml.safe_load(
        (ROOT / ".github/workflows/derived-artifacts.yml").read_text(encoding="utf-8")
    )["jobs"]


def _real_deal():
    entries = checker.read_census(checker.CENSUS_PATH)
    seconds = checker.read_durations()
    serial = set(checker.read_serial_only())
    return entries, seconds, serial, checker.stored_hybrid_deal(entries)


def test_every_census_entry_runs_exactly_once_across_streams_and_serial_shards():
    entries, _, _, (streams, serial) = _real_deal()
    dealt = [e for runner_streams in streams for stream in runner_streams for e in stream]
    dealt += [e for shard in serial for e in shard]
    assert sorted(dealt) == sorted(entries)
    assert len(streams) == checker.HYBRID_RUNNERS
    assert all(len(r) == checker.HYBRID_STREAMS and all(r) for r in streams)
    assert len(serial) == checker.HYBRID_SERIAL_SHARDS and all(serial)


def test_serial_only_files_never_land_in_a_parallel_stream():
    _, _, serial_files, (streams, serial) = _real_deal()
    assert serial_files, "the seeded list"
    for runner_streams in streams:
        for stream in runner_streams:
            assert not {e.split("::", 1)[0] for e in stream} & serial_files
    assert {e.split("::", 1)[0] for shard in serial for e in shard} <= serial_files


def test_each_stream_and_serial_shard_keeps_census_order():
    entries, _, _, (streams, serial) = _real_deal()
    position = {entry: index for index, entry in enumerate(entries)}
    for part in [s for r in streams for s in r] + serial:
        assert [position[e] for e in part] == sorted(position[e] for e in part)


def _hybrid_overruns(path=None, c=None):
    """The parts of the hybrid deal from the durations file at `path` (the
    committed one by default) over their pin, as (part, minutes, limit).

    A runner waits for its slowest stream. Its four collections run beside
    each other, so they are charged the contention c (the file's latest
    measured one, else the planning figure, unless `c` is given); its tests
    are charged their recorded stream seconds, else their serial seconds times
    c (review I-1). A serial shard pays one collection and its serial seconds.
    Each keeps GROWTH_MARGIN of the budget the hybrid job's cap leaves after
    5 min for a hung test's report (free for entries added before the next
    recording). Only recorded seconds count (review I2): entries no nightly
    has timed cannot fail a PR, which could not time them.
    """
    path = path or checker.DURATIONS_PATH
    entries = checker.read_census(checker.CENSUS_PATH)
    seconds = checker.read_durations(path)
    c = checker.contention(path) if c is None else c
    in_stream = checker.stream_costs(seconds, checker.read_stream_seconds(path), c)
    streams, serial = checker.stored_hybrid_deal(entries, path)
    cap = _jobs()["ui-fast-lane-hybrid"]["timeout-minutes"]
    keep = 1 - checker.GROWTH_MARGIN
    stream_limit = keep * (cap - 5 - SETUP_MINUTES - COLLECTION_MINUTES * c - TEARDOWN_MINUTES)
    serial_limit = keep * (cap - 5 - SETUP_MINUTES - COLLECTION_MINUTES - TEARDOWN_MINUTES)
    loads = [(f"runner {r} stream {i}", in_stream, stream_limit, part)
             for r, runner_streams in enumerate(streams) for i, part in enumerate(runner_streams)]
    loads += [(f"serial shard {i}", seconds, serial_limit, shard) for i, shard in enumerate(serial)]
    over = []
    for name, cost, limit, part in loads:
        minutes = sum(cost.get(e, 0.0) for e in part) / 60
        if minutes > limit:
            over.append((name, round(minutes, 2), round(limit, 2)))
    return over


def test_every_stream_and_serial_shard_fits_the_cap_at_its_recorded_worst():
    assert _hybrid_overruns() == []


#: ADR-103's sizing note for the owner (Measurements per mode) and the
#: workflow's sizing comment: until stream times are recorded the hybrid pin
#: breaks at a measured c of about 1.56; a stream holds at most about 32
#: recorded stream-minutes.
ADR_CONTENTION_LIMIT = (1.55, 1.58)
ADR_STREAM_MINUTES = 32


def _assert_the_adr_figures_hold(path=None):
    """Review of 2026-11-30, Important 1: the c figure holds only while no
    stream time is recorded. After a hybrid recording the pin charges stream
    times as measured, and c prices only the untimed entries and the four
    collections, so a healthy re-record must not fail on it."""
    path = path or checker.DURATIONS_PATH
    cap = _jobs()["ui-fast-lane-hybrid"]["timeout-minutes"]
    keep = 1 - checker.GROWTH_MARGIN
    c = checker.PLANNING_CONTENTION
    budget = keep * (cap - 5 - SETUP_MINUTES - COLLECTION_MINUTES * c - TEARDOWN_MINUTES)
    assert round(budget) == ADR_STREAM_MINUTES
    if not checker.read_stream_seconds(path):
        fits, breaks = ADR_CONTENTION_LIMIT
        assert _hybrid_overruns(path, c=fits) == []
        assert _hybrid_overruns(path, c=breaks) != []


def test_the_hybrid_pin_breaks_at_the_contention_the_adr_names():
    _assert_the_adr_figures_hold()
    adr = (ROOT / "backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/derived-artifacts.yml").read_text(encoding="utf-8")
    assert "until stream times are recorded, the hybrid pin" in adr
    assert "Until stream\n    # times are recorded, the pin (15% margin) holds up to c of about 1.56" in workflow
    for text in (adr, " ".join(workflow.replace("#", " ").split())):
        assert "about 1.56" in text and f"about {ADR_STREAM_MINUTES} recorded stream-minutes" in text


def _durations_tests():
    """test_ui_lane_durations.py's helpers (its runtime-deal check)."""
    spec = importlib.util.spec_from_file_location(
        "_ui_lane_durations_tests", ROOT / "Tests" / "CI" / "test_ui_lane_durations.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_NIGHTLY = {
    "id": 46500000001,
    "path": recorder.WORKFLOW_PATH,
    "event": "workflow_dispatch",
    "head_branch": "dev",
    "head_sha": "f" * 40,
}


def _hybrid_recorded(tmp_path, monkeypatch):
    """The committed durations file after the recorder records a hybrid
    nightly onto it, and that run's measured c.

    The nightly ran each streamed entry the file times at what the hybrid
    pin charges it now (its stream seconds, else its serial seconds times the
    latest c), and the serial shard at its serial seconds. Third review: so
    the recording adds no load the pins do not already count. Untimed
    entries stay untimed, as the pins count only recorded seconds, and the
    shift guard is off, since a real c may sit anywhere in the clamp. Only
    the logs' parsing is replaced by those times (its own tests are in
    test_ui_lane_durations.py).
    """
    entries = checker.read_census(checker.CENSUS_PATH)
    seconds = checker.read_durations()
    charges = checker.stream_costs(seconds, checker.read_stream_seconds(), checker.contention())
    streams, serial = checker.stored_hybrid_deal(entries)
    stream_times = {
        e: charges[e] for runner_streams in streams for part in runner_streams for e in part if e in charges
    }
    serial_times = {e: seconds[e] for shard in serial for e in shard if e in seconds}
    monkeypatch.setattr(recorder, "measure_run", lambda entries, logs: (serial_times, stream_times))
    runner_log = "2026-12-01T09:20:00.0000000Z [stream 0] collected 1 item\n"
    logs = [runner_log] * checker.HYBRID_RUNNERS + ["2026-12-01T09:20:00.0000000Z collected 2 items\n"]
    data = recorder.record(
        entries,
        [(_NIGHTLY, logs)],
        set(checker.read_serial_only()),
        checker.read_layouts(),
        json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8")),
        max_shift=None,
    )
    path = tmp_path / "ui_lane_durations.json"
    path.write_text(recorder.dump(data), encoding="utf-8")
    return path, data["recorded_from"][-1]["contention"]


def test_the_pins_hold_after_a_healthy_hybrid_recording(tmp_path, monkeypatch):
    """Review of 2026-11-30, Important 1: the first healthy re-record PR after
    a hybrid nightly must not turn Tests/CI red. On the file it writes, the
    hybrid pin, the ADR's figures, and every mode's runtime deal and the
    serial pin all hold whenever they hold on the committed file."""
    path, c = _hybrid_recorded(tmp_path, monkeypatch)
    assert checker.durations_problems(path) == []
    assert checker.read_stream_seconds(path)
    assert checker.contention(path) == c
    assert checker.MIN_CONTENTION <= c <= checker.MAX_CONTENTION
    assert _hybrid_overruns(path) == []
    _assert_the_adr_figures_hold(path)
    entries = checker.read_census(checker.CENSUS_PATH)
    _durations_tests()._assert_runtime_deals_hold(entries, set(checker.read_serial_only()), path=path)


def test_the_deal_is_deterministic_and_balances_streams():
    entries = [f"Tests/UI/test_{n:02d}.py" for n in range(30)]
    seconds = {e: float((n * 7) % 11 + 1) for n, e in enumerate(entries)}
    serial = {"Tests/UI/test_03.py", "Tests/UI/test_17.py"}
    first = checker.hybrid_deal(entries, seconds, serial, runners=2, streams=3, serial_shards=1)
    assert first == checker.hybrid_deal(entries, dict(reversed(seconds.items())), serial, 2, 3, 1)
    streams, shards = first
    assert shards == [["Tests/UI/test_03.py", "Tests/UI/test_17.py"]]
    loads = [sum(seconds[e] for e in s) for r in streams for s in r]
    assert max(loads) - min(loads) <= max(seconds.values())


def test_the_hybrid_matrix_lists_exactly_the_checkers_legs():
    job = _jobs()["ui-fast-lane-hybrid"]
    legs = job["strategy"]["matrix"]["include"]
    assert legs == [{"leg": "runner", "slot": i} for i in range(checker.HYBRID_RUNNERS)] + [
        {"leg": "serial", "slot": i} for i in range(checker.HYBRID_SERIAL_SHARDS)
    ]
    assert job["strategy"]["fail-fast"] is False
    steps = {step.get("name"): step for step in job["steps"]}
    assert steps["Run the gated Tests/UI streams"]["if"] == "matrix.leg == 'runner'"
    assert "scripts/ui_lane_hybrid_runner.py --runner" in steps["Run the gated Tests/UI streams"]["run"]
    serial = steps["Run the gated Tests/UI serial shard"]
    assert serial["if"] == "matrix.leg == 'serial'"
    assert "--hybrid-serial" in serial["run"] and 'test "${#SHARD[@]}" -gt 0' in serial["run"]
    # The serial lane's install line, and no xdist anywhere (TASK-32908).
    serial_lane = {s.get("name"): s for s in _jobs()["ui-fast-lane"]["steps"]}
    install = "Install fast-lane dependencies"
    assert steps[install]["run"] == serial_lane[install]["run"]
    assert "xdist" not in yaml.safe_dump(job) and " -n " not in yaml.safe_dump(job)
    assert "-n" not in runner.PYTEST_FLAGS and "--dist" not in runner.PYTEST_FLAGS


def test_the_runner_uses_the_serial_lanes_pytest_flags():
    run = next(s for s in _jobs()["ui-fast-lane"]["steps"] if s.get("name") == "Run the gated Tests/UI slice")["run"]
    for flag in runner.PYTEST_FLAGS:
        assert flag.split("=")[0] in run, flag


# The runner: tagged streams, the job's verdict, serial-list candidates.


def test_each_streams_lines_are_tagged_and_every_exit_code_is_kept(tmp_path, capsys):
    say = [sys.executable, "-c"]
    codes, outputs = runner.run_tagged(
        [
            ("[stream 0] ", [*say, "print('a'); print('b')"]),
            ("[stream 1] ", [*say, "import sys; print('c'); sys.exit(3)"]),
        ],
        tmp_path,
    )
    assert codes == [0, 3]
    assert outputs == [["a", "b"], ["c"]]
    printed = capsys.readouterr().out.splitlines()
    assert sorted(printed) == ["[stream 0] a", "[stream 0] b", "[stream 1] c"]


def test_a_tagged_runner_log_splits_back_into_streams_and_drops_reruns():
    log = (
        "2026-11-30T01:00:00.0000000Z Runner 1/6, stream 0: 2 Tests/UI entries.\n"
        "2026-11-30T01:00:01.0000000Z [stream 0] collected 1 item\n"
        "2026-11-30T01:00:02.0000000Z [stream 1] collected 1 item\n"
        "2026-11-30T01:00:13.0000000Z [stream 1] Tests/UI/test_b.py . [100%]\n"
        "2026-11-30T01:00:27.0000000Z [stream 0] Tests/UI/test_a.py . [100%]\n"
        "2026-11-30T01:00:40.0000000Z [rerun] Tests/UI/test_a.py . [100%]\n"
    )
    first, second = recorder.split_streams(log)
    assert "test_a.py" in first and "test_b.py" not in first and "[stream" not in first
    assert "test_b.py" in second and "rerun" not in first + second
    # Each stream is timed as its own sequence: test_a 26 s, test_b 11 s.
    assert recorder._replay.log_seconds(first)["Tests/UI/test_a.py"] == 26.0
    assert recorder._replay.log_seconds(second)["Tests/UI/test_b.py"] == 11.0


def test_gh_run_view_lines_split_into_streams_too():
    """Review minor 5: `gh run view --log` prefixes each line with the job and
    step names and a tab."""
    prefix = "UI Fast Lane (hybrid) (runner, 0)\tRun the gated Tests/UI streams\t"
    log = (
        f"{prefix}2026-11-30T01:00:01.0000000Z [stream 0] collected 1 item\n"
        f"{prefix}2026-11-30T01:00:02.0000000Z [stream 1] collected 1 item\n"
        f"{prefix}2026-11-30T01:00:13.0000000Z [stream 1] Tests/UI/test_b.py . [100%]\n"
        f"{prefix}2026-11-30T01:00:27.0000000Z [stream 0] Tests/UI/test_a.py . [100%]\n"
    )
    first, second = recorder.split_streams(log)
    assert recorder._replay.log_seconds(first)["Tests/UI/test_a.py"] == 26.0
    assert recorder._replay.log_seconds(second)["Tests/UI/test_b.py"] == 11.0


def test_failed_tests_are_read_from_pytest_short_summaries():
    lines = [
        "FAILED Tests/UI/test_a.py::test_one - AssertionError: x",
        "ERROR Tests/UI/test_b.py::test_two[p-1] - RuntimeError",
        "FAILED Tests/UI/test_a.py::test_three",
        "ERROR Tests/UI/test_c.py - ImportError",
        "PASSED Tests/UI/test_d.py::test_four",
    ]
    assert runner.failed_tests(lines) == {
        "Tests/UI/test_a.py": ["test_one", "test_three"],
        "Tests/UI/test_b.py": ["test_two[p-1]"],
        "Tests/UI/test_c.py": ["(collection or setup)"],
    }


def test_a_file_that_passes_alone_is_a_candidate_and_one_that_fails_alone_is_not():
    streams = [
        ["Tests/UI/test_a.py", "Tests/UI/test_b.py::test_x"],
        ["Tests/UI/test_c.py"],
    ]
    outputs = [
        ["FAILED Tests/UI/test_a.py::test_one", "FAILED Tests/UI/test_b.py::test_x"],
        [],
    ]
    reran = []

    def rerun(targets):
        reran.append(targets)
        return 0 if targets == ["Tests/UI/test_a.py"] else 1  # test_b fails alone too

    found = runner.serial_candidates(streams, [1, 0], outputs, rerun)
    assert found == [("Tests/UI/test_a.py", ["test_one"], 0)]
    assert reran == [["Tests/UI/test_a.py"], ["Tests/UI/test_b.py::test_x"]]
    assert runner.serial_candidates(streams, [0, 0], [[], []], rerun) == []


def test_serial_reruns_stop_at_the_cap():
    paths = [f"Tests/UI/test_{n}.py" for n in range(runner.MAX_RERUN_FILES + 3)]
    found = runner.serial_candidates(
        [paths], [1], [[f"FAILED {p}::t" for p in paths]], lambda targets: 0
    )
    assert len(found) == runner.MAX_RERUN_FILES


def test_a_red_stream_fails_the_runner_even_when_its_rerun_passes(monkeypatch, tmp_path):
    """Never retried to green: the job's exit is the streams' verdict."""
    monkeypatch.setattr(runner, "run_tagged", lambda commands, cwd, envs=None, deadline=None: (
        ([0, 1, 0, 0], [[], ["FAILED Tests/UI/test_x.py::t"], [], []]) if len(commands) > 1 else ([0], [[]])
    ))
    monkeypatch.setattr(runner._checker, "stored_hybrid_deal", lambda *a, **k: (
        [[["Tests/UI/test_w.py"], ["Tests/UI/test_x.py"], ["Tests/UI/test_y.py"], ["Tests/UI/test_z.py"]]], [[]]
    ))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 1


def _gone(pid: int, within: float = 10.0) -> bool:
    """Whether `pid` is gone (killed and reaped) within `within` seconds."""
    import os
    import time

    until = time.monotonic() + within
    while time.monotonic() < until:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_stream_past_its_deadline_is_stopped_with_its_children(tmp_path, capsys):
    """Review minor 1 and the third review's minor 1: the stream and a
    grandchild holding its stdout are stopped as a group. The grandchild
    ignores SIGINT and SIGTERM and outlives its leader, so only the SIGKILL
    sent to the group after the leader exits stops it. The job reports the
    stream and does not hang on the pipe."""
    import time

    grandchild = (
        "import os, signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); print(os.getpid(), flush=True); time.sleep(60)"
    )
    child = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {grandchild!r}]); time.sleep(60)"
    started = time.monotonic()
    codes, outputs = runner.run_tagged(
        [("[stream 0] ", [sys.executable, "-c", "print('ok')"]), ("[stream 1] ", [sys.executable, "-c", child])],
        tmp_path,
        deadline=time.monotonic() + 5 + 2 * 1 + 2,  # stopped 5 s in
        join_timeout=2,
        grace=1,
    )
    assert codes == [0, runner.TIMEOUT_CODE]
    assert time.monotonic() - started < 30
    assert "::error::stream 1 timed out" in capsys.readouterr().out
    (pid,) = [int(line) for line in outputs[1] if line.strip().isdigit()]
    assert _gone(pid), f"grandchild {pid} outlived its stream"


def _stop_a_stream(tmp_path, monkeypatch, source: str, *, late_failed_line: bool = False):
    """Run ``source`` as Tests/UI/test_stop.py in one stream, as the runner
    runs one (its report plugin, from the repository root, no PYTHONPATH),
    and stop it at its deadline. ``source`` may use ``HANGING``, a path its
    hung test touches once it has started.

    TASK-43751: the stream's deadline wait ends when the hung test has
    started, so the tests before it have results. A fixed 10 s let a loaded
    machine stop the child before it reported (output ending at
    ``collected 2 items``); the stop, the junit and the summary stay real.

    ``late_failed_line``: the pump is behind (TASK-46192 review). It reads
    each ``FAILED`` line only 0.1 s after the deadline wait has ended,
    though the stream printed it before.

    Returns:
        The exit codes, the outputs and the junit path.
    """
    import os
    import subprocess
    import threading
    import time

    cut = threading.Event()
    if late_failed_line:
        pump = runner._pump

        class _Behind(list):
            def append(self, line):
                if line.startswith("FAILED"):
                    cut.wait(60)
                    time.sleep(0.1)
                self.sink.append(line)

        def behind(source, tag, sink, lock):
            held = _Behind()
            held.sink = sink
            pump(source, tag, held, lock)

        monkeypatch.setattr(runner, "_pump", behind)

    tests = tmp_path / "Tests" / "UI"
    tests.mkdir(parents=True)
    hanging = tmp_path / "test_hangs.started"
    (tests / "test_stop.py").write_text(f"HANGING = {str(hanging)!r}\n{source}", encoding="utf-8")

    class _Stream(subprocess.Popen):
        deadline_waited = False

        def wait(self, timeout=None):
            if timeout is None or self.deadline_waited:
                return super().wait(timeout)
            # run_tagged's deadline wait: it times out once test_hangs has
            # started (or at the real deadline, a bound, if it never does).
            self.deadline_waited = True
            until = time.monotonic() + timeout
            while not hanging.exists() and time.monotonic() < until:
                if self.poll() is not None:
                    return self.returncode
                time.sleep(0.05)
            cut.set()
            raise subprocess.TimeoutExpired(self.args, timeout)

    monkeypatch.setattr(subprocess, "Popen", _Stream)
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("PYTEST_ADDOPTS", "PYTHONPATH") and not k.startswith("PYTEST_XDIST")
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    junit = tmp_path / "ui-stream-0.xml"
    argv = [
        sys.executable, "-m", "pytest", str(tests / "test_stop.py"), "-ra", "-p", "no:cacheprovider",
        *runner.REPORT_FLAGS, "--noconftest", "--rootdir", str(tmp_path), "-c", os.devnull,
        f"--junitxml={junit}",
    ]
    started = time.monotonic()
    codes, outputs = runner.run_tagged(
        [("[stream 0] ", argv)], ROOT, [env],
        deadline=time.monotonic() + 120 + 2 * 2 + 2,  # a bound: see _Stream
        join_timeout=2,
        grace=2,
    )
    assert hanging.exists(), outputs[0]
    assert codes == [runner.TIMEOUT_CODE], outputs[0]
    assert time.monotonic() - started < 120
    return codes, outputs, junit


def test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids(tmp_path, monkeypatch):
    """Third review, minor 2: SIGINT first, so pytest stops at the hung test
    and still writes its junit; the serial re-runs read the FAILED lines the
    stream printed before its stop."""
    _, outputs, junit = _stop_a_stream(
        tmp_path, monkeypatch,
        "import pathlib, time\n\n\ndef test_fails():\n    assert False\n\n\n"
        "def test_hangs():\n    time.sleep(1)  # the runner has read test_fails' report\n"
        "    pathlib.Path(HANGING).touch()\n    time.sleep(120)\n",
    )
    assert runner.failed_tests(outputs[0]) == {"Tests/UI/test_stop.py": ["test_fails"]}, outputs[0]
    report = junit.read_text(encoding="utf-8")
    assert 'name="test_fails"' in report and "<failure" in report


def test_a_reported_failure_keeps_its_files_progress_line(tmp_path):
    """TASK-46192 review: the report plugin prints a failure without resetting
    the reporter's current file, so the file is named once and its progress
    (`[NN%]`) still ends its results."""
    import os

    tests = tmp_path / "Tests" / "UI"
    tests.mkdir(parents=True)
    (tests / "test_stop.py").write_text(
        "def test_a():\n    pass\n\n\ndef test_b():\n    assert False\n\n\ndef test_c():\n    pass\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_ADDOPTS", "PYTEST_XDIST"))}
    # PY_COLORS=0 beats an inherited FORCE_COLOR (test.yml sets it), which
    # would wrap the progress characters in colour codes.
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONPATH=str(ROOT), PY_COLORS="0")
    argv = [
        sys.executable, "-m", "pytest", "Tests/UI/test_stop.py", "-p", "no:cacheprovider",
        *runner.REPORT_FLAGS, "--noconftest", "--rootdir", str(tmp_path), "-c", os.devnull,
    ]
    (code,), (lines,) = runner.run_tagged([("[stream 0] ", argv)], tmp_path, [env])
    assert code == 1, lines
    assert sum(line.startswith("Tests/UI/test_stop.py ") for line in lines) == 1, lines
    assert any(re.fullmatch(r"[.F]+ +\[100%\]", line) for line in lines), lines  # the file's results go on
    assert "FAILED Tests/UI/test_stop.py::test_b - assert False" in lines, lines


def test_a_failure_still_in_the_pipe_at_the_stop_counts(tmp_path, monkeypatch, capsys):
    """TASK-46192 review: the stream printed its FAILED line before the stop,
    but the pump had not read it yet. The pumps get `SETTLE_SECONDS` before
    the stop, so it still counts, is annotated, and is printed before the
    stop line."""
    _, outputs, _ = _stop_a_stream(
        tmp_path, monkeypatch,
        "import pathlib, signal, time\n\n\ndef test_fails():\n    assert False\n\n\n"
        "def test_hangs():\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    pathlib.Path(HANGING).touch()\n    time.sleep(120)\n",
        late_failed_line=True,
    )
    printed = capsys.readouterr().out
    assert runner.failed_tests(outputs[0]) == {"Tests/UI/test_stop.py": ["test_fails"]}, outputs[0]
    assert printed.index("FAILED Tests/UI/test_stop.py::test_fails") < printed.index(
        "stream 0 passed its deadline; stopping it."
    )
    assert "reported these failures before its deadline: Tests/UI/test_stop.py::test_fails" in printed


def test_a_stream_that_exits_while_settling_keeps_its_own_exit_code(tmp_path, monkeypatch, capsys):
    """TASK-46192 review: nightly 48959954247's runner 3 stream 3 printed
    `368 passed, 3 skipped` before its cutoff and was still exiting at it,
    so it was stopped and reported as timed out (124). A stream that exits
    during the settle is now judged by its own exit code and output.

    The deadline wait is made to time out at once, so the stream is late
    whatever the machine's speed. It exits on its own 0.5 s later, inside a
    3 s settle."""
    import subprocess
    import time

    class _Late(subprocess.Popen):
        def wait(self, timeout=None):
            if timeout is not None and timeout > 0:
                raise subprocess.TimeoutExpired(self.args, timeout)  # the cutoff, now
            return super().wait(timeout)

    monkeypatch.setattr(subprocess, "Popen", _Late)
    child = "import sys, time; print('collected 1 item', flush=True); time.sleep(0.5); print('1 passed'); sys.exit(0)"
    codes, outputs = runner.run_tagged(
        [("[stream 0] ", [sys.executable, "-c", child])], tmp_path,
        deadline=time.monotonic() + 60, join_timeout=2, grace=1, settle=3,
    )
    assert codes == [0], outputs
    assert outputs == [["collected 1 item", "1 passed"]]
    assert "timed out" not in capsys.readouterr().out


def test_a_stream_killed_at_its_deadline_still_reports_its_failure(tmp_path, monkeypatch, capsys):
    """TASK-46192: nightly 48959954247's runner 6 stream 2 ignored its SIGINT
    (pytest ran on) and was killed, so it printed no summary and the failure
    in ``test_scoped_collapsible_select_rules.py .F.`` had no message. Each
    failure is now printed when it happens, so a stream killed with no
    summary and no junit has still reported it, with its message."""
    _, outputs, junit = _stop_a_stream(
        tmp_path, monkeypatch,
        "import pathlib, signal, time\n\n\n"
        "def test_fails():\n    assert 6 * 7 == 41, 'the failure message'\n\n\n"
        "def test_hangs():\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    time.sleep(1)  # the runner has read test_fails' report\n"
        "    pathlib.Path(HANGING).touch()\n    time.sleep(120)\n",
    )
    assert not junit.exists() and not any("short test summary" in line for line in outputs[0])
    assert runner.failed_tests(outputs[0]) == {"Tests/UI/test_stop.py": ["test_fails"]}, outputs[0]
    assert any("the failure message" in line for line in outputs[0]), outputs[0]
    assert (
        "::error::stream 0 reported these failures before its deadline: Tests/UI/test_stop.py::test_fails"
        in capsys.readouterr().out
    )


def test_a_failure_the_stop_itself_causes_is_not_a_stream_result(tmp_path, monkeypatch, capsys):
    """TASK-46192: a SIGINT that lands in an asyncio test cancels it, that
    test fails, and pytest runs on (reproduced on the scoped collapsible
    file). Only what a stream printed before its stop is its result: the
    failure is still printed, but neither annotated nor re-run."""
    _, outputs, _ = _stop_a_stream(
        tmp_path, monkeypatch,
        "import pathlib, signal, time\n\n\n"
        "def test_fails():\n    assert False\n\n\n"
        "def test_interrupted():\n"
        "    def stopped(signum, frame):\n        raise AssertionError('failed by the stop')\n\n"
        "    signal.signal(signal.SIGINT, stopped)\n"
        "    time.sleep(1)  # the runner has read test_fails' report\n"
        "    pathlib.Path(HANGING).touch()\n    time.sleep(120)\n\n\n"
        "def test_after():\n    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n    time.sleep(120)\n",
    )
    printed = capsys.readouterr().out
    assert "FAILED Tests/UI/test_stop.py::test_interrupted - AssertionError: failed by the stop" in printed
    assert printed.index("stream 0 passed its deadline; stopping it.") < printed.index(
        "FAILED Tests/UI/test_stop.py::test_interrupted"
    )
    assert runner.failed_tests(outputs[0]) == {"Tests/UI/test_stop.py": ["test_fails"]}, outputs[0]
    assert "::error::stream 0 reported these failures before its deadline: Tests/UI/test_stop.py::test_fails\n" in printed


def test_the_runner_deadlines_fit_the_hybrid_jobs_cap():
    """Third review, minor 3: the deadlines count from the job's first step,
    which stamps its start, so only "Set up job" comes before them; each
    deadline is when the processes are gone, the stop's grace included."""
    job = _jobs()["ui-fast-lane-hybrid"]
    first = job["steps"][0]
    assert first["name"] == "Stamp the job start"
    assert first["run"] == f'echo "{runner.JOB_START_ENV}=$(date +%s)" >> "$GITHUB_ENV"'
    cap = job["timeout-minutes"]
    assert runner.JOB_CAP_MINUTES == cap
    assert runner.STOP_BUDGET_SECONDS == 2 * runner.STOP_GRACE_SECONDS + runner.JOIN_SECONDS
    set_up_job = 1  # before the first step: the runner's own set-up (seconds), rounded up
    assert set_up_job + runner.STREAM_DEADLINE_MINUTES <= cap - 4  # re-runs, upload, teardown
    assert set_up_job + runner.RUNNER_DEADLINE_MINUTES <= cap - 1  # upload, teardown
    assert runner.STREAM_DEADLINE_MINUTES < runner.RUNNER_DEADLINE_MINUTES
    assert 2 * runner.STOP_GRACE_SECONDS <= 60


@pytest.mark.parametrize(
    "stamp,ago",
    [
        (lambda now: str(int(now - 300)), 300),
        (lambda now: str(int(now - 44 * 60)), 44 * 60),
        (lambda now: "", 0),
        (lambda now: "soon", 0),
        (lambda now: "nan", 0),
        (lambda now: str(int(now + 120)), 0),  # a skewed clock
        # Third review, minor 2: older than the job's cap is not this job's.
        (lambda now: "0", 0),
        (lambda now: str(int(now - 46 * 60)), 0),
    ],
)
def test_the_job_start_comes_from_the_stamp_else_now(stamp, ago):
    import time

    started = runner.job_start({runner.JOB_START_ENV: stamp(time.time())})
    assert time.monotonic() - started == pytest.approx(ago, abs=2)
    assert time.monotonic() - runner.job_start({}) == pytest.approx(0, abs=2)


def test_the_tagged_run_returns_by_its_deadline_even_with_a_pipe_held_open(tmp_path, capsys):
    """Third review, minor 1: the whole stop and the pumps' join fit before
    the deadline. The stream ignores SIGINT and SIGTERM, so its stop takes
    both graces; its grandchild left the group (its own session), so no
    group signal reaches it, and it holds the stream's stdout open."""
    import os
    import signal
    import time

    escaped = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
    child = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"subprocess.Popen([sys.executable, '-c', {escaped!r}], start_new_session=True); time.sleep(60)"
    )
    deadline = time.monotonic() + 3 + 2 * 1 + 2  # stopped 3 s in
    outputs = [[]]
    try:
        codes, outputs = runner.run_tagged(
            [("[stream 0] ", [sys.executable, "-c", child])], tmp_path,
            deadline=deadline, join_timeout=2, grace=1,
        )
        returned = time.monotonic()
        assert codes == [runner.TIMEOUT_CODE]
        assert returned <= deadline + 0.5
        assert "left its output open" in capsys.readouterr().out
    finally:
        for pid in [int(line) for line in outputs[0] if line.strip().isdigit()]:
            os.kill(pid, signal.SIGKILL)


def test_no_serial_rerun_starts_within_the_stop_budget_of_the_runner_deadline(monkeypatch, tmp_path):
    """Third review, minor 1: a re-run started later could not be stopped
    and read by the runner's deadline."""
    import time

    monkeypatch.setenv(runner.JOB_START_ENV, str(int(time.time())))
    monkeypatch.setattr(runner, "run_tagged", lambda commands, cwd, envs=None, deadline=None: (
        [0] * len(commands), [[] for _ in commands]
    ))
    seen = {}
    monkeypatch.setattr(runner, "serial_candidates", lambda *args, **kwargs: seen.update(kwargs))
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 0
    latest = runner.RUNNER_DEADLINE_MINUTES * 60 - runner.STOP_BUDGET_SECONDS
    assert seen["deadline"] - time.monotonic() == pytest.approx(latest, abs=5)


def _has_report_plugin(argv: list[str]) -> bool:
    return any(argv[i : i + 2] == ["-p", "scripts.ui_lane_hybrid_runner"] for i in range(len(argv)))


def test_a_serial_rerun_loads_the_report_plugin_too(monkeypatch, tmp_path):
    """TASK-46192: a re-run can be stopped at the runner's deadline too."""
    calls = []

    def fake(commands, cwd, envs=None, deadline=None):
        calls.append(commands)
        if len(commands) > 1:
            return [0, 1, 0, 0], [[], ["FAILED Tests/UI/test_x.py::t"], [], []]
        return [0], [[]]

    monkeypatch.setattr(runner, "run_tagged", fake)
    monkeypatch.setattr(runner._checker, "stored_hybrid_deal", lambda *a, **k: (
        [[["Tests/UI/test_w.py"], ["Tests/UI/test_x.py"], ["Tests/UI/test_y.py"], ["Tests/UI/test_z.py"]]], [[]]
    ))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    runner.main(["--runner", "0", "--work", str(tmp_path)])
    (rerun,) = calls[1]
    assert rerun[0] == runner.RERUN_TAG and _has_report_plugin(rerun[1])


def test_the_report_plugin_loads_from_the_repository_root():
    """The streams run `python -m pytest` from the repository root with no
    PYTHONPATH; `-p scripts.ui_lane_hybrid_runner` must import there."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTHONPATH")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", os.devnull, "--noconftest", *runner.REPORT_FLAGS, "--version"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_each_stream_is_isolated(monkeypatch, tmp_path):
    """Review minor 4: no shared config root, its own TMPDIR, no cache provider."""
    monkeypatch.setenv("TLDW_TEST_CONFIG_ROOT", "/shared")
    monkeypatch.setenv("TLDW_TEST_CONFIG_ROOT_OWNER", "1")
    seen = {}

    def fake(commands, cwd, envs=None, deadline=None):
        seen.setdefault("commands", commands)
        seen.setdefault("envs", envs)
        seen.setdefault("deadline", deadline)
        return [0] * len(commands), [[] for _ in commands]

    monkeypatch.setattr(runner, "run_tagged", fake)
    import time

    monkeypatch.setenv(runner.JOB_START_ENV, str(int(time.time() - 300)))
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 0
    envs = seen["envs"]
    assert len(envs) == checker.HYBRID_STREAMS
    assert len({env["TMPDIR"] for env in envs}) == checker.HYBRID_STREAMS
    for index, ((_, argv), env) in enumerate(zip(seen["commands"], envs, strict=True)):
        assert "TLDW_TEST_CONFIG_ROOT" not in env and "TLDW_TEST_CONFIG_ROOT_OWNER" not in env
        assert env["TMPDIR"].startswith(str(tmp_path))
        assert argv[argv.index("-p") + 1] == "no:cacheprovider"
        assert _has_report_plugin(argv)
        assert f"--basetemp={tmp_path / f'pytest-stream-{index}'}" in argv
        assert "-n" not in argv and not any(a.startswith("--numprocesses") for a in argv)
    # Counted from the job's stamped start, 5 min ago.
    left = seen["deadline"] - time.monotonic()
    assert left == pytest.approx(runner.STREAM_DEADLINE_MINUTES * 60 - 300, abs=5)


@pytest.mark.parametrize("args", [["--runner", "-1"], ["--runner", str(checker.HYBRID_RUNNERS)]])
def test_the_runner_refuses_an_index_outside_its_legs(tmp_path, args):
    with pytest.raises(ValueError, match="not in range"):
        runner.main([*args, "--work", str(tmp_path)])


@pytest.mark.parametrize(
    "args",
    [
        ["--hybrid-stream", "-1", "0"],
        ["--hybrid-stream", "0", "-1"],
        ["--hybrid-stream", str(checker.HYBRID_RUNNERS), "0"],
        ["--hybrid-stream", "0", str(checker.HYBRID_STREAMS)],
        ["--hybrid-serial", "-1"],
        ["--hybrid-serial", str(checker.HYBRID_SERIAL_SHARDS)],
        ["--shard", "-1", str(checker.SERIAL_SHARDS)],
    ],
)
def test_the_lane_refuses_an_index_outside_its_parts(args):
    """Review minor 6: a negative index would pick a part from the end and
    run it twice."""
    with pytest.raises(ValueError, match="not in range"):
        checker.main(args)


def test_each_candidate_is_annotated_as_soon_as_its_rerun_passes():
    """Review minor 2: reported at once, and no re-run starts past the deadline."""
    paths = ["Tests/UI/test_a.py", "Tests/UI/test_b.py", "Tests/UI/test_c.py"]
    events = []
    clock = iter([0, 1, 99]).__next__

    def rerun(targets):
        events.append(("rerun", targets[0]))
        return 0

    found = runner.serial_candidates(
        [paths], [1], [[f"FAILED {p}::t" for p in paths]], rerun,
        on_candidate=lambda path, tests, stream: events.append(("annotate", path)),
        deadline=10, clock=clock,
    )
    assert events == [
        ("rerun", "Tests/UI/test_a.py"), ("annotate", "Tests/UI/test_a.py"),
        ("rerun", "Tests/UI/test_b.py"), ("annotate", "Tests/UI/test_b.py"),
    ]
    assert [path for path, _, _ in found] == paths[:2]


def test_a_candidate_annotation_names_its_run_and_both_explanations(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_HEAD_REF", "feature/x")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    runner._annotate("Tests/UI/test_a.py", ["t"], 2, 4, runner.run_context())
    out = capsys.readouterr().out
    assert "::warning title=Serial-list candidate::" in out
    assert "(pull_request on feature/x)" in out
    assert "passes alone" in out and "timing race" in out and "leaked from a stream predecessor" in out
    assert "| pull_request on feature/x" in out
    assert "pull_request on feature/x" in summary.read_text(encoding="utf-8")


# The candidate report and its proposed list change.


def test_candidates_are_read_from_a_job_log_and_proposed_once():
    log = (
        "2026-11-30T09:40:00.0000000Z ##[warning]Tests/UI/test_a.py: t failed in parallel stream 2\n"
        "2026-11-30T09:40:00.0000001Z "
        + runner.candidate_line("Tests/UI/test_a.py", ["test_one", "test_two"], 2, 4, "workflow_dispatch on dev")
        + "\n2026-11-30T09:40:01.0000000Z "
        + runner.candidate_line("Tests/UI/test_gone.py", ["t"], 0, 1, "pull_request on feature/x")
        + "\n"
    )
    found = candidates.candidates_from_log(log)
    assert found == [
        {"path": "Tests/UI/test_a.py", "tests": ["test_one", "test_two"], "stream": 2, "runner": 4,
         "context": "workflow_dispatch on dev"},
        {"path": "Tests/UI/test_gone.py", "tests": ["t"], "stream": 0, "runner": 1,
         "context": "pull_request on feature/x"},
    ]
    listed = "# header\nTests/UI/test_old.py # evidence\n"
    proposed = candidates.propose(
        listed, found + found, {"Tests/UI/test_a.py", "Tests/UI/test_old.py"}, "123", "2026-11-30"
    )
    assert proposed == listed + (
        "Tests/UI/test_a.py # test_one, test_two failed in hybrid run 123 (runner 4, stream 2,"
        " workflow_dispatch on dev) and passed serially in the same job (2026-11-30)\n"
    )
    assert candidates.propose(listed, [], set(), "1", "d") == listed


def test_a_proposed_line_passes_the_serial_list_check(tmp_path):
    entries = ["Tests/UI/test_a.py", "Tests/UI/test_b.py::test_x"]
    listed = tmp_path / "serial.txt"
    listed.write_text(
        candidates.propose("# header\n", [{"path": "Tests/UI/test_b.py", "tests": ["test_x"], "stream": 1, "runner": 0}],
                           {"Tests/UI/test_a.py", "Tests/UI/test_b.py"}, "9", "2026-11-30"),
        encoding="utf-8",
    )
    assert checker.serial_only_problems(entries, listed) == []


# The serial-only list's validation.


@pytest.mark.parametrize(
    "text,problem",
    [
        ("Tests/UI/test_gone.py # evidence\n", "does not list"),
        ("Tests/UI/test_a.py # one\nTests/UI/test_a.py # two\n", "twice"),
        ("Tests/UI/test_a.py\n", "no evidence"),
        ("Tests/UI/test_a.py # \n", "no evidence"),
    ],
)
def test_the_census_check_rejects_a_serial_list_it_cannot_trust(tmp_path, text, problem):
    listed = tmp_path / "serial.txt"
    listed.write_text("# header\n" + text, encoding="utf-8")
    problems = checker.serial_only_problems(["Tests/UI/test_a.py"], listed)
    assert problems and any(problem in found for found in problems), problems


def test_the_committed_serial_list_is_valid_and_seeded_from_the_trials():
    entries = checker.read_census(checker.CENSUS_PATH)
    assert checker.serial_only_problems(entries) == []
    listed = checker.read_serial_only()
    assert "Tests/UI/test_console_character_section_collapsed_render.py" in listed
    assert all("2026-" in reason for reason in listed.values())


def test_an_edit_inside_the_hybrid_job_runs_the_ui_lane(monkeypatch):
    policy = _load_policy()
    # *_: ui_lane also passes the path and the watched jobs (TASK-42839).
    monkeypatch.setattr(policy, "edited_jobs", lambda base, head, *_: {"ui-fast-lane-hybrid"})
    assert policy.ui_lane([("M", policy.LANE_WORKFLOW)], "a" * 40, "b" * 40) == (
        True,
        f"An edit inside ui-fast-lane-hybrid in {policy.LANE_WORKFLOW}",
    )
    assert "ui-fast-lane-hybrid" in _jobs() and set(policy.UI_LANE_JOBS) <= set(_jobs())


def _load_policy():
    spec = importlib.util.spec_from_file_location("tier_policy", ROOT / "scripts/ci/tier_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_hybrid_deal_keeps_each_stored_place():
    """Review I1: a new entry, or a slower one, moves no stored entry; a file
    joining the serial list leaves its stream, and nothing else moves."""
    entries = [f"Tests/UI/test_{n:02d}.py" for n in range(30)]
    seconds = {e: float((n * 7) % 11 + 1) for n, e in enumerate(entries)}
    streams, serial = checker.hybrid_deal(entries, seconds, set(), 2, 3, 1)
    flat = [s for r in streams for s in r]
    layout = {
        "runners": 2, "streams": 3, "serial_shards": 1,
        "streams_assigned": {e: i for i, s in enumerate(flat) for e in s},
        "serial_assigned": {},
    }
    grown = entries + ["Tests/UI/test_new.py"]
    moved = "Tests/UI/test_04.py"
    after, after_serial = checker.hybrid_deal(
        grown, {**seconds, entries[0]: 50.0}, {moved}, 2, 3, 1, layout=layout
    )
    after_flat = [s for r in after for s in r]
    for index, stream in enumerate(flat):
        assert set(stream) - {moved} <= set(after_flat[index])
    assert after_serial == [[moved]]
    assert sum("Tests/UI/test_new.py" in s for s in after_flat) == 1
    # Another stream count re-deals everything.
    assert checker.hybrid_deal(entries, seconds, set(), 2, 2, 1, layout=layout) == checker.hybrid_deal(
        entries, seconds, set(), 2, 2, 1
    )


def test_the_runner_runs_the_stored_layout(monkeypatch, tmp_path):
    seen = {}

    def deal(entries, seconds, serial, **kwargs):
        seen.update(kwargs)
        return [[["Tests/UI/test_a.py"]] * checker.HYBRID_STREAMS], [["Tests/UI/test_b.py"]]

    monkeypatch.setattr(runner._checker, "hybrid_deal", deal)
    monkeypatch.setattr(
        runner, "run_tagged",
        lambda commands, cwd, envs=None, deadline=None: ([0] * len(commands), [[] for _ in commands]),
    )
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 0
    assert seen["layout"] == runner._checker.read_layouts().get("hybrid")
    # Review I-1: the streams are balanced by stream costs, at the latest c.
    c = runner._checker.contention()
    assert seen["stream_untimed"] == runner._checker.UNTIMED_SECONDS * c
    assert seen["stream_cost"] == runner._checker.stream_costs(
        runner._checker.read_durations(), runner._checker.read_stream_seconds(), c
    )


class _Proc:
    def __init__(self, returncode):
        self.pid, self._returncode = 4242, returncode

    def poll(self):
        return self._returncode


@pytest.mark.parametrize("returncode", [0, 1])
def test_a_refused_signal_to_an_exited_streams_group_is_not_an_error(
    monkeypatch, returncode
):
    """macOS answers killpg on a group holding only the unreaped leader with EPERM."""

    def refuse(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(runner.os, "killpg", refuse)
    runner._signal_group(_Proc(returncode), 2)


def test_a_refused_signal_to_a_running_streams_group_still_raises(monkeypatch):
    def refuse(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(runner.os, "killpg", refuse)
    with pytest.raises(PermissionError):
        runner._signal_group(_Proc(None), 2)
