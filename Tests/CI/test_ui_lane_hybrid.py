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
    layout = checker.read_layouts().get("hybrid")
    return entries, seconds, serial, checker.hybrid_deal(entries, seconds, serial, layout=layout)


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


def test_every_stream_and_serial_shard_fits_the_cap_at_its_recorded_worst():
    """A runner waits for its slowest stream: its four collections and its
    tests run beside the others, so both are charged CONTENTION; a serial
    shard pays one collection. Each stays 5 min under the hybrid job's cap.
    Only recorded seconds count (review I2): entries no nightly has timed
    cannot fail a PR, which could not time them."""
    _, seconds, _, (streams, serial) = _real_deal()
    cap = _jobs()["ui-fast-lane-hybrid"]["timeout-minutes"]
    cost = lambda part: sum(seconds.get(e, 0.0) for e in part) / 60
    c = checker.CONTENTION
    keep = 1 - checker.GROWTH_MARGIN  # free for entries added before the next recording
    for runner_streams in streams:
        budget = cap - 5 - SETUP_MINUTES - COLLECTION_MINUTES * c - TEARDOWN_MINUTES
        assert max(map(cost, runner_streams)) * c <= keep * budget
    for shard in serial:
        budget = cap - 5 - SETUP_MINUTES - COLLECTION_MINUTES - TEARDOWN_MINUTES
        assert cost(shard) <= keep * budget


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
    # Times beside three other streams are stored serial-equivalent.
    costs = recorder.run_costs(["Tests/UI/test_a.py", "Tests/UI/test_b.py"], [log])
    assert costs == pytest.approx(
        {"Tests/UI/test_a.py": 26 / checker.CONTENTION, "Tests/UI/test_b.py": 11 / checker.CONTENTION}
    )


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
    monkeypatch.setattr(runner, "run_tagged", lambda commands, cwd: (
        ([0, 1, 0, 0], [[], ["FAILED Tests/UI/test_x.py::t"], [], []]) if len(commands) > 1 else ([0], [[]])
    ))
    monkeypatch.setattr(runner._checker, "hybrid_deal", lambda *a, **k: (
        [[["Tests/UI/test_w.py"], ["Tests/UI/test_x.py"], ["Tests/UI/test_y.py"], ["Tests/UI/test_z.py"]]], [[]]
    ))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 1


# The candidate report and its proposed list change.


def test_candidates_are_read_from_a_job_log_and_proposed_once():
    log = (
        "2026-11-30T09:40:00.0000000Z ##[warning]Tests/UI/test_a.py: t failed in parallel stream 2\n"
        "2026-11-30T09:40:00.0000001Z "
        + runner.candidate_line("Tests/UI/test_a.py", ["test_one", "test_two"], 2, 4)
        + "\n2026-11-30T09:40:01.0000000Z "
        + runner.candidate_line("Tests/UI/test_gone.py", ["t"], 0, 1)
        + "\n"
    )
    found = candidates.candidates_from_log(log)
    assert found == [
        {"path": "Tests/UI/test_a.py", "tests": ["test_one", "test_two"], "stream": 2, "runner": 4},
        {"path": "Tests/UI/test_gone.py", "tests": ["t"], "stream": 0, "runner": 1},
    ]
    listed = "# header\nTests/UI/test_old.py # evidence\n"
    proposed = candidates.propose(
        listed, found + found, {"Tests/UI/test_a.py", "Tests/UI/test_old.py"}, "123", "2026-11-30"
    )
    assert proposed == listed + (
        "Tests/UI/test_a.py # test_one, test_two failed in hybrid run 123 (runner 4, stream 2)"
        " and passed serially in the same job (2026-11-30)\n"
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
    monkeypatch.setattr(policy, "edited_jobs", lambda base, head: {"ui-fast-lane-hybrid"})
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
    monkeypatch.setattr(runner, "run_tagged", lambda commands, cwd: ([0] * len(commands), [[] for _ in commands]))
    assert runner.main(["--runner", "0", "--work", str(tmp_path)]) == 0
    assert seen["layout"] == runner._checker.read_layouts().get("hybrid")
