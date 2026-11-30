"""TASK-43400: the UI lane's duration-balanced shards and where their durations come from.

The lane deals the census longest-first onto the least-loaded shard from
`scripts/ui_lane_durations.json`, and runs each shard's entries serially in
census order. The durations are recorded only from green UI shards of dev or
main runs, so a test that hangs on a pull request cannot raise its own share.
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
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
recorder = _load("ui_lane_durations")

ENTRIES = [f"Tests/UI/test_{n:02d}.py" for n in range(40)]
# Varied, deterministic seconds: 1 to 23, no two neighbours alike.
SECONDS = {entry: float((n * 37) % 23 + 1) for n, entry in enumerate(ENTRIES)}
#: Measured on 2026-11-29 runs: a shard's setup (checkout, setup-python, the
#: install), pytest's collection, and its teardown, whatever the shard holds.
FIXED_MINUTES = (51 + 48 + 6) / 60


def _lane():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/derived-artifacts.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"]["ui-fast-lane"]


@pytest.mark.parametrize("total", [1, 2, 5, 16, 40])
def test_every_entry_lands_in_exactly_one_shard_in_census_order(total):
    shards = checker.balanced_shards(ENTRIES, total, SECONDS)
    assert len(shards) == total and all(shards)
    assert sorted(entry for shard in shards for entry in shard) == sorted(ENTRIES)
    for shard in shards:
        assert shard == [entry for entry in ENTRIES if entry in shard]


def test_the_deal_is_the_same_however_the_durations_are_ordered():
    shuffled = dict(random.Random(3).sample(sorted(SECONDS.items()), len(SECONDS)))
    assert checker.balanced_shards(ENTRIES, 6, shuffled) == checker.balanced_shards(
        ENTRIES, 6, SECONDS
    )
    # Equal seconds break ties by census order and shard index: round-robin.
    flat = dict.fromkeys(ENTRIES, 5.0)
    assert checker.balanced_shards(ENTRIES, 4, flat) == [ENTRIES[i::4] for i in range(4)]


@pytest.mark.parametrize("total", [2, 3, 6, 10])
def test_the_deal_is_balanced_within_one_entry(total):
    loads = [
        sum(SECONDS[entry] for entry in shard)
        for shard in checker.balanced_shards(ENTRIES, total, SECONDS)
    ]
    heaviest = max(SECONDS.values())
    assert max(loads) - min(loads) <= heaviest
    assert max(loads) <= sum(SECONDS.values()) / total + heaviest


def test_an_untimed_entry_is_charged_the_default():
    entries = ["Tests/UI/test_new.py", "Tests/UI/test_old.py", "Tests/UI/test_small.py"]
    seconds = {"Tests/UI/test_old.py": checker.UNTIMED_SECONDS - 1, "Tests/UI/test_small.py": 1.0}
    # Charged UNTIMED_SECONDS, the new file is the heaviest and takes a shard alone.
    assert checker.balanced_shards(entries, 2, seconds) == [
        ["Tests/UI/test_new.py"],
        ["Tests/UI/test_old.py", "Tests/UI/test_small.py"],
    ]


def test_a_shard_outside_the_split_is_refused():
    with pytest.raises(ValueError):
        checker.balanced_shard(ENTRIES, 4, 4, SECONDS)
    with pytest.raises(ValueError):
        checker.balanced_shards(ENTRIES, 0, SECONDS)


def test_every_shard_fits_its_cap_at_its_recorded_worst():
    """The cap is the heaviest shard's recorded worst plus its fixed setup and
    collection, 5 min under: a hung test's report (about 3.3 min) still fits."""
    lane = _lane()
    total = len(lane["strategy"]["matrix"]["shard"])
    entries = checker.read_census(checker.CENSUS_PATH)
    seconds = checker.read_durations()
    shards = checker.balanced_shards(entries, total, seconds)
    assert sorted(entry for shard in shards for entry in shard) == sorted(entries)
    worst = max(
        sum(seconds.get(entry, checker.UNTIMED_SECONDS) for entry in shard) for shard in shards
    )
    assert FIXED_MINUTES + worst / 60 + 5 <= lane["timeout-minutes"]
    # All shards at once: the fewer, longer shards run in one wave.
    assert lane["strategy"]["max-parallel"] == total


@pytest.mark.parametrize("index", [0, 15])
def test_the_lane_prints_the_balanced_shard_from_the_committed_durations(index):
    run = next(s for s in _lane()["steps"] if s.get("name") == "Run the gated Tests/UI slice")
    assert "scripts/check_ui_pr_gate_census.py --shard" in run["run"]
    total = len(_lane()["strategy"]["matrix"]["shard"])
    printed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_ui_pr_gate_census.py"), "--shard", str(index), str(total)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    entries = checker.read_census(checker.CENSUS_PATH)
    assert printed == checker.balanced_shard(entries, index, total, checker.read_durations())


# Where durations may come from.

_RUN = {
    "id": 7,
    "path": ".github/workflows/derived-artifacts.yml",
    "event": "workflow_dispatch",
    "head_branch": "dev",
    "head_sha": "a" * 40,
}


@pytest.mark.parametrize(
    "change,refused",
    [
        ({}, False),  # the nightly regression on dev
        ({"event": "push", "head_branch": "main"}, False),
        ({"event": "push"}, False),
        ({"event": "pull_request"}, True),  # a PR's own hang must not count
        ({"head_branch": "fix/slow-test"}, True),  # a dispatch on a PR's branch
        ({"event": "schedule"}, True),
        ({"path": ".github/workflows/test.yml"}, True),
    ],
)
def test_only_dev_and_main_runs_may_supply_durations(change, refused):
    reason = recorder.run_refusal({**_RUN, **change})
    assert (reason is not None) is refused, reason


def test_only_green_ui_shards_are_read():
    jobs = [
        {"name": "UI Fast Lane (1)", "conclusion": "success"},
        {"name": "UI Fast Lane (2)", "conclusion": "failure"},
        {"name": "UI Fast Lane (3)", "conclusion": "cancelled"},  # cut at its cap
        {"name": "UI Fast Lane (4)", "conclusion": None},
        {"name": "PR Fast Lane", "conclusion": "success"},
    ]
    assert recorder.green_shards(jobs) == [jobs[0]]


def _log(*lines: tuple[int, str]) -> str:
    stamp = "UI Fast Lane\tUNKNOWN STEP\t2026-11-29T00:{m:02d}:{s:02d}.0000000Z {body}\n"
    return "".join(stamp.format(m=t // 60, s=t % 60, body=body) for t, body in lines)


def test_record_keeps_each_entrys_slowest_green_run_and_names_its_runs():
    entries = ["Tests/UI/test_a.py", "Tests/UI/test_b.py", "Tests/UI/test_c.py"]
    first = _log((0, "collected 2 items"), (10, "Tests/UI/test_a.py . [ 50%]"), (40, "Tests/UI/test_b.py . [100%]"))
    second = _log((0, "collected 1 item"), (25, "Tests/UI/test_a.py . [100%]"))
    data = recorder.record(entries, [(_RUN, [first]), ({**_RUN, "id": 8, "event": "push"}, [second])])
    # test_c.py ran in no green shard: no row, so the deal charges it the default.
    assert data["seconds"] == {"Tests/UI/test_a.py": 25.0, "Tests/UI/test_b.py": 30.0}
    assert [run["run_id"] for run in data["recorded_from"]] == [7, 8]
    assert all(run["green_shards"] == 1 for run in data["recorded_from"])
    with pytest.raises(ValueError, match="pull_request"):
        recorder.record(entries, [({**_RUN, "event": "pull_request"}, [first])])


def test_the_committed_durations_came_from_dev_or_main_runs():
    assert checker.durations_problems() == []
    data = json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8"))
    for run in data["recorded_from"]:
        assert recorder.run_refusal({**_RUN, **run, "id": run["run_id"]}) is None
    census = set(checker.read_census(checker.CENSUS_PATH))
    assert len(census & set(data["seconds"])) >= 0.9 * len(census)


@pytest.mark.parametrize(
    "text,problem",
    [
        ("{not json", "unreadable"),
        (json.dumps({"seconds": {}}), "no seconds"),
        (json.dumps({"recorded_from": [], "seconds": {"Tests/UI/test_a.py": 1}}), "names no run"),
        (
            json.dumps({"recorded_from": [{"event": "pull_request", "head_branch": "dev"}], "seconds": {"Tests/UI/test_a.py": 1}}),
            "may not supply them",
        ),
        (
            json.dumps({"recorded_from": [{"event": "push", "head_branch": "dev"}], "seconds": {"Tests/UI/test_a.py": -1}}),
            "times Tests/UI/test_a.py as -1",
        ),
    ],
)
def test_the_census_check_fails_on_durations_the_lane_cannot_use(tmp_path, text, problem):
    path = tmp_path / "ui_lane_durations.json"
    path.write_text(text, encoding="utf-8")
    problems = checker.durations_problems(path)
    assert problems and any(problem in found for found in problems), problems
