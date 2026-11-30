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


def _real_shards(total=None):
    entries = checker.read_census(checker.CENSUS_PATH)
    seconds = checker.read_durations()
    layout = checker.read_layouts().get("serial")
    return entries, seconds, checker.serial_deal(entries, total or checker.SERIAL_SHARDS, seconds, layout)


def test_every_shard_fits_its_cap_at_its_recorded_worst():
    """The cap is the heaviest shard's recorded worst plus its fixed setup and
    collection, 5 min under: a hung test's report (about 3.3 min) still fits.
    Only recorded seconds count (review I2): an entry no nightly has timed yet
    cannot fail a PR, which could not time it."""
    lane = _lane()
    total = len(lane["strategy"]["matrix"]["shard"])
    assert total == checker.SERIAL_SHARDS
    entries, seconds, shards = _real_shards()
    assert sorted(entry for shard in shards for entry in shard) == sorted(entries)
    assert all(shards)
    worst = max(sum(seconds.get(entry, 0.0) for entry in shard) for shard in shards)
    budget = lane["timeout-minutes"] - 5 - FIXED_MINUTES
    # GROWTH_MARGIN of the budget stays free for entries added before the next
    # recording; only a re-recording can change this sum.
    assert worst / 60 <= (1 - checker.GROWTH_MARGIN) * budget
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
    _, _, shards = _real_shards(total)
    assert printed == shards[index]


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
    # test_c.py ran in no green shard: a row with its places but no seconds,
    # so the deal charges it the default.
    seconds = {e: row["seconds"] for e, row in data["entries"].items() if "seconds" in row}
    assert seconds == {"Tests/UI/test_a.py": 25.0, "Tests/UI/test_b.py": 30.0}
    assert set(data["entries"]) == set(entries)
    assert all("shard" in row and "stream" in row for row in data["entries"].values())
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
    assert len(census & set(checker.read_durations())) >= 0.9 * len(census)
    # The file is what the recorder writes, one line per entry.
    assert checker.DURATIONS_PATH.read_text(encoding="utf-8") == recorder.dump(data)


_GOOD_RUN = [{"event": "push", "head_branch": "dev"}]


def _file(rows, runs=_GOOD_RUN):
    return json.dumps({"recorded_from": runs, "layouts": {}, "entries": rows})


@pytest.mark.parametrize(
    "text,problem",
    [
        ("{not json", "unreadable"),
        (_file({}), "no seconds"),
        (_file({"Tests/UI/test_a.py": {"seconds": 1}}, runs=[]), "names no run"),
        (
            _file({"Tests/UI/test_a.py": {"seconds": 1}}, runs=[{"event": "pull_request", "head_branch": "dev"}]),
            "may not supply them",
        ),
        (_file({"Tests/UI/test_a.py": {"seconds": -1}}), "times Tests/UI/test_a.py as -1"),
        # Review M1: not finite, or absurd.
        (_file({"Tests/UI/test_a.py": {"seconds": 1e308}}), "times Tests/UI/test_a.py as 1e+308"),
        ('{"recorded_from": [], "entries": {"Tests/UI/test_a.py": {"seconds": NaN}}}', "unreadable"),
        ('{"recorded_from": [], "entries": {"Tests/UI/test_a.py": {"seconds": Infinity}}}', "unreadable"),
        (_file({"Tests/UI/test_a.py": {"seconds": 1, "shard": -2}}), "places Tests/UI/test_a.py at shard -2"),
    ],
)
def test_the_census_check_fails_on_durations_the_lane_cannot_use(tmp_path, text, problem):
    path = tmp_path / "ui_lane_durations.json"
    path.write_text(text, encoding="utf-8")
    problems = checker.durations_problems(path)
    assert problems and any(problem in found for found in problems), problems


# Review I1: the deal is sticky.


def test_a_new_entry_moves_no_recorded_entry():
    seconds = dict(SECONDS)
    first = checker.balanced_shards(ENTRIES, 6, seconds)
    assigned = {entry: index for index, shard in enumerate(first) for entry in shard}
    grown = ENTRIES + ["Tests/UI/test_new.py"]
    after = checker.sticky_shards(grown, 6, seconds, assigned)
    for index, shard in enumerate(first):
        assert set(shard) <= set(after[index])
    lightest = min(range(6), key=lambda i: sum(seconds[e] for e in first[i]))
    assert "Tests/UI/test_new.py" in after[lightest]


def test_a_changed_duration_moves_no_entry():
    first = checker.balanced_shards(ENTRIES, 6, SECONDS)
    assigned = {entry: index for index, shard in enumerate(first) for entry in shard}
    slower = {**SECONDS, ENTRIES[5]: SECONDS[ENTRIES[5]] + 1.0}
    assert checker.sticky_shards(ENTRIES, 6, slower, assigned) == first


def test_a_shard_count_change_or_a_redeal_deals_every_entry_anew():
    first = checker.balanced_shards(ENTRIES, 6, SECONDS)
    assigned = {entry: index for index, shard in enumerate(first) for entry in shard}
    layout = {"shards": 6, "assigned": assigned}
    assert checker.serial_deal(ENTRIES, 6, SECONDS, layout) == first
    assert checker.serial_deal(ENTRIES, 5, SECONDS, layout) == checker.balanced_shards(ENTRIES, 5, SECONDS)
    # A place outside the shard count is not a place.
    assert checker.sticky_shards(ENTRIES, 6, SECONDS, {ENTRIES[0]: 9}) == checker.balanced_shards(
        ENTRIES, 6, SECONDS
    )


def test_recording_keeps_the_committed_places_and_places_new_entries():
    entries = ENTRIES[:12]
    seconds = {e: SECONDS[e] for e in entries}
    first = recorder.layouts_for(entries, seconds, set())
    grown = entries + ["Tests/UI/test_new.py"]
    again = recorder.layouts_for(grown, {**seconds, entries[0]: 99.0}, set(), first)
    for entry in entries:
        assert again["serial"]["assigned"][entry] == first["serial"]["assigned"][entry]
        assert again["hybrid"]["streams_assigned"][entry] == first["hybrid"]["streams_assigned"][entry]
    assert "Tests/UI/test_new.py" in again["serial"]["assigned"]


# Review M7: the real census with stale, empty or partial durations.


@pytest.mark.parametrize("kind", ["stale", "empty", "partial"])
def test_the_real_census_deals_whatever_the_durations_hold(kind):
    entries = checker.read_census(checker.CENSUS_PATH)
    recorded = checker.read_durations()
    layout = checker.read_layouts().get("serial")
    seconds, places = {
        "stale": ({"Tests/UI/test_gone.py": 50.0, **recorded}, {**layout, "assigned": {**layout["assigned"], "Tests/UI/test_gone.py": 3}}),
        "empty": ({}, None),
        "partial": (dict(list(recorded.items())[::3]), {**layout, "assigned": dict(list(layout["assigned"].items())[::2])}),
    }[kind]
    shards = checker.serial_deal(entries, checker.SERIAL_SHARDS, seconds, places)
    assert sorted(e for shard in shards for e in shard) == sorted(entries)
    assert all(shards)


def test_the_lane_fails_on_a_durations_file_it_cannot_read(tmp_path, monkeypatch):
    broken = tmp_path / "ui_lane_durations.json"
    broken.write_text("{truncated", encoding="utf-8")
    monkeypatch.setattr(checker, "DURATIONS_PATH", broken)
    with pytest.raises(ValueError):
        checker.main(["--shard", "0", str(checker.SERIAL_SHARDS)])
    with pytest.raises(ValueError):
        checker.main(["--hybrid-stream", "0", "0"])
    assert checker.main([]) == 1  # and the census check in preflight fails


def test_a_shard_index_outside_the_split_fails_the_lane():
    with pytest.raises(ValueError):
        checker.main(["--shard", str(checker.SERIAL_SHARDS), str(checker.SERIAL_SHARDS)])


def test_appending_to_the_real_census_moves_no_entry():
    """The review's case: one appended untimed entry moved 1,953 of 2,988
    entries under a full re-deal, and 1 s more on one entry about 1,400."""
    entries, seconds, shards = _real_shards()
    layout = checker.read_layouts()
    first_new, later_new = "Tests/UI/test_appended_first.py", "Tests/UI/test_appended_later.py"
    once = checker.serial_deal(entries + [first_new], checker.SERIAL_SHARDS, seconds, layout["serial"])
    twice = checker.serial_deal(
        entries + [first_new, later_new], checker.SERIAL_SHARDS, seconds, layout["serial"]
    )
    slower = checker.serial_deal(
        entries, checker.SERIAL_SHARDS, {**seconds, entries[100]: seconds.get(entries[100], 0) + 1}, layout["serial"]
    )
    assert slower == shards
    for index, shard in enumerate(shards):
        assert [e for e in once[index] if e != first_new] == shard
        assert [e for e in twice[index] if e not in (first_new, later_new)] == shard
        # A later append does not move an earlier untimed one either.
        assert (first_new in once[index]) == (first_new in twice[index])
    serial = set(checker.read_serial_only())
    streams, _ = checker.hybrid_deal(entries, seconds, serial, layout=layout["hybrid"])
    grown, _ = checker.hybrid_deal(entries + [first_new], seconds, serial, layout=layout["hybrid"])
    flat = [s for r in streams for s in r]
    assert [[e for e in s if e != first_new] for r in grown for s in r] == flat


def test_the_committed_layouts_place_every_census_entry_and_match_the_counts():
    data = json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8"))
    rows = data["entries"]
    census = checker.read_census(checker.CENSUS_PATH)
    serial_files = set(checker.read_serial_only())
    assert set(rows) == set(census)
    assert data["layouts"] == {
        "serial": {"shards": checker.SERIAL_SHARDS},
        "hybrid": {
            "runners": checker.HYBRID_RUNNERS,
            "streams": checker.HYBRID_STREAMS,
            "serial_shards": checker.HYBRID_SERIAL_SHARDS,
        },
    }
    for entry, row in rows.items():
        assert 0 <= row["shard"] < checker.SERIAL_SHARDS
        if entry.split("::", 1)[0] in serial_files:
            assert "stream" not in row and 0 <= row["serial_shard"] < checker.HYBRID_SERIAL_SHARDS
        else:
            assert "serial_shard" not in row
            assert 0 <= row["stream"] < checker.HYBRID_RUNNERS * checker.HYBRID_STREAMS


# Review M6: the recorder.


def test_a_selector_no_green_log_timed_stays_untimed():
    """test_y ran only in a red shard: no green log has its nodes, so it gets
    no row (the deal charges it the default) instead of a share of test_x's
    file time."""
    entries = ["Tests/UI/test_a.py::test_x", "Tests/UI/test_a.py::test_y"]
    green = _log(
        (0, "collected 1 item"),
        (30, "Tests/UI/test_a.py . [100%]"),
        (31, "29.00s call     Tests/UI/test_a.py::test_x"),
    )
    assert recorder.run_costs(entries, [green]) == {"Tests/UI/test_a.py::test_x": 30.0}


def test_the_recorder_pages_through_the_jobs_list(monkeypatch):
    pages = {1: [{"id": n} for n in range(100)], 2: [{"id": 100}, {"id": 101}]}
    asked = []

    def gh(path):
        page = int(path.rsplit("page=", 1)[1])
        asked.append(page)
        return json.dumps({"jobs": pages.get(page, [])})

    monkeypatch.setattr(recorder, "_gh", gh)
    assert [job["id"] for job in recorder._jobs("1")] == list(range(102))
    assert asked == [1, 2]


def test_the_recorder_uses_only_the_replays_public_parsing():
    source = (ROOT / "scripts" / "ui_lane_durations.py").read_text(encoding="utf-8")
    assert "_replay._" not in source
