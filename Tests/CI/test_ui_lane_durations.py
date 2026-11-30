"""TASK-43400: the UI lane's duration-balanced shards and where their durations come from.

The lane deals the census longest-first onto the least-loaded shard from
`scripts/ui_lane_durations.json`, and runs each shard's entries serially in
census order. The durations are recorded only from green UI shards of dev or
main runs, so a test that hangs on a pull request cannot raise its own share.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import re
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


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    # Review of 2026-11-30, Important 2: coverage is measured against the census
    # the file was recorded for, its own rows, which no append or removal
    # changes. The recorder refuses to write less (`coverage_refusal`).
    assert recorder.coverage_refusal(data, list(data["entries"])) is None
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
    rows = {e: {"seconds": s} for e, s in seconds.items()}
    first = recorder.layouts_for(entries, rows, set(), 1.3)
    grown = entries + ["Tests/UI/test_new.py"]
    again = recorder.layouts_for(grown, {**rows, entries[0]: {"seconds": 99.0}}, set(), 1.3, first)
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


@pytest.mark.parametrize("unplaced", [0, 200])
def test_appending_to_the_real_census_moves_no_entry(unplaced):
    """The review's case: one appended untimed entry moved 1,953 of 2,988
    entries under a full re-deal, and 1 s more on one entry about 1,400.

    Fourth review's mutation pass: entries appended since the recording have
    no stored place and are placed by load at run time, so a changed
    duration may move them; no stored entry moves. `unplaced` is how many
    such entries an earlier PR appended."""
    real, seconds, _ = _real_shards()
    entries = real + [f"Tests/UI/test_appended_earlier_{n:03d}.py" for n in range(unplaced)]
    layout = checker.read_layouts()
    shards = checker.serial_deal(entries, checker.SERIAL_SHARDS, seconds, layout["serial"])
    first_new, later_new = "Tests/UI/test_appended_first.py", "Tests/UI/test_appended_later.py"
    once = checker.serial_deal(entries + [first_new], checker.SERIAL_SHARDS, seconds, layout["serial"])
    twice = checker.serial_deal(
        entries + [first_new, later_new], checker.SERIAL_SHARDS, seconds, layout["serial"]
    )
    slower = checker.serial_deal(
        entries, checker.SERIAL_SHARDS, {**seconds, entries[100]: seconds.get(entries[100], 0) + 1}, layout["serial"]
    )
    stored = layout["serial"]["assigned"]
    assert entries[100] in stored
    assert [[e for e in s if e in stored] for s in slower] == [[e for e in s if e in stored] for s in shards]
    for index, shard in enumerate(shards):
        assert [e for e in once[index] if e != first_new] == shard
        assert [e for e in twice[index] if e not in (first_new, later_new)] == shard
        # A later append does not move an earlier untimed one either.
        assert (first_new in once[index]) == (first_new in twice[index])
    streams, _ = checker.stored_hybrid_deal(entries)
    grown, _ = checker.stored_hybrid_deal(entries + [first_new])
    flat = [s for r in streams for s in r]
    assert [[e for e in s if e != first_new] for r in grown for s in r] == flat


def test_every_stored_place_is_valid_for_the_committed_counts():
    """Review I-2: only what the run time needs. Rows of entries that left the
    census are ignored, census entries without a row are placed at run time,
    and a serial-list file's stream place is ignored (its entries go to the
    serial shards), so a PR that appends or removes entries, or lists a file,
    need not touch the durations file."""
    data = json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8"))
    assert data["layouts"] == {
        "serial": {"shards": checker.SERIAL_SHARDS},
        "hybrid": {
            "runners": checker.HYBRID_RUNNERS,
            "streams": checker.HYBRID_STREAMS,
            "serial_shards": checker.HYBRID_SERIAL_SHARDS,
        },
    }
    for entry, row in data["entries"].items():
        assert 0 <= row.get("shard", 0) < checker.SERIAL_SHARDS, entry
        assert 0 <= row.get("stream", 0) < checker.HYBRID_RUNNERS * checker.HYBRID_STREAMS, entry
        assert 0 <= row.get("serial_shard", 0) < checker.HYBRID_SERIAL_SHARDS, entry


def _assert_runtime_deals_hold(entries, serial_files, serial_path=None, path=None):
    """What a PR's lanes run: each mode's deal from the durations file at
    `path` (the committed one by default) covers the census exactly once, in
    census order, with no empty part, serial-list files only on serial shards,
    and the recorded serial loads under their pin."""
    path = path or checker.DURATIONS_PATH
    position = {entry: index for index, entry in enumerate(entries)}
    shards = checker.serial_deal(
        entries, checker.SERIAL_SHARDS, checker.read_durations(path), checker.read_layouts(path).get("serial")
    )
    streams, serial = checker.stored_hybrid_deal(entries, path, serial_path=serial_path)
    parts = [*shards]
    hybrid_parts = [s for r in streams for s in r] + serial
    for group in (parts, hybrid_parts):
        assert sorted(e for part in group for e in part) == sorted(entries)
        assert all(group)
        for part in group:
            assert [position[e] for e in part] == sorted(position[e] for e in part)
    assert not {e.split("::", 1)[0] for s in hybrid_parts[: -len(serial)] for e in s} & serial_files
    seconds = checker.read_durations(path)
    budget = _lane()["timeout-minutes"] - 5 - FIXED_MINUTES
    worst = max(sum(seconds.get(e, 0.0) for e in shard) for shard in shards)
    assert worst / 60 <= (1 - checker.GROWTH_MARGIN) * budget


def test_an_append_passes_without_touching_the_durations_file():
    entries = checker.read_census(checker.CENSUS_PATH)
    _assert_runtime_deals_hold(entries + ["Tests/UI/test_appended.py"], set(checker.read_serial_only()))


def test_an_append_of_more_entries_than_a_census_relative_pin_allowed_passes():
    """Review of 2026-11-30, Important 2: with 2,832 of 2,988 entries timed, a
    90% pin measured against the live census failed once 159 more untimed
    entries were appended. Tests/CI measures the file against its own rows.
    The append is sized from the file (third review), so a re-record that
    times more entries does not change what this shows."""
    entries = checker.read_census(checker.CENSUS_PATH)
    data = json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8"))
    timed = sum("seconds" in data["entries"].get(entry, {}) for entry in entries)
    # Enough untimed entries to take a census-relative measure under 90%.
    appended = max(1, math.ceil(timed / recorder.MIN_TIMED_SHARE) - len(entries) + 1)
    grown = entries + [f"Tests/UI/test_appended_{n:04d}.py" for n in range(appended)]
    assert recorder.coverage_refusal(data, grown) is not None  # the old, census-relative measure
    assert recorder.coverage_refusal(data, list(data["entries"])) is None  # what Tests/CI checks
    _assert_runtime_deals_hold(grown, set(checker.read_serial_only()))


def test_the_recorder_refuses_to_write_a_file_timing_under_90_percent(monkeypatch, tmp_path, capsys):
    """The 90% rule is checked where the census is the recorded one: writing.

    Third review: both halves are built from the entries the file times, so
    a PR that appends, removes or serial-lists entries changes neither (a
    layout-only pass over the live census would add, prune or move rows)."""
    out = tmp_path / "ui_lane_durations.json"
    out.write_text(checker.DURATIONS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    committed = json.loads(out.read_text(encoding="utf-8"))
    timed = [
        entry for entry in checker.read_census(checker.CENSUS_PATH)
        if "seconds" in committed["entries"].get(entry, {})
    ]
    monkeypatch.setattr(recorder._checker, "read_census", lambda path: timed)
    # Every entry timed: a layout-only pass writes what `record` makes of it.
    assert recorder.main(["--layout-only", "--out", str(out)]) == 0
    before = out.read_text(encoding="utf-8")
    layouts = checker.read_layouts(checker.DURATIONS_PATH)
    serial_files = set(checker.read_serial_only())
    assert before == recorder.dump(recorder.record(timed, [], serial_files, layouts, committed))
    # One untimed entry more than a ninth of the timed ones: under 90%.
    grown = timed + [f"Tests/UI/test_untimed_{n:04d}.py" for n in range(len(timed) // 9 + 1)]
    monkeypatch.setattr(recorder._checker, "read_census", lambda path: grown)
    capsys.readouterr()
    assert recorder.main(["--layout-only", "--out", str(out)]) == 2
    err = capsys.readouterr().err
    assert "refused:" in err and f"of {len(grown)} census entries, under 90%" in err
    assert out.read_text(encoding="utf-8") == before


def test_coverage_counts_estimated_times_and_only_census_entries():
    data = {"entries": {
        "Tests/UI/test_a.py": {"seconds": 1.0},
        "Tests/UI/test_b.py": {"seconds": 2.0, "stream_seconds": 2.6, "estimated": True},
        "Tests/UI/test_gone.py": {"seconds": 3.0},
    }}
    timed, new = ["Tests/UI/test_a.py", "Tests/UI/test_b.py"], ["Tests/UI/test_new.py"]
    assert recorder.coverage_refusal(data, timed * 9 + new * 2) is None  # exactly 90%
    refusal = recorder.coverage_refusal(data, timed * 9 + new * 3)
    assert refusal is not None and "would time 18 of 21 census entries" in refusal


def test_a_removal_passes_without_touching_the_durations_file():
    entries = checker.read_census(checker.CENSUS_PATH)
    _assert_runtime_deals_hold(entries[:100] + entries[103:], set(checker.read_serial_only()))


def test_a_serial_list_addition_passes_without_touching_the_durations_file(tmp_path):
    """As a reviewed `ui_lane_serial_candidates.py --write` PR would make it."""
    candidates = _load_script("ui_lane_serial_candidates")
    entries = checker.read_census(checker.CENSUS_PATH)
    listed = checker.SERIAL_ONLY_PATH.read_text(encoding="utf-8")
    added = "Tests/UI/test_screen_navigation.py"
    assert added in {e.split("::", 1)[0] for e in entries}
    proposed = candidates.propose(
        listed,
        [{"path": added, "tests": ["test_x"], "stream": 1, "runner": 2}],
        {e.split("::", 1)[0] for e in entries},
        "46400000000",
        "2026-12-01",
    )
    path = tmp_path / "ui_lane_serial_only.txt"
    path.write_text(proposed, encoding="utf-8")
    assert checker.serial_only_problems(entries, path) == []
    serial_files = set(checker.read_serial_only(path))
    assert added in serial_files
    _assert_runtime_deals_hold(entries, serial_files, serial_path=path)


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
    assert [job["id"] for job in recorder.run_jobs("1")] == list(range(102))
    assert asked == [1, 2]


def test_the_recorder_uses_only_the_replays_public_parsing():
    source = (ROOT / "scripts" / "ui_lane_durations.py").read_text(encoding="utf-8")
    assert "_replay._" not in source


# Owner decision 2026-11-30: each recording of a hybrid run measures its own
# contention against the stored serial-equivalent seconds.


def _stream_log(streams: list[list[tuple[str, float]]]) -> str:
    """A hybrid runner's job log: each stream's files, back to back, tagged."""
    import datetime

    start = datetime.datetime(2026, 11, 30, 1, 0, 0)
    stamp = lambda s: (start + datetime.timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S.%f0Z")
    lines = []
    for index, files in enumerate(streams):
        clock = 0.0
        lines.append((clock, f"{stamp(clock)} [stream {index}] collected {len(files)} items"))
        for path, spent in files:
            clock += spent
            lines.append((clock, f"{stamp(clock)} [stream {index}] {path} . [ 50%]"))
    # The raw job log `gh api .../jobs/{id}/logs` returns: "<stamp> <line>".
    return "".join(f"{line}\n" for _, line in sorted(lines, key=lambda x: x[0]))


_CAL = [f"Tests/UI/test_cal_{n:03d}.py" for n in range(120)]
_STORED = {entry: 10.0 + (n % 7) for n, entry in enumerate(_CAL)}


def _stored(seconds, runs=()):
    return {"recorded_from": list(runs), "entries": {e: {"seconds": s} for e, s in seconds.items()}}
_HYBRID_RUN = {**_RUN, "id": 9}


def _hybrid_logs(c: float, extra: tuple[str, float] | None = None):
    files = [(entry, _STORED[entry] * c) for entry in _CAL]
    if extra:
        files.append(extra)
    return [_stream_log([files[0::2], files[1::2]])]


def test_a_hybrid_recording_keeps_each_modes_times_and_measures_its_contention():
    """Review I-1: stream times are stored raw; serial times stay serial; c is
    the summed stream time over the summed serial time of the entries with
    both, and only an entry with no measured serial time gets one estimated."""
    new = ("Tests/UI/test_new_file.py", 26.0)
    data = recorder.record(
        _CAL + [new[0]], [(_HYBRID_RUN, _hybrid_logs(1.6, new))], stored=_stored(_STORED)
    )
    (run,) = data["recorded_from"]
    assert run["hybrid_runners"] == 1
    assert run["contention"] == pytest.approx(1.6, abs=0.01)
    assert run["calibration_entries"] == len(_CAL)
    rows = data["entries"]
    cal = rows[_CAL[3]]
    assert cal["seconds"] == _STORED[_CAL[3]] and "estimated" not in cal
    assert cal["stream_seconds"] == pytest.approx(_STORED[_CAL[3]] * 1.6, abs=0.05)
    fresh = rows[new[0]]
    assert fresh["stream_seconds"] == pytest.approx(26.0, abs=0.05)
    assert fresh["seconds"] == pytest.approx(26.0 / 1.6, abs=0.1) and fresh["estimated"] is True
    # A later serial run's time replaces the estimate.
    log = _log((0, "collected 1 item"), (17, f"{new[0]} . [100%]"))
    again = recorder.record(_CAL + [new[0]], [({**_RUN, "id": 10}, [log])], stored=data)
    assert again["entries"][new[0]] == {**again["entries"][new[0]], "seconds": 17.0}
    assert "estimated" not in again["entries"][new[0]]
    assert again["entries"][new[0]]["stream_seconds"] == fresh["stream_seconds"]
    assert [r["run_id"] for r in again["recorded_from"]] == [9, 10]


def test_a_serial_recording_needs_no_calibration():
    log = _log((0, "collected 1 item"), (12, "Tests/UI/test_cal_000.py . [100%]"))
    data = recorder.record(["Tests/UI/test_cal_000.py"], [(_RUN, [log])])
    assert "contention" not in data["recorded_from"][0]
    assert data["entries"]["Tests/UI/test_cal_000.py"]["seconds"] == 12.0


@pytest.mark.parametrize(
    "stored,c,reason",
    [
        ({}, 1.4, "cannot calibrate"),  # a first recording: nothing stored
        (dict(list(_STORED.items())[:60]), 1.4, "needs 100"),
        ({e: 1.5 for e in _CAL}, 1.4, "outside [1.0, 2.5]"),  # stored times not comparable
        (_STORED, 0.8, "outside [1.0, 2.5]"),
        (_STORED, 3.1, "outside [1.0, 2.5]"),
    ],
)
def test_a_hybrid_run_that_cannot_be_calibrated_refuses_the_recording(stored, c, reason):
    with pytest.raises(ValueError, match=re.escape(reason)):
        recorder.record(_CAL, [(_HYBRID_RUN, _hybrid_logs(c))], stored=_stored(stored))


def test_estimated_serial_times_never_calibrate():
    """An estimate was derived from a c; calibrating against it is circular."""
    stored = {"recorded_from": [], "entries": {e: {"seconds": s, "stream_seconds": s * 1.3, "estimated": True} for e, s in _STORED.items()}}
    with pytest.raises(ValueError, match="cannot calibrate"):
        recorder.record(_CAL, [(_HYBRID_RUN, _hybrid_logs(1.4))], stored=stored)


def test_the_recorders_cli_says_why_it_refuses(monkeypatch, tmp_path, capsys):
    out = tmp_path / "ui_lane_durations.json"
    out.write_text(checker.DURATIONS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    before = out.read_text(encoding="utf-8")
    monkeypatch.setattr(recorder, "run_jobs", lambda run_id: [{"id": 1, "name": "UI Fast Lane (hybrid) (runner, 0)", "conclusion": "success"}])
    monkeypatch.setattr(recorder, "green_shards", lambda jobs: jobs)
    monkeypatch.setattr(recorder._checker, "read_census", lambda path: list(_CAL))
    # The committed seconds do not time these synthetic entries: no calibration.
    monkeypatch.setattr(recorder, "_gh", lambda path: json.dumps(_HYBRID_RUN) if path.endswith("runs/9") else _hybrid_logs(1.4)[0])
    assert recorder.main(["9", "--out", str(out)]) == 2
    assert "cannot calibrate" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == before


def test_cap_math_uses_the_latest_measured_contention(tmp_path):
    path = tmp_path / "d.json"

    def write(runs):
        path.write_text(json.dumps({"recorded_from": runs, "layouts": {}, "entries": {}}), encoding="utf-8")

    write([{"run_id": 5, "hybrid_runners": 0}])
    assert checker.contention(path) == checker.PLANNING_CONTENTION == 1.3
    write([{"run_id": 7, "hybrid_runners": 6, "contention": 1.52}, {"run_id": 5, "hybrid_runners": 6, "contention": 1.41}])
    assert checker.contention(path) == 1.52
    assert checker.contention() in (checker.PLANNING_CONTENTION, *[
        run.get("contention") for run in json.loads(checker.DURATIONS_PATH.read_text())["recorded_from"]
    ])


@pytest.mark.parametrize(
    "run,ok",
    [
        ({"hybrid_runners": 0}, True),
        ({"hybrid_runners": 6, "contention": 1.4, "calibration_entries": 2000}, True),
        ({"hybrid_runners": 6}, False),
        ({"hybrid_runners": 6, "contention": 1.4, "calibration_entries": 50}, False),
        ({"hybrid_runners": 6, "contention": 9.0, "calibration_entries": 2000}, False),
        ({"hybrid_runners": 6, "contention": True, "calibration_entries": 2000}, False),
    ],
)
def test_the_census_check_requires_a_measured_contention_for_hybrid_runs(tmp_path, run, ok):
    path = tmp_path / "d.json"
    runs = [{"event": "workflow_dispatch", "head_branch": "dev", "run_id": 1, **run}]
    path.write_text(_file({"Tests/UI/test_a.py": {"seconds": 1}}, runs=runs), encoding="utf-8")
    problems = checker.durations_problems(path)
    assert (problems == []) is ok, problems


# Third review of 2026-11-30, minor 4: a measured c far from the previous one.


def _measured_run(c):
    return {
        "run_id": 5, "event": "workflow_dispatch", "head_branch": "dev",
        "hybrid_runners": 6, "contention": c, "calibration_entries": 120,
    }


@pytest.mark.parametrize(
    "previous,c,refused",
    [(1.3, 1.45, False), (1.3, 1.6, False), (1.3, 1.7, True), (2.0, 1.45, True), (None, 2.4, False)],
)
def test_a_contention_far_from_the_previous_one_is_refused_unless_accepted(previous, c, refused):
    stored = _stored(_STORED, [] if previous is None else [_measured_run(previous)])

    def record(**kwargs):
        return recorder.record(_CAL, [(_HYBRID_RUN, _hybrid_logs(c))], stored=stored, **kwargs)

    if refused:
        with pytest.raises(ValueError, match="from the previous measured .*stale.*--accept-contention-shift"):
            record()
        data = record(max_shift=None)
    else:
        data = record()
    assert data["recorded_from"][-1]["contention"] == pytest.approx(c, abs=0.01)


def test_the_recorders_cli_records_a_contention_shift_only_when_told(monkeypatch, tmp_path, capsys):
    out = tmp_path / "ui_lane_durations.json"
    out.write_text(json.dumps({**_stored(_STORED, [_measured_run(1.1)]), "layouts": {}}), encoding="utf-8")
    monkeypatch.setattr(recorder, "run_jobs", lambda run_id: [{"id": 1, "name": "UI Fast Lane (hybrid) (runner, 0)", "conclusion": "success"}])
    monkeypatch.setattr(recorder, "green_shards", lambda jobs: jobs)
    monkeypatch.setattr(recorder._checker, "read_census", lambda path: list(_CAL))
    monkeypatch.setattr(recorder, "_gh", lambda path: json.dumps(_HYBRID_RUN) if path.endswith("runs/9") else _hybrid_logs(1.6)[0])
    assert recorder.main(["9", "--out", str(out)]) == 2
    assert "+45% from the previous measured 1.100" in capsys.readouterr().err
    assert recorder.main(["9", "--out", str(out), "--accept-contention-shift"]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["recorded_from"][-1]["contention"] == pytest.approx(1.6, abs=0.01)
    assert checker.durations_problems(out) == []


# Third review of 2026-11-30, minor 5: the provenance keeps only the runs that
# still supply a time.


def _serial_log(*timed: tuple[str, int]) -> str:
    """A green serial shard's log timing each (path, seconds), back to back."""
    lines, clock = [(0, f"collected {len(timed)} items")], 0
    for path, spent in timed:
        clock += spent
        lines.append((clock, f"{path} . [ 50%]"))
    return _log(*lines)


def test_each_time_names_its_run_and_only_runs_that_supply_one_stay():
    a, b = "Tests/UI/test_a.py", "Tests/UI/test_b.py"
    first = recorder.record([a, b], [({**_RUN, "id": 1}, [_serial_log((a, 10), (b, 20))])])
    assert [(r["run_id"], r["times"]) for r in first["recorded_from"]] == [(1, 2)]
    assert first["entries"][a]["seconds_run"] == first["entries"][b]["seconds_run"] == 1
    # Run 2 times only a: run 1 still supplies b's time.
    second = recorder.record([a, b], [({**_RUN, "id": 2}, [_serial_log((a, 12))])], stored=first)
    assert [(r["run_id"], r["times"]) for r in second["recorded_from"]] == [(1, 1), (2, 1)]
    # Run 3 times both: runs 1 and 2 supply nothing any more.
    third = recorder.record([a, b], [({**_RUN, "id": 3}, [_serial_log((a, 11), (b, 19))])], stored=second)
    assert [(r["run_id"], r["times"]) for r in third["recorded_from"]] == [(3, 2)]
    # Within one recording each time is the slowest run's, and names it.
    both = recorder.record(
        [a, b],
        [({**_RUN, "id": 4}, [_serial_log((a, 30), (b, 5))]), ({**_RUN, "id": 5}, [_serial_log((a, 6), (b, 25))])],
        stored=third,
    )
    assert (both["entries"][a]["seconds_run"], both["entries"][b]["seconds_run"]) == (4, 5)
    assert [r["run_id"] for r in both["recorded_from"]] == [4, 5]


def test_weekly_recordings_keep_the_provenance_bounded():
    entries = [f"Tests/UI/test_{n}.py" for n in range(5)]
    data = None
    for week in range(12):
        log = _serial_log(*[(entry, 10 + week) for entry in entries])
        data = recorder.record(entries, [({**_RUN, "id": 100 + week}, [log])], stored=data)
    assert [run["run_id"] for run in data["recorded_from"]] == [111]


def test_a_hybrid_runs_stream_times_and_estimates_name_it():
    new = ("Tests/UI/test_new_file.py", 26.0)
    data = recorder.record(_CAL + [new[0]], [(_HYBRID_RUN, _hybrid_logs(1.6, new))], stored=_stored(_STORED))
    row = data["entries"][new[0]]
    assert row["stream_run"] == row["seconds_run"] == 9 and row["estimated"] is True
    assert "seconds_run" not in data["entries"][_CAL[0]]  # its stored serial time names no run
    assert data["recorded_from"][-1]["times"] == len(_CAL) + 2


def test_runs_of_the_first_recordings_stay_until_their_times_are_replaced():
    """The committed file's rows name no run, and its runs carry no `times`:
    they are kept while any time names no run."""
    a, b = "Tests/UI/test_a.py", "Tests/UI/test_b.py"
    legacy = [{**_GOOD_RUN[0], "run_id": 1}, {**_GOOD_RUN[0], "run_id": 2}]
    stored = {"recorded_from": legacy, "entries": {a: {"seconds": 10.0}, b: {"seconds": 20.0}}}
    some = recorder.record([a, b], [({**_RUN, "id": 9}, [_serial_log((a, 11))])], stored=stored)
    assert [r["run_id"] for r in some["recorded_from"]] == [1, 2, 9]
    assert "times" not in some["recorded_from"][0]
    every = recorder.record([a, b], [({**_RUN, "id": 10}, [_serial_log((b, 21))])], stored=some)
    assert [r["run_id"] for r in every["recorded_from"]] == [9, 10]
    committed = json.loads(checker.DURATIONS_PATH.read_text(encoding="utf-8"))
    assert recorder.supplying_runs(committed["recorded_from"], committed["entries"]) == committed["recorded_from"]


@pytest.mark.parametrize(
    "row,ok",
    [
        ({"seconds": 1, "seconds_run": 1}, True),
        ({"seconds": 1}, True),  # the first recordings' rows
        ({"seconds": 1, "seconds_run": 2}, False),  # a run the file does not name
        ({"seconds": 1, "stream_run": 1}, False),  # no stream time to name it for
        ({"seconds": 1, "seconds_run": "1"}, False),
        ({"seconds": 1, "seconds_run": [1]}, False),
    ],
)
def test_the_census_check_requires_each_named_run_to_be_listed(tmp_path, row, ok):
    path = tmp_path / "d.json"
    runs = [{**_GOOD_RUN[0], "run_id": 1, "times": 1}]
    path.write_text(_file({"Tests/UI/test_a.py": row}, runs=runs), encoding="utf-8")
    problems = checker.durations_problems(path)
    assert (problems == []) is ok, problems
