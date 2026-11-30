#!/usr/bin/env python3
"""Record the UI Fast Lane's seconds per census entry (TASK-43400).

The lane deals the census by recorded duration (`sticky_shards` in
`scripts/check_ui_pr_gate_census.py`). `scripts/ui_lane_durations.json`, written
here and committed, holds one row per census entry: its seconds and its place
in each mode (`shard`; hybrid `stream` or `serial_shard`). Every shard of every
run deals from the same file. A recording keeps every stored place (review I1:
a full re-deal moved two thirds of the census for one new entry) and places
only entries without one, longest first, onto the least-loaded part;
`--redeal` re-deals everything, as does a change of any count.

They are recorded only from runs that tested dev's or main's own code: a
`push` or `workflow_dispatch` run of the Derived Artifacts workflow on `dev`
or `main` (in practice the 09:17 UTC nightly regression on dev, the only
regular run of the UI lane there; the lane does not run on pushes). Never
from a pull request, so a test that hangs or slows on a PR cannot raise its
own shard's share. Only shard jobs that succeeded count: a shard cancelled at
its cap, or one that failed, may have stopped mid-file.

Each entry gets its slowest time over the runs given, as the shard replay
scores entries. An entry no green shard timed (a selector counts as timed only
when a green log has its own nodes) keeps a row without seconds; the deal
charges it `UNTIMED_SECONDS`. The file is not written if it would time under
`MIN_TIMED_SHARE` (90%) of the census.

A hybrid runner's log (TASK-43400) holds its streams' lines interleaved, each
prefixed `[stream N] ` by scripts/ui_lane_hybrid_runner.py; it is split back
into one timed sequence per stream. The runner's serial re-runs (`[rerun] `)
are left out. Each mode keeps its own measurements (review I-1): a row's
``seconds`` are serial times (serial-lane shards, the hybrid serial shard), its
``stream_seconds`` raw stream times. Each hybrid run's contention c (owner
decision 2026-11-30: self-calibrated) is its summed stream seconds over the
summed measured serial seconds of the entries that have both, over at least
`MIN_CALIBRATION_ENTRIES`; c outside `MIN_CONTENTION`..`MAX_CONTENTION`, or too
few entries (a first recording, say), refuses the recording and says why. c
is stored with the run. An entry timed only in a stream gets an estimated
serial time, stream / c, marked ``estimated`` until a serial run times it.
A c more than `MAX_CONTENTION_SHIFT` from the previous measured one also
refuses (stale serial times, or a runner change), unless
`--accept-contention-shift` is passed.

A recording merges onto the committed file: times no given run measured are
kept. Each time names the run it came from (``seconds_run``,
``stream_run``), and ``recorded_from`` keeps only the runs that still supply
one, each with how many (``times``). The first recordings' rows name no run;
the runs recorded then (those without ``times``) are kept until every such
time is replaced.

Usage (read-only `gh api`; about 2 + shards calls per run):

    python scripts/ui_lane_durations.py 46248510745 46130124918 45973810353
    python scripts/ui_lane_durations.py --layout-only   # place new entries only
    python scripts/ui_lane_durations.py --layout-only --redeal   # re-balance

A change to the file runs the UI lane on its PR (`tier_policy.UI_DEAL_FILES`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_checker = _load("check_ui_pr_gate_census")
_replay = _load("ui_lane_shard_replay")

REPOSITORY = "rmusser01/tldw_chatbook"
WORKFLOW_PATH = ".github/workflows/derived-artifacts.yml"
#: The events and branches whose runs test dev's or main's own code (one
#: rule, kept with the checker, which validates the committed file).
RECORDING_EVENTS = _checker.RECORDING_EVENTS
RECORDING_BRANCHES = _checker.RECORDING_BRANCHES
UI_JOB_PREFIX = "UI Fast Lane"
#: A written file must time at least this share of the census it is written
#: for (review of 2026-11-30, Important 2). It is checked here, when the census
#: is the one recorded, rather than against a later census: entries appended
#: since a recording are untimed by design and must not fail Tests/CI.
MIN_TIMED_SHARE = 0.9
#: A hybrid run's measured c may differ from the previous measured c by at
#: most this ratio (review of 2026-11-30, minor 4). Stream times are refreshed
#: every hybrid nightly and serial ones only by serial runs, so stale serial
#: times move c; a jump means refreshing them (ADR-103, "Measurements per
#: mode") or a runner change, which `--accept-contention-shift` records.
MAX_CONTENTION_SHIFT = 0.25
#: Each time a row holds, and the field naming the run it came from.
ATTRIBUTION = (("seconds", "seconds_run"), ("stream_seconds", "stream_run"))


def run_refusal(run: dict) -> str | None:
    """Why an Actions run may not supply durations, or None when it may.

    Args:
        run: The run as `GET /repos/{owner}/{repo}/actions/runs/{id}` returns it.
    """
    if run.get("path") != WORKFLOW_PATH:
        return f"run {run.get('id')} is not a {WORKFLOW_PATH} run"
    if run.get("event") not in RECORDING_EVENTS:
        return (
            f"run {run.get('id')} is a {run.get('event')} run; durations come only "
            "from runs of dev's or main's own code, never a pull request"
        )
    if run.get("head_branch") not in RECORDING_BRANCHES:
        return f"run {run.get('id')} ran on {run.get('head_branch')}, not dev or main"
    return None


def coverage_refusal(data: dict, entries: list[str]) -> str | None:
    """Why the durations file `data` may not be written for the census
    `entries`, or None: it must time at least `MIN_TIMED_SHARE` of them."""
    rows = data.get("entries") or {}
    timed = sum("seconds" in rows.get(entry, {}) for entry in entries)
    if timed >= MIN_TIMED_SHARE * len(entries):
        return None
    return (
        f"the file would time {timed} of {len(entries)} census entries, under "
        f"{MIN_TIMED_SHARE:.0%}; the rest would be dealt at the "
        f"{_checker.UNTIMED_SECONDS:g}-s default. Record from runs that ran them "
        "(a nightly after the append; name more runs if a shard was red)."
    )


def green_shards(jobs: list[dict]) -> list[dict]:
    """The run's UI Fast Lane shard jobs that succeeded, in job order."""
    return [
        job
        for job in jobs
        if str(job.get("name", "")).startswith(UI_JOB_PREFIX)
        and job.get("conclusion") == "success"
    ]


def split_streams(text: str) -> list[str]:
    """See ``split_streams`` in the shard replay, which this shares."""
    return _replay.split_streams(text)


def run_costs(entries: list[str], logs: list[str]) -> dict[str, float]:
    """Seconds per census entry that one run's serial logs (serial-lane
    shards, a hybrid run's serial shard) timed (see `measure_run`)."""
    return measure_run(entries, logs)[0]


def measure_run(
    entries: list[str], logs: list[str]
) -> tuple[dict[str, float], dict[str, float]]:
    """One run's seconds per entry, kept per mode (review I-1): its serial
    logs' times, and its hybrid runner logs' raw stream times (each stream
    timed as its own sequence; the `[rerun] ` lines left out). Only entries a
    green log timed are included (`_ran`)."""
    serial: dict[str, float] = {}
    streamed: dict[str, float] = {}
    for text in logs:
        streams = split_streams(text)
        target = streamed if streams else serial
        for part in streams or [text]:
            for name, spent in _replay.log_seconds(part).items():
                target[name] = target.get(name, 0.0) + spent
    return (
        _replay.entry_seconds([e for e in entries if _ran(e, serial)], serial),
        _replay.entry_seconds([e for e in entries if _ran(e, streamed)], streamed),
    )


def measure_contention(
    stream: dict[str, float], serial: dict[str, float]
) -> tuple[float, int]:
    """A hybrid run's contention c: its summed stream seconds over the summed
    serial seconds of the entries that have both (measured serial times only;
    an estimated one was derived from a c).

    Returns:
        c and the number of entries it was measured over.

    Raises:
        ValueError: too few such entries, or a c outside the bounds.
    """
    both = [entry for entry in stream if serial.get(entry, 0.0) > 0]
    if len(both) < _checker.MIN_CALIBRATION_ENTRIES:
        raise ValueError(
            f"cannot calibrate the hybrid run's contention: {len(both)} of its stream "
            f"entries have a measured serial time, and it needs "
            f"{_checker.MIN_CALIBRATION_ENTRIES}. Record serial runs first."
        )
    c = sum(stream[e] for e in both) / sum(serial[e] for e in both)
    if not _checker.MIN_CONTENTION <= c <= _checker.MAX_CONTENTION:
        raise ValueError(
            f"the hybrid run's measured contention {c:.3f} (over {len(both)} entries) is "
            f"outside [{_checker.MIN_CONTENTION}, {_checker.MAX_CONTENTION}]: its times "
            "are not comparable with the stored serial ones."
        )
    return c, len(both)


def _ran(entry: str, seconds: dict[str, float]) -> bool:
    """Whether a green log timed this entry: its file for a whole-file entry,
    its own node rows for a selector (one that ran only in a red shard stays
    untimed rather than being charged a share of its file's remainder)."""
    path, _, node = entry.partition("::")
    if not node:
        return path in seconds
    return any(
        name == entry or name.startswith(entry + "[") or name.startswith(entry + "::")
        for name in seconds
    )


def latest_contention(provenance: list[dict]) -> float:
    """The c of the latest run (highest id) that measured one, else the
    planning figure."""
    measured = _measured_contention(provenance)
    return _checker.PLANNING_CONTENTION if measured is None else measured


def _measured_contention(provenance: list[dict]) -> float | None:
    measured = [run for run in provenance if "contention" in run]
    if not measured:
        return None
    return float(max(measured, key=lambda run: run["run_id"])["contention"])


def contention_shift_refusal(c: float, previous: float | None, max_shift: float | None) -> str | None:
    """Why a hybrid run's measured `c` may not be recorded after the
    `previous` measured one, or None (`MAX_CONTENTION_SHIFT`)."""
    if previous is None or max_shift is None:
        return None
    shift = c / previous - 1
    if abs(shift) <= max_shift:
        return None
    return (
        f"the hybrid run's measured contention {c:.3f} is {shift:+.0%} from the previous "
        f"measured {previous:.3f} (at most {max_shift:.0%} either way). The stored serial "
        "seconds may be stale: refresh them with a serial run (ADR-103, Measurements per "
        "mode). Or the runners changed: pass --accept-contention-shift to record it."
    )


def supplying_runs(runs: list[dict], rows: dict[str, dict]) -> list[dict]:
    """The `runs` that still supply a time in `rows`, each with how many
    (``times``), in order (review of 2026-11-30, minor 5).

    A run without ``times`` was recorded before rows named their runs: it is
    kept while any time names no run, and dropped once every such time has
    been replaced.
    """
    counts: dict[int, int] = {}
    unnamed = False
    for row in rows.values():
        for time_key, run_key in ATTRIBUTION:
            if run_key in row:
                counts[row[run_key]] = counts.get(row[run_key], 0) + 1
            elif time_key in row:
                unnamed = True
    kept = []
    for run in runs:
        if "times" not in run:
            if unnamed:
                kept.append(run)
        elif counts.get(run["run_id"]):
            kept.append({**run, "times": counts[run["run_id"]]})
    return kept


def layouts_for(
    entries: list[str],
    rows: dict[str, dict],
    serial_files: set[str],
    c: float,
    previous: dict | None = None,
) -> dict:
    """Each mode's assignment of every census entry, keeping `previous`
    places (pass None to re-deal every entry)."""
    previous = previous or {}
    seconds = {e: row["seconds"] for e, row in rows.items() if "seconds" in row}
    stream = {e: row["stream_seconds"] for e, row in rows.items() if "stream_seconds" in row}
    serial = _checker.serial_deal(
        entries, _checker.SERIAL_SHARDS, seconds, previous.get("serial")
    )
    streams, serial_shards = _checker.hybrid_deal(
        entries,
        seconds,
        serial_files,
        layout=previous.get("hybrid"),
        stream_cost=_checker.stream_costs(seconds, stream, c),
        stream_untimed=_checker.UNTIMED_SECONDS * c,
    )
    flat = [part for runner in streams for part in runner]
    return {
        "serial": {
            "shards": _checker.SERIAL_SHARDS,
            "assigned": {e: i for i, shard in enumerate(serial) for e in shard},
        },
        "hybrid": {
            "runners": _checker.HYBRID_RUNNERS,
            "streams": _checker.HYBRID_STREAMS,
            "serial_shards": _checker.HYBRID_SERIAL_SHARDS,
            "streams_assigned": {e: i for i, part in enumerate(flat) for e in part},
            "serial_assigned": {e: i for i, shard in enumerate(serial_shards) for e in shard},
        },
    }


_TIMES = ("seconds", "seconds_run", "stream_seconds", "stream_run", "estimated")


def file_data(provenance: list[dict], rows: dict[str, dict], layouts: dict) -> dict:
    """The durations file: provenance, the layout counts, and one row per
    census entry with its times (`rows`) and its places."""
    out: dict[str, dict] = {
        entry: {key: row[key] for key in _TIMES if key in row} for entry, row in rows.items()
    }
    for entry, shard in layouts["serial"]["assigned"].items():
        out.setdefault(entry, {})["shard"] = shard
    for entry, stream in layouts["hybrid"]["streams_assigned"].items():
        out.setdefault(entry, {})["stream"] = stream
    for entry, shard in layouts["hybrid"]["serial_assigned"].items():
        out.setdefault(entry, {})["serial_shard"] = shard
    placed = set(layouts["serial"]["assigned"])
    counts = {
        "serial": {"shards": layouts["serial"]["shards"]},
        "hybrid": {k: layouts["hybrid"][k] for k in ("runners", "streams", "serial_shards")},
    }
    return {
        "recorded_from": provenance,
        "layouts": counts,
        "entries": {entry: row for entry, row in out.items() if entry in placed},
    }


def dump(data: dict) -> str:
    """The file's text: one line per entry, so a refresh diffs entry by entry."""
    lines = ["{"]
    lines.append(f' "recorded_from": {json.dumps(data["recorded_from"], sort_keys=True)},')
    lines.append(f' "layouts": {json.dumps(data["layouts"], sort_keys=True)},')
    lines.append(' "entries": {')
    rows = sorted(data["entries"].items())
    for index, (entry, row) in enumerate(rows):
        comma = "," if index < len(rows) - 1 else ""
        lines.append(f"  {json.dumps(entry)}: {json.dumps(row, sort_keys=True)}{comma}")
    lines += [" }", "}"]
    return "\n".join(lines) + "\n"


def _slowest(into: dict[str, tuple[float, int]], entry: str, spent: float, run_id: int) -> None:
    if entry not in into or spent > into[entry][0]:
        into[entry] = (spent, run_id)


def _kept(row: dict, old: dict, time_key: str, run_key: str) -> None:
    row[time_key] = old[time_key]
    if run_key in old:
        row[run_key] = old[run_key]


def record(
    entries: list[str],
    runs: list[tuple[dict, list[str]]],
    serial_files: set[str] | None = None,
    previous_layouts: dict | None = None,
    stored: dict | None = None,
    max_shift: float | None = MAX_CONTENTION_SHIFT,
) -> dict:
    """The durations file for `entries` after recording `runs`, each (run,
    green shard and runner logs), onto `stored` (the committed file's data,
    or None).

    Per mode (review I-1): a run's serial times replace an entry's
    ``seconds``, and its stream times replace its ``stream_seconds``, each
    the slowest over `runs`; times no run gave are kept. Each time names its
    run. Each hybrid run measures its contention c against the measured
    serial seconds (stored, overlaid by these runs'), and c is stored with
    the run. An entry with a stream time and no measured serial time gets
    ``seconds`` = stream / c, marked ``estimated`` until a serial run times
    it. Only runs that still supply a time stay in the provenance
    (`supplying_runs`). `previous_layouts` places are kept (None re-deals
    every entry).

    Raises:
        ValueError: a run may not supply durations, a hybrid run cannot be
            calibrated, or its c moved more than `max_shift` from the stored
            one (None accepts any shift).
    """
    stored = stored or {}
    old_rows = stored.get("entries") or {}
    old_runs = list(stored.get("recorded_from") or [])
    previous_c = _measured_contention(old_runs)
    measured = {
        e: row["seconds"] for e, row in old_rows.items() if "seconds" in row and not row.get("estimated")
    }
    per_run = []
    for run, logs in runs:
        refusal = run_refusal(run)
        if refusal:
            raise ValueError(refusal)
        per_run.append((run, logs, *measure_run(entries, logs)))
    new_serial: dict[str, tuple[float, int]] = {}
    for run, _, serial, _ in per_run:
        for entry, spent in serial.items():
            _slowest(new_serial, entry, spent, run["id"])
    reference = {**measured, **{entry: spent for entry, (spent, _) in new_serial.items()}}
    new_stream: dict[str, tuple[float, int]] = {}
    estimate: dict[str, tuple[float, int]] = {}
    new_runs = []
    for run, logs, serial, stream in per_run:
        calibration = {}
        if stream or any(split_streams(text) for text in logs):
            # A run with stream logs must calibrate, even if they timed nothing.
            c, used = measure_contention(stream, reference)
            refusal = contention_shift_refusal(c, previous_c, max_shift)
            if refusal:
                raise ValueError(refusal)
            calibration = {"contention": round(c, 3), "calibration_entries": used}
            for entry, spent in stream.items():
                _slowest(new_stream, entry, spent, run["id"])
                _slowest(estimate, entry, spent / c, run["id"])
        new_runs = [old for old in new_runs if old["run_id"] != run["id"]]
        new_runs.append(
            {
                "run_id": run["id"],
                "event": run["event"],
                "head_branch": run["head_branch"],
                "head_sha": run["head_sha"],
                "green_shards": len(logs),
                "hybrid_runners": sum(bool(split_streams(text)) for text in logs),
                **calibration,
                "times": 0,
            }
        )
    rows: dict[str, dict] = {}
    for entry in entries:
        old = old_rows.get(entry, {})
        row: dict = {}
        if entry in new_serial:
            row["seconds"], row["seconds_run"] = round(new_serial[entry][0], 2), new_serial[entry][1]
        elif entry in measured:
            _kept(row, old, "seconds", "seconds_run")
        elif entry in estimate:
            row["seconds"], row["seconds_run"] = round(estimate[entry][0], 2), estimate[entry][1]
            row["estimated"] = True
        elif "seconds" in old:
            _kept(row, old, "seconds", "seconds_run")
            row["estimated"] = True
        if entry in new_stream:
            row["stream_seconds"], row["stream_run"] = round(new_stream[entry][0], 2), new_stream[entry][1]
        elif "stream_seconds" in old:
            _kept(row, old, "stream_seconds", "stream_run")
        rows[entry] = row
    recorded = {run["run_id"] for run in new_runs}
    provenance = supplying_runs([old for old in old_runs if old.get("run_id") not in recorded] + new_runs, rows)
    layouts = layouts_for(
        entries, rows, serial_files or set(), latest_contention(provenance), previous_layouts
    )
    return file_data(provenance, rows, layouts)


def _gh(path: str) -> str:
    return subprocess.run(
        ["gh", "api", path], check=True, capture_output=True, text=True
    ).stdout


def run_jobs(run_id: str) -> list[dict]:
    """Every job of the run's latest attempt, page by page (read-only `gh api`)."""
    jobs, page = [], 1
    while True:
        batch = json.loads(
            _gh(f"repos/{REPOSITORY}/actions/runs/{run_id}/jobs?filter=latest&per_page=100&page={page}")
        )["jobs"]
        jobs += batch
        if len(batch) < 100:
            return jobs
        page += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", help="Derived Artifacts run ids")
    parser.add_argument("--out", type=Path, default=_checker.DURATIONS_PATH)
    parser.add_argument(
        "--redeal", action="store_true",
        help="re-deal every entry instead of keeping the committed layouts",
    )
    parser.add_argument(
        "--accept-contention-shift", action="store_true",
        help="record a hybrid run whose c moved more than MAX_CONTENTION_SHIFT from the "
        "previous measured c (a known runner change, say)",
    )
    parser.add_argument(
        "--layout-only", action="store_true",
        help="keep the committed times; only bring the layouts up to date "
        "(new census entries placed, a serial-list change applied)",
    )
    args = parser.parse_args(argv)
    entries = _checker.read_census(_checker.CENSUS_PATH)
    serial_files = set(_checker.read_serial_only())
    committed = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    previous = None if args.redeal else _checker.read_layouts(args.out) if committed else None
    if args.layout_only:
        data = record(entries, [], serial_files, previous, committed)
    else:
        if not args.runs:
            parser.error("name the runs to record from, or pass --layout-only")
        gathered = []
        for run_id in args.runs:
            run = json.loads(_gh(f"repos/{REPOSITORY}/actions/runs/{run_id}"))
            refusal = run_refusal(run)
            if refusal:
                print(f"refused: {refusal}", file=sys.stderr)
                return 2
            logs = [_gh(f"repos/{REPOSITORY}/actions/jobs/{job['id']}/logs") for job in green_shards(run_jobs(run_id))]
            gathered.append((run, logs))
        try:
            data = record(
                entries, gathered, serial_files, previous, committed,
                max_shift=None if args.accept_contention_shift else MAX_CONTENTION_SHIFT,
            )
        except ValueError as error:
            print(f"refused: {error}", file=sys.stderr)
            return 2
    refusal = coverage_refusal(data, entries)
    if refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
    args.out.write_text(dump(data), encoding="utf-8")
    timed = sum("seconds" in row for row in data["entries"].values())
    print(f"{timed} of {len(entries)} entries timed; layouts {'re-dealt' if args.redeal else 'kept'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
