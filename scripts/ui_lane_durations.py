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
charges it `UNTIMED_SECONDS`.

A hybrid runner's log (TASK-43400) holds its streams' lines interleaved, each
prefixed `[stream N] ` by scripts/ui_lane_hybrid_runner.py; it is split back
into one timed sequence per stream, and those times, measured beside three
other streams, are divided by `CONTENTION`, so the file keeps serial-equivalent
seconds. The runner's serial re-runs (`[rerun] `) are left out.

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
    """Seconds per census entry from one run's green shard and runner logs:
    only the entries whose file those logs timed, in serial-equivalent seconds."""
    seconds: dict[str, float] = {}
    for text in logs:
        streams = split_streams(text)
        parts = [(stream, 1 / _checker.CONTENTION) for stream in streams] or [(text, 1.0)]
        for part, scale in parts:
            for name, spent in _replay.log_seconds(part).items():
                seconds[name] = seconds.get(name, 0.0) + spent * scale
    timed = [entry for entry in entries if _ran(entry, seconds)]
    return _replay.entry_seconds(timed, seconds)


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


def layouts_for(
    entries: list[str],
    seconds: dict[str, float],
    serial_files: set[str],
    previous: dict | None = None,
) -> dict:
    """Each mode's assignment of every census entry, keeping `previous`
    places (pass None to re-deal every entry)."""
    previous = previous or {}
    serial = _checker.serial_deal(
        entries, _checker.SERIAL_SHARDS, seconds, previous.get("serial")
    )
    streams, serial_shards = _checker.hybrid_deal(
        entries, seconds, serial_files, layout=previous.get("hybrid")
    )
    flat = [stream for runner in streams for stream in runner]
    return {
        "serial": {
            "shards": _checker.SERIAL_SHARDS,
            "assigned": {e: i for i, shard in enumerate(serial) for e in shard},
        },
        "hybrid": {
            "runners": _checker.HYBRID_RUNNERS,
            "streams": _checker.HYBRID_STREAMS,
            "serial_shards": _checker.HYBRID_SERIAL_SHARDS,
            "streams_assigned": {e: i for i, stream in enumerate(flat) for e in stream},
            "serial_assigned": {e: i for i, shard in enumerate(serial_shards) for e in shard},
        },
    }


def file_data(provenance: list[dict], seconds: dict[str, float], layouts: dict) -> dict:
    """The durations file: provenance, the layout counts, and one row per
    census entry with its seconds (when timed) and its places."""
    rows: dict[str, dict] = {}
    for entry, shard in layouts["serial"]["assigned"].items():
        rows.setdefault(entry, {})["shard"] = shard
    for entry, stream in layouts["hybrid"]["streams_assigned"].items():
        rows.setdefault(entry, {})["stream"] = stream
    for entry, shard in layouts["hybrid"]["serial_assigned"].items():
        rows.setdefault(entry, {})["serial_shard"] = shard
    for entry, spent in seconds.items():
        if entry in rows:
            rows[entry]["seconds"] = spent
    counts = {
        "serial": {"shards": layouts["serial"]["shards"]},
        "hybrid": {k: layouts["hybrid"][k] for k in ("runners", "streams", "serial_shards")},
    }
    return {"recorded_from": provenance, "layouts": counts, "entries": rows}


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


def record(
    entries: list[str],
    runs: list[tuple[dict, list[str]]],
    serial_files: set[str] | None = None,
    previous_layouts: dict | None = None,
) -> dict:
    """The durations file for `entries` from `runs`, each (run, green shard
    and runner logs), with each mode's layout: `previous_layouts` places are
    kept (None re-deals every entry). Raises ValueError for a run that may not
    supply durations."""
    merged: dict[str, float] = {}
    provenance = []
    for run, logs in runs:
        refusal = run_refusal(run)
        if refusal:
            raise ValueError(refusal)
        for entry, spent in run_costs(entries, logs).items():
            merged[entry] = max(merged.get(entry, 0.0), spent)
        provenance.append(
            {
                "run_id": run["id"],
                "event": run["event"],
                "head_branch": run["head_branch"],
                "head_sha": run["head_sha"],
                "green_shards": len(logs),
                "hybrid_runners": sum(bool(split_streams(text)) for text in logs),
            }
        )
    seconds = {entry: round(merged[entry], 2) for entry in sorted(merged)}
    layouts = layouts_for(entries, seconds, serial_files or set(), previous_layouts)
    return file_data(provenance, seconds, layouts)


def _gh(path: str) -> str:
    return subprocess.run(
        ["gh", "api", path], check=True, capture_output=True, text=True
    ).stdout


def _jobs(run_id: str) -> list[dict]:
    """Every job of the run's latest attempt, page by page."""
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
        "--layout-only", action="store_true",
        help="keep the committed seconds; only bring the layouts up to date "
        "(new census entries placed, a serial-list change applied)",
    )
    args = parser.parse_args(argv)
    entries = _checker.read_census(_checker.CENSUS_PATH)
    serial_files = set(_checker.read_serial_only())
    committed = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    previous = None if args.redeal else _checker.read_layouts(args.out) if committed else None
    if args.layout_only:
        seconds = _checker.read_durations(args.out)
        layouts = layouts_for(entries, seconds, serial_files, previous)
        data = file_data(committed["recorded_from"], seconds, layouts)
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
            logs = [_gh(f"repos/{REPOSITORY}/actions/jobs/{job['id']}/logs") for job in green_shards(_jobs(run_id))]
            gathered.append((run, logs))
        data = record(entries, gathered, serial_files, previous)
    args.out.write_text(dump(data), encoding="utf-8")
    timed = sum("seconds" in row for row in data["entries"].values())
    print(f"{timed} of {len(entries)} entries timed; layouts {'re-dealt' if args.redeal else 'kept'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
