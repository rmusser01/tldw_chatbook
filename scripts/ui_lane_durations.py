#!/usr/bin/env python3
"""Record the UI Fast Lane's seconds per census entry (TASK-43400).

The lane deals the census by recorded duration (`balanced_shards` in
`scripts/check_ui_pr_gate_census.py`), longest first onto the least-loaded
shard. The durations it reads, `scripts/ui_lane_durations.json`, are written
here and committed, so every shard of every run deals from the same file.

They are recorded only from runs that tested dev's or main's own code: a
`push` or `workflow_dispatch` run of the Derived Artifacts workflow on `dev`
or `main` (in practice the 09:17 UTC nightly regression on dev, the only
regular run of the UI lane there; the lane does not run on pushes). Never
from a pull request, so a test that hangs or slows on a PR cannot raise its
own shard's share. Only shard jobs that succeeded count: a shard cancelled at
its cap, or one that failed, may have stopped mid-file.

Each entry gets its slowest time over the runs given, as the shard replay
scores entries. Entries no green shard timed keep no row; the lane charges
them `UNTIMED_SECONDS`.

Usage (read-only `gh api`; about 1 + shards calls per run):

    python scripts/ui_lane_durations.py 46248510745 46130124918 45973810353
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


def run_costs(entries: list[str], logs: list[str]) -> dict[str, float]:
    """Seconds per census entry from one run's green shard logs: only the
    entries whose file those logs timed."""
    seconds: dict[str, float] = {}
    for text in logs:
        for name, spent in _replay.file_seconds(text).items():
            seconds[name] = seconds.get(name, 0.0) + spent
        for line in text.splitlines():
            stamped = _replay._STAMPED.search(line)
            row = _replay._DURATION.match(stamped.group(2)) if stamped else None
            if row:
                node = row.group(2).rstrip()
                seconds[node] = seconds.get(node, 0.0) + float(row.group(1))
    timed = [entry for entry in entries if entry.split("::", 1)[0] in seconds]
    return _replay.entry_seconds(timed, seconds)


def record(entries: list[str], runs: list[tuple[dict, list[str]]]) -> dict:
    """The durations file for `entries` from `runs`, each (run, green shard
    logs). Raises ValueError for a run that may not supply durations."""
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
            }
        )
    return {
        "recorded_from": provenance,
        "seconds": {entry: round(merged[entry], 2) for entry in sorted(merged)},
    }


def _gh(path: str) -> str:
    return subprocess.run(
        ["gh", "api", path], check=True, capture_output=True, text=True
    ).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="Derived Artifacts run ids")
    parser.add_argument("--out", type=Path, default=_checker.DURATIONS_PATH)
    args = parser.parse_args(argv)
    gathered = []
    for run_id in args.runs:
        run = json.loads(_gh(f"repos/{REPOSITORY}/actions/runs/{run_id}"))
        refusal = run_refusal(run)
        if refusal:
            print(f"refused: {refusal}", file=sys.stderr)
            return 2
        jobs = json.loads(
            _gh(f"repos/{REPOSITORY}/actions/runs/{run_id}/jobs?filter=latest&per_page=100")
        )["jobs"]
        logs = [_gh(f"repos/{REPOSITORY}/actions/jobs/{job['id']}/logs") for job in green_shards(jobs)]
        gathered.append((run, logs))
    entries = _checker.read_census(_checker.CENSUS_PATH)
    data = record(entries, gathered)
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"recorded {len(data['seconds'])} of {len(entries)} entries from {len(gathered)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
