#!/usr/bin/env python3
"""Draft serial-list additions from a hybrid UI lane run (TASK-43400).

A hybrid runner reports a test file that failed in a parallel stream and then
passed alone, serially, in the same job as a serial-list candidate (see
scripts/ui_lane_hybrid_runner.py). This reads those reports from the run's
UI lane job logs and prints the proposed `scripts/ui_lane_serial_only.txt` as
a unified diff, for a human to review and open as a PR. Nothing is added on
its own: a candidate's run was red, and only a reviewed PR changes the list.

Usage (read-only `gh api`; one call per page of jobs, plus one per hybrid runner job):

    python scripts/ui_lane_serial_candidates.py 46400000000
    python scripts/ui_lane_serial_candidates.py 46400000000 --write
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import importlib.util
import re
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
_runner = _load("ui_lane_hybrid_runner")
_recorder = _load("ui_lane_durations")
REPOSITORY = "rmusser01/tldw_chatbook"
_MARK = re.compile(
    re.escape(_runner.CANDIDATE_MARK)
    + r"(\S+) \| (.*?) \| stream (\d+) \| runner (\d+)(?: \| (.+?))?\s*$"
)


def candidates_from_log(text: str) -> list[dict]:
    """The serial-list candidates a hybrid job log reports, in log order."""
    found = []
    for line in text.splitlines():
        match = _MARK.search(line)
        if match:
            found.append(
                {
                    "path": match.group(1),
                    "tests": [t for t in match.group(2).split(", ") if t],
                    "stream": int(match.group(3)),
                    "runner": int(match.group(4)),
                    "context": match.group(5) or "",
                }
            )
    return found


def propose(listed_text: str, candidates: list[dict], census_files: set[str], run_id: str, date: str) -> str:
    """The serial-only list with each new candidate file appended once, its
    evidence written as the list's own lines are. Files already listed, and
    files the census no longer lists, are left out."""
    listed = {line.partition(" # ")[0].strip() for line in listed_text.splitlines() if line.strip() and not line.lstrip().startswith("#")}
    lines = []
    for candidate in candidates:
        path = candidate["path"]
        if path in listed or path not in census_files:
            continue
        listed.add(path)
        context = f", {candidate['context']}" if candidate.get("context") else ""
        lines.append(
            f"{path} # {', '.join(candidate['tests'])} failed in hybrid run {run_id} "
            f"(runner {candidate['runner']}, stream {candidate['stream']}{context}) and passed "
            f"serially in the same job ({date})"
        )
    if not lines:
        return listed_text
    return listed_text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def _gh(path: str) -> str:
    return subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="Derived Artifacts run ids")
    parser.add_argument("--write", action="store_true", help="write the proposed list")
    args = parser.parse_args(argv)
    path = _checker.SERIAL_ONLY_PATH
    before = path.read_text(encoding="utf-8")
    census_files = {entry.split("::", 1)[0] for entry in _checker.read_census(_checker.CENSUS_PATH)}
    after = before
    today = datetime.date.today().isoformat()
    for run_id in args.runs:
        for job in _recorder.run_jobs(run_id):  # every page of the run's jobs
            if not str(job.get("name", "")).startswith("UI Fast Lane (hybrid)"):
                continue
            found = candidates_from_log(_gh(f"repos/{REPOSITORY}/actions/jobs/{job['id']}/logs"))
            after = propose(after, found, census_files, run_id, today)
    sys.stdout.writelines(
        difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True),
            "a/scripts/ui_lane_serial_only.txt", "b/scripts/ui_lane_serial_only.txt",
        )
    )
    if args.write and after != before:
        path.write_text(after, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
