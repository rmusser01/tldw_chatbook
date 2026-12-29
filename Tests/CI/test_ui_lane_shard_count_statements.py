"""Every statement of the UI Fast Lane's shard count agrees with its matrix.

The count runs in one place: the ``shard`` matrix of ``ui-fast-lane`` in
``.github/workflows/derived-artifacts.yml``. Comments and documents repeat it
in words or numerals, and the review of #3057 found them pinned by nothing (TASK-33007
took the lane from four shards to seven while the replay's usage said eight).
This fails when the matrix changes and one of them is left behind.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ".github/workflows/derived-artifacts.yml"
ADR = "backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md"
_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve"
    " thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()

#: (file, pattern whose one group is the stated number, what it counts).
#: "eligible" counts all shards plus the other required test lanes.
#: "runners" applies the UI matrix's concurrency ceiling to that count;
#: "runners+perf" adds perf-guard's jobs, which a PR touching code also starts.
_STATEMENTS = (
    (WORKFLOW, r"Current UI lane: (\d+) shards", "shards"),
    ("scripts/ui_pr_gate_census.txt", r"dealt over (\w+) shards by recorded duration", "shards"),
    ("scripts/ui_pr_gate_census.txt", r"Current UI lane: (\d+) shards", "shards"),
    ("scripts/check_ui_pr_gate_census.py", r"Current UI lane: (\d+) shards", "shards"),
    ("scripts/ui_lane_shard_replay.py", r"--shards (\d+) run1 run2", "shards"),
    ("scripts/ui_lane_shard_replay.py", r"--shards (\d+) --tail", "shards"),
    (ADR, r"Current\s+UI lane: (\d+) shards", "shards"),
    (ADR, r"current total is (\d+) eligible test jobs per PR", "eligible"),
    (ADR, r"UI lane currently runs (\d+) shards", "shards"),
    (ADR, r"now requests (\d+) test runners in parallel", "runners"),
    (ADR, r"test runners in parallel, (\d+) with perf-guard", "runners+perf"),
)


def _counts() -> dict[str, int]:
    """The UI lane's shards, the test runners an ordinary PR starts, and
    those runners with perf-guard's.

    Eligible application jobs exclude the serialized preflight. Peak runners
    apply the UI matrix's max-parallel ceiling after preflight succeeds.
    Console P0 has five profile jobs since TASK-43740 (four since TASK-42533,
    three since TASK-40724); other non-UI lanes (including project index
    contracts since TASK-36423) remain single jobs. Count both matrices and
    reject unknown matrices.
    """
    jobs = _jobs(WORKFLOW)
    # Count the broad lanes. The light job joins them only on the nightly and on
    # a dev PR labelled ci:full (TASK-60143), sized by the PR's selection;
    # release qualification runs only for main promotion and has its own matrix.
    # TASK-43400: the hybrid UI lane replaces ui-fast-lane only with
    # UI_LANE_MODE=hybrid (and on the nightly); the counts are the default mode's.
    needs = [
        name
        for name in jobs["derived-artifacts"]["needs"]
        if name not in {"preflight", "dev-light", "release-qualification", "ui-fast-lane-hybrid"}
    ]
    if "preflight" in jobs:
        assert all(jobs[name].get("needs") == ["preflight"] for name in needs)
    assert {job for job in needs if "strategy" in jobs[job]} <= {
        "ui-fast-lane",
        "console-p0-gate",
    }
    p0 = jobs.get("console-p0-gate", {}).get("strategy", {})
    extra_p0 = len(p0.get("matrix", {}).get("profile", ["both"])) - 1
    shards = len(jobs["ui-fast-lane"]["strategy"]["matrix"]["shard"])
    eligible = shards + len(needs) - 1 + extra_p0
    limit = jobs["ui-fast-lane"]["strategy"].get("max-parallel", shards)
    runners = min(shards, limit) + len(needs) - 1 + extra_p0
    perf = _jobs(".github/workflows/perf-guard.yml")
    assert not [job for job in perf.values() if "strategy" in job]
    return {
        "shards": shards,
        "eligible": eligible,
        "runners": runners,
        "runners+perf": runners + len(perf),
    }


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((REPO_ROOT / workflow).read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize(
    ("shards", "limit", "eligible", "parallel"),
    [
        (28, 17, 34, 23),
        (28, 4, 34, 10),
        (17, None, 23, 23),
    ],
)
@pytest.mark.parametrize("preflight", [False, True])
@pytest.mark.parametrize("p0_profiles", [1, 2, 3, 4])
def test_counts_distinguish_eligible_jobs_from_parallel_runners(
    monkeypatch, shards, limit, eligible, parallel, preflight, p0_profiles
):
    needs = [
        "ui-fast-lane",
        "console-p0-gate",
        *[f"lane-{index}" for index in range(5)],
    ]
    jobs = {name: {} for name in needs}
    if p0_profiles > 1:
        jobs["console-p0-gate"]["strategy"] = {
            "matrix": {
                "profile": [
                    "sandboxed",
                    "admission-sensitive",
                    "restore",
                    "admission-sensitive 2",
                ][:p0_profiles]
            }
        }
    eligible += p0_profiles - 1
    parallel += p0_profiles - 1
    strategy = {"matrix": {"shard": list(range(1, shards + 1))}}
    if limit is not None:
        strategy["max-parallel"] = limit
    jobs["ui-fast-lane"] = {"strategy": strategy}
    jobs["derived-artifacts"] = {"needs": needs}
    if preflight:
        for name in needs:
            jobs[name]["needs"] = ["preflight"]
        jobs["preflight"] = {}
        jobs["derived-artifacts"]["needs"] = ["preflight", *needs]
    monkeypatch.setitem(
        globals(), "_jobs", lambda name: jobs if name == WORKFLOW else {"perf": {}}
    )
    counts = _counts()
    assert counts["runners"] == parallel
    assert counts["runners+perf"] == parallel + 1
    assert counts["eligible"] == eligible


@pytest.mark.parametrize(("path", "pattern", "counts"), _STATEMENTS)
def test_a_stated_shard_count_is_the_matrix_size(path, pattern, counts):
    number = _counts()[counts]
    stated = re.findall(pattern, (REPO_ROOT / path).read_text(encoding="utf-8"))

    assert len(stated) == 1, f"{path}: expected one match of {pattern!r}, got {stated}"
    assert stated[0] == str(number) or (
        number < len(_WORDS) and stated[0] == _WORDS[number]
    ), (
        f"{path} says {stated[0]!r} where the ui-fast-lane matrix makes it "
        f"{number} ({counts})"
    )
