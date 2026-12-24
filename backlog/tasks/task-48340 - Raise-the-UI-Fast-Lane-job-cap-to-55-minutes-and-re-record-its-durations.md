---
id: TASK-48340
title: Raise the UI Fast Lane job cap to 55 minutes and re-record its durations
status: Done
assignee:
  - '@claude'
created_date: '2026-12-22 15:04'
updated_date: '2026-12-22 15:50'
labels:
  - ci
  - ui-lane
  - dev-red
dependencies: []
references:
  - .github/workflows/derived-artifacts.yml
  - scripts/ui_lane_durations.json
  - Tests/CI/test_derived_artifacts_workflow.py
  - Tests/CI/test_ci_queue_pressure_contract.py
  - Tests/CI/test_ui_lane_durations.py
  - backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The UI Fast Lane's shard 5 keeps running into the job's 45-minute cap on pull requests. A cancelled shard turns the
required "Derived artifacts reproduce from their sources" check red even when every test it ran passed. On
2026-12-22 shard 5 was cancelled at 45 minutes with no failed test in the shard on:

- PR #3569, run 50948364861, twice: attempt 1 (02:39-03:25Z) and the re-run (04:17-05:02Z), each at 97%. These
  were the only reds on #3569's required check.
- PR #4026, run 50946717075 (02:30-03:15Z): all 428 items ran, and the cap cut the job 4 seconds into pytest's
  `--durations=0` report. That run also had failures of its own elsewhere.
- PR #4257, run 51007899217, and PR #4322, run 51059506886, at 88-89%.

Shard 5 did fit on some runs after PR #4290's rebalance (runs 50917889427 and 50912421089, 35.8 and 37.9 minutes).

In run 50948364861 the 17 shards took 26-45 minutes each, against about 29 recorded test-minutes each.
`scripts/ui_lane_durations.json` was last recorded on 2026-11-29 and had about 30 untimed entries per shard, each
charged 6 seconds. Shard 5's included `test_console_send_draft_snapshot.py`, `test_library_rag_question_to_answer.py`
and `test_library_file_notes_git_diff.py`, which took about 165, 92 and 70 seconds on #3569.

On 2026-12-18 the owner chose to rebalance only and revisit if timeouts continued (PR #4290). They continued, and on
2026-12-22 the owner chose both to raise the cap to 55 minutes and to re-record the durations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The UI Fast Lane job's cap is 55 minutes, with the owner decision recorded beside it and in ADR-103
- [x] #2 The workflow pins that named the 45-minute cap name 55, and the shard-fits-its-cap check reads the new cap
- [x] #3 The durations file is re-recorded from dev's own green UI runs, so nearly every census entry has a recorded time
- [x] #4 Text that stated the 45-minute sizing as current is marked as history, and the self-hosted pool's 45-minute deadline is named where the cap is set
- [x] #5 Every test that reads the workflow or the durations file passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Raise `timeout-minutes` on `ui-fast-lane` from 45 to 55, with a dated comment naming the decision, the evidence
   and the ADR-359 self-hosted deadline.
2. Move the two pins (`test_derived_artifacts_workflow.py` `== 45`, `test_ci_queue_pressure_contract.py` `<= 45`).
3. Re-record `scripts/ui_lane_durations.json` with `scripts/ui_lane_durations.py` from the latest nightly regression
   runs on dev, and re-deal it if the kept layouts leave a shard or stream over its cap.
4. Mark the 45-minute sizing text as history and add an ADR-103 amendment.
5. Run every test file that reads the workflow or the durations file, plus preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cap.** Only the serial UI Fast Lane changes. The hybrid lane (`JOB_CAP_MINUTES = 45`), the dev-light job
(40 minutes) and every other job keep their caps. `test_every_shard_fits_its_cap_at_its_recorded_worst` reads
`timeout-minutes` from the workflow, so its limit moves from 32.5 to 41.0 recorded minutes.

55 holds on GitHub-hosted runners only. `ui-fast-lane` runs on `vars.CI_TEST_RUNNER || 'ubuntu-latest'`, and the
ADR-359 self-hosted pool's controller ends a busy job at 45 minutes. `CI_TEST_RUNNER` is unset today, so every shard
runs hosted; the comment at the cap says this.

**Durations.** `scripts/ui_lane_durations.py --redeal 51026927933 50769488212 50610685047` takes the 2026-12-20,
12-21 and 12-22 nightly regression runs on dev. Those runs are hybrid; only their green jobs count. They refresh the
stream times, give 508 untimed entries a serial time estimated from stream time over the run's contention, and give
2 entries a new serial time. The other 2,825 timed entries keep their 2026-11-29 serial seconds. 3,335 of 3,338 entries
are now timed. Per review r2, on four 2026-12-22 PR runs the estimated entries ran 1.07-1.11x their estimate and the
measured ones 0.94-0.99x their recorded time, and the heaviest re-dealt shard replays at 34.3-36.9 test-minutes.
The file is re-dealt (`--redeal`).
- Keeping the committed layouts left hybrid runner 4's stream 0 at 33.81 recorded minutes, against its 32.39-minute
  limit, and `test_ui_lane_hybrid.py` failed.
- After the re-deal every serial shard records 33.6 test-minutes. The old file dealt 27.6-30.1 timed test-minutes a
  shard on this census, or 32.0-32.1 with untimed entries charged 6 s. 33.6 is 70% of the 48.25 minutes the new cap
  leaves.
- Under the old 45-minute cap that figure would fail the shard-fits-its-cap check, whose limit there was 32.5 minutes.
  So the re-recording needs the cap raise and ships with it.

A trap for the next recording: the script reads the stored file from its `--out` path. A dry run to a fresh path
starts from nothing and refuses with "0 of its stream entries have a measured serial time". Copy the committed file
to the dry-run path first.

**Verification** (dev ea7c6ad61f plus this change):
- Workflow and durations tests: see the PR body for the counts on the final head.
- Preflight: all derived-artifact checks passed.
- One unrelated flake showed up in the cap-only run:
  `Tests/Notes/test_notes_sync_refused_files_integrity.py::test_discovery_file_gate_preserves_a_bound_note_and_healthy_action`.
  - It failed at line 91 (`assert [] == [update_note]`), on a different case each time.
  - It fails on dev too: the same 23-file batch on dev ea7c6ad61f, `-n 4`, failed it once in two runs
    (`[link-link_or_reparse]`). Run alone, it passed 35 times in 35 without the change and failed 4 times in 25 with
    it, all under a load average of 40-60. The test reads nothing this change edits.

**Files:**
- `.github/workflows/derived-artifacts.yml`
- `scripts/ui_lane_durations.json`
- `Tests/CI/test_derived_artifacts_workflow.py`
- `Tests/CI/test_ci_queue_pressure_contract.py`
- `backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md`
<!-- SECTION:NOTES:END -->
