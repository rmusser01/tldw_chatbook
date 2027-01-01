---
id: TASK-74219
title: Re-record and re-deal the UI lane so shard 3 stops hitting its cap
status: Done
assignee:
  - '@claude'
created_date: '2027-01-01 18:30'
updated_date: '2027-01-01 18:30'
labels:
  - ci
  - ui-lane
dependencies: []
references:
  - scripts/ui_lane_durations.json
  - scripts/ui_lane_durations.py
  - scripts/check_ui_pr_gate_census.py
  - backlog/decisions/103-fast-pr-lane-and-required-gate-aggregation.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2027-01-01 UI Fast Lane 3 was cancelled at its 55-minute cap on PR 4645 (run 53146061606) although all 740 tests in
it had passed. That turns the required "Derived artifacts reproduce from their sources" check red. Shard 3 held
44-53 test-minutes in four recent pull request runs, while the deal expects about 34.5 on every shard.

The durations were last recorded on 2026-12-22. 169 census entries have no recorded time and are charged 6 seconds
each. One of them, `test_settings_speech_category_ownership.py`, takes 349-447 seconds and sits on shard 3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The durations file is re-recorded from dev's own green UI jobs with the recorder, with no hand edit
- [x] #2 Replayed with the times of four recent pull request runs, the slowest serial shard has at least 7 minutes left under the 55-minute cap
- [x] #3 The cap, the shard count, the lane mode, the serial-only list and the set of tests are unchanged
- [x] #4 Every Tests/CI file that reads the workflow, the census or the durations file passes
- [x] #5 ADR-103 records the recording and what it could not time
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare the recorded seconds with the actual seconds of four pull request runs, per entry and per shard.
2. Dry-run the recorder with recent nightlies, once keeping the stored places and once with `--redeal`; then again with
   a serial run on dev.
3. Replay both deals with the actual times, check the hybrid stream limit, and take the smaller change that holds.
4. Run the Tests/CI files that read these files, and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Re-recorded with `scripts/ui_lane_durations.py --redeal 52505579859 52944216323 53122669509 53183427309`: three recent
dev nightlies, and a full serial run on dev started for this (`release=true`, all 17 UI lanes
green). Every one of the 3,504 entries now has a measured serial time; 169 had none.

**Why the serial run.** `test_settings_speech_category_ownership.py` (363 s) sat on a nightly runner that was stopped at
its deadline every night, so nightlies alone could not time it. A first recording from four nightlies left it at 6 s.

**Why a re-deal.** With the new times, keeping the stored places would put five hybrid streams and two serial shards
over their limits. `--redeal` is the procedure ADR-103 names for that.

**Effect**, replayed with the actual times of four pull request runs (two runs each of two pull requests). Slowest
serial shard, test-minutes:

| Run | Old deal | New deal |
|---|---|---|
| 53084165279 | 48.5 | 39.8 |
| 53088199151 | 47.5 | 37.5 |
| 53142198214 | 47.9 | 38.2 |
| 53146061606 | 52.6 | 41.3 |

One shard of run 53142198214 has no green log, so its 206 entries are charged their median over the other runs.

A job takes up to about 2.7 minutes more than its tests, so the worst case leaves about 11 minutes under the cap.

**What is left.** The hybrid (nightly) lane is nearly full: 31.8 of about 32.4 recorded minutes per stream. Adding the
12-24 nightly to the recording would put it over, so it is left out. Further growth needs a seventh hybrid runner, an
owner decision.

**Checked:** the 32 Tests/CI files that read the workflows, the census or the durations pass (2,387 tests); preflight and the
Ruff gate pass.

**Files:** `scripts/ui_lane_durations.json`, a figure in `scripts/check_ui_pr_gate_census.py`, a pointer in
`.github/workflows/derived-artifacts.yml` (comments only), ADR-103.
<!-- SECTION:NOTES:END -->
