---
id: TASK-74219
title: Re-record and re-deal the UI lane so shard 3 stops hitting its cap
status: In Progress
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
- [ ] #4 Every Tests/CI file that reads the workflow, the census or the durations file passes
- [x] #5 ADR-103 records the recording and what it could not time
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare the recorded seconds with the actual seconds of four pull request runs, per entry and per shard.
2. Dry-run the recorder with recent nightlies, once keeping the stored places and once with `--redeal`.
3. Replay both deals with the actual times, check the hybrid stream limit, and take the smaller change that holds.
4. Run the Tests/CI files that read these files, and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Re-recorded with `scripts/ui_lane_durations.py --redeal 51557189234 52505579859 52944216323 53122669509`. These four
dev nightlies together have a green job for each of the six hybrid runners. 137 entries get their first time; 32 stay
untimed, 169 were.

**Why a re-deal.** Keeping the stored places would have moved no test and gave shards almost as even, but it put five
hybrid streams over their limit (the fullest at 37.2 recorded minutes, limit 32.3). `--redeal` is the procedure ADR-103
names for that.

**Effect**, replayed with the actual times of four pull request runs (two runs each of two pull requests). Slowest
serial shard, test-minutes:

| Run | Old deal | New deal |
|---|---|---|
| 53084165279 | 48.5 | 43.5 |
| 53088199151 | 47.5 | 41.6 |
| 53142198214 | 47.9 | 40.7 |
| 53146061606 | 52.6 | 44.9 |

A job takes up to about 2.6 minutes more than its tests, so the worst case leaves about 7.5 minutes under the cap.

**What is left.** `test_settings_speech_category_ownership.py` (349-447 s) is still untimed: its nightly runner was
stopped at its deadline every night before reaching it. It now makes shard 16 the slowest. It also puts a hybrid stream
on runner 0 at about 40 expected minutes, so that nightly runner will probably be stopped too until a serial run on dev
times the file. ADR-103's new amendment has the details.

**Files:** `scripts/ui_lane_durations.json`, a figure in `scripts/check_ui_pr_gate_census.py`, a pointer in
`.github/workflows/derived-artifacts.yml` (comments only), ADR-103.
<!-- SECTION:NOTES:END -->
