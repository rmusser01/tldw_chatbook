---
id: TASK-43400
title: Deal the UI lane by recorded duration into fewer shards
status: Done
assignee:
  - '@claude'
created_date: '2026-11-30 01:15'
updated_date: '2026-11-30 02:10'
labels:
  - ci
dependencies:
  - TASK-43230
references:
  - scripts/check_ui_pr_gate_census.py
  - scripts/ui_lane_durations.py
  - scripts/ui_lane_durations.json
  - .github/workflows/derived-artifacts.yml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner-approved work, 2026-11-30: make the UI Fast Lane far cheaper in jobs and runner-minutes. Shards are balanced by recorded duration, as NousResearch/hermes-agent balances its Python slices with longest-processing-time-first from durations saved only from green main pushes.

The account's hosted pool runs about 40 jobs at once and is currently throttled. The lane's 42 round-robin shards at 21 at once took about half of it for every UI run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Setup, collection and test time per shard, and the payload, are measured from recent UI shard logs (read-only, within about 300 API calls). The ADR has the expected wall time, runner-minutes and concurrency for 6, 8, 10, 12, 16, 21 and 42 shards, serial and with in-shard parallelism.
- [x] #2 In-shard parallelism is tried locally on a real shard and reported to the owner, not implemented, because running tests beside each other changes how the census was verified
- [x] #3 The lane deals the census longest-first onto the least-loaded shard from a committed durations file; each shard is a census subsequence run serially in census order; the deal is deterministic and covers every entry exactly once
- [x] #4 Durations are recorded only from successful UI shards of push or dispatch runs on dev or main, never from a pull request; the census check rejects a file recorded otherwise or one the lane cannot read
- [x] #5 The lane runs fewer shards, all at once, under a cap that fits each shard's recorded worst plus its fixed cost 5 min under; the census checker and its floor keep working; the UI lane's `if` and verdict stay as TASK-43230 set them
- [x] #6 Caches that pull requests save but never reuse are removed; where a cache does not help, the ADR says so
- [x] #7 ADR-103 records the owner decision of 2026-11-30 in place of the 2026-11-16 "42 shards, 21 at once"
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR: amends ADR-103 (UI lane capacity amendments).

1. Read the UI shard jobs' step timings and logs (5 full PR runs, 3 nightlies); fit collection time against files per shard; replay entry costs.
2. Model 6 to 42 shards, serial and with k census-order streams per runner; try 4 streams locally on one real shard.
3. Add `balanced_shards` and the durations file to the census checker, and `scripts/ui_lane_durations.py` to record it. Record from the 3 nightlies.
4. Set the matrix, `max-parallel` and cap; update the shard-count statements, the census header and the replay.
5. Find the PR-scoped caches and drop the ones no PR can reuse.
6. Pins: the deal, the recording rule and the committed file; run `Tests/CI`, the checkers, the ruff gate and actionlint.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Measured** (2026-11-27..29, 377 green shard jobs; the details and table are in ADR-103's 2026-11-30 amendment).
- Each shard pays about 1.75 min whatever it holds: 51 s of setup (checkout 26, install 19, setup-python 4), 48 s of collection (47.8 s + 0.02 s a file) and about 6 s after the tests.
- The census is about 450 test-minutes a run, 525 at each entry's recorded worst. A 42-shard run cost about 526 runner-minutes.
- With the fixed share at 14%, fewer serial shards cut jobs and peak runners but at most about 10% of runner-minutes.
- Only parallel processes on each runner cut those substantially: about 60-75% at 4 per 4-vCPU runner.

**Local trial of in-shard parallelism.** One real shard: 42-way shard 7, 71 entries, 130 tests.
- Serial in one process: all 130 passed, 545 s.
- As 4 duration-balanced, census-ordered processes at once, twice: 235 s and 183 s (2.3x and 3.0x faster), on a host other sessions kept at load 28-50.
- Both parallel runs failed paint-frame tests that passed serially, both in `test_console_character_section_collapsed_render.py`:
  - `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing` (line 370) failed both times;
  - `test_send_with_the_character_section_collapsed_renders_nothing_there` also failed in the second run.
- That is the kind of red concurrency adds to a gate verified serially, so it is reported for the owner's decision and not built.

**Built.**
- `balanced_shards` deals each entry, slowest first (census order breaks ties), onto the least-loaded shard (lowest index breaks ties), and sorts each shard back into census order. `--shard` uses it. Round-robin `shard` stays for the replay's census-reordering tools, which model only that old deal.
- `scripts/ui_lane_durations.py` records `scripts/ui_lane_durations.json`. It refuses any run that is not a Derived Artifacts `push` or `workflow_dispatch` on dev or main, reads only successful UI shard jobs, and keeps each entry's slowest run.
- The first file is from the 3 nightlies (46248510745, 46130124918, 45973810353; 41 of 42 shards green each night, a different red one each time): 2,832 of 2,988 entries. The 156 entries added on 2026-11-29 are charged `UNTIMED_SECONDS` (12 s, about the 75th percentile) until the next recording.
- 16 shards, `max-parallel: 16`, a 40-min cap. At the recorded worst a shard carries 32.8 test-min plus 1.75 fixed. The replay also prints the duration deal.
- Caches: `tool-recovery.yml`, `task-598` and `task-601` run only on PRs and saved a never-reused pip cache per PR: 53 of 56 caches, 3.7 of 5.9 GB. They no longer cache pip. The Derived Artifacts lanes keep `cache: pip`: they restore the key `dev-light` saves on dev pushes and save nothing.

**Before and after, one UI run (full tier or a UI-source dev PR).**

| | Jobs | Peak runners | Runner-min | Wall (no queueing) |
|---|---|---|---|---|
| Before | 42 | 21 | about 524 | about 25 min, two waves |
| After | 16 | 16 | about 479 | about 30 min, one wave |

Files: `scripts/check_ui_pr_gate_census.py`, `scripts/ui_lane_durations.py` (new), `scripts/ui_lane_durations.json` (new), `scripts/ui_lane_shard_replay.py`, `scripts/ui_pr_gate_census.txt`, `.github/workflows/derived-artifacts.yml`, `.github/workflows/tool-recovery.yml`, `.github/workflows/task-598-platform-evidence.yml`, `.github/workflows/task-601-platform-evidence.yml`, ADR-103, and the Tests/CI pins (`test_ui_lane_durations.py` new).
<!-- SECTION:NOTES:END -->
