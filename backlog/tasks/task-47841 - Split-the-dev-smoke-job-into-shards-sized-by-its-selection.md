---
id: TASK-47841
title: Split the dev smoke job into shards sized by its selection
status: Done
created_date: 2026-12-19 17:33
labels:
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The dev smoke job (Dev smoke and affected contracts) runs Tests/CI and every selected test file one after another on one runner, with a 40-minute limit. PR #4274's selection (25 files, about an hour of serial tests) was cancelled at that limit four times out of four, while every test it reached passed. The owner chose to split the job rather than raise its limit (2026-12-19). A large selection should be spread over several runners, and a small one should keep one runner, so the light tier's runner use does not grow for the common case.
<!-- SECTION:DESCRIPTION:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure #4274's cancelled smoke run per file (run 50437530408, job 155647020696).
2. Preflight (`scripts/ci/tier_policy.py`) writes a `light_shards` output sized by the selection's file count.
3. `dev-light` becomes a fail-fast-off matrix over that output; each job passes its index and total to `scripts/ci/run_light.py`, which runs every Nth file group and refuses an unusable index.
4. Tests in `Tests/CI/test_tiered_ci.py` for the count, the dealing, the refusal and the workflow wiring; README note.
<!-- SECTION:PLAN:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A light selection that is too large for one runner runs on several smoke shards, each running a disjoint part of it, and together they run every selected file exactly once
- [x] #2 A small light selection (the merged-dev smoke and a typical PR) still runs on one smoke runner
- [x] #3 The required check fails when any smoke shard fails or is cancelled, and a shard index the runner cannot use fails the shard instead of skipping tests
- [x] #4 The shard count and dealing are covered by tests in Tests/CI
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Measured (2026-12-19).** #4274's fourth smoke run (job 155647020696) ran 25 file groups one after another: Tests/CI 5:57, then `test_destination_visual_parity_correction.py` (70 nodes) 7:43, `test_settings_advanced_disclosures.py` (29 nodes) 6:38, `test_settings_category_sweep.py` still running after 6:19 at the cancel, four of the five MCP files 1:40 to 2:38 each, and the six Settings files and `Tests/test_smoke.py` after it never started. Every test that ran passed. About an hour serially; earlier runs reached file 22, 17 and 18.

**Shape.** Preflight writes `light_shards`, `[1..ceil(files / 7)]`, with `Tests/CI` counted as a file and a file's node ids as one file, as `run_light.py` groups them. `dev-light` takes it as `strategy.matrix.shard` with `fail-fast: false` (the UI lane's rule: one red shard must not hide another), and each job sets `LIGHT_SHARD` / `LIGHT_SHARDS` from `strategy.job-index` / `job-total`. `run_light.py` runs `plan(targets)[index::total]`, so `Tests/CI` (index 0) runs once, in the first shard. Seven files of about 2.2 minutes plus Tests/CI's 6 fit under the 40 with room; #4274's 25 files become 4 shards. The merged-dev smoke (4 files) and any selection up to 6 files keep one runner, so the common light run uses no more runners than before.

**Fail closed.** An index outside `0..total-1`, or one that is not a number, raises `Refusing an invalid smoke shard` rather than running nothing and passing. The required check's verdict step (`needs.dev-light.result != 'success'`) is unchanged: a matrix job's result is `success` only when every shard succeeded, so a red or cancelled shard fails it. A missing or empty `light_shards` output makes `fromJSON` fail the job.

**Env leak.** Tests/CI runs inside shard 0, whose step sets `LIGHT_SHARD=0` and `LIGHT_SHARDS=N`. The existing `run_light.main` tests would inherit both and run a third of their own selection (checked by hand: `['Tests/CI', 'Tests/c.py']` of four groups at 0/3), so the module's autouse fixture now clears them, as it already did `GITHUB_STEP_SUMMARY`. Tests/CI passed 2,510 with `LIGHT_SHARD=0 LIGHT_SHARDS=3` set.

**Ceiling.** The count goes by files, not recorded seconds, and dealing is round-robin, so seven heavy files can still share a shard. If a shard nears the cap, deal by `scripts/ui_lane_durations.json` as the UI lane does (`ponytail:` comment at `LIGHT_SHARD_FILES`). Node-id selections of a `PARALLEL_SUITES` file still run without workers (`run_light.py`, pinned by an existing test); left as is.

**Files.** `.github/workflows/derived-artifacts.yml` (preflight output, `dev-light` strategy and step env), `scripts/ci/tier_policy.py` (`LIGHT_SHARD_FILES`, `light_shards`, the output), `scripts/ci/run_light.py` (`shard()`), `Tests/CI/test_tiered_ci.py`, `scripts/ci/README.md`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The dev smoke job is now a matrix that preflight sizes: one shard per 7 selected files (Tests/CI counted as one), each running every Nth file, Tests/CI in the first. A small selection keeps one runner; #4274's 25 files run on 4. A bad shard index fails the job, and the required check fails on any red or cancelled shard. The 40-minute limit is unchanged.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
