---
id: TASK-43230
title: 'Run sanity checks, and the UI lane for UI source, never the full CI on dev PRs'
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 20:45'
updated_date: '2026-11-30 01:30'
labels:
  - ci
dependencies:
  - TASK-42626
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The owner's policy, stated on 2026-11-29: CI on PRs into `dev` is a sanity check, and PRs into `main` get the full CI. The one exception is a dev PR that changes UI code, which runs the UI CI too.

The tiered selection (ADR-366, TASK-42521 and TASK-42626) still sent a dev PR to the full run, about 63 jobs including 42 UI shards, for any CI, build, test-harness, schema or guard-data input. In the 24 hours to 2026-11-29 20:30 UTC, 28 of the 48 dev PR runs that started jobs went full, at about 823 runner-minutes each against a light run's 13.6. The hosted-runner pool those runs use is shared with tldw_server, which at the same time had 0 jobs running and 101 queued.

Owner decisions of 2026-11-29:
1. A dev PR runs preflight, the light job and, when UI code changed, the UI lane, and never the full run. A change that used to force the full run still runs its own runnable tests and records why. `ci:full` stays. Main PRs are unchanged.
2. UI code means UI source only: `tldw_chatbook/UI/`, `tldw_chatbook/Widgets/`, `tldw_chatbook/css/`, plus edits inside the `ui-fast-lane` job, mapped from diff hunks. `Tests/UI`, the census and its scripts do not count on their own. Detection fails safe.
3. Superseded PR runs keep being cancelled by `merge-queue.yml`'s `cancel-superseded` job; no concurrency group.
4. This lands before #3815 and #3802, and supersedes the approach of #3817 (TASK-42839).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A dev PR's plan is never the full run: every former broad reason becomes a `broad input` note, and the plan still runs the smoke set, subsystem smoke and the PR's own runnable test files with their capped samples
- [x] #2 An own test file the light job cannot run (no lane runs it whole, deselected, split, push or nightly only) is noted and not run; a removed module's subsystem smoke runs
- [x] #3 `ci:full`, PRs into main, the nightly run, dev pushes and manual dispatches select what they selected before
- [x] #4 Preflight emits `ui`; it is `true` for a light dev PR that changes a file under `UI_SOURCE_PREFIXES` or a line inside the `ui-fast-lane` job, located from the `-U0` hunks in each side's own version of the file
- [x] #5 `Tests/UI`, the census and its scripts do not set `ui` on their own; an empty range or any detection error sets it
- [x] #6 The UI lane runs when the full tier or `ui` says so, and its verdict repeats that condition: a skipped lane passes only when the tier skipped it, and a failed, cancelled or skipped lane that should have run fails the required check
- [x] #7 The tier check fails on a missing or inconsistent `ui`
- [x] #8 The required job keeps its name and always reports; no path filter is added
- [x] #9 No concurrency group cancels pull_request runs; the stale TASK-21250 comment points at `cancel-superseded`
- [x] #10 Tests/CI pins the tiering, the UI detection, the skip acceptance (a truth table over the real conditions) and the cancellation boundary
- [x] #11 ADR-366 records the amendment, its cost estimate and the cost accepted; `scripts/ci/README.md` describes the policy as it now runs
- [x] #12 A changed or deleted `Tests/**/conftest.py` runs a test file below its directory (smoke first, else the first laned file the light job can run, within the cap), or the plan says only the release run covers it
- [x] #13 A removed application module runs the Tests files that import or name it, as a sample
- [x] #14 Preflight annotates each broad input as a warning and writes the tier, its reason and the UI lane decision to the job summary
- [x] #15 A YAML anchor, alias or merge key in either version of the workflow runs the UI lane
- [x] #16 The cost report's warning budget follows the tier
- [x] #17 A change to `pyproject.toml`'s `[project]` dependencies or a root `requirements*.txt` runs the UI lane (review I3; owner ruling pending)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR: amends ADR-366 (third amendment); no new ADR.

1. Measure where the dev PR runner-minutes go (24 h of PR runs: tier, preflight reasons, job medians) and the UI-touch rate.
2. In `scripts/ci/tier_policy.py`, collect the broad reasons as notes instead of returning the broad plan; gate the PR's own files on `runnable`; run subsystem smoke for removals too.
3. Add `UI_SOURCE_PREFIXES`, `edited_jobs` (hunks to jobs) and `ui_lane` (fail safe), and write the `ui` output.
4. In `derived-artifacts.yml`, add the `ui` output, the UI lane and verdict condition, the `ui` tier check, and rewrite the TASK-21250 comment.
5. Update the Tests/CI pins that encoded the broad behaviour; add the UI detection, truth-table and cancellation tests.
6. Append the ADR-366 amendment and update `scripts/ci/README.md`; replay recent dev merges.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Approach.** `select_changes` no longer returns early. The cheap reasons loop records one reason per path, first reason wins, so the old precedence holds. The conftest-time and post-cut checks append theirs. All of them lead the reason as `broad input: <reason>` notes, at most five, and the plan goes on to the existing light selection. The PR's own changed test files are now gated on `runnable()`, so files the light job cannot run never reach the light job. Subsystem smoke runs for a removed module too.

**UI detection.** `ui_lane` runs only for a light dev PR, after `changed_paths`. A change under `UI_SOURCE_PREFIXES` decides it. Otherwise, for a change to `derived-artifacts.yml`, `edited_jobs` reads each side of every `git diff -U0` hunk in its own version of the file (`git show <sha>:<path>`) and maps lines to jobs the way `_lanes` splits the file. It ignores the environment's `GIT_*` variables, as `tracked()` does. Any exception, and an empty change range, runs the lane.

On real history, the 42-shard re-deal (8c47eb268e) maps to `ui-fast-lane` and `library-shell-dev`. The twelve latest rider commits map only to their own lanes.

**Workflow.** Changes:
- the `ui` output;
- the UI lane's `if`, now `(full || ui) && <event condition>`, with its verdict step repeating it;
- the tier check's `ui` rule;
- a header note and the rewritten TASK-21250 comment.

No other lane's condition changed. No concurrency or trigger changed.

**Measured.** Over the last 60 dev merges at 3b7af8cd64, replayed with each merge's own diff against today's tree:
- 32 went broad under the previous selection, and 0 do now;
- 16 run the UI lane;
- the largest selection is 27 test files, the median 11.

Job medians over the 24 hours, in runner-minutes: preflight 4.3, `dev-light` 7.5, UI shard 12.5 (42 shards), PR Fast Lane 33.0.

**Review fixes (round 1).** Changes:
- I1: a conftest edit runs a test below its directory. Over the 28 real conftests, 24 select one; the 4 with no laned test below them say only the release run covers them.
- M1: a removed module runs its importers; a static check was rejected as a guess-based required failure.
- I2: `::warning` annotations and a job summary for broad inputs.
- M2: YAML anchors fail safe.
- M3, M5, M6: comment fixes.
- M3 also replaces a vacuous pin with evaluated group and cancel-in-progress pins.
- M4: per-tier cost budgets.
- M7: the README runbook.
- M8: `!` precedence in the contract tests' expression reader.

The replay is unchanged: 0 of 60 broad, 16 UI, largest selection 27 files.

**I3 (separate commit, owner ruling pending).** `UI_DEPENDENCY_MANIFESTS` adds the UI lane for a dependency change. In the last 60 merges two changed `pyproject.toml`, neither its dependencies, so this added no UI lane run there.

**Not verified.** The light job's time on the formerly broad PRs' larger selections has not been measured on hosted runners. TASK-42626 measured a 20-file plan at 20 min locally, against the job's 30-minute cap.

**Files.**
- `scripts/ci/tier_policy.py`
- `.github/workflows/derived-artifacts.yml`
- `Tests/CI/test_tiered_ci.py`
- `Tests/CI/test_derived_artifacts_workflow.py`
- `Tests/CI/test_ci_queue_pressure_contract.py`
- `Tests/CI/test_cancel_superseded_ci.py`
- `backlog/decisions/366-tiered-development-and-release-ci.md`
- `scripts/ci/README.md`
<!-- SECTION:NOTES:END -->
