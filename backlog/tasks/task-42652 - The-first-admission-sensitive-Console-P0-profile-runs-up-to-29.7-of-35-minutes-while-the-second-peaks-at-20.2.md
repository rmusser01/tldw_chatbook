---
id: TASK-42652
title: "The first admission-sensitive Console P0 profile runs up to 29.7 of 35 minutes while the second peaks at 20.2"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-28 17:10
updated_date: '2026-11-30 21:56'
labels:
- follow-up
- ci
priority: low
references:
- .github/workflows/derived-artifacts.yml
- Tests/CI/test_response_rules_critical_gate.py
- Tests/CI/test_console_p0_regression_gate.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-42533 split the admission-sensitive Console P0 job in two (#3782, merged 2026-11-26). Its first 10 PR runs met the target, ending at least 8 minutes under the 35-minute cap. Over all 85 completed PR runs to 2026-11-28 16:25Z, the two profiles are unbalanced:

| Profile | Holds | Median | p90 | Max |
|---|---|---|---|---|
| `admission-sensitive` | head | 22.9 min | 26.3 min | 29.7 min |
| `admission-sensitive 2` | tail | 17.2 min | 19.4 min | 20.2 min |

Three head runs went above 27 minutes: 27.6, 29.7 and 27.1. The head grew after TASK-42533's projection: #3784 (TASK-42525), merged 21 s after the split, appended `Tests/Chat/test_console_failed_call_retry_ownership.py` to the head step, and that file takes about 10-12 min in CI (620 s and 723 s in two runs). Moving about 3 minutes from the head to the tail would leave both with room. That file cannot move whole: the tail's 20.2-minute maximum plus 10-12 minutes would break the 8-minute margin. So the 3 minutes must come from other head files, or the file must be split.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Files move from `admission-sensitive` to `admission-sensitive 2` (no file in both, each keeping its isolation profile and flags), chosen from measured per-file times
- [x] #2 The lane pins (`Tests/CI/test_response_rules_critical_gate.py`, `Tests/CI/test_console_p0_regression_gate.py` and any other that lists the moved files) match the new lists
- [ ] #3 Over the next 10 nightly runs after the change, each of the two profiles' slowest run ends at least 8 minutes under its cap (rewritten 2026-11-30: since tiered CI, TASK-43230, these lanes run only on the nightly and on PRs into main)
<!-- AC:END -->

## Implementation Plan

1. Per-file times from the CI logs (progress-line timestamps; `--durations=25` names only the slowest tests): the five nightlies 2026-11-26..30 and the seven full PR runs since #3844.
2. Each run's runner speed from the files common with a reference log, so a move can be replayed at each run's own speed.
3. Move whole files from the head to the tail (both all bootstrap_profile, so no order rule changes), chosen so both replay at least 8 min under the cap.
4. Update the pins; rewrite AC#3 for tiered CI.

## Implementation Notes

Round 30 (ci stream), owner decision 4 of 2026-11-30, "Rebalance on nightly data".

**Measured.** On the 2026-11-30 nightly (run 46395676822) the head took 27.2 min: 1.6 of setup and collection, then the failed-call retry file 685 s and the rest 14.1 min. The tail took 13.1. Over the five nightlies 2026-11-26..30 the head ran 26.3, 29.7, 27.8, 19.5, 27.2 and the tail 16.6, 17.7, 19.3, 19.2, 13.1. The runners differ: on the files they share with that nightly, the head's runs took 0.72-1.10x its time and the tail's 1.00-1.52x.

**Moved** (head to tail, whole and in order, after the skill-discovery capture file): the wrapped skill collaborator Send file, the received-route and skill-discovery wrapped-collaborator files and the subclassed-controller queue file (TASK-41319/41642/41643). On the 2026-11-30 nightly they took 271.7 s of the head. Replayed at each nightly's own runner speeds, the head becomes 21.8, 24.6, 23.0, 16.4, 22.7 and the tail 20.6, 21.9, 24.0, 23.6, 16.1 min: every run at least 10.4 min under the cap. The failed-call retry file stays (685 s; moving it would take the tail to 25-30).

**Correction (review round 1):** that tail replay scaled the moved files by 0.66, the ratio of the tail's 11-30 reference runner to the head's (close to the median head factor over the median tail factor, about 0.89/1.35), and the 0.66 was not stated. Bounding the tail runner at no faster than the head's (factor 1.0) gives 22.6, 24.1, 26.4, 25.8 and 17.6. So the worst nightly ends 8.6 min under the cap, not 10.4. The full PR runs of 2026-11-30 carried #3804's native workflow file in the tail, so they do not replay this list.

**Pins.** `Tests/CI/test_response_rules_critical_gate.py`'s INHERITED lists for both steps. `Tests/CI/test_console_p0_regression_gate.py` reads the steps, so it needed no edit.

**AC#3** cannot be checked yet: it needs nightlies after this merges. It was rewritten from "the next 20 PR runs": since TASK-43230 a PR into dev runs only the light job, so these lanes run only on the nightly and on PRs into main.

**Overlap with open PR #3804** (TASK-42779). It moves `Tests/Chat/test_workflow_planning_native.py` into this tail, first. The seven full PR runs of branch `codex/shared-console-mobile-pr` (2026-11-30) carried that file in the tail already: the tail took 18.9-33.0 min there, the file alone 328-600 s. With both changes the tail would replay at 22.1-38.3. So the two do not fit together: whichever lands second must re-place the native workflow file (or this block).

**Correction (review round 1): there are textual conflicts too.**
- **Workflow:** this branch and #3804 both insert lines at the admission-sensitive 2 step's comment block, right after the TASK-42513 line, so whichever lands second stops on a conflict there.
- **ADR-103's counts:** both change them. Combined: 34 eligible test jobs per PR, 34 concurrent test runners, 35 with perf-guard.
- **Time:** the tail collision stands, 22.1-38.3 min with both. Whoever lands second must re-place the native workflow file (or this block). The coordinator talks to #3804's owner.

**Not covered here: the sandboxed and restore profiles** (filed as TASK-43740 with the measurements and an owner question). After #3717 and #3844 they hold the two largest bootstrap files, the trace-recovery file (747-1135 s a run) and the traced-actions file (1057-1671 s), and the admission profiles may take nothing new. Over the eight runs of each since those merged, sandboxed took 19.7-28.3 min and restore 20.0-31.9.

