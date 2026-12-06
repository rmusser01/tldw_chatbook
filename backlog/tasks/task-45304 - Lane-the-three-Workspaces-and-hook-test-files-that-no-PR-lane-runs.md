---
id: TASK-45304
title: "Lane three claim-ownership test files that no named PR lane runs"
status: Done
assignee:
- '@claude'
created_date: '2026-12-06 08:24'
updated_date: '2026-12-06 18:30'
labels:
- follow-up
- ci
priority: medium
references:
- Tests/Workspaces/test_worktree_activity.py
- Tests/Chat/test_native_legacy_hook_handoff.py
- Tests/Workspaces/test_native_change_review_ownership.py
- .github/workflows/derived-artifacts.yml
dependencies:
- TASK-42605
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 32 (TASK-42605 review). A grep of `.github/workflows/derived-artifacts.yml`, `Tests/CI` and `scripts` at dev 69c2bc04d5 finds no mention of these three files, so only a changed-files run or a whole-tree run executes them. TASK-42605 added the tests that pin claim restart copy to them, so a regression there would reach dev unseen by the light tier.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the three files runs in a named PR lane (or its absence is justified in the lane census)
- [x] #2 The chosen lane keeps its profile time margin, with the measured serial seconds recorded
<!-- AC:END -->

## Implementation Plan

1. Measure the three files serially, pick the named PR lane whose nightly times leave an 8-minute margin.
2. Append them to that lane and pin the lane's targets.

## Implementation Notes

- All three run in the `dreams-tracking` job (Dreams tracking tests and unlaned riders), last, after Tool_Packs, in the bootstrap_profile tail with TASK-33621.245's trace skip file. Serial seconds at load 11-15 (macOS, the lane's flags): native change-review ownership 44.1 s (43 tests; two nodes red on dev, TASK-45305, included), native legacy hook handoff 24.4 s (10 tests), worktree activity 1.3 s (53 tests; one bootstrap_profile node, so it cannot precede Tool_Packs). The whole step with them passes in the lane's order but for those two reds (1721 passed, 2 failed, 1016.8 s, load 7-12).
- Why this lane: the job took 13.5-18.0 of 30 min on the 12-05 and 12-06 nightlies and a ci:full run; the four added files cost about 3.5 min, so 21.5 at worst. pr-fast-lane-admission-4 took up to 28.2 of 35, and the MCP workbench lane is pinned to exactly its two files.
- Pinned in `DREAMS_TRACKING_RIDERS` (`Tests/CI/test_ci_queue_pressure_contract.py`); `--collect-only` with the step's argv selects all four files.
- After the rebase onto the claims fixes (TASK-45305), `test_native_change_review_ownership.py` runs green: 43 passed in 30.8 s at -n 2, load 8.
