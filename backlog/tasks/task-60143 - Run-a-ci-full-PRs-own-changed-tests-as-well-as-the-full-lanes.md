---
id: TASK-60143
title: >-
  Run a ci:full pull request's own changed tests as well as the full lanes
status: In Progress
created_date: 2026-12-29 21:30
assignee:
- '@claude'
labels:
- ci
priority: medium
references:
- scripts/ci/tier_policy.py
- .github/workflows/derived-artifacts.yml
- backlog/decisions/366-tiered-development-and-release-ci.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A pull request into dev runs its own changed test files, and a sample of the test files that depend on what it changed. The `ci:full` label swaps that selection for the full lanes. Those lanes run fixed lists of test files, so a changed test file that no lane names does not run at all. People add the label to be safer and lose the check that is closest to their change.

Ten labelled pull requests were replayed. They changed 829 test files, and no full lane runs 577 of those. Without the largest one (PR 3345, 637 files), it is 131 of 192. The notes of TASK-38593 describe a way around the gap: push once without the label, then add it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A pull request into dev that carries `ci:full` runs every full lane, and the light job with the same test files it would get without the label
- [ ] #2 The plan of these events is unchanged: pull requests into main (labelled or not), the nightly run, pushes to dev, manual runs, and labelled pull requests into dev while the tiered opt-in is off
- [ ] #3 The required check of a labelled pull request passes only when the full lanes and the light job both passed
- [ ] #4 For the test file PR 3345 changed, a labelled plan selects the test file that change broke, and the test for this fails without the change
- [ ] #5 The job summary and the cost report name the labelled tier as what it is, and a pull request that already carries the label is not told to consider it
- [ ] #6 ADR-366 and the CI README state the rule, its measured cost in runner minutes, and what a labelled pull request still does not run
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write the tests first and watch them fail: the plan of a labelled pull request on a real two-parent merge, the PR 3345 case on the real tree, the events that must not change, and the workflow contract tests for the tier check and the cost report.
2. Let the label add the full lanes to the pull request's own plan in `tier_policy.py`, instead of replacing it.
3. Accept that plan in the workflow's tier check, and give it its own name and budget in the cost report.
4. Amend ADR-366 and the CI README, with the cost measured from recent runs.
<!-- SECTION:PLAN:END -->
