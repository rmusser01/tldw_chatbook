---
id: TASK-60143
title: >-
  Run a ci:full pull request's own changed tests as well as the full lanes
status: Done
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
- [x] #1 A pull request into dev that carries `ci:full` runs every full lane, and the light job with the same test files it would get without the label
- [x] #2 The plan of these events is unchanged: pull requests into main (labelled or not), the nightly run, pushes to dev, manual runs, and labelled pull requests into dev while the tiered opt-in is off
- [x] #3 The required check of a labelled pull request passes only when the full lanes and the light job both passed
- [x] #4 For a test file that PR 3345 changed, a labelled plan selects the test file that imports it and that the PR broke, and the test for this fails without the change
- [x] #5 The job summary names the labelled tier as what it is and does not tell a labelled pull request to consider the label; the cost report does not take such a run for a nightly
- [x] #6 ADR-366 and the CI README state the rule, its measured cost in runner minutes, and what a labelled pull request still does not run
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write the tests first and watch them fail: the plan of a labelled pull request on a real two-parent merge, the PR 3345 case on the real tree, the events that must not change, and the workflow contract tests for the tier check and the cost report.
2. Let the label add the full lanes to the pull request's own plan in `tier_policy.py`, instead of replacing it.
3. Accept that plan in the workflow's tier check, and give it its own name and budget in the cost report.
4. Amend ADR-366 and the CI README, with the cost measured from recent runs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ci:full` now adds the full lanes to a dev PR's own selection instead of replacing it.

**What changed**

- `scripts/ci/tier_policy.py`: a labelled dev PR is planned like any dev PR, then `full` is set on top. `ui` stays false, because the full lanes include the UI lane. The job summary names both halves and does not suggest the label.
- `.github/workflows/derived-artifacts.yml`: the required check accepts both outputs true on any event, not only on the nightly. The cost report tells a nightly by its dispatch input, and warns above 1,100 runner-minutes for a full run instead of 1,000.
- ADR-366 has the amendment with the measured cost; the CI README follows it.
- Tests: `Tests/CI/test_tiered_ci.py`, `test_derived_artifacts_workflow.py`, `test_ci_cost_report.py`; a comment in `test_ui_lane_shard_count_statements.py`.

**Decisions**

- Nothing skips a file that a lane also runs. That would save about half of a light job and needs a second selection mode.
- The caps stay. The amendment lists what a labelled PR still does not run.
- Deviation from step 3 of the plan: the cost report has no tier of its own for a labelled PR. It counts as "full", with the higher limit.

**PR 3345**

The PR's app change broke the test, not its edit to the other test file. The new test uses that edit alone, because it is what lets the selection reach the broken file. For the whole PR (637 test files) the 20-file cap leaves it out, with the label or without, so this change would not have caught that break.

**Evidence**

- The new and changed tests fail on dev's policy and workflow (10 failures) and pass with the change. All of `Tests/CI` passed: 2,546, with 3 skipped that only run as children of other tests.
- The old and the new script were run on 17 kinds of event. Only a labelled dev PR with the opt-in on, draft or not, gives a different result; its targets and shards equal those of the unlabelled PR.
- Not run: a real labelled run on GitHub, which costs about 950 runner-minutes.

**Left for later**

After "re-run failed jobs", the cost report counts the carried-over jobs again: GitHub gives them new ids. Five of the 28 full runs measured here showed 1,573 to 1,993 minutes where about 960 to 1,110 were used.
<!-- SECTION:NOTES:END -->
