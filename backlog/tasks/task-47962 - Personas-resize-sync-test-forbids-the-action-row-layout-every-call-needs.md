---
id: TASK-47962
title: Personas resize-sync test forbids the action-row layout every call needs
status: Done
assignee:
  - '@claude'
created_date: '2026-12-20 17:50'
labels:
  - personas
  - tests
  - dev-red
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_resize_sync_skips_work_when_compact_state_is_unchanged` fails on dev. It forbids every `#personas-*` query when the compact state is unchanged. Since the conversation navigation work of 2026-09-05, though, `_sync_responsive_workbench()` lays out the conversation action rows on every call, because their narrow heights follow the visible navigation buttons. The test is not laned in the UI PR gate, so no PR ran it, and it has failed since then.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on dev and still fails if the workbench reflow runs on an unchanged compact/narrow state.
- [x] #2 The test allows the action-row layout that `_sync_responsive_workbench()` runs on every call.
- [x] #3 No product code changes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the failure on dev alone and find the change that moved work above the early return.
2. Decide whether the per-call work is deliberate (callers) or a regression.
3. Narrow the test's guard to what the early return skips; negative control by removing the early return.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** 12836ce11c (2026-09-05, "add trusted character conversation navigation") added the conversation action-row layout to `_sync_responsive_workbench()`, after its `_workbench_compact`/`_workbench_narrow` early return. 07f5138ee5 the same evening ("revoke stale repairs and restore character navigation controls") moved that layout above the return. It also added the caller that re-lays the rows after showing or hiding "Back to Console". The per-call layout is deliberate: after showing or hiding "Back to Console", the conversation load calls `_sync_responsive_workbench()` with no resize, and at narrow widths the rows' heights follow the visible navigation buttons. The test (last changed 2026-07-19) still failed on any `#personas-*` query. It is not in `scripts/ui_pr_gate_census.txt`, so no PR ran it. It failed on dev d926f130a7 alone ("unchanged compact state should not query panes"). This branch sits on e01a0c4de7, which only adds #4303's Sync changes.

**Fix** (`Tests/UI/test_personas_workbench.py`, test only):
- The guard fails on the selectors the early return skips: `#personas-workbench`, the three panes and the two rail handles. It also fails on `_sync_personas_rails`.
- Both patches are scoped to the one call with `pytest.MonkeyPatch.context()`, so unmount teardown runs unpatched. The old comment about `AppFooterStatus` in teardown no longer applies.
- The test runs at 80 columns (compact) and 52 (compact and narrow), so both early-return states are checked.

**Verification.** The test passes on this branch, and its class `TestWorkbenchShell` gives 49 passed. With the early return removed from `personas_screen.py`, both cases fail ("unchanged compact state should not reflow #personas-workbench"), so it still guards the reflow.

**Review round 1** (Opus, on this commit's first draft, 2dc51dff1d, not pushed) found nothing Important. It confirmed the per-call layout is deliberate, the selector set is complete, and the negative control holds. The Minor and two Nits are fixed:
- the cause now cites 07f5138ee5, which moved the layout, where it had cited 12836ce11c;
- the test also runs at 52 columns, matching AC #1's compact/narrow wording;
- the base is named.
The third Nit (the selector set copies product ids) needs no change: the rail-sync tripwire backs it up.

**Review round 2** (Opus, on e1936d6dbc) found nothing Important or Minor. A probe confirmed the 52-column case is narrow and both cases take the early return. Two Nits are fixed: the class count now reads 49, and each case asserts its narrow class, so it cannot quietly turn into a second compact case.

The test stays unlaned: laning it would raise the UI census floor, and census PRs merge one at a time.
<!-- SECTION:NOTES:END -->
