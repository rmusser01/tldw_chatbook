---
id: TASK-47840
title: schedules_workbench grew past its size ratchet on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 16:16'
updated_date: '2026-12-19 16:16'
labels:
  - ci
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - Tests/Architecture/test_module_size_ratchet.py
  - tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 9913858eb3, `Tests/Architecture/test_module_size_ratchet.py::test_module_does_not_grow_past_its_budget[tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py]` fails: the file has 5,636 lines and its row allows 5,547. PR #4287 (TASK-47811, merge 9913858eb3) added 89 lines to it (118 added, 29 removed): `markup=False` on 53 `notify()` calls, the `_QueueTable` repaint subclass, and dialog text no longer escaped. #4287 ran on the light tier, whose lanes skip this file, so its own CI never ran the ratchet.

The PR Fast Lane runs the ratchet on every full-tier PR (`.github/workflows/derived-artifacts.yml`), so every such PR fails on this red until the row moves. Roleplay frame B3 (#3981) is one; it was disarmed at 16:15Z while second in the queue.

This exists on dev since #4287. This change fixes it. The gap that let it through (the light tier runs the ratchet only for a PR that edits the ratchet file) also exists on dev, and this change does not fix it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The size ratchet passes on dev for `schedules_workbench.py`, with the row raised to the file's measured length and a dated comment naming the merge that grew it.
- [x] #2 No other Tests/Architecture or Tests/CI test is red on dev; any other red found is fixed here or recorded as someone else's.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the red on dev alone, and look for an open fix: none (the open PRs that change this row, #4283 and #3968, set it for their own growth from older bases).
2. Sweep Tests/Architecture and Tests/CI on dev for other reds.
3. Raise the row to the measured length, per the owner rule (expand the limit; never move code to fit), following the TASK-41501 and TASK-47810 entries on the same row.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The row goes from 5,547 to 5,636, the length measured on dev 9913858eb3. The ratchet's slack rule is met with no slack (row = lines).
- The sweep of Tests/Architecture, Tests/CI and `Tests/Performance/test_screen_preimport_payload_budget.py` on dev 9913858eb3 found this one failure (1 failed, 4,138 passed, 7 skipped).
- No code changes.
<!-- SECTION:NOTES:END -->
