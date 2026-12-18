---
id: TASK-47740
title: local_tool_provider grew past its size ratchet on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-18 07:46'
updated_date: '2026-12-18 07:46'
labels:
  - ci
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - Tests/Architecture/test_module_size_ratchet.py
  - tldw_chatbook/Agents/local_tool_provider.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 4d8ced090e, `Tests/Architecture/test_module_size_ratchet.py::test_module_does_not_grow_past_its_budget[tldw_chatbook/Agents/local_tool_provider.py]` fails: the file has 5,673 lines and its row allows 5,658. PR #4271 (merge 4d8ced090e) added 15 lines to it (folder-approval and literal-match guidance for external searches). #4271 ran on the light tier, whose lanes skip this file, so its own CI never ran the ratchet.

The PR Fast Lane runs the ratchet on every full-tier PR (`.github/workflows/derived-artifacts.yml:489`). A light-tier PR that edits the ratchet file also runs it, as a changed test file. Both kinds fail on dev's red until the row moves:
- Roleplay frame B3 (#3981): its queue run 50247332643 on 1b1c9701b5 failed the PR Fast Lane on this test alone (1 failed, 5,386 passed), and B3 was disarmed at 07:45Z.
- #4274: its "Dev smoke and affected contracts" job failed on the same test.

This exists on dev since #4271. This change fixes it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The size ratchet passes on dev for `local_tool_provider.py`, with the row raised to the file's measured length and a dated comment naming the merge that grew it.
- [x] #2 No other Tests/Architecture or Tests/CI test is red on dev; any other red found is fixed here or recorded as someone else's.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the red on dev alone, and look for an open fix: none (the one open PR that changes this row, #3860, predates the growth).
2. Sweep Tests/Architecture and Tests/CI on dev for other reds.
3. Raise the row to the measured length, per the owner rule (expand the limit; never move code to fit), following the 2026-12-12 precedent on the same row.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The row goes from 5,658 to 5,673, the length measured on dev 4d8ced090e. The new comment follows the 2026-12-12 entry above it (also a light-tier merge, #4079). The ratchet's slack rule is met with no slack (row = lines).
- The sweep of Tests/Architecture, Tests/CI and `Tests/Performance/test_screen_preimport_payload_budget.py` on dev 4d8ced090e found this one failure (1 failed, 4,135 passed, 7 skipped).
- On this branch, `Tests/Architecture/test_module_size_ratchet.py` and `Tests/CI/test_ci_queue_pressure_contract.py`: 392 passed. Preflight is green.
- No code changes.
<!-- SECTION:NOTES:END -->
