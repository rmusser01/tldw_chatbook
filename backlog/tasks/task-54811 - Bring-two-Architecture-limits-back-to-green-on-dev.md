---
id: TASK-54811
title: Bring two Architecture limits back to green on dev
status: Done
assignee: []
created_date: '2026-12-28 16:50'
labels:
  - console
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two limits in `Tests/Architecture` fail on plain `dev` (`7384c676e6`). The light checks on pull requests into `dev` do not select them, so only full runs show it. A limit that is always red no longer stops the code it is there to stop.

- `test_app_string_lookup_census.py`, `Widgets`: 34 lookups of an app attribute by its name in a string, 33 allowed. The extra one came with 39fd8a00c4 (TASK-49220).
- `test_timer_path_static_update_inventory.py`: the approval card's warning line is written on a path that a timer can reach, and nobody recorded a review of it. It came with 3751118836.

The two failures in `test_code_identity_ratchet.py` on the same commit are repaired separately.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The `Widgets` app-lookup count is back at its limit of 33 without raising the limit
- [x] #2 The workspace tree still recovers the keyboard focus when it empties while the terminal window is in the background
- [x] #3 The approval card's warning update has a reviewed entry whose reason is true of the code
- [x] #4 Every test in `Tests/Architecture` passes, apart from the two in `test_code_identity_ratchet.py`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find the commit behind each new site and decide which side is wrong.
2. Read Textual's parked focus as an attribute instead of by name.
3. Record the reviewed reason for the approval card's warning update.
4. Run `Tests/Architecture` and the workspace tree's tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- `console_workspace_tree.py`: `_request_focus_recovery` reads `self.app._last_focused_on_app_blur` as an attribute. The pinned Textual (8.2.8) sets it in `App.__init__`, so the old `getattr` default could never apply. The limit stays at 33.
- `test_timer_path_static_update_inventory.py`: a reviewed entry for the approval card's warning line. `layout=False` would be wrong, because the line wraps and its height is auto. An unchanged Buddy poll stops at its gate key, or at `set_batch`'s unchanged-round return, before the write.
- PR 3981 carries both edits and PR 4534 the entry, with the same text. A trial merge with PR 4534 is clean; PR 3981 conflicts with `dev` in two other files.

Verified on 2026-12-28, rebased on `dev` fa318394fb:

- `Tests/Architecture`: 1,679 passed, 12 failed. Two are the identity-read tests repaired in TASK-51247. Ten are in `test_persistent_diagnostic_inventory.py`: one passed its 300 s time limit on a busy machine, and nine then met its half-filled cache. That file alone, with a 1,200 s limit: 80 passed.
- Workspace tree tests: 93 passed, including the case with the window in the background. Approval card tests: 52 passed. The other tests the light CI job selects: 58 passed.
- Real app on a scratch profile: a workspace search that empties the tree while the terminal is in the background read the parked search box, and typing went on there after the return.
<!-- SECTION:NOTES:END -->
