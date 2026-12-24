---
id: TASK-48461
title: A file picker still mounting when the app exits raises NoMatches
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-23 21:45'
updated_date: '2026-12-24 17:05'
labels:
  - ui
  - file-picker
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 4366 stopped a file picker from raising `NoMatches` when it is dismissed while it mounts. The same error is left in one more case: the app starts to exit while a picker is mounting. Textual then creates no children for it but still runs its mount handlers, which look those children up. All six pickers raise.

This task first covered the dismissal too. PR 4366 landed that part on its own, so only the rest is done here.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An app exit that starts while any file picker mounts raises nothing
- [x] #2 A deterministic test covers all six pickers and fails without the fix
- [x] #3 The dismissal test from PR 4366 covers `FileSave` as well
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a test that sets `App._exit` as each picker first composes; confirm it fails on dev.
2. Add that flag to the guard in `FileSystemPickerScreen.on_event`.
3. Record the change in the vendored package's notes; run the picker tests and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`FileSystemPickerScreen.on_event` now also drops `Mount` once the app is exiting. It checks the same three flags as `PruneSafeSelect`: `_pruning`, `_closing` and `App._exit`. Nothing resets `_exit`, so a picker still in use never loses its `Mount`.

- Tests (`Tests/Widgets/test_prune_safe_select.py`): the new exit test failed for all six pickers on dev a594361877, each on the listing lookup. `FileSave` joins the dismissal test.
- `Tests/App/test_construct_runtime_imports.py`: one comment named the wrong module as holder of the known schemas.
- Docs: section 10 of the vendored package's `ENHANCEMENTS.md`, and two lines in `backlog/docs/lessons-textual.md`. The one on awaiting `remove()` comes from an earlier version of this branch: its own dismissal test checked `is_attached` after one `pilot.pause()` and failed 3 of 3 runs at a load average of 70 until it awaited the removal.
<!-- SECTION:NOTES:END -->
