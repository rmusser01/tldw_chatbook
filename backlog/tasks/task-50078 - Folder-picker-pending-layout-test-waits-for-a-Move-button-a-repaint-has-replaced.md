---
id: TASK-50078
title: Folder picker pending-layout test waits for a Move button a repaint has replaced
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 16:55'
updated_date: '2026-12-26 17:10'
labels:
  - tests
  - flaky
  - library
  - notes
dependencies: []
priority: medium
references:
  - Tests/UI/test_library_notes_folder_picker_lists_every_folder.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_move_note_picker_offers_nested_folders_on_a_fresh_visit_and_narrows_by_typing[pending-layout]` fails now and then in the UI Fast Lane on PRs that do not touch Library code (job 160813544289, PR #4416): "timed out waiting for #library-notes-placement-move painted, enabled and settled (found 1, pending: [])".

The test took the Move button, offset it, then waited for that same object. Opening the note queues several Notes list repaints, and a repaint that runs after the button is taken replaces it, so the wait could never succeed. An intermittent red like this costs a rerun and a diagnosis on unrelated PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Notes list repaint forced before the test takes the Move button does not fail the test
- [x] #2 A Notes list repaint forced after the button is offset does not fail the test
- [x] #3 The test still proves that the click lands on the Move button at its place after a pending layout frame, with no assertion removed, no sleep added and no limit raised
- [x] #4 The whole test file passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Log what repaints the Notes list around the wait, and force one repaint in each window to reproduce the CI error.
2. Offset the button inside `_open_picker`'s wait, which already waits for `_unsettled` to be empty and looks the button up again on every pass; offset a replacement the same way.
3. Re-run both forced repaints, the whole file, preflight and the ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_open_picker` now takes `expected_x`, a function it calls for the button it is about to click, instead of a button chosen before the wait. The pending-layout case uses it to offset the button and return the place it must reach. If a repaint replaces the button, the next pass offsets the new one, so a repaint while the wait runs cannot strand it.

Waiting for a settled list before taking the button would only have narrowed the race. The canvas also repaints from layout (`on_resize`, `apply_pane_width`), which no worker or flag announces in advance.

**Evidence** (local, dev 183d6a5712, scratch profile, one pytest process; the probes were throwaway plugins and are not in the repo):

| Check | Before | After |
|---|---|---|
| Repaint forced before the button is taken | the CI error | passes |
| Repaint forced after the offset | the CI error | passes |
| Whole file | not run | 3 passed |

- With the repaint after the offset, two buttons were armed and the first was detached, so the replacement path did run.
- With the wait changed to click as soon as the button is armed, at its old cells, the case fails. It still catches a click made before the layout frame.

Not covered, as before and for every `_open_picker` caller: a repaint in the short gap between the last settled pass and Pilot's mouse events. Two settled passes in a row come first, so it needs a repaint nothing announced.

No assertion was removed, no sleep added and no limit raised. Only the test file changed.
<!-- SECTION:NOTES:END -->
