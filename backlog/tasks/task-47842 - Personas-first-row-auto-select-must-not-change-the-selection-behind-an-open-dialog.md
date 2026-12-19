---
id: TASK-47842
title: Personas first-row auto-select must not change the selection behind an open
  dialog
status: Done
created_date: 2026-12-19 19:02
labels:
- personas
- ui
- flaky
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Personas selects the first library row when it first paints (F-031), from the worker that loads the library after mount. A user who opens a dialog from Personas before that load finishes, such as Import's buddy review, has the selection changed behind it. The buddy review then refuses to prepare (Buddy or destination changed) or the created character's handoff sees a different selection. The same race failed the UI Fast Lane's shard 13 three times on PRs #4282 and #4283 (test_entry_opens_created_character_through_personas_console_action[True-False]: assert '1' == None), and reproduces whenever the load finishes after the dialog opens.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When a dialog or another screen is on top of Personas as its initial library load finishes, the first row is not auto-selected and the existing selection is kept
- [x] #2 With nothing on top, a fresh first paint still selects the first library row
- [x] #3 The buddy review opened from Characters prepares and creates normally when the initial load finishes while it is open
- [x] #4 A test fails without the change and passes with it, independent of timing
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold the first-paint auto-select until the buddy review is open (an asyncio.Event around it) and show the buddy test fails on dev.
2. Add a direct workbench test: a modal on top means no auto-select; popped, the same call selects the first row.
3. Skip the auto-select in `_auto_select_first_library_row` when Personas is not the top screen (`is_active`).
4. Raise the personas_screen size row by the guard's lines (the TASK-41630 rule).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `PersonasScreen._auto_select_first_library_row` returns early unless `self.is_active` (Personas is `app.screen`). `is_current` would not do: it is also true for a screen under a modal. The docstring lists the new skip beside the existing ones (restore, TTS suggestion, editor open).
- Root cause: `_load_after_mount` checks `self.app.screen is not self` only before `refresh_character_list()`. A dialog opened during the load (Import's buddy review) saw the selection move to character 1 behind it, so the review's destination check refused ("Buddy or destination changed"), or the handoff assert saw '1' instead of None.
- Tests: `test_entry_opens_created_character_through_personas_console_action` gains a `late_first_paint` case. It holds the auto-select on an Event until the review is open, releases it, waits for it to finish, asserts the selection is untouched, then creates the character as the other cases do. `test_first_paint_auto_select_leaves_a_dialog_on_top_alone` calls the auto-select with a ModalScreen on top (no selection), pops it, and calls it again (first row selected). Both failed on dev 347ab20d08 (`assert '1' is None`) and pass with the guard. The two F-031 first-paint tests still pass.
- Size ratchet: personas_screen 17,102 -> 17,106 (+4, measured), under the TASK-41630 owner waiver.
- Pre-import ratchet: 427,830 -> 427,833, re-pinned per the owner's 2026-11-05 decision. Paired arms: dev 347ab20d08 427,829 -> head 427,833 (+4, all `ccp`). The verify's other red, `test_resize_sync_skips_work_when_compact_state_is_unchanged`, also fails on dev (3 of 3). It is unlaned and already tracked as TASK-41985, TASK-42349 and TASK-47531.
- Trade-off (review r1, Minor): a skipped auto-select is not retried when the dialog closes. Personas then shows the no-selection guidance, as it already does after the restore, TTS-suggestion and editor skips.
- The held case runs the real auto-select from its own task once the review is open, so the initial-load worker still finishes. It awaits the run with `asyncio.wait_for(..., 10)` (review r1 Nit: the earlier 2 s poll was tight under load) and cancels the task in `finally` if the test fails first.
- Interaction with #4290 (TASK-47814, another session): it makes this test wait for the `personas_initial_load` worker and asserts that a finished load left a row selected. The held case breaks that premise by design: applied on #4290's head, it fails that assert. There is no textual conflict, so the PR that merges second must skip #4290's wait for `late_first_paint`.
- No User Guide change: the auto-select is not documented there, and nothing changes with nothing on top.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Personas no longer auto-selects its first library row behind a dialog or screen opened before its initial load finished, which broke Import's buddy review and failed UI shard 13 on #4282 and #4283. A held-auto-select regression case and a direct modal test cover it.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
