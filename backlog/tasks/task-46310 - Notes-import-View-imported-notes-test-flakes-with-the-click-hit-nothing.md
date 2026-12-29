---
id: TASK-46310
title: "Notes import View imported notes test flakes with the click hit nothing"
status: Done
assignee: [claude]
created_date: '2026-12-12 10:16'
updated_date: '2026-12-28 20:30'
labels:
  - library
  - ui
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_view_imported_reveals_destination.py::test_a_real_folder_import_then_view_reveals_its_first_imported_note` failed in UI Fast Lane shard 17 on three unrelated PRs on 2026-12-12:
- run 48928648463 (PR #4143);
- run 48924868092, attempt 1 (PR #4136);
- run 48927780415 (PR #4142).

Each time it failed at line 543, `await _click_settled(host, pilot, "#note-import-view-notes")`, with `the click on #note-import-view-notes hit nothing` (line 148).

On origin/dev 87e7233194, `_click_settled` (around line 125-148) waits until the button is enabled, inside the Library's region, the widget under its offset, and in the same place on two polls. It then calls `pilot.click(selector)`, which still found nothing at that point. So the receipt view moved or was replaced between the last poll and the click. A red required shard blocks the merge, so each occurrence costs a re-run.

Source: CI failures seen during the 2026-12-12 PR reviews (PRs #4136, #4142, #4143).

**2026-12-28.** PR #4186 (TASK-46511) fixed the View button. The same test then failed one click earlier, on `#library-notes-add-from-files` (UI Fast Lane run 52271750512, job 161664191850, PR #4553, which changes only Console code). In the same run `test_library_notes_import_escape_keeps_running.py::test_a_check_started_with_focus_outside_the_import_says_esc_cancel` failed with "timed out waiting for the selection to settle" (job 161664191839). This task covers the first; the notes record the cause of the second.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 What moves or replaces the View button, and the Add from files button, between the settle check and the click is identified and recorded
- [x] #2 The test waits on that condition, or the product stops the late change, so the click lands
- [x] #3 A test that forces the order that failed is red with the old click helper and green with the new one (was: repeated passes in a loaded run; a forced order proves the cause, repeated passes only its absence)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace what still repaints Notes after the list is open.
2. Land that repaint inside Pilot's pause, and show the CI message with the old helper.
3. Make the click helper wait for it.
4. Find the cause of the settle timeout of the same run.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The View button** was replaced by the import page's own repaint: Library refreshes synced it with an unchanged snapshot, and it rebuilt every time. PR #4186 (TASK-46511) stopped that in the app.

**The Add from files button: a fault in the test helper.** Entering Notes also starts the Recently deleted read, and the list repaints when it lands. `_click_settled` accepted a button that kept its cells on two polls, so it clicked with that read still open. When the read landed in the pause between Pilot's lookup and its MouseDown, the toolbar was rebuilt and `pilot.click` returned False. In the forced run the page opened all the same: the replacement button got the press, so only the test noticed. The CI log does not say which read landed; a tree page repaints the list the same way.

`_click_settled` now also waits until `_unsettled` (already used by the folder picker tests) reports nothing pending. `_unsettled` also covers the work pane, both import pages and a due layout. A test that holds a worker open itself names its group in `held`.

`test_a_click_waits_for_the_reads_that_repaint_the_list` forces the order. With the old helper it fails with "the click on #library-notes-add-from-files hit nothing"; with the new one it passes.

**The settle timeout: an app bug, already fixed in PR #4540 (TASK-49587).** `_sync_library_canvas` queues its follow-up on the work pane. When the pane already shows Import once, its `sync_state` passes the new state to the import page and repaints nothing itself, so the follow-up waits for a repaint that never comes. A longer timeout would not help. Landing the Recently deleted read after the page is open fails the unchanged CI test on dev 097186b3c3 with CI's message, and passes on PR #4540's head ce44e84f70. Undoing only its line `follow_up_canvas = repainting_notes_canvas(note_work, canvas)` brings the timeout back and fails 5 of the 13 tests of that file in that PR, so the fix has its check there. Nothing is duplicated here; until that PR lands, the timeout can still happen. The Add from files page has the same shape (by reading, not reproduced), and PR #4523 (TASK-50217) covers it.

Runs (one-minute load 38-39 at start): the whole reveal file passed 17 of 17 twice, and once 16 of 17. That failure is the landing-window test of TASK-34000.30.19; the same test also failed 1 of 10 runs on unchanged dev. The folder picker file passed 3 of 3 twice.

TASK-34000.30.19 stays open: this covers the click half of its AC#4, not the landing window or the 20 runs.

Changed: `Tests/UI/test_library_notes_folder_picker_lists_every_folder.py`, `Tests/UI/test_library_notes_view_imported_reveals_destination.py`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
