---
id: TASK-46511
title: Library notes View imported notes click misses under CI load
status: Done
assignee: []
created_date: '2026-12-13 01:55'
labels:
  - flaky-test
  - library
  - ci
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_view_imported_reveals_destination.py::test_a_real_folder_import_then_view_reveals_its_first_imported_note` failed twice in a row in UI Fast Lane shard 17 on PR #4167, which changes only Watchlists code. Run 49018487769: attempt 1 (job 150776329984, 36 min shard) and attempt 2 (job 150791299820, 29 min) both failed with `AssertionError: the click on #note-import-view-notes hit nothing`. Attempt 3 passed. Another session could not reproduce it on Linux, on dev or on the PR head, with the machine idle or loaded.

The test's `_click_settled` helper waits for the button to sit in the same cells on two polls running, then calls `pilot.click`. Under CI load something still moves or covers the button between that check and the click, and the click lands elsewhere. A red here blocks unrelated PRs in the merge queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the missed click is identified from evidence (what is under the click point when it misses), not assumed
- [x] #2 The test no longer fails this way under CI-like load, and still fails when View imported notes does not reveal the first imported note
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace what replaces or covers `#note-import-view-notes` between the helper's settle check and the pilot's hit test.
2. Fix the cause in the import canvas, with a test that fails on dev's canvas.
3. Run a control proving the end-to-end test still fails when View reveals nothing.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed in pull request #4186 (merge f1f87a7a07, 2026-12-14). These notes and the Done status follow in a docs commit, because this task file reached `dev` with #4178 after #4186 was opened.

**Cause (AC #1).** The click point was never covered. The button under it was replaced by a new instance:
- After an import, Library refreshes re-sync the Notes import canvas with an unchanged snapshot. These come from notes-tree initial loads and slice pages, the trash load, and the entry-state reconcile.
- In the receipt phase, 7 of 8 syncs after the receipt carried an equal snapshot, and each recomposed the whole canvas. That put a new View button in the same cells. The importing and review phases did the same.
- `pilot._post_mouse_events` reads `widget_at` after a `pause()` and compares identity with the button it resolved. A refresh landing in that pause gives "hit nothing". A real user's click is lost the same way, because Textual 8.2.8 makes a Click only when `MouseUp` lands on the very widget `MouseDown` did (`App.on_event`).
- Evidence: the review queued one `_sync_library_canvas` just before `pilot.click`. Dev's canvas returned False; the fixed canvas returned True.
- The failure would not reproduce locally: 192 executions under `--dist each -n 8` all passed.

**Fix.** In `Widgets/Library/library_note_import_canvas.py`, `sync_state` returns early on an unchanged snapshot once past the select and destination phases. In review it still recomposes when `compact` changed, because `compact` shapes the review rows. The overflow hint now also refreshes on resize. Select and destination are unchanged, because the folder-selection focus landing depends on their recompose.

**Tests (AC #2).**
- `test_a_click_survives_an_unchanged_receipt_resync` drives `MouseDown`, an unchanged resync, then `MouseUp` through `App.on_event`. On dev's canvas it fails with "the click between MouseDown and MouseUp was lost".
- `test_a_compact_flip_re_renders_an_unchanged_review` pins the compact exception.
- Control for the second half of AC #2, run on `dev` at f1f87a7a07 on 2026-12-14 (macOS, serial):
  - with `_view_imported_notes` posting nothing, `test_a_real_folder_import_then_view_reveals_its_first_imported_note` fails with "the imported folder's first note was not revealed: expanded=[] focused=Button(id='note-import-view-notes' ...)";
  - restored, it passes.

**Follow-ups filed by #4186:**
- TASK-46514: a select-phase click can still be lost.
- TASK-46517: Cancel can be lost to each progress tick.
- TASK-46518: a receipt focus flake that predates this.

TASK-34000.30.19 (on #4181) files the same CI failure. It should be closed as a duplicate of this task once #4181 brings it to `dev`.
<!-- SECTION:NOTES:END -->
