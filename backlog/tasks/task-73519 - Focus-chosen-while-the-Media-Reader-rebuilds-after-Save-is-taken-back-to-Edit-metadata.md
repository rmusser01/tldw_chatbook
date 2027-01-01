---
id: TASK-73519
title: >-
  Focus chosen while the Media Reader rebuilds after Save is taken back to Edit
  metadata
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 20:05'
labels:
  - library
  - media
  - focus
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After Save in the Library's Edit metadata form, the Reader rebuilds and then puts focus on "Edit metadata". It did so even if the user had already clicked something else while the rebuild ran, so their next keys went to the wrong control.

The same race makes `Tests/UI/test_library_media_actions_target_opened_item.py::test_preserved_row_focus_on_browse_resync_keeps_opened_item_selected` fail at random in CI (jobs 162442804677, 163298846490 and 163477151378, 2026-12-29 and 2026-12-30). Each failure blocks an unrelated PR until its job is rerun.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A control the user focuses while the Reader rebuilds after a Save keeps focus. Not covered: a control chosen between pressing Next and the arrival of that page (see the notes)
- [x] #2 With no such move, opening, cancelling, saving and Escape still land focus on the form's first field or its opener
- [x] #3 The random CI failure is reproduced on purpose by delaying the rebuild's landing, and passes with the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Delay the save's rebuild between mounting its children and landing focus, and show the named test and a real click both lose focus.
2. Let the landing, and the restores queued beside it, give way to a control that took focus after they were asked for.
3. Run the form-focus tests and the named test's whole file.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
ADR required: no. The existing rule (focus held on a live control stays there) now also covers the form landing.

**Cause.** A Save queues several rebuilds: the Reader, the list, and the list again when the type facets reload. Each carried "put focus on Edit metadata", and two routes used it whatever held focus by then:

- The form landing (`_land_library_media_form_focus`) never looked at the current focus.
- A restore queued before the move still named "Edit metadata". When a further list rebuild removed the row the user had chosen, Textual parked focus on the filter box, and that restore moved it on to "Edit metadata" instead of back to the row.

**Fix.**

- The landing remembers what held focus when it was asked for (`asked_from`) and does nothing if another control holds focus now.
- `_restore_library_media_focus` prefers the control that focus was parked off to the older identity it was queued with, and finds a row by its record because the saved item can move in the list.
- While the Reader's own rebuild is still under way and nobody moved focus, a list restore stands down (found in review). It used to put focus on the first Items row, and so the opener was lost with no user move at all.
- The default restore leaves a pane grip the user clicked alone (it took every grip for a parked one).
- A second capture after the user moved names their control and drops the target.
- The random test now waits for the Save's last rebuild. Saved title and rows show earlier than that, and a later rebuild replaces the row object it compares.

**Evidence** (2026-12-30, on `origin/dev` 2ad033666d).

- With both rebuilds held, the named test failed on unchanged code with the CI message. It passed 6 of 6 with a 0.6 s delay after the fix.
- With only the landing fixed, 5 of 15 forced runs still failed through the second route.
- `test_a_move_during_the_saves_own_rebuild_keeps_focus` covers a click on the search box, a click on a pane grip and a move to a list row. Switching off the landing check fails the search box and row cases; switching off the restore change fails the row case.
- Real app in a throwaway profile, with the rebuilds held for 4 s: a click on the search box after Save kept focus and the typed letters landed there. With the check switched off, "Edit metadata" took focus and the letters were lost.

- `test_a_list_restore_waits_for_the_readers_rebuild` runs a list restore between the form's removal and the opener's mount. Both cases ended on the first Items row before that change.

**Added in the review of the batch** (2026-12-31). Two choices still lost focus to the landing: a control without an id, taken while nothing held focus, and a click on the very pane grip that focus was already parked on. `asked_from` is now the control itself if it has no id, and nothing if focus was only parked when the landing was asked for. The cases `parked-grip` and `no-id` of `test_a_move_during_the_saves_own_rebuild_keeps_focus` cover them.

**Not covered.** A control chosen between pressing Next and the page's arrival can still lose focus, because the pager takes focus then, as before.

**Files.** In `tldw_chatbook/UI/Library_Modules/`: `library_media_controller.py`, `library_media_state.py`, `library_media_focus_preservation.py` and `canvas_sync.py`. New tests in `Tests/UI/test_library_media_editor_dirty_escape.py`, the changed wait in `Tests/UI/test_library_media_actions_target_opened_item.py`, and stand-ins in `Tests/UI/test_library_media_reader_flow.py` and `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`.
<!-- SECTION:NOTES:END -->
