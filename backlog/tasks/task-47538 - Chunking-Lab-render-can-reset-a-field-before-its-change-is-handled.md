---
id: TASK-47538
title: Chunking Lab render can reset a field before its change is handled
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 14:10'
updated_date: '2026-12-25 19:30'
labels:
  - bug
  - chunking
  - ui
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47537 (2026-12-17, by reading the code; not reproduced). The Lab's render resets the configure fields (`Input`s and the method `Select`) to the draft whenever no edit is queued. A field change that has been posted but not yet handled is not queued, so a render in that window shows the old value again. The posted change still carries the new value, so on its own nothing is lost. But a keystroke typed before the next render builds on the reset text: type "a" then "b", and if a render lands between them the field ends as "b", not "ab".

TASK-47537 closed the same window for the JSON editor with a revision count. The fields need an equivalent, or a reason they don't.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A keystroke in a Lab configure field is never lost to a render that runs before the previous keystroke's change is handled, or the window is shown to be unreachable.
- [x] #2 A test that holds a field's change in the queue across a render pins the outcome.
- [x] #3 A render while the method list is open keeps the row the user has moved to, so Enter still picks it (found and added 2026-12-25).
- [x] #4 A render that is meant to change the fields still does: Undo, a restore and its undo, also when a status render overtakes the edit's own (added 2026-12-25).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first: hold a field's change message, run a render, check that the text stays and that the next key adds to it. All eight inputs and the method picker, plus a restore and its undo. See them fail on dev.
2. Extend TASK-47537's revision count to every configure field and let the render's guard compare all of them.
3. Break the fix in several ways and check that a test goes red each time.
4. Lane the tests; update `rag.md`, this task and TASK-47541's wording.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A render now leaves every configure field alone until the screen has handled that field's latest change. TASK-47537's revision count does this for all of them: `RevisionCounter` (`sample_region.py`) numbers each accepted change of the eight inputs, the method picker and both text editors, `EditorRegion.Edited` carries the widget's id and that number, and the render's guard compares every field's count with the last one the screen handled.

- **The number travels on the message.** An `Input.Changed` holds the value it was posted with. Reading the count when the message is handled, as the JSON editor did, could already include the next key: the guard would open and a render would write "1" over "12".
- **The open method list (AC #3).** `present()` rebuilt the picker's options on every render, which clears the open list's highlighted row, so Enter then chose nothing or the first row. It now rebuilds them only when they change.
- **An overtaken final render (AC #4).** The coordinator reports each new session within 0.05 s, so a status render follows every edit. If that one was ready first, it skipped the fields because the edit was still running, and the edit's own render then skipped them because it was no longer the newest. After an Undo the field showed the undone value until the next status render (normally the one after the save), and a key typed in between would build on it. TASK-36695 had added that newest-render check so that an old render could not overwrite an unhandled key; the counts do that now, so the check is gone.

The lost input was not rare. Measured in the running app (scratch profile, loaded Mac, dev and fixed side by side, 36 characters per round):

| | dev | fixed |
|---|---|---|
| Description, 45 ms per key | 0 of 14 rounds intact | 14 of 14 |
| Description, 120 ms per key | 2 of 5 | 5 of 5 |
| Method chosen while a save repaints | 0 of 15 | 43 of 48 |

A trace of 24 of those picker rounds explains the misses it saw (2): the arrow key came 4 ms after the list opened, before Textual had moved the focus to it, and no render was involved. With the key sent once the list was visible it was 12 of 12.

The table was measured before the overtaken-render change. Repeated on the final code: 10 of 10 rounds typed key by key, 12 of 12 with all 36 characters sent at once, 24 of 24 method choices, 15 of 15 Undos.

Tests (`Tests/UI/test_chunking_lab_edit_publication.py`, laned as three nodes, floor 3473 + 3):
- They hold the field's change message, render, and check the text, the next key, the open list's row, Undo, a restore and its undo. All three fail on dev's product code and pass on the fix.
- `test_undo_publishes_after_competing_status_preparation` now also undoes a field edit. It fails on dev in both render orders.
- Each of these breaks turns at least one red: the count read when the message is handled, a guard that never reopens, the picker left out of the guard, options rebuilt on every render, the newest-render check put back, and the inputs left out of the guard (`test_final_sample_echo_preserves_queued_configuration_keys`, `'z' == 'yz'`).

CI's own failure (`test_typing_during_delayed_edit_and_completion_preserves_inputs`, #4461's lane 9, `'' == '3'`): with every control edit delayed by 0.3 s it fails on dev at that line, and passes on the fix with 0.3 s, 1.0 s and no delay. That test also needed one wait. `drain_edits` returns while a change is still on its way, so the delayed run ended without its second edit. That gap is TASK-47541's (its text now says it covers Run, Save and export too) and is not fixed here.

Not changed: if the picker's own mount-time change were delayed past the load, it would overwrite a recovered method with "words". Seen only with an artificial 0.3 s delay, on dev as well; without it the change arrived during the load in all six visits.
<!-- SECTION:NOTES:END -->
