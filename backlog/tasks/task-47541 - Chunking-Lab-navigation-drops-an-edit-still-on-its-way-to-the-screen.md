---
id: TASK-47541
title: Chunking Lab navigation drops an edit still on its way to the screen
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 15:20'
updated_date: '2026-12-27 18:10'
labels:
  - bug
  - chunking
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the review of #4258 (TASK-47537, 2026-12-17, at e707848e96). `confirm_navigation` sets `_leaving = True` before it drains, and `queue_edit` drops any edit that reaches the screen while `confirm_navigation` runs (`_leaving` is reset in its `finally`). An edit the user made just before leaving, whose Changed or Edited message is still bubbling through the region's ancestors to the screen, is therefore missing from the saved recovery draft. A deterministic probe (hold the EditorRegion, `load_text('{"broken":')`, `drain_edits()`, then `confirm_navigation()`, releasing the region during `coordinator.cancel`) left the in-memory session with the old recipe right after `confirm_navigation`: the same assertion as #4258's lane failure. By reading `queue_edit`, this applies to every Lab field and the sample editor (only the JSON editor was probed); the review could not force it in that CI test's own flow, where `pilot.pause()` waited for the edit every time.

The text editors and, since TASK-47538, the Input and Select fields carry revision counts (`RevisionCounter`), so a bounded wait for unhandled changes is possible for all of them.

The same gap sits in `drain_edits` itself, which Run, Save, export and navigation all await before taking a snapshot: it returns while a change is still on its way (TASK-47538, 2026-12-25; a run with every control edit delayed by 0.3 s drained without the second one).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An edit made in any Lab field just before navigating away is in the saved recovery draft, or navigation waits (bounded) until it is.
- [x] #2 A test that holds the edit in flight across confirm_navigation pins it, red on the current code.
- [x] #3 Run, Pin, Save and the Files / Recovery actions wait for such an edit too, with the same limit. If it does not arrive, they do nothing and the message line says why, except Export recovery, which goes on and says what the file lacks (added 2026-12-25, changed 2026-12-27).
- [x] #4 Leaving never hangs: an edit that does not arrive refuses the leave, with the reason, and a later leave goes without it, at once (added 2026-12-25).
- [x] #5 After a refused leave the fields can be used again, and an edit made during that leave is in the draft (added 2026-12-25).
- [x] #6 The message line shows that the Lab waits, names the fields, and stops asking for an edit once it has arrived (added 2026-12-27).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first: hold a field's change message, leave, and read the saved draft from disk. The same for Run. See them fail.
2. Let the drain wait, with a limit, on the comparison the render's guard already makes.
3. At the limit: do nothing and say why. Refuse one leave, let the next one go.
4. Break the fix in several ways and check that a test goes red each time. Compare the old and the new code in the running app.
5. Lane the tests; update `rag.md`, the User Guide and this task.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Run, Pin, Save, the Files / Recovery actions and leaving now wait until the Lab has handled every accepted change before they use the draft. `_unhandled_changes()` holds the comparison that TASK-47537 and TASK-47538 built into the render's guard; the guard and `drain_edits()` share it.

- **The limit** is 300 turns of 10 ms, about 3 s (5 to 6 s on a Mac at load 100). A change normally needs a few milliseconds. It counts turns, not time, so a stalled message loop cannot use it up.
- **When it runs out**, an action does nothing and the message line says "Your last change (Name) has not reached the draft yet, so nothing was done. Try again. If this repeats, edit that field once more." Leaving or quitting is refused ("... so the Lab stays open. Edit that field once more to keep it, or leave again to go without it.") and a later leave goes at once, without the changes the user was told about and no others. Going the first time would lose text without a word; refusing every time would trap the user.
- **A leave that was queued during the wait** (a second Escape or F-key) runs right after the refusal, before anyone could read it. A leave within a second of a refusal is therefore refused too.
- **An edit that arrives while the Lab is being left is applied.** `queue_edit` dropped it although it was recorded as handled, so after a refused leave the field and the draft disagreed and the next render wiped the field.
- **A refused leave unlocks the fields.** A render during the leave disables them, and until now they stayed disabled until the next render.
- **After a refused leave the field has the keyboard again**, without its text selected. Locking the fields took the focus away, so the next letters ran the shortcuts `r`, `p` and `s`. After typing in a field, these now do nothing while the fields are locked. A refused Run unlocks the fields itself. A field that was hidden meanwhile does not get the keyboard back.
- **The message line follows the change.** After 0.3 s it says that the Lab waits. Once the change has arrived, the next render brings back the message that the notice replaced, or takes the refusal back, and leaving works at once.
- **Export recovery goes on without a stuck change** and names it. When saving fails too, a second leave cannot work, so this is the way out.
- **Only one Lab dialog opens at a time.** Pressing Save twice during the wait opened two. If the second one was a different one, the message line says that it did not open. The reason of a failed save now also goes to the message line, so an open dialog cannot hide it.
- `_settle_edits()` is the former drain loop. It is for places that must not wait for a change or fail over one: the step after an action's own edit, Cancel, Retry and unmounting.

Measured in the running app on 2026-12-26, this branch against its base f8b53c2101 (PR 4475), in scratch profiles. The last character was sent together with the click or key:

| | before | now |
|---|---|---|
| Type a maximum size and click Run B: Run captured the size | 0 of 3 | 3 of 3 |
| Type a name and press Ctrl+Q: the saved draft has the name | 0 of 3 | 3 of 3 |

With the field's changes blocked in the running app, Run explained itself after 3 s. F3 or Ctrl+Q pressed twice kept the Lab open with the reason on screen; a press 3 s later left in under a second. Without the one-second rule the queued second F3 left before the reason could be read. Both messages can be read in full at 160 and at 80 columns.

Checked again in the running app on 2026-12-27, with the review's fixes: "a" typed, then "stuck" held back, then Ctrl+Q. The Lab said that it was waiting, then refused and named the field. "rps" typed next went into the field and started no shortcut, the message changed once the edits had arrived, and the next Ctrl+Q saved "astuckrps".

The Save dialog's own fields needed no change: a template name typed and saved at once was complete in 5 of 5 tries.

Modified: `chunking_lab_screen.py`, four Lab test files, `rag.md`, the User Guide's `library.md`, `Docs/Chunking_Lab.md`, two lessons files, and the UI gate census with its minimum.
<!-- SECTION:NOTES:END -->
