---
id: TASK-47847
title: Library dead-focus test loses its precondition to a late list-entry focus
status: Done
created_date: 2026-12-19 21:10
labels:
- library
- tests
- flaky
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Library dead-focus test (TASK-34000.26) stages a focus that has gone dead: it writes focus onto the Notes filter while the filter is being removed. On PR #4261's UI Fast Lane shard 4 (2026-12-19, a PR that does not touch Library) the test failed its own precondition: focus was on note 1, not on the removed filter. Opening Notes holds entry focus for two seconds. A retry tick or a late recompose inside that window puts focus back on the first row. The staged write does not end the window, so on a slow runner the late landing replaces the staged dead focus. Both the 80x24 test and its 120x36 copy stage a dead focus this way, and a third test in the 120x36 file stages a different focus by hand the same way. Each such red costs a merge-queue retry.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The tests that stage a focus by hand right after opening Notes (both dead-focus tests and the rows-being-replaced test) do so only after Notes has armed and then released entry focus, so a late landing cannot replace it
- [x] #2 A late entry-focus tick fired after the staged dead focus fails the 80x24 test without the change and passes with it, whatever the timing
- [x] #3 No product code changes; the other arms in both files still pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Probe on dev 64e6b4b137: log the entry-focus state after `_open_notes` and fire one entry-focus tick after the staged dead focus, to confirm the cause.
2. Add a shared helper next to `_open_notes` that opens Notes and waits for the entry-focus window to end, and use it in the tests that stage a focus by hand.
3. Fire one entry-focus tick in the 80x24 test after the staged dead focus, so the test fails without the wait.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** PR #4261's shard 4 failure: `assert Button(id='library-notes-tree-note-1') is LibraryRailSearchInput(id='library-notes-filter')`, "precondition: the corpse state the review observed".

- `_open_notes` returns as soon as the note rows exist.
- Entry focus is still held then. The probe logged `pending=True`, with focus already on note 1 locally. `LIBRARY_LIST_ENTRY_FOCUS_ARMED_SECONDS` is 2.0.
- Inside the window, `_focus_library_list_entry_if_current` (the retry tick, and what a recompose calls while the window is open) moves focus back onto note 1.
- The staged write does not end the window. Its focus event arrives about 5 ms after the write. `on_descendant_focus` then excuses it as the Notes canvas sync's own restore (`_library_entry_restore_landing`), so the window stays open.
- On a fast machine nothing fires in that gap; CI's slow runner hit it.

**Change.** Tests only:

- `Tests/UI/library_quit_guard_support.py`: new `_open_notes_settled`.
  - It records `_library_list_entry_focus_generation`, opens Notes, then waits until the generation has risen by two (one arm and its disarm) and `_library_pending_list_entry_focus` is False.
  - Polling `not pending` alone could pass before the arm runs, because the rows can reach the DOM before the arm's `await self.recompose()` returns (at 80x24 two rows were mounted when the arm ran).
  - A disarm with nothing armed (`on_screen_suspend`, `on_unmount`, Media route changes) also raises the generation; none runs on the hub-to-Notes path, and each run logged exactly one arm per press.
  - Other Library tests already wait on the pending flag, for example `test_library_canvas_sync_defects.py` and `test_library_notes_move_never_false_conflicts.py`.
- Three tests now use it:
  - both dead-focus tests (80x24 and 120x36);
  - `test_rows_all_being_replaced_wait_for_the_replacement_rows_not_the_filter`. Its `screen.set_focus(elsewhere)` has the same race: if a pending tick fires first, focus goes to note 1 and the later focus event is dropped as stale.
- The 80x24 test then fires one `_focus_library_list_entry_if_current` call after the staged dead focus.
  - Without the wait it fails every time with CI's exact assertion.
  - With the wait the call does nothing: it checks the pending flag first.
- The support module's docstring now names its Library focus users.

**Trade-off.** Each of the three tests now waits out the 2 s window, about 1.7 to 1.9 s after the rows appear.

**Observed, out of scope.** The one-time `_library_entry_restore_landing` marker is not cleared when its own focus event arrives stale. Inside the window, a later programmatic focus onto the same widget is therefore excused from disarming. User keys and clicks still disarm first (`on_key`, `get_focusable_widget_at`).

**Checked on branch `arch/bl-library-dead-focus-precondition`, from dev 64e6b4b137, 2026-12-19.**

- Both focus files plus `test_library_quit_guard.py`: 12 passed, twice.
- With the wait removed from the 80x24 test: it fails with CI's assertion (note 1 instead of the filter).
- verify_pr: preflight, ruff F, Tests/CI (2510 passed), the changed tests and the perf ratchets all green.
- An Opus review traced the excused focus event and found the "armed yet?" gap and the third test; its findings are addressed here: four fixed and one recorded as out of scope.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Library tests that stage a focus by hand right after opening Notes now wait for Notes to arm and release entry focus first, so a late first-row focus can no longer replace the staged focus on a slow runner. The 80x24 dead-focus test also fires one late entry-focus tick, so it fails every time without the wait. No product code changes.
<!-- SECTION:FINAL_SUMMARY:END -->
