---
id: TASK-49587
title: A click or key during a Notes repaint loses focus to the older restore
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 20:30'
updated_date: '2026-12-27 17:30'
labels:
  - library
  - notes
  - focus
dependencies: []
references:
  - tldw_chatbook/UI/Library_Modules/canvas_sync.py
  - tldw_chatbook/Widgets/Library/library_canvas_sync.py
  - tldw_chatbook/UI/Navigation/base_app_screen.py
  - Tests/UI/test_library_notes_move_never_false_conflicts.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the Library's Notes list or note pane repaints, the app puts keyboard focus back on the control that had it when the repaint was asked for. If the user clicks another control, or presses Tab, Shift+Tab, / or F6, before the repaint is done, that older restore undoes the move and the next keys go to the wrong control.

It happens in normal use. With nothing slowed down, Tab from the Notes list's New button jumped back to New in 15 of 112 tries, and a click into the Library's search box was undone in 22 of 56. The same thing failed the CI of PR 4461 (run 51860832151) in `test_a_genuine_conflict_offers_a_working_refresh`: a repaint already on its way took focus from the Refresh button the test had just focused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a click, Tab, Shift+Tab, / or F6 that comes once a Notes repaint has been asked for and before its focus restore, focus stays where the user moved it. A click that the guard of TASK-14903 drops never reaches the screen and does not count
- [x] #2 A key pressed while a repaint is on its way acts when the repaint is done, on the control that gets focus back, not on the neighbour that Textual, or "Load more", parks focus on. Keys act in the order they were pressed, each once the one before it has taken effect, and a click in the meantime wins. Only Ctrl+Q acts at once. Not covered: two moments without a repaint, right after `n` and right after Undo (see the known limits)
- [x] #3 A repaint in which nobody moves focus puts it back on the control that had it, and the neighbour Textual picks when the focused control is removed, hidden or disabled does not count as the user's move
- [x] #4 With a late repaint forced just before it sets focus, `test_a_genuine_conflict_offers_a_working_refresh` passes; on the code before the fix it fails that way
- [x] #5 The list keeps the scroll position it had when the repaint was first asked for, also when more are asked for before it runs. Only if the user moved focus since does it scroll, as far as needed to show the control that ends up with it
- [x] #6 A test with real keys and clicks covers #1 to #3 and #5 and is red on the code before the fix
- [x] #7 Leaving Create or Add from files while the Notes list is still loading ends on the first note row, or on New if the rows come too late. It ends on a rail button or in the filter only if the user clicked or tabbed there, or pressed a key after leaving. A test pins it and is red on the code before the fix
- [x] #8 A reload of the Notes list that changes nothing on the open Add from files page leaves that page, its buttons and its focus alone. A test pins it and is red on the code before the fix
- [x] #9 A key that waited does not do what nobody asked for: nothing typed at the list while a note opens (Enter, `n`, `/` and text) ends up in that note, a second Enter on Delete does not press Undo, and a second r, or an Enter after x, does not restore a note of the Trash. If focus has moved by the time a key acts, Enter, Space, r and x do nothing to the control that has it then: a second Enter on "Load more" neither closes a pane nor opens a note. (A key typed in a text field that did not have to wait is the exception: Tab and a quick Enter there belong together.) Escape still goes back, and other rows of the Trash can still be restored. Tests with real keys pin it
- [x] #10 Letters typed into the filter during a repaint end up in it, at the cursor and in order. A test pins it and is red on the code before the fix
- [x] #11 After an error in a handler that the app survives, the next key in the Library acts. A test pins it
- [x] #12 A click drops a key that was handed out but has not acted, unless it was pressed in a text field, and what is typed after the click does not wait for it. A test pins it
- [x] #13 #1 to #3 hold on the Import once page as well. There, one more Enter after a choice in the review, after Next page has brought the last page, or after "Obsidian vault" has had the files checked again, does not start the import, and an Enter right behind the one on Import selected items does not cancel it. Tests with real keys pin it and are red on the code before the fix
- [x] #14 After Escape or the back button in a note, the row it was opened from has focus as soon as the list is painted, not only once the list has been read again: Down and Enter typed right after it open the next note, and close no pane. A folder opened while the note was open stays open. Tests pin it and are red on the code before the fix
- [x] #15 What is typed on the Import once page, into Notes destination or into the review's folder name, stays as typed however fast it comes, and the page comes to rest afterwards. Tests pin it and are red on the code before the fix
- [x] #16 After Escape or the back button in a note, a click on the filter or on the Library search box keeps the focus, and what is typed right after it ends up there. That holds for a click in the same instant, and for one while the note is still being saved. Tests with real keys and clicks pin it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the CI failure, then check with real keys and clicks during a repaint, held and at natural timing, whether users are affected.
2. Write the failing test on dev's code.
3. Let the screen keep the control focus was last put on, apart from Textual's own moves, and let the Notes restore follow it.
4. Let keys wait for the repaint that has focus parked.
5. Run the Notes and Library suites, the gates and a code review.
6. After the review: let keys wait in the app, before they are handed out, and act one after the other.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Real keys and clicks are affected, so this fixes the product. The failing test was right.

**Cause.** A Notes repaint noted the focused control when it was asked for and gave focus back to it when it was done, whatever the user had done in between. The count in `_LibraryNotesRestoreGuard`, which the resize path uses, is not enough here: it only cancels a restore, and a canvas repaint also removes the control the user has just moved to.

**What changed**
- `BaseAppScreen.focus_place` is the control focus was last put on. Textual's own moves away from a removed, hidden or disabled control leave it alone, and so does clearing focus. A move that is refused because its target is being removed counts while focus is parked: `widget.focus()` only queues the move, so a key pressed right before a repaint would be lost.
- `follow_notes_focus` (`library_canvas_sync.py`): the restore goes to that control or to its replacement, found by role, or by id if it has none, and scrolls it into view. It compares controls by name, not by widget: several requests can share one repaint, and the restore of the newer one is not a move.
- `WaitingKeys` (same file): a key waits while a repaint is about to remove the focused control, or has. The app asks before it hands a key out (`DetachedFocusGuard` calls the screen's `holds_key`), and `on_key` asks again. Then the keys act in the order they were typed, each once the one before it has taken effect: `focus()` only queues the move, so `/` and a letter sent together both went to the old control. For the same reason a key typed outside a text field in Notes makes the next one wait even without a repaint. What is dropped: on a click, the keys that wait and the one they wait for; all waiting keys when a dialog opens; if focus is not where they were aimed when they were pressed, Enter, Space, r and x, and in a text box everything the box would use itself, so not Escape or Ctrl+N; and what follows a key that starts something. Where a key was aimed is compared when it is sent after a wait, and again when it has come up to the app: focus can move while it is on its way. To wait means to be called back from a widget's queue, or when that queue ends: an error in a handler ends it, and the callback would never come.
- A text box that a repaint has rebuilt keeps its cursor (`BaseAppScreen.set_focus`). Focus used to select all of its text, and the next letter replaced it. The filter's unsubmitted text is read when the box is rebuilt, not when the repaint is asked for: the old box still takes letters in between.
- The "Load more" button's own restore gives way to a newer move. Until its rows are there the app itself parks focus on the Library pane's grip, and a second Enter pressed that. It now does that with `BaseAppScreen.park_focus`, which leaves `focus_place` alone, so that keys wait, and the loading button gets focus in the same repaint instead of a few messages after it.
- An error in the screen's check of a key is logged, by its type only. The guard used to swallow it.
- Restore in the Trash does nothing on the row that Delete forever prepares its question for, or while it asks: an Enter typed right after x was meant for that question.
- Leaving Add from files while the list reloads (#7, #8). The reload rebuilt that page as well, which took focus off its button, and leaving it from there ended on a rail button. An Escape pressed at once used to be early enough; now that keys wait for the repaint, it was not. The page is no longer rebuilt for an equal snapshot, as the import page since TASK-46511. And the list entry (`_arm_library_list_entry_focus`) clears whatever control such an exit finds focused, unless a click or Tab chose it; before, it cleared only a pane grip.
- The Import once page (#13) repaints by itself inside the note pane, and only if it has something new to show. Its focus restores were queued on the pane, which does not repaint then, so they ran one repaint late: after Enter on Import, focus went back to Cancel. `repainting_notes_canvas` names the canvas a restore has to wait for: the page, the pane, or the list if neither of them repaints. Keys wait for the page too. Its buttons without a focus role are found again by id, which its own older restore did and no longer has to. If the button used is gone, turned off or hidden in rows that have folded, focus goes to the rows, not to Import selected items. After the check that "Obsidian vault" starts, it goes back to that switch. The titles of folded rows and of the receipt's "Skipped" have an id now, set before they are mounted, so that a repaint finds them again. And while the page is being rebuilt, a restore that finds nothing leaves focus alone: any stand-in would count as the user's move.
- Leaving a note (#14). A note opened from a row leaves a receipt: the row, the scroll position and the open folders. On the way back Textual takes focus off the note's text, which counts as the user's move, so the receipt was refused as stale, focus and all. It then sat on a pane's grip until the list had been read again. The exit (`finish_list_projection`) now puts focus back itself. The folders of the receipt stay refused: they are those from when the note was opened.
- The text boxes of the Import once page (#15). Each letter changes the page's state, and the page wrote the state's text back into the box, some letters late. That counted as typing, so two texts could take turns without end, and letters were lost. The page now leaves a box alone while the user's focus is on it, and what it writes itself does not count as typed. A rebuilt box takes over the text of the old one, and tells the state if that is behind.
- A click right after leaving a note (#16). Escape goes up through the note's controls before the app acts on it, so a quick click has moved focus before the note starts to close. Each key therefore carries what had focus when the app handed it out, the back button is passed on as what was pressed, and the restore starts from that. If the user has moved since, the receipt is not replayed, and the restore that follows the reload of the list goes to the control the user chose. Escape pressed with focus in the Library search box still goes to the note's row. In a window of up to 82 columns the list takes the place of the note, and the layout puts focus on the filter; the exit does not count that as the user's move. If such a window ever ends in the filter again, look at `_refocus_pruned_child` first: a second repaint of the list, asked for while the first is running, might get there.

**Evidence**, dev `03ada2ae09` against this branch before the review:

| Check | Dev | Fix |
|---|---|---|
| `test_a_newer_click_or_key_beats_an_older_repaints_restore`, 20 cases | 18 end elsewhere | all right |
| CI's failing test with the forced late repaint | fails at the same step | passes |
| Real app, Enter on a folder, then Tab within 30 ms | 9 of 13 lost | 0 of 24 |
| Real app, Enter on a folder, then / within 30 ms | 6 of 14 lost | 0 of 24 |
| Test app, background repaint, Tab from New at a random moment | 6 of 73 undone | 0 of 77 |
| Test app, background repaint, / from a note row at a random moment | 11 of 77 undone | 0 of 72 |
| `test_an_exit_while_the_notes_list_reloads_never_parks_on_a_grip`, 6 cases | 2 end elsewhere | all right |
| Real app, slow list reload, Escape from Add from files within 100 ms | 35 of 40 end elsewhere | 0 of 40 |
| The same with a change of the page, Escape within 300 ms | 22 of 26 end elsewhere | 0 of 29 |

After the review of 2026-12-26, dev `183d6a5712`; in the real app, keys 0 to 50 ms apart:

| Check | Dev | Fix |
|---|---|---|
| `test_keys_typed_during_a_notes_repaint_act_in_order`, 16 cases | 15 wrong | all right |
| `test_enter_twice_during_a_notes_repaint_does_one_thing` | fails | passes |
| Real app, Enter on a folder, then Down three times | 10 of 16 end elsewhere | 0 of 20 |
| Real app, Enter on a folder, then / and four letters | 9 of 18 lose letters | 0 of 19 |
| Real app, four letters typed into the filter while the list repaints | 15 of 15 wrong; 10 left the list, because a letter ran a command | 0 of 44 |
| Real app, Enter twice on a note within 250 ms: the second presses a pane's grip | 2 of 28 | 0 of 48 |

The review of those fixes compared this branch with its commit `1ccd1fcaa9`:

| Check | `1ccd1fcaa9` | Fix |
|---|---|---|
| `test_an_error_in_a_handler_leaves_the_keyboard_alive`, 2 cases | both time out | pass |
| `test_a_key_on_its_way_when_a_click_or_a_repaint_comes` | fails | passes |
| Real app, an error planted in the New button's handler, then Tab, Down, / and letters | nothing acts any more | all act |
| Real app, Enter on a note, then / and three letters | 5 of 5 typed into the note | 0 of 12 |

The next review compared this branch with its commit `52abc0a6a2`:

| Check | `52abc0a6a2` | Fix |
|---|---|---|
| `test_a_key_on_its_way_when_a_click_or_a_repaint_comes`: Enter on New or in the filter, then the app moves focus to a note row | opens that note | does nothing |
| `test_enter_twice_during_a_notes_repaint_does_one_thing`: Restore on another row while Delete forever prepares its question | refused | restores |
| Test app, `n` up to 0.45 s after Enter on a note | 8 of 8 typed into the note | 0 of 8 |
| Test app, Enter on a note, a click into the filter, then text | 4 of 6 typed into the note | 4 of 24, on dev 3 of 18: a limit, see below |
| Test app, `/` and three letters 60 to 150 ms after Enter on a note | 1 of 48 typed into the note | 0 of 48 |

In the real app, 0 to 300 ms after Enter on a note: Escape went back to the list in 5 of 5 and Ctrl+N made a new note in 6 of 6, as on dev; `n` made a new note in 3 of 6, 6 of 6 on dev, and otherwise did nothing.

The two reviews after that looked at its commits `1ccd1fcaa9` and `7fef70ad03`. Test app, "Load more" with rows that take 0.3 s:

| Check | Dev | `7fef70ad03` | Fix |
|---|---|---|---|
| `test_a_second_press_on_load_more_does_not_close_a_pane` | fails | fails | passes |
| Enter or Space up to 0.2 s after Enter on "Load more" closes the pane | 72 of 116 | 38 of 52 | 0 of 63 |
| The same after 0.28 to 0.36 s closes the pane or opens a note | 13 of 64 | 4 of 61 | 0 of 63 |
| Real app, the same up to 0.17 s: the pane closes, and that is saved | 4 of 7 | | 0 of 8 |
| `test_a_key_on_its_way_when_a_click_or_a_repaint_comes`: Enter on New, then the app moves focus to a note row, without a repaint | opens that note | opens that note | does nothing |

The Import once page, which none of the reviews had looked at. Real app, with 60 to 900 files:

| Check | Dev | Fix |
|---|---|---|
| `test_focus_goes_along_with_every_step_of_an_import` and `test_the_import_review_keeps_the_keys_on_the_control_in_use` | fail | pass |
| Enter on Next page until the last page, then once more: the import starts | 6 of 6 | 0 of 6 |
| Enter twice on Import selected items within 0.2 s: the import is cancelled | 2 of 18 | 0 of 18 |
| Enter on Check selection, then Enter to cancel the check: it goes on | 8 of 11 | 0 of 11 |
| Enter on Skip all on this page, then Tab within 0.12 s: focus does not move on | 1 of 6 | 0 of 6 |
| Test app, Enter twice on Confirm this match: the import starts | 3 of 3 | 0 of 3 |
| Test app, a refresh while a row's button is in use: focus goes to Import selected items | yes | no |

Leaving a note. Test app with a real database, keys 30 to 220 ms apart:

| Check | Dev | `d2570f224f` | Fix |
|---|---|---|---|
| `test_keys_right_after_leaving_a_note_go_on_from_its_row` | fails | fails | passes |
| `test_slash_right_after_back_keeps_the_filter_when_the_list_snapshot_lands`, its first half | fails | fails | passes |
| Escape, then Down and Enter, or Enter alone: the pane closes, and that is saved | 11 of 14 | 8 of 14, and 4 of 14 do nothing | 0 of 14 |
| The same, or from the back button: the right note opens | | 3 of 21 | 21 of 21 |
| Real app, Down and Enter 0.08 to 0.2 s after Escape or the back button: the pane closes, and that is saved | 11 of 12 | | 0 of 26 |
| The same: the next note opens | 0 of 12 | | 23 of 26 |

In the other 3 of the last row no note opened. One of them was logged: the app was so far behind that it handed out all three keys while the note's text still had focus, so Enter went into the note. That is the limit for text fields below.

The text boxes and the last findings on the Import once page, in the real app. "Dev" is `e78891a8fa` here, which has the first eight commits:

| Check | Dev | Fix |
|---|---|---|
| A folder name typed by hand, 30 to 120 ms a letter: wrong | 9 of 9 | 0 of 15 |
| Notes destination typed by hand, 80 ms a letter: wrong | 3 of 3, and the app stays at 21 to 55% CPU | 0 of 11, at 30 to 120 ms |
| "Obsidian vault" switched off, then one more Enter: the import starts | 3 of 3 | 0 of 5 |

With focus on the title of folded rows, or on "Skipped" in the receipt, Enter still folds and unfolds after the window got narrower and wider again (4 of 4).

In the test app, 240 rounds of random choices and refreshes left focus in the wrong place 135 times on `183d6a5712`, 6 times on `d2570f224f` (3 times on "‹ Notes" and 3 times on a button hidden in folded rows) and not once with the fix. The second pull request says which of the new tests are red on dev.

**Behaviour that changed besides**
- A control without a focus role, such as Export, keeps focus when nobody moves it. The filter used to get it. That is also the second case of TASK-34000.89.
- `test_a_capture_in_a_prune_keeps_the_pruned_control_only_on_textuals_landing` had pinned the defect: the replay undid the user's own move to the "Library notes" switch. It now expects that move to stay.

**Known limits, as on dev**
- A click on a control inside Notes can still be lost while the list repaints, for example to the guard against a Textual crash (TASK-14903). What is typed right after it goes to the control that has focus: into the open note, or to the list, where `n` makes a new note. The same goes for a click 20 to 100 ms after leaving a note, which lands on a control that has just been removed (TASK-49936).
- A click into the rail's search box shortly before a repaint can end on the Notes rail row (TASK-34000.89, first case).
- What an action asks its own repaint to focus (`then=`) still comes last.
- Two pairs of controls share a focus role, so a repaint puts focus on the first of each: Restore and Delete of a Trash row (Delete takes focus only with a server profile), the Info region and the Info button.
- In a text field, keys are handed out as they come. Pressed together with Tab or Escape, the ones after it still go to the field, as everywhere in the app, and a click does not take back a Tab, Escape or F6 pressed there. An Enter pressed there acts on what has focus when it has come up.
- A paste does not wait.
- Right after `n`, until the title has focus, and right after Undo for a deleted note, until its row has, focus sits on the Library pane's grip without a repaint on its way. Keys do not wait then: an Enter, such as a second one on Undo, closes that pane and saves that. It has a task of its own.
- In a window of up to 97 columns, opening a note folds the list, and the app puts focus on the grip of the Items pane until the note is there. A second Enter then opens that pane and saves that. From 98 columns on it does not happen.
- When the Add from files page itself changes, focus still goes to a pane grip: after Enter on Keep a folder synced, for example.
- A click up to about 60 ms after leaving Create or Add from files loses to the landing on the first note row.
- Each choice in the import review scrolls it back to the top, so a button far down keeps focus out of view.
- After Check selection, the review opens with focus on Import selected items. An Enter that comes just after that starts the import before anybody has seen the review: one meant for Cancel check, or the second of two on Check selection. With 0.15 to 0.7 s between those two, that happened in 12 of 28 tries in the test app, on dev in 13 of 28.
- Letters sent in the same instant as End or Home reach a text box before that key does: such a key acts only once it has come up to the app. Typing by hand is not that fast.

New with this change, and accepted: there is no limit on how long keys wait. If a repaint stalls, they act when it ends. Of the keys typed during one repaint, those after a key that starts something (`n`, or Enter on a button) are dropped. A key pressed after leaving Add from files, before the note rows are there, more often finds nothing focused; focus is then in the filter once they are. A letter that is a command of the list, such as `n`, is lost if the note that was opened just before gets focus first; on dev it still made a new note. While Delete forever prepares its question, which can take long with a slow server, Restore on the same row does nothing and does not say so. After Enter in the filter or in the rail's search box the cursor stays in the text, and what is typed next is added to it. On dev all of the text was selected, so the next letter replaced it; the Media and Skills filters already kept the cursor. If Enter is pressed in the filter, the app moves focus to a row before it has come up, another key is typed there and only then a repaint starts, that Enter opens the note; it takes a busy screen and could only be staged.

**Files.** `tldw_chatbook/UI/Navigation/base_app_screen.py`, `tldw_chatbook/Utils/text_selection_crash_guard.py`, `tldw_chatbook/Widgets/Library/library_canvas_sync.py`, `tldw_chatbook/UI/Library_Modules/canvas_sync.py`, `tldw_chatbook/UI/Library_Modules/library_notes_controller.py`, `tldw_chatbook/UI/Screens/library_screen.py`, `tldw_chatbook/Widgets/Library/library_notes_canvas.py`, `tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py`, `tldw_chatbook/Widgets/Library/library_note_import_canvas.py`; tests in `Tests/UI/test_library_notes_move_never_false_conflicts.py`, `Tests/UI/test_library_notes_focus_capture_and_export_outcomes.py`, `Tests/UI/test_library_shell.py`, `Tests/Widgets/Library/test_library_notes_add_from_files_canvas.py`, `Tests/Architecture/test_base_app_screen_recompose_focus_seam.py`, `Tests/UI/test_screen_navigation.py`, `Tests/UI/test_library_notes_import_escape_keeps_running.py`, `Tests/UI/test_library_notes_filter_fast_path_and_draft_extended.py`, `Tests/UI/test_library_notes_tree_keys.py`, `Tests/Widgets/Library/test_library_note_import_canvas.py` and `Tests/App/test_detached_focus_guard.py`; `Docs/security/production-diagnostic-inventory.json`, one more log line; the User Guide's Notes and Search pages, `Docs/Architecture/library-shell.md` and three lessons files.

**Review.** Local code review in three rounds and a check of the head. It led to these fixes: a file over its size limit, a Tab that did not wait right after a list was entered, a list that scrolled although nobody moved when two requests shared a repaint, and texts that said F6 does not wait. With the pull request open, the exit test in `test_library_shell.py` turned out to fail with this change; its fix (#7, #8) had a review of its own, without important findings. One clearer condition, more exact wording and three of the limits above came from it.

A review of the whole branch on 2026-12-26 found that keys which waited could do harm (#9), that letters replaced the filter's text (#10), that waiting keys were sent all at once, that `/` and F6 from the rail were lost, that the mounted tests did not cover any of this, and a wrong sentence in the guide. All six are fixed. The first fix held keys only in the screen's `on_key`: every mounted test passed, but in the real app the filter still came out wrong in 9 of 9 tries, because the keys had already been handed to the neighbour. That is why the app asks now.

The review of those fixes found seven more things, and all are dealt with. After an error in a handler that the app survives, the keyboard was dead on every Library page (#11). A click did not end the wait for the key before it (#12). Enter was lost if a repaint started while it was on its way. `/` and text, typed while a note opened, went into the note. Enter right after x restored the note if the plan for the question took a while, on dev too. The guide promised more than was true. The seventh is the lost click among the limits above. The mounted tests had missed them because their queues never lost a callback, no click came while a key was on its way, and x was tested without the plan step that the real app takes.

The review of those seven fixes found four things, two of them caused by the fixes. A key was aimed at whatever had focus when it came up, not when it was pressed, so an Enter pressed on New could open a note and r could restore another row. What was typed at the list could still end up in the note that was opening: `n`, or text after a click that the repaint lost. Restore was refused on every row while Delete forever prepared its question, not only on that one. And the guide and AC #12 promised more of a click than is true. The proposed fix for the second one dropped every waiting key; Escape and Ctrl+N were then lost in 15 of 16 tries where dev obeys them, so only what a text box would use itself is dropped.

Two more reviews ran side by side. One, of `1ccd1fcaa9`, found that two older tests in `test_screen_navigation.py` failed: they call `on_key` with a stand-in for the key. The light CI tier does not run them, so dev would have turned red after the merge. It also found the second Enter on "Load more", the cursor after the user's own Enter, the slow note in a narrow window, the errors nobody would see, and sentences that said too much. The other, of `7fef70ad03`, closed the four points above and found that the aim of a key was only checked if the key had waited, a count that did not hold up, and three conditions that no test pinned. Giving the loading button focus at once first broke four older paging tests: right after the list has opened, its own request for the first row runs in the same repaint, and the button has to come after that.

A wide run of the Notes and Library tests then found the Import once page (#13): `test_import_once_completes_by_keyboard_alone` failed in 2 of 26 runs with this change and in none of 26 on dev. The restores there had always run one repaint late. The first fix left a restore on the pane when nothing repaints. It then waited for some later repaint, and a page scrolled with the mouse wheel jumped back to the focused row; the list, which every sync repaints, takes it now.

The first eight commits went into `dev` on 2026-12-27 through batch PR 4535, before the fixes for these reviews were pushed to PR 4483. What the reviews led to comes with a second pull request.

A third review of the whole branch found that focus after leaving a note came back only with the reload of the list (#14), and asked for the two moments right after `n` and Undo to be named as limits; TASK-51367 has them. A fourth looked at the Import once page alone. The endless loop in its text boxes (#15) is older than this branch, but the folder name could not be typed by hand before it. It also found that "Obsidian vault" ended on Import selected items after its check, and the three smaller points that the bullet on that page names: folded rows, their title, and a restore that comes while the page is being rebuilt. The check of these fixes found that the title's new id could not be found, because it was set after mounting. Its test had failed before it got that far, at a wait of its own. What the fourth review found besides, and is older, has a task of its own: after that check is cancelled, the switch and the list no longer belong together (TASK-54217).

A fifth review found the lost click after leaving a note (#16). This change had caused it: the restore added for #14 put focus on the old row also when the user had clicked elsewhere. Click on the filter, then "zq", with the reviewer's probe: during a save slowed to 0.4 s, 0 of 18 right before the fix, 18 of 18 with its first version, 18 of 18 on dev; at once with a normal save, 0 of 5, 11 of 11 (6 in the author's run, 5 in the reviewer's) and 5 of 5. In the real app, with a letter typed into the note first: 0 of 10 before, 10 of 10 with the fix. A first attempt asked for the focus when the note starts to close; the click in the same instant was still lost. Six deliberate breakages of the fix each turn at least one test red. The fix had a fault of its own at first: at 60 columns every way out of a note ended in the filter. `test_library_note_compact_stage_drills_in_and_back_without_losing_origin` found it, a test that the light CI tier does not run. `test_leaving_a_note_in_a_small_window_lands_on_its_row` now covers it with real keys and a click; that file runs in the pull request. The reviewer found the second one by reading: a key that had to wait kept what had focus when it was typed, not when it was handed out.

That review also asked for more of the neighbouring tests to run. The stand-in app in `test_library_shell.py` lacked the app's `DetachedFocusGuard`, so the screen was asked about a key only once it had come up, and an Enter during a repaint was dropped (3 of 28 tries). It has the guard now. Two tests in `test_library_notes_reader.py` were red on dev because they expected layouts from before PR 4023 and TASK-38981; they expect today's.

**Follow-up (PR #4575).** After Back from a note the list stayed at its top until the notes had been read again, because the row got focus before the list had a layout. `_return_to_library_notes_row` in `library_notes_controller.py` now scrolls once the layout is there, unless the user has moved or scrolled. `test_library_note_editor_back_restores_exact_wide_browse_context` holds the reload back, and `test_library_note_editor_back_yields_to_a_newer_move_or_scroll` has the user act in the frame before that scroll.

Known limit, not new: a wheel turned between that moment and the end of the reload is still undone, because `_release_library_notes_focus_after_snapshot` restores the old place without asking. Seen in the real app in 4 of 5 tries, and in 5 of 5 on dev.
<!-- SECTION:NOTES:END -->
