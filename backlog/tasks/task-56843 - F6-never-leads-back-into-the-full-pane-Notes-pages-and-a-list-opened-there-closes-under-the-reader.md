---
id: TASK-56843
title: F6 never leads back into the full-pane Notes pages, and a list opened there closes under the reader
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 13:30'
updated_date: '2026-12-29 04:52'
labels:
  - library
  - notes
  - focus
dependencies: []
references:
  - tldw_chatbook/UI/Library_Modules/screen_constants.py
  - tldw_chatbook/UI/Library_Modules/library_notes_state.py
  - tldw_chatbook/UI/Screens/library_screen.py
  - tldw_chatbook/Widgets/Library/library_adaptive_reader_shell.py
  - tldw_chatbook/Widgets/Library/library_canvas_sync.py
  - Tests/UI/test_library_notes_pages_beside_the_list.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library ▸ Notes, **Add from files**, **Import once** and **Manage sync folders** fill the Work pane, and Tab stays inside them on purpose. F6 is the documented way out, but it never leads back in. From each of the three pages it goes to the search box of the Library rail, then to the grip of the closed Notes list, then to the search box again.

The Notes list closes when one of these pages opens. A reader who opens it there with its grip loses it again at the next repaint. If that repaint comes from the end of an Apply or an activation, nothing has focus any more, or a control has it that they did not choose.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From the rail, and from the Notes list or its grip, F6 and Shift+F6 reach each of the three pages in every step, and lead out again. Where the open list covers the page on a narrow terminal, they reach the list's grip, which brings the page back
- [x] #2 F6 never lands on a button that applies, activates, imports, cancels or undoes something
- [x] #3 A Notes list that the reader opens beside one of these pages stays open, also when the page goes on to its next step or an Apply, an activation, a check or an import ends. It closes when they close it, open one of these pages anew, go back from a review to the folder list, or leave. The saved pane choice does not change
- [x] #4 After an Apply or an activation during which the reader opened the list, focus is on a control that is visible
- [x] #5 Focus in that list stays on the same note, or goes to the filter if the note is gone, and the list stays where it was scrolled
- [x] #6 With focus in that list, Escape first closes its Sort or Actions chooser or ends select mode. With focus on the page it leaves the page. The footer names which
- [x] #7 Tests with real keys and clicks on the full Library screen pin this and are red on the code before the fix
- [x] #8 Both problems were checked in the real app, before and after the fix
- [x] #9 Coming back from Folder files, focus is where the reader left it on the page, or on the page's own control if it was in the list. The list beside the page also shows the notes that an import brought in meanwhile, with a filter too
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both problems on dev, in tests and in the real app, also for the two pages where F6 was only suspected.
2. Write the failing tests: real keys and clicks on the full Library screen, at 235x52 and 80x24.
3. Give F6 one safe control for every step of each page.
4. Let the list stay open once the reader has opened it there.
5. Make the list keep its focus through the repaints that follow a sync.
6. Check it in the real app, run the related suites, also merged with the open pull requests of this area, and get a code review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause**
- F6 goes round a fixed list of controls for each pane. The entry of the Work pane named only controls of the note editor, so F6 skipped the pane on these pages.
- On these pages the layout closed the list every time it was worked out, and nothing recorded that the reader had opened it. After an Apply or an activation the Library refreshes. It takes the focus away for that, the layout closes the list, and the restore finds nothing to focus.
- Keeping the list open was not enough. The list and the Work pane repaint separately and finish in any order, but the focus restore was queued on the Work pane. If that was done first, the restore found no row and took the page's own control instead. Beside an import review that is **Import**. And where the page updates in place, the restore waited until the reader left the page.

**What changed**
- `LIBRARY_NOTES_PAGE_FOCUS_IDS` names, for every step, the control that the page itself focuses on arrival. A step without one, such as a running check, gets its text. While the list covers the page, its grip stands in for the page.
- `LibraryNotesState.page_list_open` records that the reader opened the list beside a page (`notes_grip_pressed`). The layout reads it as a preference for the visit. `open_notes_page` clears it when a page opens anew, and so does leaving.
- `keep_list_focus` lets the list put its focus back itself, on the same note or on the filter if the note is gone. The follow-up on the Work pane waits for that. `put_list_back` does the same for the place where the list was scrolled. Both apply beside these three pages only.
- F6 and Shift+F6 count as the reader's own move, as a click or Tab does, so a repaint no longer undoes them. That holds on every Library canvas, not only here.
- `notes_keys_region` is one rule for Escape and for the footer: beside a page, select mode and the Sort chooser take the key only while focus is in the list.
- The way back from Folder files no longer sends the focus to a row of the list while one of these pages is open. The list closes on that way and took the focus with it. It is repainted there, because no repaint reaches it while Folder files is open, and `run_stale_filter_again` repeats its search if the notes were read anew meanwhile.
- To stay within the line limits, one comment in `canvas_sync.py` (task-32539) and two in `library_notes_controller.py` (task-32250, task-32259) are shorter. `library_screen.py` has as many lines as on dev, because https://github.com/rmusser01/tldw_chatbook/pull/4537 lowers its limit to exactly the size it has then.

**Evidence**

- `Tests/UI/test_library_notes_pages_beside_the_list.py`: 90 tests with real keys and clicks on the full Library screen, at 235x52 and 80x24. On dev `36a1e9f84c` 65 of them fail, with the change all 90 pass. The result is the same with the task order that the real app sets and `run_test` does not. All 90 pass on the slow cores of the machine too.
- 51 single rules of the change were switched off, one at a time. Each time at least one test fails.
- 171 existing test files of the Library and around it: more than 4,000 tests pass, 37 fail. All 37 fail on dev too, one of them only at random in both.
- Merged in one scratch tree with the open pull requests 4523, 4540, 4554, 4584, 4575 and 4534, the 90 tests and the tests of these pull requests pass, except for ten that fail on dev as well.
- Real app with a scratch profile. On dev F6 never led back to the page. Now F6 and Shift+F6 go round through all three pages at 235x52 and at 80x24. An activation of 600 files, with the list opened by its grip meanwhile, three runs each: on dev the list closed every time, and nothing had focus after two of them (after the third, the grip of the closed list had it). Now the list is open every time and its filter has the focus. The same for an Apply on a conflict: on dev the list closed and nothing had focus, now it is open with the focus in its filter, and F6 leads on to the page.

**Code review**

Five rounds by a separate reviewer (Opus). They found ten points, then seven, then one important and a few small ones, then one minor and two about texts, then one about comments. All are fixed, with a failing test first where behaviour was wrong. The verdict was "ready to merge". After that, code moved from `library_screen.py` to `library_notes_state.py`, for the line limit. A sixth round compared the methods before and after and found no change in behaviour, only three points about wording, which are fixed.

**Behaviour that changed besides**
- Escape in the Notes list puts the Library rail first in every later layout. A list or rail that the reader then opened or closed with its grip went back at the next repaint, in the plain Notes list too. Now a press on a grip ends that.

**Known limits**
- While an Apply, an activation or a check runs, the Library answers no press and does no layout, as before. A click on the grip opens the list when the run ends. If the list is just being rebuilt then, focus stays on the grip.
- Text typed in the list's filter but not submitted is still lost if two repaints overlap, as on dev. https://github.com/rmusser01/tldw_chatbook/pull/4540 fixes that; with both changes merged it stays.
- The F6 rule names its controls one by one. A general rule for every canvas is TASK-34000.37.
<!-- SECTION:NOTES:END -->
