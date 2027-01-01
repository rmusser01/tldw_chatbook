---
id: TASK-56601
title: Views stay partly blank when a second action cancels a redraw
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 09:40'
updated_date: '2026-12-29 16:00'
labels:
  - ui
  - bug
dependencies:
  - task-55021
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-55021 keeps the app open when a task is cancelled while it waits for widgets to be removed. It does not draw the area again. When the cancelled task was the only one that would mount the new widgets, that area stays blank until something else redraws it. The clearest case: press Create Card twice in Study. The card is saved, but the card list stays empty. The verdicts of TASK-55021 name 28 places where this could happen, from reading the code only. This task checks each one in a running view and fixes those that happen.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the 28 RESIDUAL rows has a verdict here: fixed, closed with the reason, or handled by a named PR
- [x] #2 Pressing Create Card or Create Question twice saves one item and shows it in the list
- [x] #3 Refreshing the MCP hub twice leaves the selected tool's details and permission block filled and current
- [x] #4 No fix lets an older redraw put old content over newer content
- [x] #5 Each fix has a deterministic test that fails without it
<!-- AC:END -->


## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write one test per row that holds an old widget in its removal, repeats the user's action, and checks the area. Run it on the unfixed code first.
2. Fix each confirmed row at the smallest shared point. Prefer a successor that redraws, or not cancelling after a save. Use `finish_removal` only where a lock keeps the redraws in order.
3. Close the rows that cannot happen, with the reason.
4. Compare the affected test files with `dev`, run the gates, review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
19 of the 22 open rows happen and are fixed; three are closed because they do not happen. The other 6 rows belong to PR 4579 and PR 4555.

This change builds on TASK-55021 (PR 4597): without its guard, most of these cases close the app instead of leaving a blank area.

**Verdicts.** "Row" is the line in `backlog/docs/textual-removal-verdicts-2026-12-28.tsv`.

| Row | Where | Verdict | Fix |
|---|---|---|---|
| 89, 90 | Study: Create Card, Create Question pressed twice | Happens: the item is saved, the list is blank | The create is no longer cancelled. A press during a running create is refused with a message, and the form keeps its text |
| 34, 35 | MCP hub refreshed twice, tool details and permission block | Happens, also when the tool is gone | `show_tool` finishes once started. Its lock keeps the order, so the newest view is drawn last. A caller cancelled while it waits for the lock draws nothing |
| 33, 39, 42, 45, 46, 47, 48 | MCP hub areas after a local-tools or workspace-root save, when the next save fails | Happens. Run for rows 48 (tool gates) and 33 (inspector buttons), with both saves; the other five are drawn by the same `_sync_children` call | The redraw after a save finishes; `_sync_children_lock` keeps the order |
| 13 | Kanban board, second refresh fails | Happens: the board is blank | The failed load draws the board it still has, in its own worker: a newer load cancels it, so the old board cannot cover the new one |
| 7, 8 | Console: archived chat results and receipt cards | Happens: the card does not come back until the user switches chats | The card is marked as not shown before its removal, not after |
| 71, 72 | Library: a link to a conversation that is gone, during another link | Closed: does not happen. The second link publishes its loading state while the first one is still swapping the canvas, and Library then queues its own repair. The test passes on the unfixed code, with an instant and with a slow lookup. A repair added here ran beside that one, mounted a duplicate and left a dead widget behind, so it was taken out | None; the test stays |
| 25 | Library: another link after an interrupted character link | Happens: Conversations is not refreshed on the next visit | A newer link clears the interrupted one |
| 165 | Library collections: typed filter text | Happens when the redraw stops while it mounts the new fields: the text is lost | The text is kept on the pane until its redraw is complete |
| 189, 195 | Roleplay: two Console saves close together | Happens: the conversation list is blank, or the preview chat is lost | The reloads run one after another and are not cancelled. Saves of one character that wait together share one reload |
| 193 | Roleplay: status line of an empty list | Happens: the line is missing | The remembered status is cleared before the removal |
| 93 | `BriefingChoices._load` | Closed, not reproduced. It needs a second press during the removal of a few flat widgets, which takes milliseconds, and a dialog that opens during the database read of that same press | None |
| 125, 128, 129, 132, 203 | Console prompt views, Speech settings | Not part of this task: PR 4579 | |
| 162 | Home calendar | Not part of this task: PR 4555 | |

**Not changed**

- Library collections: keyboard focus inside a pane is still lost when its redraw is interrupted. The text is the part that cannot be recovered.
- MCP hub: if the first save is cancelled while it reads the catalog, and the second save fails, the hub shows the old catalog until the next refresh. Nothing is blank.

**Tests.** `Tests/UI/test_cancelled_redraw_refills.py` holds an old widget in its removal, or a new one in its mount, repeats the action, and checks the area. The character-link test sets the leftover state directly.

Each test for a fixed row fails on the unfixed code (TASK-55021 without this change) and passes with it. Three checks guard faults that code review found in earlier versions of this change, and fail on those versions: an old Kanban board drawn over a newer one, an MCP redraw for a caller that was cancelled before its turn, and one Roleplay reload per save.

**Comparison with the unfixed code**, macOS, one file per process. "Marked" means run with the `bootstrap_profile` marker added from outside: without it many older UI tests stop with `raw_source_selection_changed` on both sides.

| File | Unfixed | With this change |
|---|---|---|
| `test_study_flashcards_screen.py` | 29 fail, 20 pass | the same 29 fail; marked: 49 pass |
| `test_study_quizzes_screen.py` | 15 fail, 1 passes | the same 15 fail; marked: 15 pass, 1 fails on both sides |
| `test_library_collection_reader_journeys.py` | 8 fail, 16 pass | the same count; marked: 24 pass |
| `test_library_content_hub.py`, marked | 3 to 6 of 22 fail, changing from run to run | the same six tests |
| `test_mcp_root_settings.py` | 2 fail | the same 2 fail |
| `test_mcp_workbench.py` | not run in full | 369 pass, 1 failed once; that one passes alone on both sides |

These pass in full: Kanban, the Study draft and real-service tests, ten more MCP files, the Roleplay library, preview, portrait and list tests, the collections reader and controller tests, and the architecture checks.

**Files.** `Study_Window.py`, `flashcards_handler.py`, `quizzes_handler.py`, `mcp_inspector.py`, `mcp_workbench.py`, `kanban_board_screen.py`, `archive_recovery.py`, `library_unavailable_navigation.py`, `library_collections_capture_reader.py`, `app_feature_glue.py`, `personas_screen.py`, `personas_library_pane.py`. Three size pins went up by the change's own lines.
<!-- SECTION:NOTES:END -->
