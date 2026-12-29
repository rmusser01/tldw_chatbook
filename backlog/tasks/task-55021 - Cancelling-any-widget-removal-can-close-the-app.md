---
id: TASK-55021
title: Cancelling any widget removal can close the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 23:10'
updated_date: '2026-12-28 23:59'
labels:
  - ui
  - bug
dependencies:
  - task-48547
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a background task is cancelled while it waits for widgets to be removed, Textual 8.2.8 also cancels the removed widgets, and the whole app can close without a message. TASK-48547, TASK-54431 and TASK-54907 fixed this place by place. About 200 more places wait for a removal, and nobody had checked them. This task checks each one and stops the closing at its source.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every place that waits for a removal has a verdict: whether its task can be cancelled, what is removed, and what the user then sees
- [x] #2 Cancelling a task during `remove()`, `remove_children()`, `query().remove()` or `recompose()` leaves the app open and finishes the removal
- [x] #3 A cancelled task runs nothing after its wait, so it cannot mount old content over newer content
- [x] #4 A whole-screen rebuild that was started always finishes, so no screen is left empty
- [x] #5 A second deep link into Library while the first redraws it opens its target
- [x] #6 Each fix has a deterministic test that fails without it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the closing in plain Textual, for each way to remove widgets.
2. List every awaited removal, and trace which task runs it and what can cancel that task.
3. Compare one app-wide guard with single fixes, and check what the guard leaves behind on real screens.
4. Write failing tests, fix, run the affected suites, preflight and the Ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Yes, the remaining places can close the app: 44 of the 224 functions that wait for a removal. They are fixed at two shared points, not one by one.

**Recommendation and why.** Every way to remove widgets goes through `App._prune`, so one guard there covers all present and future places. It protects only the removal. The cancelled task still stops at once, so the known side effects of shielding a whole redraw do not arise: no old content is mounted next to newer content, and no event overtakes the worker. Single fixes would have needed 44 changes, and the next exclusive worker would bring the fault back.

**What changed**

1. `CancelledRemovalGuard` in `Utils/text_selection_crash_guard.py`, one of the `TextualAppGuards` that `TldwCli` already carries. It overrides `App._prune`, a private Textual method; Textual is pinned to 8.2.8, and the test has a negative control that fails when Textual no longer needs the guard.
2. `BaseAppScreen.recompose` finishes a whole-screen rebuild once it has started, unless it runs on a widget's own message loop, which nothing cancels. The guard alone was not enough here: with two quick deep links into Library, the second one opens a conversation and does no rebuild of its own, so the screen stayed empty, without even the navigation bar. The rebuild reads the screen's state after the removal, so it shows the newest choice. A caller cancelled while it still waits for its turn rebuilds nothing; otherwise six quick restarts would have done six rebuilds instead of two. An override's own work after `await super().recompose()` still ends with its caller; the three overrides that have some are never awaited from a task that can be cancelled.
3. A rebuild or removal that fails after its caller was cancelled is now logged as an error with its traceback, because the screen may be left empty. The production diagnostic inventory changed for this one statement; it was read, and it writes only the exception type and the traceback, no user content.

**Verdicts.** `backlog/docs/textual-removal-verdicts-2026-12-28.tsv` has one row for each of the 224 functions (259 waits, counting `ListView.clear()` and the waits for a screen to leave), with the line numbers of `dev` at 51c7766b23.

| Without this change | Functions |
|---|---|
| Can close the app: the task can be cancelled and the removed widgets have children | 44 |
| Harmless: the task can be cancelled, but the removed widgets are flat | 34 |
| Safe: nothing cancels the task during the removal, or it is already shielded | 146 |

The verdicts come from reading the code. These were also run:

| Case | `dev` | With the app guard only | With both changes |
|---|---|---|---|
| Library: `n`, then `i` during the rebuild | App closes, 3 of 3 timings | Import opens, 6 of 6 timings | Import opens |
| Library: two deep links, the second to a conversation | App closes, 2 of 3; empty screen, 1 of 3 | Empty screen, 6 of 6 | Conversation opens |
| The real `TldwCli`, one cancelled removal | App closes | App stays open | App stays open |
| The 17 screen tests of TASK-54907, without its fixes | 14 fail | 7 fail | Not run |

"Flat widgets are harmless" has an exception: a flat widget whose `on_unmount` awaits something also closes the app. The guard covers that too.

**TASK-54907 (PR 4579) is still needed.** The guard keeps those screens open, but 7 of its tests still fail with the guard alone: a second press then acts on a view that is already leaving, or a scan reports for a replaced draft.

**Not covered.** Waiting for `pop_screen()`, `switch_screen()`, `remove_mode()` or `dismiss()` closes the app in the same way through another object. Six places do that: three in `app_destinations.py`, two in `app_navigation.py`, one in `chat_screen.py`. Nothing cancels their tasks at that point (the table says why for each), so nothing was changed. Test apps that do not use `TextualAppGuards` do not have the guard.

**Left over.** In 28 rows the interrupted redraw can leave something missing; the last column of the table says what. Four belong to the console prompt views and one to the Speech settings, which PR 4579 changes, and one to the Home calendar (PR 4555). The likeliest of the rest: pressing Create Card or Create Question twice on Study saves the item but leaves the list blank until the next refresh, and refreshing the MCP tools twice can leave the tool details blank. None of them closes the app. In Library, a cancelled `_apply_library_open_item_surface` settles its canvas projection before the rebuild that goes on has ended, which can cost one more redraw.

**Evidence.** `Tests/App/test_cancelled_removal_guard.py` (18 tests) and `Tests/UI/test_library_quick_deep_links.py` (1, with the real app's guards on its host). Without the guard 9 of the guard tests fail; with the guard but without the second change, the screen-rebuild test and the Library test fail; without the wait for the caller's turn, the restart test counts six rebuilds.

The affected Library, Settings, Lab, navigation and chrome suites fail the same tests on `dev` and here. In `test_library_shell.py`, `test_library_ingest_progress_action_change_recomposes_dynamic_regions`, `test_completion_toast_reports_dedup_as_already_in_library` and `test_library_note_footer_covers_navigator_create_sync_and_exit` fail on both, and `test_library_graduation_late_restore_does_not_steal_newer_user_focus` hangs on both in 1 of 12 runs (TASK-39152 lists it).
<!-- SECTION:NOTES:END -->
