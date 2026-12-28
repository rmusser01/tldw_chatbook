---
id: TASK-48992
title: Fix workspace tree hover and the stale Console menu and hover tests
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 22:20'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_workspace_action_menu.py` and `Tests/UI/test_console_rail_reflow_hover_budget.py` cannot run on dev: their Console tests fail in setup. Once they run, six tests fail. No PR or dev lane names either file, so nobody saw it. One of the causes is a real bug: hovering a row in the Workspaces tree does nothing while the cursor is on a chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both files pass on dev with a scratch profile
- [x] #2 Each of the six failures is traced to a cause and to the change behind it
- [x] #3 With the cursor on a chat, moving the pointer over another tree row highlights that row, and the tooltip never describes a different row
- [x] #4 No assertion is dropped without a reason, no sleep is added and no limit is raised
- [x] #5 Collapsing a workspace while one of its rows is selected selects that workspace, whether a click or a refresh collapsed it
- [x] #6 When a refresh removes the selected row, the selection moves to the neighbor the tree chose, even if other rows go in the same refresh
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add the `bootstrap_profile` marker and reproduce the six failures.
2. Trace each to its cause, with a probe where reading is not enough.
3. Update stale expectations; fix the app where it is wrong, with a real-pointer regression test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both files got the `bootstrap_profile` marker (the TASK-45911 class). The six failures had four causes.

| Failing test | Cause | Fix |
|---|---|---|
| `test_tree_rows_paint_distinct_right_edge_affordances` | Stale. d6e2a46384 (PR #2725) replaced the chat row's `*` with a state icon in a four-cell slot | Expect `(edge - 4, edge)` and 💬, as `test_console_workspace_tree.py` already does |
| `test_tree_chat_row_opens_the_shared_conversation_menu` | Stale. The same commit added "Mark as unread" as the second item | Pin the first three items |
| `test_escape_focus_restore_keeps_two_row_workspace_tree_visible` | Test race. It set `tree.styles.height = 2`, but the rail sizes the tree from its rows | Give the tree two real rows. `*` became 💬 here too |
| The three hover tests | The section has started collapsed since 7cfe6b21c2, and then the app bug below | Open the section first; fix the app |

**The height race.** The override held when the test was written (6bfaa204b9) and still holds if the rail's last sizing pass runs before it. One forced `request_allocation_reconcile()` after it turns 2 into 7. Nothing in the app sets that height from outside, so this is not an app bug.

**The app bug.** `ConsoleWorkspaceTree._update_tooltip` dropped the hover whenever the tooltip on show belonged to another row. That is always so when the pointer moves between rows that have tooltips. 868ac3ef97 added the check for truncated labels; d6e2a46384 then gave every chat row a tooltip. Seen with real pointer moves in the mounted Console: with the cursor on chat 0, no other row could be hovered, and over chat 2 the tooltip still read "Alpha conversation 0". With the cursor on a workspace row, moving from one chat to the next lost the first move.

The check is deleted. It was meant for rows that change under a still pointer. `sync_projection`, expand and collapse, local scrolling and the rail's reflow check each clear the hover for that themselves. The existing tests for projection changes, collapse, scrolling and reflow pass without the check.

**Two more faults in the same lines, found by the review and fixed here.**
- After rows moved, Textual unmarked the row now at the old line, so the moved row stayed highlighted next to the one under the pointer. The deleted check had hidden this while the cursor was on a chat.
- `_update_tooltip` read the cursor line before the pending row rebuild that can move it. With nothing hovered, a reorder that moved the cursor's row usually left the tooltip describing another chat until the next cursor or hover move.

**A later review of the whole PR added five points.**
- Wheel-scrolling the rail left the highlight and tooltip on the old row. The tree is as tall as its rows, so the wheel scrolls the rail's outer body, and nothing told the tree. That gap is older than this task, but the deleted check had hidden it while the cursor was on a chat. The outer body now asks for the same deferred check a rail reflow uses, which costs one tooltip check per wheel step. `test_wheel_scrolling_the_rail_clears_hover_under_a_still_pointer` fails without it.
- A hovered chat's tooltip offered the `m` key, which opens the selected row's menu. Only the selected chat's tooltip offers it now.
- A search empties the tree while it loads and fills it again when results arrive. With no row selected, focus stayed on the emptied tree, and Down or Home pressed in between put the cursor on line 0 with no row behind it: Enter and `m` did nothing, and the next Down skipped the first row. Textual allows line 0 in an empty tree; `validate_cursor_line` no longer does. Seen in the mounted Console through the search box, with the load held open. `test_a_key_pressed_while_a_search_loads_does_not_strand_the_cursor` fails without the fix.
- The User Guide line left out status and error rows.
- `render_label` still described the old `*` marker, and its table entry was never read.

**Two more failures on the CI runner.** Both passed on macOS.
- `test_marker_menus_claim_escape_before_hands_free_exit` needed a microphone backend, which a runner does not have. It now states that dictation is available; the fake session already stands in for the microphone. Seen failing in a Linux container before the change and passing after.
- `test_escape_focus_restore_keeps_two_row_workspace_tree_visible` lost its focus to the composer. The Console checks its focus again 0.2 s after its first sync (`_restore_console_workbench_focus`) and moves it to the composer when the focused control is hidden, as the tree is in a collapsed section. `_console_with_probe_tree` now waits for the Console to go quiet before it focuses the tree. With that check delayed and the event loop stalled at the tree's focus, the old helper fails 3 of 3 with the runner's message and the new one passes 3 of 3. That this is the order the runner had is inferred.

**A third CI failure, after the rebase onto dev fadf070af2.** `test_boundary_crossing_reconciles_only_the_workspace_section` counted 4 rail layout passes while the cursor moved, where none is allowed. It had passed in CI on the previous head and passes on macOS.
- `_wait_for_console_quiet` could return too early. When a busy config lock refuses the Console's background config read, `ConsoleReadinessConfigProjection` tries again on a timer, 0.2 s later at first. `console_pending_startup_work()` did not name that retry, so the Console counted as quiet and then refreshed during the test. It names it now ("config read retry"). Only tests call that method.
- Reproduced by saving a setting and holding the config lock for 0.3 to 1 s just before the helper's last wait: 4 of 4 runs fail without the new name, with CI's 4 passes and 24 section reconciles, and 4 of 4 pass with it. One refused read accounts for both syncs CI saw: the read that then succeeds publishes one, and the context read it starts publishes the other.
- That the runner took this path is inferred. Its log shows a settings save of about 0.5 s at that point, but does not name what asked for the syncs.
- The name follows the timer, not the failure back-off (`_retry_delay`). A retry that finds the display still fresh starts no read, so nothing resets the back-off, and a name read from it would hold every quiet wait to its 15 s limit. `test_console_pending_startup_work_names_each_pending_producer` covers a retry that reads again and one that starts no read, each after a read that a held lock really refuses; the second replaces the control-bar request with a no-op, because the timing that leaves a display fresh cannot be held still.
- Textual can run a retry after a newer timer was armed. Each timer has its own token, so the late one does not hide the newer; `test_a_retry_delivered_after_its_tick_keeps_the_newer_timer` checks that.

**The last review found three more points, and checking them a fourth.** The first, second and fourth are older than this task.
- Collapsing a workspace with the mouse could select the workspace below it. The click rebuilds the rows before `NodeCollapsed` is handled, and Textual then puts the cursor on the hidden chat's old line, which another workspace owns by then. Enter, `m` and F1's "Selected" acted on that one. A collapse under a hovered row and one pushed by a refresh did the same. Textual assigns the public `cursor_line` in every rebuild, so `validate_cursor_line` now sends a hidden cursor to its topmost collapsed ancestor. That covers all three, and the check in `on_tree_node_collapsed` is gone. The handler still scrolls the collapsed workspace into view, because clearing a search can hide a chat far down the list; `test_clearing_a_search_scrolls_to_the_workspace_it_collapses` checks that. `test_a_hidden_cursor_moves_to_its_own_collapsed_workspace` covers each.
- Removing the selected chat and one above it in the same refresh selected the row after the right one, because the first removal left the line numbers stale. `_remove_node_with_cursor_fallback` now builds the rows first.
- A refused config read's retry stayed counted after the Console unmounted, because unmounting cancels the timer. Nothing asks an unmounted Console today. `retry_owed` is now a property that is false once the screen is closing. The old token also goes before the new timer is started, so a timer that cannot start leaves nothing owed.
- A refresh that collapsed a workspace and also removed its selected "Load more…" row selected another workspace, because the neighbor it picked was hidden. The same early rebuild fixes it: the cursor has left the workspace before a neighbor is picked.

The first was also seen fixed in the running app (scratch profile, tmux): with "Alpha chat 3" selected, clicking Alpha's ▾ leaves Alpha selected, and `m` opens Alpha's menu.

The User Guide also described a one-row "Selected: … · Enter open" line that the Console never draws. That sentence is gone; F1 shows the selection.

Not changed here: Space with no row selected, in a tree that was emptied and refilled, expands or collapses the last workspace. PR 4446 guards that key.

**Not done.** The two repaired files are not in the UI gate (`scripts/ui_pr_gate_census.txt`). A PR's CI runs them only when it changes them or a test module they import, so they can go stale again. Adding them costs every PR 20 mounted Console tests, and the cursor-layout file is in the same position, so that is one decision for all three. Changing `test_console_workspace_tree.py` also makes CI run `test_console_durable_progress.py`, where two cases have failed on dev since 40dc6c053a; that is separate work. `test_console_workspace_tree_performance.py::test_old_projection_baseline_is_reproducible` fails with and without this change (fixture digest).

**Evidence** (macOS, load 80-115, scratch profile, on dev 7c141bbab4 plus TASK-48976): both files, `test_console_workspace_tree.py` and `test_console_workspace_tree_cursor_layout.py` pass. The pointer test fails on the old code with `hover_line` -1, and each of the two later fixes has its own reorder test that fails without it.

**Changed files:** `Widgets/Console/console_workspace_tree.py`, `UI/Console_Modules/left_rail.py`, the two test files, `Tests/UI/test_console_workspace_tree.py` (eight new tests), `UI/Console_Modules/console_spend_projection.py` and `UI/Screens/chat_screen.py` with `Tests/UI/test_console_rail_reconciliation.py` and `Tests/UI/test_console_readiness_config_projection.py` (the retry's name), and the tree's hover line in the User Guide.
<!-- SECTION:NOTES:END -->
