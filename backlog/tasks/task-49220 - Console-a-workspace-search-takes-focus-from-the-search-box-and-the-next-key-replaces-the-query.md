---
id: TASK-49220
title: >-
  Console: a workspace search takes focus from the search box, and the next key
  replaces the query
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 18:45'
labels:
  - console
  - left-rail
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two older bugs make the Console's 'Search workspaces' box lose typing. Typing 'kay', pausing past the search debounce and typing 'ak' leaves 'ak' (the part of TASK-38010 a user meets first). And when the workspace tree has a cursor row and a search leaves it empty, focus goes to the Workspaces toggle even though the tree never had it, so later keys go elsewhere. That also takes focus from a user who has already moved on to the composer.

A key pressed while a search rebuilds the section is lost as well: the box is removed and replaced, and in between focus sits on the Workspaces toggle. In the same section, Space with no tree row selected opens or closes the last workspace.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A key typed after the results for 'Search workspaces' land extends the query, with focus still in the box
- [x] #2 A search that empties the workspace tree leaves focus in the box, or in the composer if the user moved there before the results landed
- [x] #3 When the tree has focus and a selected row and becomes empty, focus still goes to the Workspaces toggle, also when the tree lost focus before the rail handled the request
- [x] #4 A search never replaces the box or moves focus while the user types in it
- [x] #5 Space on the workspace tree does nothing when no row is selected
- [x] #6 Mounted tests with the real search box fail without each fix and pass with it
- [x] #7 Rows added to a rail section while it is collapsed are fully visible when it reopens, whichever order the layout and the height fit run in
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace focus when the tree posts its recovery request and when the rail handles it.
2. Write the failing mounted tests.
3. Keep the mounted search input across tray rebuilds, as TASK-33622.6 does for the Conversations filter, and set `select_on_focus=False`.
4. Post the recovery request only while the tree holds focus.
5. Ignore Space on the tree when it has no cursor row (reported by the review of PR 4416).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Typing.** The Workspaces tray now keeps its mounted search input across a rebuild, through the TASK-33622.6 mechanism the Conversations filter uses. Focus never leaves the box while a search lands, so no key can go to a button or a screen binding. `select_on_focus=False` covers focus that comes back later: the next key extends the query. The query written into an unfocused box keeps the caret at its end; the Conversations filter shares that code. This completes TASK-38010.

**Focus.** `ConsoleWorkspaceTree` posts its recovery request only while it holds focus. The check is in the tree, not in the rail's handler: a trace showed focus already on Textual's reset target when the handler ran, and an emptied tree that has been blurred would have lost a real recovery. A tree whose focus Textual has parked because the terminal window is in the background counts as holding it.

**Space.** With no cursor row, Textual toggled `_tree_lines[-1]`, the last workspace. The tree now ignores it.

**Height after a collapsed rebuild.** A rebuild that keeps the box makes the tray's height fit wait for the next layout. For a tray rebuilt while its section was collapsed, that layout could run before the fit did, and the fit then waited for one that never came. A tray with an explicit height from an earlier fit stayed short and clipped its last rows. The fit now waits only while a shown row has no layout. The Conversations tray had the same gap since TASK-33622.6 and shares the fix. The test forces the order and the explicit height; neither was seen in the running app.

**Tests.** `Tests/UI/test_console_workspace_search_typing.py`, and a Space test in `test_console_workspace_tree.py`. Two tests there now focus the tree first, as a real mouse press does. Each fix was removed in turn and its tests failed. The test for a tree blurred before the rail answers is a guard that also passes without them, as do the order and height checks for the rows around the box.

**Not changed by this work.** On the merge base 4588596edd (2026-12-25) these fail the same way in a local run: two tooltip tests in `test_console_workspace_tree_cursor_layout.py`, three in `test_console_rail_reflow_hover_budget.py`, `test_old_projection_baseline_is_reproducible`, two archive tests (`test_console_workspace_tray_shutdown_rebuild.py`, `test_console_workspace_lifecycle.py`) and `test_switcher_modal_is_keyboard_operable`. `test_content_and_allocation_changes_clamp_and_reconcile_state` (`test_console_bounded_section.py`, code this work does not touch) failed twice in grouped runs on the loaded machine and passes alone on both sides.

**User Guide.** The 'Search workspaces' row in `Docs/User_Guide/console/sessions-tabs-workspaces.md` now says that the box keeps your text, its case and the cursor while results update.
<!-- SECTION:NOTES:END -->
