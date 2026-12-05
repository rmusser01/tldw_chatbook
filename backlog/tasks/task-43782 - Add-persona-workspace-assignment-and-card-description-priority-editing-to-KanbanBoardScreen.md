---
id: TASK-43782
title: "Add persona/workspace assignment and card description/priority editing to KanbanBoardScreen"
status: Done
assignee: []
created_date: '2026-12-01 09:20'
updated_date: '2026-12-01 14:40'
labels:
- kanban
- personas
- ui
priority: medium
references:
- tldw_chatbook/UI/Kanban/kanban_card_editor.py
- tldw_chatbook/UI/Kanban/kanban_board_screen.py
- backlog/decisions/237-kanban-board-port-and-data-ownership.md
dependencies:
- TASK-43781
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
UAT on `origin/dev` (`b6af34c6f1`) showed that `KanbanBoardScreen`'s `NewCardModal` takes only a title, and nothing on a card says who it is assigned to. A user could not assign a persona to a ticket or give the ticket a description or acceptance criteria from the board.

Let a user edit a card's title, description and priority, and assign it to a local persona and a workspace, from the board. Store the assignment in the card's existing `metadata` so no schema migration is needed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users can set and edit a card's description, priority, and assigned local persona (and optional workspace) from `KanbanBoardScreen` / `CardInspector`.
- [x] #2 Assigned persona and workspace metadata persist cleanly in `tldw_chatbook_kanban.db` and render on `CardWidget` / `CardInspector` without breaking existing boards.
- [x] #3 Cards can be filtered by assigned persona in `KanbanBoardScreen`.
- [x] #4 Targeted UI and DB tests cover creating, editing, persisting, and filtering cards with persona/workspace assignment.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A (follows backlog/decisions/237-kanban-board-port-and-data-ownership.md and backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md)
Reason: Uses the existing kanban_cards.metadata_json column and LocalKanbanService.update_card without changing storage ownership or schema; the one new key is a single-letter board action per ADR-299.
```

1. Keep the assignment in `kanban_cards.metadata` under four `assigned_*` keys, preserving every other metadata key on save.
2. Show the assignee on the card and both assignment fields in the inspector; let the `/` filter match persona and workspace names.
3. Add `e` (edit) on the board, opening a card editor that follows the house dialog and form patterns.
4. Save through the board's existing mutation path, sending the version the board loaded as `expected_version` so a stale edit cannot overwrite a newer change.

## Implementation Notes

- **Approach.** `UI/Kanban/kanban_card_editor.py` holds the editor (`EditCardModal`) and the option loaders as plain functions, so the option loading is tested against the real persona and workspace stores rather than through a screen. The row-to-view mapper (`card_view`) and the metadata parser sit beside `CardView` in `board_models.py`, which is pure. The board screen gained the `e` binding, `action_edit_card`, and a save that reuses `_run_mutation`, the one path that already toasts a failure, reselects the card and refreshes.
- **Decisions.**
  - The board imports the editor only when `e` is pressed. A module-scope import put one more module on the startup path and failed CI's boot-budget guard (`MAX_PASS_ADDED_MODULES`, 559 over 558); deferring the import is ADR-097's first sanctioned response and needs no exception. Reproduced locally both ways: red with the eager import, green with the lazy one.
  - The assignment is four `metadata` keys: `assigned_persona_id`, `assigned_persona_name`, `assigned_workspace_id`, `assigned_workspace_name`. The names are cached so the card renders without a lookup; the ids are authoritative.
  - A stored persona or workspace id that no longer exists stays selectable as "(missing) …" so the editor opens and the user can reassign; the prefix is display only and is never stored as the name.
  - `ctrl+s` saves in the card editor, per ADR-299's 2026-10-03 refinement (an editing form with a visible Save button). The dialog states the key, since a modal has no footer of its own.
  - `EditCardModal` is on the modal wide-tier skip list (`Tests/UI/modal_wide_tier_registry.py`), as its model `ResponseRulesModal` is: a full-width `ds-panel` form is already wider than the 85% tier, which widens narrow modals rather than capping wide ones. A fixed base width would be a separate polish.
  - The store keeps the current priority when it receives null, so priority can be changed in the editor but not cleared. Noted rather than worked around.
- **Tests.** `Tests/UI/test_kanban_card_assignment.py` (15): rendering and filtering, `merge_assignment` and `parse_metadata`, the row mapper, option loading against real stores (archived workspaces excluded, newest persona first), a full board flow (press `e`, assign persona and workspace, save with the button, see `@persona` on the reloaded card with an unrelated metadata key intact), `ctrl+s` saving from a focused field, a stale edit refused and reported rather than applied, and static ADR-299 checks of the board's and dialogs' bindings.
- **Modified or added files.**
  - Added: `tldw_chatbook/UI/Kanban/kanban_card_editor.py`, `Tests/UI/test_kanban_card_assignment.py`.
  - Modified: `tldw_chatbook/UI/Kanban/board_models.py`, `tldw_chatbook/UI/Kanban/board_widgets.py`, `tldw_chatbook/UI/Kanban/kanban_board_screen.py`.
- **Not done here.** `NewCardModal` stays title-only so `n` stays quick; multi-assignee; a dedicated assignee column (TASK-43783 may add a run-link key to the same `metadata`).
