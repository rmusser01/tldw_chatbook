---
id: TASK-54371
title: Keep the place in the Roleplay list after every lore book and dictionary write
status: Done
assignee: []
created_date: '2026-12-28 07:40'
updated_date: '2026-12-28 09:40'
labels:
  - roleplay
  - lore
  - dictionaries
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the Roleplay screen a save, toggle, duplicate, revert or delete of a lore book or chat dictionary makes the items list jump: the rows in view change, the cursor moves to the open item, and a dictionary list with more than 200 loaded rows shrinks to the first 200. Someone working through a long list has to find their place again after every change. Character writes already keep the place, and the Roleplay library frame design (section 1.5.6 "Writes") asks it of every Roleplay write.

Found by reading the code while working on TASK-50587.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a settings save, an entry change, an on/off switch, a revert or a delete of a lore book or dictionary, the cursor and the rows in view are where they were, also when the cursor is scrolled out of view; only a cursor in view on an item that the write renames follows it to its new place
- [x] #2 A created or duplicated item opens with the cursor on it, and the rows in view move only as far as needed to show it
- [x] #3 A dictionary list with more than 200 loaded rows keeps them loaded after a write
- [x] #4 A kind switch, a new search and Retry do not take over the place of the list they replace
- [x] #5 An import that would be selected, but is not because the user did something newer meanwhile, leaves (with no search on) a lore book or dictionary list where it was
- [x] #6 Tests that fail without the fix cover lore books and dictionaries
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each write on the mounted screen, on a list scrolled away from its cursor and from the top.
2. Let the lore and dictionary reloads always start from the anchor of the list on screen. The existing check that the rows on screen are the same list keeps kind switches and searches out of it.
3. Remove the calls after each reload that move the cursor to the open item and back.
4. Check the import landing's own reloads.
5. Cover the paths that show another list with tests; update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Every reload of the lore book and dictionary lists now starts from the place of the list on screen. `keep_place`, the option PR 4517 added for one import path, is gone: `_render_lore_rows` and `_render_dictionary_rows` always ask `_anchor_in_place`, which gives no place when the rows on screen are another list's. So a kind switch, a search and Retry still start at the top.

- Removed the calls after each reload that put the cursor back on the open item (entry change, lore switch, revert, both `space` toggles), and `highlight_row`/`highlight`, which only undid them.
- `_reload_saved_dictionary` (new, in `persona_row_refresh.py`) covers a save or revert that renames the open dictionary past the loaded rows: a cursor in view on it follows it there, unless the user moved it meanwhile. Lore books are all read, so their reload already does this.
- `ListAnchor` now holds all loaded row ids instead of only the first one in view. So a first row that the write itself renames no longer takes the view along, and the cursor of a deleted row goes to the next row left, also after a bulk delete above it. A hidden list counts its cursor as in view. Characters use the same class and get this too.
- A repaint of a few rows (the open marker moving) also restores the exact scroll line now. It rounded down to a whole row, which moved the view by one line after a create or duplicate. `list_anchor` moved from the pane to the item list for that.
- A created or duplicated item still opens and takes the cursor; the list scrolls only as far as needed to show it.
- The import landing needed no code of its own; its reloads use the same functions.

Limits: with a search on, an import landing that is overtaken shows the restored search from its top, as for characters. A dictionary list with more than 1000 loaded rows shrinks to 1000 on a write, because its service caps a read there (marked `ponytail:`). If a write swaps the first row in view with the one just above it, the view starts one row lower: from the list alone the two cases look the same.

Verified on 2026-12-28 against `dev` at d8a2a5b27f, then rebased onto 23ffd361bd, where the related suites ran again:

- Fail on `dev`, pass here: every in-place write, create and duplicate, the 230 dictionaries, and the overtaken import landing for both kinds. The tests for the review findings (renamed first row, moved cursor, bulk delete, hidden list) failed on this branch before their fix.
- Pass on both, and guard what already worked: another list starts at its top, and a cursor in view follows a renamed item.
- In the app, in a scratch profile with 60 lore books and 230 dictionaries (before the review fixes): toggles, a save, a delete, a duplicate and a rename behaved as described; one toggle on `dev` threw the list back to its top.

Changed: `persona_row_refresh.py`, `persona_save_completion.py`, `personas_screen.py` (18 lines shorter), `personas_library_pane.py`, `roleplay_item_list.py`, `roleplay_list_window_state.py`. Tests: `test_roleplay_writes_keep_place.py` (new), `test_roleplay_import_app.py`, `test_roleplay_item_list.py`. Docs: `Docs/User_Guide/roleplay-chat-dictionaries.md`.
<!-- SECTION:NOTES:END -->
