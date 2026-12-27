---
id: TASK-50587
title: Show an import that was not selected in the Roleplay list
status: Done
assignee: []
created_date: '2026-12-26 10:27'
updated_date: '2026-12-26 16:15'
labels:
  - roleplay
  - import
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the Roleplay screen an import is selected only when the user did nothing newer while it ran. Otherwise the selection stays and a toast says where the import went, such as "Imported Wren · in Characters". The import is saved, but its row is not in the list the user is looking at until something else reloads that list, so the toast points at a row that is not there.

Found by reading the code while reviewing TASK-49943.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a character, lore book or chat dictionary import that was not selected, its row is in that kind's list if the list is showing
- [x] #2 With a search or tag on, the row appears only if it matches
- [x] #3 The selection, the cursor, the rows in view, an unsaved draft, a typed search and the keyboard focus stay as they were, also in a scrolled list with more than one window loaded
- [x] #4 Tests that fail without the fix cover all three kinds
- [x] #5 The User Guide says what happens to the list
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the missing row for each kind on the mounted screen, with a row picked and with the cursor moved while the import runs.
2. Reload the list on screen when the landing does not select, through the reload that deletes already use (`_refresh_kind_rows`), and only for a list that can hold the import.
3. Reload from the anchor (spec 1.5.6 "Writes") for lore books and chat dictionaries too, and make the anchor find the first row in view by id, so a row added above it does not shift the view.
4. Cover the kinds, a scrolled list, a draft, a typed search and the New chooser with tests; update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
An import that is not selected now puts its row into the list on screen. Characters, lore books and chat dictionaries were all affected: `_land_import` returned before anything reloaded the list.

- **Reload.** `_land_import` now runs the reload that deletes already use (`_list_unselected_import`, then `_refresh_kind_rows`). It skips a list of another kind, a screen that was left meanwhile, and the server's characters, since they cannot hold a card saved here.
- **Keeping the view.** The anchor held the first row in view as an index, so a row added above it moved the view by one. It now holds that row's id and cut line, and whether the cursor was in view, so a list scrolled away from its cursor is not pulled back. Character saves and deletes use the same anchor and gain this too.
- **Last row.** A character list that was loaded to its end is loaded to its end again. Before, a row added above pushed the last row out when a whole number of windows was loaded, and the cursor with it.
- **Lore books and dictionaries** had no anchor. They get one for this path only (`keep_place`); the dictionary read then covers every loaded row, not just the first 200. Their saves, creates and deletes are unchanged. The lore reload now also updates the count in the screen's header, which used to wait for a selection.
- **Moving meanwhile.** The anchor is taken again when the read has finished. It is taken only from rows of the same list: a place in the list that a typed search replaces means nothing in the new one.

`personas_screen.py` keeps dev's 17,243 lines: four open PRs with auto-merge on change that file too, and two of them set its size limit to exactly the size they expect.

Limit: the dictionary service returns at most 1,000 rows per read, so a list with more loaded shrinks to 1,000 on this reload.

Files: `UI/Screens/personas_screen.py`, `UI/Persona_Modules/persona_row_refresh.py`, `UI/Persona_Modules/roleplay_list_window_state.py`, `Widgets/Persona_Widgets/personas_library_pane.py`, `Widgets/Persona_Widgets/roleplay_item_list.py`; tests in `Tests/UI/test_roleplay_import_app.py`, `test_roleplay_item_list.py`, `test_roleplay_item_list_app.py` and `test_roleplay_hostile_names.py`; two User Guide pages.

Checked live on 2026-12-26 against dev `a475cb983f`, side by side with this branch, on scratch profiles: with a half-typed draft open (character) and with another row picked while a 6,000-entry file imported (lore book, dictionary), dev's list stayed without the row and this branch's list had it, with the draft and the selection unchanged.

Tests on 2026-12-26: 34 cases are new or changed, all green here; on dev `a475cb983f` 23 of them fail, 8 pass as controls and 3 test new functions. Each of seven deliberately broken versions of the change is caught. In the neighbouring suites 3,113 tests pass and 22 are red; run again beside dev `183d6a5712`, 19 of those are red on dev too with the same errors and 3 pass on both.

One neighbouring test is repaired here, because it read the marks bar before the bar had repainted (dev has the same gap): `test_escape_in_the_list_clears_the_search_then_the_marks`.
<!-- SECTION:NOTES:END -->
