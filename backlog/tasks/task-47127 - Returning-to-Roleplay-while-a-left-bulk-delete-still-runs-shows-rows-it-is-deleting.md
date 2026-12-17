---
id: TASK-47127
title: Returning to Roleplay while a left bulk delete still runs shows rows it is deleting
status: To Do
assignee: []
created_date: '2026-12-14 11:00'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47109 made a confirmed bulk delete finish after the user leaves Roleplay. The worker shields its delete task and drains it when the old `PersonasScreen`'s Unmount cancels it, and the deletes then run with that screen gone. Personas is not a reusable route, so returning mounts a new `PersonasScreen`, whose list loads from the database straight away. If the drained deletes are still running then, the new list shows rows that are about to be deleted, and nothing refreshes it once they are gone. The old worker repaints nothing (its screen is removed, by design), and no app-level signal reaches the new screen: `CharacterCardChanged` (`TldwCli.on_character_card_changed` -> `PersonasScreen._on_character_card_changed`) only reloads the open card when it is selected. Until the next reload (a search, a sort, a mode switch), the user sees deleted items, and opening one fails to load.

Trace (names from `UI/Screens/personas_screen.py` at TASK-47109's head): `_delete_marked_worker` -> the shielded `delete_marked()` task, drained in the `except asyncio.CancelledError` branch -> `_delete_marked_backend` per mark. No call after the loop reaches the screen that is now shown.

Candidate fix, to be decided in the task: when the drained task finishes and its own screen is leaving or gone, find the `PersonasScreen` in `app.screen_stack`, if there is one, and reload its list for the deleted kind. `_reload_active_library()` covers only Characters and Personas; dictionaries and lore books need `_render_dictionary_rows` / `_render_lore_rows`, and only when that screen shows that kind.

**Same family: a character Duplicate (added by TASK-47508 review r2).** TASK-47508 made a started character Duplicate finish after the user leaves Roleplay: `_duplicate_selected_character` runs `_copy_selected_character` through `character_avatar_helpers._finish_shielded`, which drains it when the old screen's Unmount cancels the `personas-guard` worker (or, on a clean draft, the copy simply runs on in the old screen's message handler). The create lands, and the copy's `character_handler.refresh_character_list()` then runs against the old, removed screen: `refresh_character_library_list` finds no `PersonasLibraryPane` there, and `_reload_character_page`'s render is refused by `_library_render_snapshot_is_current` (a screen being removed is stale, TASK-47123). Nothing reaches a new `PersonasScreen` that mounted in the meantime, so a quick return lists the characters without the copy until the next reload (a search, a sort, a kind switch). The candidate fix above covers it too (Characters, when the shown screen is in Characters mode).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Returning to Roleplay while a left bulk delete still runs shows none of its deleted rows once the delete finishes, shown by a test that holds a delete, leaves, returns and releases it, and that fails on dev
- [ ] #2 A bulk delete that finishes while no Roleplay screen is shown leaves nothing pending, and the next visit lists the result
- [ ] #3 Returning to Roleplay while a left character Duplicate still runs lists the copy once it lands, shown by a test that holds the copy, leaves, returns and releases it, and that fails on dev
<!-- AC:END -->
