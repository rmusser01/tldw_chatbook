---
id: TASK-47123
title: Leaving Personas during a single delete, a New create or a bulk-delete refresh queries a removed screen
status: To Do
assignee: []
created_date: '2026-12-14 09:45'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47109 guarded the bulk delete (and its Buddy refresh), the mode switch, the Discard guard's drains, New > Actor Pack and the Buddy archive's Open against a Personas screen that is being removed (Textual 8.2.8 drops children before `on_unmount`, and `is_mounted` never resets). Reading the same flows found more sites of the same shape that its acceptance criteria do not cover; they are found by reading, none is reproduced yet. Names are from `UI/Screens/personas_screen.py` at TASK-47109's head.
- **Single delete (fatal).** `_delete_dialog_worker` runs under `self.run_worker` with the default `exit_on_error`. In `_delete_entity`, the dictionary and lore branches look up `PersonasDictionaryDetailWidget` / `PersonasLoreDetailWidget`, the Try-It panes and the Inspector right after the awaited backend delete; the character and persona branches go through `_after_delete`, whose only staleness check is `not self.is_mounted` before `reset_speakers()` and the Inspector lookup. A delete that returns while the user leaves Personas raises `NoMatches` and ends the app.
- **New continuations' own awaits (fatal after Discard).** TASK-47109 stops a New continuation whose kind switch was cut short by the removal, and guards the Actor Pack create's two thread drains. `_begin_create_character` and `_begin_create_profile` still look up the cached editor (`is_mounted` never resets, so `_ready_center_view` returns it) and the Inspector after their own awaits (`_ensure_center_view`, the visual-identity drains, `_render_all_character_editor_thumbnails`) under the `personas-guard` worker (default `exit_on_error`), so a removal that starts at one of those awaits still ends the app.
- **Clean New path's drain.** `_run_guarded`'s clean path awaits `_drain_actor_pack_creation()` before its continuation with no removal check (TASK-47109 added one only to `_confirm_then_run`, the Discard path). It awaits only while an Actor Pack operation is running; the continuation then runs against the removed screen, under the New chooser's worker (`exit_on_error=False`, a stray "Could not start" toast) or inline in a handler.
- **Buddy import guard.** `buddy_conversion.capture_buddy_import_guard`'s `current()` still tests `screen.is_mounted`, which never resets (TASK-47109 made only `destination_current()` removal-aware). A Buddy archive picked as the user leaves gets a stray toast ("Destination changed. Start a fresh Buddy import.", or the review's own destination warning, now that `destination_current()` refuses) instead of nothing.
- **Repaint helpers after a bulk delete.** If the removal starts during the bulk delete's own repaint (`_refresh_rows_after_delete` -> `character_handler.refresh_character_list()`), the handler's loading widget lookup raises `NoMatches` (`.loading-text` on `CCPLoadingWidget`, seen in TASK-47109's red run) under the default `exit_on_error`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Leaving Personas while a confirmed single delete runs ends with the delete applied and the app running, shown by a removal-window test per branch shape (dictionary or lore, and character or persona) that fails on dev
- [ ] #2 Starting a blank Character or Persona after Discard, then leaving Personas at one of its own awaits, ends with the app running, shown by a test that fails on dev
- [ ] #3 A removal that starts during the bulk delete's row refresh ends with the app running, shown by a test that fails on dev
- [ ] #4 personas_screen.py stays within its size budget without a budget raise
<!-- AC:END -->
