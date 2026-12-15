---
id: TASK-47508
title: Personas loading overlay raises NoMatches when a character-list refresh starts on a removed screen
status: To Do
assignee: []
created_date: '2026-12-14 16:40'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47123 (the bulk delete's case is fixed and pinned there; the others are found by reading, not reproduced). `setup_ccp_enhancements` wraps `CCPCharacterHandler.refresh_character_list` in `with_loading`, whose `LoadingManager.start_loading` calls `CCPLoadingWidget.start_loading`, which looks up its own `.loading-text` child before the refresh's first await. On a Personas screen that is being removed (Textual 8.2.8 drops children before `on_unmount`; `is_mounted` never resets) that lookup raises `NoMatches`, and the wrapper re-raises it past the refresh's own `except Exception`. `LoadingManager.stop_loading` does the same lookup (`update_text`) when another loading operation is still active. TASK-47123 measured it: on the TASK-47109 head a bulk delete resumed mid-repaint ended the app with `NoMatches('.loading-text' on CCPLoadingWidget)`; a removal that starts later, inside the refresh's read, passed. Callers that await `refresh_character_list()` after their own awaits without a removal check or an enclosing `except Exception` (names from `personas_screen.py` at TASK-47123's head): `_duplicate_selected_character` (reached through `_run_guarded`, so under the Discard guard's worker after a Discard), `_land_import`, `_refresh_stale_actor_pack_commit`, and `_after_character_save`'s final refresh. A fix in the loading widget (a removed overlay skips its text update) would cover every caller at once.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A character-list refresh that starts while Personas is being removed ends without NoMatches from the loading overlay, shown by a removal-window test through at least one real caller that fails on dev
- [ ] #2 The loading overlay still shows and updates its text on a screen that stays
<!-- AC:END -->
