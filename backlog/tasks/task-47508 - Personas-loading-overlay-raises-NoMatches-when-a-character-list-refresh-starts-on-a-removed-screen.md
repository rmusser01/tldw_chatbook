---
id: TASK-47508
title: Personas loading overlay raises NoMatches when a character-list refresh starts on a removed screen
status: Done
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
- [x] #1 A character-list refresh that starts while Personas is being removed ends without NoMatches from the loading overlay, shown by a removal-window test through at least one real caller that fails on dev
- [x] #2 The loading overlay still shows and updates its text on a screen that stays
<!-- AC:END -->

## Implementation Plan

1. Probe each named caller by reading for a removal window that reaches the refresh: `_land_import` (its landing check refuses once the screen is popped, and nothing awaits between it and the refresh but `_run_guarded`'s drain, guarded since TASK-47123), `_after_character_save` (its first `is_current()` asks the editor's `display`, False once pruning starts, with no await before the final refresh), `_duplicate_selected_character` (the Discard guard's worker, after the copy's create), `_refresh_stale_actor_pack_commit` (the Actor Pack worker, after the service create, once the editor has left).
2. RED tests on the real path (mounted Personas, real workers, `Tests/UI/removal_window.py`), run on the unfixed code: Duplicate after Discard with the copy's create held, Personas popped, the overlay label and the preview gone, then released; a character Actor Pack whose create returns after the editor left (the stale-commit refresh). Each asserts the persisted work landed, no worker ERROR, outcome toasts exactly once, the app running. AC#2: the overlay shows, updates (stop with another operation still active) and hides on a screen that stays.
3. Fix at the root: `CCPLoadingWidget` skips its `.loading-text` lookup while it is being removed (`self._pruning or self._closing`), in `update_text`, which `start_loading` now goes through; one guard covers every `with_loading` caller and `LoadingManager.stop_loading`'s update. Then a removal check in `_duplicate_selected_character` before `_select_character` (the refresh now returns, so its next step would query the dropped panes: TASK-47109's lesson), offset line-for-line by an extraction from `personas_screen.py` into a non-`BUNDLE_MODULES` Persona helper module.
4. Verify: new + neighbouring suites CI-like, one-guard mutations, census + floor, ratchets, whole `Tests/Architecture` serially CI-like if code moved, ruff F + ruff gate, worker contract, preflight, the light-job selection.

## Implementation Notes

The loading overlay no longer looks up its label once it is being removed, so a character-list refresh that starts on a Personas screen being removed runs to the end instead of raising `NoMatches`; the one caller whose next step queries the DOM (the Duplicate) now stops there too. Every persisted change still lands.

- **Root fix.** `CCPLoadingWidget.update_text` returns before its `.loading-text` lookup while `self._pruning or self._closing` (Textual marks the whole subtree `_pruning` synchronously when the screen is removed, before any child leaves); `start_loading` now updates its text through `update_text` (the same two statements on a screen that stays). That covers every `with_loading` caller (the wrapped `refresh_character_list` is the only one the Personas screen enhances) and `LoadingManager.stop_loading`'s text update when another operation is still active. Only the label update is skipped; the refresh still reads, and its own render paths were already removal-aware (`_library_render_snapshot_is_current`, TASK-47123).
- **Duplicate (`_duplicate_selected_character`).** With the overlay fixed, the refresh returned and the copy's `_select_character` raised `NoMatches('PersonasPreviewPane')` (TASK-47109's lesson: a quiet return moves the crash to the caller's next step). It now skips the select when Personas is being removed; the copy has already landed and shows in the list next time. No toast, as on dev (the selection was the feedback).
- **The four named callers, traced.** Two reach the window and are pinned: the Duplicate (Discard guard's worker, `exit_on_error`) and `_refresh_stale_actor_pack_commit` (Actor Pack worker; reachable by a raw pop only, since app navigation joins that worker as a save owner; it still says "Actor Pack created in background." once). Two cannot: `_land_import`'s landing check asks `self.app.screen is self`, False from the pop on, and nothing awaits between it and the refresh except `_run_guarded`'s drain (guarded by TASK-47123); `_after_character_save` runs only while `_character_save_authority_is_current` holds, which asks the editor's `display`, False for a `_pruning` node. A temporary probe (a character save held in its persist, Personas popped in the window, the unfixed overlay; removed after) confirmed it: the save landed, `_after_character_save` never ran, no refresh started after the leave, no toast, worker SUCCESS.
- **Offset, own commit, behaviour-neutral.** The Duplicate's create-payload literal moves unchanged to `UI/Persona_Modules/character_avatar_helpers._character_duplicate_payload` (already imported by the screen; not a `BUNDLE_MODULES` module; no persistence writer): -16; the check is +1. Ratchet row 17,132 -> 17,117 (exact), in the fix commit.
- **Files.** `tldw_chatbook/UI/CCP_Modules/ccp_loading_indicators.py`, `tldw_chatbook/UI/Screens/personas_screen.py`, `tldw_chatbook/UI/Persona_Modules/character_avatar_helpers.py`, `Tests/UI/test_personas_workbench.py`, `Tests/UI/test_actor_pack_creation_workflow.py`, `Tests/Architecture/test_module_size_ratchet.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`, `Docs/User_Guide/roleplay-chat-dictionaries.md` (a character copy is still made after switching screens, not opened), `backlog/docs/lessons-textual-ui-verification.md`.

**Evidence (run.sh, `RUN_NO_CONFIG_PATH=1`, base 167abf7908).** M0 is the extraction commit alone (acd10fbb05).
- AC#1 `Tests/UI/test_personas_workbench.py::test_leaving_while_a_duplicate_is_created_after_discard_keeps_the_copy` and `Tests/UI/test_actor_pack_creation_workflow.py::test_a_pack_committed_while_personas_is_removed_reports_it_once`: on 167abf7908 and on M0 both end with worker ERROR `NoMatches("No nodes match '.loading-text' on CCPLoadingWidget()")`; green after the fix. Each also asserts the work landed (the copy `Detective Sam (copy)` created; the pack service called once), no stray toast (the pack's "Actor Pack created in background." exactly once), the app running.
- AC#2 `test_the_loading_overlay_shows_updates_and_hides_on_a_staying_screen` (a refresh over another operation shows "Refreshing character list...", goes back to the other's text when it ends, hides when none is left): green before and after, as a still-works pin.
- One-guard mutations (each restored, `cmp` clean): overlay check removed -> both removal tests fail at `.loading-text`; Duplicate check removed -> the Duplicate test fails at `NoMatches('PersonasPreviewPane')`; an always-true overlay check -> the AC#2 test fails (`'Loading...' == 'Importing...'`).
- The 3 new cases: 3 repeated `-n 4` runs, 3 passed each (each case under 2 s).
- Neighbours, CI-like (`-n 4`): whole `test_personas_workbench.py`, `test_actor_pack_creation_workflow.py`, `test_roleplay_hostile_text_surfaces.py`, `test_buddy_character_review.py`: 585 passed, 1 failed, `TestWorkbenchShell::test_resize_sync_skips_work_when_compact_state_is_unchanged`, a base red (TASK-47109; fails the same with the three product files at 167abf7908, restored after).
- Whole `Tests/Architecture` serially, CI-like (code moved): 1611 passed, 5 skipped, 1 failed, the base red `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` (1311 against 1310, as TASK-47109 and TASK-47123 recorded). personas_screen.py measures 17,117 against its lowered row of 17,117.
- Light-job selection (`smoke_select_base.py 167abf7908`, 49 targets; the size ratchet ran in the serial `Tests/Architecture`): 48 targets, 398 passed, 0 failed.
- Gates: `ruff check --select F` clean on every changed file; `Tests/lint/ruff_gate.py` exit 0; `Tests/CI` + `Tests/Docs/test_user_guide_contract.py` (`-n 4`): 2478 passed, 2 skipped; `scripts/check_textual_worker_contract.py`: none new; `./scripts/preflight.sh`: all derived-artifact checks passed (census 3240, floor 3240).
