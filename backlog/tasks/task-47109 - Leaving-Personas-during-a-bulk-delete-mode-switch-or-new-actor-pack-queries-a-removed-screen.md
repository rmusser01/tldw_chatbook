---
id: TASK-47109
title: Leaving Personas during a bulk delete, mode switch or new actor pack queries a removed screen
status: Done
assignee: []
created_date: '2026-12-14 05:50'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found two Personas workers that query the screen's children after an await, with no check that the screen is being removed (Textual 8.2.8 drops children before `on_unmount`, and `is_mounted` never resets). Line numbers are from the TASK-47106 branch (base dbac09a11f).
- **Fatal.** `UI/Screens/personas_screen.py` `_delete_marked_worker` (def 15510) runs under `self.run_worker` (15497) with the default `exit_on_error`. It deletes each marked item with awaited backend calls (15528), then repaints. If the user navigates away meanwhile, the screen is removed: Personas is not a reusable route, and `confirm_navigation` joins only save owners (`roleplay_draft_guard.py:204-226`). The repaint then raises `NoMatches` and ends the app.
- **Non-fatal.** `_apply_mode` (4661, a worker at 1186 with `exit_on_error=False`) has no removal check after the DOM awaits at 4745 and 4757, before its lookups at 4761, 4762 and 4790.
- **Fatal after Discard.** `_begin_create_actor_pack` (8035), reached through `_run_new_choice` → `_run_guarded`, is not joined by navigation on a clean draft. If it resumes in the window after `_drain_to_thread` (8054), it reaches `_ensure_center_view` / `query_one(PersonasInspectorPane)` (8120). On the clean path (`personas-io`, `exit_on_error=False`) that gives a stray "Could not start" toast. On the post-Discard path (`personas-guard`, default `exit_on_error`) it ends the app.

`personas_screen.py` is exactly at its module size budget, so the guards need an offsetting extraction (a budget raise needs owner sign-off under ADR-097).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Personas while a confirmed bulk delete runs ends with the deletes applied and the app running, shown by a real-path test (backend delete held, screen popped) that fails on dev
- [x] #2 A mode switch finishing after Personas is left paints nothing and logs no error, shown by a test that fails on dev
- [x] #3 Starting a new actor pack after Discard, then leaving Personas, ends with the app running, shown by a test that fails on dev
- [x] #4 personas_screen.py stays within its size budget without a budget raise
<!-- AC:END -->

## Implementation Plan

1. Offset first, as its own behavior-neutral commit: move the three module-level Actor Pack helpers (`_normalize_actor_pack_destination`, `_actor_pack_export_filename`, `_actor_pack_import_error_copy`) from `personas_screen.py` into `UI/Persona_Modules/character_avatar_helpers.py`, beside `_actor_pack_portrait_name`; the screen re-imports them, so `Tests/UI/test_actor_pack_export_workflow.py` and `Tests/Architecture/test_backup_owner_inventory.py` keep importing them from the screen. Lower the module-size ratchet row to the new measurement.
2. RED tests on the real path (mounted `PersonasScreen`, real workers, `Tests/UI/removal_window.py`), each run against the unfixed code:
   - AC#1: two marked characters, the first backend delete held in its thread, the screen popped; once inside the removal window, once after the removal finished (Unmount cancels the screen's worker, which on dev drops the second delete).
   - AC#2: the voice-profile handoff worker (`_apply_mode("characters")`) held at each of its two named awaits, the screen popped in the window.
   - AC#3: a dirty draft, New > Persona Actor Pack, Discard, the portrait list held in its thread, the screen popped in the window.
3. Fix: `if self._pruning or self._closing` guards (TASK-47106's pattern) after `_apply_mode`'s preview reset, in both of `_begin_create_actor_pack`'s post-drain currency checks, at the top of `_sync_title_and_console_actions` (the tail of every guarded continuation), and before the bulk delete's repaint. The bulk delete's backend loop runs shielded and is drained if Unmount cancels the worker, so a confirmed delete always finishes; only the repaint is skipped.
4. Verify: new + neighbouring Personas suites, census/ratchet tests, ruff F + ruff gate, preflight.

## Implementation Notes

Each of the task's three workers now stops repainting once Personas is being removed (`self._pruning or self._closing`, TASK-47106's pattern). The bulk delete's backend loop can no longer be cut short by leaving.

- **Bulk delete (`_delete_marked_worker`).** The per-item loop runs as a task the worker shields. If the screen's Unmount cancels the worker, the worker waits for that task, then re-raises, so every confirmed delete is applied. After the loop the worker returns before the selection cleanup, row refresh and toast when the screen is leaving. Making the worker app-owned would also have survived the cancel, but `settle()` and the existing bulk-delete tests wait only for screen-owned workers, so it stays on the screen.
- **Mode switch (`_apply_mode`).** One check after `await self.preview.reset("")` covers both named awaits (`library.show_loading()` and the preview reset). `conversations.reset()` and `preview.reset()` already tolerate `QueryError`, so the first unsafe lookup is `reset_speakers()`. Because the check is inside `_apply_mode`, it covers every caller, including the post-Discard continuation.
- **New > Actor Pack (`_begin_create_actor_pack`, `_run_new_choice`).** Both post-drain currency checks also refuse while the screen is leaving. The second check stops the crash (the cached editor: `is_mounted` never resets). The first stops further work: no portrait validation runs, and no "unavailable" toast appears, after the user has left. Deviation from the plan, found while testing: `_run_new_choice`'s continuation now returns when `_apply_mode` stopped for a removal. Without that, the newly guarded switch fell through into `begin()`, and a Character Actor Pack picked from another mode crashed in the cached character editor instead (AC#3, reached through a kind switch). Also a deviation: the planned guard at the top of `_sync_title_and_console_actions` was not needed. Its lookups already tolerate a missing node, and no test failed without it.
- **Offset (AC#4), own commit, behaviour-neutral.** The three Actor Pack path/copy helpers moved unchanged to `UI/Persona_Modules/character_avatar_helpers.py` (beside `_actor_pack_portrait_name`), re-imported by the screen: -47 lines; the guards are +21. The ratchet row drops once, 17,191 -> 17,165 (exact), and never rises between the two commits.
- **User Guide.** `Docs/User_Guide/roleplay-chat-dictionaries.md` ("Deleting"): a confirmed bulk delete finishes even if you leave Roleplay.
- **Files.** `tldw_chatbook/UI/Screens/personas_screen.py`, `tldw_chatbook/UI/Persona_Modules/character_avatar_helpers.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/UI/test_personas_workbench.py`, `Tests/UI/test_actor_pack_creation_workflow.py`, `Docs/User_Guide/roleplay-chat-dictionaries.md`, `Docs/security/production-diagnostic-inventory.json` (re-pinned digest), `backlog/docs/lessons-testing-evidence.md` (a guard that returns quietly moved the crash into its caller's next step).
- **Follow-up.** TASK-47123 (found by reading, not reproduced): the single delete (`_delete_entity` / `_after_delete`), the New continuations' own short awaits, and a removal that starts during the bulk delete's row refresh.

**Evidence (run.sh, branch base c44b958915).** Each new test was run against the unfixed screen (M0: the extraction commit only) and against one-guard mutations (M1-M6), each restored and checked with `cmp`.
- AC#1 `Tests/UI/test_personas_workbench.py::TestBulkLibraryActions::test_leaving_mid_bulk_delete_applies_every_delete_and_keeps_the_app`. M0: `[inside_the_removal]` worker ERROR `NoMatches('.loading-text' on CCPLoadingWidget)` (the app ends); `[after_the_removal]` "the second delete never ran" (Unmount's cancel dropped mark 2). Fixed: both pass. M4 (no repaint guard) fails `[inside_the_removal]` only; M5 (no drain) fails `[after_the_removal]` only.
- AC#2 `Tests/UI/test_personas_workbench.py::test_a_mode_switch_resuming_after_personas_is_left_paints_nothing[show_loading|preview_reset]`. M0: worker ERROR `NoMatches('PersonasPreviewPane')`. Fixed: SUCCESS, no `_show_center` while pruning. M1 fails both.
- AC#3 `Tests/UI/test_actor_pack_creation_workflow.py::test_leaving_after_discard_while_portraits_load_keeps_the_app[list|validation]` and `::test_leaving_during_the_kind_switch_after_discard_keeps_the_app`. M0: all 3 fail with the guard worker ERROR (`NoMatches` on the cached editor's `#personas-editor-description`, and on the preview). M2 fails `[list]` (a portrait validation starts after leaving), M3 fails `[validation]`, M6 (no continuation check) fails the kind-switch test with `NoMatches('#personas-char-editor-style-readout')`. These tests carry `bootstrap_profile`: the rest of that file fails at setup under run.sh with `RecoveryRequired: raw_source_selection_changed` (17 tests, the same ids on the base).
- All 7 new cases: 7/7 red at M0, 7/7 green fixed, and 5 of 5 repeated `-n 4` runs green.
- Wide run (personas_workbench, roleplay_item_list(_app), roleplay_hostile_names, actor_pack_creation/export, roleplay_journeys, personas_pending_save_drafts, roleplay_quit_guard): 994 passed. Every failure is shared with the base: the 17 actor-pack `RecoveryRequired` setups (identical ids on the base), `TestWorkbenchShell::test_resize_sync_skips_work_when_compact_state_is_unchanged` (fails on the base product files too), and quit-guard setup timeouts ("the character editor to load the saved card") that move between runs on both sides. `test_ctrl_q_over_a_dirty_draft_asks_and_stay_keeps_every_draft` alone passed 3 of 3 on the branch and 3 of 3 on the base.
- AC#4: `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `test_library_modules_size_ratchet.py` and `Tests/Docs/test_user_guide_contract.py` (serial): 310 passed. personas_screen.py measures 17,165.
- Gates: `ruff check --select F` clean on the changed files; `Tests/lint/ruff_gate.py` exit 0; `scripts/check_textual_worker_contract.py` exit 0 ("none new"). The diagnostic inventory changed only the screen's digest (186 -> 186 calls; `--statements`: 1 warning re-indented, text unchanged, the bulk-delete failure log now in `delete_marked`), re-pinned with `--write`.
- `Tests/Architecture` (`-n 4`): 1,611 passed, 5 skipped, 1 failed. The failure, `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` (1,311 against a pin of 1,310), fails identically on the base product files. `./scripts/preflight.sh`: all derived-artifact checks passed.
