---
id: TASK-48415
title: Enrol the Personas UI test files that the config guard stops before their assertions
status: Done
assignee:
  - '@claude'
created_date: '2026-12-23 16:45'
labels:
  - tests
  - personas
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Many Personas/Roleplay test files under `Tests/UI` fail on dev with `RecoveryRequired: raw_source_selection_changed` before they reach the code they test, so they hide real results.

Every Personas screen mounts `AppFooterStatus`, whose `_build_tamagotchi` reads `[tamagotchi]` through `get_cli_setting`. The config participant is bound to the profile chosen at collection, while the per-test sandbox points `TLDW_CONFIG_PATH` somewhere else, so the guard rightly refuses the read. Files that mount a real screen are meant to keep the collection-time profile through the `bootstrap_profile` marker; these files never got it.

TASK-47513 already covers one of them (`test_personas_dictionaries.py`) and also asks for a CI lane, which this task does not add.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No test in the Personas/Roleplay files under Tests/UI fails with raw_source_selection_changed when its file is run on its own
- [x] #2 The guard and the shared test sandbox in Tests/conftest.py are unchanged
- [x] #3 Every failure the guard was hiding is listed with what it asserts
- [x] #4 Stale setup or expectations that keep an enrolled file red are corrected in the test, without changing product code
- [x] #5 The change merges without conflict into the heads of PR 4033 and PR 4149
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run every unmarked Personas/Roleplay file on clean origin/dev, each in its own process and scratch HOME, and record which hit the guard.
2. Run those files again with a throwaway plugin that adds the marker, to see what is left.
3. Add the module-level marker to the affected files, one line each.
4. Run the affected files again without the plugin, compare, and test the merge with both open PRs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Measured on dev acb876154a (2026-12-23), each file in its own process with a scratch HOME and basetemp, machine load 90-220.

**Cause.** As described above; the refusal is `raw_participants.py` `_register_raw_participant`. It does not depend on a scratch HOME: with no preset config path or XDG variables the same tests fail the same way. No active CI lane lists these files (the whole-tree Nightly Deep workflow was switched off on GitHub, `disabled_manually`, when checked on 2026-12-23), so CI stayed green. Of 46 Personas/Roleplay files run plain, 11 hit the guard.

**Enrolled** (guard refusals before): module marker on `dictionaries` (70), `workbench_state` (12), `deferred_center_views` (9), `persona_visual_identity_pack` (9), `character_world_books_screen` (7), `center_canvas_layout` (6), `editor_save_in_place` (4), `library_scale` (4) and `character_attach` (2); per-test marker on three tests each in `character_editor_avatar` and `test_persona_policy_rules_editor`, whose other tests need no real screen. `test_console_roleplay_resume_navigation.py` already had the marker. `Tests/conftest.py` and the guard are unchanged.

`workbench_state`'s restart test points `TLDW_CONFIG_PATH` at its own file, so the marker cannot help it; it now uses `select_config_source`.

**Hidden failures, corrected in the test:**
- `workbench_state` restart: the Inspector's close now goes through `BuddyManagementCoordinator`, which asks the app for `ensure_persona_buddy_controller()`. The harness returned a mock, so nothing was saved.
- `workbench_state` provider readout, greeting and late-load restores: they checked after one pause, before the restore had replayed the turns. They now wait for the pending restore to clear.
- `persona_visual_identity_pack` duplicate save: it stubbed `_drain_to_thread` before opening the editor, which now uses it, so the test hung until the 300 s timeout.
- `deferred_center_views` stack order: the expected list lacked `personas-character-link-recovery`.
- `test_persona_policy_rules_editor` switcher label (visible before, not hidden): the label reads `assistant_defaults` from the workspace record, so the fake record now carries it. The deleted-persona test passed for the same wrong reason.

The `dictionaries`, `character_editor_avatar` and `persona_visual_identity_pack` edits and the policy-rules switcher block copy PR 4033's text, so the branches merge cleanly. The three per-test markers in `test_persona_policy_rules_editor.py` are not in PR 4033, which enrols that file by name in `Tests/UI/conftest.py`; once both land those tests carry both mechanisms, so run the file once on the merged tree.

In `character_editor_avatar` four sandboxed tests run after the marked ones in the same process. They read no config, so they are safe today; one that does would need the marker too. Two sibling tests in `persona_visual_identity_pack` still stub `_drain_to_thread` before the editor opens. They pass and match PR 4033, so they were left.

**Other failures seen in `deferred_center_views`.** The first was corrected in the test, the rest were not:
- `test_inactive_editor_compose_cannot_stall_personas_navigation` (an unopened, slow character editor cannot stall opening Personas) failed in every local run and once in CI: 0.315 s against its 0.25 s limit. That is shorter than the fake editor's own 0.35 s delay and the editor was not mounted, so the test's subject was not at fault. With the owner's agreement the delay is now 0.6 s and the limit 0.45 s, the values `test_roleplay_item_list_app.py` already uses. TASK-48431 tracks the cost of opening the screen.
- `test_first_paint_excludes_the_four_heavy_center_views` (heavy views are absent at first paint), `test_transient_mount_failure_remains_retryable` (a failed mount can be retried) and `test_concurrent_first_use_builds_and_mounts_one_view` (two first uses mount one view) each failed in some runs and passed in others, always as `WaitForScreenTimeout` before the assertion. Load is the likely cause but was not proven.
- `test_transient_restore_mount_failure_keeps_pending_intent` (a failed view mount during restore keeps the pending restore) failed once with `NoMatches: No nodes match 'TraceCallRecoveryCallout'`, raised in Console's `provider_continuation_recovery.py` `sync_recovery` and re-raised when the test app exited. It passed in four other whole-file runs. Not analysed.

The last four passed in the PR's first CI run (Linux), so they are likely load on this Mac.

**Failing on dev, not guard-related, not touched:** two save tests in `test_personas_character_changed.py` (their fake `_save_character_worker` lacks the `submitted_snapshot` argument) and the avatar fallback test in `test_personas_inspector_pane.py` (PR 4149 edits it). Failed in runs made only under heavy load, and not analysed: 7 in `test_persona_buddy_widget.py`, 3 in `test_personas_expression_generate.py`, and private-child timeouts in the two `lore_save`/`lore_search` files and `test_console_roleplay_resume_navigation.py`.

TASK-47513 asks for the `dictionaries` marker (done here) and a CI lane (still open).
<!-- SECTION:NOTES:END -->
