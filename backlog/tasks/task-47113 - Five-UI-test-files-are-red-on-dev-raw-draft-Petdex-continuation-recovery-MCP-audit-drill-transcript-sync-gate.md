---
id: TASK-47113
title: 'Five UI test files are red on dev: raw draft, Petdex, continuation recovery, MCP audit drill, transcript sync gate'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 08:48'
updated_date: '2026-12-14 09:46'
labels:
  - dev-red
  - testing
  - ui
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In a CI-like Linux container on dev 1f43e1a5a6, four UI test files fail: 12 failures and 26 errors in total (`-n 4`). The same failures happen locally on macOS. Any PR that changes one of these files has the dev smoke selection sample it, and its required check goes red for a cause it did not introduce. TASK-47106's PR (#4214) is blocked this way.
- `Tests/UI/test_settings_raw_draft.py`: 26 setup errors, `RecoveryRequired('raw_source_selection_changed')`. These are the `raw_profile` tests.
- `Tests/UI/test_petdex_import_review.py`: `test_mounted_petdex_handoff_uses_native_draft_and_preserves_saved_pack[None|source|destination|cancel]` and `test_source_change_at_final_native_import_boundary_discards_only_new_review`, also `raw_source_selection_changed`.
- `Tests/UI/test_console_provider_continuation_recovery.py`: `test_invalid_private_hydration_shows_safe_warning_without_actions`, `test_real_region_hides_live_owner_then_exposes_interruption` and `test_real_screen_sync_mounts_updates_and_clears_recovery_callout`, with "Durable continuation host target is unavailable".
- `Tests/UI/test_mcp_audit_navigation.py`: `test_audit_drill_reveals_target_hidden_by_destination_filter` (4 params), with "'SettingsScreen' object has no attribute 'workbench'".
- `Tests/UI/test_console_transcript_sync_gate.py`: `test_recovery_changes_are_visible_while_message_pipeline_is_gated[trace|continuation]`, found later by this branch's own smoke selection (AC #4).

The `raw_source_selection_changed` class looks like the per-test config redirect failing closed, which TASK-45911 (#4179) handles for other unlaned files.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each failure's cause is named with evidence: test drift, harness setup, or a product defect
- [x] #2 Each is fixed (a product defect with a test that fails before the fix) or re-pinned to shipped behaviour with a negative control; no assertion is weakened
- [x] #3 All five files pass on macOS and in a CI-like Linux run, and lane entries are proposed for any that no PR lane runs
- [x] #4 Any other file this branch's dev smoke selection samples that is red on dev is fixed the same way
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Bisect each red by first-parent dev merges in the CI-like Linux container (manual checks, no `git bisect run`), and read the product change at each boundary.
2. `test_settings_raw_draft.py`: give it the treatment its sibling `test_settings_web_search.py` got the day after #2642 (53cad29c5e): `@private_profile_test` on every case, and a `raw_profile` fixture that seeds the child's own selected config file instead of redirecting `TLDW_CONFIG_PATH`.
3. `test_petdex_import_review.py`: enroll it in `Tests/UI/conftest.py`'s `install_config_source` set beside the Personas visual-authoring files whose harness it imports (#2642 enrolled those, not this one).
4. `test_console_provider_continuation_recovery.py`: pass the host `continuation_target` the durable write has required since bf1886c95c (#3286), as `Tests/Chat` callers do; run the full-app case, which builds app config and writes `app_config` in its body, under `@private_profile_test`.
5. `test_mcp_audit_navigation.py`: reach the workbench where ADR-240 (#3140) put it, the Settings > Tools & MCP pane, the way the migrated full-app tests do.
6. Negative controls: revert each fix on its own and show the original signature returns.
7. Verify: the four files at -n 4 on macOS and in Linux; ruff F, ruff_gate, preflight; propose lane entries; list same-cause siblings for filing.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All five files pass on macOS and in the CI-like Linux container: 104 passed, was 14 failed and 26 errors. Three causes are harness setup or test drift. One is a product defect that the raw-draft wall had hidden since 2026-09-30, now fixed with a test that fails before the fix. No assertion was weakened: one check is now exact where it was partial, and one negative check that passed vacuously now waits until it can mean something.

**Bisect method.** Each tree came from `git archive <rev>` into the `tldw-chatbook-dec10-ci:local` container (uid 1001, `--network none`, ext4 volume). Each boundary was checked as first-parent dev merge against its first parent. No `git bisect run`.

**Cause per file**

| File | Red nodes | Cause | Class | Went red at (Linux: parent → merge) |
|---|---|---|---|---|
| `test_settings_raw_draft.py` | 26 errors | `raw_profile` redirected `TLDW_CONFIG_PATH` to a tmp file and reloaded. The bound config source refuses that: `raw_source_selection_changed`. Its sibling `test_settings_web_search.py` (same feature commit f57f79595c) got the private-profile treatment in 53cad29c5e, the day after #2642; this file was missed. | harness setup | #2642 24094f23d5 (657f70ffe7: 48 passed for raw draft + Petdex → 5 failed + 26 errors) |
| same file, behind the wall | 4 + 2 + 2 | (a) `41ba82aa86` (#2937) stacks every `.settings-action-row` below 84 columns with `layout: vertical`. Advanced Config's row is a 2x2 Grid whose ID rule pins `height: 2`, so its buttons became a column in two rows. Load Backup and Revert sat under the status lines, and at 120x35 a click on Revert hit `#settings-advanced-config-result` (`get_widget_at`). (b) The snapshot-phase fault wrapper delegated to the guarded `_try_read_cli_config_serialized_unlocked`. Once patched, the guarded original refuses (`config_source_not_installed`, `config_participants.guarded`, #2642), so the save failed before writing; a probe caught the swallowed exception. (c) TASK-33002.4 (2821551ce4) changed the dirty State line to "Validate, then Save · 1 unsaved". | (a) **product defect**; (b), (c) drift | (a) #2937 e2bfe3cbae: with the fixed test file, 2ee6ea7834 4 passed → 4 failed |
| `test_petdex_import_review.py` | 5 failed | The mounted cases use the Personas editor harness (`_open_editor`, `local_scope`, `stub_characters`) from `test_personas_persona_visual_authoring.py`. #2642 gave that harness's four files `install_config_source` in `Tests/UI/conftest.py` and missed this one. | harness setup | #2642 (24094f23d5 with the enrollment: 22 passed) |
| `test_console_provider_continuation_recovery.py` | 3 failed | (a) bf1886c95c (#3286) made a durable continuation write require its host target. The `Tests/Chat` callers gained `continuation_target=`; these three calls did not. (b) The full-app case calls `_build_test_app()` (load_settings) and writes `app_config`: `raw_source_selection_changed` since #2642. (c) Behind (b): its direct `_sync_native_console_chat_ui()` returned at once while the control bar owed a whole-sync replay (`config_sync.replay_whole_console_sync`), so the callout checks read the old state. The first check passed vacuously. | drift (a, c), harness setup (b) | (b) #2642: 657f70ffe7 18 passed → 1 failed; (a) #3286 94a8a85f03: edd9003aad 1 failed → 3 failed |
| `test_mcp_audit_navigation.py` | 4 failed | ADR-240 (42a5106c41, #3140) retired the MCP destination into Settings > Tools & MCP. The bare `mcp` route opens `SettingsScreen`, which has no `.workbench`. | drift | #3140 88fe3108e5 (ce4aa4a231: 4 passed → 4 failed) |

**Fixes**
- Raw draft: `@private_profile_test` on all 18 functions. `raw_profile` seeds the child's own selected config and `.bak`, and does nothing in the parent, as `test_settings_web_search.py` does. `_read_disk` gives the fault wrapper the bytes on disk without calling the guarded reader. The State-line check now pins the shipped line exactly.
- Product: `#settings-advanced-config-actions` keeps `layout: grid` (`features/_settings.tcss`; `screen_agentic_settings.tcss` regenerated by `build_css.py`). At narrow widths the row is the 2x2 grid it was designed as. The fit test gained a check at 120x35 and 80x24 that each action button is the widget at its own centre.
- Petdex: enrolled beside its four harness siblings in `Tests/UI/conftest.py`.
- Continuation: `_MOONSHOT_RUN_TARGET` (the target `_message()`'s checkpoint pins) on all three durable writes. `@private_profile_test` on the full-app case. `_served_sync` waits, within a bound, until the requested sync or its replay has run, so the "hidden while live" check now runs against a sync that was actually served.
- MCP: wait for `SettingsScreen` and query its `MCPWorkbench`, as the migrated full-app tests do.

**Negative controls (macOS, -n 4, each reverting one fix on the final tree)**
- Petdex enrollment dropped: 5 failed, `raw_source_selection_changed`.
- Raw draft fixture redirecting to tmp inside the private profile: 26 failed at child setup, `raw_source_selection_changed`.
- Delegating fault wrapper restored: 4 failed (`serper` still on disk: the save never wrote).
- Old banner check: 2 failed ("'Unsaved' in 'State: Validate, then Save · 1 unsaved | …'"), seen before the re-pin.
- CSS fix reverted: 4 failed (fit test ×2 `settings-advanced-load-backup` covered; reload-after-navigation ×2, the Revert click missed).
- Host target dropped: 3 failed, "Durable continuation host target is unavailable".
- Without `_served_sync`: the full-app case failed `assert callout.display`; a probe showed `_console_control_bar_replay_whole_sync=True`, `ran=False`, and the callout shown three pauses later.
- MCP: the base run is the control ("'SettingsScreen' object has no attribute 'workbench'").

**Counts.** Base (dev 1f43e1a5a6 + filing): 12 failed, 60 passed, 26 errors on macOS and Linux. #4179's head fda3c55b9b in Linux: the same 12 failed and 26 errors (it touches no Tests/UI file and enrolls none of these). Final (commits 294ce73166..735cc0f655): macOS 98 passed in three -n 4 runs and one serial run; Linux 98 passed (-n 4).

**Lanes.** No PR lane runs any of the five files: no path in `.github/workflows` or `scripts/` names them, and `ui_pr_gate_census.txt` lists none of them. Proposed, not applied, for the UI Fast Lane census (`scripts/ui_pr_gate_census.txt`; new entries are charged 6 s until the next recording). Serial at the lane's `--timeout=180` on macOS: 98 passed in 309 s.
```
# TASK-47113 (2026-12-14): red on dev since #2642/#2937/#3140/#3286 and on no
# PR lane. Serial, macOS: raw draft 143 s (26 private-profile children), MCP
# audit navigation 137 s, Petdex 12 s, continuation recovery 13 s, transcript
# sync gate 3 s.
Tests/UI/test_settings_raw_draft.py
Tests/UI/test_mcp_audit_navigation.py
Tests/UI/test_petdex_import_review.py
Tests/UI/test_console_provider_continuation_recovery.py
Tests/UI/test_console_transcript_sync_gate.py
```

**Same-cause siblings, filed as TASK-47114 (not in this task's five files).** Five more files still reach the workbench through the retired MCP screen: they wait for `screen_name == "mcp"` or read `app.screen.workbench`. On this branch (macOS, -n 4): 21 failed, 31 passed; 17 child `TimeoutError` at the `screen_name == "mcp"` wait and 4 `'SettingsScreen' object has no attribute 'workbench'`. The files: `test_mcp_audit_catalog_freshness.py` (4), `test_mcp_compact_readability.py` (6), `test_mcp_permission_reflow.py` (3), `test_mcp_server_action_ownership.py` (4) and `test_mcp_inspector_compact_access.py` (4).

**Overlap with #4179 (TASK-45911).** None. #4179 changes no Tests/UI file, and its `keep_bootstrap_profile` set names none of these files. Bootstrap enrollment would not fix the raw-draft fixture or the continuation full-app case either, because both select or write their own config.

**Verification.** `ruff --select F`: the changed test files are clean. `Tests/UI/conftest.py` keeps its one pre-existing F811, which is identical on dev 1f43e1a5a6. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 ≤ 1099). Preflight passed, including CSS bundle sync and the diagnostic inventory. `Tests/Architecture/test_module_size_ratchet.py`: 215 passed. No ratchet names the changed CSS files; `features/_settings.tcss` is 1980 lines, under the 2,000-line split ceiling. Settings action-row regressions: `test_destination_visual_parity_correction.py -k "settings_action_rows_keep_every_button_whole or advanced_config_controls"` 5 passed. `build_css.py` regenerated `screen_agentic_settings.tcss`.

**Fifth file, found by the smoke selection (AC #4).** The branch's dev smoke selection also samples `Tests/UI/test_console_transcript_sync_gate.py`, whose `test_recovery_changes_are_visible_while_message_pipeline_is_gated[trace|continuation]` is red on dev 1f43e1a5a6 (macOS: 2 failed, 4 passed; same on this branch before the fix). Drift: the test closed the transcript gate with a first pass whose pipeline raised, which worked while the token was stored before the pipeline (4933d31650). #3536's replay 95ca4bf47b (2026-11-14) stores it only after a completed pass, so a raised pass leaves the gate open and the next sync re-ran the pipeline. The test now closes the gate with one completed pass and keeps both assertions: the recovery card shows and hides while gated, and the pipeline ran once. Controls on the final tree: dropping `region.sync_recovery()` before the gate fails `assert card.display`; dropping the token store fails `[1, 1, 1] == [1]`. Fixed: 6 passed. No lane runs it either; proposed entry: `Tests/UI/test_console_transcript_sync_gate.py` (serial 3 s).
**Local review (Opus, one round): 0 Critical, 0 Important, 2 Minor, 9 nits, all fixed.**
- The class-wide guard `test_settings_action_rows_keep_every_button_whole` now checks each button's bottom edge as well as its right edge. Reverting the CSS fix fails it at 120x42 and 140x42 (Load Backup, Revert Raw TOML); with the fix, 4 passed.
- `_read_disk` reads bytes and decodes them, as the product reader does. In text mode, a CRLF snapshot on Windows would have become a snapshot conflict.
- `_served_sync` reads `_console_sync_requested` directly (it is set in `__init__`), and its timeout names the state it was still waiting on.
- `_MOONSHOT_RUN_TARGET` is imported from `Tests/Chat/test_console_provider_continuation.py` instead of being a third copy.
- Smaller fixes: the docstring identifier sits on one line, a redundant local import is gone, and the lesson now says the stacking follows the detail pane's width. The notes wording, paragraph breaks and the five-file scope are fixed.
- Final head f491ec9d30: Linux 108 passed (the five files plus the guard, `-n 4`). macOS 170 passed (the same plus the two `Tests/Chat` files sharing the target constant).
<!-- SECTION:NOTES:END -->
