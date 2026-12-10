---
id: TASK-45800
title: Fix full-tier reds left by the Console tool-toggles merge
status: Done
assignee:
  - '@claude'
created_date: '2026-12-10 18:56'
updated_date: '2026-12-10 19:34'
labels:
  - ci
  - dev-red
dependencies: []
priority: high
references:
  - Tests/ChaChaNotesDB/expected_table_columns.py
  - tldw_chatbook/Chat/console_tool_inventory.py
  - tldw_chatbook/UI/Console_Modules/tools_inspector_wiring.py
  - Tests/Backup_Recovery/test_console_config_sync_lifetime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-10 Nightly regression (run 48514724422, dev 498a527f00) is red in four test groups that dev's light-tier push runs do not run, so every PR that gets full CI inherits them. All four trace to the Console Inspector tool-toggles merge (#4017, commit 8caaeb5a75 plus 0c949a80db): a new ChaChaNotes table that the column census does not declare, a loguru call written in stdlib %-style, a new read of a config table that `load_settings()` drops, and a new screen-state read that the config-lifetime test's strict stub screen does not answer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every historical-bootstrap parity case (`test_bootstrap_at_version_then_replay_matches_fresh_bootstrap`) passes, with the Console tool-override table's columns declared in the hand-kept column census
- [x] #2 No loguru call in the package uses %-style placeholders with arguments; `test_no_loguru_call_uses_percent_style_with_arguments` passes
- [x] #3 No Console code reads a config table that `load_settings()` drops outside the pinned register; both load-settings table-guard tests pass and the register is unchanged
- [x] #4 Every case in `Tests/Backup_Recovery/test_console_config_sync_lifetime.py` passes with its lifetime assertions unchanged
- [x] #5 The warm-boot `_ui_ready` module census passes on Linux CI's measurement, with each module that grew it since its last pin named and its source PR cited
- [x] #6 The package-wide code-identity ratchet passes, with every `__func__` read added since its last pin either removed or named and justified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each red on plain dev 2fc70869d4 and name the introducing commit.
2. Bootstrap parity: declare `console_tool_override_preferences` (v92 migration) in `EXPECTED_TABLE_COLUMNS`.
3. Loguru: switch the metadata-fallback debug call in `console_tool_inventory.py` to `{}` placeholders.
4. Table guard: make the Tools Inspector's Canvas fallback read the gate through Canvas's own reader instead of `app_config["canvas"]` (which `load_settings()` drops); do not touch the drop register.
5. Config lifetime: find why the stub screen fails; name any new instance state on it per TASK-38973's rule; keep every assertion.
6. Run the reds and covering tests twice, ruff, preflight, and Tests/Architecture serially on head and dev.

Round 2 (2026-12-10, coordinator follow-up; second commit):
7. `_ui_ready` census: measure on dev before and after #4035 and find the PR whose residents crossed 1041 (Perf Guard dev-push history); defer the cost if that is small and clearly correct, else re-pin to the CI-measured value with an ADR-097 ledger row and a refreshed snapshot.
8. Code-identity ratchet: measure `__func__` before and after #4035; remove the reads if a direct comparison is clearly equivalent, else re-pin with the justification.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All four reds came from #4017 (bc2e80aa78: 8caaeb5a75, plus 0c949a80db for the v92 renumber). Each was reproduced on plain dev 2fc70869d4 before any edit.

- **Bootstrap parity (AC1).** The v91->v92 migration added `console_tool_override_preferences` with its version bump, `VALID_TABLES` row and migration test, but no `EXPECTED_TABLE_COLUMNS` row. The census now declares the table's four columns, copied from the migration DDL. The table has no index, so no index census or plan pin is owed.
- **Loguru style (AC2).** The gateable-builtin metadata-fallback debug call in `Chat/console_tool_inventory.py` now uses `{}`. Its production diagnostic inventory digest moved with it (11 calls before and after). A `--statements` review shows it interpolates a catalog tool name and an exception type name: no user content, secret, path or URL. `Docs/security/production-diagnostic-inventory.json` was regenerated.
- **Table guard (AC3).** `_capture_canvas_available` in `UI/Console_Modules/tools_inspector_wiring.py` fell back to `app_config["canvas"]` when there was no runtime. `load_settings()` drops that table (TASK-34000.53), so the read always missed at boot. It also used a lenient bool and ignored `TLDW_CANVAS_ENABLED`. The fallback now calls only Canvas's canonical `get_canvas_execution_enabled()`, and the unused `app_config` parameter is gone. The runtime path is unchanged and still runs first. `PRE_EXISTING_DROPS` is untouched. Carrying `[canvas]` through the loader was rejected: it would change what Settings' `build_canvas_config_policy(app_config)` sees, and that decision belongs to TASK-34000.53.
- **Config lifetime (AC4).** This was not a product regression. The control-bar sync now calls `inspector_data.sync_tools_from_screen_state`, which reads the `ChatScreen._console_chat_store` property. The test's strict `Surface` stub refuses unnamed properties on purpose (TASK-38973). The fix follows 91bfb7a36f and b383409739: the stub names `_console_chat_store=None` (no store built), and no assertion changed. The file passes in full at 39cd08d568 (dev just before #4017).

Red/green: on dev, bootstrap [6]/[12]/[18] failed first under `-x`, the loguru test failed, the table guard failed 2/12 and the config-lifetime file failed 19/27. On head, the four files pass 137/137 twice. The covering UI tool-inventory and inspector suites pass 47/47 twice. Ruff `--select F` is clean and `Tests/lint/ruff_gate.py` passes. Preflight passes after the inventory pin. `Tests/Architecture` run serially fails the same 2 tests on dev and on head (`test_code_identity_ratchet`, `__func__` 130 vs pin 128, from #4035's 0cf58782ed), so no failure is head-only.

Files: `Tests/ChaChaNotesDB/expected_table_columns.py`, `tldw_chatbook/Chat/console_tool_inventory.py`, `tldw_chatbook/UI/Console_Modules/tools_inspector_wiring.py`, `Tests/Backup_Recovery/test_console_config_sync_lifetime.py`, `Docs/security/production-diagnostic-inventory.json`.
Round 2 (coordinator follow-up, second commit). Neither red comes from #4035's new modules, and only one comes from #4035 at all.

- **`_ui_ready` census (AC5), 1042 vs 1041.** #4035 adds no resident: the macOS census is the same before it (dd2ef076d9) and after it, 1042 both times. Perf Guard's dev pushes show where the count grew. At 330dc068b3 (TASK-41048 lowers the limit to 1041) it read 1039, with `Agents.execution_capacity` already resident on Linux but absent from the 1038-module snapshot pinned on macOS. Then #4000 added `TTS.local_speech` (1040), #3834 added `Utils.path_programs` (1041) and #3572 shed `Provider_Contract.provider_setup_facts` (1040). #3919 (f52ab740b3, commit 3b739eda72) then added `Agents.tool_workers` and `Chat.console_model_workers` (1042), and Perf Guard has read 1042 on all 24 dev pushes since. So five modules are new against the stale snapshot, but only #3919's two crossed the limit, by one. They are resident because `ConsoleAgentBridge.__init__`, run at Console mount, builds the persistent worker pools. Deferring them means lazy, thread-safe construction in an owner whose close and fence paths #3919 built around eager construction. That is not a small fix, so the limit is re-pinned to 1042 (Linux CI's measurement, no slack), with an ADR-097 ledger row and a refreshed snapshot. The row records the coordinator's brief as its authority; no new owner decision was asked.
- **Code-identity ratchet (AC6), `__func__` 130 vs 128.** All of it comes from #4035's 0cf58782ed: `AudioOutputLease.authorizes` compares `registered.__func__ is retire_callback.__func__`. Every other pinned name is exact, and the counts match the pins before #4035. The read compares the caller's bound method to the one registered in the output slot. The slot is the registration, and the check only refuses a mismatch. Replacing it with `==` would run the functions' own `__eq__`, the case the TASK-41643 delta-review read avoids. Re-pinned to 130 with that reason.
- Evidence: the census, the ratchet-message tests and the code-identity ratchet pass 36/36 twice. `Tests/Architecture`, run serially on the round-2 head: 1609 passed, 5 skipped, 0 failed. Preflight passes. On macOS, `console_tool_costs` loaded before ready in 1 of 4 warm boots (an executor-thread import since 6910cfc495, 2026-11-23). It appeared in none of the 24 CI census logs, so it is left as a follow-up, not counted.
- Round-2 files: `Tests/Performance/test_ui_ready_module_census.py`, `Tests/Performance/boot_budget_snapshots/ui_ready_modules.txt`, `backlog/decisions/097-boot-budget-ratchets.md`, `Tests/Architecture/test_code_identity_ratchet.py`.
<!-- SECTION:NOTES:END -->
