---
id: TASK-47113
title: 'Four UI test files are red on dev: raw draft, Petdex, continuation recovery, MCP audit drill'
status: To Do
assignee: []
created_date: '2026-12-14 08:48'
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

The `raw_source_selection_changed` class looks like the per-test config redirect failing closed, which TASK-45911 (#4179) handles for other unlaned files.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each failure's cause is named with evidence: test drift, harness setup, or a product defect
- [ ] #2 Each is fixed (a product defect with a test that fails before the fix) or re-pinned to shipped behaviour with a negative control; no assertion is weakened
- [ ] #3 All four files pass on macOS and in a CI-like Linux run, and lane entries are proposed for any that no PR lane runs
<!-- AC:END -->
