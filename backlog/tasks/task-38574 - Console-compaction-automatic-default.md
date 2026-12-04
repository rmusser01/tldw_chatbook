---
id: TASK-38574
title: 'Console compaction default flips to automatic with config schema v2 migration'
status: Done
assignee: []
created_date: '2026-10-18 17:40'
updated_date: '2026-11-02 05:55'
labels:
  - console
  - context
  - parity
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close hermes-parity gap D1 (`qa/hermes-parity-2026-10-18/report.md`): ADR-052's
ask-by-default compaction interrupts exactly the long local sessions the Console
serves, where hermes compacts automatically. This task flips the application and
template default to `automatic` and migrates existing installs whose materialized
`compaction_mode = "ask"` still equals the old factory default, riding the
TASK-26040 config schema version machinery (1 → 2). Micro-compaction cadence stays
0 — its gate is independent and enabling it is a separate future decision.
Conversation-level overrides are untouched by design.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Default compaction mode is AUTOMATIC in `ConsoleContextPolicyDefaults` and the shipped `[console]` template
- [x] #2 A config with schema version 1 and untouched `compaction_mode = "ask"` migrates to `"automatic"` in-memory on load and persists once at boot; a second load is a no-op
- [x] #3 Values `off` and pre-existing `automatic` are never rewritten; a version-2 config carrying `"ask"` (deliberate post-migration choice) is never re-flipped
- [x] #4 Tests asserting the old `"ask"` default are updated (template/default pins flipped; ASK-mode behavioral tests pin ASK explicitly)
- [x] #5 ADR-367 is accepted, carries the comment-strip cost and the deliberate-ask-flipped edge, and ADR-052 carries an amended-by pointer
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/237-console-compaction-automatic-default.md
Reason: amends ADR-052's ruled default (ask-first stance → automatic).

Executed from the plan: `Docs/superpowers/plans/2026-10-18-console-compaction-automatic-default.md`
(Task 1). Spec: `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

Executed 2026-11-02 from the plan's Task 1 brief (TDD: RED 4 failed / GREEN 7
passed on the new test module).

- Approach: flipped `ConsoleContextPolicyDefaults.compaction_mode` to
  `AUTOMATIC`, shipped `[console] compaction_mode = "automatic"` in
  `CONFIG_TOML_CONTENT`, bumped `config_schema_version` 1 → 2, and registered
  `_migrate_config_v1_to_v2` in `_CONFIG_MIGRATIONS[2]` (only-if-equals:
  untouched `"ask"` → `"automatic"`; `off`/existing `automatic` untouched; a
  deliberate post-migration `"ask"` never re-flips because the entry runs only
  for files stamped below v2). The migration function returns the config dict,
  matching the registry's `{target_version: fn(config) -> config}` contract
  (`migrate_config_forward` rebinds `migrated = migration(migrated)`); the
  brief's `-> None` sketch would have broken the runner, so only the return
  was added — body and docstring are verbatim.
- Comment-strip cost acknowledged: for upgrading installs whose config still
  carries the untouched `"ask"`, the boot-time `migrate_config_file_if_needed()`
  rewrite (backup + atomic rewrite) strips hand-written comments from
  config.toml — a one-time cost recorded in ADR-367; the pre-migration file is
  preserved as a `.bak` artifact.
- Tests: new `Tests/test_config_migration_compaction_default.py` (default,
  template, version stamp, only-if-equals flip, deliberate-ask no-reflip,
  idempotency); the two stale `"ask"` pins in
  `Tests/test_config_console_defaults.py` flipped to `"automatic"`. Straggler
  sweep (`grep -rn "compaction_mode" Tests/ | grep -i '"ask"'`) also flipped
  the stale default assertion in `Tests/UI/test_settings_context_memory_controls.py`
  and pinned two sparse-staging tests there to a deliberate non-default `"ask"`
  (staging the new default produces no sparse-override diff — they silently
  depended on default-ASK). ASK behavioral tests (`ask_hold`, `budget_routes`,
  lifecycle) already pinned ASK explicitly and were left untouched.
  `Tests/test_config_migrations.py::test_bare_stamp_does_not_persist` (its
  premise "registry is empty" no longer holds) now monkeypatches the registry
  empty to keep pinning the bare-stamp-must-not-rewrite guarantee.
- ADR-052 carries the amended-by pointer; ADR-367 flipped Proposed → Accepted
  (this task implements its decision; required by AC #5).
- Two failures in `Tests/UI/test_settings_context_memory_controls.py`
  (`test_provider_context_window_repair_saves_to_model_capability_authority`,
  `test_provider_context_window_reset_preserves_other_capabilities`) reproduce
  identically at the branch base `88af9f9379` — pre-existing environmental
  failures, not caused by this change.
- Files: `tldw_chatbook/Chat/console_context_policy.py`,
  `tldw_chatbook/config.py`, `Tests/test_config_migration_compaction_default.py`,
  `Tests/test_config_console_defaults.py`, `Tests/test_config_migrations.py`,
  `Tests/UI/test_settings_context_memory_controls.py`,
  `backlog/decisions/052-console-conversation-memory-and-compaction-policy.md`,
  `backlog/decisions/237-console-compaction-automatic-default.md`, this file.
