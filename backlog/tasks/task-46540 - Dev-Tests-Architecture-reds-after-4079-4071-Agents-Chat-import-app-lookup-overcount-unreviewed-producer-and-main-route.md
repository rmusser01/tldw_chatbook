---
id: TASK-46540
title: >-
  Dev's Tests/Architecture reds after #4079/#4071: Agents→Chat import,
  app-lookup overcount, unreviewed producer and __main__ route
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-13 01:13'
updated_date: '2026-12-13 01:13'
labels:
  - architecture-review-2026-10-25
  - ci
  - console
dependencies: []
priority: high
references:
  - Tests/Architecture/test_agents_chat_boundary.py
  - Tests/Architecture/test_app_string_lookup_census.py
  - Tests/Architecture/test_backup_owner_inventory.py
  - Tests/Architecture/test_recovery_entrypoints.py
  - backlog/docs/backup-recovery-owner-inventory.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five `Tests/Architecture` tests are red on dev (`eea35844d4`, and on `abf3c256bf` plus #4129's head `76e663bbb1`). They came in with #4079 "Approve one-turn external folder access in Console" (merge 38248ac7bb) and #4071 "Add Console side questions with note and draft actions" (merge e63ea3f765), which merged on light-tier runs that skip these files. Any PR that carries `ci:full` (Roleplay frame B3, #3981) runs them in the merge queue and is evicted.

The reds, as they read on #4129's head:
1. `test_agents_chat_boundary.py::test_agents_and_llm_calls_import_no_new_console_module`: `Agents.local_tool_provider` imports `Chat.console_external_file_search`.
2. `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[Chat]`: 171 against a pin of 167 (+4).
3. `...[UI]`: 1314 against a pin of 1310 (+4).
4. `...::test_no_new_private_app_attribute_lookups` (`_post_mount_failed`) is red on dev but already fixed by #4129 (TASK-46180), which this branch builds on.
5. `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`: the `open` in `Tools/project_index_scan_worker.py` moved from `capture_candidate` to `_capture_candidate_text` with no reviewed row.
6. `test_recovery_entrypoints.py::test_every_package_main_route_has_reviewed_classification`: `Tools/external_file_scan.py` is a new `__main__` route with no reviewed classification.

Each test's message names the fix: move the shared piece below Chat; reach the app's services explicitly rather than by name; review the producer's owner, resolver, cohort and exclusion; classify the new route. Owner rulings bind: no census pin is raised and no private name is added to the frozen allowlist ("Public service, own PR"), and a module that grows past its size row gets the row raised, not squeezed ("expand limits, never contort code").
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No module in Agents or LLM_Calls imports a `Chat.console_*` module that is not frozen in the boundary test; the shared piece lives below Chat and no allow-row is added
- [ ] #2 The app string-lookup census measures Chat at or below its 167 pin, by reaching the app's services through typed attributes or explicit public accessors
- [ ] #3 The app string-lookup census measures UI at or below its 1310 pin the same way
- [ ] #4 The census finds no private app name outside the frozen allowlist (fixed by #4129; confirmed on this base)
- [ ] #5 The moved project-index capture `open` has a reviewed owner-inventory row, after confirming it is the same producer the old `capture_candidate` row covered
- [ ] #6 The external-file worker's `__main__` route has a reviewed classification
- [ ] #7 Each fix is pinned by the test that was red, with a negative control that turns it red again
- [ ] #8 No census pin is raised and no private name is added to `app_private_attrs.txt`
<!-- AC:END -->
