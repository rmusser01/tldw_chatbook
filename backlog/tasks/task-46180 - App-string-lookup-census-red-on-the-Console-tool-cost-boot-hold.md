---
id: TASK-46180
title: App string-lookup census red on the Console tool-cost boot hold
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 16:05'
updated_date: '2026-12-11 16:05'
labels:
  - architecture-review-2026-10-25
  - ci
  - console
dependencies: []
priority: high
references:
  - Tests/Architecture/test_app_string_lookup_census.py
  - tldw_chatbook/UI/Console_Modules/context_spend.py
  - tldw_chatbook/app.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Architecture/test_app_string_lookup_census.py` is red on origin/dev 647f3e6484: `test_app_string_lookups_match_their_pin[UI]` reports 1314 literal getattr/hasattr lookups on the app object against a pin of 1310 (+4), and `test_no_new_private_app_attribute_lookups` reports a new private name, `_post_mount_failed`. Both came from 77133eb2c3 ("settle the transcript before Send and defer boot cost reads"), whose Console tool-cost load read the app's `_shutting_down`, `_exit`, `_ui_ready` and `_post_mount_failed` flags by name and wrote the app's private hold list through `vars(app)`. It passed the merge queue only because that PR did not select the full tier, and now blocks every PR whose local pre-push guard runs the census, and CI's required "Architecture guard contracts" job whenever a PR selects the full tier.

The census rule: do not raise the pin and do not add the private name to the frozen allowlist; reach the value explicitly through the app. The boot and post-mount semantics 77133eb2c3 introduced must not change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The census measures the UI package at or below its 1310 pin and finds no private app name outside the frozen allowlist; neither the pin, the allowlist nor the non-literal record changes
- [x] #2 The Console reaches the app's quit and boot-hold state through public accessors on the app, not by attribute name, and no longer writes the app's private hold list itself
- [x] #3 A Console tool-cost load still waits for readiness or a failed no-splash setup, still never starts once quit has begun, and an app without the accessors (a test double, no app) still loads at once; 77133eb2c3's tests stay green unchanged
- [x] #4 A test pins the accessors' answers and the Console's early return while quitting, and goes red when the Console ignores them
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the census to learn what it counts: getattr/hasattr whose receiver's last name segment is app-like (`app`, `app_instance`, ...), plus literals a followed name can hold. Identify the +4: the four getattr calls 77133eb2c3 added to `context_spend._console_tool_costs_io` (its other new getattrs have screen or controller receivers).
2. Follow the in-repo precedent `TldwCli.screen_preimport_running` (TASK-33620.15.57): give `TldwCli` public accessors and have the Console fetch them by attribute, falling back to the old defaults when the owner has none.
3. `TldwCli.exit_started()` answers for `_shutting_down`/`_exit`; `TldwCli.hold_console_tool_cost_load(submit)` owns the hold decision and the append to the list `app_startup._release_console_tool_cost_loads` already drains.
4. Add a test for the accessors and the early quitting return; mutate the Console helpers to confirm it goes red.
5. Set app.py's size-ratchet row to the exact measurement with a dated comment.
6. Verify: census before/after, the four behaviour files, Tests/Architecture whole (compare any failure with dev by test id), ruff, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Console's tool-cost load now asks the app instead of reading its flags by name. Base origin/dev 647f3e6484, 2026-12-11.

**Change**
- `TldwCli.exit_started()`: whether quit has begun (`_shutting_down` or Textual's `_exit`).
- `TldwCli.hold_console_tool_cost_load(submit)`: holds the load until `_ui_ready` or `_post_mount_failed`, appending to the same `_deferred_console_tool_cost_loads` list that `app_startup._release_console_tool_cost_loads` already drains (at readiness, on a failed no-splash setup, and at shutdown). The app reads its own flags with the defaults the Console used before, so an instance built without `__init__` (the isolation test's `object.__new__(TldwCli)`) answers as it did, like the sibling `_full_agent_tools_check_pending`.
- `context_spend`: `_app_exit_started` and `_app_holds_tool_cost_load` fetch those accessors by attribute and call them. An owner without them (no app, or a SimpleNamespace double) is not quitting and holds nothing, as the old by-name reads' defaults gave. This is the `transcript._preimport_pass_running` pattern. The Console no longer touches `vars(app)`.

**Why the census drop is honest.** The four literal lookups are gone, not hidden: there is no new getattr, helper parameter, variable or constant holding an app attribute name. The non-literal record has the same 58 rows, and the `<root>` count did not move (96), so nothing shifted into another package. The app's own method bodies read `self`, which is the owner reading its own state, not a lookup on the app object from outside.

**Measured** with `_scan()` over the exported dev tree and over the branch:
- dev 647f3e6484: UI 1314, `<root>` 96, total 1793, new private `['_post_mount_failed']`, 58 non-literal rows.
- branch: UI 1310, `<root>` 96, total 1789, no new private name, 58 non-literal rows.

**Behaviour.** The isolation test's three handoffs (ready, fallback, shutdown), the projection test's SimpleNamespace app, startup delegation and the ui-ready module census all pass unchanged. No import was added; boot residency is untouched. The new test `test_console_asks_the_app_accessors_not_its_flags_by_name` pins the accessors' answers and the early return when the app is already quitting. Negative control: making both Console helpers ignore the app's answer turned it and all three handoff params red (4 failed); restored by Edit.

**Size ratchet.** `app.py` went from 5,751 to 5,769 (+18, the two accessors); its row went from 5,761 to 5,769, exact measurement, with a dated comment. `context_spend.py` has no row.

**Verification** (shared venv, from the worktree root):
- Census file: 68 passed.
- These six files together: 339 passed. They are the isolation, projection, startup-delegation and ui-ready module census files, plus the census and the module size ratchet. The ui-ready census reports 1041/1042 modules; this change adds no import.
- `Tests/Architecture/` whole, serial: 1610 passed, 4 skipped, 0 failed, so there was nothing to compare against dev.
- `./scripts/preflight.sh`: all checks passed.
- `Tests/lint/ruff_gate.py`: RATCHET OK. It ran with the venv's ruff 0.15.22, not CI's pinned 0.16.6.
- `ruff check --select F` on the changed files: clean.
- The four files that enumerate `TldwCli` members: 138 passed, 4 failed. These four ids fail identically on dev 647f3e6484, run in a detached worktree:
  - `test_application_state_ownership.py::test_runtime_source_state_store_references_are_confined_to_owner_modules`
  - `test_application_state_ownership.py::test_recent_work_consumers_use_owner_api_outside_threaded_workers`
  - `test_application_state_ownership.py::test_retired_raw_handoff_fields_are_absent_from_production`
  - `ProductionApp/test_retired_destination_root_state.py::test_registered_destinations_own_state_without_retired_root_mirrors`

  They name `raw_participants.py`, `workflows_screen.py`, `unsaved_editors.py` and the recovery bootstrap, none of which this change touches.

**Files:** `tldw_chatbook/app.py`, `tldw_chatbook/UI/Console_Modules/context_spend.py`, `Tests/Chat/test_console_tool_cost_isolation.py`, `Tests/Architecture/test_module_size_ratchet.py`.
<!-- SECTION:NOTES:END -->
