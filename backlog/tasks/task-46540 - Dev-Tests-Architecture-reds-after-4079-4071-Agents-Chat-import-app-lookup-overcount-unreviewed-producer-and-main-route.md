---
id: TASK-46540
title: >-
  Dev's Tests/Architecture reds after #4079/#4071: Agents→Chat import,
  app-lookup overcount, unreviewed producer and __main__ route
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 01:13'
updated_date: '2026-12-13 13:02'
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

Two more reds in the same `ci:full` lane, added to this task on 2026-12-13 (both fail on clean dev `eea35844d4`):
7. `Tests/Chat/test_console_fork_transition_census.py::test_every_public_direct_fork_field_assignment_is_fenced_or_classified`: #4071's `ConsoleChatStore.iter_read_only_messages_newest_first` is unclassified.
8. `Tests/test_config_load_settings_table_guard.py::test_default_config_template_bytes_are_unchanged`: #4079 changed `default_config.toml` without re-pinning its hash.

Two more reds, added on 2026-12-13 after the restack onto dev `5f89b829c1` (both fail on that dev):
9. `Tests/Architecture/test_module_size_ratchet.py`: `UI/Screens/watchlists_collections_screen.py` measures 14,227 against its 14,223 row. #4152 (TASK-45981) added the 4 lines on a light-tier run.
10. `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]`: one more by-name `getattr(app, "notify")`, in `UI/Watchlists_Modules/watchlists_console_handoff.py`'s blocked-Stage guard, from #4168 (a0dd685825, TASK-46050) on a light-tier run. On the restacked head before this fix (`46de1b22e4`) it reads 1311 against the 1310 pin; on the base `18d6490421` it reads 1315 (red 3's four plus this one).

Red 5 has since been fixed on dev by #4165 (9cba39ec2b, TASK-46191), which moved the inventory row to the new symbol with its old classification; this branch no longer touches the inventory. The module-size rows #4177 carried reached dev through #4176 (b866489f76), all but the Watchlists collections row.

Each test's message names the fix: move the shared piece below Chat; reach the app's services explicitly rather than by name; review the producer's owner, resolver, cohort and exclusion; classify the new route. Owner rulings bind: no census pin is raised and no private name is added to the frozen allowlist ("Public service, own PR"), and a module that grows past its size row gets the row raised, not squeezed ("expand limits, never contort code").
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No module in Agents or LLM_Calls imports a `Chat.console_*` module that is not frozen in the boundary test; the shared piece lives below Chat and no allow-row is added
- [x] #2 The app string-lookup census measures Chat at or below its 167 pin, by reaching the app's services through typed attributes or explicit public accessors
- [x] #3 The app string-lookup census measures UI at or below its 1310 pin the same way
- [x] #4 The census finds no private app name outside the frozen allowlist (fixed by #4129; confirmed on this base)
- [x] #5 The moved project-index capture `open` has a reviewed owner-inventory row, after confirming it is the same producer the old `capture_candidate` row covered (met on dev by #4165; confirmed on this base)
- [x] #6 The external-file worker's `__main__` route has a reviewed classification
- [x] #7 Each fix is pinned by the test that was red, with a negative control that turns it red again
- [x] #8 No census pin is raised and no private name is added to `app_private_attrs.txt`
- [x] #9 The Console fork-transition census classifies or fences `iter_read_only_messages_newest_first` on the merits
- [x] #10 The default config template pin matches the shipped template, re-pinned on purpose only after #4079's template change is reviewed as intended
- [x] #11 The module-size ratchet passes on dev's head: the Watchlists collections row matches the file's measured size
- [x] #12 The app string-lookup census measures UI at its 1310 pin again after #4168's added lookup, by reaching the app explicitly, with the blocked Stage notice still shown and still quiet for an app without notify
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Boundary (red 1, #4079 7119659e0d): `Agents/local_tool_provider._external_file_specs` needs only the three external-file tool names from `Chat.console_external_file_search`. Move `SEARCH_EXTERNAL_FILES`, `READ_EXTERNAL_MATCH` and `PROPOSE_WORKSPACE_FOLDER` to `Tools/external_file_scan.py`, the module both sides already import for this feature (Tools is below Chat; the layer map ranks both domain). The Console module keeps importing the names because its own code uses them. No allow-row.
2. Census Chat +4 (red 2, #4079 7119659e0d/70cdb3f1f0): in `console_external_file_search`, read `workspace_registry_service` through the existing ADR-250 accessor `app_services.read_workspace_registry`, read `served_relay_publisher` through a new `app_services.read_served_relay_publisher` (typed on `ConsoleApplicationServices`) at both of its sites (also `console_interrupt_rounds.request_folder_access`), and fetch `app.notify` by attribute with an AttributeError fallback, as TASK-46180 did.
3. Census UI +4 (red 3, #4071 e16c8a117b): in `UI/Console_Modules/side_chat_retention`, read the app's public `runtime_policy`, `current_runtime_backend`, `active_server_id` and `notes_scope_service` by attribute with the same fallback, so doubles without them still read None.
4. Red 4: confirm `test_no_new_private_app_attribute_lookups` passes on this base (#4129).
5. Inventory (red 5, #4079 1aea221be9): confirm the `open` in `_capture_candidate_text` is the one `capture_candidate` held (AST diff), review it on the merits (read-only, user-owned roots, now also reached by the external-file worker) and move its row with a reviewed classification.
6. Route (red 6, #4079 7119659e0d): review `Tools/external_file_scan.py`'s `__main__` (spawned by `workspace_tool_executor._spawn_worker(external_read=True)`, stdin request, read-only, no config import) and classify it.
7. For each: the red test green, plus a negative control restored by Edit. Re-measure size ratchets and the perf guards for touched modules; report any growth of #4177's rows instead of editing them.
8. Verify: Tests/Architecture whole, every changed test file and every file referencing moved/changed code, preflight.
9. Added 2026-12-13 (coordinator): fork census (#4071 e16c8a117b) - read the census docstring and `iter_read_only_messages_newest_first`; it writes only onto `_read_only_snapshot`'s detached copies, like the already-classified `read_only_messages_for_session`, so classify it as a safe non-transition.
10. Added 2026-12-13 (coordinator): config template pin (#4079 7119659e0d) - confirm the pin matches the template before #4079 and that #4079's two lines are the only change since; they are intended (the code defaults `external_folder_access_enabled` to true and the feature plan specifies the line), so re-pin with a dated comment.
11. Added 2026-12-13 12:30Z (coordinator), after #4177 was evicted on a conflict with dev, which had taken #4176 (9 of #4177's 10 rows, same values) and #4165 (the inventory row): drop the stack on #4177, restack onto #4129's queue head `18d6490421` on dev `5f89b829c1`, take dev's inventory row for red 5, and raise the Watchlists collections row to its measured size (red 9) with a dated owner-decision comment.
12. Added 2026-12-13 12:55Z (coordinator), from the restacked head's `Tests/Architecture` run: read the blocked-Stage notice's `app.notify` by attribute with the quiet fallback (red 10), pin both sides of it in a pure test, and mutation-check it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixes the reds listed above that still exist on dev today (1-4 and 6-10; red 4 through #4129, red 5 already fixed on dev by #4165). Base: #4129's queue head `18d6490421` on dev `5f89b829c1` (first built on `76e663bbb1` over dev `abf3c256bf`, stacked on #4177; restacked 2026-12-13 after #4177's rows reached dev through #4176). No census pin was raised, no private name or non-literal row was added, and no boundary allow-row was added.

**Causes** (all merged on light-tier runs that skip these files):
- #4079 (merge 38248ac7bb): 7119659e0d added the Agents→`Chat.console_external_file_search` import, three of the four Chat lookups, the `Tools/external_file_scan.py` `__main__` route and the `[tools] external_folder_access_enabled` template lines; 70cdb3f1f0 added the fourth Chat lookup; 1aea221be9 moved `capture_candidate`'s `open` into `_capture_candidate_text`.
- #4071 (merge e63ea3f765): e16c8a117b added the four UI lookups in `side_chat_retention.py` and `ConsoleChatStore.iter_read_only_messages_newest_first`.
- #3513 contributed none of these.

**Census breakdown**, from the test's own `_scan` with a per-site recorder (`.b3-fu/devred-arch/census_breakdown.py`). Chat went from 167 to 171 through #4079: `console_external_file_search.py` `notify`, `served_relay_publisher` and `workspace_registry_service`, plus `console_interrupt_rounds.py` `served_relay_publisher`. UI went from 1314 to 1318 through #4071's `side_chat_retention.py` `runtime_policy`, `current_runtime_backend`, `active_server_id` and `notes_scope_service`; #4129 had already removed context_spend's four. On this branch Chat is 167 and UI 1310. Every other package is unchanged (`<root>` 96, total 1789), the non-literal record still has 58 rows, and no new private name appears.

**Changes**
- Boundary: `SEARCH_EXTERNAL_FILES`, `READ_EXTERNAL_MATCH` and `PROPOSE_WORKSPACE_FOLDER` moved to `Tools/external_file_scan.py`. That module is the worker those tools run, and both sides already imported it. `local_tool_provider` reads the names from there. The Console imports the two names its own code uses. `test_console_external_worker_reviews` now reads `READ_EXTERNAL_MATCH` from Tools instead of through the Chat module.
- Chat census: a new `app_services.read_served_relay_publisher` is typed on `ConsoleApplicationServices` and serves both served-mode checks. The registry is read through the existing `read_workspace_registry`. `_notify_pin` fetches `app.notify` by attribute with an AttributeError fallback, the TASK-46180 pattern.
- UI census: `side_chat_retention._app_value(lambda: app.<attr>)` reads the four public TldwCli attributes by attribute and returns None for a double that lacks one, as the by-name defaults did.
- Owner inventory: an AST diff shows the `os.open` block moved verbatim from `capture_candidate` into `_capture_candidate_text`. This branch first moved the row and reclassified it `external_input`. Dev's #4165 then moved the same row with its old `unsupported | miscellaneous` classification, so the restack takes dev's row and this branch no longer changes the inventory. The inventory test passes with either cohort; whether this read, which now also serves #4079's external-file worker, belongs in `external_input` is listed under Open below.
- Watchlists row: `watchlists_collections_screen.py` goes 14,223 -> 14,227, dev `5f89b829c1`'s exact measurement, with the owner's dated "expand limits, never contort code" comment naming #4152.
- Watchlists census (red 10): the blocked-Stage guard in `watchlists_console_handoff.attach_to_console` reads `app.notify` by attribute, with an AttributeError fallback to None. Only that site moves: UI is exactly 1310 again, and a count below the pin would also fail. The per-site breakdown against the first head shows this one row as the only change (`watchlists_console_handoff.py notify 3 -> 4`). New `Tests/Watchlists/test_watchlists_console_handoff_blocked_notice.py`: the reason arrives as a literal warning, an app without `notify` is a quiet refusal, and nothing goes to Console. On dev the refusal itself has Pilot coverage (two Watchlists tests assert nothing is sent while `_wc_attach_state()` is blocked), but its warning text and its no-`notify` fallback had none; the new test covers both. Mutation (catch KeyError instead of AttributeError) fails 1 of 2.
- Route: `Tools/external_file_scan.py` is classified `external_read_only_worker`. The app spawns it as `python -I -B -m` with one stdin request; it only reads beneath a pinned root and imports neither config nor the app (probe: `tldw_chatbook.config` not in `sys.modules`).
- Fork census: `iter_read_only_messages_newest_first` joins `SAFE_NON_TRANSITION_ASSIGNMENTS`. Like `read_only_messages_for_session`, it writes only onto `_read_only_snapshot`'s detached copies.
- Template pin: the old pin equals the template before #4079, and #4079's two lines are the only change since. They are intended (the code's default for the key is true, and the feature plan specifies the line). Re-pinned with a dated comment.

**Negative controls.** Each fix's old shape was restored by Edit on a clean tree. All seven tests went red with dev's own messages, and Edit restored them to a clean `git status`.

**Verification** (2026-12-13, plain pytest with config isolation; scripts and logs in `.b3-fu/devred-arch/`).

After the restack onto `18d6490421`:
- `Tests/Architecture` whole on `46de1b22e4`: 1612 passed, 4 skipped, 1 failed, the UI census (red 10). With red 10 fixed, the census and size-ratchet files pass whole (283 passed).
- The independent review's runs on `c766f69a7a`: the new handoff test, the census, the template pin, the fork census, recovery entrypoints, the backup owner inventory and the Agents/Chat boundary, 242 passed; the preimport payload, ui-ready census, boot-budget messages and size ratchet, 234 passed; the two dev Pilot tests that drive the blocked Stage line, 2 passed.
- The worker-spawning files (`test_console_external_worker_reviews.py`, `test_console_external_served_mode_gate.py`) under the overlay venv: 11 passed. Under the shared `.venv` five of them fail `worker_crashed`, as on base (the editable-finder problem below).
- `./scripts/preflight.sh`: all derived-artifact checks passed. Run it with `PYTHON=<repo>/.venv/bin/python`: a worktree has no `.venv` of its own, so preflight falls back to the newest `python3.x` on PATH (3.14 here), and the Canvas Mermaid check refuses any interpreter but its pinned 3.12.11.
- Not re-run after the restack: the 126-file behaviour sweep below. The restack's only code changes are red 10's one site and its test.

Before the restack (stacked on #4177 over `76e663bbb1`):
- `Tests/Architecture` whole: before stacking on #4177, 1600 passed, 4 skipped, 10 failed (exactly #4177's module-size rows). On the stacked head with the 6,623 row: 1610 passed, 4 skipped, 0 failed.
- The eight reds' tests, plus the services-bundle test, on that head: 154 passed.
- Each changed test file, run whole, passes.
- Behaviour, every test file that references a moved or changed module (126 files), run one directory per process: red only where base is red too. Base was run under the same options with git-archived `76e663bbb1`. The exceptions were three ids, each green when re-run alone (load-shaped), and three teardown errors that came from the `tmp_path_retention_policy=failed` option and are green without it.
- Worker-spawning tests need an overlay venv. The shared `.venv`'s editable finder maps `tldw_chatbook` to a removed worktree, so `python -I -m tldw_chatbook...` workers crash locally on base and head alike (see `lessons-live-verification.md`, "An isolated (`python -I`) worker ignores cwd"). A private venv whose `.pth` puts the arm's tree first fixes it: the external-file files then pass 50/50 on both base and head, and 111/111 on that head.
- Perf guards (preimport payload, ui-ready census, boot-budget messages, attention, retrieval shutdown): 29 passed.
- Ruff on the changed files: no new finding (B905 in `local_tool_provider` and B007 in `console_interrupt_rounds` are on base).

**Open, not in scope.** These reds exist on dev today, outside this task's list, and this change neither causes nor fixes them; each fails identically on base:
- `Tests/Chat/test_console_owner_live_bindings.py::test_interrupt_remount_reads_replaced_sink_and_controller_state[hook_review]`.
- The other behaviour reds the base comparison lists (`.b3-fu/devred-arch/base_failed_ids.txt`). Locally they look environment- or key-shaped: the Google native-tool tests, `RecoveryRequired` private-profile children, MCP schema tests, and the search-backend and wrong-file-hazard tests.

Also open, not a red: on dev the owner inventory classifies `_capture_candidate_text`'s `open` as `unsupported | miscellaneous` (#4165). This branch's first review judged it `external_input`: an O_RDONLY/O_NOFOLLOW read of a user file beneath a caller-pinned root, now also reached by #4079's external-file worker. The cohort choice belongs to the inventory's owner (TASK-46191). It exists on dev today, and this change does not alter it.

**Files:** `Agents/local_tool_provider.py`, `Chat/console_external_file_search.py`, `Chat/console_interrupt_rounds.py`, `Tools/external_file_scan.py`, `UI/Console_Modules/side_chat_retention.py`, `UI/Watchlists_Modules/watchlists_console_handoff.py`, `app_services.py`, `Tests/Watchlists/test_watchlists_console_handoff_blocked_notice.py` (new), `Tests/Architecture/test_recovery_entrypoints.py`, `Tests/Chat/test_console_external_worker_reviews.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Chat/test_console_external_served_mode_gate.py` (new), `Tests/Chat/test_console_fork_transition_census.py`, `Tests/test_config_load_settings_table_guard.py`.

**Ratchets.** `console_interrupt_rounds.py` grows +1 (the lazy `app_services` import): 6622 (dev's row since #4176, its exact measurement) -> 6623, raised by that one line with the owner's dated "expand limits, never contort code" comment. The Watchlists collections row is red 9 above. `local_tool_provider.py` stays at 5658. The other touched modules have no row. Before the restack, the preimport payload, first-send warm-up and ui-ready census measured identically on base and head (559/559 modules and 425,390 LOC; 202/203; 1041/1042), so no boot budget moved and no ADR-097 row is needed.

**Review.** An independent Opus review of the range (Qodo is out of credits) found no Critical or Important issues. Two of its Minor items are done here:
- These notes were updated after the row raise.
- `Tests/Chat/test_console_external_served_mode_gate.py` pins the rewritten served-mode check: the accessor's four app shapes, and no external-folder tools from a served child. The gap predates this PR (#4079) and exists on dev; this change fixes it. Mutation: an accessor that always answers None turns the served cases red, 2 failed of 6.
One cosmetic item stays as it is: literal tool-name copies in other modules, which predate this PR. (The review's other cosmetic item, a prose cohort cell in the inventory row, left with that row in the restack.)
<!-- SECTION:NOTES:END -->
