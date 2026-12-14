---
id: TASK-45973
title: UI tests hidden behind the config redirect fail for other causes
status: In Progress
assignee: []
created_date: '2026-12-12 01:45'
labels:
  - testing
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - backlog/tasks/task-45970 - Watchlists-UI-tests-fail-on-the-config-redirect-and-bootstrap-creation-under-load.md
  - Tests/UI/test_watchlists_destination_shell.py
  - Tests/UI/test_destination_shells.py
---

## Description

TASK-45970 found that 23 Tests/UI files fail on the config redirect (`raw_source_selection_changed`). A module `bootstrap_profile` marker clears it. Eleven files were green with the marker and shipped with TASK-45970.

The other 12 still fail with the marker, for different causes, so their markers were held back. The pull-request smoke runs a PR's own changed test files, so a marker-only change would turn the PR red. Each file's marker ships together with its fixes. The full 23-file change is commit 8b69ae2111 on the local branch `arch/bl-watchlists-ui-redirect`. The node list below is from TASK-45970's notes (base dev 647f3e6484, serial re-runs on macOS).

The 12 files:
- test_destination_headers
- test_destination_shells
- test_product_maturity_phase1_empty_setup_states
- test_product_maturity_phase1_visual_audit
- test_product_maturity_phase6_focus_visual_sweep
- test_watchlists_content_pane
- test_watchlists_create_form_destination
- test_watchlists_destination_shell
- test_watchlists_select_option_overlays
- test_watchlists_source_create_form
- test_watchlists_source_row_click_selects
- test_console_watchlists_mounted_uat

The redirect had hidden 33 different-cause reds:
- **destination_shells:**
  - action buttons without outcome tooltips (library, schedules, settings);
  - Library service-failure recovery copy changed;
  - `#external-models-view` never appears;
  - Workflows copy and ids changed;
  - a teardown ExceptionGroup in the meetings wrapper mount.
- **phase1_visual_audit and phase6:** 6 terminal-size nodes never reach the `workflows` body.
- **content_pane:**
  - `j` does not skip filtered items;
  - the mark-unread guard says the reader cache is no longer stale.
- **create_form_destination:** the ignore-selectors block is present for feed types.
- **destination_shell (10):**
  - scope and tree selection (`'all' == 'watchlist'`, `10 <= 1`);
  - gated Check now / Re-run never reach the controller;
  - the Subscriptions alias navigation context;
  - the first-run copy reload;
  - the bracket-toggle items load.
- **select_option_overlays:** the backend select has no visible focus cue.
- **source_create_form:** four nodes assert `#sources-create-frequency` is absent. The pane now keeps the field and hides it (`sources_pane.py:522`).
- **source_row_click_selects:** Check now does not act on the clicked source.

Five more were already red for another cause before the redirect:
- destination_headers `test_folded_screens_box_owning_destination_in_nav`;
- three phase1_visual_audit CSS and selector nodes;
- one phase6 selector node.

The two private-profile nodes:
- **Mounted UAT:** it fails in its child with `AttributeError: '_ScriptedWatchlistsGateway' object has no attribute 'cached_context_window'`. The fake is in `Tests/QA/test_console_watchlists_workflow_uat.py`. With that method added, Linux then fails with `mounted Console loop did not settle: stage=5`.
- **empty_setup_states clean-run node:** it failed 2 of 4 runs on Linux because `#console-setup-modal-action` was not displayed.


One QA node, moved here from TASK-45911: `Tests/QA/test_console_watchlists_workflow_uat.py::test_no_preset_briefings_use_first_run_persisted_defaults_everywhere`.
- It re-points `TLDW_CONFIG_PATH` with a bare setenv, so it fails with the redirect signature.
- TASK-45911 tried `select_config_source` and still got `config_source_not_installed`: some module kept the replaced source.
- It belongs here because any change to that file makes the PR smoke also run the mounted UAT (an importer of its `_ScriptedWatchlistsGateway`).

## Acceptance Criteria
- [x] Each listed node is traced to its cause, either test drift (the product changed on purpose) or a product defect, with the evidence named
- [x] Test drift is re-pinned to the shipped behaviour, and product defects are fixed or filed, with no assertion weakened
- [x] The QA briefing-defaults node passes with its config selected through a supported seam
- [ ] All 12 files keep the bootstrap profile (module marker, or `@private_profile_test` for writer nodes) and pass on macOS and in a Linux run with no different-cause red left
- [x] The files green afterwards are proposed for the UI pull-request lane

## Implementation Plan

1. Start from the marker-only change (8b69ae2111, staged on `arch/bl-wlui-rest` at b93081dca2) and list every red node in the 12 files, the QA file and the mounted UAT, with serial macOS re-runs to separate load and read-denial noise from real reds.
2. For each node, find the commit that changed the behaviour it pins (`git log -S` on the selector, copy or API; product code read end to end). Drift is re-pinned to the shipped behaviour, citing the commit next to the change; nothing is skipped or xfailed, and no assertion is loosened.
3. Each product defect is filed as its own task, and its nodes are left red, with the reason recorded here.
4. QA briefing node: find which modules kept the collection-time config source, and select the test's config with `select_config_source`, binding those modules' namespaces; add `cached_context_window` to `_ScriptedWatchlistsGateway`.
5. Mounted UAT: find why the Linux run stalled at stage 5 and fix it through the product's own seams.
6. Verify: every changed file twice at -n 4 on macOS plus serial re-runs of failures, a Linux run (CI image, no network, read-only tree), one negative control per kind of fix, the PR smoke selection from `tier_policy`, preflight, and ruff.

## Implementation Notes

Branch `arch/bl-wlui-rest`, rebased onto dev 3a9adfec6a (#4143), on top of b4033c6b74 (TASK-45970, PR #4134). The 12 files keep the bootstrap profile from 8b69ae2111: a module marker, with `@private_profile_test` on the two writer nodes (mounted UAT, empty-setup clean run). Every change is test-side; no product file changed. Each re-pin cites its commit in a `TASK-45973:` comment beside it.

### Causes and actions, per node

**Test drift: the product changed on purpose, re-pinned**
- destination_headers `test_folded_screens_box_owning_destination_in_nav`: the "research" route moved to its own Research destination (f9184ed33b).
- phase1_visual_audit and phase6 selector tables (the 6 size-matrix nodes no longer stall at `workflows`): Artifacts left the nav (01917fee3a), MCP folded into Settings (42a5106c41), Meetings, Plugins and Kanban joined it (bc99ffb68a, 177a2936c7, 04233174e6), and `#workflows-shell` became `#workflow-authoring` (c7fe03ab08).
- phase1_visual_audit CSS pins: the setup error band went from 15% to 25% (c7417cc518, TASK-34100.6), and the 5/7 dimensions moved onto `$ds-size-5`/`$ds-size-7` tokens (6f720199b7, ADR-161); the tokens are asserted to stay 5 and 7.
- destination_shells:
  - Library service-failure copy is now "<what> · <reason>." (c9b3f3a77b, task-31632).
  - `#external-models-view` mounts only when its provider view is active (fdddcd2058).
  - Workflows copy and ids follow session execution (12a15a36ea) and the authoring restore in a mount worker (c7fe03ab08, 47a0526ae5). The empty-state node now waits for the authoring panes, and asserts the old "No active workflow run" copy is gone.
  - Schedules follow buttons are enabled at the end of `load_tasks` (48d01048ae, #2354); a bounded wait for the enable replaces the immediate read.
- content_pane:
  - `j` skip: a published page is search-authoritative (1c095a91c6), so the node types into the search box instead of setting `search_query` behind it. It holds the debounced reload back (`list_reader_items_page` gated) and presses `j` in that window, the only one in which the rendered rows and `_loaded_items` differ. After the reload commits, both have lost 'Hide me', so a `j` that walked `_loaded_items` would also pass (the review's finding; the earlier version of this node did pass with that regression). The node is red on TASK-45982 (below).
  - Mark-unread: #2113 (0bde972ca8) patches the reader's dict after every status write, so the dict is no longer stale on its own. The node checks that patch, then sets the dict back to the stale `reviewed` before pressing, so the refusal can only come from the backend gate (`_item_status_write_allowed`).
- create_form_destination and source_create_form: since 0e86631706, the backend- and type-dependent fields stay mounted and are hidden in place. `display` is asserted instead of absence. On a server backend the destination is disabled, offers only Unassigned, keeps the draft destination, and drops out of the tab walk.
- destination_shell (10):
  - Tree scopes commit only after the items snapshot publishes (56b9cc51ad, #2138); the scope nodes wait for the commit (`_wait_for_committed_scope`).
  - Re-run is armed only for a retryable failed run (5ef7f5ccd5); fixtures carry `connection_failure`, and the copy re-pin follows the new failure text.
  - A local Check now goes through the operation coordinator (7f1dca961e); the fakes sit on `accept_checks` and `wait_for_terminal_run`.
  - Navigation commits only when the target owns the stack (939dee8dc2, #2365); the fake `switch_screen` mirrors that.
  - Items load through `list_reader_items_page` (0bde972ca8).
  - The first-run body is recomposed when the watchlist count lands (`recompose=True`, ae40f7f559).
- source_row_click_selects: Check now via the coordinator (7f1dca961e), as above.
- select_option_overlays `test_picking_a_status_filters_the_items_list` (red once under load in this task's runs, not in the original list): since #2113 a status change re-pages from the backend, replacing rows set on the pane by hand. The two rows are now seeded in the local backend (one triaged to ingested), and the node waits for the pane to hold the committed page.
- QA `test_no_preset_briefings_use_first_run_persisted_defaults_everywhere`:
  - A bare `TLDW_CONFIG_PATH` setenv fails admission, so the config is selected with `select_config_source`.
  - Two modules kept the replaced source through import-time bindings: `provider_setup_persistence` (`apply_settings_mutation_to_cli_config`) and `Subscriptions_DB.py:69` (`get_cli_setting`, reached from `add_subscription` → `_default_auto_pause_threshold`). Both namespaces are bound.
  - Once those were bound the node still failed, now with an empty briefing window. The items were stamped 2026-08-29 (9eab6e6450), and a first briefing reads only the last 7 days (a0e50d8cc7), so this time bomb went off on 2026-09-05. Items are now stamped relative to the clock.
- QA `test_external_mcp_boundary_is_metadata_and_receipts_only` and `test_console_round_trip_...`: both are readers on the redirect signature and now carry `bootstrap_profile`. external_mcp passes; round trip, see TASK-45979.
- Mounted UAT:
  - `cached_context_window` was added to `_ScriptedWatchlistsGateway`; the Console reads it at compose (0077b872f1).
  - Linux "did not settle: stage=5" cause: since cf3ab5e2c8 (TASK-34100.5.3) plain chat offers a light tool surface without `find_tools`/`load_tools` or Watchlists tools until Full agent tools is on. Every call came back "Tool not permitted", so no check receipts ever existed and the gateway waited at stage 5. The same happened on macOS. The node now turns the product switch on (`save_setting_to_cli_config("tools", "full_agent_tools_enabled", True)`), as the character-tools mounted UAT does (8f07af89fa).
  - The approval lookup follows a2fcbe61bc: a single-call card's fast-approve lives in `#approval-single-actions`, and the card is matched by round id.
  - `_cli_no_splash` (the shipped `--no-splash` seam) removes the 7 s splash from its 10 s ChatScreen budget.

**Waits that settled on the wrong signal (Linux or load races)**
- empty_setup_states clean run: `_screen_text` reads every Button label, shown or not, so the wait could pass before the setup action was displayed. The wait now also requires the action's display, which stays asserted below.
- destination_shells `test_workflows_existing_approval_is_followed_in_console_without_run_controls` (Linux only): the click landed mid authoring recompose; the node now waits for the authoring panes first.
- content_pane snapshot-modal nodes (full page, previous, remote markup): a pushed modal is on the stack before it composes; the wait now also requires `#svm-body`.
- content_pane `_select_first_item_with_inspector` (all 4 snapshot nodes; red once at -n 4 after the rebase, `NoMatches '#inspector-full-page-button'`): a fixed 0.3 s pause raced the inspector rebuild. It now waits for the snapshot buttons.
- destination_shell `test_a_background_tree_reload_repaints_the_artifacts_scope_note` (red once in the Linux run after the rebase): it switched to Artifacts before the Read scope committed (56b9cc51ad), so the note showed the unscoped copy. It now waits for the commit like the other scope nodes. The product is right here: `watch_tree_scope` refreshes the briefings (and the note) when a late commit lands on Artifacts.
- destination_shell, four Runs nodes (`test_a_running_run_poll_cannot_resurrect_a_cleared_tree_scope`, `test_moving_the_tree_disarms_run_actions_selected_before_the_move`, `test_rerun_busy_state_survives_a_mounted_runs_pane_rebuild`, `test_external_local_check_now_paints_the_selected_run_as_checking`; the last red once in the smoke run): they hand-set rows right after switching to Runs. The section's own `_load_runs` (started synchronously by the switch) could publish the database's empty list after that, wiping the row before `select_run_by_id`, so nothing was selected and the Re-run button read 'Re-run source'. A probe that gated `list_runs` until just after the rows were set reproduced it every time (op key None), and passed with the wait. They now wait for `_pending_runs_refresh_generation is None` (`_wait_for_runs_load`), and two also assert the selection reached the screen.
- destination_shell `test_scope_survives_a_region_toggle` (red once serially) and `test_tree_selection_sets_the_screen_scope` (same shape, found in review): both scoped to watchlist 7, which never existed. Since #2138 (56b9cc51ad) `_reconcile_tree_navigation` sends a scope naming a missing watchlist back to All, and a Read scope commits only after its page publishes, so the nodes passed only when the tree snapshot landed first. They now scope a real watchlist and wait for the commit. `test_scoped_rows_follow_the_tree_scope` no longer waits for the All scope it starts in; that wait synchronised nothing.
- destination_shell `test_console_briefing_inspect_navigates_shell_to_exact_loaded_row` (red once serially, once at -n 4): its poll called `query_one` for `#artifacts-table`, which ArtifactsPane rebuilds on every `recompose=True` write (`briefings`, `scope_label`, `can_generate`). The poll now keeps going while the table is absent; the assertions are unchanged.
- destination_shells `test_library_destination_service_failure_uses_recovery_copy` (red once at -n 4) and content_pane `test_opening_an_item_repaints_its_row_in_the_list` (red once serially): fixed pauses (0.2 s, 0.6 s) replaced by `_wait_for_library_snapshot` (the file's helper; `_library_loaded` is set on the failure path too) and a bounded wait for the repaint.
- content_pane `test_the_open_item_survives_a_same_page_rebuild` (red once at -n 4 and once on Linux): its unread filter re-pages from the backend since #2113 (0bde972ca8), and fixed pauses (0.3 s, 0.5 s) lost to that page and to the mark-read write. It now waits for the filtered page to commit, then for the write, both bounded.
- content_pane `_mount_items_screen` (the shared setup of most content_pane nodes): 0.3 s plus 40 bare pauses ran out before the first page published at load ~56 on Linux (`test_opening_an_item_does_not_cancel_unrelated_background_work`, 0 of 3 items). It now polls for up to 10 s, re-querying the pane, until the committed page (`screen._loaded_items`) matches the pane, with the same assertion. Without the old fixed pause the pane could hold rows before the screen committed them (an IndexError on `_loaded_items[0]` on Linux). It may also explain part of the one-off content_pane cluster in the load ~29 macOS run (not proven).
- content_pane `test_mark_unread_refuses_to_overwrite_an_item_ingested_by_the_real_gesture` (red once on Linux): the Ingest patch to the reader's dict (#2113) lands on the UI side after the DB write the node waited for, so read at once it could still say `reviewed`. It now waits for the patch, bounded, then asserts it as before. Its first step read `selected_entity` after a fixed 0.5 s pause, which lost once serially at load ~25 to the reader's hydrate worker (`_load_item_content`; then 3 of 3); it now waits, bounded.
- content_pane `test_a_workbench_rebuild_keeps_the_items_filter_search_and_selection` (red once at -n 4 during the review round, "the selection must survive"): its status filter re-pages from the backend (#2113), and a selection made before that page commits is dropped, because the hydrate worker started by `handle_item_selected` publishes only while the snapshot generation is unchanged (attributed by reading). Fixed 0.4 s and 0.5 s pauses are replaced by bounded waits. The re-review found the first wait still open: setting the status and then the search posts two `ItemsFilterChanged`, and if the "filter" reload builds its query after the second message it commits the final page while the debounced "search" reload still runs later and bumps the snapshot generation, dropping the hydrate. The node now waits for the debounced search reload's own commit (it records `_replace_items_snapshot(reason="search")` results), then for the reader's selection. Control: a temporary probe that forces that ordering and holds the hydrate until the search reload starts failed with the earlier wait (3 of 3, "the selection must survive") and passed with the new one (3 of 3). A third review pass found both waits could time out silently. Each now fails with its own message. The same review read a product path where the same-key dedupe awaits the very reload its exclusive worker cancelled, leaving the Read list on a stale page; it is filed as TASK-45984.

**The Meetings teardown red (destination_shells, on the original list)**
- `test_primary_destination_wrappers_mount[meetings]`, `test_destination_action_buttons_explain_their_outcome[meetings]`, `test_meetings_workbench_and_transcript_pane_have_real_height`: the first Meetings node of a run failed teardown with "Native app workers remain uncertain; config retirement refused" and an executor-join timeout. `MeetingsScreen._run_prepare` (a thread worker started on mount) builds the transcription facade by importing `Local_Ingestion.transcription_service` (`meeting_owner.py` `_default_facade_factory`, b497c00a6c). A probe sampled that thread still importing 3.1 s after mount on macOS, past the 3.0 s executor join in `retire_test_app_owners`; Linux imports in time. CoreAudio was ruled out (a timed `sounddevice` import and device query took 0.54 s). The three nodes now wait for the screen's own `meetings-prepare` worker (`_wait_for_meetings_prepare`). Control: with the wait reverted the first Meetings node errored in teardown in 2 of 2 serial runs; with it, 9 of 9 passed at load 31-37.

**Product defects, filed, with their nodes left red**
- TASK-45975: destination buttons without outcome tooltips (library, schedules, settings), 3 nodes.
- TASK-45976: `#watchlists-backend-select` focus cue at 1.70:1, under the 2.0 floor ($ds-focus-bg, 1a1b5c19e0), 1 node.
- TASK-45977: Plugins `aclose` raises `CancelledError` after a cancelled worker start. Since the matrices visit Plugins, the size-matrix nodes fail in app teardown. After the rebase: serial macOS fails 5 of 6 every time (3 runs; phase1 `compact` passes), -n 4 varies (0 to 2 of 6), and the second Linux run failed all 6. Its notes carry this.
- TASK-45978: completed Watchlists receipt cards fill the auto-height task surface (e7380ff815, task-32287) and push the final reply off screen. The mounted UAT now runs the whole loop and fails at its screenshot assertion.
- TASK-45979: the QA round-trip node's loopback feeds are refused by the egress guard: agent-created sources have unknown provenance since cd65558bc9. This is drift outside this task's node list, and the re-pin is not a one-liner.
- TASK-45982 (filed later, below): content_pane `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read`, 1 node. It fails at "the search filter must hide 'Hide me'": while the reload is held, the pane shows the unfiltered page as the search result.

**Found later and filed separately (this task's five task IDs were used up)**
- llama.cpp snapshot manager: `LlamaCppSnapshotManager._paint` (a service subscription and 1 s timer callback) checks `is_mounted` and then `query_one("#snapshot-slots")`. Two size-matrix nodes failed once at -n 4 with that NoMatches as the matrix left the model-management destination. This looks like a paint during removal; it is attributed by reading and was seen in one run only. It sits outside these files; filed as TASK-45983.
- Watchlists daily-report banner: `_resolve_daily_report_banner` (5a7c1c38ba, TASK-21513) awaits `list_briefing_schedules` on a thread and then calls `self.mount(banner, ...)` without checking the screen is still attached. Two destination_shell nodes that leave the screen after 0.1 s (`test_centre_hosts_the_tab_strip`, `test_the_selected_object_block_sits_above_console_actions`) failed once each at -n 4 under load above 29 with `WorkerFailed: MountError("Can't mount widget(s) before WatchlistsCollectionsScreen ... is mounted")`. The error names the screen as the mount target, and this is the only `self.mount` on it; attributed by reading, not reproduced on demand. Both pass serially (3 of 3 each). A guard before the mount would fix it; it predates #4143. Filed as TASK-45981.
- Watchlists Read search: `_supersede_items_query_intent` calls `_push_items_pager_state()` without clearing `_items_search_results_authoritative`. Typing a search term therefore re-seeds the pane with the previous page's authority, and the unfiltered page shows (including rows the term excludes) until the debounced reload lands. A Linux probe showed `auth=True` with the unfiltered rows 0.06 s after typing. j_skips now presses `j` while the reload is held, and is red on this. Filed as TASK-45982.

**Environmental or load, not counted**
- macOS read denial (EPERM): tools_hub nodes, character-session seed nodes, an architecture import scan, run collection deaths, and one preflight check. Re-run each time; never counted.
- `private_sqlite_helper_unavailable` under load: j_and_k, switching_to_notifications, feeds_region, mark_unread, selecting_an_item, tools_hub footer. Each passed when re-run serially.
- One -n 4 run at load ~29 (12 min instead of 6) also failed eight content_pane and destination_shell nodes that were never red elsewhere (j/k navigation, html item, tree expansion, tab strip). All passed 3 of 3 serially, and in the Linux runs.

### What #4143 changed
- Its product diff (`_refresh_centre_status`, a header refresh that keeps the tab strip; `startup_reconcile.latest_row_id` ceilings for the briefing and cast sweeps; docstrings) changed none of this task's node outcomes. Every classified node was re-checked on the rebased tree. It touches neither the search-authority path nor the banner worker above, and nothing in Plugins.
- run.sh's per-label TMPDIR (04:15Z): the negative controls were re-run under the new run.sh (6 files reverted to the marker-only 8b69ae2111 versions). 10 failed and 1 passed, node for node the same as under the old run.sh; only the temp paths in the messages changed. Restored byte for byte (sha256 OK).
- The size-matrix outcome moved: before the rebase, serial macOS failed 6 of 6; after it, 5 of 6 every time (phase1 `compact` passes). Load also differed (about 16 then, 10 to 30 after), so this is not pinned on #4143 or on TMPDIR. TASK-45977 carries both.

### Verification (rebased tree)
- PR smoke: `tier_policy.select_changes` on `git diff --name-status b4033c6b74 HEAD` (19 changed files, 77 targets), run at -n 4 on the final tree: 16 failed, 471 passed, 1 skipped, at load ~56. The 16: 8 filed nodes (TASK-45975 ×3, 45976, 45977 ×2, 45978, 45979); 6 EPERM; 1 helper-unavailable (tools_hub footer; then 3 of 3 serially); and 1 banner MountError (`test_the_selected_object_block_sits_above_console_actions`; then 3 of 3 serially). Earlier smoke runs on the rebased tree: 9, 26 and 15 (+2 errors) failed. Each extra red was either EPERM or helper-unavailable, or a race fixed above.
- Changed files at -n 4 on macOS (13 files, final tree, load ~30-50): 9 failed, 349 passed, 1 skipped. The 9 are 5 filed nodes (TASK-45975 ×3, 45976, 45979), 1 EPERM (mounted UAT), 1 helper-unavailable, and 2 size-matrix nodes. Those two failed this time with `NoMatches '#snapshot-slots'` from `LlamaCppSnapshotManager._paint` instead of the TASK-45977 frame; see below. The smoke run above is the other -n 4 run of every changed file.
- Linux (CI image `tldw-chatbook-dec10-ci:local`, `--network none`, tree read-only, -n 4):
  - before the last fixes: 13 files, 7 failed, 351 passed, 1 skipped (6 filed nodes plus open-item, since fixed);
  - the three re-edited files: only the 3 TASK-45975 nodes failed (248 passed);
  - final tree: 13 files, 7 failed, 351 passed, 1 skipped at load ~56: the 6 filed nodes (TASK-45975 ×3, 45976, 45978, 45979) plus `test_opening_an_item_does_not_cancel_unrelated_background_work`, fixed afterwards by the `_mount_items_screen` time bound. The 6 size-matrix nodes passed.
  - content_pane after the last fixes: 61 of 61 on Linux (-n 4), and on macOS at -n 4; the two last-fixed nodes 3 of 3 on Linux and 3 of 3 serially on macOS.
- Serial macOS re-checks after the rebase:
  - 11 nodes ×3: 33 of 33;
  - 21 nodes ×3: 59 of 63 (the 4 reds were later fixed above);
  - fixed nodes: 12 of 12, 3 of 3 and 9 of 9;
  - smoke reds: z-focus, empty-log and selected-object 3 of 3 each;
  - size matrix ×3: 5 of 6 red every time (TASK-45977).
- Negative controls:
  - marker-only revert (above): 10 of 11 red.
  - Runs-load race: a probe that gated `list_runs` failed without the wait and passed with it.
  - Meetings wait (above): revert 2 of 2 red; with the wait, 9 of 9 green.
  - The workflows race does not reproduce on macOS; its control is the Linux before/after (red in lx1, green since), as for clean-run and the earlier j_skips version (Linux loop 4 of 4; j_skips now has its own control, below).
- Preflight: 9 of 12 checks passed in the full run. The 3 that hit EPERM were re-run alone: the textual worker contract and timestamp writers passed on macOS; the diagnostic inventory hit EPERM three more times on macOS and passed in the Linux image (read-only tree). The final full run (with this task file in place) exited 0, with all 12 checks passing.
- Ruff: `ruff check --select F` on the changed files gives the same 3 F401 as the base (pre-existing: `inspect`/`AsyncMock` in destination_shells, `App` in destination_headers). `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, all at or under baseline).

### Review round (2026-12-12)
A local review of b4033c6b74..c35bcef8d8 found the j-skip node no longer tested skipping, the mark-unread node had lost its stale-dict proof, the tree-selection node had the region-toggle node's unseeded scope, and one scope wait synchronised nothing. All four are fixed above. Controls (each product patch was local only; the screen file was restored afterwards, sha256 OK):
- j-skip: on the shipped product, red at the TASK-45982 assertion every run. With a local TASK-45982 fix (`_supersede_items_query_intent` clearing the authority), 3 of 3 passed. With that fix plus `_navigate_item` walking `_loaded_items`, 2 of 2 failed at the `j` assertion (it opened 'Hide me'), while the previous version of the node passed with the same regression.
- Mark-unread: with a guard that decides from `event.item` (and no backend gate) patched in, the new node fails (the Ingest is overwritten); the previous version passed.
- Scope seeding: a temporary probe that lands a tree snapshot while the scope's first page is held failed for the unseeded watchlist 7 and passed for a seeded one. The probe was deleted.
- Rebuild node (re-review): the ordering probe above, 3 of 3 red with the earlier wait and 3 of 3 green with the search-reload wait; deleted after the runs. After the fix: the node 3 of 3 serially; the file at -n 4 on macOS 1 failed, 60 passed, and on Linux 1 failed, 60 passed (j-skip, TASK-45982, both times).

Runs on the final test tree:
- macOS, the two changed files at -n 4, twice: 1 failed, 161 passed each time (j-skip, TASK-45982). The two runs before the rebuild-node fix: 1 failed, 161 passed; then 3 failed, 159 passed (j-skip, the rebuild node, 1 EPERM).
- macOS serial, the four nodes fixed in this round, 3 times: 12 of 12.
- Linux (CI image, `--network none`, read-only tree, -n 4), the two changed files: 1 failed (j-skip, TASK-45982), 161 passed.
- PR smoke: `tier_policy.select_changes` on `git diff --name-status b4033c6b74 HEAD` (22 changed files, 77 targets, the same list as before), at -n 4: 11 failed, 476 passed, 1 skipped. All 11 are filed nodes: TASK-45975 ×3, 45976, 45977 ×4 (size matrix, `CancelledError`), 45978, 45979, 45982. No EPERM, helper or banner red in this run.
- Ruff `--select F` on the changed files: the same 3 pre-existing F401 as the base. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings).
- Preflight (`scripts/preflight.sh`, this task file in place): exited 0, all derived-artifact checks passed, first run.

### Proposed UI pull-request lane entries (not applied; `scripts/ui_pr_gate_census.txt` untouched)
- Green now on macOS and Linux, apart from the load and EPERM noise above:
  - `Tests/UI/test_destination_headers.py`
  - `Tests/UI/test_watchlists_create_form_destination.py`
  - `Tests/UI/test_watchlists_source_create_form.py`
  - `Tests/UI/test_watchlists_source_row_click_selects.py`
  - `Tests/UI/test_product_maturity_phase1_empty_setup_states.py`
- `Tests/UI/test_watchlists_destination_shell.py`: green, but it should join after the banner guard lands (TASK-45981); its two quick-exit nodes can hit that MountError under load.
- Join after their tasks land:
  - phase1_visual_audit and phase6_focus_visual_sweep: TASK-45977;
  - test_destination_shells: TASK-45975;
  - test_watchlists_select_option_overlays: TASK-45976;
  - test_console_watchlists_mounted_uat: TASK-45978;
  - test_watchlists_content_pane: TASK-45982 (its j-skip node);
  - `Tests/QA/test_console_watchlists_workflow_uat.py`: TASK-45979 (if QA joins a lane).

### Acceptance criteria status
- AC1, AC2, AC3 and AC5 are met.
- AC2: every drift is re-pinned to the shipped behaviour, and the two assertions the local review found weakened (j-skip, mark-unread) test what they were written for again, each with a control. Every product defect found is filed: TASK-45975..45979, then the daily-report banner mount (TASK-45981), Read search authority (TASK-45982) and the llama.cpp snapshot paint (TASK-45983).
- AC4 is not: the filed defects keep 12 nodes in the 12 files red (TASK-45975 ×3, 45976, 45977 ×6, 45978, 45982), plus the QA round-trip node (TASK-45979). The banner race (TASK-45981) can still fail two destination_shell nodes under load.
