---
id: TASK-45970
title: Watchlists UI tests fail on the config redirect and on bootstrap creation under load
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 21:45'
updated_date: '2026-12-12 01:21'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/conftest.py
  - Tests/UI/test_watchlists_overview_loading_state.py
  - tldw_chatbook/Backup_Recovery/raw_participants.py
---

## Description

Reported by another session working on the Watchlists reds (2026-12-11) and partly reproduced here.

1. **Config redirect in Tests/UI.** `Tests/UI/test_watchlists_overview_loading_state.py` fails 3 of 4 nodes on dev d8e6e3b175 locally on macOS, run alone too, with `RecoveryRequired: raw_source_selection_changed` raised at `raw_participants.py:375`. This is the same signature TASK-45911 removed from unlaned directories, but Tests/UI was outside that sweep. The other session counted 387 of 403 failures with this signature across the 42 Tests/UI files that open the Watchlists screen (at -n 6). The largest are:
   - `test_watchlists_destination_shell.py` (97);
   - `test_destination_shells.py` (65);
   - `test_watchlists_run_detail.py` (47);
   - `test_watchlists_source_create_form.py` (35);
   - `test_watchlists_content_pane.py` (28).

   None of those five files is in `scripts/ui_pr_gate_census.txt`, so no pull-request lane sees them.
2. **Bootstrap creation under load in Tests/Watchlists.** `bootstrap_creation_unsettled`, raised from `_seed_watchlist` and `_build_test_app`, caused 4 of 12 intermittent failures across two whole-directory runs at -n 6 under load, on different nodes each time. One example is `test_watchlists_artifacts_pane.py::test_keep_button_disabled_without_a_complete_selection_or_chachanotes`.

## Acceptance Criteria
- [x] The cause of the Tests/UI redirect failures is named, including why the macOS run trips it and whether a Linux run does
- [ ] Every Tests/UI file that opens the Watchlists screen passes the redirect check, through the same fix family as TASK-45911 (enrollment or a source-selection call), with no node weakened
- [ ] The cause of `bootstrap_creation_unsettled` under load is named, and the Watchlists seed path waits for its condition rather than failing on a race, or the product race is fixed
- [x] The affected files run on a pull-request lane, or the task notes say why not

## Implementation Plan

1. Enumerate the Tests/UI files that open the Watchlists screen (the screen's route id, class or modules) and run them at -n 4 on 647f3e6484 with junit XML and a scratch probe that logs every `raw_source_selection_changed` raise per node, so swallowed raises are counted too.
2. Name the redirect cause from the raise frames and the conftest/config code; check the Linux side in a Linux container from the same tree.
3. Per signature file: a module `bootstrap_profile` marker when no node selects or writes its own config; `@private_profile_test` for a node that does. Re-run the same files at -n 4; list different-cause reds left.
4. Negative control: revert one file's marker, show the signature back, restore byte for byte (sha256).
5. Reproduce `bootstrap_creation_unsettled` in Tests/Watchlists under load with a probe that records which ancestor held the creation intent and every thread's stack; fix where the boundaries allow, else report the location.
6. Propose PR-lane entries in these notes; preflight, ruff.

## Implementation Notes

**Shipped split (2026-12-12).** This PR ships 11 of the 23 files. Each is green with its marker:
- test_shell_destinations;
- test_watchlists_check_now_failure, _check_now_progress, _check_now_skipped, _item_actions, _overview_loading_state, _rail_counts_and_scope, _read_status, _run_detail, _source_frequency_control, _source_vocabulary.

The pull-request smoke runs a PR's own changed test files. With all 23 files, it would have run 19 of them, about 10 of which still have the different-cause reds listed below, so the PR could not go green. The other 12 files keep their markers back until their fixes land in TASK-45973; the full change stays on the local commit 8b69ae2111. That is why AC #2 is reopened.

`test_shell_destinations.py::test_legacy_routes_resolve_to_master_destinations` was red on the smoke run. It is a private-profile node, so the marker does not touch it, and the earlier count of it as EPERM was wrong. The cause is test drift: task-35150 (2026-10-16) moved `tools_settings` from the MCP destination to `("settings", "settings")`. The other 27 routes in the table resolve as pinned. Re-pinned; negative control: the old pin fails with `('settings', 'settings') == ('mcp', 'tools_settings')`, the new pin passes, and the file was restored byte for byte.

Smoke selection for this PR (`tier_policy.select_changes` on the diff): the 11 files, plus `test_watchlists_inspector.py` (an importer), `Tests/test_smoke.py` and two base targets. Locally at -n 4, at load 28-41:
- run 2: 247 passed, 1 failed. The failure was the route drift above, since fixed.
- run 4, after the fix: 241 passed, 7 failed. All 7 were `private_sqlite_helper_unavailable`, an environment failure under load. Serially, 6 then passed. The seventh, `test_the_inspector_check_now_button_shows_the_same_busy_state`, ran out of its 40-pause poll for the Inspector button and then passed 3 of 3.
- runs 1 and 3 hit macOS EPERM and are not counted.

The swallowed splash-setting save in `test_console_live_work_handoffs.py` (below) is filed as TASK-45974.

Part 1 is fixed: the 23 Tests/UI files that failed with `raw_source_selection_changed` now raise it nowhere (387 signature failures before, 0 after, at -n 4). 22 files take a module `bootstrap_profile` marker. Two writer nodes run under `@private_profile_test`. Part 2 (`bootstrap_creation_unsettled`) did not reproduce in three whole-directory runs, so AC #3 stays open and the status stays In Progress. Lanes are proposed below, not edited, as briefed.

Base: origin/dev 647f3e6484. This includes the reporter's d8e6e3b175; the 9 commits between them touch no Backup_Recovery, Subscriptions or Tests/Watchlists code. Fix commit: 8b69ae2111. Evidence and scratch probes are in `/private/tmp/claude-501/s/100002625798/scratchpad/wlui/`; they are never committed.

**Cause (AC #1).**
- The test-side action is the root conftest's autouse `isolate_test_environment`. For every node outside `keep_bootstrap_profile` it calls `monkeypatch.setenv("TLDW_CONFIG_PATH", tmp_path/test_data/config/config.toml)`, and it moves HOME and the XDG roots too.
- `tldw_chatbook.config` registered its raw participant at its first import, which happens during collection. It registered with `selected` set to the bootstrap config path.
- The test's first guarded config read runs this chain: `Tests/UI/app_factory.build_test_app_config` -> `config.load_settings` -> the config participant's guarded operation -> `raw_participants.scope` -> `config_participants.binding()`. The binding recomputes `lexical_path(_get_effective_config_path())` from the environment, sees the per-test path, and `_register_raw_participant` refuses at raw_participants.py:375.
- This contract has been in place since #2642 (24094f23d5, merged 2026-09-16), as TASK-45911's notes record.
- Why macOS: nothing platform-specific is involved. The comparison is lexical, and macOS is simply where these files get run. None of the 23 files is in `scripts/ui_pr_gate_census.txt`, which is the only PR lane for Tests/UI. test.yml runs only on workflow_call or dispatch, and nightly-deep is disabled (ADR-366).
- Linux trips it too. The check used the Linux container `tldw-chatbook-dec10-ci:local` (kernel 7.0.14-linuxkit, `--network none`, tree mounted read-only):
  - origin/dev's `test_watchlists_overview_loading_state.py`: 3 failed, 1 passed, with the same raise at raw_participants.py:375.
  - With the fix, that file plus `test_watchlists_source_vocabulary.py` and `test_watchlists_check_now_progress.py`: 27 passed.

**Fix (AC #2).**
- 44 Tests/UI files open the Watchlists screen. The signature appeared in 23 of them, and 21 had no signature. A scratch plugin logged every `raw_source_selection_changed` raise per node, including raises that were caught. The only swallowed raises were in `test_console_live_work_handoffs.py`: all 80 private-profile parents swallow one refusal in the autouse `_disable_unrelated_splash_animation` `save_setting_to_cli_config`. That causes no node failure, but the setting is silently not saved.
- **Module `bootstrap_profile` marker (22 files):**
  - test_destination_headers, test_destination_shells, test_product_maturity_phase1_empty_setup_states, test_product_maturity_phase1_visual_audit, test_product_maturity_phase6_focus_visual_sweep, test_shell_destinations;
  - test_watchlists_check_now_failure, _check_now_progress, _check_now_skipped, _content_pane, _create_form_destination, _destination_shell, _item_actions, _overview_loading_state, _rail_counts_and_scope, _read_status, _run_detail, _select_option_overlays, _source_create_form, _source_frequency_control, _source_row_click_selects, _source_vocabulary.
  - None of them selects a config of its own. In-place `app.app_config` writes are handed back after each test by TASK-36478's `_restore_bootstrap_profile_config`.
- **`@private_profile_test` (2 nodes):**
  - `test_console_watchlists_mounted_uat.py::test_mounted_app_drives_console_approvals_receipts_and_navigation` persists a provider setup.
  - `test_product_maturity_phase1_empty_setup_states.py::test_clean_run_setup_and_runtime_blockers_expose_recovery_copy` re-pointed HOME, XDG and `TLDW_CONFIG_PATH` with a bare setenv, which is refused on either profile. It now writes the same minimal config bytes (`[chat_defaults]` OpenAI/gpt-4o) into its private profile's own config and drops the config caches.
- No assertion was changed.
- Ruff on the 23 changed files: 18 findings on the branch, 18 on origin/dev (same codes, all pre-existing).
- Preflight: every check passed. Three checks hit macOS EPERM on the first pass and were each re-run clean alone.

**Per-file counts.** Before = base4 (-n 4, origin/dev, 44 files). After = after1 (-n 4, 23 files, 507 nodes). "Left" = still red after re-running every after-run failure serially (`-p no:xdist`). Environment failures are not counted: private SQLite helper unavailable, and macOS EPERM in private children.

| file | before red / sig / nodes | after red / sig | left (different cause) |
|---|---|---|---|
| test_console_watchlists_mounted_uat | 1 / 1 / 2 | 1 / 0 | 1 (see below) |
| test_destination_headers | 8 / 7 / 8 | 2 / 0 | 1 |
| test_destination_shells | 65 / 65 / 90 | 16 / 0 | 8 |
| test_product_maturity_phase1_empty_setup_states | 3 / 3 / 5 | 0 / 0 | 0 (Linux flake below) |
| test_product_maturity_phase1_visual_audit | 6 / 3 / 6 | 6 / 0 | 6 |
| test_product_maturity_phase6_focus_visual_sweep | 5 / 4 / 5 | 4 / 0 | 4 |
| test_shell_destinations | 4 / 2 / 14 | 1 / 0 (EPERM) | 0 |
| test_watchlists_check_now_failure | 7 / 7 / 27 | 0 / 0 | 0 |
| test_watchlists_check_now_progress | 10 / 10 / 10 | 0 / 0 | 0 |
| test_watchlists_check_now_skipped | 1 / 1 / 1 | 0 / 0 | 0 |
| test_watchlists_content_pane | 28 / 28 / 61 | 2 / 0 | 2 |
| test_watchlists_create_form_destination | 19 / 19 / 19 | 2 / 0 | 1 |
| test_watchlists_destination_shell | 97 / 97 / 101 | 17 / 0 | 10 |
| test_watchlists_item_actions | 2 / 2 / 7 | 0 / 0 | 0 |
| test_watchlists_overview_loading_state | 3 / 3 / 4 | 0 / 0 | 0 |
| test_watchlists_rail_counts_and_scope | 15 / 15 / 17 | 0 / 0 | 0 |
| test_watchlists_read_status | 7 / 7 / 7 | 0 / 0 | 0 |
| test_watchlists_run_detail | 47 / 47 / 50 | 7 / 0 | 0 (2 helper-unavailable on the serial re-run) |
| test_watchlists_select_option_overlays | 10 / 10 / 11 | 2 / 0 | 1 |
| test_watchlists_source_create_form | 35 / 35 / 35 | 6 / 0 | 4 (+1 helper-unavailable) |
| test_watchlists_source_frequency_control | 4 / 4 / 4 | 0 / 0 | 0 |
| test_watchlists_source_row_click_selects | 6 / 6 / 10 | 2 / 0 | 1 |
| test_watchlists_source_vocabulary | 11 / 11 / 13 | 0 / 0 | 0 |
| **total** | **394 / 387 / 507** | **68 / 0** | **38** |

- After the fix the raise probe saw no raise anywhere in the run.
- Of the 68 after-run reds, 17 were helper-unavailable in the -n 4 run and 6 were EPERM in private children. The 6 EPERM nodes were not re-run. The other 62 were re-run serially:
  - 21 passed (load-sensitive under -n 4);
  - 3 failed helper-unavailable;
  - 38 failed for a different cause.
- Of the 38, 33 were hidden behind the signature and 5 were already red for another cause on base. Single-process re-runs confirmed three of them alone: tree_selection_sets_the_screen_scope, j_skips_items_hidden_by_a_filter and backend_switch_preserves_the_complete_open_create_draft. The other three attempts hit EPERM.

**Negative control.**
- I copied origin/dev's `Tests/UI/test_watchlists_overview_loading_state.py` (sha256 fd0347e5...b38) over the fixed file (02e84efc...9ca).
- With origin/dev's file: 3 failed, 1 passed, all 3 with the signature.
- I restored the fixed copy; its sha256 matched 02e84efc7f25aea50cdbefe90bc2ce3de4517ad0f15ed1a96fc83dc438e3c9ca byte for byte. The restored file then passed 4 of 4.

**Different cause, left for filing (not fixed here):**
- Hidden behind the signature (33):
  - destination_shells:
    - `test_destination_action_buttons_explain_their_outcome[library|schedules|settings]`: buttons without outcome tooltips.
    - `test_library_destination_service_failure_uses_recovery_copy`: the copy changed.
    - `test_models_shell_keeps_external_paths_inside_the_dedicated_edit_view`: `#external-models-view` never appears.
    - `test_workflows_empty_state_offers_real_authoring_with_disabled_run` and `test_automation_destination_wrappers_explain_ownership[workflows-...]`: the Workflows copy and ids changed.
    - `test_primary_destination_wrappers_mount[meetings-...]`: teardown ExceptionGroup.
  - phase1_visual_audit and phase6: the `*_survive_terminal_size*` / `*release_terminal_size_matrix*` nodes (6 in all) never reach the `workflows` body.
  - content_pane:
    - `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read`.
    - `test_mark_unread_refuses_to_overwrite_an_item_ingested_by_the_real_gesture`: its own guard says the reader cache is no longer stale.
  - create_form_destination: `test_the_ignore_selectors_block_is_absent_for_feed_types`.
  - destination_shell (10): scope and tree-selection nodes (`'all' == 'watchlist'`, `10 <= 1`), gated Check now/Re-run never reaching the controller, `test_subscriptions_alias_preserves_watchlists_navigation_context`, the first-run copy reload, and the bracket-toggle items load.
  - select_option_overlays: `test_a_borderless_compact_select_has_a_visible_focus_cue[#watchlists-backend-select]`.
  - source_create_form: four nodes assert `not pane.query("#sources-create-frequency")`. The pane now keeps the field and hides it (`sources_pane.py:522`, `display = local_backend`), so these assertions are stale against the in-place display toggle.
  - source_row_click_selects: `test_check_now_acts_on_the_clicked_source`.
- Already red for another cause on base (5):
  - destination_headers `test_folded_screens_box_owning_destination_in_nav` (`AssertionError: research`);
  - phase1_visual_audit `test_first_run_css_defines_distinct_semantic_visual_states`, `test_first_run_css_stabilizes_provider_list_and_footer_dimensions` and `test_visual_audit_destination_body_selectors_cover_top_level_destinations`;
  - phase6 `test_phase6_visual_body_selectors_cover_top_level_destinations`.
- Private-profile nodes (macOS q8 and Linux):
  - **Mounted UAT:** the mounted case now fails inside its child with `AttributeError: '_ScriptedWatchlistsGateway' object has no attribute 'cached_context_window'`, raised from `console_spend_projection.cached_context_window_for_display`. The fake lives in `Tests/QA/test_console_watchlists_workflow_uat.py`. Adding the method, answered as the other fakes answer it (`resolve_context_window(settings.provider, settings.model or "")`), moves the failure on Linux to `mounted Console loop did not settle: stage=5`. Both are different causes, so neither is fixed here.
  - **Clean-run node:** green on macOS. In Linux runs of the same node, it failed 2 of 4 with the minimal config and 1 of 4 when the section was saved into the shipped template, each time because `#console-setup-modal-action` was not displayed. It is a timing flake, not a config difference.

**Bootstrap creation under load (AC #3, open: did not reproduce).**
- Attempts: Tests/Watchlists, whole directory, on this branch, with a probe that would have logged the ancestor holding the intent and every thread's stack.
  - -n 6 at load 13-19: 1048 passed, 7 failed;
  - -n 6 at load 23-29: 1026 passed, 29 failed;
  - -n 10 at load 24-26: 1042 passed, 13 failed;
  - a fourth -n 10 run died at worker start on EPERM and is not counted.
- That is 3165 node executions with 0 `bootstrap_creation_unsettled` and 0 probe records. The other reds are helper-unavailable, EPERM, and a set of different-cause reds in the six files another session is changing.
- An earlier one-hour watcher on TMPDIR and its ancestors, polling every 0.5 ms, saw no intent at all.
- **What the code allows:**
  - The refusal is raised only by `control_records._require_settled_ancestry` (control_records.py:102), when `.tldw-bootstrap-directory-create.pending` exists in any ancestor of the bootstrap root `HOME/.config/tldw_cli/recovery-bootstrap`.
  - Under the bootstrap profile, HOME is per xdist worker (`tldw_test_config_*/gwN/home`, created with plain mkdir). Only that worker's own process can write an intent there.
  - A serial trace of `test_watchlists_artifacts_pane.py` (90 nodes) counted 12,938 `_acquire_storage` calls across MainThread and the asyncio_N threads. None reached `admission_authority`, `_ensure` or the walk: in steady state the warm path never walks.
  - The warm path does stamp the absence of an ancestor intent (storage_admission.py:1495). Seeing one invalidates the warm path and sends the call down the cold path, which walks and refuses while the intent survives.
  - So the signature needs an `_ensure` creation in HOME, `.config` or `.config/tldw_cli` that `_Acquisition.initializing` does not serialize. Those creators are `service_storage.ensure_storage`, which creates `recovery/` beside the bootstrap root, and the admission calls in `register_pending`, capture, recovery, later_rollback, replacement and isolated_restore. Alternatively, an intent can survive an interrupted `_ensure`: it has no cleanup if `os.mkdir`, the record write or an fsync raises, or if the worker is killed.
  - In these runs, the only creations at test time were in 2 per-test-HOME nodes of `test_watchlist_name_and_copy.py`, single-threaded and taking up to 0.4 s under load.
- Nothing seen here names the reporter's trigger. The reporter's tree carried unpushed changes to Tests/Watchlists and `tldw_chatbook/Subscriptions/*`. A fix in `_seed_watchlist` would be in the forbidden `test_watchlists_artifacts_pane.py`. A product change to `_ensure` without a reproduction would be a guess, so neither was attempted.
- Next step: rerun the reporter's tree with `plug/wlui_probe.py` (`-p wlui_probe`, `RUN_EXTRA_PYTHONPATH` pointing at `plug/`). Its first record names the holder directory and the creating thread.

**Bootstrap creation: where the marker comes from (2026-12-12, dev 2ea33145bc).**
- A probe wrapped `control_records._ensure`, including the name `service_storage` imports, over two whole-directory Tests/Watchlists runs at -n 6 (1055 nodes each). It recorded 0 `bootstrap_creation_unsettled` refusals and 0 `_ensure` creations of a direct child of the shared temp dir. The 12 and 5 reds in those runs had other causes.
- Positive control: the same probe recorded one call in each of 5 workers, and 15 calls with 6 creations in one worker.
- Only `control_records._ensure` writes `.tldw-bootstrap-directory-create.pending`. So the Watchlists run never writes the marker the refusal finds. The intermittent refusals come from a marker another process left in the shared system temp dir (`/var/folders/.../T`), which is an ancestor of every test's data root, so the ancestor walk refuses for every run on the machine until it is removed.
- The local run wrapper now gives each run its own TMPDIR, which keeps a foreign marker out of the ancestry. Plain `pytest` and CI still share the system temp dir.
- AC #3 stays open. The cause is named, but it is not a race in the seed path, so "wait for its condition" does not apply: a stale marker never clears. What should own the remedy (the test harness's temp root, or the product's handling of a marker it did not write) is still to decide.

**Lanes (AC #4): proposed, not edited.** The brief barred lane and workflow edits in this task. The UI lane deals `scripts/ui_pr_gate_census.txt` by recorded duration (`check_ui_pr_gate_census.py`, sticky_shards). Proposed tail entries are the files green after the fix. The times are the -n 4 sums at load 13-30, so they overstate serial cost.
- `Tests/UI/test_watchlists_check_now_failure.py` (27 nodes, 50 s)
- `Tests/UI/test_watchlists_check_now_progress.py` (10, 72 s)
- `Tests/UI/test_watchlists_check_now_skipped.py` (1, 8 s)
- `Tests/UI/test_watchlists_item_actions.py` (7, 27 s)
- `Tests/UI/test_watchlists_overview_loading_state.py` (4, 26 s)
- `Tests/UI/test_watchlists_rail_counts_and_scope.py` (17, 76 s)
- `Tests/UI/test_watchlists_read_status.py` (7, 43 s)
- `Tests/UI/test_watchlists_source_frequency_control.py` (4, 26 s)
- `Tests/UI/test_watchlists_source_vocabulary.py` (13, 50 s)
- `Tests/UI/test_watchlists_run_detail.py` (50, 615 s at -n 4; long, so it needs its own duration charge)
- `Tests/UI/test_shell_destinations.py` (14, 18 s)

The other 12 files join once their different-cause reds above are fixed. Gating them now would turn the lane red. `test_product_maturity_phase1_empty_setup_states.py` waits for its Linux clean-run flake. Tests/Watchlists is laned only for two files, listed by hand in derived-artifacts.yml, so laning it needs a workflow edit, which this task was not allowed to make.

**Files in this PR:** the 11 files listed under "Shipped split" (markers, plus the route re-pin in test_shell_destinations), this task file, TASK-45973 and TASK-45974. The other 12 files, including the two private-profile node changes, are on 8b69ae2111 for TASK-45973.
