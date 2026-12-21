---
id: TASK-47110
title: Five views paint into removed children when a worker finishes after they leave
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 05:50'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found five non-fatal sites of the removal-window bug. Each is a worker with `exit_on_error=False`, so the `NoMatches` is logged rather than ending the app. Each guard is `is_mounted` or a currency check that is not removal-aware. Line numbers are from the TASK-47106 branch (base dbac09a11f).
- **MCP recovery review.** `UI/MCP_Modules/mcp_workbench.py` `_record_mcp_recovery_review` (3449) checks `_mcp_recovery_current` (3312) after `local_external_catalog`, then calls `query_one(MCPInspector)` (3521).
- **Speech playground audio.cpp lifecycle.** `UI/Speech/speech_playground_pane.py` `_run_audio_cpp_lifecycle` (2164) guards with `is_mounted` only (2200) before its lookups at 2231 (via `speech_synthesis_mixin.py:201`) and 2284.
- **Studio TTS settings save.** `UI/Speech/speech_settings_pane.py` `save_preferences` (1296): `_set_busy(False)` in the `finally` (1329) reaches `query_one` (1278) past an `is_mounted`-only guard (1270), on the Unmount cancel as well; then 1346.
- **Project index binding card.** `Widgets/Settings_Widgets/project_index_binding_card.py` nested `run` in `_launch` (497/487): a token and `is_mounted` check at 569, then lookups at 299 (via `_keyword_inputs()`, 597), 304 and 650. `on_unmount` bumps `_visit` too late.
- **First-run provider discovery.** `UI/Wizards/first_run_provider_step.py` `_discover_selected_provider` (1183): `_owns_selected_discovery` (1154) is not removal-aware; the lookup is at `first_run_provider_detection.py:638` via 1265.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each site, a real-path test removes the view while its worker is pending and fails on dev
- [x] #2 After the fix each site paints nothing and logs no error once its view is leaving, and no guard skips persisting a result
<!-- AC:END -->

## Implementation Plan

1. Tests first, one per site, each driving the real worker and holding the view inside its removal window with `Tests/UI/removal_window.hold_exit`: MCP recovery review (Tests/UI/test_mcp_workbench.py), audio.cpp lifecycle (Tests/UI/test_speech_playground_pane_lifecycle.py), Studio save/revert/reset in the window and on the Unmount cancel (Tests/UI/test_studio_tts_preferences.py), binding card action (Tests/UI/test_workspace_project_index_settings.py), provider discovery (Tests/Wizards/test_first_run_setup_wizard.py). Show each red on the unfixed code.
2. Guard UI work only, with Textual's removal state (`_pruning`/`_closing`), after any persisted write:
   - MCP: `_mcp_recovery_current` becomes removal-aware (the approval is written before any check).
   - Playground: the post-lifecycle `is_mounted` guard also checks removal.
   - Studio: `_set_busy`, `_set_status`, `_restore_focus` skip a leaving pane; save/reset still hand the persisted snapshot to the owning window (posted to the parent, since the pane's own queue is closed); revert (a read) paints nothing.
   - Binding card: the post-await token guard also checks removal.
   - Wizard: record models on the step and wizard first, then paint through a helper that skips a leaving step; the helper moves the UI tail into first_run_provider_check.py so first_run_provider_step.py stays under its size pin.
3. Size ratchets, ruff, ruff gate, preflight, Tests/Architecture; file any out-of-scope finding as TASK-47125/47126.

## Implementation Notes

Each guard now uses Textual's removal state (`_pruning`/`_closing`), set at `remove()` and never reset, instead of `is_mounted`, which in Textual 8.2.8 never returns to False. Guards sit after every persisted write and skip only UI work.

- **MCP** (`mcp_workbench.py`): `_mcp_recovery_current` is removal-aware, which covers the record worker's checks, its toasts and `_prepare`. `approve_recovery_review` runs before any check. (Round 0 also gated `_confirm`; round 1 corrects that, see below.)
- **Speech playground** (`speech_playground_pane.py`): the app-owned lifecycle worker returns before any repaint once the pane is leaving. The service operation has already run. (Round 1: a failure still toasts.)
- **Studio TTS** (`speech_settings_pane.py`): a `_leaving()` predicate guards `_set_busy`, `_set_status` and `_restore_focus`. That covers the `finally` on the Unmount cancel and the error branches of save, revert and reset. In round 0, save and reset handed the stored snapshot to the owning window only when the worker resumed during the removal window, because the pane's own `post_message` returns False once it is closing. When Unmount cancelled the worker first, the write still landed in its thread but nothing reported it. Round 1 closes that gap, see below. Revert only reads, so it just returns.
- **Project index card** (`project_index_binding_card.py`): the post-action token guard also checks removal. The action has already run in its thread.
- **First-run provider check**: the step records its models on itself and on the wizard and sets the discovery state. It then calls `_paint_selected_discovery` in `first_run_provider_check.py`, which skips a leaving step. That paint tail moved out of `first_run_provider_step.py`, which went from 1691 to 1674 lines, so its row in `Tests/Architecture/test_module_size_ratchet.py` was lowered to 1674.

Tests. Each one holds the view inside its removal window with `Tests/UI/removal_window.hold_exit`, or lets Unmount run, while the real worker is pending:
- `Tests/UI/test_mcp_workbench.py::test_recovery_review_finishing_while_the_hub_leaves_records_and_paints_nothing`
- `Tests/UI/test_speech_playground_pane_lifecycle.py::test_lifecycle_finishing_while_the_pane_leaves_paints_nothing`
- `Tests/UI/test_studio_tts_preferences.py::test_store_call_finishing_while_the_pane_leaves_paints_nothing`: save, revert and reset, each in the removal window and after unmount. It asserts the window publish.
- `Tests/UI/test_workspace_project_index_settings.py::test_action_finishing_while_the_card_leaves_paints_nothing`: a real enable lands.
- `Tests/Wizards/test_first_run_setup_wizard.py::test_provider_discovery_finishing_while_the_step_leaves_records_only`: the models reach the wizard.

Evidence (run.sh scratch profile, 2026-12-14, branch arch/bl-five-views-removal on c44b958915):
- Red on base product code, final tests: 10/10 failed with the intended `NoMatches` (`MCPInspector`, `#tts-text-input`, `#studio-tts-save-btn` ×6, `.project-index-prefixes`, `#setup-provider-detected`). The worker ended ERROR where SUCCESS or CANCELLED was expected.
- Green: 10 passed, run twice (`-p no:randomly`, then default order).
- Sweep over the MCP, Speech, Studio, project-index, first-run UI files and `Tests/Wizards`: 2899 passed, 99 failed. All 99 fail identically with the product change reverted; they are pre-existing and filed as TASK-47126 (85 are `RecoveryRequired raw_source_selection_changed`).
- `test_speech_playground_pane_lifecycle.py` run whole: 110 failed / 34 passed, all pre-existing. 107 stop in `compose` on the same admission error, and 3 time out the same way at base. The new node patches `_cli_setting` to stay off that loader and passes.
- `Tests/Architecture`: 1611 passed, 1 failed (`test_app_string_lookup_census[UI]`, 1311 vs pin 1310, identical at base).
- Module size ratchet run serially: 215 passed.
- ruff `--select F` on the touched files: clean. `Tests/lint/ruff_gate.py`: exit 0. `scripts/preflight.sh`: all checks passed.

Filed: TASK-47125 (the card's `_confirm_semantic` is a fatal sibling, default `exit_on_error`) and TASK-47126 (the pre-existing worktree reds above). Lesson: `backlog/docs/lessons-textual.md` corrects the claim that `is_mounted` flips to False on detach.

### Review round 1

- **M-1:** the playground reports a failed lifecycle step with an app-level toast even when the pane is leaving, and skips only pane work. It keeps the original rule that a stale sample's failure is not toasted. Studio's `_set_status` skips only the status row, so "not saved", CONFLICT, "not reset" and "could not be reloaded" still toast.
- **M-2:** save and reset wrap the store call (`asyncio.ensure_future(asyncio.to_thread(...))`) and await it through `asyncio.shield`. When Unmount cancels the worker, a done-callback hands the landed write to the parent the pane had when the write started, and that parent's queue carries it up to `STTSWindow`. The resumed-while-leaving path uses the same helper (`_report_stored`). Round 2 makes a write that fails after Unmount toast too.
- **M-3:** the inspector stops once the hub is leaving, at three points. `_sync_readiness_display` is the root lookup reached after every inspector await. `_render_permission_container`'s first lookup runs after `show_tool`'s await. `clear_mode_view` checks between its three clears. A mutation run showed each of the first two is needed. The mode-clear worker runs with the default `exit_on_error`, so on round-0 code this path ended the app (`WorkerFailed: NoMatches('#mcp-inspector-state')`).
- **N-1:** `_confirm_mcp_recovery_review` passes `recording=True`, so an accepted review is recorded even while the hub is pruned; only UI work checks removal. The dialog callback runs on the app's `call_next` queue, so it can find the hub `_pruning` and not yet `_closing`. `is_attached` now precedes the `screen` lookup, which raises `NoScreen` once the hub is detached.
- **N-2 to N-6:** the lessons entry was folded into the existing ones in `lessons-textual.md`. `_leaving` is a plain predicate. `_paint_selected_discovery` has Args. The census note for `project_index_binding_card.py::run` is corrected. The int-vs-bool comparison in the Studio test is fixed.
- **Extractions under the size pins:** `_import_summary`/`_import_severity` moved from `mcp_workbench.py` to `mcp_profile_form.py` (now public), taking the file from 7012 to 6996 lines. `_finding_remediation` moved from `mcp_inspector.py` to `mcp_audit_mode.finding_remediation`, taking it from 4182 to 4173. Both pins were lowered to the new sizes.
- **I-1:** the seven unlaned red files got the `bootstrap_profile` marker (counts in TASK-47126). The two project-index tests got test-side fixes. The eight new Tests/UI test functions joined `scripts/ui_pr_gate_census.txt` (floor 3221 to 3229). The Wizards node cannot join, because the census takes Tests/UI paths only and workflow edits are out of scope.
- **New tests:** `test_recovery_review_accepted_as_the_hub_starts_leaving_is_recorded`, `test_mode_switch_clearing_the_inspector_as_the_hub_leaves_keeps_the_app`, `test_store_failure_while_the_pane_leaves_still_toasts` (four cases) and `test_write_landing_after_unmount_reaches_the_next_settings_mount` (save and reset; the next mount shows the stored values and its own save is not refused as stale). The existing Studio and playground tests now assert the hand-off and the toast.
- **Evidence:** with round-0 product code (dc0914ab6b), 11 of the 18 new or changed nodes failed, each on its intended assertion; the 7 that passed are round 0's own tests. With the round-1 code, 18 of 18 passed (`RUN_NO_CONFIG_PATH=1`).
- **Sweep (`RUN_NO_CONFIG_PATH=1`, `--dist loadfile`):** the touched test files whole, plus the MCP inspector, audit, import and profile-form files, the Speech settings files, project semantic consent and `Tests/Wizards/test_first_run_setup_wizard.py`: 1607 passed, 10 failed. Two of the reds are TASK-47126's leftovers. The other eight are timeouts on the retired `mcp` route, and they fail the same way with dc0914ab6b's product code and when run alone. The retired-`mcp`-route timeouts in test_mcp_inspector_guidance.py / test_mcp_compact_readability.py / test_mcp_inspector_compact_access.py are covered by TASK-47114.
- **Checks:** `Tests/CI` 2459 passed. `Tests/Architecture` run serially (size ratchets included): 1611 passed, 1 failed. The failure is `test_app_string_lookup_census[UI]` at 1311 against a pin of 1310, the same as at base. ruff `--select F` on the changed files: clean. `Tests/lint/ruff_gate.py`: exit 0. Preflight: all checks passed; the worker contract reports no new lookups, and the PR gate is at 3229/3229.

### Review round 2

- **R2-1:** the light job's selection over c44b958915...HEAD runs `test_first_run_wizard_stray_navigation.py` and `test_speech_tts_settings_ownership_closeout.py` whole. Both are green now:
  - (a) The first-time audio.cpp closeout test empties the bootstrap profile's own config instead of selecting a second one (details in TASK-47126).
  - (b) TASK-47128 is fixed in this branch and marked Done: the `SetupStep` hook wrapper skips `on_mount`/`on_show` while the step is being removed.
- **R2-2:** when Unmount cancels a save or reset, the store call's done-callback (`_report_after_unmount`) still hands a stored snapshot to the window. A failure or CONFLICT now toasts the live path's copy through `app.notify(..., markup=False)` and never touches the DOM. The copy is shared through module constants. `test_store_failure_while_the_pane_leaves_still_toasts` gains three after-unmount cases.
- **R2-3:** TASK-47129 is deleted; its deletion went into commit cdf8291938, where it had been staged. The retired-`mcp`-route timeouts in test_mcp_inspector_guidance.py / test_mcp_compact_readability.py / test_mcp_inspector_compact_access.py are covered by TASK-47114.
- **Evidence (`RUN_NO_CONFIG_PATH=1`):**
  - Round-2 nodes on 6460d72062's tree: 17 of 17 passed. With 63fb6f1e7a's product code, 4 of them failed on their intended assertions (`NoMatches('#setup-provider-skip')` and three "the failure never toasted"). The other 13 are earlier tests and the first-time closeout node, whose fix is in the test itself.
  - The light-job selection, recomputed with `tier_policy.select_changes` over c44b958915...6460d72062, is the same 49 targets. The 48 run by `run_targets.sh` all passed: 624 passed, 0 failed, and no EPERM lines. The 49th, the module size ratchet, passed 215 of 215 when run alone.
  - Because `first_run_setup_widgets.py` changed, I also ran all of `Tests/Wizards`, every `Tests/UI/test_first_run_*.py` except the live-contract suite (TASK-34330's), and the Studio and Speech settings files whole: 2144 passed, 6 skipped, 0 failed.
  - ruff `--select F`: clean. `ruff_gate`: exit 0. Preflight: all checks passed. The census is unchanged this round, so `Tests/CI` was not re-run.

### Review round 3

- **M1 (census):** these follow the census's 30 s per-entry budget (a file that runs within it whole gets one whole-file entry; one over it is entered by node). Timings are serial with `RUN_NO_CONFIG_PATH=1`.
  - *Whole-file entries:* Studio TTS preferences (14.7 s), first-run stray navigation (15.4 s, TASK-47128's regression test), STTS settings widget (5.2 s), speech profile navigation (14.5 s) and the speech TTS settings ownership closeout (27.7 s). The Studio whole-file entry replaces its three node entries, because the checker refuses a node beside its own file.
  - *Kept by node:* the playground lifecycle file (64.2 s) and project index settings (133.6 s) keep this task's node entry each. The profile library's new pin (below) joins by node, since that file runs 73.7 s.
  - *Floor:* 3229 to 3228, then to 3229. The lowering is explained in the floor comment and in commit feffd22b29.
- **N2:** the three `test_mcp_workbench.py` node entries are gone. The MCP workbench lane in derived-artifacts.yml runs that file whole, and the recomputed light-job selection still lists it whole.
- **M2:** `_record_mcp_recovery_review`'s approval-failure toast now fires while the hub is leaving or gone (`markup=False`), and otherwise for a current review as before; DOM work stays skipped. To stay under the workbench's size pin, the external-server redaction helpers moved to `MCP/redaction.py`, which took the file from 6996 to 6969 lines; the pin was lowered. `test_recovery_review_failing_as_the_hub_leaves_still_toasts` fails on 6460d72062's product code (`assert [] == [toast]`) and passes now.
- **N1:** the ratchet comment's "6995" now reads 6996, matching the round-1 pin.
- **N3:** `_report_after_unmount` was renamed `_report_after_cancel`. Its docstring now names both cancellers: Unmount as the pane leaves, and a caller that cancels a save it awaited, such as a cancelled `confirm_leave`, while the pane stays.
- **Selection red, fixed in this branch:** `test_speech_profile_navigation.py::test_main_navigation_clears_voice_tool_origin_before_reopen` failed in 3 of 6 loaded runs (`NoMatches('#stts-profile-edit-btn')`). The light job runs that file whole, so the flake could fail the required check. The cause is this task's class in `STTSProfileLibrary`: its first page request is deferred with `call_after_refresh`, and `_live` fell only at `on_unmount`. `_live` is now a property: the mounted flag and not `_pruning`/`_closing`. `Tests/UI/test_stts_profile_library.py::test_first_page_request_due_after_removal_began_paints_nothing` runs the library's own deferred request inside the removal window. It reproduces that `NoMatches` without the fix and passes with it. The profile library and maintenance suites pass 210 of 210. Two further loaded flakes in the same file were test-side waits that read a child before the view-mount worker had composed it; each wait now covers the child it reads. Afterwards the file and the playground lifecycle file together passed 6 of 6 loaded runs (180 tests each).
- **Out of scope, filed:** TASK-47500 covers `Tests/UI/test_mcp_audit_selection.py`'s 4 reds, which are the same on c44b958915's product code. The tests assert before the text filter's 0.2 s debounce (TASK-34394) has run.
- **Evidence (`RUN_NO_CONFIG_PATH=1`):** the light-job selection recomputed with `smoke_select_base.py` over c44b958915...80287a19a3 has 48 targets, cut to its 20-file cap. `run_targets.sh` ran 47 of them and all passed: 674 passed, 0 failed. The 48th, the module size ratchet, passed 215 of 215 run alone. Other checks: `Tests/CI` 2459 passed (the census changed); the census checker passes at 3229/3229; ruff `--select F` on the changed files is clean; `ruff_gate` exits 0; preflight passes.

### Review round 4

- **I-1 (selection flake):** `test_profile_test_cancel_retires_context_and_restores_library` waited for the library, then read its `#stts-profile-table`. A mounted widget is queryable before its compose runs, so the read could come too early; the wait now also requires the table. I listed every wait followed by a `query_one` (AST scan) in the five files laned whole: speech profile navigation, first-run stray navigation, STTS settings widget, speech TTS settings ownership closeout and Studio TTS preferences. One more gap turned up: the closeout's narrow-layout node waited for `#settings-speech-tts-panel` and then read `#settings-speech-configure-provider`; it now waits for that control. Every other site reads the waited control, an ancestor, a sibling from the same compose, or a pane already proved composed (`_playground_ready`, `_load_applied`, a populated `_row_availability`). The stray-navigation and STTS settings widget files have no wait-then-query site.
- **M-1:** an approval the user accepted reports its failure app-level (`markup=False`) unconditionally. That covers a host suspended by an app screen switch, where `suspend_recovery_review` cleared the token, as well as a hub being removed. The line count stays at 6969. `test_recovery_approval_failing_after_the_host_suspended_still_toasts` fails on a9a8638fd1 (`assert [] == [toast]`) and passes now.
- **Nit (a):** `test_first_page_request_due_after_removal_began_paints_nothing` now drives Textual's own hop. The library's `call_after_refresh` posts InvokeLater, which goes on to `Screen._invoke_later`, and the removal begins before the next refresh runs the request. An instance wrapper only records that the request ran and whether the library was pruning (`ran == [True]`). Green in 10 of 10 runs. Red in 3 of 3 runs on 6460d72062's library: twice `NoMatches('#stts-profile-edit-btn')`, which ends the app, and once the request reached the service (`[(None, 0)] == []`) because the buttons had not left yet.
- **Nit (b), conservative effects of `_live` being False while the library is being removed (checked in the code, not by a run):**
  - `profile_maintenance_state` reports "unqualified", so a backup drain at that instant refuses with `TypeError("Speech profile work unresolved")` (`Backup_Recovery/unsaved_editors.py`).
  - `_reconcile_pending_verification` does not post `ProfileVerificationReconciled`, so `STTSWindow` keeps `_pending_profile_verification` and hands it to the next library mount.
  - `_portability_request_is_current` is False, so an in-flight bundle import or export is treated as superseded and invalidates its handle.
- **Nit (c):** `test_speech_tts_settings_ownership_closeout.py` re-timed serially with `RUN_NO_CONFIG_PATH=1` at load 10-14: 29.1 s and 29.0 s. The census measures its 30 s per-entry convention locally (its comments cite local serial times, sometimes with the load), so the file stays whole, about 1 s inside the budget.
- **Evidence (`RUN_NO_CONFIG_PATH=1`):**
  - The speech profile navigation file run whole 10 times in sequence under `-n 4`: 10 of 10 green, 36 tests each.
  - The light-job selection recomputed over c44b958915...b169f58d7d has 48 targets, the same set as round 3. I ran it twice; each time `run_targets.sh` ran 47 targets and all passed (675 of 675), with no EPERM lines.
  - `Tests/Architecture` run whole and serially: 1611 passed, and the only red is `test_app_string_lookup_census[UI]` (1311 against a pin of 1310, as at base). That run includes the module size ratchet.
  - ruff `--select F`: clean. `ruff_gate`: exit 0. Preflight: all checks passed. The census is unchanged this round, so `Tests/CI` was not re-run.

**Review round 4 follow-up (pre-existing flake on this PR's light job).** `Tests/UI/test_mcp_workbench.py::test_double_activation_of_a_gate_row_never_writes_an_mcp_key` queried the first gate row after one `pilot.pause()` following the builtin rail click and failed once under load with `NoMatches('#mcp-gate-read_file_enabled')` (reviewer's selection run). Not caused by this branch, but the light job runs that file whole here, so the test now polls up to 40 pauses for the row before reading it. No open PR touched the test. Evidence: the file run whole 5 times in sequence under `-n 4` with `RUN_NO_CONFIG_PATH=1`: 369 passed each time, no EPERM; ruff F clean.

**Rebase onto dev 347ab20d08 (2026-12-19).** The census block now sits beside its files' entries, with the floor bumps renumbered onto dev's floor (3332 + 25). The pre-import pin was re-measured as paired arms: dev 347ab20d08 427,829 -> head 427,924, still +95 with the same per-route split. The verify's changed-tests run, on a loaded machine, failed `test_connect_action_runs_lifecycle_and_notifies` with `NoMatches('#mcp-rail-row-2')`. It also fails on dev on a cold bytecode start (1 of 2), so it predates this branch. The light job runs that file whole here, though, so the 16 rail-row clicks now wait (bounded) for the row through `_click_rail_row`, and `_select_audit_mode_row` waits for its row before moving the cursor: the newly laned `test_duplicate_event_keeps_its_row_within_same_filtered_snapshot` failed with the cursor on the wrong row under the same load. Evidence: 3 of 3 cold runs of the connect test passed, and both MCP files plus the ratchet gave 388 passed under `-n 4`. `test_test_tool_rapid_reopen_cleans_cancelled_mint_without_stale_update` (2 s wait), `test_completed_run_repopulates_audit_entries_without_manual_refresh` and the wizard's `test_mounted_model_owner_timeout_fences_late_result_and_keeps_manual_retry` (0.05 s timeout) also failed only under that load. This branch does not touch them, and they pass alone.

**Rebase onto dev 0c3af114d5 (2026-12-21).** Two shared ratchets conflicted. The census floor is now dev's 3,338 plus this PR's 25, which is 3,363. The pre-import pin keeps dev's 428,555 with no re-pin: since #4151 moved runtime imports off the boot path, the pass measures 545/559 modules and 423,213/428,555 LOC on this head, 5,342 lines under the pin.
- Verified: preflight (3,363 entries against the 3,363 floor), the three size-ratchet files, the pre-import payload budget, and `ruff --select F` on this PR's files. The ten changed UI and wizard test files gave 1,222 passed and 2 failed at `-n 4` under load (load average about 60), and both failures pass serially.
- One of those failures is a Console shutdown race outside this PR, filed as its own task: `ModeStrip.sync_modes` mounts after quit starts. The other is a STTS profile-library node.
