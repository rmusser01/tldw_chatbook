---
id: TASK-44744
title: Console disposal can retire AgentRuns while a cancelled wake delivery's read
  still runs on its thread
status: Done
created_date: 2026-12-05 01:58
labels:
- follow-up
- console
- tests
priority: medium
references:
- tldw_chatbook/Chat/console_fleet_wake.py
- tldw_chatbook/DB/base_db.py
- tldw_chatbook/Chat/console_runtime.py
assignee:
- '@claude'
updated_date: 2026-12-06 20:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console runtime disposal joins its wake-delivery tasks before it retires AgentRuns (TASK-42028), so that no delivery still holds an AgentRuns handle. A cancelled delivery breaks that. `ConsoleFleetWakeCoordinator.dispose()` cancels each in-flight delivery; `_deliver` swallows the `CancelledError` and its task ends. But a read it was awaiting through `run_owned_db_call` (a bare `asyncio.to_thread`) keeps running on its worker thread. Disposal then finds that handle in use: `close_idle_connections` returns False and `_dispose_owned` raises `SqliteRetirementIncomplete("sqlite_retirement_incomplete:AgentRuns")`. At a real quit this is logged and the handle closes with the process (ADR225). In the test harness it is a teardown error, and the conftest refuses config retirement.

Seen in TASK-43600 (2026-12-05): `Tests/UI/test_console_automatic_work_pause.py::test_mount_seed_discovers_saved_results_without_badges` failed at teardown in 4 of 12 runs of the file on its own. A stack dump taken when `close_idle_connections` refused showed a worker thread inside `automatic_work.pending_progress_sources` opening its AgentRuns connection, called from `_deliver` (`Chat/console_fleet_wake.py`, the `run_owned_db_call(ledger._db, ledger.pending_progress_sources, ...)` call). TASK-43600 made that test wait for the delivery to end; the product gap remains. `Tests/UI/test_console_fleet_wake_wiring.py`'s mount-claim test leaves while a delivery may still run, in the same shape.

The UI already has the pattern for this: `owned_display_read` (`UI/Console_Modules/view_workers.py`, TASK-33620.15.4) shields the read and, on cancellation, waits for the executor callback to end before re-raising. `Chat/` must not import `UI/`, so a shared helper would live with `run_owned_db_call` in `DB/base_db.py`.

A related path to check: the mount seed runs `ConsoleFleetWakeCoordinator._seed_owned_history` as a screen worker (group `console-fleet-seed`, `UI/Console_Modules/wiring.py`), and it reads AgentRuns through a bare `run_owned_db_call` too. That group is not in `UI/Console_Modules/view_workers.py`'s `_GROUPS`, so a cancelled seed worker's read may also outlive it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When Console disposal cancels a wake delivery that is inside an AgentRuns call, disposal still retires AgentRuns, with no SqliteRetirementIncomplete
- [x] #2 A test holds a wake delivery inside an AgentRuns read when disposal starts, and is red without the fix
- [x] #3 Every AgentRuns call started by a wake delivery has ended before disposal retires AgentRuns, including after the delivery was cancelled
- [x] #4 A cancelled mount-seed worker's AgentRuns read has ended before its task ends, and Console quit joins that worker before retiring AgentRuns
- [x] #5 This change's light-tier selection runs green per file: the superseded v24 test in Tests/Agents/test_code_review_boundary_ledger.py (a TASK-40638 dev red in a file this change edits) is removed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write the failing test first (Tests/Chat/test_console_fleet_wake.py): a wake delivery held inside an AgentRuns read (threading.Event gate) when ConsoleRuntime.dispose starts; dispose must retire AgentRuns with no SqliteRetirementIncomplete. Record the red line on unchanged code.
2. Survey every run_owned_db_call caller; change the shared function only if every caller is a finite call for which waiting on cancellation is correct, otherwise add a sibling helper in DB/base_db.py.
3. Make view_workers.owned_display_read reuse that helper (one copy of the shield-and-wait pattern).
4. Route the AgentRuns calls a wake delivery starts (rows and progress reads, pause, deadline check, acceptance, attempt settlement) and the mount seed's read through the helper; add the seed's worker group to the vetted groups the quit drain joins.
5. Seed test; green; 10x the new test; covering tests at -n 4 (failures triaged on a dev-only worktree); Tests/Architecture serial; preflight, ruff F, ruff_gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Summary: a cancelled wake delivery (and a cancelled mount seed) now ends only after the AgentRuns call it was awaiting has returned, so Console disposal no longer retires AgentRuns under a running read.

Approach: shared function or sibling helper. run_owned_db_call has 96 references in 29 files. Not every caller wants cancellation to wait: Guardian/check_pipeline (_pending_store_work), Scheduling guardian_trend_handler (_PHYSICAL_TREND_WORK) and Chat/response_rules/runtime (_db_tasks) cancel the awaiter at once on purpose and drain the physical work through their own owner; Tests/Backup_Recovery/test_finite_db_retirement.py::test_cancelled_awaiter_does_not_retire_running_native_work pins that prompt-cancel contract; four callers already wrap it in their own shield loop (view_workers.owned_display_read, citation_key_first_use.run_citation_db_call, console_trace_maintenance.call_owned_maintenance, console_prompt_mixin_service), and the rest (UI reads in exclusive workers, settings panel, scope evidence) would change behaviour with no evidence it is wanted. So the shared function is unchanged and DB/base_db.py gains run_owned_db_call_to_end: run_owned_db_call shielded; on cancellation it keeps awaiting until the callback returns, then re-raises CancelledError (the TASK-33620.15.4 shape). view_workers.owned_display_read now delegates to it (one copy).

Changes:
- DB/base_db.py: run_owned_db_call_to_end.
- UI/Console_Modules/view_workers.py: owned_display_read delegates; console-fleet-seed joins _GROUPS, so quit's drain_console_view_workers cancels and joins the seed worker before dispose_console_runtime retires AgentRuns.
- Chat/console_fleet_wake.py: every AgentRuns call a delivery starts uses the helper (_deliver's rows and progress reads, _pause, _watch_deadline's check, accept's accept_wake/mark_accepted, _finish_attempt's four calls), plus _seed_owned_history. Left as they were: the claim task (already retained by its own shield loop, and it must not re-raise), recover() (joined by drain_recovery, never cancelled by dispose) and _intake_progress (not a delivery).
- Tests/Chat/test_console_fleet_wake.py: test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends (ConsoleRuntime.dispose with a delivery held inside ledger.pending_progress_sources; the read is released 0.1 s after the cancel only if the delivery still waits, else only after retirement was tried, so the red is deterministic) and test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read.
- Tests/UI/test_console_view_worker_groups.py: console-fleet-seed host-drain param, laned in scripts/ui_pr_gate_census.txt (MINIMUM_FILES 3115, measured).

Evidence (2026-12-06, branch arch/fu-wake-dispose on dev d28094d420): delivery test red on unchanged code, 2/2 runs, SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns at console_runtime.py:7023; seed test red with only the seed line reverted (AssertionError: the seed ended while its read ran); group param red without the group (Host shutdown omitted console-fleet-seed). Green after; the two new Chat tests 10/10. Covering set (112 files that reference these seams, -n 4 --dist loadfile): 223 failed, 22 errors; the same 225 node ids on a dev-only worktree at d28094d420: 222 failed, 22 errors. Of the 2 branch-only reds, test_violation_status_opens_rules_with_disable_action passed on a serial re-run (load flake) and test_probe_p4_the_real_conversation_service_can_be_wired_after_the_db is red on dev too run serially (3/3, RecoveryRequired: raw_source_selection_changed; it passed in the dev xdist run by order). The dominant red on both sides is that scratch-profile RecoveryRequired (113 lines). Tests/Architecture serial: 1599 passed, 5 skipped. preflight, ruff --select F and Tests/lint/ruff_gate.py pass. No module touched has a size-ratchet row.

Ceiling: runtime disposal still bounds its drain by CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS (3 s). A delivery whose AgentRuns call outlasts that is still waiting when disposal moves on, and retirement is refused and logged as before (ADR225). Follow-up TASK-45340.

Not covered here: _intake_progress tasks are created untracked and read AgentRuns through bare run_owned_db_call; disposal neither cancels nor joins them. Not reproduced. Follow-up TASK-45341. citation_key_first_use.run_citation_db_call is a further copy of the helper's body: follow-up TASK-45342.

Round 1 (independent review: I1, M1-M4):
- I1, review admission. console_review_delivery.resolve_accepted_review_capacity read AgentRuns (context.check + read_attempt in validate_attempt) through bare run_owned_db_call inside every review-continuation wake turn; it now uses run_owned_db_call_to_end, which AC #3 needed. Test: Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read holds ledger.read_attempt at a gate and cancels the admission; red before the change (AssertionError: the cancelled admission ended while its read ran, line 869). The other await in validate(), _accepted_boundary_service, reads the in-memory review store, not AgentRuns.
- I1 sweep, every other AgentRuns call a wake turn can be inside. Converted: none further. Left, with the reason: the fleet-wake claim (its own shield loop); recover() and its reads (startup recovery, joined by drain_recovery, not a turn); _intake_progress (not a turn, TASK-45341); console_chat_start (agent chat start, not a wake turn, and every call is already awaited to its end by _drain_owned or a shield); Agents goal_run_service, workflow_run_service and workflow_wave (Goal iterations and workflow phases, not wake turns); the provider gateway's automatic.check, begin_call and settle_call (synchronous calls on the turn's agent worker thread, not behind a run_owned_db_call awaiter; that thread belongs to the turn's custody tree, Agents/ordinary_tree.py, which disposal's _drain_ordinary_turns waits for before it retires AgentRuns); local_skills_service's automatic.check (Goal script path, inside its own offloaded callable).
- M1, settlement. _deliver's finally joined the deadline watcher, which now waits for its AgentRuns check, and a cancel landing there skipped _finish_attempt and the slot release. The finally body moved, unchanged, into _settle_delivery, which _deliver joins in a shield loop like the claim's; drain_automatic_primary already ignored cancellation. Test: Tests/Chat/test_console_fleet_wake.py::test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake; red before (AssertionError: accepted, the attempt never completed).
- M2: Tests/Backup_Recovery/test_finite_db_retirement.py::test_owned_call_to_end_raises_one_cancel_after_its_callback_ends[returns|raises] (three cancels give one CancelledError only after the callback returns; a result that loses to the cancel is dropped; an error after the cancel is retrieved, and the loop exception handler sees nothing after gc) and test_owned_call_to_end_passes_an_uncancelled_result_and_error_through. Red with the loop's continue mutated to raise (AssertionError: the awaiter ended while its callback ran).
- M3: run_owned_db_call_to_end has an Args/Returns/Raises docstring, and _read_only is now an explicit keyword passed to run_owned_db_call, not to the callback.
- M4a: the seed test's teardown waits for its held thread even on a red run.
- M4b, AC #4's quit join. Tests/UI/test_console_view_worker_groups.py::test_original_app_runtime_shutdown_waits_for_selected_native_callback gains a console-fleet-seed case (app and console-harness). It drives LifecycleMixin._shutdown_console_runtime and the harness shutdown with a held callback in that worker group, and is red with the group removed from _GROUPS (AssertionError: App disposal returned while its callback was live). It holds a stand-in callback in the group, not the seed coroutine; that the seed itself ends only after its read is pinned by the seed test. The function is already laned by id in scripts/ui_pr_gate_census.txt, so the census is unchanged.
- M4c, lanes. These nodes are in no PR lane and need one; task PRs must not edit workflows (round 2 filed TASK-45343 for them, plus the round-2 node): Tests/Chat/test_console_fleet_wake.py::test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends, Tests/Chat/test_console_fleet_wake.py::test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read, Tests/Chat/test_console_fleet_wake.py::test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake, Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read, Tests/Backup_Recovery/test_finite_db_retirement.py::test_owned_call_to_end_raises_one_cancel_after_its_callback_ends, Tests/Backup_Recovery/test_finite_db_retirement.py::test_owned_call_to_end_passes_an_uncancelled_result_and_error_through.
- Round 1 evidence (2026-12-06, same base): the new and changed nodes (40 with parameters) green, then 10/10 runs of all 40. Covering set (the round-0 files plus Tests/Chat/test_console_first_send_review_imports.py, 113 files, -n 4 --dist loadfile): 224 failed, 22 errors, 226 node ids. Against round 0, test_violation_status_opens_rules_with_disable_action no longer fails, and Tests/Chat/test_hooks_v2_teardown.py::test_mounted_stop_button_cancels_pending_stop_proposal[size0-True] and [size1-False] are new (assert entered.exists(), a hook timing check). Those two pass run serially, on the branch and on dev; under -n 4 on a dev-only worktree at d28094d420, [size0-True] hung past its 600 s timeout and the 1500 s backstop, and [size1-False] was still hung 52 min later, when the run was interrupted. They are load-sensitive on dev too. Every other branch red is red on dev (the four test_workflow_native_journeys nodes, unreached in that interrupted run, failed run serially on dev). Tests/Architecture serial: 1599 passed, 5 skipped; no touched module has a size row. preflight, ruff --select F and Tests/lint/ruff_gate.py pass; the UI census is unchanged (3115).

Round 2 (re-review: N1, N2, lanes, an ordering failure):
- N1. Round 1 moved the deadline watcher's cancel into _settle_delivery's first step, one loop step later. A watcher refusal already queued for that step could then call _signal_stop after the turn completed, which can pause the session's queued prompts. _deliver's finally now cancels the watcher in its own step, before scheduling settlement; _settle_delivery only joins it. Test: Tests/Chat/test_console_fleet_wake.py::test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session. It gates the watcher's check on a future and makes the refusal ready in the very step that schedules settlement (a wrapper on _settle_delivery), so the order is forced without sleeps. Red on the round-1 code: AssertionError: a refusal stopped the session after its turn completed.
- N2, not fixed here: past the 3 s grace the settlement's shield loop also absorbs disposal's re-cancel, so a settlement still running can start AgentRuns calls after retirement. Added to TASK-45340's Description, with AC #3.
- Lanes: TASK-45343 (follow-up) lanes the seven non-UI nodes, round 2's included.
- Ordering failure the re-review saw: test_code_review_boundary_ledger.py then test_finite_db_retirement.py in one serial process. On a dev-only worktree at d28094d420 the same run gives 19 failed, 84 passed: test_v24_upgrade_and_reopen_preserve_ordinary_history (DatabaseError: unsupported legacy workflow schema) and 18 test_finite_db_retirement nodes (a backup's local pause could not drain). The branch gives the same 19 node ids (19 failed, 88 passed; the extra passes are its new nodes). Both are on dev. TASK-40638 already lists the v24 red, and TASK-43110 records the same lease-poisoning shape for other red files, so nothing new is filed.
- Round 2 evidence (2026-12-06/07, same base): the new and changed nodes (41) green, then 10/10 runs. Covering set (same 113 files, -n 4): 228 failed, 22 errors, 229 node ids; interrupted after 61 min because test_mounted_stop_button_cancels_pending_stop_proposal[size1-True], then [size1-False], hung past the timeout backstop, as two params of it did on dev in round 1. Against rounds 0 and 1 the only new ids are three in Tests/Chat/test_hooks_v2_teardown.py (stop-button [size0-False] and [size1-True], and test_real_mounted_console_stop_entry_emits_interrupt). Run serially on a dev-only worktree at d28094d420 that file gives 2 failed, 11 passed, the same as the branch serially; the stop-entry node failed serially on dev in round 1. They are load and timing sensitive on dev, not regressions. Tests/Architecture serial: 1599 passed, 5 skipped. preflight, ruff --select F and ruff_gate pass.
**Round 2 re-review nits (2026-12-06).** `_settle_delivery` cancels the watcher itself before joining it (a no-op after `_deliver`'s cancel), so the join cannot wait on a live watcher if a later caller skips the first cancel; `Tests/Chat/test_console_fleet_wake.py` 45 passed after it. The N1 test covers a cancel that lands before the refusal is ready; the "refusal already queued" order is covered by the reviewer's trace of `run_owned_db_call_to_end` (the cancel re-raises past `_watch_deadline`'s `AutomaticWorkRefused`/`Exception` handlers), not by a test.
**Light tier (2026-12-07).** Un-drafted, this PR's light tier selects 29 targets (`tier_policy.select_changes` run locally), among them the whole `Tests/Agents/test_code_review_boundary_ledger.py`, because this PR adds tests to it. `scripts/ci/run_light.py` run locally on those targets (one process per file) failed two files. One was `Tests/CI/test_plugin_qualification_workflow.py`, which times out only locally and passes on Linux CI (PR Fast Lane, run 47729484648). The other was `test_v24_upgrade_and_reopen_preserve_ordinary_history`, which also fails alone on dev 1188295bde and is listed in TASK-40638: it fakes v24 by stripping v25's table and column from a v31 database, which `_legacy_workflow_upgrade` correctly refuses as an inexact legacy catalog, and it still expects version 25. `Tests/DB/test_workflow_runs_migration.py::test_v24_upgrade_reopen_and_repeat_preserves_history` covers the same upgrade from a real v24 catalog (history kept, two reopens, exact v31 catalog), so the stale copy is deleted (AC #5). After that the ledger file passes alone (41) and the migration file passes (40). `test_finite_db_retirement.py`'s 18 reds occur only when it shares a process with the ledger file; alone it passes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
