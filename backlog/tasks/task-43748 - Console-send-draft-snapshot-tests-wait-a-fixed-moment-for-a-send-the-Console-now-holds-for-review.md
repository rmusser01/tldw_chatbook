---
id: TASK-43748
title: "Console send-draft snapshot tests wait a fixed moment for a send the Console now holds for review"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:53'
updated_date: '2026-12-04 07:05'
labels:
- follow-up
- tests
- console
- flaky
priority: medium
references:
- Tests/UI/test_console_send_draft_snapshot.py
- Tests/Chat/test_console_default_send_capture.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-42656). On dev a1e85a8fc9, under the scratch-profile wrapper at `-n 2`, `Tests/UI/test_console_send_draft_snapshot.py` had 15, 17, 20 and 21 of its 34 tests red in four runs.

**Red in every run (12, strict xfails naming this task):** `test_console_custody_snapshots_draft_before_late_keystrokes`, `test_mouse_send_completion_preserves_text_typed_after_acceptance`, `test_console_pre_durable_failure_keeps_newer_typing_and_recovery`, `test_console_blocked_send_retains_exact_recovery_after_runtime_custody`, `test_console_double_enter_sends_once_and_loses_nothing`, `test_console_fresh_profile_first_send_resolves_real_session_not_sentinel`, `test_console_same_session_send_waits_for_pending_enter_token`, `test_console_hidden_send_keeps_draft_and_unblocks_next_send`, `test_console_mouse_send_cannot_claim_another_sessions_pending_enter`, `test_console_enter_schedules_visible_send_without_a_watchdog`, `test_console_submit_exception_retains_exact_recovery_and_keeps_app_alive`, `test_console_deleted_owner_refuses_and_keeps_captured_inputs`.

**Red in some runs (9, non-strict xfails):** `test_refusal_recovery_restore_never_overwrites_another_visible_owner`, `test_custody_refusal_recovery_respects_durable_acceptance_and_undo[*]` (4) and `test_setup_refusal_after_custody_preserves_exact_recovery[*]` (4).

**What the logs show:**
- Most reds are a short wait that ends before the patched `submit_draft` is entered (`assert entered.is_set()` after 20 x 0.01 s, then `assert False`).
- The send-stage diagnostics of a run show `phase=ui_dispatch status=awaiting_review` (10) and `status=refused` (9). The Console now holds the send for a review, or refuses it, before the submit these tests patch.
- Two other signatures: `test_console_deleted_owner_refuses_and_keeps_captured_inputs` gets the notice "coroutine raised StopIteration" instead of "Console session is closed." (a patched sync callback now awaited), and `test_console_submit_exception_retains_exact_recovery_and_keeps_app_alive` keeps 'precious draft'.
- TASK-41958 traced at least six of these to "Console preparation source unavailable; Send again." (11d71e5db5, #3480).

**Tried, not enough:** adding `_wait_for_production_console_ready` after mount made it worse (24 of 34 red), because this harness's host is not the production app screen.

**Also here:** `Tests/Chat/test_console_default_send_capture.py::test_default_config_second_chat_reaches_provider_while_first_reply_runs[writable]`, red in all four runs (strict xfail) with three different messages:
- `OriginalSourceChanged: original agent storage source changed`;
- the private child's `assert 1 == 0`, with no provider call recorded (`'calls': []`);
- once, "Add chunking configuration support (v1 → v2)".

**Verdict so far:** stale tests (they patch a submit the send no longer reaches promptly), except the deleted-owner notice, which may be a product defect (an unawaited coroutine's `StopIteration` reaches the user as a notice). Not proven node by node.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each red node has a verdict with evidence
- [x] #2 Stale tests wait for the send the way the product now does it (review, readiness) with their assertions kept; product defects are fixed or filed
- [x] #3 The xfail marks naming this task are gone and the files pass 3 of 3 under load
<!-- AC:END -->

## Implementation Plan

1. Run every red node with `--runxfail` at base and read the send-stage diagnostics; give each node a verdict (stale or product defect) with evidence.
2. Stale tests: wait for the send the way the product does it now (the async launch, the received route's review, readiness) and keep their assertions; keep edits to the functions that must change (PR #3890 rewrites `test_console_enter_schedules_visible_send_without_a_watchdog`: take the same shape).
3. The deleted-owner "coroutine raised StopIteration" notice: prove or refute it as a product defect; a defect is fixed test-first.
4. `test_default_config_second_chat_reaches_provider_while_first_reply_runs[writable]`: trace its three messages and fix the test or the product.
5. Remove the xfail marks; the files pass 3 of 3 under load.

## Implementation Notes

Evidence: every node run with `--runxfail` on dev 6b4da075a2 under the wrapper at `-n 2` (21 of the file's 34 red in that run, the writable node red), read node by node; the send-stage notices read with a temporary notify spy.

**Seven stale: they wrapped the inline launch a managed Console refuses.** `custody_snapshots_draft_before_late_keystrokes`, `mouse_send_completion_preserves_text_typed_after_acceptance`, `pre_durable_failure_keeps_newer_typing_and_recovery`, `blocked_send_retains_exact_recovery_after_runtime_custody`, `double_enter_sends_once_and_loses_nothing`, `fresh_profile_first_send_resolves_real_session_not_sentinel`, `hidden_send_keeps_draft_and_unblocks_next_send`. Wrapping `_prompt_queue._launch_chain` made dispatch take the synchronous launch, whose capture raises "Console preparation source unavailable; Send again." under a managed runtime (11d71e5db5), so the dispatch returned False or the patched submit was never entered. `_record_launches` now wraps `_launch_chain_async` (the send prepares off the UI pump, then takes custody), which also keeps the send on the ordinary dispatch as the patched send gate does; the 20 x 10 ms waits became `until(...)` (15 s bound). The fresh-profile test (487f07296b: Enter with no active chat must not use the `""` id) keeps its arrangement and pins today's outcome (round 31 review, A2): during the preparation's await the Console's own sync gives the store a new active chat and shows it, so the send is refused, "Console chat changed before send; the draft was kept in its original chat." (3 of 3 probes): nothing is submitted under any id, the text stays in its chat.

**Two stale: a spy on the synchronous builder.** `same_session_send_waits_for_pending_enter_token`, `mouse_send_cannot_claim_another_sessions_pending_enter`: replacing `_build_console_turn_execution_context` made the async capture take the refused fallback. `_record_context_sessions` spies on `wiring._capture_console_configuration_async`, the capture a send now goes through.

**Product defect, fixed: `test_console_deleted_owner_refuses_and_keeps_captured_inputs`.** The notice "coroutine raised StopIteration" was real: `_prepare_console_turn_to_runtime` read the session with a bare `next()`, and inside a coroutine the StopIteration for a closed chat became that RuntimeError, shown verbatim. It now raises "Console session is closed." (as `_precapture_turn_authority` does). Red on the notice assertion before, green after; mutation (the new `if session is None` clause removed): red (KeyError).

**Stale, the route: `submit_exception_retains_exact_recovery_and_keeps_app_alive` and the nine flaky nodes** (`setup_refusal_after_custody_preserves_exact_recovery` x4, `refusal_recovery_restore_never_overwrites_another_visible_owner`, `custody_refusal_recovery_respects_durable_acceptance_and_undo` x4). A stock Send now goes to the received route when it qualifies: the dispatch returns False while a worker owns the hook review (TASK-33621.28) and the text stays in the composer until it is accepted (TASK-33621.20). Reproduced (round 31 review, B3): with the `_record_launches` lines removed, 10 of 10 were red at load 25-28: the dispatch boolean was False at the four `assert await ..._send(...)` sites (the received route held the send), and the submit-exception test kept 'precious draft'. The reviewer's run of the same: 8 of 10. A pass on dev needs the custody dispatch, which runs when the received route declines; I did not reproduce which decline point the passing dev runs hit. They pin the custody dispatch's recovery, so `_record_launches` keeps them on it; the submit-exception test waits for the recovery instead of 0.5 s.

**Stale: `enter_schedules_visible_send_without_a_watchdog`.** The same hunk as PR #3890: a send-ready harness (`build`, `ready_console`) and a wait for the real readiness instead of forcing the button.

**Stale arrangement: `test_default_config_second_chat_reaches_provider_while_first_reply_runs[writable]`.** Its writable folder bindings are the one-time Full agent tools check's signal (TASK-34100.5.3.2). That boot worker's config write (`run_full_agent_tools_upgrade < _write_full_agent_tools_on < insert_absent_cli_config_bool`, caught with a stack spy in the private child) bumped the config identity during the first send: `OriginalSourceChanged` from `native_source_storage._check_original_sources`, or a caller-cancelled native commit (`SETTLEMENT_FAILED`, "Response recovery failed. Try again or discard.", no provider call). Once it lands, Full agent tools are on and the light-set assertions fail too (`assert not first["opaque"]`). The case measures the light set with writable bindings, so its config now keeps the light set explicitly (`full_agent_tools_enabled=false`), as a user can. The send failing in that window, which the module docstring says gets the light set, is filed as TASK-43755.

All xfail marks naming this task are gone. Files: Tests/UI/test_console_send_draft_snapshot.py, Tests/Chat/test_console_default_send_capture.py, tldw_chatbook/UI/Console_Modules/wiring.py; follow-up TASK-43755.

**Measured.** Serial, the sandboxed step's flags (`-p no:xdist --timeout=180 --tb=short`), base then branch back to back at load 17-27: base 35 passed, 27 xfailed in 120.7 s; branch 61 passed in 242.4 s (+121.7 s). The 23 tests on the mounted Console cost it: 151.5 s together on the branch (5.0-10.1 s each, about 5-8 s of it the mount), where the xfails cost about 2.2-3 s of setup each. The three files at `-n 2`: 98 passed in each of three rounds (266.1 s, 298.8 s, 259.6 s; load 16-27).

**Commits (round 31 review, B6).** The first commit carries TASK-43746, 43747 and 43748 together; the coordinator decided not to split it, because the three share `wired_case` and the same files, so per-task commits would not each be green.

**Review round 1, A4.** The default-send file's docstring names the `writable` case's explicit light set and the `held_check` case.

**Review round 2.** `test_refusal_recovery_restore_never_overwrites_another_visible_owner` went red once with `CancelledError` in Textual's `_prune` -> `gather(*children._task)` after its body passed (the test leaves the visible chat switched to B and exits at once). It now lets that widget swap settle (`pilot.pause()` and the composer selector) before shutdown. Not reproduced locally (0 of 5 serial runs red before the change), so the cause is the traceback's, not a measured race; it passed 3 of 3 at `-n 2` in the full set. `held_check` (default-send capture) waits for the product's hold to be entered instead of `sleep(1.5)` (see TASK-43755).

**Review round 3 (r31 mcpsend fix 3).** Tests/UI/test_console_runtime_ownership.py: every remaining positive wait (1, 2, 5 and 10 s event/task/pump waits) is now a 30 s hang guard, assertions unchanged (the 0.5 s and the 5 s "must not happen" scans stay: they bound absence). Tests/UI/test_console_mcp_approval.py comment: the earlier failure at load ~90 was with the old 10 s waits; 30 s is the hang guard. The sandboxed lane comment carries the 49b77a94e0 measurement (head 257.0/232.5 s, base 149.3/143.2 s). Green at load 10-25: 248 passed, 1 xfailed over the upgrade, worker-ownership, runtime-ownership and send-draft files at -n 2.
