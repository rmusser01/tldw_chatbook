---
id: TASK-45340
title: Console disposal abandons a wake delivery whose AgentRuns call outlasts the
  3 s shutdown grace
status: Done
assignee:
- '@claude'
created_date: 2026-12-06 20:57
labels:
- follow-up
updated_date: 2026-12-09 22:25
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-44744 a cancelled wake delivery (and its review admission) ends only after the AgentRuns call it awaits has returned. Console runtime disposal still bounds its drain of those deliveries by CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS (3 s). A call that outlasts the grace is still running when disposal moves on, so AgentRuns retirement is refused and only logged (ADR225), and the handle stays open until the process exits. Decide whether quit should wait for owned finite AgentRuns calls past the grace, or report the abandoned call by owner.

The same grace has a second effect. A delivery's settlement (TASK-44744) is joined in a loop that absorbs every cancel, including disposal's re-cancel when the grace runs out. A settlement still running then goes on to start further AgentRuns calls (read_attempt, snapshot, then complete_wake or a pause) after disposal has retired AgentRuns. No handle leaks, because the store reopens a connection and the owned call closes it, but AgentRuns writes land after disposal reported retirement, and retirement is more likely to be refused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When a cancelled wake delivery's AgentRuns call outlasts the shutdown grace, quit either retires AgentRuns after that call ends or reports the abandoned call with its owner named
- [x] #2 A test holds a delivery's AgentRuns call past the grace and pins the chosen behaviour
- [x] #3 No AgentRuns call that a wake delivery's settlement starts begins after disposal has retired AgentRuns, and a test pins it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Coordinator ruling (2026-12-09): criterion #1 is met by reporting, not by waiting; quit keeps its bounded grace. Criterion #3 is met by a retirement fence; an attempt the fence leaves unsettled is left for the next start's recover().

1. Tests first (Tests/Chat/test_console_fleet_wake.py, beside TASK-44744's tests):
   a. A delivery held inside its AgentRuns read past a short dispose grace: dispose refuses AgentRuns retirement and the SqliteRetirementIncomplete message names the owner (fleet-wake delivery, its conversation id).
   b. A cancelled delivery's settlement held inside read_attempt past the grace: the refusal names the settlement with its conversation and attempt ids; once the read is released the settlement starts no further AgentRuns call (snapshot, complete_wake, abort_wake, pause); a fresh coordinator's recover() then picks the attempt up, and the test pins the state it lands in.
   Record both reds on unchanged code.
2. ConsoleFleetWakeCoordinator gets one AgentRuns call seam: it checks a "closed for AgentRuns" mark and registers the call's owner (path, conversation id, attempt id where there is one) under the registry lock, then runs run_owned_db_call_to_end and unregisters. Once the mark is set it raises instead of starting the call. Every AgentRuns call the coordinator starts goes through it: delivery (rows, progress sources, claim, its pauses, the deadline check, acceptance), settlement (_finish_attempt and its pauses), intake, mount seed, and review admission (console_review_delivery). recover() is left as it is: disposal joins it before the mark is set, and it checks _disposed before each call.
3. ConsoleRuntime._dispose_owned marks the coordinator closed just before retire_agent_runs_db; if retirement is refused, or a coordinator call is still running after it, the SqliteRetirementIncomplete message appends each such call's owner. The message keeps its existing prefix and names ids only, never content.
4. A settlement the mark stops returns without pausing (the attempt is left for recover()); the deadline watcher returns quietly instead of stopping the session.
5. Green; repeat the new tests; covering tests; update the SqliteRetirementIncomplete docstring and ADR-225 with the extended report.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Summary: quit keeps its bounded grace. An AgentRuns call a fleet-wake path is still inside when the grace runs out is abandoned, and the AgentRuns retirement refusal now names its owner category, for example `sqlite_retirement_incomplete:AgentRuns (fleet-wake settlement)`. It carries no conversation or attempt id, path, SQL or content (ADR-225: owner categories only). Just before AgentRuns retires, disposal closes the coordinator for AgentRuns work, so a settlement (or any other coordinator path) starts no further call; the attempt it leaves unsettled is the next start's recover()'s.

Decisions (coordinator rulings, 2026-12-09): criterion #1 is met by reporting, not by waiting without a bound, and the owner is named by category only (a later ruling withdrew the conversation and attempt ids the first ruling asked for). Criterion #3 is met by a retirement fence.

Changes:
- Chat/console_fleet_wake.py: one seam, _agent_runs_call(path, database, operation, ...). Under the registry lock it refuses with the new AgentRunsClosed once close_agent_runs() has run, else registers the call's category; it then runs run_owned_db_call_to_end and unregisters. agent_runs_calls() returns one `fleet-wake <path>` per distinct category still running (deduplicated, first seen first). Every AgentRuns call the coordinator starts goes through the seam, by category: delivery (rows, progress sources, claim, its pauses, the deadline check, acceptance and the Ask-trigger pause, which run inside the delivery's turn), settlement (_finish_attempt and its pauses), intake, mount seed. _pause takes a path keyword.
- Chat/console_review_delivery.py: the review admission's AgentRuns read and its two pauses go through the seam as "review admission".
- Chat/console_runtime.py: _dispose_owned calls close_agent_runs() after its bounded drain, then reads the coordinator's registered calls. If any remain (running, or queued for a worker thread), AgentRuns is not retired at all: no handle is closed, and the refusal appends each category (TASK-45341's ruling). With none, retirement runs as before; if it is refused for another owner the message stays bare, so its existing pins hold.
- The deadline watcher returns on AgentRunsClosed instead of treating it as a failure; otherwise the fence would make it signal a Stop at quit. A fenced settlement keeps the existing failure path (in-memory pause, unseen-completion mark); only its AgentRuns write is skipped.
- recover() is left on bare run_owned_db_call: disposal joins it (drain_recovery, unbounded) before the mark is set, and it checks _disposed, which is set earlier, before each call. Tests/Performance/test_console_fleet_recovery_shutdown.py pins its exact call shape.
- DB/base_db.py: SqliteRetirementIncomplete's docstring names the fleet-wake categories. backlog/decisions/225: a dated amendment that records this behaviour without changing the owner-categories-only logging rule.
- Tests/Architecture/test_module_size_ratchet.py: console_runtime.py 7214 -> 7223 (measured), then 7222 when retirement is skipped while a call is registered.
- Tests/Chat/test_console_fleet_wake.py: test_a_delivery_read_past_the_grace_is_named_in_the_retirement_refusal (holds pending_progress_sources past dispose(timeout_seconds=0.2); pins the exact refusal `(fleet-wake delivery)`, that the session id is absent, and that no retirement was attempted) and test_a_settlement_past_the_grace_starts_no_agent_runs_call_after_retirement (an accepted wake whose turn is in flight; the cancelled delivery's settlement is held in read_attempt past the grace; pins the refusal `(fleet-wake settlement)` with no session, conversation or attempt id in it, requires that no retirement was attempted, releases the read after dispose() returns, records snapshot/complete_wake/abort_wake/pause calls made after the fence and requires none, then runs a fresh coordinator's recover()).

Recovery state (pinned): the unsettled attempt goes from accepted to review_required; its chain to review_required with pause_reason interrupted_work; the new coordinator's pause_reason for the conversation is interrupted_work; the child result stays undelivered (wake_delivered_at None), so nothing is replayed or lost. That is the same chain state the old settlement wrote for a cancelled turn (a review pause with interrupted_work); no new recovery state.

The fence stays closed when retirement is skipped (review finding, checked by reading recover() and the wake scheduling path, then pinned). Reopening it would let a settlement write AgentRuns during app teardown. The cost is that a settlement still running at the fence loses its remaining writes, and the next start's recover() decides the outcome:
- A turn that returned normally leaves its attempt accepted, because complete_wake was refused. recover() takes it to review exactly as above (attempt review_required, chain review_required / interrupted_work). The user sees an interrupted-work review for a turn that finished.
- A never-accepted attempt (a preflight refusal whose abort_wake was refused) stays prepared. recover() takes it to review too, instead of aborting it for a retry.
- In both cases the child results stay undelivered, and no automatic wake takes them again:
  - claim_wake refuses every claim on a review_required chain (_check_admission).
  - The restarted coordinator keeps the chain in _paused, which _attempt and _deliver skip.
  - The attempt keeps its rows in automatic_wake_claims, because only _abort_attempt on a prepared attempt deletes them. A fresh claim of the same results is also refused, as result_already_claimed.
- ADR-225's 2026-12-09 amendment records both cases.

Review follow-up tests (Tests/Chat/test_console_fleet_wake.py unless named):
- test_a_returned_wakes_fenced_settlement_goes_to_review_and_is_not_woken_again: the wake's turn returns normally (on_terminal(True)), then its settlement is held in read_attempt past the grace. The test pins:
  - the refusal `(fleet-wake settlement)`, with no retirement attempted;
  - no ledger call after the fence, and the attempt still accepted;
  - after a fresh coordinator's recover(): attempt review_required, chain review_required / interrupted_work, the coordinator's pause_reason interrupted_work, and wake_delivered_at None;
  - a direct claim_wake of the child result on the recovered chain raises AutomaticWorkRefused (interrupted_work), and the result is still undelivered.
- test_the_deadline_watcher_returns_quietly_at_the_agent_runs_fence: with the fence set, _watch_deadline returns without a Stop signal, a deadline check, a pause or cancelling the delivery.
- test_a_mount_seed_past_the_grace_is_named_in_the_retirement_refusal: a _seed_owned_history task held inside pending_wake_conversation_ids makes dispose(timeout_seconds=0.2) refuse with exactly `sqlite_retirement_incomplete:AgentRuns (fleet-wake mount seed)` and attempt no retirement.
- Tests/Agents/test_code_review_boundary_ledger.py::test_review_admission_agent_runs_read_is_registered_and_fenced: while review admission's read_attempt is held, agent_runs_calls() is ("fleet-wake review admission",). After close_agent_runs() and the release, the admission raises AgentRunsClosed, no AgentRuns call starts after the fence, and nothing stays registered.

Evidence (2026-12-09, branch arch/fu-wake-dispose2, not rebased onto newer dev):
- Red on the code before this change (after TASK-45341): (a) the refusal was the bare `sqlite_retirement_incomplete:AgentRuns`, failing the owner assertion; (b) AssertionError: the settlement started AgentRuns calls after retirement, assert ['snapshot', 'pause'] == [].
- Category naming removed (temporary edit to the refusal, restored): both tests red, `- sqlite_retirement_incomplete:AgentRuns (fleet-wake delivery)` / `+ sqlite_retirement_incomplete:AgentRuns`, and the same for `(fleet-wake settlement)`.
- Negative control, fence only (close_agent_runs made a no-op, owner report kept): (b) red with ['snapshot', 'pause']. Restored.
- Reshaped when disposal stopped retiring while a call is registered (TASK-45341 ruling); the retirement hooks the two tests used no longer fire:
  - Delivery test: same exact refusal and no-id checks, plus `retirements == []` (no retirement attempted while its read is in flight). The read is released in teardown rather than by the retirement hook.
  - Settlement test: `late` now records ledger calls from the fence (a wrapper around close_agent_runs) rather than from the retirement attempt. The fence is set before any retirement decision, so the window is the same or longer. The held read is released only after dispose() returns, which is after the fence and the decision. The test also asserts `retirements == []`. The refusal, recovery and undelivered-result assertions are unchanged.
  - Against the branch head before the skip, both were red on `retirements == []` (AgentRuns was retired under the delivery's / settlement's read). With the skip, the fence-only control (close_agent_runs a no-op) still turns the settlement test red with ['snapshot', 'pause']. Restored.
- Green, then 10/10 serial runs of both new tests (with the earlier id format); after the category change, 5/5 serial runs of all three new fleet-wake tests.
- After the category change: the covering set below plus test_console_chat_start, test_console_review_owner_lazy, test_console_first_send_review_imports and Tests/UI/test_console_automatic_work_pause (23 files, -n 4 --dist loadfile) gave 802 passed, 4 failed. The 4 are test_console_chat_start.py::test_native_start_child_and_wake_share_original_allowance[generation|deadline] and ::test_native_configured_v2_initialization_and_stop_proposal[False|True]; they fail the same way on a dev-only worktree at the branch base. Preflight passed; ruff gate and ruff F clean; Tests/Architecture test_persistent_diagnostic_inventory, test_derived_artifact_checkers, test_module_size_ratchet and test_console_wave6_inventory (serial): 419 passed, 1 skipped.
- Covering set (the 13 files of TASK-45341's run plus Tests/Agents/test_code_review_boundary_ledger.py, test_console_code_review_continuation, test_console_code_review_authority, test_console_receipt_bootstrap, test_console_agent_sqlite_ownership, Tests/Architecture/test_module_size_ratchet.py; -n 4 --dist loadfile): 583 passed, 1 failed: Tests/Chat/test_automatic_wake_scheduling.py::test_waiting_conversation_precedes_a_busy_producers_next_wake (assert accepted[waiting_child] < accepted[hot_child]). It passes 5/5 alone; under 4 concurrent loops of 5 runs it failed 5 of 40 on the branch and 6 of 40 on a dev-only worktree at the branch base, on the same assertion: a load-sensitive acceptance-order check on dev, not this change.
- Review follow-up tests (2026-12-09). Each was shown red with its branch removed by a temporary source edit, then restored:
  - Gate reopened when retirement is skipped (`_agent_runs_closed = False` after the registered-call check): the returned-turn test failed with `AssertionError: the settlement started AgentRuns calls after the fence`, `assert ['snapshot', 'complete_wake'] == []`.
  - Watcher's `except AgentRunsClosed: return` removed: the watcher test failed with `assert ([{'session_i...unavailable'}) == ([], [], {})`. A Stop was signalled, and a history_unavailable pause was recorded.
  - Review admission put back on bare run_owned_db_call_to_end: the review-admission test failed with `assert () == ('fleet-wake ...w admission',)`.
  - Mount seed put back on bare run_owned_db_call_to_end: the mount-seed test failed with `- sqlite_retirement_incomplete:AgentRuns (fleet-wake mount seed)` / `+ sqlite_retirement_incomplete:AgentRuns`.
- Green: 10/10 serial runs of the ten FV tests together: the four new tests, the reshaped intake test, the three earlier fence/refusal tests, and the two existing cancelled mount-seed and review-admission join tests. Covering set (the same 23 files, -n 4 --dist loadfile): 807 passed, 4 failed. The 4 are the same test_console_chat_start nodes that fail on dev. Preflight passed; ruff gate exit 0; ruff F clean. No source file changed in this follow-up, so the size ratchet is untouched.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
