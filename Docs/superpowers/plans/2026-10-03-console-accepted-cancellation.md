# Console Accepted Cancellation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Inline execution is already authorized by the parent work.

**Goal:** Settle cancellation before provider entry without abandoning native ledger work, losing accepted input, or attempting an illegal terminal write.

**Architecture:** Keep ADR-079's durable ACCEPTED owner intact on unexpected cancellation, exposing explicit Retry/Discard. Explicit Stop uses the existing guarded Discard transaction after the captured callback settles. Retain actual finite worker tasks through repeated cancellation without changing genuine database borrowing or post-dispatch terminal semantics.

**Tech Stack:** Python, asyncio, existing Console controller/store, AgentRunsDB and CharactersRAGDB, pytest, Ruff, Bandit.

**Spec:** `backlog/decisions/079-console-library-conversation-authority.md`; parent `Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md`.

**Tracking:** TASK-33000.27, parent TASK-33000. Starting immutable BASE: `51f3eab39076e7b3a37d5622b63ef87924850cc3`.

## Global Constraints

- ADR required: no new ADR. This corrects implementation of ADR-079's existing accepted checkpoint, recovery, Discard and frozen-owner contracts.
- ACCEPTED proves provider invocation has not started; DISPATCH_STARTED means delivery is indeterminate. Neither is auto-replayed.
- Retry reuses the same durable USER/assistant owners and frozen authority. Discard keeps USER and atomically guards expected checkpoint revision, both message versions and both `deleted = 0`.
- Never widen the store's ordinary terminal guard, publish a fake dispatch transition, or infer turn-specific intent from the controller-global `_stop_requested` flag.
- Capture the exact owner/task before waiting. Other sessions, replacement turns, preexisting native borrowers, and the original provider/checkpoint callbacks remain untouched.
- Do not release accepted/queue ownership before the physical ledger callback and its owning native retirement finish. Repeated cancellation cannot cancel the draining worker.
- Bare stream-effect callers without a live accepted owner retain their existing observational cancellation semantics.
- Preserve post-dispatch explicit Stop/Close/Shutdown and unexpected-cancellation terminal receipts.
- No dependency, schema, sync, provider, UI, native admission, or Personal Context policy changes. No full-repository sweep, push, merge or PR.

## Root Cause And Alternatives

The unchanged BASE87 full persisted submit probe produced two authentic failures: reasonless Task cancellation raised `ConsoleDispatchSettlementError` while the checkpoint was ACCEPTED/not-in-flight; Stop returned False despite the registered accepted assistant/task. The first outside-Tests probe lacked private bootstrap setup and is not evidence. Relevant artifacts: `/private/tmp/chatbook-preledger-base.log` and `/private/tmp/test_console_preledger_cancel_probe.py`.

The stream registers its assistant/task before ledger work, but arms the direct/agent cancellation Event later. Its finally removes session cancellation state before the postcommit exception handler runs. That handler tries ordinary failed/stopped settlement and assumes provider_started=True. The store correctly refuses terminal settlement of a durable accepted owner that has not entered dispatch.

Three existing patterns guide the correction: `_drain_dispatch_transition` retains physical CAS work through cancellation; `_run_maintenance_agent_call` shields the actual guarded callback; `discard_dispatch_recovery` authenticates a live continuation and atomically keeps USER while discarding assistant/checkpoint.

Rejected alternatives: weaken terminal guards (would falsify accepted ownership); consult global Stop state (cross-session authority); allocate another session cancellation Event sidecar (requires stale/retry reset rules). Independent review disproved `Task.cancel(msg=...)` as reliable transport: Stop can be coalesced behind an earlier reasonless cancellation before the task resumes. Keep intent in the actual fingerprint-owned continuation instead, keyed by the exact active asyncio Task. Record it before cancelling, preserve an existing user-marker intent on repeated Stop, and consume it at that task's outcome. Continuation identity and frozen authority remain unchanged. Live Retry's claimed ACCEPTED owner is also authenticated; in_flight alone is not proof of dispatch. Internal Stop Discard explicitly suppresses queue resumption and releases postcommit activity on its own finalization exit.

## Stage 1: Qualify Actual Accepted Cancellation

**Goal:** Freeze the intended contract in real full-submit failing tests and review the concrete implementation boundary.
**Success Criteria:** Correct behavior failures on unchanged BASE51, with native cleanup safe even on failed assertions; direct and agent accepted branches exercised before provider contact.
**Tests:** Full persisted submit with held actual create_chain, reasonless cancellation, explicit Stop, repeated cancellation, and callback failure; real native handle captured inside the original worker, then positively observed closed.
**Status:** Complete

**Files:**
- Create `Tests/Chat/test_console_accepted_cancellation.py`.
- Read `Tests/Chat/test_console_agent_swap.py`, `Tests/Chat/test_console_durable_turn_acceptance.py`, `Tests/Chat/test_console_dispatch_recovery.py`, `Tests/fixtures/agent_dispatch_resources.py`.
- Modify this plan and the official TASK-33000.27 record only for evidence/tracking.

- [x] Write a callback barrier around the original `database.automatic_work.create_chain`, without replacing its result or SQLite contract. Import the opt-in original-constructor resource fixture. Retain the submitted task and release/await it before controller shutdown/creator close in finally.

```python
pending = asyncio.create_task(controller.submit_draft("accepted input"))
assert await asyncio.to_thread(entered.wait, 5)
recovery = store.dispatch_recovery_for_session(session.id)
assert recovery.checkpoint.state.value == "accepted"
assert not recovery.in_flight
pending.cancel()
await asyncio.sleep(0)
assert not pending.done(), "accepted owner escaped while its worker was live"
release.set()
result = await pending
assert result.accepted and result.provider_started is False
assert controller.provider_gateway.calls == 0
assert store.dispatch_recovery_for_presentation(session.id).recovery_needed
```

- [x] Parameterize actual direct/agent selections, cancel/Stop, repeated cancellation and held callback success/failure. For Stop, assert True, no provider, saved USER unchanged and original atomic discarded assistant/checkpoint. For unexpected cancellation assert BLOCKED with the same accepted owners, Retry/Discard actions and no terminal receipt.
- [x] Run the new tests before production changes with the project venv, original private bootstrap plugin, private cache/basetemp and timeout90. Record real assertions and exact exit status; setup/collection failures are not RED.
- [x] Review the plan and actual source with an independent reviewer; resolve owner/drain/Discard re-entry objections before Stage 2. First review identified unreliable cancel-message transport, automatic queue resumption, missing live Retry claimant and retained postcommit activity; revised controls must cover all four.

## Stage 2: Settle Captured Pre-entry Cancellation

**Goal:** Correct the controller boundary with the smallest owner-scoped change.
**Success Criteria:** Stage 1 tests pass without changing original store/database/provider contracts or raw effect cancellation tests.
**Tests:** Fresh Stage 1 GREEN; existing native callback cleanup and four actual post-dispatch Stop/Close/Shutdown/cancel controls.
**Status:** Complete

**Files:** Modify `tldw_chatbook/Chat/console_chat_controller.py` and the existing queue settlement seam in `tldw_chatbook/Chat/console_prompt_queue_coordinator.py`.

- [x] Add a private `stop_requests: dict[asyncio.Task[Any], bool | None]` field to the actual `_DurablePostcommitContinuation` (default factory, repr/compare False). Provider-going resumes register the exact task with None before warmup; only authenticated pre-entry Stop records bool intent. Discard prerequisites never register or clear an outer request; duplicate same-task provider resumes refuse before mutation. Repeated Stop preserves user-marker intent. Consume/remove the exact task request in its postcommit outcome and captured-owner finally; never read a replacement task or session-global cancellation flag.
- [x] Introduce a finite ledger-call helper. It calls original `run_owned_db_call`; only exact live recovery owners retain a shielded task. Raw effect callers simply await the original helper. No native handle closes from the awaiting task.

```python
worker = asyncio.create_task(run_owned_db_call(database, callback, *args, **kwargs))
cancelled = None
while not worker.done():
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError as exc:
        if cancelled is None:
            cancelled = exc
    except Exception:
        break  # retrieve original result/failure only after physical completion
if cancelled is not None:
    try:
        worker.result()
    except Exception:
        pass  # cancelled owner remains recoverable; callback failure is consumed
    raise cancelled
return worker.result()
```

Actual implementation must not suppress worker-origin cancellation or its original failure in an uncancelled caller. When cancelled work also fails, observe the failure and retain recovery; do not overwrite cancellation intent or falsely report provider contact.

- [x] Route the two upstream ledger callbacks through this helper. Capture owner identity before starting the callback; do not resample active_session_id after the wait.
- [x] In Stop, authenticate the registered active assistant/task using `_recovery_has_live_postcommit_continuation`, including an in-flight live Retry claimant, while excluding pending actual checkpoint CAS. Pause the original session queue; record intent in the exact continuation and cancel that exact task. Do not write a stopped terminal or mark recovery needed while the callback is physically live.
- [x] In the postcommit CancelledError handler, consult the actual completed checkpoint transition and exact accepted owner. Before dispatch, retain BLOCKED recovery with provider_started=False and original continuation. Explicit Stop invokes private `_discard_dispatch_recovery(..., resume_queue=False)` after provider_entry claim release. Public `discard_dispatch_recovery` forwards with the unchanged default queue-resumption behavior. The original atomic transaction remains unchanged; existing queue settlement registers the exact settled owner but skips resume/drain for internal Stop. Unexpected cancellation/shutdown retains recoverable accepted state. A pending/unknown handoff never becomes a claimed accepted-safe cancellation.
- [x] Preserve post-dispatch branches unchanged; retain conservative recovery if ordinary settlement fails. Preserve result owner/origin/queue/preparation fields. User transcript markers are emitted only after successful explicit Discard, never on rollback.
- [x] Successful internal Stop sets controller/result STOPPED, explicitly releases postcommit activity and returns provider_started=False, bypassing the normal retired-owner tail. No preparation/continuation/activity may remain after successful Discard.
- [x] Re-run the focused new tests and existing actual native-effect and post-dispatch controls. Inspect the diff against BASE51; no unrelated refactor.

## Stage 3: Recovery And Interleaving Qualification

**Goal:** Prove live/cold recovery and ownership safety, then commit the reviewed unit.
**Success Criteria:** Frozen scoped qualification, static/security checks, review, task evidence and normal local commits all complete; parent parity gates remain open.
**Tests:** Explicit live Retry/Discard reuse durable IDs; cold reconcile remains ACCEPTED/no provider; repeated cancellation/Stop preserves actual worker lifetime; changing viewed session does not redirect Stop; stale task/owner cannot stop a replacement; pending checkpoint CAS remains monotonic/conservative; existing queued accepted recovery and post-dispatch receipts unchanged.
**Status:** Complete

**Files:**
- Extend `Tests/Chat/test_console_accepted_cancellation.py` for the concrete interleavings.
- Existing regression modules: `Tests/Chat/test_console_durable_turn_acceptance.py`, `Tests/Chat/test_console_dispatch_recovery.py`, `Tests/Chat/test_console_dispatch_database_cleanup.py`, `Tests/Chat/test_console_agent_bridge_cancel_all.py`, `Tests/Chat/test_console_fleet_wake.py`.
- Update `backlog/docs/lessons-testing-evidence.md`, this plan, parent plan and official TASK-33000.27/parent tracking with exact evidence.

- [x] After cancelling a real accepted submit, call `retry_dispatch_recovery` or `discard_dispatch_recovery` explicitly and assert the same USER/assistant IDs. No provider calls occur during cancellation or reload; only explicit Retry invokes the scripted gateway.
- [x] Read original cold-reconcile and guarded-version/deleted controls, add only uncovered real cancellation round trips. Keep their atomic failure assertions unchanged.
- [x] Exercise Stop arriving during an already reasonless-cancelled held callback without inserting a yield between the second cancel and Stop. Also cancel, explicitly live Retry, hold its second original ledger callback, then cancel/Stop that claimant. Hold native close as well as callback return to prove actual retirement precedes settlement.
- [x] Hold a real queued entry's ledger callback after the manual root finishes; Stop settles that accepted queued owner once, keeps later entries paused and makes no later provider call until explicit Resume. Do not replace queue registry/coordinator or atomic Discard.
- [x] Exercise other viewed sessions, captured old task/replacement owners and held checkpoint CAS using original callbacks and deterministic barriers, not sleeps as lifetime evidence.
- [x] Freeze source hashes and run the scoped regression modules with explicit pytest plugins; do not modify runtime/tests during qualification. Record test count, exit status, inherited warnings, FD sentinel result and changed-line coverage (not whole-project coverage).
- [x] Run AST compile, Ruff baseline/new finding comparison, touched-range/new-file formatting, whitespace, and project-venv Bandit on changed runtime and tests (exclude test assert rule only). Fix new findings and requalify changed code.
- [x] Independent final review against BASE51 and this plan; fix actionable issues with genuine failing tests and a fresh frozen run.
- [x] Update Backlog evidence and lesson only if a generalizable incident is demonstrated. Commit only the exact reviewed files using normal hooks. Verify post-commit source hashes/static evidence and clean tracked worktree; mark TASK-33000.27 Done only after all AC are met.

## Execution Notes

- 2026-10-03: Existing TASK-33000.27 is In Progress. No production cancellation changes yet. Optional Stop disposition question is unanswered; implementation follows the recommended existing Discard contract, retaining the saved USER. Inline execution continues under the parent authorization.
- Review repair: the corrected current-source warmup run has three authentic failures (trace Stop/Shutdown report provider entry; memory-preflight Stop returns False) and eight passing controls. Typed settlement errors require an original persisted ACCEPTED read, exact checkpoint equality and no completed/pending CAS before accepted-safe handling. Unknown/unreadable native outcomes remain conservative. Register provider-going resumes in the captured continuation's existing task map with `None` meaning no Stop request; never register Discard prerequisites, erase an outer request on same-task re-entry, or select an ambiguous task. Remove the exact registration in finally. After committed Discard, release postcommit activity even if marker/state projection fails. Add genuine warmup/re-entry/projection controls before implementing this repair.
- Final focused cancellation controls: 43 passed in 42.22s, including actual queued-notification failure after committed Discard and two ephemeral ledger-failure compatibility controls. Final source review found no actionable issues. The first expanded run passed 1,054 bodies but retained FD growth285; it is not clean qualification. TASK-33000.28/.29 address the distinct proven creator/serialized-worker roots. A later run interrupted for the final two-thread join repair is also excluded. The current expanded run freezes all sixteen changed Python sources after fresh static checks; completion, resource evidence and local commits remain pending.
- Final split qualification: structural116 passed/777.23s (three inherited syntax
  warnings), runtime/native1,116 passed/765.11s (one inherited syntax warning),
  both exit0. Seventeen changed Python hashes match final static and both frozen
  reports; the production/census inputs remained unchanged. Native teardown
  errors0; original FD sentinel14 to23, growth9 versus285, with no threshold,
  warning-filter or forced-GC workaround. This is not global leak-free proof.
  Changed executable coverage: controller119/130, queue2/2, store11/12, total
  132/144. Defensive refusal and mismatched-context-owner branches remain
  uncovered. Ruff374/374, runtime Bandit29/29, tests8/8 (B101 tests only),
  new0/errors0; compile/AST, touched formatting and whitespace clean. Logs,
  complete args, hashes, FD and coverage reports are retained under
  `/private/tmp/chatbook-accepted-split-{guard,core}-final`; the failed combined,
  interrupted and stale-count reports remain separately preserved. Source review
  is clear. Normal local source commits and post-commit closeout remain pending.
- Source committed as `e27120363e0004d998bbe9b5831b1ec3ca293e2d` with normal
  Git hooks/no bypass. Seventeen committed Python hashes and pre/post-commit
  static reports are identical; tracked worktree and BASE-to-HEAD whitespace
  are clean before tracking closeout. Related28/29/30 source units are committed.
  Inherited Git GC/unreachable-object warnings remain untouched. No push,
  merge, full sweep or full-parity claim; parent Stages2/3 remain open.
