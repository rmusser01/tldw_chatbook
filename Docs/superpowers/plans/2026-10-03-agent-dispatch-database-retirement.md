# Agent Dispatch Database Retirement Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline with TDD,
> one independent scoped review, and normal narrow local commits.

**Goal:** Retire actual test-owned and finite Console worker database handles
without changing privacy admission or closing native borrowers prematurely.
**Architecture:** Follow existing `Tests/fixtures/character_keyword_resources.py`
constructor observation to track real database owners, but close only creator
thread handles through their existing APIs. Reuse `base_db.run_owned_db_call`
for any proven finite worker gap; it closes newly opened handles on the worker
after callback settlement and leaves borrowed/memory/custom owners unchanged.
**Tech Stack:** Existing pytest, SQLite, threading and asyncio APIs only.
**Tracking:** TASK-33000.26; BASE is TASK-33000.25 closeout `87f79f1d4c`.
**Spec:** Parent purge plan and its TASK-33000.25 qualification requirements.
**ADR required:** No. Routine demonstrated fixture/finite-worker lifetime fixes
preserve existing owning-close/admission contracts; no schema, policy, store,
foreign-thread closure or new authority mechanism.

## Constraints

- Keep all real native storage admission and provider execution guards enabled.
- Constructor observation must call the original constructor without changing
  class identity, database paths, setup or return values.
- Never use GC, warning filters, threshold increases or private registry clearing
  as a fix. Uncertain and active native handles remain registered.
- Fixture teardown follows joined test workers; foreign creator owners refuse
  cleanup rather than being forcibly closed by the teardown thread.
- Track test-created AgentService instances only to join their actual fleet
  threads in exception-safe context teardown; assert termination before any
  database close. Keep actual thread references across turn-map resets through
  original run_turn observation; do not enumerate/close unrelated process workers.
- Include the already cached default WorkspaceDB in the before/after census.
  A live creator-thread handle present at entry remains borrowed. A previously
  closed/absent handle reopened by this test is newly owned and retires through
  original creator-thread close; no registry clearing or replacement.
- No full-repository sweep, real user database/keyring operations, push or merge.
- Teardown attempts all owned joins and all safe creator retirement even after
  an earlier cleanup failure. Preserve every failure, leave timed-out service
  owners and possibly shared Workspace owners live, and refuse new foreign
  handles before creator retirement rather than closing uncertain native work.

## Stage 26.1: Prove Owner Lifetimes
**Goal:** Distinguish incomplete fixture retirement from finite worker leaks.
**Success Criteria:** Native-handle evidence, not descriptor totals alone.
**Tests:** New fixture-owner tests and real Console composition checks.
**Status:** Complete

- [x] Attribute current shared726 scope by per-test counts and read-only lsof:
  fleetcontinuation80, selectedbridge53, usage13, snapshot4, gateway2; final GC
  leaves growth152 unchanged. Physical voice/watchdog/exchange scopes grow0.
- [x] Reproduce retained disposable DB growth on immutable pre-egress BASE:
  three representative real tests pass while FDs14 -> 32 survive final GC.
- [x] Independently review this complete plan before implementation.
- [x] Add `Tests/Agents/test_dispatch_database_cleanup.py`: construct a genuine
  file-backed AgentRunsDB through the cleanup context, capture its native handle,
  exit the context and require `sqlite3.ProgrammingError` on `SELECT 1`.
  Initially yield tracked owners without closing: this must fail for a live
  real handle. Also prove borrowed worker handles are not revoked by the helper.
- [x] Apply read-only native-owner census to the actual persisted controller
  composition from TASK-33000.25. If any worker-owned handle remains after the
  creator handle closes, identify its exact actual callback and thread before
  changing runtime code. Real persisted composition leaves an `asyncio_0`
  AgentRuns handle after creator close; the maintenance bridge worker correctly
  treats the earlier ledger callback handle as borrowed. Actual direct-send
  `create_chain` success/failure closure tests are both genuine native RED.

## Stage 26.2: Retire Through Existing Owners
**Goal:** Fix demonstrated ownership gaps with existing close boundaries.
**Success Criteria:** No native handle outlives its owning finite operation;
joined fixture resources retire without truncating persisted usage/transcripts.
**Tests:** Success/failure/cancellation and borrowed-handle controls.
**Status:** Complete

- [x] Add `Tests/fixtures/agent_dispatch_resources.py` with an opt-in fixture
  and testable cleanup context. Track actual AgentRunsDB/WorkspaceDB instances
  and their constructor thread. At teardown, call each creator-thread owner's
  original `close()`; verify captured native handles positively closed and
  report outstanding registered handles instead of clearing them.
- [x] Extend owner tests with a reused cached WorkspaceDB after a previous
  creator close, a genuinely borrowed open Workspace handle, a held native
  worker and an exception in the test body. Require no forced foreign close
  and joined retirement before cleanup. Preserve first-error diagnostics.
- [x] Import the fixture explicitly in only these affected modules:
  `Tests/Agents/test_fleet_continuation.py`, `test_personal_context_prompt.py`,
  `test_personal_context_purge_dispatch.py`; `Tests/Chat/test_console_agent_bridge.py`,
  `test_fleet_usage_reattach.py`, `test_personal_context_purge_dispatch.py`,
  `test_console_personal_context_snapshot.py`. Preserve all existing assertions.
- [x] Strengthen `test_console_agent_bridge._join_fleet_threads` to assert
  actual termination. Move affected usage gate-release and joins into the same
  `finally`, so assertion failure cannot skip the join. Add a held-thread test
  proving a timed-out join refuses instead of silently certifying teardown.
- [x] New synchronous root test helper uses existing
  `operation_owned_connection(service.db)` around its actual `run_turn`, so
  newly opened executor handles close on that executor thread; existing creator
  handles remain fixture-owned. Do not modify AgentService lifetime contracts.
- [x] Only if the actual controller callback census proves a runtime gap, add
  `Tests/Chat/test_console_dispatch_database_cleanup.py` with real file-backed
  DB/controller/ledger calls. Hold actual callback success/failure and cancel
  its waiter; native handle must stay live until the worker settles, then close.
  Preserve an existing worker-thread handle in a separate borrowed control.
- [x] For that proven gap only, replace each implicated
  `await asyncio.to_thread(ledger.create_chain, ...)` / `ledger.snapshot` with
  `await run_owned_db_call(runs_db, ledger.<method>, ...)` in
  `Chat/console_chat_controller.py`, using the existing helper import. Do not
  apply a broad callback migration or add another retirement abstraction.
- [x] Run GREEN on new native ownership tests and focused actual controller,
  fleet continuation, late durable usage and provider drain regressions.
- [x] Review-fix controls: first foreign owner census failure does not skip a
  later safe native close; first held actual service join timeout does not skip
  a later service join. Collect multiple failures without losing the original
  test-body exception, and do not retire owners associated with failed joins.

## Stage 26.3: Review, Qualify and Commit
**Goal:** Frozen affected qualification without silently losing cleanup signals.
**Success Criteria:** Zero newly owned native handles after joined teardown;
no FD sentinel warning, no new static/security findings, normal local commits.
**Tests:** Same affected772 scope plus new ownership cases, not full repository.
**Status:** Complete

- [x] One scoped independent review of native ownership and changed test setup.
- [x] Run the previous exact affected qualification, plus new lifetime tests,
  with unchanged timeout90/private bootstrap setup and all workers joined.
  Keep the normal descriptor sentinel enabled; attributable platform singleton
  descriptors are not equivalent to unclosed native DB handles.
- [x] Project-venv Ruff/Bandit against frozen BASE, compile/AST, new-file or
  changed-range formatting only, whitespace and exact tested-file hashes.
- [x] Update task/plan/parent evidence, normal narrow local commit and tracking
  closeout. Direct non-agent Console purge leases, current policy freshness,
  control recovery/ACK/Settings/native/HTTP-peer gates remain open.

Native RED/GREEN invocation uses the existing project venv, explicit
pytest_asyncio/pytest_timeout plugins, disabled plugin autoload, private cache
and base-temp paths, `PYTHONDONTWRITEBYTECODE=1` and source/core PYTHONPATH.
The constructor tracking fixture is test-only and explicitly imported; it never
supplies admission authority or mocks native connection closure.

Plan review round1 found two P2 evidence/lifetime gaps: constructor-only census
misses the persistent default WorkspaceDB when its closed cache reopens, and
existing usage joins can be skipped on assertion failure while the shared join
helper silently accepts timeout. Both verified against actual source and added
above. Whole corrected plan approved round2, no remaining actionable findings.
Native initial RED: creator handle plus actual Console ledger callback
success/failure (3 failed/1 borrowed-control passed,4.03s), all missing native
closure assertions, not setup failures.

Current combined native owner/actual callback/persisted controller/legacy fleet
GREEN14/45.88s. Corrected actual stream-effect cancellation fails on frozen
BASE87 with "worker handle never closed" (1failed/7.96s); current GREEN1/3.38s.
Full durable submit cancellation had failed earlier with a separate terminal
settlement error, not a valid native closure RED; that defect is TASK-33000.27.
New actual held-fleet/body-exception controls exposed a previous-turn survivor
missed by last-turn-only joins (1failed/2controls passed,7.53s). Observe original
run_turn and retain exact fleet thread references across resets; no runtime
AgentService changes, forced foreign close or process-wide worker census.

Independent code review found P2 cleanup short-circuit. Genuine two-owner and
two-held-service RED2/6.50s reproduced skipped safe native retirement and a later
service left alive. Teardown now collects all failures, attempts each exact owned
thread join, retains failed-join service/possibly shared Workspace owners, and
continues safe unrelated creator retirement. Actual complete native suite
GREEN18/17.50s includes snapshot failure and both held ledger cancellations.
The initial blanket wake-snapshot failure observer also intercepted earlier
coordinator callbacks, where retained pending work is correct; replace that
unqualified expectation with the actual controller stream-effect callback.
Full actual authorized wake success remains covered. Superseded frozen run was
interrupted25cases/167.61s,exit2,hashesunchanged; not final qualification evidence.
Scoped reviewer followup cleared the corrected teardown. Frozen qualification
then finished 801 passing test bodies with three native teardown errors,
590.73s, exit1; all 18 hashes unchanged/static match, FD14 -> 50, growth36,
no normal sentinel warning. This is not final GREEN qualification.

### Qualification Followup: Actual Preview and Legacy Root

- [x] Narrowed authentic RED3: three passing test bodies/three native teardown
  errors,5.90s. An original-getter thread/stack observer confirms two actual
  preview calls leave `asyncio_0` default WorkspaceDB handles (one constructs
  the registry, another reuses it). The legacy live-fleet runner opens its
  AgentRuns handle in `_run`'s chain creation before bridge entry and opens its
  Workspace handle in the actual request planner. Its second reported AgentRuns
  handle is the creator's, correctly not retired while the foreign one remains.
- [x] Add actual real-bridge preview success/failure, held waiter cancellation
  and preexisting worker-borrower controls; add original legacy root native
  closure capture. Preserve all existing planner and durable usage assertions.
- [x] Review this demonstrated finite-boundary extension before runtime edits.
- [x] Reuse existing `_run_maintenance_agent_call` for the actual personal
  context preview callback, preserving its captured recovery admission,
  owning-thread retirement and retained shielded worker lifetime. Do not build
  a registry early for cleanup or migrate unrelated preview callbacks.
- [x] Wrap the whole legacy test `_run` helper, including chain creation, in
  existing `worker_guard(bridge)`; genuine creator/worker borrowers stay owned.
- [ ] Rerun native and affected frozen qualification, repeat scoped review,
  and update all verification hashes. Runtime scope remains only the controller;
  no AgentService/activation/database contract changes.

Expanded qualification:850 passed/one legacy observer failure,642.05s,exit1;
18 hashes unchanged/current static match,FD14 -> 83,growth69,no sentinel warning
and no native-fixture teardown errors. The added native bridge-worker observer
read caches after the newly owned helper had already retired them. Capture its
original `run_reply` handles before guard return, retaining all native closure,
caller borrowing and maintenance assertions. Additional direct-helper consumer
modules expose creator omissions:cancel-all growth47, lineage growth16.
Extend the existing explicit Agent/Workspace fixture only to those two modules;
lineage's real controller Notes creators close through their original API after
awaited shutdown, with registered native count zero. No quiescence/foreign close.

Review found a cancellation-test failure-path race:callback `returned` precedes
worker-guard native retirement, and controller shutdown does not join retained
preview tasks. First new control missed the race by sampling too early (GREEN1,
not RED). Its strengthened actual shutdown-entry observer reproduces it while
original native close is held (RED1/2.82s). Preview-test `finally` now awaits exact
retained worker tasks before creator cleanup; ledger-test `finally` awaits its
existing post-close signal. A dedicated actual Workspace creator in the
two-service timeout control proves conservative preservation until joined work
settles, then original creator-thread close. Runtime changes remain the same
three finite controller callbacks; all further changes are qualification-only.
Final scoped review, fourteen-file static checks and current frozen qualification
remain required before completion and commit.

Final followup review cleared P2/P3 and the exact test-resource/observer changes,
with no actionable findings; reviewer closed. Combined post-fix GREEN48/53.47s.
Fourteen-file static renewal initially caught two new I001 imports; its gate
refused to start pytest. Corrected final checks: Ruff236/236, runtimeBandit16/16,
testBandit0/0 (B101 tests only),new0/errors0,all compile/AST/formats/whitespace
clean. Final expanded852-case qualification is running with 21 frozen touched
and prior source hashes; this unit remains incomplete until that run settles.

Final qualification settled GREEN852/654.29s,exit0,no native teardown errors.
The actual report freezes 22 distinct Python files (correcting the earlier 21
estimate); all hashes remain unchanged and match final static evidence.
Descriptor counts14 -> 20,growth6 versus234 at TASK25, with the normal sentinel
unchanged and no warning/filter/GC workaround. The additional cancel-all and
lineage modules both grow0. Controller changed executable coverage4/4 (100%),
not repository coverage. The untouched invalid-escape warning remains.
AC1-3 are qualified; normal source commit and tracking closeout remain pending.

Normal source commit `0dad722a5fda850f2a5525c464388a17e2f666e1` contains exactly
18 scoped files, including the related read-only TASK27 investigation record.
Post-commit static report is byte-identical to qualified/pre-commit evidence;
all 22 qualified Python hashes still match. TASK26 is Done/all four ACs checked.
Parent plan/task and local progress record are updated for tracking closeout.
No push/PR/merge; inherited shared Git GC diagnostics remain untouched.
TASK27 cancellation and all remaining direct-provider/policy/control/ACK/Settings/
native/actual-peer parity gates remain open. Ordinary ongoing Sync stays v0.
