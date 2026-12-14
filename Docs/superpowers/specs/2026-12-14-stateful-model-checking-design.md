# TASK-45710 Design Spec: Stateful Model Checking for Workflow, Sync, and Backup Protocols

Date: 2026-12-14
Task: [TASK-45710](../../../backlog/tasks/task-45710%20-%20Add-stateful-model-checking-for-workflow,-sync,-and-backup-protocols.md)

## ADR Assessment

```text
ADR required: no
ADR path: N/A
Reason: Adds verification-only stateful Hypothesis model-checking suites and protocol invariant documentation against existing production protocols without altering storage schemas, runtime contracts, or cross-module boundaries.
```

## Problem Statement

Multi-step concurrency, journaling, and crash-recovery state machines in `tldw_chatbook` — Console workflow admission/attempt/result/change-window lifecycle, review-first bidirectional Notes sync, and Backup/Recovery admission fences & journal recovery — have large interleaving spaces that hand-written scenario tests only partially cover.

## Goals & Non-Goals

### Goals
- **AC #1:** Document explicit state spaces, fault surfaces, and safety/recovery invariants in `Docs/Architecture/protocol-invariants.md` (linked from `Docs/Architecture/README.md`).
- **AC #2:** Implement executable `hypothesis.stateful.RuleBasedStateMachine` suites under `Tests/Property/` driving the **real** production implementations (never fake protocol reimplementations) with controlled fault injection (mid-operation errors, cancellations, timeouts, stale revisions/tokens, DB/store reopens, and journal truncation).
- **AC #3:** Inherit `Tests/conftest.py`'s `TLDW_HYPOTHESIS_PROFILE` (`dev`: 25/20, `ci`: 50/30, `thorough`: 300/100) without hardcoded `settings` overrides, register the `stateful` pytest marker in `pyproject.toml`, and leverage existing PR CI (`.github/workflows/test.yml` `core-tests`) and nightly soak (`.github/workflows/nightly-deep.yml` `thorough`) collection of `Tests/Property/`.
- **AC #4:** Run deeper local verification (`TLDW_HYPOTHESIS_PROFILE=ci`) across all suites; any real protocol invariant violation uncovered is either fixed with a minimal regression test or logged with its shrunk counterexample in a tracked Backlog task.

### Non-Goals
- Do not modify `.github/workflows/*.yml` (PR CI and nightly-deep already collect `Tests/Property/`).
- Do not add external formal-verification binaries (e.g., Java/TLC) as required CI dependencies.
- Do not introduce global `settings.load_profile()` calls in test modules (forbidden by `Tests/conftest.py`).

## Detailed Design

### 1. Canonical Protocol Invariants (`Docs/Architecture/protocol-invariants.md`)
Documents three state-machine contracts anchored directly to production modules and stateful test files:
1. **Console Workflow Lifecycle (`DB/workflow_runs.py`, `Agents/workflow_run_service.py`)**
   - *Active-evidence closure fence:* `set_status` to `"completed" | "stopped" | "closed"` refuses (`ValueError("workflow_has_active_evidence")`) while any attempt or change window remains active.
   - *Control-revision CAS:* `set_status(..., expected_control_revision=...)` rejects stale revisions without mutating status or revision.
   - *Attempt / result custody & uniqueness:* Claims are never lost; each attempt can reserve and publish at most one result; `WorkflowRunService.checkpoint_task` refuses model-forged checks lacking native custody.
   - *Change-window lifecycle:* Windows follow `open` → `anchored` → `baselined` → (`published` XOR `unused`); cannot be both `unused` and `published`.
   - *Crash-reopen persistence:* Closing and reopening `AgentRunsDB` on the same SQLite path preserves identical snapshot, attempts, results, retirements, decisions, and change windows.
2. **Review-First Bidirectional Notes Sync (`Notes/notes_sync_reconciler.py`, `Notes/notes_sync_executor.py`, `Notes/notes_device_state_store.py`)**
   - *No silent conflict overwrite:* Whenever both note and file diverged from the last synced baseline, `plan_reconciliation` surfaces a conflict/attention outcome and never auto-overwrites either side.
   - *Stale review token fencing:* `assert_review_token` / executor rejects outdated tokens after either side mutates, leaving both note and file untouched.
   - *Durable journal & mid-apply fault safety:* Authority or filesystem faults mid-execution never mark an operation `COMPLETED`, preserve surviving content, and leave durable journal/recovery state intact across `NotesDeviceStateStore` reopen.
   - *Post-sync convergence:* Every `COMPLETED` sync (and explicit conflict resolution) leaves note content, file content, and recorded baseline hashes in exact agreement.
3. **Backup & Recovery Admission Fences & Journal Recovery (`Backup_Recovery/admission.py`, `Backup_Recovery/journal.py`)**
   - *Cross-owner mutual exclusion:* Independent `Admission` handles sharing a `control_root` never hold overlapping `normal` + `maintenance` (or overlapping `incompatible`) leases on intersecting namespaces.
   - *Clean release on timeout/cancel/exit:* `maintenance(..., timeout=0.0)` contention (`AdmissionTimeout`) and pre-set `cancel` (`AdmissionCancelled`) always unwind cleanly without wedging subsequent leases; `pause_requested()` never wedges or grants authority.
   - *Non-mutating fail-closed journal recovery:* `Journal.recover()` and `Journal.artifact_states()` never mutate candidate/target/retained files; any pre-commit partial move, missing/corrupt/truncated journal tail, or unverified state reports `"recovery_required"` (never `"prepared"`), and rollback preserves exact original bytes/digests.

### 2. Stateful Suite Design Rules (Shared Across All 3 Modules)
- **No double collection:** Define each `TestCase` directly as `class Test<Name>(<Machine>.TestCase):` (never alias a `TestCase` subclass at module scope).
- **Profile inheritance:** Do not override `max_examples` or `stateful_step_count` on the class; let `Tests/conftest.py`'s `TLDW_HYPOTHESIS_PROFILE` scale automatically (`dev` 25/20, `ci` 50/30, `thorough` 300/100).
- **Non-vacuity assertions:** Wrap `runTest()` on each `TestCase` subclass to reset module-level transition counters before `super().runTest()` and assert at the end of the whole property run that every critical transition/fault/recovery category actually fired (`> 0`).
- **Deterministic teardown hygiene:** Every state machine's `teardown()` closes all SQLite connections, exits any open `Admission` `ExitStack` leases, closes any dedicated `asyncio` event loop, and removes its temporary directory inside `try/finally`.
- **Markers:** Every suite carries `pytestmark = [pytest.mark.property, pytest.mark.stateful, pytest.mark.bootstrap_profile]`.

### 3. Test Modules
1. `Tests/Property/test_workflow_protocol_stateful.py`
2. `Tests/Property/test_notes_sync_protocol_stateful.py`
3. `Tests/Property/test_backup_recovery_protocol_stateful.py`

### 4. Verification Plan
- Run `pytest -m stateful -v` under default (`dev`) profile AND `TLDW_HYPOTHESIS_PROFILE=ci pytest -m stateful -v`.
- Verify `Tests/CI/test_github_actions_test_workflow.py`, `Tests/Architecture/test_layer_direction.py`, `Tests/lint/suppression_gate.py`, `ruff check`, and `scripts/check_backlog_task_files.py`.
