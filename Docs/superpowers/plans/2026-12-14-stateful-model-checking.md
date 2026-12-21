# TASK-45710 Implementation Plan: Stateful Model Checking for Workflow, Sync, and Backup Protocols

```text
ADR required: no
ADR path: N/A
Reason: Adds verification-only stateful Hypothesis model-checking suites and protocol invariant documentation against existing production protocols without altering storage schemas, runtime contracts, or cross-module boundaries.
```

> **Worktree:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-45710-stateful-model-checking`
> **Branch:** `feat/task-45710-stateful-model-checking` (branched from `feat/task-45705-lint-suppression-hardening`)
> **Python invocation rule:** Always run from the worktree root with `PYTHONPATH=.` using `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest`.
> **Design spec:** `Docs/superpowers/specs/2026-12-14-stateful-model-checking-design.md`

---

## Task 1: Document Protocol Invariants & Register `stateful` Marker (AC #1 & AC #3)

**Files:**
- Create: `Docs/Architecture/protocol-invariants.md`
- Modify: `Docs/Architecture/README.md`
- Modify: `pyproject.toml`

**Steps:**
1. Create `Docs/Architecture/protocol-invariants.md` documenting:
   - Exact state spaces, transition rules, fault-injection surfaces, and numbered safety/recovery invariants for:
     1. Console Workflow Lifecycle (`DB/workflow_runs.py`, `Agents/workflow_run_service.py`)
     2. Review-First Bidirectional Notes Sync (`Notes/notes_sync_reconciler.py`, `Notes/notes_sync_executor.py`, `Notes/notes_device_state_store.py`)
     3. Backup & Recovery Admission Fences & Journal Recovery (`Backup_Recovery/admission.py`, `Backup_Recovery/journal.py`)
   - Exact links to the three `Tests/Property/test_*_protocol_stateful.py` suites and commands for local `dev`, `ci`, and `thorough` runs (`pytest -m stateful`, `TLDW_HYPOTHESIS_PROFILE=thorough pytest -m stateful`).
2. Add a row for `protocol-invariants.md` in `Docs/Architecture/README.md`.
3. Register `"stateful: marks stateful Hypothesis model-checking suites"` in `[tool.pytest.ini_options].markers` in `pyproject.toml`.
4. Verify `pyproject.toml` parses cleanly with `tomllib` and `Tests/CI/test_github_actions_test_workflow.py` passes.

---

## Task 2: Console Workflow Lifecycle Stateful Model Checker (AC #1, #2, #3, #4)

**Files:**
- Create: `Tests/Property/test_workflow_protocol_stateful.py`

**Steps:**
1. Inspect `tldw_chatbook/DB/workflow_runs.py`, `tldw_chatbook/Agents/workflow_run_service.py`, `Tests/DB/test_workflow_runs.py`, and `Tests/Agents/workflow_support.py` to match exact real model schemas and transitions.
2. Implement `WorkflowProtocolStateMachine(RuleBasedStateMachine)` driving real `AgentRunsDB(tmp_path / "runs.db")`, `WorkflowRunsStore`, and `WorkflowRunService`:
   - Rules:
     - `save_plan`
     - `record_attempt`
     - `reserve_result`
     - `publish_result` (and duplicate publish rejection)
     - `record_retirement`
     - `attempt_forged_checkpoint_fails_closed` (via `WorkflowRunService.checkpoint_task` with model-claimed check lacking native custody)
     - `open_change_window`, `anchor_change_window`, `baseline_change_window`, `publish_change_window`, `unused_change_window` (plus mutual-exclusion refusal when trying to publish an unused window or mark a published window unused)
     - `save_decision`
     - `set_status_valid`
     - `set_status_stale_revision_fails` (CAS conflict fault injection)
     - `set_status_premature_close_fails` (active-evidence closure fence)
     - `reopen_db` (close and reopen real SQLite DB on the same file path)
   - Invariants:
     - Snapshot status and `control_revision` match reference model after every step.
     - Every claimed attempt stays present (no lost claims); published results are immutable and readable via `read_result`.
     - If workflow status is `"completed" | "stopped" | "closed"`, no active attempts or open change windows exist.
     - Change windows are never both `published` and `unused`.
   - Clean `teardown()` closing `AgentRunsDB` and deleting temp dir in `try/finally`.
   - Direct `class TestWorkflowProtocolStateMachine(WorkflowProtocolStateMachine.TestCase):` (no alias, no hardcoded `settings`) with `runTest()` asserting non-vacuous counters (`plans`, `attempts`, `publications`, `stale_cas_refusals`, `premature_close_refusals`, `forged_proof_refusals`, `window_transitions`, `reopens` all `> 0`).
3. Verify with `pytest Tests/Property/test_workflow_protocol_stateful.py -v` and `TLDW_HYPOTHESIS_PROFILE=ci pytest Tests/Property/test_workflow_protocol_stateful.py -v`, plus `ruff check` and `suppression_gate.py`.

---

## Task 3: Review-First Bidirectional Notes Sync Stateful Model Checker (AC #1, #2, #3, #4)

**Files:**
- Create: `Tests/Property/test_notes_sync_protocol_stateful.py`

**Steps:**
1. Inspect `tldw_chatbook/Notes/notes_sync_reconciler.py`, `tldw_chatbook/Notes/notes_sync_executor.py`, `tldw_chatbook/Notes/notes_device_state_store.py`, and `Tests/Notes/test_notes_sync_executor.py` to reuse the exact real request/observation/adapter contracts.
2. Implement `NotesSyncProtocolStateMachine(RuleBasedStateMachine)` driving real `NotesDeviceStateStore` (temp SQLite file with real close/reopen), real `plan_reconciliation` + `assert_review_token`, and real `NotesSyncExecutor` over a controlled fault-injecting authority + filesystem adapter (using one dedicated `asyncio.new_event_loop()` per instance, closed in `teardown()`):
   - Rules:
     - `edit_note` (mutates note content & increments note version)
     - `edit_file` (mutates file content & updates file observation/hash)
     - `reconcile` (runs real `plan_reconciliation`, records observation token & plan)
     - `execute_planned` (runs real `NotesSyncExecutor.execute` for planned one-sided create/update)
     - `execute_with_stale_token_refused` (mutates note or file after reconcile, verifies `assert_review_token` / executor refuses without mutating either side)
     - `execute_with_authority_fault` (injects `NotesSyncAuthorityError` mid-execute, verifies non-`COMPLETED` durable operation state and surviving content intact)
     - `execute_with_filesystem_fault` (injects `NotesSyncFilesystemError` / `NotesSyncFilesystemPartialError` mid-execute, verifies non-`COMPLETED` durable state and recovery safety)
     - `resolve_conflict` (explicit direction override `KEEP_FILE` / `KEEP_NOTE` / `KEEP_BOTH` when both sides diverged)
     - `reopen_store` (closes and reopens `NotesDeviceStateStore` on disk)
   - Invariants:
     - **No silent conflict overwrite:** whenever both note and file diverged from last synced baseline, `plan_reconciliation` surfaces conflict/attention and NEVER emits a silent overwrite action.
     - **Stale token safety:** refused stale-token execution never mutates note or file.
     - **Post-sync convergence:** whenever the last operation `COMPLETED` cleanly without subsequent edits, note content, file content, and recorded baseline hashes match exactly.
     - **Durable crash/fault state:** injected faults never produce a `COMPLETED` operation record and never corrupt surviving note/file content across reopen.
   - Clean `teardown()` closing `NotesDeviceStateStore`, event loop, and temp dir in `try/finally`.
   - Direct `class TestNotesSyncProtocolStateMachine(NotesSyncProtocolStateMachine.TestCase):` with `runTest()` non-vacuity assertions (`clean_syncs`, `conflicts_detected`, `stale_token_refusals`, `injected_faults`, `conflict_resolutions`, `reopens` all `> 0`).
3. Verify with `pytest Tests/Property/test_notes_sync_protocol_stateful.py -v` and `TLDW_HYPOTHESIS_PROFILE=ci pytest Tests/Property/test_notes_sync_protocol_stateful.py -v`, plus `ruff check`.

---

## Task 4: Backup/Recovery Admission, Journal & Rollback Stateful Model Checker + Closeout (AC #1, #2, #3, #4)

**Files:**
- Create: `Tests/Property/test_backup_recovery_protocol_stateful.py`
- Modify: `backlog/tasks/task-45710 - Add-stateful-model-checking-for-workflow,-sync,-and-backup-protocols.md`

**Steps:**
1. Inspect `tldw_chatbook/Backup_Recovery/admission.py`, `tldw_chatbook/Backup_Recovery/journal.py`, `Tests/Backup_Recovery/test_admission.py`, and `Tests/Backup_Recovery/test_later_rollback.py` for exact APIs and private-dir setup.
2. Implement TWO real state machines in `Tests/Property/test_backup_recovery_protocol_stateful.py`:
   - `AdmissionProtocolStateMachine` -> `class TestAdmissionProtocolStateMachine(AdmissionProtocolStateMachine.TestCase):`:
     - Uses independent `Admission(control_root)` / `Admission.open_existing(control_root)` handles per owner (respecting `_nonnested()`).
     - Rules: `register_namespace`, `enter_normal`, `exit_normal`, `enter_maintenance`, `exit_maintenance`, `contend_maintenance_timeout` (`timeout=0.0`), `contend_maintenance_cancelled` (`cancel=set_event`), `probe_pause_requested`, `enter_incompatible`, `exit_incompatible`, `remap_namespace`.
     - Invariants: no overlapping `normal` + `maintenance` on any namespace; no overlapping `incompatible` + other lease on any namespace; `pause_requested` never wedges or mutates lock state; every timeout/cancel unwinds cleanly so subsequent leases succeed.
     - Non-vacuity counters: `normal_entries`, `maintenance_entries`, `timeout_refusals`, `cancel_refusals`, `incompatible_entries`, `remaps` all `> 0`.
   - `JournalRecoveryStateMachine` -> `class TestJournalRecoveryStateMachine(JournalRecoveryStateMachine.TestCase):`:
     - Uses real `Journal(control_root, operation_id)` and real files in `tmp_path` (`candidate`, `target`, `retained`), calling real `observe_artifact`, `prepare_publication`, `artifact_states()`, `recover()`, plus controlled fault injections (staged->target partial move, simulated pre-commit rollback restoring original bytes, truncated/corrupted journal tail bytes, and disallowed recovery-event direct `record()` calls).
     - Invariants: `recover()` and `artifact_states()` NEVER mutate candidate/target/retained file bytes or digests; any interrupted/partial/truncated/corrupt journal ALWAYS returns `"recovery_required"` (never `"prepared"`); pre-commit rollback preserves exact original bytes/digests; direct `Journal.record()` of recovery-execution events fails closed with `ValueError("recovery_execution_required")`.
     - Non-vacuity counters: `prepared_clean`, `partial_moves`, `truncations`, `rollbacks`, `forbidden_record_refusals` all `> 0`.
   - Clean `teardown()` unwinding all active `ExitStack` leases and deleting temp dirs in `try/finally`.
3. Run all 3 stateful suites together under both `dev` and `ci` (`TLDW_HYPOTHESIS_PROFILE=ci pytest -m stateful -v`), verify any discovered defects are fixed or tracked in Backlog (AC #4), run `ruff check`, `suppression_gate.py`, `test_layer_direction.py`, `test_github_actions_test_workflow.py`, and `scripts/check_backlog_task_files.py`.
4. Update `backlog/tasks/task-45710*.md` (`status: Done`, check ACs `#1`–`#4`, record verification notes and any tracked findings).
