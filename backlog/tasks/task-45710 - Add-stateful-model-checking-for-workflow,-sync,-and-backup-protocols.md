---
id: TASK-45710
title: Add stateful model checking for workflow, sync, and backup protocols
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
updated_date: '2026-12-14T19:41:00Z'
labels:
  - testing
  - verification
  - agents
  - backup
dependencies: []
references:
  - Docs/Architecture/protocol-invariants.md
  - Docs/Architecture/agent-runtime.md
  - Docs/Architecture/notes-sync.md
  - Docs/Architecture/backup-recovery.md
  - Docs/superpowers/specs/2026-12-14-stateful-model-checking-design.md
  - Docs/superpowers/plans/2026-12-14-stateful-model-checking.md
  - Tests/Property/test_workflow_protocol_stateful.py
  - Tests/Property/test_notes_sync_protocol_stateful.py
  - Tests/Property/test_backup_recovery_protocol_stateful.py
  - backlog/tasks/task-45743 - Fix-reconstruct_request-inode-drift-refusal-after-atomic-save-UPDATE_NOTE.md
  - .github/workflows/merge-queue.yml
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The hardest regressions in `tldw_chatbook` occur in multi-step concurrency and recovery state machines — Console workflow admission/claim/pause/stop/recovery, review-first bidirectional Notes sync journaling, and Backup/Recovery admission fences and rollback. Hand-written scenario tests explore only the interleavings an author anticipates, leaving subtle state transitions untested until production or soak failures expose them.

Introduce stateful property-based model checking (`hypothesis.stateful.RuleBasedStateMachine`) — and optional concise formal protocol specs where warranted — for the highest-risk state machines so arbitrary operation sequences and fault injections are explored systematically.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit state invariants (safety properties such as no lost claims, no silent conflict overwrite, no rollback corruption, and idempotent recovery after crash/cancel) are documented for the selected core protocols: Console workflow lifecycle, Notes sync executor/reconciler, and Backup/Recovery admission & rollback.
- [x] #2 Executable `RuleBasedStateMachine` suites run against the real protocol implementations (with controlled fault injection for mid-operation failures, cancellations, and stale revisions) and verify every declared invariant across randomized action traces.
- [x] #3 The stateful suites run deterministically (bounded example budget for PR CI, deeper budget available for nightly/local runs) and are wired into the appropriate test workflow.
- [x] #4 Any real protocol invariant violations discovered during model checking are either fixed with regression tests or tracked as explicit follow-up Backlog tasks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Spec / Plan / Protocol Invariants Doc:**
  - `Docs/Architecture/protocol-invariants.md` (linked from `Docs/Architecture/README.md`) documents numbered safety/recovery invariants `WF-1..WF-6`, `NS-1..NS-5`, and `BR-1..BR-6` plus scaling/execution instructions.
  - `Docs/superpowers/specs/2026-12-14-stateful-model-checking-design.md` & `Docs/superpowers/plans/2026-12-14-stateful-model-checking.md`.
- **Executable `RuleBasedStateMachine` Suites (all tagged `@pytest.mark.property`, `@pytest.mark.stateful`, `@pytest.mark.bootstrap_profile`; `stateful` registered in `pyproject.toml`; inheriting `Tests/conftest.py`'s `TLDW_HYPOTHESIS_PROFILE=dev|ci|thorough` and collected automatically by `.github/workflows/test.yml` `core-tests` and `.github/workflows/nightly-deep.yml`):**
  - `Tests/Property/test_workflow_protocol_stateful.py` (`TestWorkflowProtocolStateMachine`): drives real `AgentRunsDB` (temp SQLite + reopen), `WorkflowRunsStore`, and `WorkflowRunService` across plans, attempts, reservations, publications, `remove_payloads`, forged-proof & `native_retirement_unproven` custody gates, change-window lifecycle/mutex, CAS stale-revision & premature-close fences, and DB reopens (14 non-vacuity counters).
  - `Tests/Property/test_notes_sync_protocol_stateful.py` (`TestNotesSyncProtocolStateMachine`): drives real `NotesDeviceStateStore` (temp SQLite + reopen), `plan_reconciliation`, `assert_review_token`, and `NotesSyncExecutor` across edits, both-sides conflicts (planner + executor fences), stale review & operation tokens, authority/filesystem/partial faults, `reconstruct_request` + `resolve_filesystem_cleanup` + `resume`, `KEEP_FILE`/`KEEP_NOTE`/`KEEP_BOTH` conflict resolutions, and store reopens (11 non-vacuity assertions).
  - `Tests/Property/test_backup_recovery_protocol_stateful.py` (`TestAdmissionProtocolStateMachine` + `TestJournalRecoveryStateMachine`): drives real cross-owner OS `flock` `Admission` handles (including transitive path/parent alias groups, `timeout`/`cancel` unwinds, `pause_requested`, `incompatible`, `remap`, and `LOCK_EX` idle leak checks) and real `Journal` persistence/recovery (`observe_artifact`, partial moves, `"uncertain"` byte-drift/deletion faults, journal tail tampering, all 11 forbidden direct `record()` calls, and `Journal.artifact_states()` / `observe_artifact()` digest consistency across staged/retired/published/restored transitions).
- **Real Protocol Defect Discovered & Tracked (AC #4):**
  - Hypothesis (`seed=303`) uncovered a genuine bug in `tldw_chatbook/Notes/notes_sync_executor.py:1524-1531` (`NotesSyncExecutor.reconstruct_request()` `stable_identity_digest` check refuses post-restart reconstruction of an admitted `UPDATE_NOTE` after an in-place atomic-save inode replacement, the exact twin of `TASK-34000.49`, while in-process `resume(original_req)` succeeds). Tracked with full shrunk counterexample in `TASK-45743` (`backlog/tasks/task-45743 - Fix-reconstruct_request-inode-drift-refusal-after-atomic-save-UPDATE_NOTE.md`).
- **Verification:**
  - `TLDW_HYPOTHESIS_PROFILE=ci pytest Tests/Property -m stateful -v`: **4 passed in 99.09s** (50 examples × 30 steps per machine).
  - `Tests/CI/test_github_actions_test_workflow.py`: **19 passed**, `test_layer_direction.py` OK, `suppression_gate.py` OK (0 new suppressions), `ruff check` 0 findings, `scripts/check_backlog_task_files.py`: all 6,705 task files readable.
<!-- SECTION:NOTES:END -->
