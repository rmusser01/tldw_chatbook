# Protocol invariants and stateful model checking

This document defines the explicit state spaces, transition rules, fault-injection surfaces, and numbered safety and recovery invariants for the three multi-step stateful protocols verified by Hypothesis `RuleBasedStateMachine` suites: Console workflow lifecycle, review-first bidirectional Notes sync, and Backup & Recovery admission fences and journal recovery.

Each protocol contract is anchored directly to its production modules (never a simplified reimplementation) and enforced continuously by its paired suite under `Tests/Property/`.

## Authoritative files

| Protocol | Production modules | Key symbols | Stateful model-check suite |
| --- | --- | --- | --- |
| 1. Console Workflow Lifecycle | `DB/workflow_runs.py`, `Agents/workflow_run_service.py`, `Agents/workflow_models.py` | `WorkflowRunsStore`, `WorkflowRunService`, `WorkflowSnapshot`, `WorkflowTaskAttempt`, `WorkflowTaskResult`, `WorkflowPayloadReservation`, `WorkflowDecision`, `WorkflowCheckpoint` | `Tests/Property/test_workflow_protocol_stateful.py` |
| 2. Review-First Bidirectional Notes Sync | `Notes/notes_sync_reconciler.py`, `Notes/notes_sync_executor.py`, `Notes/notes_device_state_store.py`, `Notes/notes_sync_models.py` | `plan_reconciliation`, `assert_review_token`, `assert_review_current`, `NotesSyncExecutor`, `NotesDeviceStateStore`, `NotesSyncOperationState` | `Tests/Property/test_notes_sync_protocol_stateful.py` |
| 3. Backup & Recovery Admission & Journal | `Backup_Recovery/admission.py`, `Backup_Recovery/journal.py` | `Admission`, `AdmissionError`, `AdmissionTimeout`, `AdmissionCancelled`, `Journal`, `observe_artifact`, `parse_event_records` | `Tests/Property/test_backup_recovery_protocol_stateful.py` |

Profile scaling (`dev` / `ci` / `thorough`) is owned by `Tests/conftest.py` (`TLDW_HYPOTHESIS_PROFILE`); the `stateful` pytest marker is registered in `pyproject.toml`.

---

## Protocol 1: Console Workflow Lifecycle

Owned by `tldw_chatbook/DB/workflow_runs.py` (`WorkflowRunsStore`, running inside `AgentRunsDB` / `automatic_work.transaction()`) and `tldw_chatbook/Agents/workflow_run_service.py` (`WorkflowRunService`, ADR-285).

### State space

- **Workflow status (`WorkflowStatus` in `Agents/workflow_models.py`):**
  `awaiting_plan`, `awaiting_approval`, `running`, `paused`, `stopped`, `completed`, `closed`, `recovery_required`, `removed`, `awaiting_resume`.
  Terminal statuses are `completed`, `stopped`, `closed`, and `removed` (only `remove_payloads` transitions a terminal non-removed workflow to `removed`).
- **Control & progress counters:** `control_revision` (starts at `1`, monotonically incremented by every CAS mutation in `_cas`) and `progress_cursor` (monotonically incremented by `save_plan`, `record_attempt`, and `publish_result`).
- **Task attempts (`WorkflowTaskAttempt`):**
  - `status`: `prepared`, `accepted`, `completed`, `failed`, `uncertain`, `closed`.
  - `retirement`: `pending`, `drained`, `unknown`.
- **Payload reservations (`WorkflowPayloadReservation`):** `reserved`, `published`, `removed`.
- **Change windows (`workflow_change_windows`):**
  - Conceptual lifecycle: `open` (`state='active'`, `anchor_attempt_id IS NULL`, `baseline='pending'`) → `anchored` (`anchor_attempt_id` bound via `anchor_change_window`) and/or `baselined` (`baseline` ∈ `{'completed', 'disclosed_failure', 'unresolved'}` via `baseline_change_window`) → terminal `published` (`publish_change_window` sets `state=ending='completed'|'disclosed_failure'`, `snapshot_count=len(ids)`) **XOR** `unused` (`unused_change_window` sets `ending='unused'`, `state='unused'|'disclosed_failure'`, `snapshot_count=0`). Payload removal transitions settled windows to `state='removed'`.

### Transition rules

1. **Creation (`WorkflowRunsStore.create`):** Idempotent on identical `(launch_id, canonical_json(request))`; raises `ValueError("launch_payload_conflict")` if `launch_id` is reused with a different request, and `WorkflowAlreadyExists` if the conversation already has a non-terminal workflow.
2. **Plan revision & status CAS (`save_plan`, `set_status`, `save_decision`, `remove_payloads`):** All mutate control state through `_cas(conn, workflow_id, expected_control_revision, status)`. `set_status` rejects `status="removed"` (`ValueError("invalid_workflow_status")`).
3. **Active-evidence gate (`_active`):** A workflow has active evidence while any of the following holds (unless recovery-reviewed in `closed`/`removed` state, where active `automatic_wake_attempts` still gate):
   - any `workflow_change_windows` row has `state IN ('active', 'unresolved')`;
   - any `workflow_task_attempts` or `workflow_phase_attempts` row has `status IN ('prepared', 'accepted', 'uncertain')` or `retirement != 'drained'`;
   - any `workflow_active_intervals` row has `ended_at IS NULL`.
4. **Attempt, reservation, and result custody (`record_attempt`, `record_retirement`, `reserve_result`, `publish_result`):**
   - `record_attempt` validates conversation/chain ownership and is idempotent on identical attempt payloads, raising `ValueError("attempt_identity_conflict")` on mismatch.
   - `record_retirement` never allows reverting `"drained"` back to `"unknown"` (`ValueError("retirement_conflict")`).
   - `reserve_result` reserves up to `RECORD_BYTES` (128 KiB) before dispatch, enforces per-workflow (`WORKFLOW_BYTES`) and total (`TOTAL_BYTES`) capacity, and rejects mismatched re-reservations or tombstoned (`state='removed'`) slots (`ValueError("reservation_conflict")`).
   - `publish_result` requires an active non-removed reservation (`ValueError("workflow_result_unreserved")`), verifies `run_id` ownership (`ValueError("invalid_workflow_result_ownership")`), atomically inserts `workflow_results`, sets reservation `state='published'`, updates attempt `status`, and advances `progress_cursor`. Replaying with different payload raises `ValueError("result_identity_conflict")`.
5. **Native-custody checkpoint gate (`WorkflowRunService.checkpoint_task`):** Requires an in-memory `_TaskEvidence` tracker with a bound `WorkflowChildReceipt` (`ValueError("native_receipt_custody_required")`), matching `workflow_id`/`run_id`, confirmed physical drain (`drained=True` and `tracker.drain is True`, no pending shell verifiers, no `"no_run"`/`"unknown"` failure — else `ValueError("native_retirement_unproven")`), and native run completion when `status="completed"`. Rewrites `result.checks` exclusively from native verifier observations rather than model-supplied claims.
6. **Change-window progression (`open_change_window`, `anchor_change_window`, `baseline_change_window`, `unused_change_window`, `publish_change_window`):**
   - `baseline_change_window` accepts only `state='active'` and `baseline='pending'` (`ValueError("workflow_window_baseline_conflict")`).
   - `unused_change_window` requires `state='active'`, `anchor_attempt_id IS NULL`, and `baseline IN ('completed', 'disclosed_failure')` (`ValueError("workflow_window_not_unused")`).
   - `publish_change_window` requires `state='active'` and an anchored attempt matching `run_id` (`ValueError("workflow_window_anchor_required")`), rejects foreign roots (`ValueError("workflow_window_foreign_root")`), and transitions the window out of `'active'` atomically with `workflow_change_window_refs`.

### Fault-injection surfaces

- Stale or out-of-range `expected_control_revision` on `set_status`, `save_plan`, `save_decision`, and `remove_payloads`.
- Attempting terminal closure (`completed` / `stopped` / `closed`) while attempts remain undrained/active or while a change window is still `active`/`unresolved`.
- Replaying `create`, `record_attempt`, `reserve_result`, `publish_result`, or `save_decision` with conflicting payloads, or attempting to downgrade `retirement="drained"` to `"unknown"`.
- Calling `WorkflowRunService.checkpoint_task` with forged/unbound attempts lacking native `WorkflowChildReceipt` custody.
- Conflicting or out-of-order change-window calls (`unused_change_window` on an anchored or published window; `publish_change_window` on an unanchored or unused window; duplicate `baseline_change_window`).
- Closing and reopening `AgentRunsDB` on the same SQLite file mid-lifecycle.

### Numbered invariants

1. **WF-1 (Active-evidence closure fence):** `WorkflowRunsStore.set_status(..., status="completed" | "stopped" | "closed")` always refuses with `ValueError("workflow_has_active_evidence")` whenever any task/phase attempt is active or undrained, any active interval is open, or any change window is `active`/`unresolved`, leaving `status` and `control_revision` unchanged.
2. **WF-2 (Optimistic control-revision CAS):** Any `set_status`, `save_plan`, `save_decision`, or `remove_payloads` with `expected_control_revision != current` raises `ValueError("revision_conflict")` (or `ValueError("invalid_revision")` for `< 1`) and performs zero state mutation; once terminal (`completed`, `stopped`, `closed`), non-`removed` CAS transitions refuse with `ValueError("workflow_terminal")`.
3. **WF-3 (Claim, reservation, and publication uniqueness):** Every recorded attempt retains its exact identity; each attempt can reserve at most one non-conflicting payload slot and publish at most one canonical `WorkflowTaskResult`; `read_result` / `_required_results` verify exact digest, reservation `state='published'`, and ownership without silent loss or overwrite.
4. **WF-4 (Native-custody checkpoint gate):** `WorkflowRunService.checkpoint_task` refuses any attempt lacking original native receipt custody (`ValueError("native_receipt_custody_required")`) or proven physical drain (`ValueError("native_retirement_unproven")`), ensuring model-forged checks can never enter `workflow_checkpoints` or `workflow_results`.
5. **WF-5 (Change-window mutual exclusion and monotonicity):** Every change window follows `open` → (`anchored` and/or `baselined`) → (`published` **XOR** `unused`); a window can never be both `unused` and `published`, cannot re-baseline once baselined, and keeps active-evidence closure fenced until settled.
6. **WF-6 (Crash-reopen persistence):** Closing and reopening `AgentRunsDB` on the same SQLite path preserves an identical `WorkflowSnapshot`, attempt statuses/retirements, payload reservations, published results, decisions, and change-window states.

---

## Protocol 2: Review-First Bidirectional Notes Sync

Owned by `tldw_chatbook/Notes/notes_sync_reconciler.py` (`plan_reconciliation`, `assert_review_token`, `assert_review_current`), `tldw_chatbook/Notes/notes_sync_executor.py` (`NotesSyncExecutor`), and `tldw_chatbook/Notes/notes_device_state_store.py` (`NotesDeviceStateStore`).

### State space

- **Direction (`NotesSyncDirection`):** `bidirectional`, `folder_to_notes`, `notes_to_folder`.
- **Root state (`NotesSyncRootState`):** `pending` → `{active, paused, disconnected}`; `active` ↔ `paused` → `disconnected` (terminal). Enforced by `_ROOT_TRANSITIONS`.
- **Binding state (`NotesSyncBindingState`):** `candidate` → `{active, disconnected}`; `active` / `paused` / `needs_attention` interconnect and may transition to `disconnected` (terminal). Enforced by `_BINDING_TRANSITIONS`.
- **Operation journal state (`NotesSyncOperationState`):**
  `pending` → `recovery_admitted` → `first_authority_applied` → `second_authority_applied` → `binding_updated` → `verified` → `completed` (terminal).
  Every non-terminal stage may transition to `needs_attention`; `needs_attention` may only re-enter `recovery_admitted` during explicit recovery. Enforced by `_OPERATION_TRANSITIONS`.
- **Reconciliation classifications:**
  - Safe actions (`NotesSyncActionKind`): `no_change`, `create_note`, `update_note`, `create_file`, `update_file`.
  - Attention items (`ReconciliationAttentionKind`): `conflict` (`both_sides_changed`, `out_of_direction_*`, `ambiguous_identity`, `duplicate_authority`, `note_implied_filesystem_move`), `deletion_review` (`file_missing`, `note_missing`, `both_missing`), `pause` (`duplicate_authority`, `stale_observation`).
  - Root skips (`ReconciliationSkipKind`): `offline`, `unsafe_root`, `capability`.
- **Conflict resolution & recovery choices:** `KEEP_FILE`, `KEEP_NOTE`, `KEEP_BOTH`, `SKIP` (`NotesSyncConflictChoice`); operation recovery choices `RESUME`, `RESTORE`, `DISCONNECT` (`NotesSyncRecoveryChoice`).

### Transition rules

1. **Pure observation planning (`plan_reconciliation`):** Deterministically hashes the entire `ReconciliationInput` (root flags, generations, direction, refused files, and sorted binding baselines/observations) into `ReconciliationPlan.observation_token`. Never mutates disk or DB and never picks a winner on divergence:
   - Bound binding with both `file_digest != baseline_file_digest` and `note_digest != baseline_note_digest` always emits `ReconciliationAttention(CONFLICT, "both_sides_changed", binding_id)` and **no** safe action.
   - Single-side change emits `UPDATE_NOTE` (file changed) or `UPDATE_FILE` (note changed) when permitted by `direction`, or `CONFLICT` (`out_of_direction_change`) otherwise.
   - Missing file/note emits `DELETION_REVIEW` (`file_missing`, `note_missing`, `both_missing`).
2. **Stale review fencing (`assert_review_token`, `assert_review_current`, executor guards):**
   - `assert_review_token(plan, observed_token)` raises `ValueError("stale_review")` whenever `plan.observation_token != observed_token`.
   - `NotesSyncExecutor.execute` re-observes both authorities against the reviewed snapshot and journaled operation token, refusing drifted state with `stale_observation` or `stale_operation_token` rather than overwriting concurrent edits.
3. **Durable journaled execution (`NotesSyncExecutor.execute`, `resume`, `undo_resolution`):**
   - Admits recovery intent in `NotesDeviceStateStore` (`RECOVERY_ADMITTED`) before touching either target authority.
   - Advances through `FIRST_AUTHORITY_APPLIED` → `SECOND_AUTHORITY_APPLIED` → `BINDING_UPDATED` → `VERIFIED` → `COMPLETED`, recording immutable recovery envelopes authenticated by `notes_sync_recovery_envelope_digest`.
   - On authority or filesystem failure (`NotesSyncAuthorityError`, `NotesSyncFilesystemError`, `NotesSyncFilesystemPartialError`), the operation transitions to/remains non-`COMPLETED` (e.g., `NEEDS_ATTENTION` or its last durable pre-failure stage) with durable journal and recovery records preserved for `resume` or explicit recovery.
4. **Store reopen idempotence (`NotesDeviceStateStore`):** Closing and reopening the SQLite device-state store reloads identical roots, bindings, pending/incomplete operations, and recovery envelopes without auto-clearing or auto-completing unfinished journals.

### Fault-injection surfaces

- Concurrent mutations to note content or file content after `plan_reconciliation` and before `assert_review_token` / `NotesSyncExecutor.execute`.
- Both-sides edits producing `both_sides_changed` conflicts across all three `NotesSyncDirection` modes.
- Authority write failures (`NotesSyncAuthorityError`) and filesystem write/replace failures (`NotesSyncFilesystemError`) injected mid-`execute` after recovery admission or between authority stages.
- Closing and reopening `NotesDeviceStateStore` after partial/failed execution and re-invoking `resume` or subsequent planning.
- Re-running already completed operation IDs (`operation_already_completed`) or stale operation tokens (`stale_operation_token`).

### Numbered invariants

1. **NS-1 (Review-first no-silent-conflict-overwrite):** Whenever both file and note have diverged from their recorded baseline digests, `plan_reconciliation` emits `ReconciliationAttentionKind.CONFLICT` (`"both_sides_changed"`) with zero safe mutating actions for that binding, and no automatic execution overwrites either side.
2. **NS-2 (Stale observation-token fence):** Any mutation to either side, binding baseline, direction, or root capability changes `observation_token`; `assert_review_token` / `assert_review_current` raise `ValueError("stale_review")`, and `NotesSyncExecutor` refuses stale observations (`stale_observation` / `stale_operation_token`) without mutating note or file content.
3. **NS-3 (Mid-apply fault journal durability):** An authority or filesystem fault injected during `NotesSyncExecutor.execute` never records `NotesSyncOperationState.COMPLETED`, preserves surviving non-corrupted user content, and leaves durable operation and recovery records intact in `NotesDeviceStateStore`.
4. **NS-4 (Store reopen idempotence):** Closing and reopening `NotesDeviceStateStore` preserves exact root, binding, operation-stage, and recovery-envelope state; unfinished operations remain resumable/recoverable rather than silently dropped or marked `COMPLETED`.
5. **NS-5 (Post-sync and conflict-resolution convergence):** Every `COMPLETED` sync action (`UPDATE_NOTE`, `UPDATE_FILE`, `CREATE_NOTE`, `CREATE_FILE`) and every `COMPLETED` explicit conflict resolution (`KEEP_FILE`, `KEEP_NOTE`, `KEEP_BOTH`) leaves the bound note content, disk file content, and `NotesSyncBindingRecord.content_digest` in exact agreement (with `KEEP_BOTH` preserving the displaced content in its verified conflict copy).

---

## Protocol 3: Backup & Recovery Admission Fences & Journal Recovery

Owned by `tldw_chatbook/Backup_Recovery/admission.py` (`Admission`, `AdmissionError`, `AdmissionTimeout`, `AdmissionCancelled`) and `tldw_chatbook/Backup_Recovery/journal.py` (`Journal`, `observe_artifact`, `parse_event_records`, ADR-126).

### State space

- **Admission control root (`Admission`):**
  - Registry file `registry.json` (plus crash-fencing `registry.pending.json` write intent) protected by `registry.lock`.
  - Per-namespace stable lock files `<sha256(namespace)>.{gate,lease,incompatible}`.
  - Transitive overlap groups computed by `_groups(registry, names)` across canonical paths, inodes, parent/child containment, and historical aliases.
  - Lease modes per handle:
    - `normal(namespaces)`: acquires `LOCK_SH` on `gate` transiently, then holds `LOCK_SH` on `lease` for the context lifetime.
    - `incompatible(namespaces)`: acquires `LOCK_SH` on `gate` transiently, then holds `LOCK_SH` on `incompatible` for the context lifetime.
    - `maintenance(namespaces, timeout, cancel=...)`: holds `LOCK_EX` on `gate`, acquires non-blocking `LOCK_EX` on `incompatible` (failing fast with `AdmissionError("known_incompatible_client")`), then acquires `LOCK_EX` on `lease` and `LOCK_SH` on `registry.lock`, re-verifying group stability before yielding a `MaintenanceSession`.
  - Non-nesting thread guard (`_nonnested()`): same-thread nested admission raises `AdmissionError("nested_admission_forbidden")`.
- **Restore journal (`Journal`):**
  - Directory `operation-<sha256(operation_id)>` containing `journal.lock` and strictly sequenced, SHA-256 hash-chained records `000000.json`, `000001.json`, … (`MAX_EVENTS = 100_000`, `version = 1`).
  - Artifact classification (`Journal.artifact_states()` → `_states`): per-`logical_id` verdict ∈ `{"staged", "retired", "published", "uncertain"}`.
  - Recovery verdict (`Journal.recover()`): `"prepared"` (only when the final record is `"prepared"` and every artifact classifies as `"staged"`) **or** `"recovery_required"` (fail-closed default for every other state or error).

### Transition rules

1. **Cross-owner exclusion (`Admission._admit`):**
   - Multiple independent `Admission` handles (or processes) may hold `normal` concurrently on overlapping namespaces (`LOCK_SH` on `lease`).
   - `maintenance` holds `LOCK_EX` on `gate` and `LOCK_EX` on `lease`, mutually excluding every `normal` holder and every concurrent `maintenance` holder on intersecting namespace groups.
   - Any active `incompatible` hold causes `maintenance` (and `remap`) on an overlapping group to refuse immediately with `AdmissionError("known_incompatible_client")`.
2. **Timeout, cancellation, and probe semantics:**
   - `maintenance(..., timeout=0.02)` (short positive contention timeout) under contention fails with `AdmissionTimeout("admission_timeout")` and unwinds all partial `ExitStack` locks cleanly.
   - Pre-set `cancel` (`threading.Event`) fails with `AdmissionCancelled("admission_cancelled")` and unwinds all partial locks cleanly.
   - `pause_requested(namespaces)` is a strictly non-blocking probe (`LOCK_SH | LOCK_NB` on `registry.lock` and each group `gate`); it returns `True` when a maintenance gate is held, `False` when uncontended (or when `registry.lock` is busy), never waits, never writes durable records, and never grants capture authority.
3. **Journal event-chain & recovery-execution guards (`Journal.record`, `_validate`, `_extend_records`):**
   - `Journal.record` enforces strict transition ordering (`_validate`) and hash-chain continuity (`sequence`, `previous`).
   - Direct `Journal.record()` calls for recovery-owned events (`prepublication_aborted`, `move_intended`, `move_observed`, `rollback_started`, `originals_validated`, `rollback_activation_recorded`, `rolled_back`, `rollback_metadata_started`, `rollback_metadata_applied`, `rollback_credentials_planned`, `rollback_credential_applied`) are unconditionally refused with `ValueError("recovery_execution_required")`.
   - `rollback_started` alone selects the rollback. `rollback_credentials_planned` and `rollback_credential_applied` rows before it do not change which forward event may follow, so Finish stays open (ADR-435).
   - Credential-application and catalog/held-capture events similarly refuse direct unguarded recording (`credential_held_application_required`, `catalog_finalization_required`, `rollback_held_capture_required`).
4. **Non-mutating fail-closed inspection (`Journal.recover`, `Journal.artifact_states`):**
   - Both acquire only a shared lock (`_locked(exclusive=False)`) and never create, rename, unlink, or repair candidate, target, or retained paths.
   - `Journal.recover()` catches `(OSError, ValueError, RuntimeError)` and returns `"recovery_required"` on any missing/corrupt/truncated tail, hash-chain break, invalid JSON, partial move, or unverified artifact state.

### Fault-injection surfaces

- Concurrent `Admission` handles sharing a `control_root` with overlapping and disjoint namespaces across `normal`, `maintenance`, and `incompatible`.
- Contended `maintenance(..., timeout=0.02)` (`AdmissionTimeout`), pre-set and mid-wait `cancel` events (`AdmissionCancelled`), and repeated `pause_requested()` probes before, during, and after contention.
- Calling `Journal.record()` directly with forbidden recovery events (`recovery_execution_required`) or out-of-order lifecycle events (`journal_transition_invalid`).
- Pre-commit filesystem faults after `"prepared"`: partial move of candidate/target/retained files, byte corruption in target or candidate, or deletion of candidate/retained files.
- Journal tampering faults: truncating a record JSON file, corrupting bytes/hash-chain fields, inserting sequence gaps, or reopening a fresh `Journal` handle on the damaged directory.
- Reversing pre-commit partial moves back to the original target and verifying `Journal.artifact_states()` and `observe_artifact()` identity/SHA-256 classification consistency across `staged -> retired -> published -> restored` transitions (full production rollback execution is covered by dedicated replacement/rollback suites).

### Numbered invariants

1. **BR-1 (Cross-owner mutual exclusion):** Independent `Admission` handles sharing a `control_root` never simultaneously hold `normal` and `maintenance`, two `maintenance` leases, or `incompatible` and `maintenance` on intersecting namespace groups (including transitive path/inode alias groups).
2. **BR-2 (Clean unwind on timeout, cancel, or exit):** Every `AdmissionTimeout`, `AdmissionCancelled`, `AdmissionError("known_incompatible_client")`, or normal context exit releases all acquired gate, lease, incompatible, and registry descriptors without wedging subsequent `normal` or `maintenance` acquisitions.
3. **BR-3 (Non-blocking authority-free pause probe):** `Admission.pause_requested(namespaces)` never blocks, never mutates control files, never grants admission/capture authority, and observes `True` when an overlapping maintenance gate is held and `False` once released.
4. **BR-4 (Non-mutating fail-closed journal recovery):** `Journal.recover()` and `Journal.artifact_states()` never mutate candidate, target, retained, or journal files; any pre-commit partial move, missing/corrupt/truncated journal record, broken hash chain, or unverified artifact causes `Journal.recover()` to return `"recovery_required"` (never `"prepared"`).
5. **BR-5 (Direct recovery-event refusal):** `Journal.record()` unconditionally rejects all recovery-execution events (`prepublication_aborted`, `move_intended`, `move_observed`, `rollback_started`, `originals_validated`, `rollback_activation_recorded`, `rolled_back`, `rollback_metadata_*`, `rollback_credentials_planned`, `rollback_credential_applied`) with `ValueError("recovery_execution_required")` without appending a record.
6. **BR-6 (Artifact-state & digest classification consistency across staged/retired/published/restored):** `Journal.artifact_states()` and `observe_artifact()` accurately classify staged, retired, published, and restored target artifacts and match recorded pre-operation SHA-256 digests across transitions without silent drift (full rollback orchestration is covered by dedicated replacement/rollback tests).

---

## Running Stateful Model Checks

### Executable suites

All three stateful suites live under `Tests/Property/` and are tagged with `pytestmark = [pytest.mark.property, pytest.mark.stateful, pytest.mark.bootstrap_profile]`:

1. `Tests/Property/test_workflow_protocol_stateful.py` — Protocol 1 (`WorkflowRunsStore` + `WorkflowRunService` over real SQLite `AgentRunsDB`).
2. `Tests/Property/test_notes_sync_protocol_stateful.py` — Protocol 2 (`plan_reconciliation`, `assert_review_token`, `NotesSyncExecutor`, and `NotesDeviceStateStore`).
3. `Tests/Property/test_backup_recovery_protocol_stateful.py` — Protocol 3 (`Admission` cross-owner locks and `Journal` persistence/recovery).

Each suite inherits Hypothesis profile scaling from `Tests/conftest.py` (never hardcoding `max_examples`, `stateful_step_count`, or module-level `settings.load_profile()`), defines its `TestCase` directly as a subclass of `<Machine>.TestCase` to avoid double collection, and asserts non-vacuity counters at the end of `runTest()` so every critical transition, fault, and recovery path is proven to execute (`> 0`).

### Local and scaled runs

| Tier | Profile (`TLDW_HYPOTHESIS_PROFILE`) | `max_examples` / `stateful_step_count` | Command |
| --- | --- | --- | --- |
| Local dev (default) | `dev` | `25` / `20` | `pytest Tests/Property -m stateful -v` |
| CI depth | `ci` | `50` / `30` | `TLDW_HYPOTHESIS_PROFILE=ci pytest Tests/Property -m stateful -v` |
| Deep soak | `thorough` | `300` / `100` | `TLDW_HYPOTHESIS_PROFILE=thorough pytest Tests/Property -m stateful -v` |

Run a single protocol suite directly when investigating a counterexample, e.g.:

```bash
TLDW_HYPOTHESIS_PROFILE=ci pytest Tests/Property/test_workflow_protocol_stateful.py -v
```

### Continuous integration and nightly soak coverage

No separate workflow entry is needed to run the stateful suites:

- **Main / comprehensive CI (`.github/workflows/test.yml`, `core-tests` job):** Runs `pytest Tests --ignore=Tests/UI` across 6 deterministic `pytest-shard` slices, automatically collecting all three `Tests/Property/test_*_protocol_stateful.py` suites.
- **Nightly deep soak (`.github/workflows/nightly-deep.yml`, `nightly-deep` job):** Runs `pytest ./Tests/ --run-slow` serially with `TLDW_HYPOTHESIS_PROFILE=thorough` (`max_examples=300`, `stateful_step_count=100`), exercising long interleaving sequences across all three protocols every night.

## Related docs

- [scheduling-workflows.md](./scheduling-workflows.md) — workflow authoring and session execution
- [notes-sync.md](./notes-sync.md) — lasting bidirectional notes sync architecture
- [backup-recovery.md](./backup-recovery.md) — ADR-126 backup/restore architecture and admission fence
- [database-layer.md](./database-layer.md) — `BaseDB` and `AgentRunsDB` storage ownership
