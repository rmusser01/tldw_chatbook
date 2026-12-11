# Notes Import Safety and Interrupted-Approval Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep local Database Notes Import once non-destructive and let users recover the exact approved work across Library visits within one app session.

**Architecture:** The existing import controller becomes a lazy, profile-bound app-session owner; Library visits attach only presentation. The existing receipt ledger remains the source of truth for effects; the controller verifies and resumes existing approvals, and never writes from an unknown outcome.

**Tech Stack:** Python 3.12+, asyncio/threading, Textual 8, SQLite, pytest.

---

**Backlog:** [TASK-21533](../../../backlog/tasks/task-21533%20-%20Fail-closed-destructive-Notes-import-replacement-and-recover-interrupted-approvals.md)

**Spec:** [Notes Import Safety and Interrupted-Approval Recovery](../specs/2026-08-23-notes-import-safety-recovery-design.md)

**Base checked:** `de1e1eca1b7deae96f3275a780b443bb528d41b6`

**Implementation rebase:** `origin/dev` at `9d8a9e2f55` (2026-12-11).

ADR required: yes — amendment

ADR path: [backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md](../../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery)

Reason: The lifetime of one-time import approval and execution moves from a screen to the running application. The durable schema, service bundle, server contract, and lasting-sync ownership are unchanged.

## Entry conditions and file map

- Work from the isolated `codex/notes-import-safety-recovery` worktree, not the local `dev` checkout. Fetch and check touched seams against dev before product edits. Keep TASK-21533 In Progress. Do not run the full suite without the user's explicit request.
- Install `pip install -e ".[dev]"` in a dedicated Python 3.12+ environment. From the worktree root in zsh/bash, set `notes_test_parent=$(mktemp -d)` and check that it is nonempty, is an owned directory, and is outside the user's real Chatbook profile. The commands below invoke `python -B tools/run_guarded_pytest.py "$notes_test_parent"` as `notes_pytest`; define the shell function `notes_pytest() { python -B tools/run_guarded_pytest.py "$notes_test_parent" "$@"; }`. Use the repo guards, not ad hoc home/config switches. Save per-run receipts and node IDs.
- `tldw_chatbook/Library/library_note_import_state.py` owns pure transitions and projections. `tldw_chatbook/UI/Library_Modules/library_note_import_controller.py` owns workflow commands. New `tldw_chatbook/UI/Library_Modules/library_note_import_recovery.py` contains the narrow attempt/join logic, with no widget or app dependencies. New `tldw_chatbook/UI/Library_Modules/library_note_import_wiring.py` supplies app-side dependencies.
- `tldw_chatbook/Notes/note_import_receipts.py` owns exact readback and existing-session checks. `notes_device_state_schema.py` and `notes_device_state_store.py` supply read-only validation and the existing native connection seam; they do not gain a migration. `note_import_executor.py` keeps using the existing effect reducer and version-checked target.
- `tldw_chatbook/app_service_wiring.py` and `app_lifecycle.py` own construction and drain. `UI/Screens/library_screen.py`, `UI/Library_Modules/library_notes_controller.py`, `UI/Library_Modules/library_notes_sync_controller.py`, and `Widgets/Library/library_{note_import,notes}_canvas.py` own mounted routing, actions, and focus. Screen state carries only the render projection, never the approval.
- Read [design language](../../../backlog/docs/design-language.md), [component patterns](../../../backlog/docs/component-patterns.md), [test evidence](../../../backlog/docs/lessons-testing-evidence.md#a-test-that-always-failed-early-has-never-run-its-later-lines-task-43647-2026-11-30), and the [Library shell internals](../../Architecture/library-shell.md). Preserve current Obsidian recognition, grouping, safe collision handling, and existing Notes mutation admission.

## 1. Unblock the existing baseline

**Files:** `Tests/UI/test_library_note_import_flow.py`, `Tests/Notes/test_note_import_executor.py`, `Tests/Notes/test_note_import_receipts.py`.

- [x] Reproduce the two profile refusals and the outdated backup assertion before editing tests:

  ```bash
  notes_pytest Tests/UI/test_library_note_import_flow.py::test_picker_file_enters_destination_without_immediate_note_mutation --tb=short
  notes_pytest Tests/Notes/test_note_import_executor.py::test_target_ensure_folder_is_deterministic_and_replay_safe --tb=short
  notes_pytest Tests/Notes/test_note_import_receipts.py::test_notes_sync_state_path_is_profile_local_and_not_a_generic_database_path --tb=short
  ```

  Expected on the pinned base: `raw_source_selection_changed` in app setup, the same refusal in the first real SQLite target fixture, and a missing deleted Settings module in the receipt sentinel.

- [x] Keep the canonical private source for original cases. Add `@pytest.mark.bootstrap_profile` to `test_picker_file_enters_destination_without_immediate_note_mutation` and real executor consumers that do not write config. In mounted cases the test's own writes include those sent through the picker callback; when using the real preference saver, use `@private_profile_test` and include `request: pytest.FixtureRequest` in the test signature. Do not move a case to the shared route by removing a real assertion. Keep fixture-owned SQLite files under `tmp_path` and close their exact connections in `finally`. For the receipt sentinel, keep both negative inventory assertions and replace the removed source read:

  ```python
  settings_backup = (
      Path(__file__).parents[2] / "tldw_chatbook/Backup_Recovery/settings_backup_helpers.py"
  ).read_text(encoding="utf-8")
  ```

- [x] Run these three files as bounded groups: `notes_pytest Tests/UI/test_library_note_import_flow.py`, `notes_pytest Tests/Notes/test_note_import_executor.py`, and `notes_pytest Tests/Notes/test_note_import_receipts.py`. Require original assertions to run; treat further baseline reds and the receipt file-descriptor warning as findings to locate, not license to deselect. No production or global conftest changes in this step.
- [ ] Commit fixture and sentinel corrections: `git add Tests/UI/test_library_note_import_flow.py Tests/Notes/test_note_import_executor.py Tests/Notes/test_note_import_receipts.py`; `git commit -m "test(notes): restore isolated one-time import baselines"`.

## 2. Enforce folder-only updates and truthful copy

**Files:** `tldw_chatbook/UI/Library_Modules/library_note_import_controller.py`, `tldw_chatbook/Library/library_note_import_state.py`, `tldw_chatbook/Widgets/Library/library_note_import_canvas.py`, `tldw_chatbook/UI/Library_Modules/library_notes_controller.py`, `tldw_chatbook/UI/Screens/library_screen.py`. Tests: `Tests/UI/Library_Modules/test_library_note_import_controller.py`, `Tests/Library/test_library_note_import_state.py`, `Tests/Widgets/Library/test_library_note_import_canvas.py`, `Tests/Notes/test_note_import_executor.py`.

- [ ] Add RED tests to the existing controller harness. Build a one-note changed repeat by replacing `_plan(path).items[0]` with an exact versioned match and `allowed_actions=(*item.allowed_actions, ImportAction.UPDATE_EXISTING)`. Use real `note_import_planner.apply_item_override` in the harness for these tests. First choose Update; then test an injected pre-approval replacement plan, and a callback returning an approval for another plan (safe or destructive). Assert that the first uses only the membership effect, and the other two leave the executor and ledger untouched.

  ```python
  controller.set_item_action(item.item_id, ImportAction.UPDATE_EXISTING.value)
  chosen = controller.snapshot.plan.items[0]
  assert chosen.selected_action is ImportAction.UPDATE_EXISTING
  assert (chosen.replace_content, chosen.add_membership) == (False, True)
  assert chosen.memberships == item.memberships

  # In each refusal case, inspect the existing spy list after admission.
  with pytest.raises(ValueError, match="Import approval"):
      controller.admit_execution(retry=False)
  assert not any(call[0] in {"execute", "retry"} for call in calls if isinstance(call, tuple))
  ```

  Add an all-skipped recursive root case with a colliding folder. Choosing Update must either reopen collision review or show the effective unique sibling before approval. Toggle all rows off and on after an explicit rename; the painted destination and the plan must still agree. At the 48/60-column compact layouts, assert no replacement/membership toggle, no diff, reachable folder-only control, and **View Notes** for filed-only, created-only, and mixed settled receipts. Use actual mounted contents/messages, not source-string checks.

- [ ] Run `notes_pytest Tests/UI/Library_Modules/test_library_note_import_controller.py Tests/Library/test_library_note_import_state.py Tests/Widgets/Library/test_library_note_import_canvas.py -k 'folder_only or substituted_approval or reopened_collision or filed_receipt'`. Expected: failures for the old replacement default, old wording, or draft authority reaching admission.

- [x] In `set_item_action`, keep the existing single-item lookup. Route the accepted action through the shared override with `replace_content=False` and `add_membership=selected is not ImportAction.SKIP`. An Update without a reviewed membership is invalid. Reject non-Create/non-Skip group messages even if a caller forges them. When a directory override reactivates memberships, restore its held collision record only if it still describes the exact original or rewritten root and current selection; otherwise call the existing analyzer and safe-default resolver before publishing. Preserve cached collision choices only within that review. Use the same validator before approval, immediately after the callback, and on retry:

  ```python
  def _require_folder_only_plan(plan: NoteImportPlan) -> None:
      if type(plan) is not NoteImportPlan or any(
          item.replace_content
          or (item.selected_action is ImportAction.UPDATE_EXISTING
              and (not item.add_membership or not item.memberships))
          for item in plan.items
      ):
          raise ValueError("Import approval only permits creation and folder placement.")

  plan = self._require_review_plan()
  _require_folder_only_plan(plan)
  approved = self._approve(plan)
  if type(approved) is not ApprovedNoteImportPlan or approved.plan is not plan:
      raise ValueError("Import approval does not match this review.")
  _require_folder_only_plan(approved.plan)
  ```

- [x] Remove `set_item_choice`, `ItemChoiceRequested`, its screen/controller forwarders, and production diff building/rendering. Replace diff-specific tests with tests for the same target/context, no diff, and exact non-destructive effect. Remove the `content_diff` fields and helper when the existing render-only tests no longer consume them. Render the static review explanation once using the existing muted-text class; use the existing Update row and selection styling for the folder-only choice. Preserve **Confirm this match** for eligible single-note rows. Do not remove the existing lower-level executor replacement tests.

  In the projection replace `notes_written` with `notes_created: int = 0` and `existing_notes_filed: int = 0`. Share the existing counted-outcome formatting between progress and receipt, including `(counts.updated, "existing note", "existing notes", "filed")`. Keep the progress denominator from `planned_plan_change_count`. In the settled canvas replace the current CTA with:

  ```python
  if state.notes_created or state.existing_notes_filed:
      yield Button(
          "View Notes", id="note-import-view-notes",
          classes="library-canvas-action note-import-primary", compact=True,
      )
  ```

  The existing CTA handler returns to the normal Notes list. Do not filter or imply a folder reveal. Use the same semantics when a placement was already present. Use last-receipt metadata when revisiting a prior receipt; keep its denominator and evidence flags.

- [ ] Run the three full affected state/controller/canvas files plus `notes_pytest Tests/Notes/test_note_import_executor.py -k 'can_add_membership_without_replacing_content or stale_version_durably_fails_membership_effect or membership_attach_is_idempotent'`. Verify the real SQLite update keeps title, body, version, keywords, existing memberships, and source unchanged; expand the existing real test's before/after assertions where needed. Require both first attachment and replay to leave exactly one active placement. Stage these scoped edits and commit `fix(notes): limit Library import updates to folder placement`.

## 3. Preserve earlier content evidence through folder-only receipts

**Files:** `tldw_chatbook/Notes/note_import_receipts.py`, `Tests/Notes/test_note_import_executor.py`, `Tests/Notes/test_note_import_receipts.py`.

- [ ] Add `test_membership_only_receipt_preserves_prior_content_observation` using `real_executor`. Import one immutable plan, then use a new approval for the same source (same locator) with a changed payload and a membership-only Update to another manual folder. Look up the latest content observation by both public read-only APIs.

  ```python
  former = receipts.prior_observations_for_plan_read_only(original.plan)
  assert len(former) == 1
  assert executor.execute(filing).updated == 1
  assert receipts.prior_observations_for_plan_read_only(original.plan) == former
  assert receipts.prior_imported_notes_read_only((source,))[source.display_path] == former[0]
  ```

  In the same test run the real parser/classifier on unchanged bytes and then changed bytes: require Skip and Create new defaults respectively. Add a reducer test where a newer ambiguous, non-filing no-evidence, or duplicate source group is not silently bypassed. A newer valid content replacement must still supersede older content evidence.

- [ ] Run `notes_pytest Tests/Notes/test_note_import_executor.py::test_membership_only_receipt_preserves_prior_content_observation`. Expected RED: the newest folder-only receipt has no payload fingerprint and the previous exact observation is lost.

- [x] Keep the chunked lookup but use `ORDER BY item.source_locator_digest, session.updated_at DESC, session.rowid DESC, item.rowid, payload.payload_index` so each source's session groups are contiguous, newest first. Select the first non-filing group with normal semantics, without consulting older groups for that source afterward. Include the candidate approval ID in the SELECT. For a group with one Update/Updated item, one outcome, and no payload rows, load its full session via the same read snapshot and use `_derive_receipt_counts` to validate the terminal evidence. The following predicate uses the reloaded, validated rows:

  ```python
  def _filing_only_item_ids(snapshot: ImportSessionSnapshot) -> frozenset[str]:
      if snapshot.state is not ImportSessionState.COMPLETED:
          return frozenset()
      NoteImportReceiptRepository._derive_receipt_counts(snapshot)
      payload_items = {effect.item_id for effect in snapshot.payload_effects}
      membership_items = {effect.item_id for effect in snapshot.membership_effects}
      return frozenset(
          row.item_id for row in snapshot.items
          if row.selected_action is ImportAction.UPDATE_EXISTING
          and row.outcome is ImportItemOutcome.UPDATED
          and row.item_id not in payload_items
          and row.item_id in membership_items
      )
  ```

  Reuse the verified item IDs per candidate session in a bounded cache for the lifetime of this read (e.g. a 16-entry `lru_cache`). Use a streaming cursor and `itertools.groupby` on `(source_digest, session_id)` to avoid materializing arbitrary history; only group the rows for the current candidate, bounded by `MAX_RECEIPT_LEDGER_ROWS`. Keep the row scan and validation in the same transaction on the same connection, including callers using the read-only APIs. Skip only a single source row positively in this set, and only after verifying the source group is unambiguous. A validation failure retains the old fail-closed observation behavior; SQLite read failure remains a repository error. Do not record the filed source payload digest or modify cross-source/skip deduplication policy.

- [ ] Run `notes_pytest Tests/Notes/test_note_import_executor.py Tests/Notes/test_note_import_receipts.py -k 'prior_observation or prior_imported or filing_only or membership_only'`. Require the filing-only repro and existing repeat, ambiguity, multi-record, and read-only guards to pass. Stage the repo and these tests; commit `fix(notes): keep import matching evidence after filing a note`.

## 4. Verify and reopen durable authority without reseeding

**Files:** `tldw_chatbook/Notes/note_import_receipts.py`, `tldw_chatbook/Notes/notes_device_state_schema.py`, `tldw_chatbook/Notes/notes_device_state_store.py`, `tldw_chatbook/Notes/note_import_executor.py`, `Tests/Notes/test_note_import_receipts.py`, `Tests/Notes/test_note_import_executor.py`.

- [ ] Add RED real SQLite tests: `test_recovery_inspection_returns_typed_absence_without_creating_ledger`, `test_recovery_inspection_proves_exact_approval_and_reads_wal`, `test_recovery_inspection_does_not_treat_corrupt_schema_as_absent`, and `test_retry_missing_session_does_not_seed_work`. Include a mismatched digest with the same approval ID, a malformed session, a foreign or partial schema and a non-missing open refusal. Verify ledger/schema bytes before and after read-only inspection; have a concurrent reader see uncheckpointed committed WAL state. For the retry race, inspect with a real SQLite session and use a test-owned interleave to remove its row before existing-session admission. Test an entirely missing ledger independently. Target-call spies must record zero calls.

  ```python
  assert receipts.inspect_approved_read_only(approved) is None
  assert not receipts.db_path.exists()
  with pytest.raises(ImportReceiptSessionMissing):
      executor.retry_failed(approved)
  assert not receipts.db_path.exists()
  assert target_calls == []
  ```

- [ ] Run `notes_pytest Tests/Notes/test_note_import_receipts.py Tests/Notes/test_note_import_executor.py -k 'recovery_inspection or retry_missing_session'`. Expected RED: no verified readback seam, and retry currently enters the create-or-reopen `begin()` path.

- [x] Implement the result boundary. In `note_import_receipts.py` add `ImportReceiptSessionMissing(KeyError)` and raise it only at the missing-session-row check in `_load_snapshot`. Add a small private immutable observation containing the canonical `session_id` (hidden from repr) and the existing receipt. Return `None` only for verified native missing-artifact, canonical empty v0, or the typed missing session in a validated ledger. On open use `_connect(read_only=True, must_exist=True)` and the structured `PrivatePathError.result` with exact missing-artifact status/reason from the native connector. Never infer absence from `Path.exists()`, a generic `KeyError`, a SQLite message, or an unsupported/mismatched schema. In `notes_device_state_schema.py`, reuse the canonical v1/current object census and read-only checks of the exact tables/indexes; canonical empty v0 is absence. No DDL or repair in inspection.

  ```python
  @dataclass(frozen=True, slots=True)
  class VerifiedImportReceipt:
      session_id: str = field(repr=False)
      receipt: ImportExecutionReceipt

  # Inside inspect_approved_read_only, within one read-only transaction:
  try:
      snapshot = self._load_snapshot(connection, approved.approval_id)
  except ImportReceiptSessionMissing:
      return None
  if snapshot.plan_digest != approved._private_plan_digest():
      raise ImportReceiptConflictError("The import approval no longer matches its receipt.")
  return VerifiedImportReceipt(snapshot.session_id, self._build_receipt(snapshot, ()))
  ```

  Verify the total against `planned_plan_change_count(approved.plan)` before returning. Validate exact type/approval ID at entry. Use a normal WAL-aware SQLite read (not immutable mode) on the verified connection and close it in all paths. Do not log `PrivatePathError` or a plan digest; repository failures exposed to the coordinator use bounded enums/copy. Keep the private owner's native verification; “read-only” here refers to the schema and ledger, not a promise to replace SQLite's own WAL/SHM housekeeping or the private path posture checks.

- [x] At the executor boundary, add optional `on_admitted: Callable[[str], None] | None` to synchronous execution and feed it through `begin`. Record the private session ID immediately after the admission transaction returns successfully, before a fallible snapshot reload, progress dispatch, or target write. Bind the existing-only retry to an optional `expected_session_id` when the caller knows it:

  ```python
  snapshot = self._receipts.reopen_existing(
      approved, batch_size=self._batch_size, expected_session_id=expected_session_id
  )
  ```

  Split the common executor body at the current `begin`/state dispatch boundary. Initial `execute` still admits via `begin`; retry must not call it even indirectly. The retry call sequence below runs *inside* one connection scope with transactions on the same guarded existing-file connection. Verify exact session identity at admission before mutating rows; do not follow the probe with an ordinary create-or-open connection.

  ```python
  recovering_interruption = snapshot.state in {
      ImportSessionState.RUNNING, ImportSessionState.CANCELLED,
  }
  if snapshot.state is ImportSessionState.CANCELLED:
      snapshot = self._receipts.resume_cancelled(approved, batch_size=self._batch_size)
  if snapshot.state in {ImportSessionState.RUNNING, ImportSessionState.NEEDS_ATTENTION}:
      self._reset_retryable_rows(approved.approval_id, snapshot)
  if snapshot.state is ImportSessionState.NEEDS_ATTENTION:
      self._receipts.transition_session(approved.approval_id, ImportSessionState.RUNNING)
  return self._execute_started(
      approved,
      snapshot=self._receipts.load_session_snapshot(approved.approval_id),
      cancel_event=cancel_event,
      progress_callback=progress_callback,
      recovering_interruption=recovering_interruption,
  )
  ```

  `reopen_existing` checks approval, digest, batch size, and expected session identity at admission. The device state's connection scope uses must-exist, no-schema-initialization mode for retry (including transitions and aggregation). In `NotesDeviceStateStore`, an explicit worker-local borrowed connection takes precedence over the ordinary cached getter for this scope, after the normal core-connection checks. Never fall back to an ordinary connection if the borrowed one is refused or retired. Restore the prior binding on exit and close only the finite connection this scope opened. Keep the existing commit semantics and version checks. A missing file or row leaves ledger and target untouched. A completed session stays on its terminal receipt.

  Keep the existing retry reset order (items, payload/membership effects, folder effects deepest first), but allow the retry-only reset path to resume from an already `RUNNING` exact session, including cancelled-then-resumed. A failed retry can have persisted only some resets before it threw. Reapplying the reset stage operates only on still-retryable failed rows and does not touch applied rows. Keep the existing public reset methods' Needs-attention state guard; make the exact-session opt-in private to the retry execution path, and verify the binding before entering it. Add real tests for cancelled-with-failed-only and an interruption mid-reset; one click must retry the listed failures, not merely reclassify the receipt.

- [ ] Run `notes_pytest Tests/Notes/test_note_import_executor.py Tests/Notes/test_note_import_receipts.py Tests/Notes/test_note_import_execution_models.py Tests/Backup_Recovery/test_note_import_receipts_roundtrip.py`. Require the native private-receipt test and existing interruption/replacement tests to pass without an exclusion. Commit `fix(notes): verify import receipts and require existing retry authority`.

## 5. Retain exact authority through interruption and repeated cancellation

**Files:** `tldw_chatbook/Library/library_note_import_state.py`, `tldw_chatbook/UI/Library_Modules/library_note_import_controller.py`, new `tldw_chatbook/UI/Library_Modules/library_note_import_recovery.py`; tests in `Tests/Library/test_library_note_import_state.py` and `Tests/UI/Library_Modules/test_library_note_import_controller.py`.

- [ ] Add a table-driven controller test for every spec row, plus distinct cases for executor-factory refusal, worker failure before admission, a read failure followed by verified absent, a known admitted session now missing, and both pre/post-retry read races. Assert task/plan object identity and actual retry/approval call counts. For **Retry recovery**, assert the first click only reads; if readback is pending/running, the next explicit resume reuses the same plan and requires a session. Assert **Finish recovery** with running-but-all-settled. Assert terminal readback transitions immediately and the retry action is available only when valid.

  ```python
  approved = controller.snapshot.approved_plan
  assert approved is initial_approval
  assert controller.snapshot.phase is NoteImportPhase.INTERRUPTED
  assert controller.snapshot.receipt is None
  assert controller.presentation_snapshot.retry_label == "Retry recovery"
  for reset in (
      controller.begin_selection,
      controller.clear_selection,
      lambda: controller.accept_selected_path(other_path, is_folder=False, replace=True),
      lambda: controller.accept_selected_path(other_path, is_folder=False),
      lambda: controller.set_destination("Other"),
      lambda: controller.set_obsidian_mode(False),
      controller.revisit_receipt,
  ):
      before = controller.snapshot
      with pytest.raises(ValueError, match="Resolve the current import"):
          reset()
      assert controller.snapshot is before
  ```

  Gate worker return and readback with bounded thread/async events. Prove the loop accepts another command while readback is held; trigger worker error after a real folder/membership or note effect has committed, assert one row per effect after replay. Inject a late attempt-1 progress/settle after attempt 2 begins. Cancel two waiting callers, then prove the owned operation still joins and the old attempt cannot publish. Use artificial sentinel strings in exceptions, plan content and receipt materials; require their absence in log messages, diagnostic repr, recovery canvas data, and revisited receipt.

- [ ] Run `notes_pytest Tests/Library/test_library_note_import_state.py Tests/UI/Library_Modules/test_library_note_import_controller.py -k 'interrupt or missing_admission or stale_attempt or join_cancel'`. Expected RED: exceptions roll back the workflow to Review, and reset/admission currently have no recovery phase.

- [x] Add `NoteImportPhase.INTERRUPTED` and pure `interrupt_import(state, receipt)` transition: require a current exact approval, validate any supplied receipt has its ID and is PENDING/RUNNING, then `replace(state, phase=NoteImportPhase.INTERRUPTED, progress=None, receipt=receipt, cancel_requested=False)`. A nonterminal receipt is current, not `latest_receipt`; never let `revisit_latest_receipt` replace an unresolved run. `can_retry` requires `approved_plan.plan is plan` and accepts INTERRUPTED, or a matching terminal receipt with unfinished/retryable work. Settle direct terminal results and retain count-only recovery metadata (including after resumed execution and revisit); scope ordinary skipped-path details to ordinary results, and link/embed details to complete receipts. On a confirmed absent pre-admission outcome restore the prior Review with safe copy and offer **Review import** off-panel. On active or interrupted work all selection/destination/mode/check/revisit handlers enforce the same invariant before side effects.

  ```python
  def _require_no_unresolved_import(self) -> None:
      if self._closed or self._state.phase in {
          NoteImportPhase.IMPORTING, NoteImportPhase.INTERRUPTED,
      }:
          raise ValueError("Resolve the current import before changing the selection.")
  ```

- [ ] Keep one owned task per attempt. The recovery module owns a per-attempt object holding the exact approval, pinned local authorities, stop event, observed durable session identity, and inspect-only flag; the controller owns its current attempt/task. Initial worker calls the synchronous executor off-loop; before target access it records `on_admitted` in the attempt using a lock/event. Subsequent progress, including any already queued on the event loop, only publishes if the attempt object and exact approval still match. If the executor throws, read the exact ledger on the same pinned binding after worker return; invalid results enter INTERRUPTED without a receipt. Avoid rethrowing worker or observer exceptions into Textual. Catch cancellation separately and never treat process-control exceptions as review failures. The shutdown code can use this narrow join shape:

  ```python
  async def join_owned(task: asyncio.Task[None]) -> None:
      cancellation = None
      while not task.done():
          try:
              await asyncio.shield(task)
          except asyncio.CancelledError as exc:
              if task.cancelled():
                  raise
              cancellation = exc
      task.result()
      if cancellation is not None:
          raise cancellation
  ```

  A regular UI/test waiter uses `shield` only, never signals stop just because it vanished. Retain the native worker awaitable independently of any cancellable view task; no code path calls `cancel()` on the effect worker itself. `close_admission()` fences commands without discarding exact authority; `shutdown()` signals the current attempt's stop event, joins it and tracked finite check/recognition reads, then detaches publication and releases in-memory plans. Hold native Notes handles until their own operation returns; use `run_finite_local_worker` for stock local DB reads/execution and guarantee close of the exact per-attempt receipt store's worker handles, never shared Notes or sync handles. Only the outer app watchdog can force exit.

- [ ] Run `notes_pytest Tests/Library/test_library_note_import_state.py Tests/UI/Library_Modules/test_library_note_import_controller.py Tests/Notes/test_note_import_executor.py`. Require the whole transition table, exact-ID ledger/SQLite replay, callback fencing, and privacy/responsiveness cases to pass. Commit `fix(notes): retain exact approval across interrupted imports`.

## 6. Reattach real Library visits and drain at app shutdown

**Files:** new `tldw_chatbook/UI/Library_Modules/library_note_import_wiring.py`; `tldw_chatbook/app_service_wiring.py`, `tldw_chatbook/app_lifecycle.py`, `tldw_chatbook/UI/Screens/library_screen.py`, `tldw_chatbook/UI/Library_Modules/library_notes_controller.py`, `tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py`, `tldw_chatbook/Widgets/Library/library_note_import_canvas.py`, `tldw_chatbook/Widgets/Library/library_notes_canvas.py`, and the import controller. Tests: `Tests/UI/test_library_note_import_flow.py`, new `Tests/ProductionApp/test_note_import_runtime_lifecycle.py`, affected Library wiring/size tests.

- [ ] Replace the old screen-unmount source-order assertion with a mounted, private-profile test `test_import_authority_survives_fresh_library_visit`. Use the real app navigation to leave the Library while the real SQLite executor is held after a committed effect, and return to a different Screen instance. Release into recovery while off-screen. Assert a single owner, exact approval object, accurate **View import** / **Recover import** / **Last import**, safe focus on `#note-import-body`, no publication into the retired screen, and a fresh visible tree after settlement. Use a separate mounted case `test_app_shutdown_drains_import_before_sqlite_retirement`: block the real attempt worker, start normal app shutdown, await explicit stop-event evidence, assert SQLite-retirement spy has not fired, then release and assert the join precedes retirement. Cover an app never opening Library/import, and an app exiting from a detached Library visit.

  ```python
  assert second_screen is not first_screen
  assert second_screen._library_note_import_controller is owner
  assert owner.snapshot.approved_plan is approved
  assert not first_screen.is_attached
  assert old_view_events == []
  assert not owner.snapshot.cancel_requested
  ```

- [ ] Run `notes_pytest Tests/UI/test_library_note_import_flow.py Tests/ProductionApp/test_note_import_runtime_lifecycle.py -k 'fresh_library_visit or shutdown_drains_import or detached_picker or import_owner_absent'`. Expected RED: a new screen creates a fresh controller and old unmount cancels it.

- [x] Move the existing import-controller constructor arguments from `LibraryScreen.__init__` into `build_library_note_import_controller(app)` in the new wiring module. The factory binds providers to the app's `chachanotes_db`, `notes_scope_service.folder_repository`, and guarded `get_notes_sync_state_db_path`, and never captures a screen. Capture DB, repository, and receipt path when the selection is checked off-loop; revalidate their binding for mutation and on retry before opening SQLite. Move the existing exact-type/DB-identity guards with those providers and update test monkeypatches to target the new defining module. App getter:

  ```python
  def _get_library_note_import_controller(self):
      owner = vars(self).get("_library_note_import_controller")
      if owner is None:
          if getattr(self, "_exit", False) or getattr(self, "_shutting_down", False):
              raise RuntimeError("Notes import is closed.")
          from .UI.Library_Modules.library_note_import_wiring import build_library_note_import_controller

          owner = build_library_note_import_controller(self)
          self._library_note_import_controller = owner
      return owner
  ```

  This getter runs only on the app thread and performs no config/disk I/O; apply the existing local-import and app composition annotations. Existing test harnesses that construct `LibraryScreen` with a small fake get the factory-backed owner explicitly as part of fixture setup, never a second production fallback owner. Add no eager boot dependency or service bundle alias.

- [x] At `LibraryScreen.on_mount` obtain a single view token via `owner.attach_view(publish_snapshot, refresh_visible_notes)`; initialize from current projection. `owner.detach_view(token)` removes only the matching callbacks and invalidates that visit's read/picker completions. Call this at the start of `on_unmount`, before route invalidation or awaits. Use attached/current visit plus existing route guards before DOM work. Repaint the visible Notes list controls on import phase changes as well as the open import panel. Schedule refresh only into visible Database Notes; carry one refresh-needed revision until an attached Notes visit schedules a fresh read. Refresh after a verified terminal result or a joined interrupted attempt that may have applied work; issue at most one refresh per attempt, without inventing a count if the ledger could not be read. Guard the picker callback with visit token, exact selection revision, import route and phase; persist the last directory only after `accept_selected_path` succeeds. Gated reentry uses the existing Notes flush guard, but must not be hidden by the import's own write interlock. Split “can reopen unresolved import” from “currently mutating Notes”. Forward retry through the mutation guard and remove the old screen-owned executor waiter. Keep one app-owned task; a second button press returns no task.

  ```python
  if not self.is_attached or not owner.is_current_view(token):
      return
  if owner.snapshot.revision != picked_revision or self._notes_state.view != "import":
      return
  self._accept_library_note_import_path(selected_path, replace=replace)
  ```

  In the canvas, share the count-only receipt body for verified interrupted/terminal states, render the fixed warning label and glyph with `$ds-status-warning`, and yield retry only on `snapshot.retry_available`. Keep the existing retry ID and focusable body; use the correct label from state in all footer hints. Ensure a stale chooser click cannot bypass the import guard via `choose_relationship`. Attach checks and recognition to the original visit/selection; their threads can finish but must not update a newer owner.

- [x] At the beginning of `_shutdown_app_owned_lifecycles`, get the already-created slot without constructing an owner. Close admission and await its idempotent drain before standard Textual shutdown and `_retire_app_sqlite_handles`:

  ```python
  import_owner = vars(self).get("_library_note_import_controller")
  if import_owner is not None:
      import_owner.close_admission()
      await import_owner.shutdown()
  ```

  Use the same fence at approved quit/actual `ShutdownRequest` before the generic worker sweep, and the existing cancellation-safe app path for shared settlement. Declining quit must leave work intact. Drop obsolete wiring source sentinels only where the new owner tests replace them; reconcile moved/removed symbols through the production wiring inventory and record exact measured size-ratchet changes under the existing owner rule.

- [ ] Run `notes_pytest Tests/UI/test_library_note_import_flow.py Tests/ProductionApp/test_note_import_runtime_lifecycle.py Tests/ProductionApp/test_notes_sync_runtime_lifecycle.py Tests/Architecture/test_library_notes_wiring.py Tests/UI/test_design_token_governance.py`. The mounted tests must demonstrate a real new screen instance, current focus, stale callback exclusion, concurrent worker/UI progress, and shutdown order. Commit `fix(notes): keep approved imports alive across Library visits`.

## 7. Verify and document the shipped behavior

**Files:** `Docs/User_Guide/library/notes.md`, `Docs/Architecture/library-shell.md`, TASK-21533 record.

- [x] Replace the old review instructions for replacing note content with “**Update existing — folder only** adds the reviewed folder placement. Choose **Create new** to keep the file's changed content.” Document “**Recover import** reopens the unfinished approval while Chatbook remains open; **Retry recovery** checks its receipt without starting new work.” Describe the direct **View Notes** and **Last import** routes, cancelled/partial semantics, no restart recovery, and the app-owned lifecycle. Preserve separate lasting-sync directions and server/Files descriptions.
- [ ] Run the original UI/SQLite modules from tasks 1–6 plus `Tests/UI/test_file_open_select_folder.py`, `Tests/UI/test_library_modal_dismissal.py`, `Tests/UI/test_library_notes_w5_ideas.py`, `Tests/UI/test_library_notes_wave_import_ux.py`, `Tests/Architecture/test_application_services_bundle.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Architecture/test_library_modules_size_ratchet.py`, and `Tests/Architecture/test_screen_size_ratchet.py` through the guarded runner. Confirm changed-file importers selected by `scripts/ci/tier_policy.py` also run. With a throwaway local profile and fixture files, walk the real keyboard flow at 60 columns and wide layout, including navigating away, coming back, and retrying a fired interruption. Record native/integration evidence separately from stand-ins; don't claim Windows or server integration from macOS results.
- [ ] Run `git diff --check origin/dev...HEAD` plus scoped `python -m ruff check` and `python -m ruff format --check` on the changed Python paths per the repository baseline policy. Run `PYTHON="$(command -v python)" ./scripts/preflight.sh` with the repository's Canvas Mermaid build interpreter (3.12.11 at this base). Review for accidental migration/schema edits, stale API/copy, leaked path fragments, and writes from a denied approval. Verify the focused tests after any rebase. If the broader sweep is needed, ask the user first.
- [x] Add the actual results and any deviations (including ADR-059 link) as **Implementation Notes** via `backlog task edit 21533 --notes`; check the acceptance criteria and mark Done only when the repository Definition of Done is met. Commit the docs and task notes. No push, PR, or merge is implied by this plan.

## Execution record — 2026-12-11

- Implemented the ADR-059 amendment without adding a schema migration. The
  folder-only approval preserves earlier content-matching evidence. The lazy
  app-owned controller retains exact authority across visits and gates retry
  on a read-back of the same durable session. These approvals cannot resume
  after process restart.
- An independent review found an already-applied membership that recovery
  needed to recognize, and a queued Retry recovery press that could otherwise
  take on the authority of a newly rendered button. Both have regression tests.
- The rebased branch passed 766 executor, receipt, execution model, and planner
  tests; 207 focused import UI/state and app lifecycle tests; 334
  architecture/design-token checks; 220 picker/modal checks; and five relevant
  Notes sync-journey cases. All 39 canvas tests passed after the final wording
  change. Preflight, the pinned Ruff baseline gate, and the scoped format and
  diff checks passed. Native backup/restore confirmed that notes and placements
  restore while the local approval ledger is neither archived nor restored.
  The retired Settings sentinel now checks the surviving backup boundary.
- Mounted production tests covered a fresh Library visit after a real SQLite
  commit, a retired picker callback, and import drain before database teardown.
  Keyboard coverage used Textual Pilot at 60 and 120 columns. It was not a
  manual terminal smoke run or a Windows or server integration test.
- The work is grouped into a local implementation commit and verification
  closeout rather than the planned per-milestone commits. TASK-21533 remains
  In Progress: broader adjacent Notes probes still fail before reaching the
  intended behavior because of older profile fixtures, and a full suite and
  hosted CI were not run. No branch was pushed and no PR was opened or merged.

### Follow-up verification plan

1. Compare the remaining Notes preview and lasting-sync lifecycle failures
   against a clean `origin/dev` export. Restore the admitted test profile at
   the affected nodes without weakening storage admission or sharing their
   mutable SQLite fixtures.
2. Preserve dev's TASK-34000.30 destination reveal for an ordinary completed
   import with a note it created. Keep filed-only, recovery, and partial
   receipts on the normal Notes list; do not use their private identities
   for navigation. Verify both lanes and fence a stale receipt action.
3. Rerun the adjacent suites, import/storage/lifecycle checks and preflight
   on the rebased tree. Record any pre-existing failures or separate backlog
   scope without claiming a full sweep.

ADR required: no new ADR. The follow-up preserves the existing destination
reveal and implements the recovery privacy/lifetime boundary from [ADR-059](../../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery).

### Follow-up results

- A clean export of `dev` reproduced the 22 original lifecycle and preview
  failures. Once the tests used admitted config, lifecycle fixtures needed the
  current boot evidence and had to wait for Library's own asynchronous
  refreshes. The callout's heading was already correct; the frame-based
  assertion had included the pane border. All 67 tests in the three affected
  files passed after those repairs; the same run passed four production import
  lifecycle cases as well.
- The rebased receipt preserves the original destination reveal only for an
  ordinary completed creation. Generic returns and stale-press refusal ran
  through a mounted screen; the actual ten-note import exercised the destination
  reveal. In the production keyboard cases, Ctrl+4 leaves Library after a real
  write and Ctrl+3 returns to a new Library instance. At 60 and 120 columns, the
  keyboard reopened and retried the exact interrupted approval without
  duplicating its note. These were guarded Textual Pilot runs, not manual PTY
  runs. The 767 import planner/storage tests, native backup roundtrip,
  architecture checks, Ruff ratchet and derived-artifact preflight passed.
- The full `test_library_notes_files_sync_journey.py` file was also run on both
  trees: 11 passed / 33 failed here, versus 7 passed / 37 failed on `dev`. The
  four improved nodes cover Import once. The remaining failed node IDs and
  assertion/refusal reasons match the clean comparison. The whole-file repair
  belongs to [TASK-34000.30.15](../../../backlog/tasks/task-34000.30.15%20-%20test_library_notes_files_sync_journey.py-has-37-CI-shaped-reds-behind-RecoveryRequired.md).
  No repository-wide or hosted suite ran; no PR was opened or merged.

### Pull request preparation

Rebased onto `a97a8d5a5b`. The light lane would run the whole legacy
sync-journey file if changed. Run the two import journeys (four cases) in the
focused import-flow suite as well, with their private-profile setup and real
SQLite write and receipt assertions. The legacy file stays identical to `dev`
pending its separately tracked cleanup. The unchanged CI selector chooses the
focused file and canvas tests without pulling in that legacy file.
