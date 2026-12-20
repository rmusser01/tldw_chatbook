---
id: TASK-45743
title: Fix reconstruct_request inode-drift refusal after atomic-save UPDATE_NOTE
status: To Do
assignee: []
created_date: '2026-12-14T19:25:00Z'
labels:
  - bug
  - notes
  - sync
  - recovery
dependencies: []
references:
  - tldw_chatbook/Notes/notes_sync_executor.py
  - Tests/Property/test_notes_sync_protocol_stateful.py
  - backlog/tasks/task-45710 - Add-stateful-model-checking-for-workflow,-sync,-and-backup-protocols.md
  - Docs/Architecture/protocol-invariants.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Discovered by the `TASK-45710` stateful Hypothesis model checker (`Tests/Property/test_notes_sync_protocol_stateful.py`, `seed=303`): `NotesSyncExecutor.reconstruct_request()` at `tldw_chatbook/Notes/notes_sync_executor.py:1524-1531` (`stable_identity_digest` check) refuses to reconstruct a durable `NEEDS_ATTENTION` `UPDATE_NOTE` operation after process restart when the file was replaced in-place with a new inode (e.g., an atomic-save editor or prior partial `UPDATE_FILE` replacement) before `execute()` was admitted.

Minimal counterexample:
1. Active binding `binding-1` at `content="alpha"`, `inode=11` (`stable_identity_digest = sha256("7\011")`).
2. File on disk is replaced at the same path `note.md` with `inode=12` and `content="beta"`; note stays `"alpha"`.
3. `NotesSyncExecutor.execute(UPDATE_NOTE)` admits the operation (`_validate_initial` checks `_note_matches_baseline`, not `stable_identity_digest`), records old `binding.stable_identity_digest` (`inode=11`) in recovery metadata, then fails mid-apply with `NotesSyncAuthorityError` -> durable `NEEDS_ATTENTION` in `NotesDeviceStateStore`.
4. Neither note, file, nor binding changes afterward.
5. In-process `executor.resume(original_req)` succeeds (`COMPLETED`, updating `binding.stable_identity_digest` to `inode=12`), whereas post-restart `executor.reconstruct_request(operation_id)` raises `RuntimeError("recovery_authority_changed")` because line 1524 (`stable_identity_digest` check) compares `self.stable_identity_digest(current_file)` (`inode=12`) against `reviewed_binding["stable_identity_digest"]` (`inode=11`).

This is the exact twin of `TASK-34000.49` (which fixed the analogous `note_version` check right above line 1524). Reconcile the admission vs reconstruction file-identity check cleanly without weakening custody checks in `test_notes_sync_source_moved_settle.py` or `test_notes_sync_conflict_executor.py`, and remove the `TASK-45743` gate in `Tests/Property/test_notes_sync_protocol_stateful.py`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After an admitted `UPDATE_NOTE` on an in-place atomic-replaced file (new inode, same path) fails mid-apply, `NotesSyncExecutor.reconstruct_request(operation_id)` followed by `executor.resume(...)` succeeds across store reopen without `recovery_authority_changed`, while still rejecting genuine post-admission path/file tampering.
- [ ] #2 Existing `Tests/Notes/test_notes_sync_executor.py`, `test_notes_sync_conflict_executor.py`, and `test_notes_sync_source_moved_settle.py` custody tests remain green, plus a targeted regression test pins the atomic-save `UPDATE_NOTE` reconstruction counterexample.
- [ ] #3 The temporary `TASK-45743` gate in `Tests/Property/test_notes_sync_protocol_stateful.py` is removed and the stateful model checker passes under `TLDW_HYPOTHESIS_PROFILE=ci`.
<!-- AC:END -->
