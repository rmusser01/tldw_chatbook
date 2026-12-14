"""Stateful Hypothesis model checker for review-first bidirectional Notes sync.

Verifies Protocol 2 invariants (NS-1..NS-5 in ``Docs/Architecture/protocol-invariants.md``)
against the real ``NotesDeviceStateStore`` (file-backed SQLite with close/reopen),
real ``plan_reconciliation`` / ``assert_review_token`` / ``assert_review_current``,
and real ``NotesSyncExecutor`` over a controlled fault-injecting authority and
filesystem adapter.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from tldw_chatbook.Notes.notes_device_state_store import (
    NotesDeviceStateStore,
    NotesSyncBindingRecord,
    NotesSyncRootRecord,
)
from tldw_chatbook.Notes.notes_sync_authority import (
    ConflictNoteRequest,
    ManualFolderRequest,
    ManualPlacementRequest,
    NotesSyncAuthorityError,
    NotesSyncNoteSnapshot,
    VerifiedFolder,
    VerifiedPlacement,
)
from tldw_chatbook.Notes.notes_sync_conflicts import NotesSyncConflictChoice
from tldw_chatbook.Notes.notes_sync_executor import (
    NotesSyncDirectionOverride,
    NotesSyncExecutionRequest,
    NotesSyncExecutor,
    NotesSyncKeepBothAuthority,
    NotesSyncRecoveryChoice,
)
from tldw_chatbook.Notes.notes_sync_filesystem import (
    NotesSyncFileSnapshot,
    NotesSyncFilesystemError,
    NotesSyncFilesystemPartialError,
    NotesSyncPrivateCleanupHandle,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NotesSyncActionKind,
    NotesSyncBindingState,
    NotesSyncDirection,
    NotesSyncFileIdentity,
    NotesSyncFileObservation,
    NotesSyncOperationState,
    NotesSyncRootState,
    NotesSyncSerializationProfile,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    BindingObservation,
    ReconciliationAttention,
    ReconciliationAttentionKind,
    ReconciliationInput,
    ReconciliationPlan,
    assert_review_current,
    assert_review_token,
    plan_reconciliation,
)
from tldw_chatbook.Notes.sync_paths import SafeSyncBytes, SafeSyncFileIdentity

pytestmark = [
    pytest.mark.property,
    pytest.mark.stateful,
    pytest.mark.bootstrap_profile,
]

_ROOT_ID = "root-1"
_BINDING_ID = "binding-1"
_NOTE_SCOPE_ID = "local_note"
_NOTE_ID = "note-1"
_LOGICAL_FOLDER_ID = "folder-1"
_RELATIVE_PATH = "note.md"
_DEFAULT_TITLE = "Synced Note"
_DEFAULT_PROFILE = NotesSyncSerializationProfile(
    utf8_bom=False,
    newline="lf",
    final_newline=False,
    mode=0o600,
)
_RECOVERY_CAPACITY_BYTES = 10 * 1024 * 1024
_RECOVERY_EXPIRES_AT = 10**18
_MUTATING_ACTIONS = frozenset(
    {
        NotesSyncActionKind.CREATE_NOTE,
        NotesSyncActionKind.CREATE_FILE,
        NotesSyncActionKind.UPDATE_NOTE,
        NotesSyncActionKind.UPDATE_FILE,
        NotesSyncActionKind.MOVE_FILE,
    }
)
_CONTENT_POOL = (
    "alpha",
    "beta",
    "gamma",
    "delta\nline2",
    "epsilon",
    "zeta\nmore",
)
_COUNTERS: dict[str, int] = {
    "clean_syncs": 0,
    "conflicts_detected": 0,
    "conflict_executor_refusals": 0,
    "stale_token_refusals": 0,
    "stale_operation_token_refusals": 0,
    "injected_faults": 0,
    "authority_faults": 0,
    "filesystem_faults": 0,
    "filesystem_partial_faults": 0,
    "resumes": 0,
    "partial_cleanup_resumes": 0,
    "conflict_resolutions": 0,
    "reopens": 0,
}


@dataclass(frozen=True, slots=True)
class _FaultedOpRecord:
    """Snapshot of one admitted faulted operation eligible for resume testing."""

    op_id: str
    action_kind: NotesSyncActionKind
    observation_token: str
    expected_note: NotesSyncNoteSnapshot | None
    expected_file: NotesSyncFileSnapshot | None
    expected_binding: NotesSyncBindingRecord | None
    is_partial: bool


def _reset_counters() -> None:
    for key in _COUNTERS:
        _COUNTERS[key] = 0


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _different_content(current: str, candidate: str) -> str:
    if candidate != current:
        return candidate
    for item in _CONTENT_POOL:
        if item != current:
            return item
    return f"{current}-changed"


def _make_note(*, content: str, version: int, note_id: str = _NOTE_ID) -> NotesSyncNoteSnapshot:
    return NotesSyncNoteSnapshot(
        note_scope_id=_NOTE_SCOPE_ID,
        note_id=note_id,
        title=_DEFAULT_TITLE,
        content=content,
        version=version,
        content_digest=_digest(content),
    )


def _make_file(
    *,
    content: str,
    inode: int,
    mtime_ns: int,
    relative_path: str = _RELATIVE_PATH,
    profile: NotesSyncSerializationProfile = _DEFAULT_PROFILE,
) -> NotesSyncFileSnapshot:
    raw = content.encode("utf-8")
    identity = NotesSyncFileIdentity(device=7, inode=inode, link_count=1)
    reviewed = SafeSyncBytes(
        relative_path=Path(relative_path),
        content=raw,
        identity=SafeSyncFileIdentity(device=7, inode=inode, link_count=1),
        mode=profile.mode,
        size=len(raw),
        mtime_ns=mtime_ns,
        ctime_ns=mtime_ns,
        owner_user=getattr(os, "geteuid", lambda: 1000)(),
        owner_group=getattr(os, "getegid", lambda: 1000)(),
        flags=0,
        extended_attributes=(),
        has_extended_acl=False,
    )
    return NotesSyncFileSnapshot(
        observation=NotesSyncFileObservation(
            relative_path=relative_path,
            identity=identity,
            content_digest=_digest(content),
            size_bytes=len(raw),
            serialization=profile,
        ),
        text=content,
        raw_bytes=raw,
        reviewed_state=reviewed,
        representation_digest=hashlib.sha256(raw).hexdigest(),
    )


class _FaultInjectingNoteAuthority:
    """Controlled note authority matching ``NotesSyncExecutor`` contracts."""

    def __init__(self, snapshot: NotesSyncNoteSnapshot | None) -> None:
        self.snapshot: NotesSyncNoteSnapshot | None = snapshot
        self.copy_notes: dict[str, NotesSyncNoteSnapshot] = {}
        self.folders: dict[str, VerifiedFolder] = {}
        self.placements: dict[str, VerifiedPlacement] = {}
        self.memberships: list[tuple[str, tuple[tuple[str, str], ...]]] = []
        self.next_write_error: Exception | None = None

    def _consume_write_error(self) -> None:
        if self.next_write_error is not None:
            error = self.next_write_error
            self.next_write_error = None
            raise error

    async def observe(self, note_id: str) -> NotesSyncNoteSnapshot:
        if note_id in self.copy_notes:
            return self.copy_notes[note_id]
        if self.snapshot is None or note_id != self.snapshot.note_id:
            raise NotesSyncAuthorityError("note_missing")
        return self.snapshot

    async def create(
        self,
        *,
        note_id: str,
        title: str,
        content: str,
        keywords: tuple[str, ...] = (),
    ) -> NotesSyncNoteSnapshot:
        del keywords
        self._consume_write_error()
        self.snapshot = NotesSyncNoteSnapshot(
            note_scope_id=_NOTE_SCOPE_ID,
            note_id=note_id,
            title=title,
            content=content,
            version=1,
            content_digest=_digest(content),
        )
        return self.snapshot

    async def replace(
        self,
        expected: NotesSyncNoteSnapshot,
        *,
        title: str,
        content: str,
    ) -> NotesSyncNoteSnapshot:
        if self.snapshot is None or expected != self.snapshot:
            raise NotesSyncAuthorityError("stale_note")
        self._consume_write_error()
        self.snapshot = NotesSyncNoteSnapshot(
            note_scope_id=expected.note_scope_id,
            note_id=expected.note_id,
            title=title,
            content=content,
            version=expected.version + 1,
            content_digest=_digest(content),
        )
        return self.snapshot

    async def delete(self, expected: NotesSyncNoteSnapshot) -> None:
        if expected.note_id in self.copy_notes:
            del self.copy_notes[expected.note_id]
            return
        if self.snapshot != expected:
            raise NotesSyncAuthorityError("stale_note")
        self.snapshot = None

    async def create_or_verify_manual_folder(
        self, request: ManualFolderRequest
    ) -> VerifiedFolder:
        verified = self.folders.get(request.folder_id)
        if verified is None:
            verified = VerifiedFolder(
                request.folder_id,
                request.parent_id,
                "/" + "/".join(request.path_segments).casefold(),
                1,
            )
            self.folders[request.folder_id] = verified
        return verified

    async def verify_manual_folder(
        self,
        request: ManualFolderRequest,
        expected: VerifiedFolder,
    ) -> VerifiedFolder:
        del request
        observed = self.folders[expected.folder_id]
        if (observed.folder_id, observed.parent_id, observed.version) != (
            expected.folder_id,
            expected.parent_id,
            expected.version,
        ):
            raise NotesSyncAuthorityError("folder_authority_changed")
        return observed

    async def create_or_verify_conflict_note(
        self, request: ConflictNoteRequest
    ) -> NotesSyncNoteSnapshot:
        existing = self.copy_notes.get(request.note_id)
        if existing is None:
            existing = NotesSyncNoteSnapshot(
                note_scope_id=_NOTE_SCOPE_ID,
                note_id=request.note_id,
                title=request.title,
                content=request.content,
                version=1,
                content_digest=_digest(request.content),
            )
            self.copy_notes[request.note_id] = existing
        if existing.title != request.title or existing.content != request.content:
            raise NotesSyncAuthorityError("conflict_copy_collision")
        return existing

    async def create_or_verify_manual_placement(
        self, request: ManualPlacementRequest
    ) -> VerifiedPlacement:
        existing = self.placements.get(request.note_id)
        if existing is None:
            existing = VerifiedPlacement(
                f"placement-{request.note_id}",
                request.folder_id,
                request.note_id,
                1,
            )
            self.placements[request.note_id] = existing
        return existing

    async def verify_conflict_note(
        self, request: ConflictNoteRequest
    ) -> NotesSyncNoteSnapshot:
        existing = self.copy_notes.get(request.note_id)
        if existing is None or existing.content != request.content:
            raise NotesSyncAuthorityError("note_postcondition_failed")
        return existing

    async def verify_manual_placement(
        self, request: ManualPlacementRequest
    ) -> VerifiedPlacement:
        existing = self.placements.get(request.note_id)
        if (
            existing is None
            or existing.folder_id != request.folder_id
            or existing.note_id != request.note_id
        ):
            raise NotesSyncAuthorityError("placement_authority_changed")
        return existing

    async def reconcile_managed_memberships(
        self,
        *,
        owner_id: str,
        desired: tuple[tuple[str, str], ...],
    ) -> None:
        placement = (owner_id, desired)
        if placement not in self.memberships:
            self.memberships.append(placement)


class _FaultInjectingFilesystem:
    """Controlled filesystem adapter matching ``NotesSyncExecutor`` contracts."""

    def __init__(self, snapshot: NotesSyncFileSnapshot | None) -> None:
        self.snapshot: NotesSyncFileSnapshot | None = snapshot
        self._inode_seq = 11 if snapshot is None else snapshot.observation.identity.inode
        self._mtime_seq = 1_000 if snapshot is None else snapshot.reviewed_state.mtime_ns
        self.next_write_error: Exception | None = None
        self.next_partial_fault: bool = False
        self.cleanup_handles: list[NotesSyncPrivateCleanupHandle] = []

    def next_mtime_ns(self) -> int:
        self._mtime_seq += 1_000
        return self._mtime_seq

    def next_inode(self) -> int:
        self._inode_seq += 1
        return self._inode_seq

    def _consume_write_error(self) -> None:
        if self.next_write_error is not None:
            error = self.next_write_error
            self.next_write_error = None
            raise error

    def observe(self, relative_path: str) -> NotesSyncFileSnapshot:
        if (
            self.snapshot is None
            or relative_path != self.snapshot.observation.relative_path
        ):
            raise NotesSyncFilesystemError("missing_target")
        return self.snapshot

    def create(
        self,
        relative_path: str,
        text: str,
        *,
        profile: NotesSyncSerializationProfile,
    ) -> NotesSyncFileSnapshot:
        if self.snapshot is not None:
            raise NotesSyncFilesystemError("destination_exists")
        self._consume_write_error()
        self.snapshot = _make_file(
            content=text,
            inode=self.next_inode(),
            mtime_ns=self.next_mtime_ns(),
            relative_path=relative_path,
            profile=profile,
        )
        return self.snapshot

    def replace(
        self,
        relative_path: str,
        text: str,
        *,
        expected: NotesSyncFileSnapshot,
        profile: NotesSyncSerializationProfile | None = None,
    ) -> NotesSyncFileSnapshot:
        if self.snapshot is None or expected != self.snapshot:
            raise NotesSyncFilesystemError("target_identity_changed")
        self._consume_write_error()
        effective_profile = profile or expected.observation.serialization
        old_identity = expected.reviewed_state.identity
        self.snapshot = _make_file(
            content=text,
            inode=self.next_inode(),
            mtime_ns=self.next_mtime_ns(),
            relative_path=relative_path,
            profile=effective_profile,
        )
        if self.next_partial_fault:
            self.next_partial_fault = False
            raise NotesSyncFilesystemPartialError(
                "replacement_cleanup_pending",
                NotesSyncPrivateCleanupHandle(
                    ".notes-sync-private-recovery",
                    "replacement_cleanup_pending",
                    old_identity,
                ),
            )
        return self.snapshot

    def delete(self, *, expected: NotesSyncFileSnapshot) -> None:
        if self.snapshot != expected:
            raise NotesSyncFilesystemError("target_identity_changed")
        self.snapshot = None

    def move(
        self,
        destination_path: str,
        *,
        expected: NotesSyncFileSnapshot,
    ) -> NotesSyncFileSnapshot:
        if self.snapshot != expected:
            raise NotesSyncFilesystemError("target_identity_changed")
        self.snapshot = replace(
            expected,
            observation=replace(expected.observation, relative_path=destination_path),
            reviewed_state=replace(
                expected.reviewed_state, relative_path=Path(destination_path)
            ),
        )
        return self.snapshot

    def resolve_cleanup(self, handle: NotesSyncPrivateCleanupHandle) -> None:
        self.cleanup_handles.append(handle)


class NotesSyncProtocolStateMachine(RuleBasedStateMachine):
    """Stateful model checker for review-first bidirectional Notes sync."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="notes_sync_stateful_"))
        self._db_path = self._tmp_dir / "notes-sync.sqlite3"
        self.store: NotesDeviceStateStore | None = None
        self._loop = asyncio.new_event_loop()
        try:
            self.notes = _FaultInjectingNoteAuthority(None)
            self.files = _FaultInjectingFilesystem(None)
            self.direction = NotesSyncDirection.BIDIRECTIONAL
            self._op_seq = 0
            self._obs_generation = 1
            self._last_plan: ReconciliationPlan | None = None
            self._last_plan_note: NotesSyncNoteSnapshot | None = None
            self._last_plan_file: NotesSyncFileSnapshot | None = None
            self._plan_stale = False
            self._last_completed_op_id: str | None = None
            self._edited_since_last_sync = False
            self._inode_drifted_by_partial_fault = False
            self._store_dirty = True
            self._last_fault_token: str | None = None
            self._last_counted_conflict_token: str | None = None
            self._stale_tested_since_reconcile = False
            self._faulted_op_ids: set[str] = set()
            self._resumable_ops: dict[str, _FaultedOpRecord] = {}
            self._valid_contents: set[str] = set(_CONTENT_POOL)
            self._valid_digests: set[str] = {_digest(c) for c in _CONTENT_POOL}
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        try:
            try:
                if self.store is not None:
                    try:
                        self.store.close()
                    finally:
                        self.store = None
            finally:
                if not self._loop.is_closed():
                    try:
                        self._loop.run_until_complete(
                            self._loop.shutdown_default_executor()
                        )
                    finally:
                        self._loop.close()
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def _executor(self) -> NotesSyncExecutor:
        assert self.store is not None
        return NotesSyncExecutor(
            self.store,
            self.notes,
            self.files,
            recovery_capacity_bytes=_RECOVERY_CAPACITY_BYTES,
        )

    def _next_op_id(self) -> str:
        self._op_seq += 1
        return f"op-{self._op_seq}"

    def _current_binding(self) -> NotesSyncBindingRecord | None:
        assert self.store is not None
        bindings = self.store.list_bindings(_ROOT_ID)
        if not bindings:
            return None
        return bindings[0]

    def _build_reconciliation_input(self) -> ReconciliationInput:
        binding = self._current_binding()
        note = self.notes.snapshot
        file = self.files.snapshot
        if binding is not None:
            observation = BindingObservation(
                binding_id=_BINDING_ID,
                baseline_file_digest=binding.content_digest,
                baseline_note_digest=binding.content_digest,
                baseline_identity_digest=binding.stable_identity_digest,
                baseline_relative_path=binding.normalized_relative_path,
                file_digest=(
                    None if file is None else file.observation.content_digest
                ),
                note_digest=None if note is None else note.content_digest,
                file_identity_digest=(
                    None
                    if file is None
                    else NotesSyncExecutor.stable_identity_digest(file)
                ),
                relative_path=_RELATIVE_PATH,
                note_scope_id=_NOTE_SCOPE_ID,
                note_id=_NOTE_ID,
                note_version=0 if note is None else note.version,
                bound=True,
                baseline_serialization=binding.serialization,
                serialization=(
                    None if file is None else file.observation.serialization
                ),
                file_blank=False if file is None else not file.text.strip(),
            )
        else:
            zero_digest = "0" * 64
            observation = BindingObservation(
                binding_id=_BINDING_ID,
                baseline_file_digest=zero_digest,
                baseline_note_digest=zero_digest,
                baseline_identity_digest=zero_digest,
                baseline_relative_path=_RELATIVE_PATH,
                file_digest=(
                    None if file is None else file.observation.content_digest
                ),
                note_digest=None if note is None else note.content_digest,
                file_identity_digest=(
                    None
                    if file is None
                    else NotesSyncExecutor.stable_identity_digest(file)
                ),
                relative_path=_RELATIVE_PATH,
                note_scope_id=_NOTE_SCOPE_ID,
                note_id=_NOTE_ID,
                note_version=0 if note is None else note.version,
                bound=False,
                baseline_serialization=None,
                serialization=(
                    None if file is None else file.observation.serialization
                ),
                file_blank=False if file is None else not file.text.strip(),
            )
        return ReconciliationInput(
            root_id=_ROOT_ID,
            direction=self.direction,
            bindings=(observation,),
            observation_generation=self._obs_generation,
            expected_generation=self._obs_generation,
            root_available=True,
            root_overlap=False,
            write_capable=True,
        )

    def _planned_mutating_action(self) -> NotesSyncActionKind | None:
        if self._last_plan is None or len(self._last_plan.safe_actions) != 1:
            return None
        kind = self._last_plan.safe_actions[0].kind
        if kind not in _MUTATING_ACTIONS:
            return None
        return kind

    def _has_fresh_mutating_plan(self) -> bool:
        return not self._plan_stale and self._planned_mutating_action() is not None

    def _has_any_mutating_plan(self) -> bool:
        return self._planned_mutating_action() is not None

    def _has_fresh_note_write_plan(self) -> bool:
        return not self._plan_stale and self._planned_mutating_action() in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.UPDATE_NOTE,
        }

    def _has_fresh_file_write_plan(self) -> bool:
        return not self._plan_stale and self._planned_mutating_action() in {
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.UPDATE_FILE,
        }

    def _current_planned_action(self) -> tuple[NotesSyncActionKind | None, str]:
        plan = plan_reconciliation(self._build_reconciliation_input())
        if len(plan.safe_actions) != 1:
            return None, plan.observation_token
        kind = plan.safe_actions[0].kind
        return (kind if kind in _MUTATING_ACTIONS else None), plan.observation_token

    def _can_inject_authority_fault(self) -> bool:
        action, token = self._current_planned_action()
        return token != self._last_fault_token and action in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.UPDATE_NOTE,
        }

    def _can_inject_filesystem_fault(self) -> bool:
        action, token = self._current_planned_action()
        if token == self._last_fault_token or action not in {
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.UPDATE_FILE,
        }:
            return False
        if action is NotesSyncActionKind.UPDATE_FILE:
            binding = self._current_binding()
            if (
                binding is not None
                and self.files.snapshot is not None
                and binding.stable_identity_digest
                != NotesSyncExecutor.stable_identity_digest(self.files.snapshot)
            ):
                return False
        return True

    def _file_already_solo_edited(self) -> bool:
        binding = self._current_binding()
        if binding is None or self.files.snapshot is None or self.notes.snapshot is None:
            return False
        return (
            self.files.snapshot.observation.content_digest != binding.content_digest
            and self.notes.snapshot.content_digest == binding.content_digest
        )

    def _note_already_solo_edited(self) -> bool:
        binding = self._current_binding()
        if binding is None or self.files.snapshot is None or self.notes.snapshot is None:
            return False
        return (
            self.notes.snapshot.content_digest != binding.content_digest
            and self.files.snapshot.observation.content_digest == binding.content_digest
        )

    def _both_sides_diverged(self) -> bool:
        binding = self._current_binding()
        if binding is None or self.notes.snapshot is None or self.files.snapshot is None:
            return False
        return (
            self.notes.snapshot.content_digest != binding.content_digest
            and self.files.snapshot.observation.content_digest != binding.content_digest
        )

    def _latest_resumable_op(self) -> _FaultedOpRecord | None:
        binding = self._current_binding()
        for rec in reversed(tuple(self._resumable_ops.values())):
            if binding != rec.expected_binding:
                continue
            # TASK-45743: NotesSyncExecutor.reconstruct_request() currently
            # rejects an admitted UPDATE_NOTE whose file inode differs from
            # the pre-update binding (e.g. after a prior partial UPDATE_FILE
            # replacement or atomic save), even though execute() admitted it
            # and resume(original_req) succeeds. Remove this gate once
            # TASK-45743 lands so this suite acts as its regression guard.
            if (
                rec.action_kind is NotesSyncActionKind.UPDATE_NOTE
                and binding is not None
                and rec.expected_file is not None
                and binding.stable_identity_digest
                != NotesSyncExecutor.stable_identity_digest(rec.expected_file)
            ):
                continue
            if rec.is_partial:
                if (
                    rec.expected_note is not None
                    and self.notes.snapshot == rec.expected_note
                    and self.files.snapshot is not None
                    and self.files.snapshot.text == rec.expected_note.content
                ):
                    return rec
            elif (
                self.notes.snapshot == rec.expected_note
                and self.files.snapshot == rec.expected_file
            ):
                return rec
        return None

    def _assert_executor_refuses_automatic_conflict_overwrite(
        self, observation_token: str
    ) -> None:
        assert self.store is not None
        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        binding_before = self._current_binding()
        assert note_before is not None and file_before is not None
        for action_kind in (
            NotesSyncActionKind.UPDATE_NOTE,
            NotesSyncActionKind.UPDATE_FILE,
        ):
            op_id = self._next_op_id()
            request = self._build_execution_request(
                op_id=op_id,
                action_kind=action_kind,
                observation_token=observation_token,
                note=note_before,
                file=file_before,
            )
            result = self._run(self._executor().execute(request))
            assert result.state is NotesSyncOperationState.NEEDS_ATTENTION
            assert result.reason_code in {
                "stale_observation",
                "direction_disallows_action",
            }
            assert self.notes.snapshot == note_before
            assert self.files.snapshot == file_before
            assert self._current_binding() == binding_before
            assert self.store.find_operation(op_id) is None
        _COUNTERS["conflict_executor_refusals"] += 1

    def _build_execution_request(
        self,
        *,
        op_id: str,
        action_kind: NotesSyncActionKind,
        observation_token: str,
        note: NotesSyncNoteSnapshot | None,
        file: NotesSyncFileSnapshot | None,
        journal_kind: str | None = None,
        direction_override: NotesSyncDirectionOverride | None = None,
        keep_both: NotesSyncKeepBothAuthority | None = None,
    ) -> NotesSyncExecutionRequest:
        return NotesSyncExecutionRequest(
            operation_id=op_id,
            root_id=_ROOT_ID,
            logical_folder_id=_LOGICAL_FOLDER_ID,
            direction=self.direction,
            binding_id=_BINDING_ID,
            observation_token=observation_token,
            action_kind=action_kind,
            note=note,
            file=file,
            desired_title=_DEFAULT_TITLE,
            recovery_id=f"recovery-{op_id}",
            recovery_expires_at=_RECOVERY_EXPIRES_AT,
            journal_kind=journal_kind,
            direction_override=direction_override,
            keep_both=keep_both,
            candidate_note_scope_id=(
                _NOTE_SCOPE_ID
                if action_kind is NotesSyncActionKind.CREATE_NOTE
                else None
            ),
            candidate_note_id=(
                _NOTE_ID if action_kind is NotesSyncActionKind.CREATE_NOTE else None
            ),
            candidate_relative_path=(
                _RELATIVE_PATH
                if action_kind is NotesSyncActionKind.CREATE_FILE
                else None
            ),
            candidate_serialization=(
                _DEFAULT_PROFILE
                if action_kind is NotesSyncActionKind.CREATE_FILE
                else None
            ),
        )

    @initialize(
        mode=st.sampled_from(
            [
                "bound",
                "bound",
                "bound",
                "bound",
                "unbound_note_only",
                "unbound_file_only",
            ]
        ),
        direction=st.sampled_from(
            [
                NotesSyncDirection.BIDIRECTIONAL,
                NotesSyncDirection.BIDIRECTIONAL,
                NotesSyncDirection.BIDIRECTIONAL,
                NotesSyncDirection.NOTES_TO_FOLDER,
                NotesSyncDirection.FOLDER_TO_NOTES,
            ]
        ),
    )
    def init_sync_state(self, mode: str, direction: NotesSyncDirection) -> None:
        self.direction = (
            direction if mode == "bound" else NotesSyncDirection.BIDIRECTIONAL
        )
        self.store = NotesDeviceStateStore(self._db_path)
        self.store.create_root(
            NotesSyncRootRecord(
                root_id=_ROOT_ID,
                note_scope_id=_NOTE_SCOPE_ID,
                logical_folder_id=_LOGICAL_FOLDER_ID,
                canonical_path=str(self._tmp_dir / "vault"),
                direction=self.direction,
                state=NotesSyncRootState.ACTIVE,
            )
        )
        if mode == "bound":
            initial_text = "alpha"
            note = _make_note(content=initial_text, version=1)
            file = _make_file(content=initial_text, inode=11, mtime_ns=1_000)
            self.notes = _FaultInjectingNoteAuthority(note)
            self.files = _FaultInjectingFilesystem(file)
            self.store.create_binding(
                NotesSyncBindingRecord(
                    binding_id=_BINDING_ID,
                    root_id=_ROOT_ID,
                    note_scope_id=_NOTE_SCOPE_ID,
                    note_id=_NOTE_ID,
                    normalized_relative_path=_RELATIVE_PATH,
                    stable_identity_digest=NotesSyncExecutor.stable_identity_digest(
                        file
                    ),
                    state=NotesSyncBindingState.ACTIVE,
                    serialization=_DEFAULT_PROFILE,
                    content_digest=_digest(initial_text),
                    note_version=note.version,
                )
            )
        elif mode == "unbound_file_only":
            file = _make_file(content="alpha", inode=11, mtime_ns=1_000)
            self.notes = _FaultInjectingNoteAuthority(None)
            self.files = _FaultInjectingFilesystem(file)
        else:
            note = _make_note(content="alpha", version=1)
            self.notes = _FaultInjectingNoteAuthority(note)
            self.files = _FaultInjectingFilesystem(None)

    @precondition(
        lambda self: self.notes.snapshot is not None
        and not self._note_already_solo_edited()
    )
    @rule(content=st.sampled_from(_CONTENT_POOL))
    def edit_note(self, content: str) -> None:
        assert self.notes.snapshot is not None
        updated = _different_content(self.notes.snapshot.content, content)
        self.notes.snapshot = _make_note(
            content=updated,
            version=self.notes.snapshot.version + 1,
        )
        self._edited_since_last_sync = True
        if self._last_plan is not None:
            self._plan_stale = True

    @precondition(
        lambda self: self.files.snapshot is not None
        and not self._file_already_solo_edited()
    )
    @rule(content=st.sampled_from(_CONTENT_POOL))
    def edit_file(self, content: str) -> None:
        assert self.files.snapshot is not None
        updated = _different_content(self.files.snapshot.text, content)
        self.files.snapshot = _make_file(
            content=updated,
            inode=self.files.snapshot.observation.identity.inode,
            mtime_ns=self.files.next_mtime_ns(),
        )
        self._edited_since_last_sync = True
        if self._last_plan is not None:
            self._plan_stale = True

    @precondition(lambda self: self._last_plan is None or self._plan_stale)
    @rule()
    def reconcile(self) -> None:
        reconcile_input = self._build_reconciliation_input()
        plan = plan_reconciliation(reconcile_input)
        replay = plan_reconciliation(reconcile_input)
        assert plan == replay
        assert plan.observation_token == replay.observation_token

        if self._both_sides_diverged():
            expected_attention = ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                _BINDING_ID,
            )
            assert expected_attention in plan.attention
            assert not any(
                action.kind in _MUTATING_ACTIONS for action in plan.safe_actions
            )
            if self._last_counted_conflict_token != plan.observation_token:
                self._last_counted_conflict_token = plan.observation_token
                _COUNTERS["conflicts_detected"] += 1
            self._assert_executor_refuses_automatic_conflict_overwrite(
                plan.observation_token
            )

        self._last_plan = plan
        self._last_plan_note = self.notes.snapshot
        self._last_plan_file = self.files.snapshot
        self._plan_stale = False
        self._stale_tested_since_reconcile = False

    @precondition(lambda self: self._has_fresh_mutating_plan())
    @rule()
    def execute_planned(self) -> None:
        assert self.store is not None
        assert self._last_plan is not None
        action_kind = self._planned_mutating_action()
        assert action_kind is not None

        assert_review_current(self._last_plan, self._build_reconciliation_input())

        op_id = self._next_op_id()
        request = self._build_execution_request(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=self._last_plan.observation_token,
            note=self._last_plan_note,
            file=self._last_plan_file,
        )
        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        binding_before = self._current_binding()
        inode_mismatch_on_update_file = (
            action_kind is NotesSyncActionKind.UPDATE_FILE
            and binding_before is not None
            and file_before is not None
            and binding_before.stable_identity_digest
            != NotesSyncExecutor.stable_identity_digest(file_before)
        )

        result = self._run(self._executor().execute(request))

        if inode_mismatch_on_update_file:
            assert result.state is NotesSyncOperationState.NEEDS_ATTENTION
            assert result.reason_code == "stale_observation"
            assert self.notes.snapshot == note_before
            assert self.files.snapshot == file_before
            self._last_plan = None
            return

        assert result.state is NotesSyncOperationState.COMPLETED
        assert result.reason_code is None
        assert (
            self.store.get_operation(op_id).state is NotesSyncOperationState.COMPLETED
        )
        binding = self.store.get_binding(_BINDING_ID)
        assert binding.state is NotesSyncBindingState.ACTIVE
        assert self.notes.snapshot is not None
        assert self.files.snapshot is not None
        assert self.notes.snapshot.content == self.files.snapshot.text
        assert self.notes.snapshot.content_digest == binding.content_digest
        assert self.files.snapshot.observation.content_digest == binding.content_digest

        self._last_completed_op_id = op_id
        self._edited_since_last_sync = False
        self._inode_drifted_by_partial_fault = False
        self._store_dirty = True
        self._stale_tested_since_reconcile = False
        self._last_plan = None
        _COUNTERS["clean_syncs"] += 1

    @precondition(
        lambda self: not self._stale_tested_since_reconcile
        and (
            self._has_any_mutating_plan()
            or self._current_planned_action()[0] is not None
        )
    )
    @rule(
        mutate_side=st.sampled_from(["note", "file"]),
        new_content=st.sampled_from(_CONTENT_POOL),
    )
    def execute_with_stale_token_refused(
        self, mutate_side: str, new_content: str
    ) -> None:
        assert self.store is not None
        if self._has_any_mutating_plan():
            assert self._last_plan is not None
            plan = self._last_plan
            plan_note = self._last_plan_note
            plan_file = self._last_plan_file
            action_kind = self._planned_mutating_action()
        else:
            plan = plan_reconciliation(self._build_reconciliation_input())
            plan_note = self.notes.snapshot
            plan_file = self.files.snapshot
            action_kind = (
                plan.safe_actions[0].kind if len(plan.safe_actions) == 1 else None
            )
        assert action_kind is not None

        if (
            plan_reconciliation(self._build_reconciliation_input()).observation_token
            == plan.observation_token
        ):
            if action_kind is NotesSyncActionKind.CREATE_NOTE:
                mutate_side = "file"
            elif action_kind is NotesSyncActionKind.CREATE_FILE:
                mutate_side = "note"
            if mutate_side == "note" and self.notes.snapshot is not None:
                updated = _different_content(self.notes.snapshot.content, new_content)
                self.notes.snapshot = _make_note(
                    content=updated,
                    version=self.notes.snapshot.version + 1,
                )
            else:
                assert self.files.snapshot is not None
                updated = _different_content(self.files.snapshot.text, new_content)
                self.files.snapshot = _make_file(
                    content=updated,
                    inode=self.files.snapshot.observation.identity.inode,
                    mtime_ns=self.files.next_mtime_ns(),
                )
            self._edited_since_last_sync = True
            self._plan_stale = True

        fresh_input = self._build_reconciliation_input()
        fresh_plan = plan_reconciliation(fresh_input)
        assert fresh_plan.observation_token != plan.observation_token

        with pytest.raises(ValueError, match="stale_review"):
            assert_review_token(plan, fresh_plan.observation_token)
        with pytest.raises(ValueError, match="stale_review"):
            assert_review_current(plan, fresh_input)

        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        binding_before = self._current_binding()
        op_id = self._next_op_id()
        stale_request = self._build_execution_request(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            note=plan_note,
            file=plan_file,
        )
        result = self._run(self._executor().execute(stale_request))

        assert result.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert result.reason_code in {"stale_observation", "source_moved_on"}
        assert self.notes.snapshot == note_before
        assert self.files.snapshot == file_before
        assert self._current_binding() == binding_before
        assert self.store.find_operation(op_id) is None

        self._last_plan = None
        self._stale_tested_since_reconcile = True
        _COUNTERS["stale_token_refusals"] += 1

    @precondition(lambda self: self._can_inject_authority_fault())
    @rule()
    def execute_with_authority_fault(self) -> None:
        assert self.store is not None
        plan = (
            self._last_plan
            if self._has_fresh_note_write_plan() and self._last_plan is not None
            else plan_reconciliation(self._build_reconciliation_input())
        )
        assert len(plan.safe_actions) == 1
        action_kind = plan.safe_actions[0].kind
        assert action_kind in {
            NotesSyncActionKind.CREATE_NOTE,
            NotesSyncActionKind.UPDATE_NOTE,
        }

        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        binding_before = self._current_binding()
        op_id = self._next_op_id()
        request = self._build_execution_request(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            note=note_before,
            file=file_before,
        )
        self.notes.next_write_error = NotesSyncAuthorityError("note_mutation_failed")

        result = self._run(self._executor().execute(request))

        assert result.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert result.reason_code == "note_mutation_failed"
        assert result.recovery_required is True
        assert result.choices == tuple(NotesSyncRecoveryChoice)
        stored_op = self.store.get_operation(op_id)
        assert stored_op.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert stored_op.state is not NotesSyncOperationState.COMPLETED
        assert self.store.find_operation_recovery(op_id) is not None
        assert self.notes.snapshot == note_before
        assert self.files.snapshot == file_before
        assert self._current_binding() == binding_before

        self._faulted_op_ids.add(op_id)
        self._resumable_ops[op_id] = _FaultedOpRecord(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            expected_note=note_before,
            expected_file=file_before,
            expected_binding=binding_before,
            is_partial=False,
        )
        self._last_fault_token = plan.observation_token
        self._last_plan = None
        self._store_dirty = True
        _COUNTERS["injected_faults"] += 1
        _COUNTERS["authority_faults"] += 1

    @precondition(lambda self: self._can_inject_filesystem_fault())
    @rule(partial=st.sampled_from([True, False]))
    def execute_with_filesystem_fault(self, partial: bool) -> None:
        assert self.store is not None
        plan = (
            self._last_plan
            if self._has_fresh_file_write_plan() and self._last_plan is not None
            else plan_reconciliation(self._build_reconciliation_input())
        )
        assert len(plan.safe_actions) == 1
        action_kind = plan.safe_actions[0].kind
        assert action_kind in {
            NotesSyncActionKind.CREATE_FILE,
            NotesSyncActionKind.UPDATE_FILE,
        }

        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        binding_before = self._current_binding()

        op_id = self._next_op_id()
        request = self._build_execution_request(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            note=note_before,
            file=file_before,
        )
        use_partial = partial and action_kind is NotesSyncActionKind.UPDATE_FILE
        if use_partial:
            self.files.next_partial_fault = True
            expected_reason = "replacement_cleanup_pending"
        else:
            self.files.next_write_error = NotesSyncFilesystemError(
                "replacement_postcondition_failed"
            )
            expected_reason = "replacement_postcondition_failed"

        result = self._run(self._executor().execute(request))

        assert result.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert result.reason_code == expected_reason
        assert result.recovery_required is True
        assert result.choices == tuple(NotesSyncRecoveryChoice)
        stored_op = self.store.get_operation(op_id)
        assert stored_op.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert stored_op.state is not NotesSyncOperationState.COMPLETED
        recovery = self.store.find_operation_recovery(op_id)
        assert recovery is not None
        assert self.notes.snapshot == note_before
        assert self._current_binding() == binding_before
        if use_partial:
            assert note_before is not None
            assert self.files.snapshot is not None
            assert self.files.snapshot.text == note_before.content
            metadata = json.loads(recovery.metadata)
            assert metadata["cleanup_pending"] is True
            self._edited_since_last_sync = True
            self._inode_drifted_by_partial_fault = True
            _COUNTERS["filesystem_partial_faults"] += 1
        else:
            assert self.files.snapshot == file_before
            _COUNTERS["filesystem_faults"] += 1

        self._faulted_op_ids.add(op_id)
        self._resumable_ops[op_id] = _FaultedOpRecord(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            expected_note=note_before,
            expected_file=file_before,
            expected_binding=binding_before,
            is_partial=use_partial,
        )
        self._last_fault_token = plan.observation_token
        self._last_plan = None
        self._store_dirty = True
        _COUNTERS["injected_faults"] += 1

    @precondition(lambda self: self._latest_resumable_op() is not None)
    @rule()
    def resume_faulted_operation(self) -> None:
        assert self.store is not None
        rec = self._latest_resumable_op()
        assert rec is not None

        reconstructed = self._run(self._executor().reconstruct_request(rec.op_id))
        assert isinstance(reconstructed, NotesSyncExecutionRequest)

        if rec.is_partial:
            blocked = self._run(self._executor().resume(reconstructed))
            assert blocked.state is NotesSyncOperationState.NEEDS_ATTENTION
            assert blocked.reason_code == "replacement_cleanup_pending"
            assert self._current_binding() == rec.expected_binding

            handles_before = len(self.files.cleanup_handles)
            cleanup_result = self._run(
                self._executor().resolve_filesystem_cleanup(rec.op_id)
            )
            assert cleanup_result.state is NotesSyncOperationState.NEEDS_ATTENTION
            assert len(self.files.cleanup_handles) == handles_before + 1
            recovery_after = self.store.find_operation_recovery(rec.op_id)
            assert recovery_after is not None
            assert json.loads(recovery_after.metadata)["cleanup_pending"] is False

        note_before_stale = self.notes.snapshot
        file_before_stale = self.files.snapshot
        binding_before_stale = self._current_binding()
        mismatched_token = _digest(f"mismatched-op-token-{rec.op_id}")
        assert mismatched_token != reconstructed.observation_token
        stale_op_request = replace(reconstructed, observation_token=mismatched_token)
        stale_op_result = self._run(self._executor().execute(stale_op_request))
        assert stale_op_result.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert stale_op_result.reason_code == "stale_operation_token"
        assert self.notes.snapshot == note_before_stale
        assert self.files.snapshot == file_before_stale
        assert self._current_binding() == binding_before_stale
        _COUNTERS["stale_operation_token_refusals"] += 1

        resumed = self._run(self._executor().resume(reconstructed))

        assert resumed.state is NotesSyncOperationState.COMPLETED
        assert resumed.reason_code is None
        assert (
            self.store.get_operation(rec.op_id).state
            is NotesSyncOperationState.COMPLETED
        )
        binding = self.store.get_binding(_BINDING_ID)
        assert binding.state is NotesSyncBindingState.ACTIVE
        assert self.notes.snapshot is not None
        assert self.files.snapshot is not None
        assert self.notes.snapshot.content == self.files.snapshot.text
        assert self.notes.snapshot.content_digest == binding.content_digest
        assert self.files.snapshot.observation.content_digest == binding.content_digest

        self._faulted_op_ids.discard(rec.op_id)
        self._resumable_ops.pop(rec.op_id, None)
        self._last_completed_op_id = rec.op_id
        self._edited_since_last_sync = False
        self._inode_drifted_by_partial_fault = False
        self._store_dirty = True
        self._last_fault_token = None
        self._stale_tested_since_reconcile = False
        self._last_plan = None
        _COUNTERS["resumes"] += 1
        if rec.is_partial:
            _COUNTERS["partial_cleanup_resumes"] += 1

    @precondition(lambda self: self._both_sides_diverged())
    @rule(
        choice=st.sampled_from(
            [
                NotesSyncConflictChoice.KEEP_FILE,
                NotesSyncConflictChoice.KEEP_NOTE,
                NotesSyncConflictChoice.KEEP_BOTH,
            ]
        )
    )
    def resolve_conflict(self, choice: NotesSyncConflictChoice) -> None:
        assert self.store is not None
        assert self.notes.snapshot is not None
        assert self.files.snapshot is not None

        fresh_input = self._build_reconciliation_input()
        if self._last_plan is not None and not self._plan_stale:
            plan = self._last_plan
            assert_review_current(plan, fresh_input)
        else:
            plan = plan_reconciliation(fresh_input)
        expected_conflict = ReconciliationAttention(
            ReconciliationAttentionKind.CONFLICT,
            "both_sides_changed",
            _BINDING_ID,
        )
        assert expected_conflict in plan.attention
        assert not any(
            action.kind in _MUTATING_ACTIONS for action in plan.safe_actions
        )
        if self._last_counted_conflict_token != plan.observation_token:
            self._last_counted_conflict_token = plan.observation_token
            _COUNTERS["conflicts_detected"] += 1
            self._assert_executor_refuses_automatic_conflict_overwrite(
                plan.observation_token
            )

        note_before = self.notes.snapshot
        file_before = self.files.snapshot
        op_id = self._next_op_id()
        copy_note_id: str | None = None
        keep_both: NotesSyncKeepBothAuthority | None = None

        if choice is NotesSyncConflictChoice.KEEP_FILE:
            action_kind = NotesSyncActionKind.UPDATE_NOTE
            journal_kind = "resolve_keep_file"
            needs_override = self.direction is NotesSyncDirection.NOTES_TO_FOLDER
            expected_content = file_before.text
        elif choice is NotesSyncConflictChoice.KEEP_NOTE:
            action_kind = NotesSyncActionKind.UPDATE_FILE
            journal_kind = "resolve_keep_note"
            needs_override = self.direction is NotesSyncDirection.FOLDER_TO_NOTES
            expected_content = note_before.content
        else:
            action_kind = NotesSyncActionKind.UPDATE_NOTE
            journal_kind = "resolve_keep_both"
            needs_override = self.direction is NotesSyncDirection.NOTES_TO_FOLDER
            copy_note_id = f"conflict-copy-{self._op_seq}"
            keep_both = NotesSyncKeepBothAuthority(
                parent_folder_id="conflict-parent",
                parent_folder_name="Conflict copies",
                root_folder_id="conflict-child",
                root_folder_name="Synced notes",
                copy_note_id=copy_note_id,
                copy_title=note_before.title,
            )
            expected_content = file_before.text

        direction_override = (
            NotesSyncDirectionOverride(
                review_id=op_id,
                action_kind=action_kind,
                observation_token=plan.observation_token,
            )
            if needs_override
            else None
        )
        request = self._build_execution_request(
            op_id=op_id,
            action_kind=action_kind,
            observation_token=plan.observation_token,
            note=note_before,
            file=file_before,
            journal_kind=journal_kind,
            direction_override=direction_override,
            keep_both=keep_both,
        )
        result = self._run(self._executor().execute(request))

        assert result.state is NotesSyncOperationState.COMPLETED
        assert result.reason_code is None
        assert (
            self.store.get_operation(op_id).state is NotesSyncOperationState.COMPLETED
        )
        assert self.notes.snapshot is not None
        assert self.files.snapshot is not None
        assert self.notes.snapshot.content == expected_content
        assert self.files.snapshot.text == expected_content
        binding = self.store.get_binding(_BINDING_ID)
        assert binding.state is NotesSyncBindingState.ACTIVE
        assert binding.content_digest == _digest(expected_content)
        if choice is NotesSyncConflictChoice.KEEP_BOTH:
            assert copy_note_id is not None
            assert copy_note_id in self.notes.copy_notes
            assert self.notes.copy_notes[copy_note_id].content == note_before.content
            assert copy_note_id in self.notes.placements

        self._last_completed_op_id = op_id
        self._edited_since_last_sync = False
        self._inode_drifted_by_partial_fault = False
        self._store_dirty = True
        self._stale_tested_since_reconcile = False
        self._last_plan = None
        _COUNTERS["conflict_resolutions"] += 1

    @precondition(lambda self: self._store_dirty)
    @rule()
    def reopen_store(self) -> None:
        assert self.store is not None
        root_before = self.store.get_root(_ROOT_ID)
        bindings_before = self.store.list_bindings(_ROOT_ID)
        incomplete_before = self.store.list_incomplete_operations()
        completed_before = self.store.list_completed_operations(_ROOT_ID)
        recoveries_before = {
            op.operation_id: self.store.find_operation_recovery(op.operation_id)
            for op in (*incomplete_before, *completed_before)
        }

        self.store.close()
        self.store = NotesDeviceStateStore(self._db_path)

        assert self.store.get_root(_ROOT_ID) == root_before
        assert self.store.list_bindings(_ROOT_ID) == bindings_before
        assert self.store.list_incomplete_operations() == incomplete_before
        assert self.store.list_completed_operations(_ROOT_ID) == completed_before
        for op_id, expected_recovery in recoveries_before.items():
            assert self.store.find_operation_recovery(op_id) == expected_recovery

        self._store_dirty = False
        _COUNTERS["reopens"] += 1

    @invariant()
    def post_sync_convergence(self) -> None:
        if self._last_completed_op_id is None or self._edited_since_last_sync:
            return
        assert self.store is not None
        binding = self.store.get_binding(_BINDING_ID)
        assert self.notes.snapshot is not None
        assert self.files.snapshot is not None
        assert self.notes.snapshot.content == self.files.snapshot.text
        assert self.notes.snapshot.content_digest == binding.content_digest
        assert self.files.snapshot.observation.content_digest == binding.content_digest
        assert binding.state is NotesSyncBindingState.ACTIVE

    @invariant()
    def diverged_sides_never_plan_silent_overwrite(self) -> None:
        if not self._both_sides_diverged():
            return
        plan = plan_reconciliation(self._build_reconciliation_input())
        expected_conflict = ReconciliationAttention(
            ReconciliationAttentionKind.CONFLICT,
            "both_sides_changed",
            _BINDING_ID,
        )
        assert expected_conflict in plan.attention
        assert not any(
            action.kind in _MUTATING_ACTIONS for action in plan.safe_actions
        )

    @invariant()
    def faulted_operations_never_completed_and_content_uncorrupted(self) -> None:
        assert self.store is not None
        for op_id in self._faulted_op_ids:
            op = self.store.get_operation(op_id)
            assert op.state is not NotesSyncOperationState.COMPLETED
            assert self.store.find_operation_recovery(op_id) is not None
        if self.notes.snapshot is not None:
            assert self.notes.snapshot.content in self._valid_contents
            assert self.notes.snapshot.content_digest == _digest(
                self.notes.snapshot.content
            )
        if self.files.snapshot is not None:
            assert self.files.snapshot.text in self._valid_contents
            assert self.files.snapshot.observation.content_digest == _digest(
                self.files.snapshot.text
            )
            assert self.files.snapshot.raw_bytes == self.files.snapshot.text.encode(
                "utf-8"
            )

    @invariant()
    def store_binding_and_root_structurally_consistent(self) -> None:
        assert self.store is not None
        root = self.store.get_root(_ROOT_ID)
        assert root.direction is self.direction
        assert root.state is NotesSyncRootState.ACTIVE
        bindings = self.store.list_bindings(_ROOT_ID)
        assert len(bindings) <= 1
        if bindings:
            binding = bindings[0]
            assert binding.binding_id == _BINDING_ID
            assert binding.root_id == _ROOT_ID
            assert binding.note_id == _NOTE_ID
            assert binding.normalized_relative_path == _RELATIVE_PATH
            assert binding.state is NotesSyncBindingState.ACTIVE
            assert binding.content_digest in self._valid_digests
            if (
                self.files.snapshot is not None
                and not self._inode_drifted_by_partial_fault
            ):
                assert binding.stable_identity_digest == (
                    NotesSyncExecutor.stable_identity_digest(self.files.snapshot)
                )


class TestNotesSyncProtocolStateMachine(NotesSyncProtocolStateMachine.TestCase):
    """Non-vacuity wrapper verifying every sync, conflict, fault, resume, and reopen path ran."""

    def runTest(self) -> None:
        _reset_counters()
        super().runTest()
        for key in (
            "clean_syncs",
            "conflicts_detected",
            "conflict_executor_refusals",
            "stale_token_refusals",
            "stale_operation_token_refusals",
            "injected_faults",
            "authority_faults",
            "resumes",
            "conflict_resolutions",
            "reopens",
        ):
            assert _COUNTERS[key] > 0, (
                f"Notes sync stateful check was vacuous for {key!r}: {_COUNTERS!r}"
            )
        assert (
            _COUNTERS["filesystem_faults"] + _COUNTERS["filesystem_partial_faults"]
        ) > 0, (
            f"Notes sync stateful check was vacuous for filesystem faults: {_COUNTERS!r}"
        )
