"""Recovery re-runs a notes sync write that failed before it landed (TASK-34794).

An automatic update's operation id is a hash of the observation it was planned
from. When its write failed after admission but before any byte reached the
target, Recovery settled the entry at the reviewed baseline -- correctly,
nothing had changed on either side -- and the pass Recovery runs next observed
the same state, derived the same id and got the completed entry's result back.
The folder read up to date and the file kept the old bytes until the note was
edited again.

The first half drives the production stack: the production runtime owner, the
real executor and POSIX filesystem, a real ChaChaNotes database and a real
``.md`` in a temp vault. Faults are injected at the guarded rename's own test
seam (``PinnedSyncRoot._before_commit``) and at the notes service. The AC#3
test also fails the executor's post-write check
(``NotesSyncExecutor._require_desired``) once, after the write landed, to leave
a landed write open for Recovery. Nothing else of the sync engine is replaced.
It needs guarded POSIX replacement and skips elsewhere. The second half pins the executor's decision on a real device-state
store with two small recorded authorities, and runs everywhere.

A genuine two-sided change is still a review: the negative controls pin that a
file edited after the failed write is never written over.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import sqlite3
import time
from pathlib import Path

import pytest

from Tests.Notes.notes_sync_tail_edit_support import VAULT_TEXT, Vault, build_owner
from tldw_chatbook.Notes.notes_device_state_store import (
    NotesDeviceStateError,
    NotesDeviceStateStore,
    NotesSyncBindingRecord,
    NotesSyncRootRecord,
)
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Notes.notes_sync_authority import (
    NotesSyncAuthorityError,
    NotesSyncNoteSnapshot,
)
from tldw_chatbook.Notes.notes_sync_executor import (
    NotesSyncExecutionRequest,
    NotesSyncExecutor,
)
from tldw_chatbook.Notes.notes_sync_filesystem import (
    NotesSyncFilesystemError,
    NotesSyncFileSnapshot,
    PosixNotesSyncFilesystem,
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
from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRuntimeOwner
from tldw_chatbook.Notes.sync_paths import (
    PinnedSyncRoot,
    SafeSyncBytes,
    SafeSyncFileIdentity,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio, pytest.mark.bootstrap_profile]

#: A note edit the next automatic pass carries to the file.
FIRST_SAVE = VAULT_TEXT + "typed after the last sync"
#: An edit made on disk by hand.
DISK_EDIT = VAULT_TEXT + "| edited on disk |\n"

posix_writes = pytest.mark.skipif(
    not PosixNotesSyncFilesystem.supports_writes(),
    reason="guarded POSIX replacement is unavailable",
)


def _file_bytes(note_text: str) -> bytes:
    """The vault file for ``note_text`` under its final-newline profile."""

    return (note_text if note_text.endswith("\n") else note_text + "\n").encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def vault(tmp_path: Path):
    selected = Vault(tmp_path)
    try:
        yield selected
    finally:
        selected.close()


def _fail_commits(monkeypatch: pytest.MonkeyPatch, count: int) -> list[str]:
    """Fail the next ``count`` guarded replaces right before their rename.

    ``PinnedSyncRoot._before_commit`` is the seam at the native rename: the
    temporary file is written and the target is untouched. The ``OSError``
    takes the production path from there (``operation_failed``, temporary
    file removed). Returns the paths it failed, in order.
    """

    failed: list[str] = []
    real = PinnedSyncRoot._before_commit

    def failing(root: PinnedSyncRoot, relative_path: Path) -> None:
        if len(failed) < count:
            failed.append(Path(relative_path).as_posix())
            raise OSError(errno.EIO, "injected before the rename")
        real(root, relative_path)

    monkeypatch.setattr(PinnedSyncRoot, "_before_commit", failing)
    return failed


def _count_replaces(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every replace the executor asks the filesystem for (a recorder)."""

    calls: list[str] = []
    real = PosixNotesSyncFilesystem.replace

    def counted(filesystem, relative_path, text, **kwargs):
        calls.append(Path(relative_path).as_posix())
        return real(filesystem, relative_path, text, **kwargs)

    monkeypatch.setattr(PosixNotesSyncFilesystem, "replace", counted)
    return calls


def _fail_note_writes(monkeypatch: pytest.MonkeyPatch, count: int) -> list[str]:
    """Fail the next ``count`` sync note writes before the database is touched."""

    failed: list[str] = []
    real = NotesScopeService.replace_note_for_sync

    async def failing(service: NotesScopeService, **kwargs):
        if len(failed) < count:
            failed.append(kwargs["note_id"])
            raise RuntimeError("injected before the note write")
        return await real(service, **kwargs)

    monkeypatch.setattr(NotesScopeService, "replace_note_for_sync", failing)
    return failed


def _file_at_each_up_to_date(owner: NotesSyncRuntimeOwner, vault: Vault) -> list[bytes]:
    """The file's bytes at every ``up_to_date`` published from now on (AC#2).

    Listeners run synchronously inside the publication, so each entry is what
    the file held when the folder was reported up to date.
    """

    seen: list[bytes] = []

    def listener(snapshot) -> None:
        if snapshot.root_id == "root-1" and snapshot.status == "up_to_date":
            seen.append(vault.file.read_bytes())

    owner.add_status_listener(listener)
    return seen


def _root(owner: NotesSyncRuntimeOwner):
    return next(root for root in owner.snapshot().roots if root.root_id == "root-1")


def _binding(vault: Vault) -> NotesSyncBindingRecord:
    store = NotesDeviceStateStore(vault.state_path)
    try:
        return store.get_binding("binding-1")
    finally:
        store.close()


def _healthy_at(vault: Vault, owner: NotesSyncRuntimeOwner, note_text: str) -> None:
    """No open entry, no hold, nothing to click, and the file equals the note."""

    root = _root(owner)
    assert vault.incomplete() == [], "an operation was left open for Recovery"
    assert (root.status, root.next_action, root.action_id) == (
        "up_to_date",
        "sync_now",
        None,
    ), "the folder was left held"
    assert vault.note()["content"] == note_text
    assert vault.file.read_bytes() == _file_bytes(note_text)


async def _save_and_pass(vault: Vault, owner: NotesSyncRuntimeOwner) -> None:
    vault.edit_note(FIRST_SAVE)
    assert await owner.note_changed("note-1") == ("root-1",)
    await asyncio.wait_for(owner.settle(), 30)


async def _recover(owner: NotesSyncRuntimeOwner, operation_id: str | None) -> None:
    """Press Recovery on the root's open entry and let every pass finish."""

    assert operation_id is not None
    await owner.resolve_cleanup("root-1", operation_id)
    await asyncio.wait_for(owner.settle(), 30)


# --- AC#1 / AC#2 on the production stack ---------------------------------------


@posix_writes
async def test_recovery_writes_the_note_a_failed_replace_never_wrote(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _fail_commits(monkeypatch, 1)
    owner = build_owner(vault)
    await owner.start()
    up_to_date = _file_at_each_up_to_date(owner, vault)
    try:
        await _save_and_pass(vault, owner)

        assert failed == ["quotes.md"]
        assert vault.incomplete() == [
            ("update_file", "needs_attention", "operation_failed")
        ]
        root = _root(owner)
        assert (root.status, root.next_action) == ("needs_attention", "resolve_cleanup")
        assert vault.file.read_bytes() == VAULT_TEXT.encode("utf-8")

        await _recover(owner, root.action_id)

        _healthy_at(vault, owner, FIRST_SAVE)
        binding = _binding(vault)
        assert binding.content_digest == _digest(_file_bytes(FIRST_SAVE))
        assert binding.note_version == int(vault.note()["version"])
        assert up_to_date, "the folder was never reported up to date"
        assert set(up_to_date) == {_file_bytes(FIRST_SAVE)}, (
            "the folder was reported up to date over an older file"
        )
    finally:
        await owner.shutdown()


@posix_writes
async def test_recovery_writes_the_file_a_failed_note_write_never_took(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction: an ``update_note`` that failed before the note
    was written is carried by the pass Recovery runs."""

    failed = _fail_note_writes(monkeypatch, 1)
    owner = build_owner(vault)
    await owner.start()
    try:
        vault.file.write_bytes(DISK_EDIT.encode("utf-8"))
        assert owner.schedule_hint("root-1") is not None
        await asyncio.wait_for(owner.settle(), 30)

        assert failed == ["note-1"]
        assert vault.incomplete() == [
            ("update_note", "needs_attention", "note_mutation_failed")
        ]
        root = _root(owner)
        assert (root.status, root.next_action) == ("needs_attention", "resolve_cleanup")
        assert vault.note()["content"] == VAULT_TEXT

        await _recover(owner, root.action_id)

        _healthy_at(vault, owner, DISK_EDIT)
    finally:
        await owner.shutdown()


@posix_writes
async def test_a_retry_that_fails_again_is_recovered_the_same_way(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _fail_commits(monkeypatch, 2)
    owner = build_owner(vault)
    await owner.start()
    up_to_date = _file_at_each_up_to_date(owner, vault)
    try:
        await _save_and_pass(vault, owner)
        first = _root(owner).action_id

        await _recover(owner, first)

        assert failed == ["quotes.md", "quotes.md"], "Recovery's pass never retried"
        assert vault.incomplete() == [
            ("update_file", "needs_attention", "operation_failed")
        ]
        root = _root(owner)
        assert (root.status, root.next_action) == ("needs_attention", "resolve_cleanup")
        assert root.action_id not in (None, first), "the retry reused the closed entry"
        assert vault.file.read_bytes() == VAULT_TEXT.encode("utf-8")

        await _recover(owner, root.action_id)

        _healthy_at(vault, owner, FIRST_SAVE)
        assert set(up_to_date) == {_file_bytes(FIRST_SAVE)}
    finally:
        await owner.shutdown()


@posix_writes
async def test_a_retry_left_open_across_a_restart_is_written_once_after_recovery(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The retry's own entry survives a restart and Recovery still finishes it."""

    failed = _fail_commits(monkeypatch, 2)
    owner = build_owner(vault)
    await owner.start()
    try:
        await _save_and_pass(vault, owner)
        first = _root(owner).action_id
        await _recover(owner, first)
        assert failed == ["quotes.md", "quotes.md"]
        retry = _root(owner).action_id
        assert retry not in (None, first)
    finally:
        await owner.shutdown()

    replaces = _count_replaces(monkeypatch)
    relaunched = build_owner(vault)
    up_to_date = _file_at_each_up_to_date(relaunched, vault)
    await relaunched.start()
    try:
        await asyncio.wait_for(relaunched.settle(), 30)
        assert vault.incomplete() == [
            ("update_file", "needs_attention", "operation_failed")
        ]
        root = _root(relaunched)
        assert (root.status, root.next_action, root.action_id) == (
            "needs_attention",
            "resolve_cleanup",
            retry,
        ), "Recovery was not offered on the open retry"
        assert vault.file.read_bytes() == VAULT_TEXT.encode("utf-8")
        assert replaces == []

        await _recover(relaunched, retry)

        _healthy_at(vault, relaunched, FIRST_SAVE)
        assert replaces == ["quotes.md"], "the note was not written exactly once"
        assert failed == ["quotes.md", "quotes.md"]
        assert set(up_to_date) == {_file_bytes(FIRST_SAVE)}
    finally:
        await relaunched.shutdown()


# --- AC#3: a write that landed is not written again ----------------------------


@posix_writes
async def test_a_write_that_landed_is_not_written_again_after_recovery(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    replaces = _count_replaces(monkeypatch)
    fired: list[str] = []
    real_desired = NotesSyncExecutor._require_desired

    async def failing_after_the_write(executor, request):
        if request.root_id == "root-1" and not fired:
            fired.append(request.action_kind.value)
            raise RuntimeError("postcondition_failed")
        return await real_desired(executor, request)

    monkeypatch.setattr(NotesSyncExecutor, "_require_desired", failing_after_the_write)
    owner = build_owner(vault)
    await owner.start()
    try:
        await _save_and_pass(vault, owner)

        assert fired == ["update_file"]
        assert vault.incomplete() == [
            ("update_file", "needs_attention", "postcondition_failed")
        ]
        assert vault.file.read_bytes() == _file_bytes(FIRST_SAVE), (
            "the write never landed"
        )
        landed = vault.file.stat()

        await _recover(owner, _root(owner).action_id)

        _healthy_at(vault, owner, FIRST_SAVE)
        assert replaces == ["quotes.md"], "the landed write was written again"
        after = vault.file.stat()
        assert (after.st_ino, after.st_mtime_ns) == (landed.st_ino, landed.st_mtime_ns)
    finally:
        await owner.shutdown()


# --- Negative control: a file edited after the failed write is a conflict ------


@posix_writes
async def test_a_file_edited_after_the_failed_write_is_a_conflict_not_a_rewrite(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _fail_commits(monkeypatch, 1)
    replaces = _count_replaces(monkeypatch)
    owner = build_owner(vault)
    await owner.start()
    up_to_date = _file_at_each_up_to_date(owner, vault)
    try:
        await _save_and_pass(vault, owner)
        root = _root(owner)
        assert (root.status, root.next_action) == ("needs_attention", "resolve_cleanup")

        vault.file.write_bytes(DISK_EDIT.encode("utf-8"))
        await _recover(owner, root.action_id)

        assert failed == ["quotes.md"]
        assert replaces == ["quotes.md"], "sync wrote over the file edited on disk"
        assert vault.incomplete() == []
        root = _root(owner)
        assert (root.status, root.next_action) == ("needs_attention", "review_changes")
        plan = await owner.check_root("root-1")
        assert [(item.kind.value, item.reason_code) for item in plan.attention] == [
            ("conflict", "both_sides_changed")
        ]
        assert vault.note()["content"] == FIRST_SAVE
        assert vault.file.read_bytes() == DISK_EDIT.encode("utf-8")
        assert up_to_date == []
    finally:
        await owner.shutdown()


# --- The executor's decision, on a real device-state store ---------------------

_PROFILE = NotesSyncSerializationProfile(
    utf8_bom=False, newline="lf", final_newline=True, mode=0o600
)
_BASELINE = "before\n"
_EDITED = "after\n"


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _note(content: str, version: int) -> NotesSyncNoteSnapshot:
    return NotesSyncNoteSnapshot(
        note_scope_id="local_note",
        note_id="note-1",
        title="Title",
        content=content,
        version=version,
        content_digest=_text_digest(content),
    )


def _file(text: str, inode: int) -> NotesSyncFileSnapshot:
    raw = text.encode("utf-8")
    return NotesSyncFileSnapshot(
        observation=NotesSyncFileObservation(
            relative_path="note.md",
            identity=NotesSyncFileIdentity(device=7, inode=inode, link_count=1),
            content_digest=_text_digest(text),
            size_bytes=len(raw),
            serialization=_PROFILE,
        ),
        text=text,
        raw_bytes=raw,
        reviewed_state=SafeSyncBytes(
            relative_path=Path("note.md"),
            content=raw,
            identity=SafeSyncFileIdentity(device=7, inode=inode, link_count=1),
            mode=0o600,
            size=len(raw),
            mtime_ns=20,
            ctime_ns=20,
            owner_user=getattr(os, "geteuid", lambda: 0)(),
            owner_group=getattr(os, "getegid", lambda: 0)(),
            flags=0,
            extended_attributes=(),
            has_extended_acl=False,
        ),
        representation_digest=hashlib.sha256(raw).hexdigest(),
    )


class _Notes:
    """The note side: one held snapshot. ``fail`` refuses that many writes
    before they land; ``fail_memberships`` fails the step after a write."""

    def __init__(self, content: str, version: int) -> None:
        self.snapshot = _note(content, version)
        self.fail = 0
        self.fail_memberships = 0
        self.writes = 0

    async def observe(self, note_id: str) -> NotesSyncNoteSnapshot:
        return self.snapshot

    async def replace(self, expected, *, title: str, content: str):
        if expected != self.snapshot:
            raise NotesSyncAuthorityError("stale_note")
        if self.fail:
            self.fail -= 1
            raise NotesSyncAuthorityError("note_mutation_failed")
        self.writes += 1
        self.snapshot = _note(content, expected.version + 1)
        return self.snapshot

    async def reconcile_managed_memberships(self, *, owner_id: str, desired) -> None:
        if self.fail_memberships:
            self.fail_memberships -= 1
            raise NotesSyncAuthorityError("membership_mutation_failed")


class _Files:
    """The file side: one held snapshot; a write replaces it with a new inode."""

    def __init__(self, text: str) -> None:
        self.snapshot = _file(text, inode=11)
        self.fail = 0
        self.writes = 0

    def observe(self, relative_path: str) -> NotesSyncFileSnapshot:
        return self.snapshot

    def replace(self, relative_path: str, text: str, *, expected, profile=None):
        if expected != self.snapshot:
            raise NotesSyncFilesystemError("target_identity_changed")
        if self.fail:
            self.fail -= 1
            raise NotesSyncFilesystemError("operation_failed")
        self.writes += 1
        payload = PosixNotesSyncFilesystem.serialize(text, profile or _PROFILE)
        self.snapshot = _file(
            payload.decode("utf-8"),
            inode=self.snapshot.observation.identity.inode + 1,
        )
        return self.snapshot


class _Rig:
    """One bound pair at ``_BASELINE``; one side edited to ``_EDITED``."""

    def __init__(self, tmp_path: Path, kind: NotesSyncActionKind) -> None:
        self.kind = kind
        update_file = kind is NotesSyncActionKind.UPDATE_FILE
        self.notes = _Notes(
            _EDITED if update_file else _BASELINE, 5 if update_file else 4
        )
        self.files = _Files(_BASELINE if update_file else _EDITED)
        self.state_path = tmp_path / "sync.sqlite3"
        self.store = NotesDeviceStateStore(self.state_path)
        self.store.initialize()
        self.store.create_root(
            NotesSyncRootRecord(
                root_id="root-1",
                note_scope_id="local_note",
                logical_folder_id="folder-1",
                canonical_path=str(tmp_path),
                direction=NotesSyncDirection.BIDIRECTIONAL,
                state=NotesSyncRootState.ACTIVE,
            )
        )
        self.baseline = NotesSyncBindingRecord(
            binding_id="binding-1",
            root_id="root-1",
            note_scope_id="local_note",
            note_id="note-1",
            normalized_relative_path="note.md",
            stable_identity_digest=NotesSyncExecutor.stable_identity_digest(
                self.files.snapshot
            ),
            state=NotesSyncBindingState.ACTIVE,
            serialization=_PROFILE,
            content_digest=_text_digest(_BASELINE),
            note_version=4,
        )
        self.store.create_binding(self.baseline)
        self.executor = self._executor()
        self.target = self.files if update_file else self.notes

    def _executor(self) -> NotesSyncExecutor:
        return NotesSyncExecutor(
            self.store,
            self.notes,
            self.files,
            recovery_capacity_bytes=1024 * 1024,
        )

    def restart(self) -> None:
        """A new process: the state database reopened, no executor memory."""

        self.store.close()
        self.store = NotesDeviceStateStore(self.state_path)
        self.store.initialize()
        self.executor = self._executor()

    def open_ids(self) -> list[str]:
        return [op.operation_id for op in self.store.list_incomplete_operations()]

    def request(self) -> NotesSyncExecutionRequest:
        """What a pass plans for the observed pair (the runtime's id rule)."""

        operation_id = _text_digest("operation\0action-1")
        return NotesSyncExecutionRequest(
            operation_id=operation_id,
            root_id="root-1",
            logical_folder_id="folder-1",
            direction=NotesSyncDirection.BIDIRECTIONAL,
            binding_id="binding-1",
            observation_token="observation-1",
            action_kind=self.kind,
            note=self.notes.snapshot,
            file=self.files.snapshot,
            desired_title="Title",
            recovery_id=f"recovery-{operation_id}",
            recovery_expires_at=time.time_ns() + 86_400_000_000_000,
        )

    def binding(self) -> NotesSyncBindingRecord:
        return self.store.get_binding("binding-1")

    def both_sides_hold_the_edit(self) -> bool:
        return (
            self.notes.snapshot.content == _EDITED
            and self.files.snapshot.text == _EDITED
        )


@pytest.fixture(
    params=[NotesSyncActionKind.UPDATE_FILE, NotesSyncActionKind.UPDATE_NOTE],
    ids=lambda kind: kind.value,
)
def rig(tmp_path: Path, request: pytest.FixtureRequest):
    selected = _Rig(tmp_path, request.param)
    try:
        yield selected
    finally:
        selected.store.close()


async def _fail_then_settle(rig: _Rig, request: NotesSyncExecutionRequest) -> str:
    """One attempt that fails before its write lands, closed by Recovery's settle."""

    rig.target.fail += 1
    failed = await rig.executor.execute(request)
    assert failed.state is NotesSyncOperationState.NEEDS_ATTENTION
    assert failed.recovery_required
    settled = await rig.executor.settle_attention(failed.operation_id)
    assert settled.state is NotesSyncOperationState.COMPLETED
    assert rig.binding() == rig.baseline, "the settle moved a baseline nothing proved"
    return failed.operation_id


async def test_a_write_closed_before_it_landed_runs_when_planned_again(
    rig: _Rig,
) -> None:
    request = rig.request()
    closed = await _fail_then_settle(rig, request)
    assert closed == request.operation_id

    again = await rig.executor.execute(request)

    assert again.state is NotesSyncOperationState.COMPLETED
    assert again.operation_id != closed, "the closed entry was reported instead"
    assert rig.target.writes == 1
    assert rig.both_sides_hold_the_edit()
    assert rig.binding() != rig.baseline


async def test_each_attempt_closed_unlanded_is_followed_by_a_new_one(rig: _Rig) -> None:
    request = rig.request()
    first = await _fail_then_settle(rig, request)
    second = await _fail_then_settle(rig, request)

    third = await rig.executor.execute(request)

    assert len({first, second, third.operation_id}) == 3
    assert third.state is NotesSyncOperationState.COMPLETED
    assert rig.target.writes == 1
    assert rig.both_sides_hold_the_edit()
    repeat = await rig.executor.execute(request)
    assert (repeat.operation_id, repeat.state) == (
        request.operation_id,
        NotesSyncOperationState.COMPLETED,
    )
    assert rig.target.writes == 1


@pytest.mark.parametrize("closed_by", ["its_own_run", "a_settle_after_it_landed"])
async def test_a_write_that_landed_is_never_written_again(
    rig: _Rig, closed_by: str
) -> None:
    request = rig.request()
    if closed_by == "its_own_run":
        assert (await rig.executor.execute(request)).state is (
            NotesSyncOperationState.COMPLETED
        )
    else:
        rig.notes.fail_memberships = 1
        failed = await rig.executor.execute(request)
        assert failed.state is NotesSyncOperationState.NEEDS_ATTENTION
        assert rig.target.writes == 1
        settled = await rig.executor.settle_attention(request.operation_id)
        assert settled.state is NotesSyncOperationState.COMPLETED
    assert rig.binding() != rig.baseline, "the landed write's baseline was not kept"

    again = await rig.executor.execute(request)

    assert (again.operation_id, again.state) == (
        request.operation_id,
        NotesSyncOperationState.COMPLETED,
    )
    assert rig.target.writes == 1
    assert rig.both_sides_hold_the_edit()


async def test_a_target_changed_after_the_failed_write_is_never_written(
    rig: _Rig,
) -> None:
    request = rig.request()
    await _fail_then_settle(rig, request)
    if rig.kind is NotesSyncActionKind.UPDATE_FILE:
        rig.files.snapshot = _file("edited by hand\n", inode=11)
        target_before = rig.files.snapshot
    else:
        rig.notes.snapshot = _note("edited in Notes\n", 5)
        target_before = rig.notes.snapshot

    again = await rig.executor.execute(request)

    assert (again.state, again.reason_code) == (
        NotesSyncOperationState.NEEDS_ATTENTION,
        "stale_observation",
    )
    assert rig.store.find_operation(again.operation_id) is None, "a retry was admitted"
    assert rig.target.writes == 0
    assert rig.target.snapshot is target_before
    assert rig.binding() == rig.baseline


async def test_a_retry_left_open_across_a_restart_is_written_once(rig: _Rig) -> None:
    request = rig.request()
    first = await _fail_then_settle(rig, request)
    rig.target.fail += 1
    retry = await rig.executor.execute(request)
    assert (retry.state, retry.recovery_required) == (
        NotesSyncOperationState.NEEDS_ATTENTION,
        True,
    )
    assert retry.operation_id != first

    rig.restart()

    assert rig.open_ids() == [retry.operation_id], "Recovery is not offered"
    settled = await rig.executor.settle_attention(retry.operation_id)
    assert settled.state is NotesSyncOperationState.COMPLETED
    assert rig.binding() == rig.baseline
    final = await rig.executor.execute(request)
    assert final.state is NotesSyncOperationState.COMPLETED
    assert final.operation_id not in {first, retry.operation_id}
    assert rig.target.writes == 1
    assert rig.both_sides_hold_the_edit()
    assert rig.open_ids() == []


@pytest.mark.parametrize("lookup", ["find_operation", "get_binding"])
async def test_a_failed_look_at_a_closed_entry_is_never_reported_completed(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, lookup: str
) -> None:
    """A database error while deciding holds the folder; it is never the
    closed entry's "completed" (which would publish up to date over a stale
    target) and nothing is admitted or written."""

    request = rig.request()
    closed = await _fail_then_settle(rig, request)
    real = getattr(rig.store, lookup)
    failed: list[str] = []

    def failing_once(*args, **kwargs):
        if not failed:
            failed.append(lookup)
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(rig.store, lookup, failing_once)

    held = await rig.executor.execute(request)

    assert failed == [lookup]
    assert (held.operation_id, held.state, held.recovery_required) == (
        closed,
        NotesSyncOperationState.NEEDS_ATTENTION,
        False,
    )
    assert held.reason_code == "executor_failed"
    assert rig.target.writes == 0
    assert rig.open_ids() == []
    assert rig.binding() == rig.baseline

    again = await rig.executor.execute(request)

    assert again.state is NotesSyncOperationState.COMPLETED
    assert again.operation_id != closed
    assert rig.target.writes == 1
    assert rig.both_sides_hold_the_edit()


async def test_a_closed_entry_whose_binding_is_gone_keeps_its_answer(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent binding is not a failed look: the completed answer stands,
    as before, and nothing is written."""

    request = rig.request()
    closed = await _fail_then_settle(rig, request)

    def absent(binding_id: str):
        raise NotesDeviceStateError("The requested sync binding does not exist.")

    monkeypatch.setattr(rig.store, "get_binding", absent)

    result = await rig.executor.execute(request)

    assert (result.operation_id, result.state) == (
        closed,
        NotesSyncOperationState.COMPLETED,
    )
    assert rig.target.writes == 0
