"""Restart Copy at a durable owner checkpoint and retain the source."""

from dataclasses import replace

import pytest

from Tests.Research_Workspace.test_copy_models import LOCAL, SERVER, TIME
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.copy_models import (
    CopyOwnerRef,
    ResearchCopyConfirmation,
    ResearchCopyItem,
    ResearchCopyManifest,
    ResearchCopyStatus,
)
from tldw_chatbook.Research_Workspace.copy_receipts import (
    CopyItemStage,
    CopyReceiptFailure,
    ResearchCopyReceiptStore,
)
from tldw_chatbook.Research_Workspace.copy_service import (
    CopyOwnerActionError,
    CopySourceSnapshot,
    ResearchCopyService,
)


pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class ItemOwner:
    def __init__(self, ref, *, fail_once=False):
        self.ref = ref
        self.saved = {}
        self.calls = []
        self.fail_once = fail_once
        self.bump_source_revision = False

    async def inspect_source(self, ref):
        self.calls.append("read-source")
        captured = (
            replace(ref, version=ref.version + 1) if self.bump_source_revision else ref
        )
        return CopySourceSnapshot(captured, "synthetic body")

    async def create_destination(self, item, source, workspace, item_key):
        self.calls.append("create")
        assert workspace == self.ref and source.body == "synthetic body"
        self.saved.setdefault(
            item_key,
            CopyOwnerRef(
                workspace,
                item.source.kind,
                "created-" + item.source.owner_id,
                version=1,
            ),
        )
        return self.saved[item_key]

    async def associate_destination(self, item, destination):
        self.calls.append("associate")
        assert destination in self.saved.values()
        if self.fail_once and item.source.owner_id == "42":
            self.fail_once = False
            raise CopyOwnerActionError(
                CopyReceiptFailure.ASSOCIATION_FAILED, retryable=True
            )

    async def verify_destination(self, item, destination):
        self.calls.append("verify")
        return destination in self.saved.values()

    async def current_local_destination(self, target, *, require_link=True):
        return (
            target if target in self.saved.values() else replace(target, version=None)
        )


def scoped_copy_manifest(source=SERVER, destination=LOCAL):
    items = tuple(
        ResearchCopyItem(
            CopyOwnerRef(source, "artifact", owner_id, version=2), "copy_content"
        )
        for owner_id in ("41", "42")
    )
    return ResearchCopyManifest(source, destination, items, TIME)


async def test_copy_resumes_after_saved_owner_without_creating_a_duplicate(tmp_path):
    path = tmp_path / "workspaces.sqlite"
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL, fail_once=True)
    db = WorkspaceDB(path)
    try:
        store = ResearchCopyReceiptStore(db)
        coordinator = ResearchCopyService(
            store, lambda _item, _target: owner, assert_current=lambda _manifest: None
        )
        confirmation = ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        with pytest.raises(ValueError, match="Confirm"):
            await coordinator.execute_copy(
                manifest, replace(confirmation, confirmed=False)
            )
        assert store.get(manifest.transfer_id) is None
        partial = await coordinator.execute_copy(manifest, confirmation)
        assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
        assert [row.stage for row in partial.items] == [
            CopyItemStage.VERIFIED,
            CopyItemStage.DESTINATION_SAVED,
        ]
        assert owner.calls.count("create") == 2
    finally:
        db.close()

    reopened = WorkspaceDB(path)
    try:
        store = ResearchCopyReceiptStore(reopened)
        restarted = ResearchCopyService(
            store, lambda _item, _target: owner, assert_current=lambda _manifest: None
        )
        completed = await restarted.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert completed.status is ResearchCopyStatus.COMPLETED
        assert owner.calls.count("create") == 2
        assert len(owner.saved) == 2
        assert all(row.stage is CopyItemStage.VERIFIED for row in completed.items)
    finally:
        reopened.close()


async def test_copy_blocks_a_changed_source_before_any_destination_write(tmp_path):
    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    owner.bump_source_revision = True
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        result = await service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        assert result.status is ResearchCopyStatus.FAILED_TERMINAL
        assert all(
            row.failure is CopyReceiptFailure.SOURCE_CHANGED for row in result.items
        )
        assert owner.saved == {}
    finally:
        db.close()


async def test_copy_reports_checkpoints_and_stops_between_items(tmp_path):
    import asyncio

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    stop = asyncio.Event()
    checkpoints = []

    def observe(receipt):
        checkpoints.append(tuple(row.stage for row in receipt.items))
        if receipt.items[0].stage is CopyItemStage.VERIFIED:
            stop.set()
            raise RuntimeError("detached progress screen")

    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        partial = await service.execute_copy(
            manifest,
            ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True),
            cancel_event=stop,
            on_progress=observe,
        )
        assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
        assert checkpoints[-1][0] is CopyItemStage.VERIFIED
        assert len(owner.saved) == 1
        completed = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert completed.status is ResearchCopyStatus.COMPLETED
        assert owner.calls.count("create") == 2
    finally:
        db.close()


async def test_failed_server_acknowledgement_is_recorded_and_resumable(tmp_path):
    from types import SimpleNamespace

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest(LOCAL, SERVER)
    owner = ItemOwner(SERVER)

    class Migrations:
        lost = True

        async def begin(self, manifest, *, target_name):
            return SimpleNamespace(id="migration-1", status="open")

        async def ack_item(self, manifest, item):
            if self.lost:
                raise TimeoutError("no reply")

        async def finalize(self, manifest):
            return SimpleNamespace(id="migration-1", status="finalized")

    migrations = Migrations()
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
            migrations=migrations,
        )
        partial = await service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
        assert {(row.stage, row.failure, row.retryable) for row in partial.items} == {
            (CopyItemStage.VERIFIED, CopyReceiptFailure.SERVER_MIGRATION_FAILED, True)
        }
        migrations.lost = False
        done = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert done.status is ResearchCopyStatus.COMPLETED
        assert owner.calls.count("create") == 2
    finally:
        db.close()


async def test_confirming_again_retries_a_copy_that_failed_for_good(tmp_path):
    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    owner.bump_source_revision = True
    confirmation = ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        failed = await service.execute_copy(manifest, confirmation)
        assert failed.status is ResearchCopyStatus.FAILED_TERMINAL
        resumed = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert resumed.status is ResearchCopyStatus.FAILED_TERMINAL
        owner.bump_source_revision = False
        done = await service.execute_copy(manifest, confirmation)
        assert done.status is ResearchCopyStatus.COMPLETED
        assert await service.execute_copy(manifest, confirmation) == done
        assert owner.calls.count("create") == 2
    finally:
        db.close()


async def test_cancelling_during_an_item_releases_the_receipt(tmp_path):
    import asyncio

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    associate, waiting = owner.associate_destination, asyncio.Event()

    async def hang(item, destination):
        waiting.set()
        await asyncio.Event().wait()

    owner.associate_destination = hang
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        task = asyncio.create_task(
            service.execute_copy(
                manifest,
                ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True),
            )
        )
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        owner.associate_destination = associate
        done = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert done.status is ResearchCopyStatus.COMPLETED
        assert owner.calls.count("create") == 2
    finally:
        db.close()


async def test_confirming_again_replaces_a_copy_that_no_longer_verifies(tmp_path):
    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    verify, checked = owner.verify_destination, []

    async def first_is_gone(item, destination):
        checked.append(item)
        return item != checked[0] and await verify(item, destination)

    owner.verify_destination = first_is_gone
    confirmation = ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        partial = await service.execute_copy(manifest, confirmation)
        assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
        created = owner.calls.count("create")
        owner.verify_destination = verify
        done = await service.execute_copy(manifest, confirmation)
        assert done.status is ResearchCopyStatus.COMPLETED
        # Only the missing copy is made again.
        assert owner.calls.count("create") == created + 1
    finally:
        db.close()


@pytest.mark.parametrize("error", ["sign-in", "database"])
async def test_a_sign_in_or_database_lock_leaves_the_copy_resumable(tmp_path, error):
    import sqlite3

    from tldw_chatbook.tldw_api.exceptions import AuthenticationError

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)
    create = owner.create_destination
    failure = (
        AuthenticationError("Session expired")
        if error == "sign-in"
        else sqlite3.OperationalError("database is locked")
    )

    async def fails(*_args):
        raise failure

    owner.create_destination = fails
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        stopped = await service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        assert stopped.items[0].retryable
        owner.create_destination = create
        done = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert done.status is ResearchCopyStatus.COMPLETED
    finally:
        db.close()


@pytest.mark.parametrize("kind", ["note", "artifact"])
async def test_an_edited_earlier_copy_is_reported_as_a_changed_destination(
    tmp_path, kind
):
    from tldw_chatbook.Chatbooks.local_chatbook_service import ChatbookRevisionConflict
    from tldw_chatbook.Research_Workspace.quick_notes import ResearchNoteConflictError

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest()
    owner = ItemOwner(LOCAL)

    async def edited(*_args):
        raise (
            ResearchNoteConflictError(LOCAL, "note-1")
            if kind == "note"
            else ChatbookRevisionConflict("The saved Copy artifact changed")
        )

    owner.create_destination = edited
    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
        )
        failed = await service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        assert failed.items[0].failure is CopyReceiptFailure.DESTINATION_CHANGED
        assert not failed.items[0].retryable
    finally:
        db.close()


async def test_a_verified_server_item_only_repeats_its_acknowledgement(tmp_path):
    from types import SimpleNamespace

    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    manifest = scoped_copy_manifest(LOCAL, SERVER)
    owner = ItemOwner(SERVER)
    replies = [None, TimeoutError("no reply")]
    accepted = []

    class Migrations:
        async def begin(self, manifest, *, target_name):
            return SimpleNamespace(id="migration-1", status="open")

        async def ack_item(self, manifest, item):
            if replies and (error := replies.pop(0)):
                raise error
            accepted.append(item.item.source.owner_id)

        async def finalize(self, manifest):
            return SimpleNamespace(id="migration-1", status="finalized")

    try:
        service = ResearchCopyService(
            ResearchCopyReceiptStore(db),
            lambda _item, _target: owner,
            assert_current=lambda _manifest: None,
            migrations=Migrations(),
        )
        partial = await service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
        owner.saved.clear()  # Someone edited both copies on the Server since.
        done = await service.resume_copy(manifest.transfer_id, workspace=LOCAL)
        assert done.status is ResearchCopyStatus.COMPLETED
        assert done.server_migration_finalized
        assert accepted == ["41", "41", "42"]
        assert owner.calls.count("create") == 2
    finally:
        db.close()
