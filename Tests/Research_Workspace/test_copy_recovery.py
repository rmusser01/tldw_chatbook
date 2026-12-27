"""A Copy that stopped part way finishes without losing or doubling an item."""

import asyncio
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from Tests.Research_Workspace.test_copy_adapters import ArtifactServer
from Tests.Research_Workspace.test_copy_models import LOCAL, SERVER
from Tests.Research_Workspace.test_local_studio import local_studio as local_studio
from Tests.Research_Workspace.test_workspace_reimport import local_notes as local_notes
from tldw_chatbook.Research_Workspace.copy_manifest import ResearchCopyCandidate
from tldw_chatbook.Research_Workspace.copy_models import (
    CopyConflictChoice,
    CopyOwnerRef,
    CopyReason,
    CopyTreatment,
    ResearchCopyConfirmation,
    ResearchCopyItem,
    ResearchCopyManifest,
    ResearchCopyStatus,
)
from tldw_chatbook.Research_Workspace.copy_receipts import (
    CopyItemStage,
    CopyReceiptConflict,
    CopyReceiptFailure,
)
from tldw_chatbook.Research_Workspace.copy_workspace import ResearchWorkspaceCopy
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Research_Workspace.quick_notes import (
    ResearchNotePageRequest,
    ResearchNoteSaveRequest,
    ResearchQuickNote,
)
from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _Server(ArtifactServer):
    """Hold reports to copy, and count how often the whole list is read."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def add(self, *owner_ids):
        for owner_id in owner_ids:
            self.records[owner_id] = {
                "id": owner_id,
                "workspace_id": SERVER.workspace_id,
                "artifact_type": "report",
                "status": "complete",
                "title": f"Report {owner_id}",
                "content": f"Body {owner_id}",
                "version": 1,
            }

    async def list_workspace_artifacts(self, workspace_id):
        self.reads += 1
        return await super().list_workspace_artifacts(workspace_id)


@pytest.fixture
def copies(local_studio, monkeypatch):
    registry = local_studio.registry
    registry.create_workspace(workspace_id=LOCAL.workspace_id, name="Destination")
    server = _Server()
    workspace = ResearchWorkspaceCopy(
        LocalResearchWorkspaceAdapter(registry),
        SimpleNamespace(copy_client=lambda _ref: server),
        registry,
        local_studio.artifacts,
    )

    async def candidates(ref):
        assert ref == SERVER
        return tuple(
            ResearchCopyCandidate(CopyOwnerRef(ref, "artifact", key, row["version"]))
            for key, row in server.records.items()
        )

    monkeypatch.setattr(workspace, "candidates", candidates)

    async def confirm(manifest):
        return await workspace.service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, True)
        )

    async def saved():
        return {
            row["id"]: (row["name"], row["metadata"]["content"])
            for row in await local_studio.artifacts.list_chatbooks()
        }

    def fail_link(error, title="Report 42"):
        """Fail the first attempt to put this item in the workspace."""
        link, failed = registry.link_membership, []

        def once(*args, **kwargs):
            if kwargs.get("title") == title and not failed:
                failed.append(True)
                raise error
            return link(*args, **kwargs)

        monkeypatch.setattr(registry, "link_membership", once)

    return SimpleNamespace(
        workspace=workspace,
        service=workspace.service,
        server=server,
        registry=registry,
        books=local_studio.artifacts,
        studio=local_studio.adapter,
        confirm=confirm,
        saved=saved,
        fail_link=fail_link,
    )


async def test_an_edited_copy_does_not_block_the_items_that_are_left(copies):
    copies.server.add("41", "42")
    copies.fail_link(TimeoutError())
    partial = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    assert partial.status is ResearchCopyStatus.PARTIALLY_COMPLETED
    first = partial.items[0].destination.owner_id
    record = await copies.books.get_chatbook(first)
    await copies.books.update_chatbook(
        first, metadata={**record["metadata"], "content": "My edit"}
    )

    done = await copies.service.resume_copy(
        partial.manifest.transfer_id, workspace=LOCAL
    )

    assert done.status is ResearchCopyStatus.COMPLETED
    assert sorted((await copies.saved()).values()) == [
        ("Report 41", "My edit"),
        ("Report 42", "Body 42"),
    ]


async def test_a_locked_database_while_linking_leaves_the_item_resumable(copies):
    copies.server.add("41", "42")
    locked = WorkspaceRegistryServiceError("The workspace link could not be saved")
    locked.__cause__ = sqlite3.OperationalError("database is locked")
    copies.fail_link(locked)
    partial = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    assert partial.items[1].failure is CopyReceiptFailure.ASSOCIATION_FAILED
    assert partial.items[1].retryable

    done = await copies.service.resume_copy(
        partial.manifest.transfer_id, workspace=LOCAL
    )

    assert done.status is ResearchCopyStatus.COMPLETED
    assert len(await copies.saved()) == 2


async def _keep_first_and_confirm(copies, *, second_was_removed=False):
    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)
    first, second = preview.items
    assert first.reason is CopyReason.CHOOSE_CONFLICT
    assert second.actionable
    assert (second.destination is not None) is second_was_removed
    manifest = await copies.workspace.preflight_copy(
        SERVER,
        LOCAL,
        (
            ResearchCopyCandidate(
                first.source,
                destination=first.destination,
                conflict=CopyConflictChoice.KEEP_DESTINATION,
            ),
            ResearchCopyCandidate(
                second.source,
                destination=second.destination,
                conflict=second.conflict,
            ),
        ),
    )
    return await copies.confirm(manifest)


@pytest.mark.parametrize("source_edited", [False, True])
async def test_a_new_copy_finishes_an_item_saved_by_an_earlier_one(
    copies, source_edited
):
    copies.server.add("41", "42")
    copies.fail_link(RuntimeError("not a passing problem"))
    partial = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    assert not partial.items[1].retryable
    left = partial.items[1].destination.owner_id
    assert not copies.registry.get_item_memberships("chatbook", left)
    if source_edited:
        copies.server.records["42"].update(content="Newer body", version=2)

    done = await _keep_first_and_confirm(copies)

    assert done.manifest.transfer_id != partial.manifest.transfer_id
    assert done.status is ResearchCopyStatus.COMPLETED
    assert done.items[1].destination.owner_id == left
    assert sorted((await copies.saved()).values()) == [
        ("Report 41", "Body 41"),
        ("Report 42", "Newer body" if source_edited else "Body 42"),
    ]
    listed = (await copies.studio.list_outputs(LOCAL)).items
    assert left in {output.owner_id for output in listed}


async def test_an_unfinished_copy_the_user_edited_is_offered_as_a_conflict(copies):
    copies.server.add("42")
    copies.fail_link(RuntimeError("not a passing problem"))
    partial = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    left = partial.items[0].destination.owner_id
    record = await copies.books.get_chatbook(left)
    await copies.books.update_chatbook(
        left, metadata={**record["metadata"], "content": "My edit"}
    )

    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)

    assert preview.items[0].reason is CopyReason.CHOOSE_CONFLICT
    assert preview.items[0].destination.owner_id == left
    assert (await copies.saved())[left] == ("Report 42", "My edit")


@pytest.mark.parametrize("copy_edited", [False, True])
async def test_copying_as_new_again_finishes_the_unfinished_new_copy(
    copies, copy_edited
):
    async def copy_41_as_new():
        preview = await copies.workspace.preflight_copy(SERVER, LOCAL)
        assert preview.items[0].reason is CopyReason.CHOOSE_CONFLICT
        manifest = await copies.workspace.preflight_copy(
            SERVER,
            LOCAL,
            (
                ResearchCopyCandidate(
                    preview.items[0].source,
                    destination=preview.items[0].destination,
                    conflict=CopyConflictChoice.COPY_AS_NEW,
                ),
                *(ResearchCopyCandidate(item.source) for item in preview.items[1:]),
            ),
        )
        shown = preview.items[0].destination.owner_id
        return shown, await copies.confirm(manifest)

    copies.server.add("41")
    first = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    kept = first.items[0].destination.owner_id
    copies.fail_link(RuntimeError("not a passing problem"), title="Report 41")
    shown, stopped = await copy_41_as_new()
    left = stopped.items[0].destination.owner_id
    assert shown == kept != left
    assert stopped.items[0].stage is CopyItemStage.DESTINATION_SAVED
    if copy_edited:
        record = await copies.books.get_chatbook(left)
        await copies.books.update_chatbook(
            left, metadata={**record["metadata"], "content": "My edit"}
        )
    copies.server.add("42")

    shown, done = await copy_41_as_new()

    assert done.status is ResearchCopyStatus.COMPLETED
    made = done.items[0].destination.owner_id
    saved = await copies.saved()
    if copy_edited:
        assert shown == left
        assert made not in {kept, left}
        assert saved[left] == ("Report 41", "My edit")
    else:
        assert shown == kept
        assert made == left
    assert len(saved) == (4 if copy_edited else 3)
    # The unfinished copy is settled now, so the next Copy asks about the new one.
    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)
    assert preview.items[0].destination.owner_id == made


async def test_a_new_copy_finishes_a_note_saved_by_an_earlier_one(
    local_notes, monkeypatch
):
    local, registry = local_notes
    registry.create_workspace(workspace_id=LOCAL.workspace_id, name="Destination")
    rows = {
        "1": ResearchQuickNote(SERVER, "1", "Field note", "Body", 1),
    }

    async def get_note(ref, note_id):
        return rows[note_id]

    workspace = ResearchWorkspaceCopy(
        local,
        SimpleNamespace(copy_client=lambda _ref: object(), get_note=get_note),
        registry,
        None,
    )

    async def candidates(ref):
        return tuple(
            ResearchCopyCandidate(CopyOwnerRef(ref, "note", row.note_id, row.version))
            for row in rows.values()
        )

    monkeypatch.setattr(workspace, "candidates", candidates)

    async def confirm():
        manifest = await workspace.preflight_copy(SERVER, LOCAL)
        assert manifest.items[0].actionable, manifest.items[0].reason
        return await workspace.service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, True)
        )

    with monkeypatch.context() as patch:

        async def stop(*_args):
            raise RuntimeError("not a passing problem")

        patch.setattr(workspace.notes, "associate_destination", stop)
        failed = await confirm()
    assert failed.items[0].stage is CopyItemStage.DESTINATION_SAVED
    rows["1"] = ResearchQuickNote(SERVER, "1", "Field note", "Newer body", 2)

    done = await confirm()

    assert done.status is ResearchCopyStatus.COMPLETED
    [note] = (await local.list_notes(LOCAL, ResearchNotePageRequest())).items
    assert note.note_id == failed.items[0].destination.owner_id
    assert note.content == "Newer body"
    # From here on the note is a finished copy, and an edit to it is a conflict.
    await local.save_note(
        LOCAL,
        ResearchNoteSaveRequest(
            title="Field note",
            content="My edit",
            note_id=note.note_id,
            expected_version=note.version,
        ),
    )
    preview = await workspace.preflight_copy(SERVER, LOCAL)
    assert preview.items[0].reason is CopyReason.CHOOSE_CONFLICT


async def test_an_old_copy_is_still_found_after_many_later_ones(copies):
    copies.server.add("41")
    first = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    for number in range(21):
        later = CopyOwnerRef(SERVER, "artifact", f"later-{number}", 1)
        manifest = ResearchCopyManifest(
            SERVER,
            LOCAL,
            (ResearchCopyItem(later, CopyTreatment.CONTENT),),
            first.manifest.created_at,
        )
        copies.service.receipts.create_from_manifest(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, True)
        )
    # Stand in for running them: only their order and status matter here.
    with copies.registry.db.transaction(immediate=True) as conn:
        conn.execute(
            """UPDATE research_copy_operations
               SET status = 'completed', updated_at = updated_at + 60
               WHERE transfer_id <> ?""",
            (first.manifest.transfer_id,),
        )

    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)

    assert preview.items[0].reason is CopyReason.CHOOSE_CONFLICT
    assert preview.items[0].destination == first.items[0].destination


async def test_an_unexpected_error_lets_the_copy_resume_at_once(copies, monkeypatch):
    copies.server.add("41", "42")
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    with monkeypatch.context() as patch:

        def broken(*_args, **_kwargs):
            raise RuntimeError("the receipt could not be written")

        patch.setattr(copies.service.receipts, "renew", broken)
        with pytest.raises(RuntimeError):
            await copies.confirm(manifest)

    done = await copies.service.resume_copy(manifest.transfer_id, workspace=LOCAL)

    assert done.status is ResearchCopyStatus.COMPLETED


async def test_cancelling_while_the_lease_is_taken_gives_it_back(copies, monkeypatch):
    copies.server.add("41")
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    receipts, started = copies.service.receipts, asyncio.Event()
    loop, claim = asyncio.get_running_loop(), receipts.claim
    taken = threading.Event()

    def slow(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        time.sleep(0.2)
        try:
            return claim(*args, **kwargs)
        finally:
            taken.set()

    with monkeypatch.context() as patch:
        patch.setattr(receipts, "claim", slow)
        task = asyncio.create_task(copies.confirm(manifest))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The thread takes the lease even though its caller is gone.
        assert await asyncio.to_thread(taken.wait, 30)

    done = await copies.service.resume_copy(manifest.transfer_id, workspace=LOCAL)
    assert done.status is ResearchCopyStatus.COMPLETED


async def test_a_copy_another_worker_runs_is_left_alone(copies):
    copies.server.add("41")
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    receipts = copies.service.receipts
    stored = receipts.create_from_manifest(
        manifest, ResearchCopyConfirmation(manifest.manifest_hash, True)
    )
    running = receipts.claim(manifest.transfer_id, expected_revision=stored.revision)
    with pytest.raises(CopyReceiptConflict):
        await copies.service.resume_copy(manifest.transfer_id, workspace=LOCAL)
    assert receipts.get(manifest.transfer_id) == running


async def test_the_server_list_is_read_once_per_step_whatever_the_item_count(copies):
    copies.server.add(*(str(number) for number in range(6)))
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    assert copies.server.reads == 1
    done = await copies.confirm(manifest)
    assert done.status is ResearchCopyStatus.COMPLETED
    assert copies.server.reads == 2


async def test_a_source_edited_after_the_preview_is_still_refused(copies):
    copies.server.add("41")
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    copies.server.records["41"].update(content="Changed", version=2)
    refused = await copies.confirm(manifest)
    assert refused.items[0].failure is CopyReceiptFailure.SOURCE_CHANGED
    assert await copies.saved() == {}


async def test_receipts_keep_the_titles_the_user_reviewed(copies):
    copies.server.add("41")
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    assert manifest.title_of(manifest.items[0]) == "Report 41"
    await copies.confirm(manifest)
    [stored] = await copies.workspace.list_history(LOCAL)
    assert stored.manifest.title_of(stored.items[0].item) == "Report 41"


async def _stop_after_the_first(copies):
    """Confirm a Copy and stop it once its first item is verified."""
    manifest = await copies.workspace.preflight_copy(SERVER, LOCAL)
    stop = asyncio.Event()

    def observe(receipt):
        if any(row.stage is CopyItemStage.VERIFIED for row in receipt.items):
            stop.set()

    stopped = await copies.service.execute_copy(
        manifest,
        ResearchCopyConfirmation(manifest.manifest_hash, True),
        cancel_event=stop,
        on_progress=observe,
    )
    assert [row.stage for row in stopped.items] == [
        CopyItemStage.VERIFIED,
        CopyItemStage.PLANNED,
    ]
    return stopped


@pytest.mark.parametrize("since", ["nothing", "copy edited", "source edited"])
async def test_resuming_an_older_copy_accepts_what_a_newer_one_delivered(copies, since):
    copies.server.add("41", "42")
    stopped = await _stop_after_the_first(copies)
    newer = await _keep_first_and_confirm(copies)
    delivered = newer.items[1].destination.owner_id
    if since == "copy edited":
        record = await copies.books.get_chatbook(delivered)
        await copies.books.update_chatbook(
            delivered, metadata={**record["metadata"], "content": "My edit"}
        )
    elif since == "source edited":
        copies.server.records["42"].update(content="Newer body", version=2)
    before = await copies.saved()

    done = await copies.service.resume_copy(
        stopped.manifest.transfer_id, workspace=LOCAL
    )

    assert done.status is ResearchCopyStatus.COMPLETED
    assert done.items[1].destination.owner_id == delivered
    assert await copies.saved() == before and len(before) == 2
    assert len((await copies.studio.list_outputs(LOCAL)).items) == 2


async def test_a_copy_the_user_removed_is_made_again_once_without_asking(copies):
    copies.server.add("41", "42")
    first = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    for row in first.items:
        await copies.books.delete_chatbook(row.destination.owner_id)

    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)
    assert all(item.actionable for item in preview.items)
    assert preview.transfer_id != first.manifest.transfer_id
    stopped = await _stop_after_the_first(copies)
    newer = await _keep_first_and_confirm(copies, second_was_removed=True)
    done = await copies.service.resume_copy(
        stopped.manifest.transfer_id, workspace=LOCAL
    )

    assert newer.status is done.status is ResearchCopyStatus.COMPLETED
    assert sorted((await copies.saved()).values()) == [
        ("Report 41", "Body 41"),
        ("Report 42", "Body 42"),
    ]


async def test_an_older_copy_that_is_still_there_is_offered_as_the_conflict(copies):
    copies.server.add("41")
    first = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)
    second = await copies.confirm(
        await copies.workspace.preflight_copy(
            SERVER,
            LOCAL,
            (
                ResearchCopyCandidate(
                    preview.items[0].source,
                    destination=preview.items[0].destination,
                    conflict=CopyConflictChoice.COPY_AS_NEW,
                ),
            ),
        )
    )
    await copies.books.delete_chatbook(second.items[0].destination.owner_id)

    preview = await copies.workspace.preflight_copy(SERVER, LOCAL)

    assert preview.items[0].reason is CopyReason.CHOOSE_CONFLICT
    assert preview.items[0].destination == first.items[0].destination


async def test_a_failed_copy_works_again_after_its_leftover_is_deleted(copies):
    copies.server.add("42")
    copies.fail_link(RuntimeError("not a passing problem"))
    failed = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    assert failed.status is ResearchCopyStatus.FAILED_TERMINAL
    await copies.books.delete_chatbook(failed.items[0].destination.owner_id)

    done = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))

    assert done.manifest.transfer_id == failed.manifest.transfer_id
    assert done.status is ResearchCopyStatus.COMPLETED
    assert list((await copies.saved()).values()) == [("Report 42", "Body 42")]


@pytest.mark.parametrize("retryable", [False, True])
@pytest.mark.parametrize("source_edited", [False, True])
async def test_the_old_receipt_completes_after_a_newer_copy_took_its_item_over(
    copies, source_edited, retryable
):
    copies.server.add("41", "42")
    copies.fail_link(TimeoutError() if retryable else RuntimeError("for good"))
    partial = await copies.confirm(await copies.workspace.preflight_copy(SERVER, LOCAL))
    left = partial.items[1].destination
    assert partial.items[1].retryable is retryable
    if source_edited:
        copies.server.records["42"].update(content="Newer body", version=2)
    newer = await _keep_first_and_confirm(copies)
    assert newer.items[1].destination.owner_id == left.owner_id

    done = await copies.service.resume_copy(
        partial.manifest.transfer_id, workspace=LOCAL
    )

    assert done.status is ResearchCopyStatus.COMPLETED
    assert done.items[1].destination == newer.items[1].destination
    assert len(await copies.saved()) == 2
    assert len((await copies.studio.list_outputs(LOCAL)).items) == 2


@pytest.fixture
def note_copies(local_notes, monkeypatch):
    """Copy Server notes into real Local Notes."""
    local, registry = local_notes
    registry.create_workspace(workspace_id=LOCAL.workspace_id, name="Destination")
    rows = {
        key: ResearchQuickNote(SERVER, key, f"Note {key}", f"Body {key}", 1)
        for key in ("1", "2")
    }

    async def get_note(_ref, note_id):
        return rows[note_id]

    async def candidates(ref):
        return tuple(
            ResearchCopyCandidate(CopyOwnerRef(ref, "note", row.note_id, row.version))
            for row in rows.values()
        )

    workspace = ResearchWorkspaceCopy(
        local,
        SimpleNamespace(copy_client=lambda _ref: object(), get_note=get_note),
        registry,
        None,
    )
    monkeypatch.setattr(workspace, "candidates", candidates)

    async def confirm(manifest):
        return await workspace.service.execute_copy(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, True)
        )

    async def saved():
        page = await local.list_notes(LOCAL, ResearchNotePageRequest())
        return sorted((row.title, row.content) for row in page.items)

    return SimpleNamespace(
        workspace=workspace,
        service=workspace.service,
        local=local,
        rows=rows,
        confirm=confirm,
        saved=saved,
    )


async def test_resuming_an_older_copy_accepts_a_note_a_newer_one_delivered(note_copies):
    stopped = await _stop_after_the_first(note_copies)
    await _keep_first_and_confirm(note_copies)

    done = await note_copies.service.resume_copy(
        stopped.manifest.transfer_id, workspace=LOCAL
    )

    assert done.status is ResearchCopyStatus.COMPLETED
    assert await note_copies.saved() == [("Note 1", "Body 1"), ("Note 2", "Body 2")]


async def test_a_failed_copy_works_again_after_its_leftover_note_is_deleted(
    note_copies, monkeypatch
):
    del note_copies.rows["2"]
    preflight, notes = note_copies.workspace.preflight_copy, note_copies.workspace.notes

    async def stop(*_args):
        raise RuntimeError("not a passing problem")

    # The second time round, the note that took the first one's place goes as well.
    for _ in range(2):
        with monkeypatch.context() as patch:
            patch.setattr(notes, "associate_destination", stop)
            failed = await note_copies.confirm(await preflight(SERVER, LOCAL))
        assert failed.status is ResearchCopyStatus.FAILED_TERMINAL
        left = failed.items[0].destination
        await note_copies.local.delete_note(
            LOCAL, left.owner_id, expected_version=left.version
        )

    done = await note_copies.confirm(await preflight(SERVER, LOCAL))

    assert done.manifest.transfer_id == failed.manifest.transfer_id
    assert done.status is ResearchCopyStatus.COMPLETED
    assert await note_copies.saved() == [("Note 1", "Body 1")]
