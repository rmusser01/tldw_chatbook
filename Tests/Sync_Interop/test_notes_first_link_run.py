"""First-link checkpoints may advance only on the admitted product and transport."""

from contextlib import contextmanager

import pytest

from Tests.Sync_Interop.test_notes_first_link_inventory import Enrollment
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.tldw_api.exceptions import APIResponseError
from tldw_chatbook.tldw_api.sync_schemas import (
    SyncV2NotesFirstLinkCapturePage,
    SyncV2NotesFirstLinkInventoryPage,
    SyncV2ProfileResponse,
)


class Home:
    def __init__(self):
        self.after_capture = None
        self.keys = []
        self.watermark = 0
        self.retired = {}
        self.held = 0
        self.next_id = "middle"
        self.observe = True
        self.owner = "account-101"
        self.untracked = 0
        self.failure = None
        self.on_profile = None

    @contextmanager
    def sync_client_for_principal(self, server, principal):
        assert (server, principal) == ("home", "alice")
        yield self

    async def get_sync_v2_profile(self, *, device_id):
        if self.on_profile:
            await self.on_profile()
        return SyncV2ProfileResponse(
            profile_bootstrapped=True,
            user_id=self.owner,
            active_dataset_id="ds",
            device=dict(registered=True, device_id=device_id, client_type="chatbook"),
            dataset=dict(
                dataset_id="ds",
                scope="personal",
                client_family="chatbook",
                default_personal=True,
                domains=["notes.note"],
            ),
            capabilities=dict(
                supported_adapter_versions={"notes.note": [1]},
                writable_adapter_versions={"notes.note": [1]},
            ),
        )

    async def capture_sync_v2_notes_first_link(
        self, *, dataset_id, device_id, after_note_id, limit
    ):
        self.keys.append(after_note_id)
        if self.after_capture:
            self.after_capture()
        return SyncV2NotesFirstLinkCapturePage(
            dataset_id=dataset_id,
            device_id=device_id,
            through_server_cursor=self.watermark,
            **self.retired,
            next_after_note_id=self.next_id,
            scan_complete=self.next_id is None,
            counts=dict(
                captured=0,
                projected=1 - self.held,
                held=self.held,
                divergent=0,
                trashed=0,
            ),
        )

    async def get_sync_v2_notes_first_link_inventory(
        self, *, dataset_id, device_id, offset, limit
    ):
        if self.failure:
            raise self.failure
        if not self.observe:
            raise PermissionError("revoked private device")
        return SyncV2NotesFirstLinkInventoryPage(
            dataset_id=dataset_id,
            device_id=device_id,
            through_server_cursor=self.watermark,
            **self.retired,
            next_offset=None,
            scan_complete=True,
            counts=dict(
                untracked=self.untracked, projected=0, divergent=0, held=0, trashed=0
            ),
        )


@pytest.fixture
def session(tmp_path):
    db = CharactersRAGDB(tmp_path / "source.db", client_id="fixture")
    source, profile = Home(), Enrollment()
    writer = NotesPublication(
        replica(db),
        device_id="device",
        client_provider=source,
        publication_allowed=lambda: True,
    )
    writer.attach_writer(last_server_sequence=0)
    service = ServerSyncService(None, client_provider=source, state_repository=profile)
    try:
        yield source, writer, profile, service
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_changed_enrollment_cannot_checkpoint_a_late_capture(session):
    source, writer, profile, service = session
    source.after_capture = lambda: profile.profile.update(updated_at="replacement")
    result = await service.run_notes_first_link(publication=writer, page_size=1)
    assert not result.complete and result.reason == "source_unavailable"
    profile.profile["updated_at"] = "initial"
    source.after_capture = None
    await service.run_notes_first_link(publication=writer, max_pages=1, page_size=1)
    assert source.keys == [None, None]


@pytest.mark.asyncio
async def test_publication_is_fenced_and_local_edits_are_captured_during_first_profile_request(
    session,
):
    source, writer, _, service = session
    ordinary = CharactersRAGDB(writer.db.db_path_str, client_id="fixture")
    try:
        ordinary.add_note("Existing", "before", note_id="existing")
    finally:
        ordinary.close_connection()
    writer.db.add_note("Queued", "body", note_id="queued")

    async def while_waiting():
        assert await writer.push_next() == "blocked"
        writer.db.update_note(
            "existing", {"content": "during preflight"}, expected_version=1
        )

    source.on_profile = while_waiting
    assert (
        await service.run_notes_first_link(publication=writer, max_pages=1, page_size=1)
    ).reason is None
    versions = (
        writer.db.get_connection()
        .execute(
            "SELECT local_version FROM note_sync_first_link_changes WHERE local_note_id=? ORDER BY local_version",
            ("existing",),
        )
        .fetchall()
    )
    assert [row[0] for row in versions] == [1, 2]


@pytest.mark.asyncio
async def test_capture_stops_on_held_nonmoving_and_regressing_pages(session):
    source, writer, _, service = session
    source.held = 1
    result = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    assert result.reason == "server_notes_require_review"
    source.held = 0
    source.watermark = 8
    assert (
        await service.run_notes_first_link(publication=writer, max_pages=1, page_size=1)
    ).reason is None
    invalid = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    assert invalid.reason == "invalid_capture_page"
    source.next_id = None
    source.watermark = 5
    regressed = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    assert regressed.reason == "frontier_regressed"
    assert source.keys == [None, None, "middle"]


@pytest.mark.asyncio
async def test_revocation_stops_resumed_local_work_and_invalid_budget_is_rejected(
    session,
):
    source, writer, _, service = session
    source.next_id = None
    for _ in range(4):
        result = await service.run_notes_first_link(
            publication=writer, max_pages=1, page_size=1
        )
        if result.phase == "local":
            break
    assert result.phase == "local"
    writer.db.add_note("private", "waiting", note_id="local")
    source.observe = False
    result = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert not result.complete and result.reason == "source_unavailable"
    assert (
        not writer.db.get_connection()
        .execute("SELECT 1 FROM note_sync_publish_intents")
        .fetchone()
    )
    with pytest.raises(ValueError):
        await service.run_notes_first_link(publication=writer, page_size=True)


@pytest.mark.asyncio
async def test_same_local_credential_cannot_resume_under_another_server_account(
    session,
):
    source, writer, _, service = session
    await service.run_notes_first_link(publication=writer, max_pages=1, page_size=1)
    source.owner = "different-account"
    result = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    assert not result.complete and result.reason == "source_unavailable"
    assert source.keys == [None]


@pytest.mark.asyncio
async def test_existing_owner_receipt_fences_an_older_home_before_capture(session):
    source, writer, _, service = session
    assert writer.replica.apply_note_envelope(envelope())["status"] == "applied"
    result = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert result.reason == "frontier_regressed"
    assert source.keys == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reconcile,retired", [(False, 8), (True, 7), (True, 8)])
async def test_purge_of_an_unread_tail_retargets_only_the_live_first_link(
    reconcile, retired, session, monkeypatch
):
    from unittest.mock import AsyncMock
    from Tests.Sync_Interop.test_notes_purge_store import SCOPE, barrier
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore
    from tldw_chatbook.Sync_Interop.notes_purge_sync import NotesPurgeSync

    source, writer, _, service = session
    source.watermark = 8
    step = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    assert step.frontier == 8 and step.remote_cursor == 0
    source.next_id = None
    source.watermark = 0
    source.retired = {"retired_through_server_cursor": retired}
    scope = dict(SCOPE, owner_id=source.owner)
    purges = NotesPurgeStore(writer, scope)
    purges.apply_barrier({**barrier(seq=1), "scope": scope})
    if reconcile:
        purges.mark_acked("p1", 1)
        purges.advance_watermark(0, 1)
    monkeypatch.setattr(NotesPurgeSync, "reconcile", AsyncMock(return_value=True))
    result = await service.run_notes_first_link(
        publication=writer, max_pages=1, page_size=1
    )
    if reconcile and retired == 8:
        assert result.phase == "remote" and result.frontier == result.remote_cursor == 0
    else:
        assert result.reason == "frontier_regressed" and result.frontier == 8


@pytest.mark.asyncio
async def test_purge_proof_cannot_cover_a_missing_surviving_local_receipt(
    session, monkeypatch
):
    from unittest.mock import AsyncMock
    from Tests.Sync_Interop.test_notes_purge_store import SCOPE, barrier
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore
    from tldw_chatbook.Sync_Interop.notes_purge_sync import NotesPurgeSync

    source, writer, _, service = session
    assert writer.replica.apply_note_envelope(envelope())["status"] == "applied"
    purges = NotesPurgeStore(writer, dict(SCOPE, owner_id=source.owner))
    older = barrier(items=[{"note_id": "removed", "incarnation_id": "old"}], seq=1)
    purges.apply_barrier({**older, "scope": dict(SCOPE, owner_id=source.owner)})
    purges.mark_acked("p1", 1)
    purges.advance_watermark(0, 1)
    source.retired = {"retired_through_server_cursor": 30}
    monkeypatch.setattr(NotesPurgeSync, "reconcile", AsyncMock(return_value=True))
    result = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert result.reason == "frontier_regressed" and source.keys == []


@pytest.mark.asyncio
async def test_fresh_library_finishes_at_the_live_frontier_after_all_notes_were_purged(
    session,
):
    source, writer, _, service = session
    source.next_id = None
    source.retired = {"retired_through_server_cursor": 12}
    result = await service.run_notes_first_link(publication=writer)
    assert result.complete and result.frontier == result.remote_cursor == 0


@pytest.mark.asyncio
async def test_untracked_server_row_restarts_capture_without_replacing_initial_cut(
    session,
):
    source, writer, _, service = session
    source.next_id = None
    for _ in range(8):
        state = await service.run_notes_first_link(publication=writer, max_pages=1)
        assert state.reason is None
        if state.phase == "catch_up":
            break
    assert state.phase == "catch_up"
    source.untracked = 1
    repairing = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert repairing.phase == "recapture" and repairing.frontier == 0
    source.untracked = 0
    result = await service.run_notes_first_link(publication=writer, max_pages=6)
    assert result.complete and result.frontier == 0
    assert source.keys == [None, None]


@pytest.mark.asyncio
async def test_home_ledger_pause_keeps_original_checkpoint_and_private_error_out_of_status(
    session,
):
    source, writer, _, service = session
    source.next_id = None
    await service.run_notes_first_link(publication=writer, max_pages=1)
    source.failure = APIResponseError(
        503,
        "sensitive detail",
        response_data={"detail": {"error_code": "notes_purge_recovery_unavailable"}},
    )
    held = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert held.reason == "notes_purge_recovery_unavailable" and not held.complete
    assert "sensitive" not in repr(held)
    assert source.keys == [None]
    source.failure = None
    assert (await service.run_notes_first_link(publication=writer)).complete


@pytest.mark.asyncio
@pytest.mark.parametrize("already_complete", [False, True])
async def test_late_untracked_row_cannot_be_sealed_or_reported_as_complete(
    session, already_complete
):
    source, writer, _, service = session
    source.next_id = None
    for _ in range(10):
        result = await service.run_notes_first_link(publication=writer, max_pages=1)
        if already_complete and result.complete:
            break
        if not already_complete:
            row = (
                writer.db.get_connection()
                .execute(
                    "SELECT phase,inventory_offset,catch_up_frontier FROM note_sync_first_links"
                )
                .fetchone()
            )
            if tuple(row) == ("catch_up", None, 0):
                break
    assert result.complete is already_complete
    source.untracked = 1
    resumed = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert not resumed.complete and resumed.phase == "recapture"


@pytest.mark.asyncio
async def test_local_stage_rolls_back_when_the_enrolled_profile_changes_before_commit(
    session,
):
    source, writer, profile, service = session
    source.next_id = None
    # This is an ordinary pre-enrollment row.
    ordinary = CharactersRAGDB(writer.db.db_path_str, client_id="fixture")
    try:
        ordinary.add_note("Private", "Original", note_id="existing")
    finally:
        ordinary.close_connection()
    for _ in range(4):
        marked = await service.run_notes_first_link(publication=writer, max_pages=1)
        if marked.phase == "local":
            break
    assert marked.phase == "local"
    conn = writer.db.get_connection()

    def switch_while_staging(statement):
        if "insert into note_sync_publish_objects" in statement.lower():
            profile.profile["updated_at"] = "new enrollment"

    conn.set_trace_callback(switch_while_staging)
    try:
        result = await service.run_notes_first_link(publication=writer, max_pages=1)
    finally:
        conn.set_trace_callback(None)
    assert result.reason == "source_unavailable"
    assert not conn.execute("SELECT 1 FROM note_sync_publish_objects").fetchone()
    assert not conn.execute("SELECT 1 FROM note_sync_publish_intents").fetchone()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["profile", "inventory"])
async def test_private_review_redacts_home_error_bodies(session, endpoint):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
        NotesRemoteHistoryError,
    )

    source, writer, _, service = session
    source.next_id = None
    source.watermark = 3
    result = await service.run_notes_first_link(publication=writer, max_pages=1)
    assert result.phase == "remote"
    store = NotesFirstLinkStore(writer)
    store.checkpoint(store.get(), review_object_id="same-id")
    error = APIResponseError(503, "sensitive server error")
    if endpoint == "profile":

        async def fail():
            raise error

        source.on_profile = fail
    else:
        source.failure = error
    with pytest.raises(NotesRemoteHistoryError, match="^notes_review_unavailable$"):
        await service.review_notes_first_link_collision(
            publication=writer, object_id="same-id"
        )
