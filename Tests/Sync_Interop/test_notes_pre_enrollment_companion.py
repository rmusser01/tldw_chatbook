"""A populated server Notes library meets an empty or independently populated Chatbook."""

from contextlib import closing, contextmanager
import sqlite3

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.tldw_api import SyncV2ProfileBootstrapRequest


TITLE = "Café 筆記"
OLD = "# 既存の下書き\n\n[Markdown](https://example.test/)  \n"
EDITED = OLD + "\n> Server edit\n"
RETURNED = EDITED + "\n\tChatbook edit  \n"


def server_row(client, note_id):
    """Observe the complete physical source row independently of the Sync ledger."""
    uri = (client.storage / "notes.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        return dict(db.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone())


async def enroll(client, *, trashed=False):
    seed = {"title": TITLE, "content": OLD, "trashed": trashed}
    note_id = client.request_server({"seed_pre_enrollment_note": seed})["note_id"]
    before = server_row(client, note_id)
    assert (before["version"], before["deleted"]) == (3 if trashed else 2, int(trashed))
    dataset, device = await bootstrap(client, "first-link")
    assert server_row(client, note_id) == before
    return note_id, dataset, device


async def bootstrap(client, profile_id):
    profile = await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_name=profile_id,
            client_profile_id=profile_id,
            requested_domains=["notes.note"],
        )
    )
    return profile.active_dataset_id, profile.device.device_id


async def pull(client, dataset, device):
    return await client.pull_sync_v2_envelopes(
        dataset_id=dataset,
        device_id=device,
        cursor="0",
        include_own_changes=True,
        domains=["notes.note"],
    )


@contextmanager
def local_owner(path, client, dataset, device):
    db = CharactersRAGDB(path, client_id=device)
    try:
        replica = NotesReplicaRepository(
            db,
            server_profile_id="companion",
            authenticated_principal_id="101",
            dataset_id=dataset,
        )

        class Pinned:
            @contextmanager
            def sync_client_for_principal(self, server, principal):
                assert (server, principal) == ("companion", "101")
                yield client

        writer = NotesPublication(
            replica,
            device_id=device,
            client_provider=Pinned(),
            publication_allowed=lambda: True,
        )
        yield db, replica, writer
    finally:
        db.close_connection()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pre_enrollment_edit_roundtrips_and_same_id_requires_review(
    tmp_path, companion_client
):
    client = companion_client
    note, dataset, device = await enroll(client)

    def edit(version, content, expected_status=200):
        return client.request_server(
            {
                "method": "PUT",
                "url": f"/api/v1/notes/{note}",
                "headers": {"expected-version": str(version)},
                "json": {"content": content},
            },
            expected_status=expected_status,
        )

    edit(2, EDITED)
    source = server_row(client, note)
    assert (source["version"], source["content"]) == (3, EDITED)
    history = await pull(client, dataset, device)
    assert [
        (e.object_id, e.object_revision, e.payload["content"])
        for e in history.envelopes
    ] == [
        (note, 2, OLD),
        (note, 3, EDITED),
    ]
    assert (
        history.envelopes[0].routing_metadata["source"] == "notes-provenance-bootstrap"
    )
    with local_owner(tmp_path / "blank.db", client, dataset, device) as (
        db,
        replica,
        _,
    ):
        for event in history.envelopes:
            assert replica.apply_note_envelope(event)["status"] == "applied"
        assert db.get_note_by_id(note)["content"] == EDITED

    with local_owner(tmp_path / "blank.db", client, dataset, device) as (
        db,
        replica,
        writer,
    ):
        replay = await pull(client, dataset, device)
        assert replay.envelopes == history.envelopes
        for event in replay.envelopes:
            assert replica.apply_note_envelope(event)["status"] == "noop"
        assert server_row(client, note) == source
        writer.attach_writer(last_server_sequence=0)
        db.update_note(
            note,
            {"content": RETURNED},
            expected_version=db.get_note_by_id(note)["version"],
        )
        assert await writer.push_next() == "accepted"
        assert await writer.push_next() == "idle"
        updated = server_row(client, note)
        assert (updated["version"], updated["content"]) == (4, RETURNED)
        edit(2, "Stale edit", expected_status=409)
        assert server_row(client, note) == updated
        final = await pull(client, dataset, device)
        assert [e.object_revision for e in final.envelopes] == [2, 3, 4]
        assert final.envelopes[-1].base_object_revision == 3
        assert replica.apply_note_envelope(final.envelopes[-1])["status"] == "noop"

    collision_path = tmp_path / "collision.db"
    legacy = CharactersRAGDB(collision_path, client_id="local-only")
    try:
        legacy.add_note(TITLE, RETURNED, note_id=note)
    finally:
        legacy.close_connection()
    same_dataset, another_device = await bootstrap(client, "independent-library")
    assert same_dataset == dataset and another_device != device
    other = await pull(client, same_dataset, another_device)
    assert other.envelopes == final.envelopes
    with local_owner(collision_path, client, dataset, another_device) as (
        db,
        replica,
        writer,
    ):
        writer.attach_writer(last_server_sequence=0)
        assert (
            replica.apply_note_envelope(other.envelopes[0])["conflict_type"]
            == "note_identity_collision"
        )
        frontier = int(other.next_cursor)
        review = NotesCollisionReview(
            writer,
            review_allowed=lambda tip, cursor: (
                tip == other.envelopes[-1] and cursor == frontier
            ),
        )
        pending = review.open(other.envelopes, frontier=frontier)
        assert "adopt" in pending["choices"]
        review.confirm(
            pending["review_id"], other.envelopes, choice="adopt", frontier=frontier
        )
        for event in other.envelopes:
            assert replica.apply_note_envelope(event)["status"] == "noop"
        assert db.get_note_by_id(note)["version"] == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pre_enrollment_trash_capture_is_repeatable_and_restorable(
    tmp_path, companion_client
):
    client = companion_client
    note, dataset, device = await enroll(client, trashed=True)
    before = server_row(client, note)

    async def capture():
        return await client.capture_sync_v2_notes_first_link(
            dataset_id=dataset, device_id=device, limit=10
        )

    first = await capture()
    assert first.scan_complete and first.next_after_note_id is None
    assert (first.counts.captured, first.counts.trashed) == (1, 1)
    assert server_row(client, note) == before
    history = await pull(client, dataset, device)
    tombstone = history.envelopes[-1]
    assert (tombstone.object_id, tombstone.operation, tombstone.object_revision) == (
        note,
        "tombstone",
        3,
    )
    second = await capture()
    assert (second.counts.projected, second.counts.captured) == (1, 0)
    assert server_row(client, note) == before
    repeated = await pull(client, dataset, device)
    assert repeated.envelopes == history.envelopes

    with local_owner(tmp_path / "trash.db", client, dataset, device) as (
        db,
        replica,
        writer,
    ):
        for event in history.envelopes:
            assert replica.apply_note_envelope(event)["status"] == "applied"
        [deleted] = db.list_deleted_notes()["items"]
        assert (deleted["id"], deleted["title"]) == (note, TITLE)
        for event in repeated.envelopes:
            assert replica.apply_note_envelope(event)["status"] == "noop"
        writer.attach_writer(last_server_sequence=0)
        db.restore_note(note, expected_version=deleted["version"])
        assert db.get_note_by_id(note)["content"] == OLD
        assert await writer.push_next() == "accepted"
        restored = server_row(client, note)
        assert (restored["deleted"], restored["version"], restored["content"]) == (
            0,
            4,
            OLD,
        )
