"""Exercise the source-owned outbox over the companion server's actual HTTP contracts."""

from contextlib import contextmanager
from uuid import uuid4

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.tldw_api import SyncV2ProfileBootstrapRequest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ordinary_product_writes_survive_server_commit_lost_ack(
    tmp_path, companion_client
):
    profile = await companion_client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_name="durable-notes",
            client_profile_id="test-durable-notes",
            requested_domains=["notes.note"],
        )
    )
    dataset = profile.active_dataset_id
    device = profile.device.device_id

    class Source:
        drop = True

        @contextmanager
        def sync_client_for_principal(self, server, principal):
            assert (server, principal) == ("home", "alice")
            yield self

        async def push_sync_v2_envelopes(self, request):
            reply = await companion_client.push_sync_v2_envelopes(request)
            if self.drop:
                self.drop = False
                raise TimeoutError("reply was lost after server committed")
            return reply

    source = Source()

    def open_owner():
        db = CharactersRAGDB(tmp_path / "source.db", client_id="a")
        owner = NotesReplicaRepository(
            db,
            server_profile_id="home",
            authenticated_principal_id="alice",
            dataset_id=dataset,
        )
        pub = NotesPublication(
            owner,
            device_id=device,
            client_provider=source,
            publication_allowed=lambda: True,
        )
        pub.attach_writer(last_server_sequence=0)
        return db, owner, pub

    db, owner, pub = open_owner()
    note = str(uuid4())
    try:
        db.add_note("Résumé", "本文\n", note_id=note)
        db.update_note(note, {"content": "変更\n\n"}, expected_version=1)
        db.soft_delete_note(note, expected_version=2)
        db.restore_note(note, expected_version=3)
        with pytest.raises(TimeoutError):
            await pub.push_next()
    finally:
        db.close_connection()
    db, owner, pub = open_owner()
    try:
        assert [await pub.push_next() for _ in range(5)] == ["accepted"] * 4 + ["idle"]
        stream = await companion_client.pull_sync_v2_envelopes(
            dataset_id=dataset,
            device_id=device,
            cursor="0",
            domains=["notes.note"],
            include_own_changes=True,
        )
        assert [env.object_revision for env in stream.envelopes] == [1, 2, 3, 4]
        assert [
            owner.apply_note_envelope(env)["status"] for env in stream.envelopes
        ] == ["noop"] * 4
        assert [env.client_sequence for env in stream.envelopes] == [1, 2, 3, 4]
        assert db.get_note_by_id(note)["content"] == "変更\n\n"
    finally:
        db.close_connection()
