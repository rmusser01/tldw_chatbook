"""Exercise the typed inventory observation with the mounted companion route and Notes owner."""

from contextlib import contextmanager

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api import SyncV2ProfileBootstrapRequest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_preexisting_trashed_and_projected_notes_on_companion(
    tmp_path, companion_client
):
    client = companion_client
    enrollment = await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_name="inventory",
            client_profile_id="inventory",
            requested_domains=["notes.note"],
        )
    )
    device = enrollment.device.device_id

    class Pinned:
        @contextmanager
        def sync_client_for_principal(self, server, principal):
            assert (server, principal) == ("home", "personal")
            yield client

    provider = Pinned()
    state = SyncStateRepository(tmp_path / "enrollment.db")
    state.set_sync_v2_profile_state(
        server_profile_id="home",
        authenticated_principal_id="personal",
        workspace_scope=None,
        profile_mode="local_first_sync",
        device_id=device,
        dataset_id=enrollment.active_dataset_id,
        dry_run_metadata={
            "encryption_policy": "server_trusted_v1",
            "domains": ["notes.note"],
        },
    )
    server = ServerSyncService(None, client_provider=provider, state_repository=state)
    db = CharactersRAGDB(tmp_path / "local-owner.db", client_id=device)
    try:
        owner = NotesReplicaRepository(
            db,
            server_profile_id="home",
            authenticated_principal_id="personal",
            dataset_id=enrollment.active_dataset_id,
        )

        async def observe(previous=None):
            return await server.assess_notes_first_link_inventory(
                notes_replica_repository=owner,
                device_id=device,
                limit=1,
                previous=previous,
            )

        empty = await observe()
        assert (empty.status, empty.through_server_cursor, empty.counts.total) == (
            "observed",
            0,
            0,
        )
        publisher = NotesPublication(
            owner,
            device_id=device,
            client_provider=provider,
            publication_allowed=lambda: True,
        )
        publisher.attach_writer(last_server_sequence=0)
        db.add_note("shared", "本文\n")
        assert await publisher.push_next() == "accepted"
        projected = await observe(empty)
        assert (
            projected.status,
            projected.through_server_cursor,
            projected.counts.projected,
        ) == ("observed", 1, 1)
        assert client.request_server({"seed_historical_notes": True}) == {
            "seeded": True
        }
        legacy = await observe(projected)
        assert (
            legacy.status,
            legacy.through_server_cursor,
            legacy.counts.untracked,
            legacy.counts.projected,
            legacy.counts.trashed,
        ) == ("review_required", 1, 2, 1, 1)
        assert "Markdown" not in repr(legacy)
        assert (
            db.get_connection().execute("SELECT count(*) FROM notes").fetchone()[0] == 1
        )
    finally:
        db.close_connection()
        state.close()
