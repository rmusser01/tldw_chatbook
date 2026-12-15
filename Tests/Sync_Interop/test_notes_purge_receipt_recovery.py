"""Library entry points for recovered devices and navigating outstanding purge receipts."""

from contextlib import closing
import sqlite3
from types import SimpleNamespace

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from Tests.Sync_Interop.test_notes_publication import Transport
from Tests.Sync_Interop.test_notes_purge_store import SCOPE, attached, barrier, plan
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository


class Home(Transport):
    def __init__(self):
        super().__init__()
        self.offline = False
        self.acks = []
        self.status_requests = []
        self.scope = SCOPE

    async def get_sync_v2_capabilities(self, *, dataset_id):
        return SimpleNamespace(
            features={"notes.purge.v1": {**self.scope, "version": 1, "available": True}}
        )

    async def get_notes_purge_barriers(
        self, *, scope, device_id, proof, after, through
    ):
        return dict(
            through=4,
            next_after=4,
            has_more=False,
            barriers=[barrier()] if after < 4 else [],
        )

    async def ack_notes_purge(self, *, body, proof):
        self.acks.append(body)

    async def get_notes_purge_status(self, *, purge_id, **kwargs):
        if self.offline:
            raise OSError("home offline")
        self.status_requests.append(purge_id)
        peer = "revoked_unverified" if purge_id == "p1" else "owner_applied"
        return {"peers": [{"device_id": "old-peer", "state": peer}]}


def service_for(
    tmp_path, home, device, *, server="home", principal="alice", dataset="ds"
):
    state = SyncStateRepository(tmp_path / "state.db")
    state.set_sync_v2_profile_state(
        server_profile_id=server,
        authenticated_principal_id=principal,
        workspace_scope=None,
        profile_mode="local_first_sync",
        device_id=device,
        dataset_id=dataset,
        dry_run_metadata={
            "encryption_policy": "server_trusted_v1",
            "domains": ["notes.note"],
        },
    )
    return ServerSyncService(None, client_provider=home, state_repository=state)


@pytest.mark.asyncio
async def test_auto_receive_uses_safe_source_discovery_after_restoring_an_enrolled_library(
    tmp_path, monkeypatch
):
    home = Home()
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *_: "11" * 32)
    original = CharactersRAGDB(tmp_path / "original.db", client_id="a")
    restored_path = tmp_path / "restored.db"
    try:
        attached(original, home)
        replica(original).apply_note_envelope(envelope())
        with closing(sqlite3.connect(restored_path)) as target:
            original.get_connection().backup(target)
    finally:
        original.close_connection()
    restored = CharactersRAGDB(restored_path, client_id="fresh")
    service = service_for(tmp_path, home, "fresh")
    try:
        monkeypatch.setattr(
            "tldw_chatbook.config.get_chachanotes_db_path", lambda: restored_path
        )
        monkeypatch.setattr(
            "tldw_chatbook.config.get_notes_sync_state_db_path",
            lambda: tmp_path / "device.db",
        )
        monkeypatch.setattr(
            "tldw_chatbook.RAG_Search.ingestion_indexing.remove_purged_note_projection",
            lambda *a, **k: None,
        )
        with pytest.raises(Exception, match="(?i)prohibited|authorized|reconcil"):
            restored.get_note_by_id("note-1")
        assert await service.reconcile_library_note_purges(restored) == ("note-1",)
        assert restored.get_note_by_id("note-1") is None
        assert [ack["device_id"] for ack in home.acks] == ["fresh"]
        assert (await service.latest_library_note_purge(restored))[
            "barrier_sequence"
        ] == 4
    finally:
        restored.close_connection()


@pytest.mark.asyncio
async def test_restored_product_predating_sync_recovers_only_from_the_independently_witnessed_home(
    tmp_path, monkeypatch
):
    home = Home()
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *_: "11" * 32)
    path = tmp_path / "declared.db"
    db = CharactersRAGDB(path, client_id="before")
    try:
        db.add_note("Private original", "Unrelated", note_id="keep")
        with closing(sqlite3.connect(tmp_path / "early.db")) as early:
            db.get_connection().backup(early)
            _, store = attached(db, home)
            store.apply_barrier(barrier())
            with closing(sqlite3.connect(path)) as target:
                early.backup(target)
        db.close_connection()
        service = service_for(tmp_path, home, "fresh")
        home.scope = dict(SCOPE, authority_id="replacement-home")
        with pytest.raises(notes_purge_sync.PurgeUnavailable):
            await service.reconcile_library_note_purges(db)
        assert (
            not db.get_connection()
            .execute("SELECT 1 FROM note_sync_publish_bindings")
            .fetchone()
        )
        home.scope = SCOPE
        get_capabilities = home.get_sync_v2_capabilities
        attempts = []

        async def interrupted(**kwargs):
            attempts.append(None)
            if len(attempts) == 2:
                raise OSError("interrupted before first receipt")
            return await get_capabilities(**kwargs)

        monkeypatch.setattr(home, "get_sync_v2_capabilities", interrupted)
        with pytest.raises(OSError):
            await service.reconcile_library_note_purges(db)
        assert (
            db.get_connection()
            .execute("SELECT 1 FROM note_sync_publish_bindings")
            .fetchone()
        )
        monkeypatch.setattr(home, "get_sync_v2_capabilities", get_capabilities)
        home.scope = dict(SCOPE, authority_id="replacement-home")
        with pytest.raises(notes_purge_sync.PurgeUnavailable):
            await service.reconcile_library_note_purges(db)
        assert (
            not db.get_connection()
            .execute("SELECT 1 FROM note_sync_purge_scopes")
            .fetchone()
        )
        home.scope = SCOPE
        assert await service.reconcile_library_note_purges(db) == ()
        assert [ack["device_id"] for ack in home.acks] == ["fresh"]
        assert db.get_note_by_id("keep")["content"] == "Unrelated"
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_trash_can_revisit_older_unfinished_receipts_and_pending_decisions_offline(
    tmp_path, monkeypatch
):
    home = Home()
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *_: "11" * 32)
    db = CharactersRAGDB(tmp_path / "test.db", client_id="a")
    try:
        writer, store = attached(db, home)
        service = service_for(tmp_path, home, writer.device_id)
        store.apply_barrier(barrier())
        store.apply_barrier(
            barrier(
                [dict(note_id="other", incarnation_id="other-1")], seq=9, purge_id="p2"
            )
        )
        latest = await service.latest_library_note_purge(db)
        assert (
            latest["barrier_sequence"],
            latest["older_sequence"],
            latest["newer_sequence"],
        ) == (9, 4, None)
        older = await service.latest_library_note_purge(db, barrier_sequence=4)
        assert (
            older["barrier_sequence"],
            older["older_sequence"],
            older["newer_sequence"],
        ) == (4, None, 9)
        assert older["status"]["peers"][0]["state"] == "revoked_unverified"
        assert await service.latest_library_note_purge(db, barrier_sequence=5) is None
        assert home.status_requests == ["p2", "p1"]
        replica(db).apply_note_envelope(
            envelope(3, object_id="pending", object_revision=1)
        )
        store.confirm(plan(store, "pending"), idempotency_key="confirmed")
        assert (await service.latest_library_note_purge(db))["older_sequence"] == 9
        home.offline = True
        db.close_connection()
        offline = await service.latest_library_note_purge(db, barrier_sequence=4)
        assert offline == {
            "state": "accepted",
            "purge_id": "p1",
            "barrier_sequence": 4,
            "older_sequence": None,
            "newer_sequence": 9,
        }
        disconnected = ServerSyncService(
            None, state_repository=service.state_repository
        )
        assert (
            await disconnected.latest_library_note_purge(db, barrier_sequence=4)
            == offline
        )
        home.current = ("home", "another-account")
        with pytest.raises((ValueError, PermissionError)):
            await service.latest_library_note_purge(db, barrier_sequence=4)
    finally:
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_companion_reconnect_receives_deletion_on_a_fresh_enrolled_restored_device(
    companion_client, tmp_path, tmp_path_factory, monkeypatch
):
    from Tests.Sync_Interop.test_notes_delete_forever_companion import (
        enroll_replica,
        snapshot,
    )
    from Tests.Sync_Interop.test_notes_first_link_run_companion import seed_remote
    from Tests.Sync_Interop.test_notes_pre_enrollment_companion import local_owner
    from tldw_chatbook.Sync_Interop.notes_first_link import run_notes_first_link

    client = companion_client
    note = seed_remote(client, "Restored", "Old backed-up body")
    first = await enroll_replica(client, "before", "aa" * 32)
    dataset = first.active_dataset_id
    client.request_server(
        {
            "provision_purge": {
                "dataset_id": dataset,
                "external_dir": str(tmp_path_factory.mktemp("restore-purge-ledger")),
            }
        }
    )
    original, backup = tmp_path / "before.db", tmp_path / "recovered.db"
    with local_owner(original, client, dataset, "before") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        assert (
            await run_notes_first_link(
                writer, enrollment_revision="first", admit=lambda: True
            )
        ).complete
        origin = notes_purge_sync.NotesPurgeSync(
            writer,
            state_repository=SyncStateRepository(tmp_path / "before-state.db"),
            workspace_scope=None,
            admit=lambda: True,
            read_proof=lambda: "aa" * 32,
            cleanup_local=lambda _: None,
        )
        assert await origin.reconcile()
        snapshot(original, backup)
        assert (await origin.confirm(await origin.preview(note)))["state"] == "accepted"
    await enroll_replica(client, "fresh", "bb" * 32)
    monkeypatch.setattr(notes_purge_sync, "replica_proof", lambda *args: "bb" * 32)
    monkeypatch.setattr("tldw_chatbook.config.get_chachanotes_db_path", lambda: backup)
    monkeypatch.setattr(
        "tldw_chatbook.config.get_notes_sync_state_db_path",
        lambda: tmp_path / "unused-file-store.db",
    )
    monkeypatch.setattr(
        "tldw_chatbook.RAG_Search.ingestion_indexing.remove_purged_note_projection",
        lambda *args, **kwargs: None,
    )
    with local_owner(backup, client, dataset, "fresh") as (db, _, unattached):
        service = service_for(
            tmp_path,
            unattached.provider,
            "fresh",
            server="companion",
            principal="101",
            dataset=dataset,
        )
        with pytest.raises(Exception, match="(?i)prohibited|authorized|reconcil"):
            db.get_note_by_id(note)
        assert await service.reconcile_library_note_purges(db) == (note,)
        assert db.get_note_by_id(note) is None
        outcome = await service.latest_library_note_purge(db)
        assert outcome["barrier_sequence"] > 0
        assert any(
            peer["device_id"] == "fresh" and peer["state"] == "owner_applied"
            for peer in outcome["status"]["peers"]
        )
