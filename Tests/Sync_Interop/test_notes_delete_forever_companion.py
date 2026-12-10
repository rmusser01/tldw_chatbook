"""Exercise one confirmation, an offline edit, and pre-deletion backups through both products."""

import hashlib
from contextlib import closing
import sqlite3

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    companion_client as companion_client,
)
from Tests.Sync_Interop.test_notes_first_link_run_companion import seed_remote
from Tests.Sync_Interop.test_notes_pre_enrollment_companion import local_owner
from tldw_chatbook.Sync_Interop.notes_first_link import run_notes_first_link
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api import SyncV2ProfileBootstrapRequest

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


def snapshot(source, target):
    with (
        closing(sqlite3.connect(source)) as src,
        closing(sqlite3.connect(target)) as dst,
    ):
        src.backup(dst)


async def enroll_replica(client, label, proof):
    return await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_id=label,
            device_name=label,
            client_profile_id=label,
            requested_domains=["notes.note"],
            client_instance={
                "features": {
                    "notes.purge.v1": {
                        "version": 1,
                        "available": True,
                        "proof_sha256": hashlib.sha256(
                            proof.encode("ascii")
                        ).hexdigest(),
                    }
                }
            },
        )
    )


async def test_new_chatbook_registration_can_receive_the_protected_home_feed(
    companion_client, tmp_path, tmp_path_factory, monkeypatch
):
    from tldw_chatbook.Sync_Interop import notes_purge_sync as purge
    from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService

    secrets_by_device = {}

    def test_keyring(server, actor, installation, *, create=False):
        key = server, actor, installation
        if create:
            secrets_by_device.setdefault(key, "fd" * 32)
        return secrets_by_device.get(key)

    monkeypatch.setattr(purge, "replica_proof", test_keyring)
    with closing(SyncStateRepository(tmp_path / "registration.db")) as state:
        service = ServerSyncService(client=companion_client, state_repository=state)
        await service.run_v2_dry_run(
            server_profile_id="home",
            authenticated_principal_id="account",
            workspace_scope=None,
            display_name="new Chatbook",
            domains=["notes.note"],
            encryption_policy="server_trusted_v1",
            enrollment_only=True,
        )
        device = state.get_sync_v2_profile_state(
            server_profile_id="home",
            authenticated_principal_id="account",
            workspace_scope=None,
        )["device_id"]
        assert set(secrets_by_device) == {("home", "account", device)}
        # Product Notes live in the default personal dataset, which reuses the
        # installation's existing registration without receiving a second proof.
        profile = await companion_client.bootstrap_sync_v2_profile(
            SyncV2ProfileBootstrapRequest(
                device_id=device,
                device_name="new Chatbook",
                client_profile_id=device,
                requested_domains=["notes.note"],
            )
        )
        dataset = profile.active_dataset_id
        companion_client.request_server(
            {
                "provision_purge": {
                    "dataset_id": dataset,
                    "external_dir": str(tmp_path_factory.mktemp("registration-ledger")),
                }
            }
        )
        feature = (
            await companion_client.get_sync_v2_capabilities(dataset_id=dataset)
        ).features[purge.FEATURE]
        scope = {"dataset_id": dataset} | {
            field: feature[field]
            for field in (
                "authority_id",
                "owner_id",
                "dataset_generation",
            )
        }
        page = await companion_client.get_notes_purge_barriers(
            scope=scope,
            device_id=device,
            proof=test_keyring("home", "account", device),
            after=0,
        )
        assert page["barriers"] == [] and page["acknowledged_through"] == 0


async def test_delete_forever_survives_offline_edit_and_older_home_and_client(
    companion_client, tmp_path, tmp_path_factory
):
    client = companion_client
    note = seed_remote(client, "Remove this Note", "Pre-deletion body")
    other = seed_remote(client, "Keep this Note", "Unrelated content")
    proof_a, proof_b, proof_c = "aa" * 32, "bb" * 32, "cc" * 32
    first = await enroll_replica(client, "device-a", proof_a)
    dataset = first.active_dataset_id
    await enroll_replica(client, "device-b", proof_b)
    ext = tmp_path_factory.mktemp("external-deletion-ledger")
    result = client.request_server(
        {"provision_purge": {"dataset_id": dataset, "external_dir": str(ext)}}
    )
    assert result == {"enrolled": True}
    capability = await client.get_sync_v2_capabilities(dataset_id=dataset)
    assert capability.features.get("notes.purge.v1", {}).get("available") is True
    from tldw_chatbook.Sync_Interop.notes_purge_sync import NotesPurgeSync

    def sync(writer, proof):
        cleaned = []
        return NotesPurgeSync(
            writer,
            state_repository=SyncStateRepository(
                tmp_path / (writer.device_id + "-sync.db")
            ),
            workspace_scope=None,
            admit=lambda: True,
            read_proof=lambda: proof,
            cleanup_local=cleaned.append,
        )

    a, b, saved = (tmp_path / name for name in ("a.db", "b.db", "backup-b.db"))
    for path, device in ((a, "device-a"), (b, "device-b")):
        with local_owner(path, client, dataset, device) as (db, _, writer):
            writer.attach_writer(last_server_sequence=0)
            progress = await run_notes_first_link(
                writer, enrollment_revision=device, admit=lambda: True
            )
            assert progress.complete, progress
            assert db.get_note_by_id(note)["content"] == "Pre-deletion body"
    snapshot(b, saved)
    for name in ("notes", "sync"):
        snapshot(tmp_path / (name + ".db"), tmp_path / ("old-home-" + name + ".db"))

    with local_owner(b, client, dataset, "device-b") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        db.update_note(
            note,
            {"content": "Unsent change while offline"},
            expected_version=db.get_note_by_id(note)["version"],
        )
    with local_owner(a, client, dataset, "device-a") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        service = sync(writer, proof_a)
        offer = await service.preview(note)
        assert db.get_note_by_id(note) and offer.plan["backups"]
        outcome = await service.confirm(offer)
        assert outcome["state"] == "accepted", outcome
        assert db.get_note_by_id(note) is None
        receipt = outcome["purge_id"]
        assert {p["device_id"]: p["state"] for p in outcome["status"]["peers"]}[
            "device-b"
        ] == "pending_offline"
    with local_owner(b, client, dataset, "device-b") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        await sync(writer, proof_b).reconcile()
        assert db.get_note_by_id(note) is None
        assert db.get_note_by_id(other)["content"] == "Unrelated content"
        assert await writer.push_next() == "idle"
        status = await client.get_notes_purge_status(
            purge_id=receipt, dataset_id=dataset, device_id="device-b", proof=proof_b
        )
        assert all(p["state"] == "owner_applied" for p in status["peers"])

    # Restore the ordinary home product AND sync DB. The authoritative ledger lives elsewhere.
    for name in ("notes", "sync"):
        snapshot(tmp_path / ("old-home-" + name + ".db"), tmp_path / (name + ".db"))
    with local_owner(b, client, dataset, "device-b") as (_, _, writer):
        writer.attach_writer(last_server_sequence=0)
        await sync(writer, proof_b).reconcile()
    pull = await client.pull_sync_v2_envelopes(
        dataset_id=dataset,
        device_id="device-b",
        cursor="0",
        include_own_changes=True,
        domains=["notes.note"],
    )
    assert note not in {e.object_id for e in pull.envelopes}
    assert other in {e.object_id for e in pull.envelopes}
    with closing(sqlite3.connect(tmp_path / "notes.db")) as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM notes WHERE id=?", (note,)).fetchone()[0]
            == 0
        )
    await enroll_replica(client, "device-c", proof_c)
    with local_owner(saved, client, dataset, "device-c") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        await sync(writer, proof_c).reconcile()
        assert db.get_note_by_id(note) is None
        assert db.get_note_by_id(other)["content"] == "Unrelated content"


async def test_saved_confirmation_after_lost_reply_retries_without_another_preview(
    companion_client, tmp_path, tmp_path_factory, monkeypatch
):
    from tldw_chatbook.Sync_Interop.notes_purge_sync import NotesPurgeSync
    from tldw_chatbook.tldw_api.exceptions import APIConnectionError

    client = companion_client
    note = seed_remote(client, "Selected", "Pending copy")
    proof = "dd" * 32
    profile = await enroll_replica(client, "one", proof)
    dataset = profile.active_dataset_id
    client.request_server(
        {
            "provision_purge": {
                "dataset_id": dataset,
                "external_dir": str(tmp_path_factory.mktemp("external")),
            }
        }
    )
    path = tmp_path / "replica.db"
    sync_state = SyncStateRepository(tmp_path / "replica-sync.db")

    def service(writer):
        return NotesPurgeSync(
            writer,
            state_repository=sync_state,
            workspace_scope=None,
            admit=lambda: True,
            read_proof=lambda: proof,
            cleanup_local=lambda _: None,
        )

    real = client._request
    calls = []

    async def lose_reply(method, endpoint, **kwargs):
        result = await real(method, endpoint, **kwargs)
        if endpoint.endswith("/purges/commit") or endpoint.endswith("/purges/preview"):
            calls.append((endpoint, kwargs))
        if endpoint.endswith("/purges/commit") and len(calls) == 2:
            raise APIConnectionError("lost test response")
        return result

    monkeypatch.setattr(client, "_request", lose_reply)
    with local_owner(path, client, dataset, "one") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        assert (
            await run_notes_first_link(
                writer, enrollment_revision="one", admit=lambda: True
            )
        ).complete
        coordinator = service(writer)
        offer = await coordinator.preview(note)
        assert (await coordinator.confirm(offer))["state"] == "pending_home"
    with local_owner(path, client, dataset, "one") as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        coordinator = service(writer)
        assert await coordinator.reconcile()
        assert db.get_note_by_id(note) is None
        status = await coordinator.latest_status()
        assert (
            status["state"] == "accepted"
            and status["status"]["peers"][0]["state"] == "owner_applied"
        )
    assert [s.rsplit("/", 1)[1] for s, _ in calls] == ["preview", "commit", "commit"]
    assert calls[1] == calls[2]


async def _confirm_in_library(db, service, tmp_path, note_id):
    from types import SimpleNamespace
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_notes_trash_pages_and_purges import (
        WIDE,
        _painted,
        _until,
    )
    from Tests.UI.test_library_notes_trash_pages_and_purges_extended import (
        _confirm_open,
        _open_trash,
    )
    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _seed_conversations,
    )
    from Tests.UI.test_library_notes_trash_purge_sync_unknown import _bind
    from tldw_chatbook.Notes.notes_device_state_store import NotesSyncBindingState
    from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
    from tldw_chatbook.Notes.Notes_Library import NotesInteropService
    from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
    from tldw_chatbook.Notes.notes_sync_runtime import build_notes_sync_runtime_owner
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    app = _build_test_app()
    _seed_conversations(app, [])
    app.chachanotes_db = db
    app.server_sync_service = service
    app.notes_service = NotesInteropService(
        base_db_directory=tmp_path, api_client_id="library", global_db_to_use=db
    )
    app.notes_scope_service = NotesScopeService(
        local_notes_service=app.notes_service,
        server_service=None,
        folder_repository=LocalNoteFolderRepository(db),
    )
    vault = tmp_path / "markdown"
    vault.mkdir()
    external_file = vault / "deleted-01.md"
    external_file.write_text("User-owned file")
    state_path = tmp_path / "unused-file-sync.db"
    _bind(
        SimpleNamespace(state_path=state_path, vault=vault),
        note_id,
        NotesSyncBindingState.ACTIVE,
    )
    runtime = build_notes_sync_runtime_owner(
        notes_scope_service=app.notes_scope_service,
        cutover_admitted=True,
        profile_process_is_sole=True,
        database_path=state_path,
        migrate_legacy=lambda: None,
        local_user_id="default_user",
        recovery_capacity_bytes=1024 * 1024,
    )
    app.notes_sync_runtime_owner = runtime
    host = LibraryProductionCSSHarness(app, screen=LibraryScreen(app))
    app.notify = host.notify
    try:
        async with host.run_test(size=WIDE) as pilot:
            screen = await _open_trash(host, pilot, count=1)
            await pilot.press("x")
            dialog = await _confirm_open(host, pilot)
            assert "account 101" in dialog.message and "unsent edits" in dialog.message
            assert "offline" in dialog.message and "retention" in dialog.message
            assert "synced folders" in dialog.message
            await pilot.click("#confirm-button")
            await _until(
                pilot,
                lambda: (
                    host.screen is screen and "1 of 1 device verified" in _painted(host)
                ),
                lambda: f"the home's deletion receipt in Trash: {_painted(host)}",
            )
            assert not await runtime.note_sync_bound(note_id)
            assert external_file.read_text() == "User-owned file"
            await pilot.click("#library-notes-trash-back")
            await _until(
                pilot,
                lambda: "Cross-device deletion status" in _painted(host),
                "a way to reopen deletion progress after deleting the last Trash row",
            )
            await pilot.click("#library-notes-trash-open")
            await _until(
                pilot,
                lambda: "1 of 1 device verified" in _painted(host),
                "the reopened receipt",
            )
    finally:
        await runtime.shutdown()


@pytest.mark.bootstrap_profile
async def test_reopened_library_action_uses_runtime_account_and_trash_version(
    tmp_path, tmp_path_factory, companion_client, monkeypatch
):
    from Tests.UI import test_library_notes_trash_pages_and_purges as trash_harness
    from Tests.RuntimePolicy.test_server_context_provider import _authority_provider
    from tldw_chatbook import config
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
    from tldw_chatbook.RAG_Search import ingestion_indexing
    from tldw_chatbook.Sync_Interop import notes_purge_sync
    from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
    from tldw_chatbook.runtime_policy.server_event_scope import (
        event_principal_id_from_active_context,
    )

    # Each HTTP request boots the real companion in its own interpreter.
    # The Library's local-only Pilot deadline covers no such round trips.
    monkeypatch.setattr(trash_harness, "WAIT", 60)
    client = companion_client
    proof = "ee" * 32
    provider, *_ = _authority_provider(tmp_path, monkeypatch, [client])
    context = provider.get_active_context()
    principal = event_principal_id_from_active_context(context)
    note = seed_remote(client, "Trash selection", "recoverable", trashed=True)
    seed_remote(client, "Ideas inbox", "Visible unrelated Note")
    device = "library-install"
    dataset = (await enroll_replica(client, device, proof)).active_dataset_id
    client.request_server(
        {
            "provision_purge": {
                "dataset_id": dataset,
                "external_dir": str(tmp_path_factory.mktemp("separate-ledger")),
            }
        }
    )
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        lambda server, actor, installation: (
            proof
            if (server, actor, installation)
            == (context.active_server_id, principal, device)
            else None
        ),
    )
    source_path = tmp_path / "library.db"
    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: source_path)
    monkeypatch.setattr(
        config, "get_notes_sync_state_db_path", lambda: tmp_path / "unused-file-sync.db"
    )
    removed = []
    monkeypatch.setattr(
        ingestion_indexing,
        "remove_purged_note_projection",
        lambda local_id, *, strict: removed.append((local_id, strict)),
    )
    with closing(SyncStateRepository(tmp_path / "sync-state.db")) as state:
        kwargs = dict(
            server_profile_id=context.active_server_id,
            authenticated_principal_id=principal,
        )
        state.set_sync_v2_profile_state(
            **kwargs,
            workspace_scope=None,
            device_id=device,
            dataset_id=dataset,
            profile_mode="local_first_sync",
            dry_run_metadata={
                "encryption_policy": "server_trusted_v1",
                "domains": ["notes.note"],
            },
        )
        service = ServerSyncService.from_server_context_provider(
            provider, state_repository=state
        )
        db = CharactersRAGDB(source_path, client_id=device)
        try:
            owner = NotesReplicaRepository(db, **kwargs, dataset_id=dataset)
            writer = NotesPublication(
                owner,
                device_id=device,
                client_provider=provider,
                publication_allowed=lambda: True,
            )
            writer.attach_writer(last_server_sequence=0)
            initial = await service.run_notes_first_link(publication=writer)
            assert initial.complete, initial
            # An earlier account used the same product file. Only the active
            # credential may contribute the preview or accept this confirmation.
            state.set_sync_v2_profile_state(
                server_profile_id=context.active_server_id,
                authenticated_principal_id="previous-account",
                workspace_scope=None,
                device_id="old-install",
                dataset_id="previous-dataset",
                profile_mode="local_first_sync",
                dry_run_metadata={"domains": ["notes.note"]},
            )
            with db.transaction() as cursor:
                cursor.execute("""INSERT INTO note_sync_publish_bindings
                    (server_profile_id,authenticated_principal_id,dataset_id,device_id,source_dev,source_ino,last_sequence)
                    SELECT server_profile_id, 'previous-account', 'previous-dataset', 'old-install', source_dev, source_ino, 0
                    FROM note_sync_publish_bindings LIMIT 1""")
        finally:
            db.close_connection()
        db = CharactersRAGDB(source_path, client_id="ordinary-library")
        try:
            [row] = db.list_deleted_notes()["items"]
            assert row["id"] == note
            with pytest.raises(notes_purge_sync.PurgeUnavailable):
                await service.prepare_library_note_purge(db, note, row["version"] + 1)
            assert not removed
            await _confirm_in_library(db, service, tmp_path, note)
            outcome = await service.latest_library_note_purge(db)
            assert outcome["status"]["peers"] == [
                {"device_id": device, "state": "owner_applied"}
            ]
            assert removed == [(note, True)]
            assert not db.list_deleted_notes()["items"]
        finally:
            db.close_connection()
