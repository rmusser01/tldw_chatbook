"""Run first link between two populated product databases over the companion HTTP routes."""

import asyncio
from contextlib import closing, contextmanager
import multiprocessing
import sqlite3

import pytest

from Tests.Sync_Interop.test_notes_companion_conformance import (
    CompanionClient,
    companion_client as companion_client,
)
from Tests.Sync_Interop.test_notes_pre_enrollment_companion import (
    bootstrap,
    local_owner,
    pull,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.Sync_Interop.notes_first_link import (
    review_notes_first_link_collision,
    run_notes_first_link,
)
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)


pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
SHARED_TITLE = "Café 筆記"
LOCAL_A = "00000000-0000-4000-8000-000000000001"
LOCAL_B = "00000000-0000-4000-8000-000000000002"
ENROLLMENT_REVISION = "fixture-enrollment-1"


def seed_local(path, notes):
    db = CharactersRAGDB(path, client_id="offline-chatbook")
    try:
        for note_id, title, body in notes:
            db.add_note(title, body, note_id=note_id)
    finally:
        db.close_connection()


def seed_remote(client, title, body, *, trashed=False):
    return client.request_server(
        {
            "seed_pre_enrollment_note": {
                "title": title,
                "content": body,
                "trashed": trashed,
            }
        }
    )["note_id"]


def server_notes(client):
    """Read the physical rows, including duplicates and Trash hidden by the sync ledger."""
    uri = (client.storage / "notes.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return {
            note_id: (title, body, version, deleted)
            for note_id, title, body, version, deleted in conn.execute(
                "SELECT id,title,content,version,deleted FROM notes"
            )
        }


@contextmanager
def reopened_writer(path, client, dataset, device):
    with local_owner(path, client, dataset, device) as (db, _, writer):
        writer.attach_writer(last_server_sequence=0)
        yield db, writer


async def run_page(writer, *, max_pages=1):
    return await run_notes_first_link(
        writer,
        enrollment_revision=ENROLLMENT_REVISION,
        admit=lambda: True,
        page_size=1,
        max_pages=max_pages,
    )


def capture_one_page(path, root, python, storage, dataset, device):
    """Exit this Chatbook process with a second pre-enrollment server Note still unvisited."""
    client = CompanionClient(root, python, storage)
    with reopened_writer(path, client, dataset, device) as (_, writer):
        progress = asyncio.run(run_page(writer))
        assert progress.reason is None, progress
        assert progress.phase == "capture" and not progress.complete


async def test_populated_libraries_resume_and_keep_edits_on_both_sides_of_cut(
    tmp_path, companion_client
):
    client = companion_client
    path = tmp_path / "chatbook.db"
    local = {
        LOCAL_A: "Chatbook A before enrollment",
        LOCAL_B: "Chatbook B before enrollment",
    }
    seed_local(path, [(key, SHARED_TITLE, body) for key, body in local.items()])
    remote = seed_remote(client, SHARED_TITLE, "Server copy before the cut")
    other = seed_remote(client, "Server only", "Second server copy")
    dataset, device = await bootstrap(client, "populated-first-link")

    # Lose every in-memory cursor, owner and credential handle after the first page.
    process = multiprocessing.get_context("spawn").Process(
        target=capture_one_page,
        args=(path, client.root, client.python, client.storage, dataset, device),
    )
    process.start()
    try:
        process.join(timeout=90)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        process.close()
    first = await pull(client, dataset, device)
    assert len(first.envelopes) == 1
    assert first.envelopes[0].object_id in {remote, other}

    cut = visited = unvisited = None
    for _ in range(40):
        with reopened_writer(path, client, dataset, device) as (db, writer):
            progress = await run_page(writer)
            assert progress.reason is None, progress
            if progress.phase == "remote" and cut is None:
                cut = progress.frontier
                assert cut == 2
                client.request_server(
                    {
                        "method": "PUT",
                        "url": f"/api/v1/notes/{remote}",
                        "headers": {"expected-version": "2"},
                        "json": {"content": "Server edit after the cut"},
                    }
                )
            if progress.phase in {"capture", "remote", "local"}:
                assert set(server_notes(client)) == {remote, other}
            if progress.phase == "local":
                assert (
                    db.get_note_by_id(remote)["content"] == "Server copy before the cut"
                )
                assert db.get_note_by_id(other)["content"] == "Second server copy"
                staged = {
                    row[0]
                    for row in db.get_connection().execute(
                        "SELECT local_note_id FROM note_sync_publish_objects"
                    )
                    if row[0] in local
                }
                if len(staged) == 1 and visited is None:
                    (visited,) = staged
                    (unvisited,) = local.keys() - staged
                    editor = CharactersRAGDB(path, client_id="ordinary-chatbook")
                    try:
                        editor.update_note(
                            visited,
                            {"content": "Edited after inventory"},
                            expected_version=1,
                        )
                        editor.update_note(
                            unvisited,
                            {"content": "First edit before inventory"},
                            expected_version=1,
                        )
                        editor.update_note(
                            unvisited,
                            {"content": "Second edit before inventory"},
                            expected_version=2,
                        )
                    finally:
                        editor.close_connection()
            if progress.complete:
                break
    else:
        pytest.fail(f"First link did not finish within 40 page restarts: {progress!r}")

    assert cut == 2 and {visited, unvisited} == set(local)
    expected = {
        visited: (SHARED_TITLE, "Edited after inventory"),
        unvisited: (SHARED_TITLE, "Second edit before inventory"),
        remote: (SHARED_TITLE, "Server edit after the cut"),
        other: ("Server only", "Second server copy"),
    }
    before_replay = server_notes(client)
    assert {key: row[:2] for key, row in before_replay.items()} == expected
    assert before_replay[remote][2] == 3 and before_replay[other][2] == 2
    assert all(row[3] == 0 for row in before_replay.values())
    history = await pull(client, dataset, device)
    assert {envelope.object_id for envelope in history.envelopes} == set(expected)

    def bodies(key):
        return [
            envelope.payload["content"]
            for envelope in history.envelopes
            if envelope.object_id == key
        ]

    assert bodies(remote) == ["Server copy before the cut", "Server edit after the cut"]
    assert bodies(other) == ["Second server copy"]
    assert bodies(visited) == [local[visited], "Edited after inventory"]
    assert bodies(unvisited) == [
        local[unvisited],
        "First edit before inventory",
        "Second edit before inventory",
    ]

    with reopened_writer(path, client, dataset, device) as (db, writer):
        rows = db.list_notes()
        assert {row["id"]: (row["title"], row["content"]) for row in rows} == expected
        assert (await run_page(writer)).complete
        assert db.list_notes() == rows
    assert server_notes(client) == before_replay
    assert (await pull(client, dataset, device)).envelopes == history.envelopes


async def test_unrelated_same_id_stays_held_until_keep_both_and_replays_once(
    tmp_path, companion_client
):
    client = companion_client
    path = tmp_path / "independent.db"
    note = seed_remote(client, SHARED_TITLE, "Independently authored on server")
    seed_local(path, [(note, SHARED_TITLE, "Independently authored in Chatbook")])
    dataset, device = await bootstrap(client, "same-id-first-link")

    token = None
    for _ in range(2):
        with reopened_writer(path, client, dataset, device) as (db, writer):
            progress = await run_page(writer, max_pages=20)
            assert (
                not progress.complete and progress.reason == "note_identity_collision"
            )
            assert progress.frontier == progress.review_frontier == 1
            assert progress.object_id == note and progress.remote_cursor == 0
            assert progress.review_token
            if token is None:
                token = progress.review_token
            assert progress.review_token == token
            [row] = db.list_notes()
            assert (row["id"], row["content"], row["version"]) == (
                note,
                "Independently authored in Chatbook",
                1,
            )
    assert server_notes(client) == {
        note: (SHARED_TITLE, "Independently authored on server", 2, 0)
    }
    assert len((await pull(client, dataset, device)).envelopes) == 1

    # Reopen and repeat the same choice as if the caller lost the confirmation reply.
    committed = None
    for _ in range(2):
        with reopened_writer(path, client, dataset, device) as (db, writer):
            decision = await review_notes_first_link_collision(
                writer,
                enrollment_revision=ENROLLMENT_REVISION,
                admit=lambda: True,
                object_id=progress.object_id,
                review_id=token,
                frontier=progress.review_frontier,
                choice="keep_both",
                page_size=1,
            )
            if committed is None:
                committed = decision
            assert decision == committed
            assert decision["choice"] == "keep_both"
            assert (
                db.get_note_by_id(note)["content"]
                == "Independently authored in Chatbook"
            )
            assert (
                db.get_note_by_id(decision["incoming_local_id"])["content"]
                == "Independently authored on server"
            )
            assert db.count_notes() == 2
    with reopened_writer(path, client, dataset, device) as (db, writer):
        finished = await run_page(writer, max_pages=40)
        assert finished.complete, finished
        assert db.count_notes() == 2
    assert server_notes(client) == {
        note: (SHARED_TITLE, "Independently authored on server", 2, 0),
        committed["local_object_id"]: (
            SHARED_TITLE,
            "Independently authored in Chatbook",
            1,
            0,
        ),
    }
    assert len((await pull(client, dataset, device)).envelopes) == 2


async def test_enrolled_service_stops_revoked_device_and_restores_empty_new_device(
    tmp_path, monkeypatch, companion_client
):
    from Tests.RuntimePolicy.test_server_context_provider import _authority_provider

    client = companion_client
    # Keep the application's credential selection and source-change checks, and
    # bind only its HTTP client factory to the disposable companion transport.
    provider, _, _, _ = _authority_provider(tmp_path, monkeypatch, [client])
    active_context = provider.get_active_context()
    principal = event_principal_id_from_active_context(active_context)
    assert principal.startswith("credential-fingerprint:")
    live = seed_remote(client, "Live", "Markdown in the library")
    trash = seed_remote(client, "Trash", "Recoverable Markdown", trashed=True)
    original_rows = server_notes(client)
    dataset, old_device = await bootstrap(client, "first-device")

    @contextmanager
    def enrolled_service(directory, device):
        directory.mkdir()
        db = CharactersRAGDB(directory / "notes.db", client_id=device)
        state = SyncStateRepository(directory / "enrollment.db")
        try:
            owner = NotesReplicaRepository(
                db,
                server_profile_id=active_context.active_server_id,
                authenticated_principal_id=principal,
                dataset_id=dataset,
            )
            writer = NotesPublication(
                owner,
                device_id=device,
                client_provider=provider,
                publication_allowed=lambda: True,
            )
            writer.attach_writer(last_server_sequence=0)
            state.set_sync_v2_profile_state(
                server_profile_id=active_context.active_server_id,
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
            yield (
                db,
                writer,
                ServerSyncService.from_server_context_provider(
                    provider, state_repository=state
                ),
            )
        finally:
            state.close()
            db.close_connection()

    with enrolled_service(tmp_path / "retired", old_device) as (db, writer, service):
        first = await service.run_notes_first_link(
            publication=writer, page_size=1, max_pages=1
        )
        assert not first.complete and first.phase == "capture" and first.frontier == 1
        revoked = client.request_server(
            {
                "method": "POST",
                "url": f"/api/v1/sync/devices/{old_device}/revoke",
                "json": {},
            }
        )
        assert revoked["status"] == "revoked"
        refused = await service.run_notes_first_link(publication=writer)
        assert not refused.complete and refused.reason
        assert db.count_notes() == db.list_deleted_notes()["total"] == 0

    same_dataset, new_device = await bootstrap(client, "replacement-device")
    assert same_dataset == dataset and new_device != old_device
    with provider.sync_client_for_principal(
        active_context.active_server_id, principal
    ) as pinned:
        assert (await pinned.get_sync_v2_profile(device_id=new_device)).user_id == "101"
    assert len((await pull(client, dataset, new_device)).envelopes) == 1
    with enrolled_service(tmp_path / "replacement", new_device) as (
        db,
        writer,
        service,
    ):
        restored = await service.run_notes_first_link(publication=writer)
        assert restored.complete, restored
        [active] = db.list_notes()
        assert (active["id"], active["title"], active["content"]) == (
            live,
            "Live",
            "Markdown in the library",
        )
        [deleted] = db.list_deleted_notes()["items"]
        assert (deleted["id"], deleted["title"]) == (trash, "Trash")
        assert (
            db.get_connection()
            .execute("SELECT content FROM notes WHERE id=?", (trash,))
            .fetchone()[0]
            == "Recoverable Markdown"
        )
        heads = db.get_connection().execute(
            "SELECT object_id, authenticated_principal_id FROM note_sync_replica_heads"
        )
        assert dict(heads) == {live: principal, trash: principal}
    assert server_notes(client) == original_rows
    history = await pull(client, dataset, new_device)
    assert {e.routing_metadata["server_owner_user_id"] for e in history.envelopes} == {
        "101"
    }
    assert sorted(
        (envelope.operation, envelope.object_revision) for envelope in history.envelopes
    ) == [("tombstone", 3), ("upsert", 2)]


async def test_keep_both_preserves_a_local_create_refused_after_the_first_cut(
    tmp_path, monkeypatch, companion_client
):
    client = companion_client
    original = LOCAL_A
    path_a, path_b = tmp_path / "a.db", tmp_path / "b.db"
    seed_local(path_a, [(original, SHARED_TITLE, "A before enrollment")])
    dataset, device_a = await bootstrap(client, "late-collision-a")
    same_dataset, device_b = await bootstrap(client, "late-collision-b")
    assert same_dataset == dataset and device_b != device_a

    # Let B commit its independent Note between A's final preflight and A's
    # HTTP create. Both writes run through the regular source owner and SDK.
    send = client.push_sync_v2_envelopes
    refused_creates = []

    async def claim_on_other_device(request):
        if request.device_id != device_a or refused_creates:
            return await send(request)
        assert request.envelopes[0].object_id == original
        with reopened_writer(path_b, client, dataset, device_b) as (db, writer):
            db.add_note(SHARED_TITLE, "B independently authored", note_id=original)
            assert await writer.push_next() == "accepted"
        response = await send(request)
        refused_creates.append((request.envelopes[0].client_envelope_id, response))
        return response

    monkeypatch.setattr(client, "push_sync_v2_envelopes", claim_on_other_device)
    with reopened_writer(path_a, client, dataset, device_a) as (db, writer):
        for _ in range(8):
            staged = await run_page(writer)
            if staged.phase == "publish":
                break
        assert staged.phase == "publish" and staged.frontier == 0
        db.update_note(original, {"content": "A before send"}, expected_version=1)
        interrupted = await run_page(writer, max_pages=20)
        assert not interrupted.complete
        [(attempt, refusal)] = refused_creates
        assert not (
            refusal.accepted
            or refusal.idempotent
            or refusal.rejected
            or refusal.apply_errors
        )
        [conflict] = refusal.conflicts
        assert (conflict.domain, conflict.entity_id, conflict.client_envelope_id) == (
            "notes.note",
            original,
            attempt,
        )
        assert server_notes(client) == {
            original: (SHARED_TITLE, "B independently authored", 1, 0)
        }
        assert db.get_note_by_id(original)["content"] == "A before send"
        db.update_note(
            original, {"content": "A while awaiting review"}, expected_version=2
        )

    with reopened_writer(path_a, client, dataset, device_a) as (_, writer):
        pending = await run_page(writer, max_pages=40)
        assert pending.review_token and pending.object_id == original, pending
        preview = await review_notes_first_link_collision(
            writer,
            enrollment_revision=ENROLLMENT_REVISION,
            admit=lambda: True,
            object_id=original,
            page_size=1,
        )
        assert preview["review_id"] == pending.review_token
        assert preview["local"]["content"] == "A while awaiting review"
        assert preview["remote"]["content"] == "B independently authored"
        assert tuple(preview["choices"]) == ("keep_both",)

    confirmation = dict(
        enrollment_revision=ENROLLMENT_REVISION,
        admit=lambda: True,
        object_id=original,
        review_id=pending.review_token,
        frontier=pending.review_frontier,
        choice="keep_both",
        page_size=1,
    )
    with reopened_writer(path_a, client, dataset, device_a) as (_, writer):
        decision = await review_notes_first_link_collision(writer, **confirmation)
    with reopened_writer(path_a, client, dataset, device_a) as (db, writer):
        assert (
            await review_notes_first_link_collision(writer, **confirmation) == decision
        )
        local_wire = decision["local_object_id"]
        incoming_local = decision["incoming_local_id"]
        assert len({original, local_wire, incoming_local}) == 3
        done = await run_page(writer, max_pages=40)
        assert done.complete, done
        assert {row["id"]: row["content"] for row in db.list_notes()} == {
            original: "A while awaiting review",
            incoming_local: "B independently authored",
        }

    server = {
        original: (SHARED_TITLE, "B independently authored", 1, 0),
        local_wire: (SHARED_TITLE, "A while awaiting review", 3, 0),
    }
    assert server_notes(client) == server
    history = await pull(client, dataset, device_a)
    assert [
        (event.object_revision, event.payload["content"])
        for event in history.envelopes
        if event.object_id == local_wire
    ] == [
        (1, "A before enrollment"),
        (2, "A before send"),
        (3, "A while awaiting review"),
    ]
    with reopened_writer(path_b, client, dataset, device_b) as (db, writer):
        restored = await run_page(writer, max_pages=40)
        assert restored.complete, restored
        assert {row["id"]: row["content"] for row in db.list_notes()} == {
            original: "B independently authored",
            local_wire: "A while awaiting review",
        }
    with reopened_writer(path_a, client, dataset, device_a) as (_, writer):
        assert (await run_page(writer, max_pages=40)).complete
    assert server_notes(client) == server
    assert (await pull(client, dataset, device_a)).envelopes == history.envelopes
