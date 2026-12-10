"""End-to-end owner tests for typed, server-trusted Notes publication."""

from contextlib import contextmanager
from copy import deepcopy
import json
import sqlite3

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.tldw_api import SyncV2PushResponse
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica


class Transport:
    def __init__(self):
        self.requests = []
        self.fail = False
        self.current = ("home", "alice")
        self.replies = {}

    @contextmanager
    def sync_client_for_principal(self, server, principal):
        if self.current != (server, principal):
            raise PermissionError("account changed")
        yield self
        if self.current != (server, principal):
            raise PermissionError("account changed")

    async def push_sync_v2_envelopes(self, request):
        self.requests.append(deepcopy(request))
        env = request.envelopes[0]
        ack = self.replies.setdefault(
            env.client_envelope_id,
            {
                "object_id": env.object_id,
                "client_envelope_id": env.client_envelope_id,
                "object_revision": env.object_revision,
                "server_cursor": len(self.replies) + 1,
                "apply_status": "applied",
            },
        )
        if self.fail:
            raise TimeoutError
        return SyncV2PushResponse(dataset_id=request.dataset_id, accepted=[ack])


def publisher(db, transport, *, ready=lambda: True):
    return NotesPublication(
        replica(db), device_id="a", client_provider=transport, publication_allowed=ready
    )


@pytest.fixture
def db(tmp_path):
    handle = CharactersRAGDB(tmp_path / "notes.db", client_id="a")
    yield handle
    handle.close_connection()


def queue(db):
    return list(
        db.get_connection().execute(
            "SELECT * FROM note_sync_publish_intents ORDER BY client_sequence"
        )
    )


@pytest.mark.asyncio
async def test_restart_with_lost_ack_and_successor_versions(db):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=6)
    note = db.add_note("é", "v1")
    db.update_note(note, {"content": "v2"}, expected_version=1)
    db.soft_delete_note(note, expected_version=2)
    db.restore_note(note, expected_version=3)
    assert [(i["operation"], i["client_sequence"]) for i in queue(db)] == [
        ("create", 7),
        ("edit", 8),
        ("trash", 9),
        ("restore", 10),
    ]
    client.fail = True
    with pytest.raises(TimeoutError):
        await pub.push_next()
    db.close_connection()
    restarted = CharactersRAGDB(db.db_path_str, client_id="a")
    try:
        pub = publisher(restarted, client)
        pub.attach_writer(last_server_sequence=0)
        client.fail = False
        assert [await pub.push_next() for _ in range(5)] == ["accepted"] * 4 + ["idle"]
        requests = client.requests
        assert requests[0] == requests[1]
        stream = [r.envelopes[0] for r in requests[1:]]
        assert [e.base_object_revision for e in stream] == [None, 1, 2, 3]
        assert [e.base_object_hash for e in stream] == [None] + [
            e.payload_hash for e in stream[:-1]
        ]
        assert stream[-1].routing_metadata == {"restore_intent": True}
        assert [e.client_sequence for e in stream] == [7, 8, 9, 10]
        assert [e.payload.get("content") for e in stream] == ["v1", "v2", None, "v2"]
        for cursor, env in enumerate(stream, 1):
            assert (
                replica(restarted).apply_note_envelope(
                    env.model_copy(
                        update={"apply_status": "applied", "server_cursor": cursor}
                    )
                )["status"]
                == "noop"
            )
    finally:
        restarted.close_connection()


@pytest.mark.asyncio
async def test_scope_inbound_suppression_unsupported_and_purge(db):
    client = Transport()
    before = db.add_note("private", "initial")
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    db.update_note(before, {"content": "kept private"}, expected_version=1)
    assert replica(db).apply_note_envelope(envelope())["status"] == "applied"
    assert not queue(db)
    db.update_note("note-1", {"content": "new version"}, expected_version=1)
    assert len(queue(db)) == 1
    client.current = ("home", "bob")
    with pytest.raises(PermissionError):
        await pub.push_next()
    assert not client.requests
    client.current = ("home", "alice")
    db.soft_delete_note("note-1", expected_version=2)
    db.hard_delete_note("note-1", expected_version=3)
    db.add_note("replacement", "new life", note_id="note-1")
    assert not queue(db)
    assert await pub.push_next() == "idle"
    assert client.requests == []


def test_failed_intent_rolls_back_product(db):
    pub = publisher(db, Transport())
    pub.attach_writer(last_server_sequence=0)
    db.get_connection().execute(
        "CREATE TEMP TRIGGER broken BEFORE INSERT ON note_sync_publish_intents BEGIN SELECT RAISE(ABORT,'broken'); END"
    )
    with pytest.raises(Exception, match="broken"):
        db.add_note("will roll back", "body", note_id="n")
    assert db.get_note_by_id("n") is None


def test_unqualified_declared_dependencies_hold_the_remote_receipt(db):
    assert (
        replica(db).apply_note_envelope(
            envelope(dependencies=[{"domain": "chat.message", "object_id": "unproven"}])
        )["status"]
        == "conflict"
    )
    assert db.get_note_by_id("note-1") is None


def test_folder_import_target_captures_both_writers_and_replay(db):
    from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
    from tldw_chatbook.Notes.note_import_executor import LocalNoteImportTarget
    from tldw_chatbook.Notes.note_import_planner import ParsedNotePayload
    from uuid import uuid4

    pub = publisher(db, Transport())
    pub.attach_writer(last_server_sequence=0)
    target = LocalNoteImportTarget(
        db=db, folder_repository=LocalNoteFolderRepository(db)
    )
    local_id = str(uuid4())
    original = ParsedNotePayload(title="source", content="original", keywords=())
    target.create_note(note_id=local_id, payload=original)
    target.create_note(note_id=local_id, payload=original)
    target.replace_note(
        note_id=local_id,
        expected_version=1,
        payload=ParsedNotePayload(title="imported", content="edited", keywords=()),
    )
    assert [
        (item["local_version"], json.loads(item["payload_json"])["content"])
        for item in queue(db)
    ] == [(1, "original"), (2, "edited")]


@pytest.mark.asyncio
async def test_receipt_rolls_back_after_a_return_from_another_account(db):
    class Switch(Transport):
        async def push_sync_v2_envelopes(self, request):
            response = await super().push_sync_v2_envelopes(request)
            self.current = ("home", "someone-else")
            return response

    client = Switch()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    db.add_note("source", "bytes")
    with pytest.raises(PermissionError):
        await pub.push_next()
    assert len(queue(db)) == 1
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
async def test_refuses_copied_source_missing_file_and_closed_admission(db, tmp_path):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    db.add_note("source", "bytes")
    copied = tmp_path / "copy.db"
    with sqlite3.connect(copied) as dest:
        db.get_connection().backup(dest)
    clone = CharactersRAGDB(copied, client_id="a")
    try:
        with pytest.raises(PermissionError, match="reconciliation"):
            publisher(clone, client).attach_writer(last_server_sequence=0)
    finally:
        clone.close_connection()
    pub.publication_allowed = lambda: False
    with pytest.raises(PermissionError):
        await pub.push_next()
    pub.path = tmp_path / "gone.db"
    pub.publication_allowed = lambda: True
    with pytest.raises((PermissionError, FileNotFoundError)):
        await pub.push_next()
    assert not pub.path.exists()
    assert not client.requests


@pytest.mark.asyncio
async def test_unsupported_payload_stays_local_and_other_objects_can_publish(db):
    pub = publisher(db, Transport())
    pub.attach_writer(last_server_sequence=0)
    local = db.add_note("draft", "")
    db.update_note(local, {"content": "now valid"}, expected_version=1)
    db.add_note("unrelated", "permitted")
    assert await pub.push_next() == "accepted"
    assert await pub.push_next() == "blocked"
    assert [item["blocked_reason"] for item in queue(db)] == [
        "unsupported_note_payload",
        None,
    ]


@pytest.mark.asyncio
async def test_partial_and_rejected_ack_cannot_release_successor(db):
    class Incomplete(Transport):
        contradictory = True

        async def push_sync_v2_envelopes(self, request):
            response = await super().push_sync_v2_envelopes(request)
            if self.contradictory:
                from tldw_chatbook.tldw_api.sync_schemas import (
                    SyncV2PushRejectedEnvelope,
                )

                response.rejected = [
                    SyncV2PushRejectedEnvelope(
                        client_envelope_id=request.envelopes[0].client_envelope_id,
                        error_code="stale",
                        message="stale",
                    )
                ]
            else:
                response.accepted[0].object_revision = None
            return response

    client = Incomplete()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    note = db.add_note("title", "first")
    db.update_note(note, {"content": "second"}, expected_version=1)
    assert await pub.push_next() == "blocked"
    client.contradictory = False
    assert await pub.push_next() == "blocked"
    assert client.requests[0] == client.requests[1]
    assert [r["local_version"] for r in queue(db)] == [1, 2]
    assert (
        not db.get_connection()
        .execute("SELECT * FROM note_sync_replica_heads")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_writers_and_simultaneous_dispatchers_keep_one_sequence(db):
    from concurrent.futures import ThreadPoolExecutor
    import asyncio

    class Overlap(Transport):
        async def push_sync_v2_envelopes(self, request):
            await asyncio.sleep(0)
            return await super().push_sync_v2_envelopes(request)

    client = Overlap()
    path = db.db_path_str

    def write(number):
        worker = CharactersRAGDB(path, client_id="a")
        try:
            writer = publisher(worker, client)
            writer.attach_writer(last_server_sequence=0)
            return worker.add_note("thread", "body", note_id=f"note-{number}")
        finally:
            worker.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert set(workers.map(write, range(2))) == {"note-0", "note-1"}
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    assert [row["client_sequence"] for row in queue(db)] == [1, 2]
    assert await asyncio.gather(pub.push_next(), pub.push_next()) == [
        "accepted",
        "accepted",
    ]
    assert await pub.push_next() == "accepted"
    assert [r.envelopes[0].client_sequence for r in client.requests] == [1, 1, 2]
    assert not queue(db)


@pytest.mark.asyncio
async def test_reviewed_existing_local_row_reserves_separate_wire_identity(db):
    client = Transport()
    local = db.add_note("prior", "first")
    db.update_note(local, {"content": "second"}, expected_version=1)
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    with db.transaction(immediate=True) as cursor:
        with pytest.raises(ValueError, match="changed"):
            pub.stage_local_create(
                cursor, local_note_id=local, object_id="fresh", expected_version=1
            )
        pub.stage_local_create(
            cursor, local_note_id=local, object_id="fresh", expected_version=2
        )
    db.update_note(local, {"content": "third"}, expected_version=2)
    assert [await pub.push_next(), await pub.push_next()] == ["accepted", "accepted"]
    assert [r.envelopes[0].object_id for r in client.requests] == ["fresh", "fresh"]
    assert (
        db.get_connection()
        .execute(
            "SELECT synced_local_version FROM note_sync_replica_heads WHERE object_id='fresh'"
        )
        .fetchone()[0]
        == 3
    )


@pytest.mark.asyncio
async def test_corrupt_prepared_request_cannot_redirect_a_retry(db):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    db.add_note("safe", "original")
    client.fail = True
    with pytest.raises(TimeoutError):
        await pub.push_next()
    with db.transaction() as cur:
        retained = json.loads(queue(db)[0]["request_json"])
        retained["dataset_id"] = "elsewhere"
        retained["envelopes"][0]["dataset_id"] = "elsewhere"
        from tldw_chatbook.tldw_api import SyncV2PushRequest

        tampered = SyncV2PushRequest.model_validate(retained).model_dump_json()
        cur.execute("UPDATE note_sync_publish_intents SET request_json=?", (tampered,))
    client.fail = False
    assert await pub.push_next() == "blocked"
    assert len(client.requests) == 1


@pytest.mark.asyncio
async def test_permanent_purge_during_readiness_recheck_prevents_handoff(db):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    note = db.add_note("secret", "pending")
    db.soft_delete_note(note, expected_version=1)
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:
            db.hard_delete_note(note, expected_version=2)
        return True

    pub.publication_allowed = check
    assert await pub.push_next() == "blocked"
    assert not client.requests
    assert not queue(db)


@pytest.mark.asyncio
async def test_dispatch_cannot_escape_an_uncommitted_product_transaction(db):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    with db.transaction(immediate=True) as cursor:
        db.add_note("draft", "uncommitted", cursor=cursor)
        with pytest.raises(RuntimeError, match="commit boundary"):
            await pub.push_next()
    assert client.requests == []


def test_v91_legacy_pending_bytes_and_unrelated_rows_remain_private(
    tmp_path, monkeypatch
):
    path = tmp_path / "v91.db"
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 91)
        old = CharactersRAGDB(path, client_id="older")
        try:
            note = old.add_note("preexisting", "private draft")
            with old.transaction() as cur:
                cur.execute(
                    """INSERT INTO note_sync_publication_intents(intent_id,server_profile_id,dataset_id,
                    note_id,operation,entity_version,request_fingerprint,payload_json,created_at)
                    VALUES('old','different server','old dataset',?,'create',1,?,'{"legacy":" original "}','t')""",
                    (note, "f" * 64),
                )
                original = tuple(
                    cur.execute(
                        "SELECT * FROM note_sync_publication_intents"
                    ).fetchone()
                )
        finally:
            old.close_connection()
    db = CharactersRAGDB(path, client_id="a")
    try:
        pub = publisher(db, Transport())
        pub.attach_writer(last_server_sequence=0)
        db.update_note(note, {"content": "still local"}, expected_version=1)
        assert (
            tuple(
                db.get_connection()
                .execute("SELECT * FROM note_sync_publication_intents")
                .fetchone()
            )
            == original
        )
        assert not queue(db)
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_scope_switched_by_post_response_readiness_cannot_commit_ack(db):
    client = Transport()
    pub = publisher(db, client)
    pub.attach_writer(last_server_sequence=0)
    db.add_note("first", "bytes")

    def check():
        if client.requests:
            client.current = ("other", "user")
        return True

    pub.publication_allowed = check
    with pytest.raises(PermissionError):
        await pub.push_next()
    assert len(queue(db)) == 1


@pytest.mark.parametrize(
    "peer_commits", [False, True], ids=["peer-holds-lock", "peer-commits"]
)
def test_cold_fts_create_holds_write_lock_before_implicit_read(db, peer_commits):
    """The first ordinary INSERT compiles FTS triggers and reads notes_fts_config before writing."""
    client = Transport()
    publisher(db, client).attach_writer(last_server_sequence=0)
    peer = CharactersRAGDB(db.db_path_str, client_id="a")
    try:
        publisher(peer, client).attach_writer(last_server_sequence=0)
        peer_conn = peer.get_connection()
        # The schedule is synchronous. A competing writer must report the lock
        # immediately instead of waiting for this trace callback to return.
        peer_conn.execute("PRAGMA busy_timeout = 0")
        saw_fts_read = False
        attempts = []

        def interleave(sql):
            nonlocal saw_fts_read
            if sql.lstrip().upper().startswith("SELECT") and "notes_fts_config" in sql:
                saw_fts_read = True
            if (
                not saw_fts_read
                or attempts
                or not sql.lstrip().upper().startswith("INSERT INTO NOTES ")
            ):
                return
            try:
                peer_conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                attempts.append(exc.sqlite_errorcode)
                return
            attempts.append("entered")
            peer.add_note(
                "Peer", "another body", note_id="peer", cursor=peer_conn.cursor()
            )
            if peer_commits:
                peer_conn.commit()

        conn = db.get_connection()
        conn.set_trace_callback(interleave)
        error = None
        try:
            db.add_note("First", "first body", note_id="first")
        except sqlite3.OperationalError as exc:
            error = exc.sqlite_errorname
        finally:
            conn.set_trace_callback(None)
            if peer_conn.in_transaction:
                peer_conn.commit()
        assert error is None, error
        assert attempts == [sqlite3.SQLITE_BUSY]
        peer.add_note("Peer", "another body", note_id="peer")
        assert [
            (row["local_note_id"], row["client_sequence"]) for row in queue(db)
        ] == [("first", 1), ("peer", 2)]
        assert db.get_note_by_id("first")["content"] == "first body"
        assert db.get_note_by_id("peer")["content"] == "another body"
    finally:
        peer.close_connection()
