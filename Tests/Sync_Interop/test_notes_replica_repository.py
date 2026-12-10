"""Real ChaChaNotes coverage for incoming server-trusted Notes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sqlite3
from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.tldw_api import SyncV2Envelope


def envelope(number=1, *, value=None, previous=None, tombstone=False, **changes):
    payload = {} if tombstone else {"title": "  A & B  ", "content": "needle\n> 猫"}
    if value is not None:
        payload = value
    data = dict(
        client_envelope_id=f"event-{number}",
        dataset_id="ds",
        domain="notes.note",
        object_id="note-1",
        operation="tombstone" if tombstone else "upsert",
        deleted=tombstone,
        object_revision=number,
        server_cursor=number * 3,
        apply_status="applied",
        payload=payload,
        payload_hash=canonical_payload_hash(payload),
    )
    if previous is not None:
        data.update(
            base_object_revision=previous.object_revision,
            base_object_hash=previous.payload_hash,
            base_server_cursor=previous.server_cursor,
        )
    return SyncV2Envelope(**(data | changes))


def replica(db, principal="alice", **kwargs):
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository

    return NotesReplicaRepository(
        db,
        server_profile_id="home",
        authenticated_principal_id=principal,
        dataset_id="ds",
        **kwargs,
    )


def recorded_source_head(number=4, *, routing=None, **changes):
    """A server-pulled Note recorded from the owner's existing product row."""
    from tldw_chatbook.tldw_api import SyncV2PullResponse

    data = envelope(number, **changes).model_dump()
    data.update(
        device_id="server-origin",
        mutation_group_id="group-1",
        mutation_step=0,
        mutation_step_count=2,
        mutation_plan_hash="a" * 64,
        routing_metadata={
            "origin": "server",
            "source": "notes-provenance-bootstrap",
            "server_device_id": "server-origin",
            "server_owner_user_id": "alice",
            "bootstrap_id": "bootstrap-1",
            "notes_provenance_parent_version": number,
            **(routing or {}),
        },
    )
    return SyncV2PullResponse.model_validate(
        {"dataset_id": "ds", "envelopes": [data]}
    ).envelopes[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("group_size", [1, 2])
async def test_recorded_source_head_pulls_at_its_physical_revision(db, group_size):
    from tldw_chatbook.Sync_Interop.notes_m1_flow import NotesM1SyncFlow
    from tldw_chatbook.tldw_api import SyncV2PullResponse

    head = recorded_source_head().model_copy(update={"mutation_step_count": group_size})
    reply = SyncV2PullResponse.model_validate(
        {"dataset_id": "ds", "envelopes": [head.model_dump()], "next_cursor": "12"}
    )
    transport = AsyncMock()
    transport.pull_sync_v2_envelopes.return_value = reply
    owner = replica(db)
    flow = NotesM1SyncFlow(
        client=transport,
        builder=None,
        mirror=None,
        local_store=owner,
        dataset_id="ds",
        device_id="device-a",
    )
    assert (await flow.pull(cursor=0))["applied"] == 1
    db.close_connection()
    assert (await flow.pull(cursor=0))["noop"] == 1
    assert db.get_note_by_id("note-1")["version"] == 1
    successor = envelope(5, previous=head)
    assert (
        owner.apply_note_envelope(
            successor.model_copy(update={"base_object_revision": 1})
        )["status"]
        == "conflict"
    )
    assert owner.apply_note_envelope(successor)["status"] == "applied"
    assert db.get_note_by_id("note-1")["version"] == 2


def test_recorded_trash_keeps_recoverable_bytes_links_and_witness(db):
    payload = {
        "title": " Original ",
        "content": "exact\n[link](note://target)",
        "conversation_id": "c",
        "message_id": "m",
    }
    trash = recorded_source_head(tombstone=True, value=payload)
    assert (
        replica(db).apply_note_envelope(trash)["conflict_type"]
        == "missing_note_dependency"
    )

    def verify(cursor, scope, conversation, message):
        return cursor.connection.in_transaction and (scope, conversation, message) == (
            ("home", "alice", "ds"),
            "c",
            "m",
        )

    owner = replica(db, dependencies_present=verify)
    assert owner.apply_note_envelope(trash)["status"] == "applied"
    db.close_connection()
    assert owner.apply_note_envelope(trash)["status"] == "noop"
    conn = db.get_connection()
    row = conn.execute("SELECT * FROM notes WHERE id='note-1'").fetchone()
    assert {key: row[key] for key in payload} == payload
    assert (row["deleted"], row["version"]) == (1, 1)
    assert db.get_note_by_id("note-1") is None
    assert (
        conn.execute(
            "SELECT target_note_id FROM note_links WHERE source_note_id='note-1'"
        ).fetchone()[0]
        == "target"
    )
    assert (
        conn.execute("SELECT local_note_id FROM note_sync_replica_rows").fetchone()[0]
        == "note-1"
    )
    assert (
        owner.apply_note_envelope(envelope(5, previous=trash))["status"] == "conflict"
    )
    restore = envelope(
        5, previous=trash, value=payload, routing_metadata={"restore_intent": True}
    )
    assert owner.apply_note_envelope(restore)["status"] == "applied"
    assert db.get_note_by_id("note-1")["content"] == payload["content"]


@pytest.mark.parametrize(
    "change",
    [
        {"device_id": "peer"},
        {"mutation_group_id": None},
        {"mutation_group_id": " "},
        {"mutation_step": 2},
        {"mutation_step_count": None},
        {"mutation_plan_hash": "invalid"},
        {"base_server_cursor": 3},
    ],
)
def test_invalid_recorded_source_identity_is_rejected_even_at_revision_one(db, change):
    claimed = recorded_source_head(1).model_copy(update=change)
    assert replica(db).apply_note_envelope(claimed)["status"] == "conflict"
    assert db.get_note_by_id("note-1") is None


@pytest.mark.parametrize(
    "routing",
    [
        {"origin": "peer"},
        {"source": "other"},
        {"server_owner_user_id": "bob"},
        {"server_device_id": "peer"},
        {"bootstrap_id": " "},
        {"notes_provenance_parent_version": True},
        {"notes_provenance_parent_version": 2},
    ],
)
def test_invalid_recorded_source_routing_is_rejected_even_at_revision_one(db, routing):
    assert (
        replica(db).apply_note_envelope(recorded_source_head(1, routing=routing))[
            "status"
        ]
        == "conflict"
    )
    assert db.get_note_by_id("note-1") is None


def test_recoverable_trash_payload_is_exclusive_to_validated_recorded_source(db):
    owner = replica(db)
    for payload in (
        {},
        {"reason": "deleted"},
        {"title": "T", "content": "C", "other": "untrusted"},
    ):
        assert (
            owner.apply_note_envelope(
                recorded_source_head(1, tombstone=True, value=payload)
            )["status"]
            == "conflict"
        )
    assert owner.apply_note_envelope(envelope(4))["status"] == "conflict"
    assert (
        owner.apply_note_envelope(
            envelope(tombstone=True, value={"title": "T", "content": "C"})
        )["status"]
        == "applied"
    )
    assert db.get_connection().execute("SELECT count(*) FROM notes").fetchone()[0] == 0


@pytest.mark.parametrize(
    "difference",
    [
        {"mutation_group_id": "other"},
        {"mutation_step": 1},
        {"mutation_step_count": 3},
        {"mutation_plan_hash": "b" * 64},
    ],
)
def test_recorded_source_replay_binds_server_group(db, difference):
    head = recorded_source_head()
    owner = replica(db)
    assert owner.apply_note_envelope(head)["status"] == "applied"
    assert (
        owner.apply_note_envelope(head.model_copy(update=difference))["status"]
        == "conflict"
    )


def test_ordinary_receipt_and_push_bytes_remain_compatible_with_ungrouped_records(db):
    from tldw_chatbook.tldw_api import SyncV2PushRequest

    assert (
        "object_id"
        in SyncV2Envelope.model_json_schema(mode="serialization")["properties"]
    )
    ordinary = envelope()
    owner = replica(db)
    assert owner.apply_note_envelope(ordinary)["status"] == "applied"
    receipt = (
        db.get_connection()
        .execute("SELECT envelope_fingerprint FROM note_sync_replica_receipts")
        .fetchone()[0]
    )
    # Written by v91 before recorded server groups were represented in the wire DTO.
    assert (
        receipt
        == "sha256:ca62816d754ec19fd80e751538b135380ab1fc41321c70e4c4d18bd7b7058235"
    )
    request = SyncV2PushRequest(
        dataset_id="ds", device_id="device-a", envelopes=[ordinary]
    )
    assert not {
        "mutation_group_id",
        "mutation_step",
        "mutation_step_count",
        "mutation_plan_hash",
    }.intersection(request.model_dump()["envelopes"][0])


@pytest.fixture
def db(tmp_path):
    database = CharactersRAGDB(tmp_path / "owner.db", client_id="device-a")
    try:
        yield database
    finally:
        database.close_connection()


def test_migrates_preexisting_note_without_adopting_it(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 90)
        old = CharactersRAGDB(path, client_id="old")
        try:
            old.add_note("Original", "original bytes", note_id="note-1")
        finally:
            old.close_connection()
    db = CharactersRAGDB(path, client_id="new")
    try:
        assert db._get_db_version(db.get_connection()) >= 91
        assert (
            replica(db).apply_note_envelope(envelope())["conflict_type"]
            == "note_identity_collision"
        )
        note = db.get_note_by_id("note-1")
        assert (
            note["content"],
            note["version"],
            note["conversation_id"],
            note["message_id"],
        ) == ("original bytes", 1, None, None)
    finally:
        db.close_connection()


def test_committed_pull_survives_restart_and_replays_via_normal_applier(db):
    incoming = envelope()

    def apply():
        return SyncEnvelopeApplier(local_store=replica(db), dataset_id="ds").apply(
            incoming
        )["status"]

    assert apply() == "applied"
    db.close_connection()  # Lost transport checkpoint after a committed owner write.
    assert apply() == "noop"
    note = db.get_note_by_id("note-1")
    assert (note["title"], note["content"], note["version"]) == (
        "  A & B  ",
        "needle\n> 猫",
        1,
    )
    con = db.get_connection()
    assert (
        con.execute(
            "SELECT count(*) FROM notes_fts WHERE notes_fts MATCH 'needle'"
        ).fetchone()[0]
        == 1
    )
    assert (
        con.execute("SELECT count(*) FROM note_sync_replica_receipts").fetchone()[0]
        == 1
    )
    assert (
        con.execute("SELECT count(*) FROM note_sync_publication_intents").fetchone()[0]
        == 0
    )


def test_receipt_failure_rolls_back_product_links_and_head(db):
    db.get_connection().execute("""CREATE TEMP TRIGGER fail_apply BEFORE INSERT ON note_sync_replica_receipts
        BEGIN SELECT RAISE(ABORT, 'injected receipt commit failure'); END""")
    with pytest.raises(sqlite3.DatabaseError):
        replica(db).apply_note_envelope(envelope())
    db.close_connection()
    assert db.get_note_by_id("note-1") is None
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_heads")
        .fetchone()[0]
        == 0
    )
    assert replica(db).apply_note_envelope(envelope())["status"] == "applied"


def test_dirty_note_and_reused_identity_keep_original_head(db):
    source = replica(db)
    one = envelope()
    assert source.apply_note_envelope(one)["status"] == "applied"
    assert (
        source.apply_note_envelope(envelope(value={"title": "B", "content": "B"}))[
            "status"
        ]
        == "conflict"
    )
    assert replica(db, "bob").apply_note_envelope(one)["status"] == "conflict"
    db.update_note("note-1", {"content": "unsent edit"}, expected_version=1)
    two = envelope(2, previous=one, value={"title": "B", "content": "remote"})
    assert source.apply_note_envelope(two)["conflict_type"] == "note_local_edit"
    db.close_connection()
    assert db.get_note_by_id("note-1")["content"] == "unsent edit"
    assert (
        db.get_connection()
        .execute("SELECT server_cursor FROM note_sync_replica_heads")
        .fetchone()[0]
        == 3
    )


def test_lifecycle_requires_exact_base_and_explicit_restore(db):
    store = replica(db)
    one = envelope()
    delete = envelope(2, previous=one, tombstone=True)
    assert store.apply_note_envelope(one)["status"] == "applied"
    assert (
        store.apply_note_envelope(envelope(2, previous=one, base_server_cursor=2))[
            "status"
        ]
        == "conflict"
    )
    assert store.apply_note_envelope(delete)["status"] == "applied"
    assert db.get_note_by_id("note-1") is None
    assert (
        store.apply_note_envelope(envelope(3, previous=delete))["status"] == "conflict"
    )
    restore = envelope(3, previous=delete, routing_metadata={"restore_intent": True})
    assert store.apply_note_envelope(restore)["status"] == "applied"
    assert store.apply_note_envelope(one)["status"] == "noop"
    assert db.get_note_by_id("note-1")["version"] == 3


def test_dependency_requires_owner_proof_for_both_associations(db):
    incoming = envelope(
        value={
            "title": "linked",
            "content": "body",
            "conversation_id": "conv-remote",
            "message_id": "msg-remote",
        }
    )
    assert (
        replica(db).apply_note_envelope(incoming)["conflict_type"]
        == "missing_note_dependency"
    )
    assert db.get_note_by_id("note-1") is None
    calls = []

    def verify(cursor, scope, conversation_id, message_id):
        assert cursor.connection.in_transaction
        calls.append((scope, conversation_id, message_id))
        return (scope, conversation_id, message_id) == (
            ("home", "alice", "ds"),
            "conv-remote",
            "msg-remote",
        )

    assert (
        replica(db, dependencies_present=verify).apply_note_envelope(incoming)["status"]
        == "applied"
    )
    note = db.get_note_by_id("note-1")
    assert (note["conversation_id"], note["message_id"]) == (
        "conv-remote",
        "msg-remote",
    )
    assert calls == [(("home", "alice", "ds"), "conv-remote", "msg-remote")]


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"dataset_id": "other"},
        {"payload_hash": "sha256:" + "0" * 64},
        {"operation": "append"},
        {"object_revision": None},
        {"server_cursor": None},
        {"routing_metadata": {"restore_intent": False}},
        {"encryption_metadata": {"policy": "client_private_v1"}},
    ],
)
def test_rejects_unqualified_scope_or_wire_data_without_product_writes(db, changes):
    assert replica(db).apply_note_envelope(envelope(**changes))["status"] == "conflict"
    assert db.get_note_by_id("note-1") is None


def test_racing_duplicate_apply_is_exactly_once(db):
    incoming = envelope()

    def apply(_):
        try:
            return replica(db).apply_note_envelope(incoming)["status"]
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(apply, range(2))) == ["applied", "noop"]
    assert db.get_note_by_id("note-1")["version"] == 1


def test_recreated_local_id_does_not_inherit_prior_owner_at_same_version(db):
    owner = replica(db)
    one = envelope()
    assert owner.apply_note_envelope(one)["status"] == "applied"
    with db.transaction(immediate=True) as cursor:
        cursor.execute("DELETE FROM notes WHERE id = ?", ("note-1",))
    db.add_note("Different owner", "unrelated", note_id="note-1")
    two = envelope(2, previous=one)
    assert owner.apply_note_envelope(two)["status"] == "conflict"
    assert db.get_note_by_id("note-1")["content"] == "unrelated"


def test_mixed_domain_restore_selects_explicit_notes_owner_and_storage_path(db):
    from tldw_chatbook.Sync_Interop.notes_local_store import InMemoryNotesStore

    owner = replica(db)
    other_domain_store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(
        local_store=other_domain_store, dataset_id="ds", notes_replica_repository=owner
    )
    assert str(owner.db_path) == db.db_path_str
    assert applier.apply(envelope())["status"] == "applied"
    assert other_domain_store.get("note-1") is None
    wrong_dataset = SyncEnvelopeApplier(
        local_store=other_domain_store,
        dataset_id="foreign",
        notes_replica_repository=owner,
    )
    assert wrong_dataset.apply(envelope())["status"] == "conflict"


def test_no_product_tombstone_reserves_local_id_and_requires_explicit_restore(db):
    owner = replica(db)
    trash = envelope(tombstone=True, value={"reason": "user_deleted"})
    assert owner.apply_note_envelope(trash)["status"] == "applied"
    assert db.get_note_by_id("note-1") is None
    assert (
        db.get_connection()
        .execute("SELECT synced_local_version FROM note_sync_replica_heads")
        .fetchone()[0]
        == 0
    )
    assert (
        owner.apply_note_envelope(envelope(2, previous=trash))["status"] == "conflict"
    )
    restored = envelope(2, previous=trash, routing_metadata={"restore_intent": True})
    assert owner.apply_note_envelope(restored)["status"] == "applied"
    assert db.get_note_by_id("note-1")["version"] == 1
    assert (
        db.get_connection()
        .execute("SELECT object_revision FROM note_sync_replica_heads")
        .fetchone()[0]
        == 2
    )


@pytest.mark.parametrize("status", ["failed", "pending", "conflict", None])
def test_unmaterialized_server_note_preserves_product_and_cursor(db, status):
    incoming = envelope(apply_status=status)
    assert replica(db).apply_note_envelope(incoming)["status"] == "conflict"
    assert db.get_note_by_id("note-1") is None


def test_legacy_body_and_entity_aliases_keep_the_original_wire_head(db):
    old = envelope(
        value={
            "title": "  raw <title>  ",
            "body": "old **Markdown**",
            "conversation_id": None,
            "message_id": None,
        }
    )
    wire = old.model_dump()
    wire.pop("object_id")
    wire.pop("payload")
    wire["payload_clear"] = old.payload
    parsed = SyncV2Envelope.model_validate(wire)
    owner = replica(db)
    assert owner.apply_note_envelope(parsed)["status"] == "applied"
    assert db.get_note_by_id("note-1")["content"] == "old **Markdown**"
    assert (
        db.get_connection()
        .execute("SELECT object_hash FROM note_sync_replica_heads")
        .fetchone()[0]
        == old.payload_hash
    )
    updated = envelope(2, previous=parsed)
    assert owner.apply_note_envelope(updated)["status"] == "applied"
