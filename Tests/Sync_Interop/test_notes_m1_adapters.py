import pytest

from tldw_chatbook.Sync_Interop.notes_local_store import InMemoryNotesStore
from tldw_chatbook.Sync_Interop.notes_mirror import NotesMirror
from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier


def _builder(mirror):
    return SyncEnvelopeBuilder(
        dataset_id="ds_1",
        device_id="dev_1",
        dataset_key=b"x" * 32,
        notes_mirror=mirror,
    )


def test_build_notes_upsert_new_object_has_no_base():
    mirror = NotesMirror(":memory:")
    env = _builder(mirror).build_notes_note_upsert(note_id="n1", title="T", content="B")
    assert env.domain == "notes.note"
    assert env.operation == "upsert"
    assert env.object_id == "n1"
    assert env.payload == {"title": "T", "content": "B"}
    assert env.encryption_policy == "server_trusted_v1"
    assert env.encryption_metadata == {"policy": "server_trusted_v1"}
    assert env.base_object_revision is None and env.base_object_hash is None


def test_build_notes_upsert_update_uses_mirror_base():
    mirror = NotesMirror(":memory:")
    mirror.record(
        "ds_1", "n1", object_revision=1, object_hash="sha256:prev", server_cursor=5
    )
    env = _builder(mirror).build_notes_note_upsert(
        note_id="n1", title="T2", content="B2"
    )
    assert env.base_object_revision == 1
    assert env.base_object_hash == "sha256:prev"
    assert env.base_server_cursor == 5


def test_build_notes_tombstone_requires_mirror_base():
    mirror = NotesMirror(":memory:")
    mirror.record(
        "ds_1", "n1", object_revision=2, object_hash="sha256:p", server_cursor=9
    )
    env = _builder(mirror).build_notes_note_tombstone(note_id="n1")
    assert env.operation == "tombstone" and env.deleted is True
    assert env.base_object_revision == 2 and env.base_object_hash == "sha256:p"


def test_apply_notes_upsert_creates_local_note_and_updates_mirror():
    store = InMemoryNotesStore()
    mirror = NotesMirror(":memory:")
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    from tldw_chatbook.tldw_api import SyncV2Envelope

    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="upsert",
        adapter_version=1,
        payload={"title": "T", "content": "B"},
        payload_hash="sha256:cur",
        object_revision=1,
        server_cursor=10,
        encryption_metadata={"policy": "server_trusted_v1"},
    )
    result = applier.apply(env)
    assert result["status"] == "applied"
    assert store.get("n1") == {"title": "T", "content": "B", "deleted": False}
    assert mirror.get("ds_1", "n1").object_revision == 1

    result2 = applier.apply(env)
    assert result2["status"] in {"applied", "noop"}
    assert store.upsert_calls == 1


def test_apply_notes_upsert_requires_mirror_and_dataset_id():
    from tldw_chatbook.tldw_api import SyncV2Envelope

    store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(local_store=store)
    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="upsert",
        adapter_version=1,
        payload={"title": "T", "content": "B"},
        payload_hash="sha256:cur",
        object_revision=1,
        server_cursor=10,
    )

    with pytest.raises(ValueError, match="notes_mirror and dataset_id"):
        applier.apply(env)


def test_apply_notes_upsert_rejects_missing_required_payload_fields():
    from tldw_chatbook.tldw_api import SyncV2Envelope

    store = InMemoryNotesStore()
    mirror = NotesMirror(":memory:")
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="upsert",
        adapter_version=1,
        payload={"content": "B"},
        payload_hash="sha256:cur",
        object_revision=1,
        server_cursor=10,
    )

    result = applier.apply(env)

    assert result["status"] == "conflict"
    assert result["conflict"]["conflict_type"] == "invalid_notes_payload"
    assert store.get("n1") is None
    assert mirror.get("ds_1", "n1") is None


@pytest.mark.parametrize(
    "links",
    [
        {},
        {"conversation_id": "conv-7", "message_id": "msg-3"},
        {"conversation_id": None, "message_id": None},
    ],
)
def test_apply_preserves_canonical_markdown_and_backlinks(links):
    from tldw_chatbook.tldw_api import SyncV2Envelope

    store = InMemoryNotesStore()
    mirror = NotesMirror(":memory:")
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="upsert",
        adapter_version=1,
        payload={"title": "  A & B  ", "content": "  <b>café</b> & thé\n", **links},
        payload_hash="sha256:cur",
        object_revision=1,
        server_cursor=10,
    )

    result = applier.apply(env)

    assert result["status"] == "applied"
    assert store.get("n1") == {
        "title": "  A & B  ",
        "content": "  <b>café</b> & thé\n",
        **links,
        "deleted": False,
    }


def test_build_linked_note_hashes_its_backlinks():
    from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash

    payload = {
        "title": "  Research  ",
        "content": "A & B",
        "conversation_id": "conversation-7",
        "message_id": "message-3",
    }
    env = _builder(NotesMirror()).build_notes_note_upsert(note_id="n1", **payload)

    assert env.payload == payload
    assert env.payload_hash == canonical_payload_hash(payload)


@pytest.mark.parametrize(
    "invalid",
    [
        {"title": "  "},
        {"title": "t" * 256},
        {"content": ""},
        {"content": "x" * 5_000_001},
        {"message_id": 42},
        {"conversation_id": []},
        {"unrecognized": "value"},
    ],
    ids=[
        "blank-title",
        "long-title",
        "empty-content",
        "long-content",
        "message-type",
        "conversation-type",
        "unknown-field",
    ],
)
def test_invalid_note_keeps_previous_row_and_mirror(invalid):
    mirror = NotesMirror()
    store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    first = _builder(mirror).build_notes_note_upsert(
        note_id="n1", title="T", content="B"
    )
    first = first.model_copy(update={"object_revision": 1, "server_cursor": 1})
    assert applier.apply(first)["status"] == "applied"
    old_head = mirror.get("ds_1", "n1")
    second = first.model_copy(
        update={
            "object_revision": 2,
            "server_cursor": 2,
            "payload_hash": "new-hash",
            "payload": {**first.payload, **invalid},
        }
    )

    assert applier.apply(second)["status"] == "conflict"
    assert store.get("n1") == {"title": "T", "content": "B", "deleted": False}
    assert mirror.get("ds_1", "n1") == old_head


def test_historical_body_alias_can_still_be_pulled():
    mirror = NotesMirror()
    store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    env = _builder(mirror).build_notes_note_upsert(note_id="n1", title="T", content=" ")
    env = env.model_copy(
        update={
            "payload": {"title": "T", "body": " "},
            "server_cursor": 1,
            "object_revision": 1,
        }
    )

    assert applier.apply(env)["status"] == "applied"
    assert store.get("n1")["content"] == " "


def test_builder_rejects_over_limit_input_without_truncating():
    with pytest.raises(ValueError, match="Invalid version-1 notes.note payload"):
        _builder(NotesMirror()).build_notes_note_upsert(
            note_id="n1", title="T" * 256, content="B"
        )


def test_note_wire_revisions_follow_the_accepted_head():
    mirror = NotesMirror()
    builder = _builder(mirror)
    first = builder.build_notes_note_upsert(note_id="n1", title="T", content="B")
    assert first.object_revision == 1
    mirror.record(
        "ds_1", "n1", object_revision=4, server_cursor=12, object_hash="older"
    )
    edited = builder.build_notes_note_upsert(note_id="n1", title="T", content="B+")
    deleted = builder.build_notes_note_tombstone(note_id="n1")
    assert (edited.object_revision, deleted.object_revision) == (5, 5)


def test_pull_missing_server_revision_leaves_content_and_mirror_unapplied():
    mirror = NotesMirror()
    store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    env = _builder(mirror).build_notes_note_upsert(note_id="n1", title="T", content="B")
    received = env.model_copy(update={"object_revision": None, "server_cursor": 12})
    assert applier.apply(received)["status"] == "conflict"
    assert store.get("n1") is None
    assert mirror.get("ds_1", "n1") is None


def test_note_mutation_id_tracks_the_base_and_explicit_restore():
    mirror = NotesMirror()
    builder = _builder(mirror)
    data = {"note_id": "n1", "title": "A", "content": "same text"}
    original = builder.build_notes_note_upsert(**data)
    mirror.record(
        "ds_1", "n1", object_revision=2, server_cursor=9, object_hash="hash-B"
    )
    edit = builder.build_notes_note_upsert(**data)
    assert edit.client_envelope_id != original.client_envelope_id
    assert (
        builder.build_notes_note_upsert(**data).client_envelope_id
        == edit.client_envelope_id
    )
    restore = builder.build_notes_note_upsert(**data, restore_intent=True)
    assert restore.routing_metadata == {"restore_intent": True}
    assert (
        restore.base_server_cursor,
        restore.base_object_revision,
        restore.base_object_hash,
    ) == (9, 2, "hash-B")
    assert restore.client_envelope_id != edit.client_envelope_id
    assert (
        builder.build_notes_note_upsert(**data, restore_intent=True).client_envelope_id
        == restore.client_envelope_id
    )


def test_restore_cannot_be_built_without_a_known_head():
    with pytest.raises(ValueError, match="restore"):
        _builder(NotesMirror()).build_notes_note_upsert(
            note_id="n1", title="A", content="B", restore_intent=True
        )


def test_tombstone_rebuilt_at_same_head_is_the_same_mutation():
    builder = _builder(NotesMirror())
    first = builder.build_notes_note_tombstone(note_id="n1")
    retry = builder.build_notes_note_tombstone(note_id="n1")
    assert (retry.client_envelope_id, retry.payload) == (
        first.client_envelope_id,
        first.payload,
    )


def test_pull_same_revision_different_hash_keeps_accepted_note():
    mirror = NotesMirror()
    store = InMemoryNotesStore()
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    first = _builder(mirror).build_notes_note_upsert(
        note_id="n1", title="T", content="original"
    )
    first = first.model_copy(update={"object_revision": 1, "server_cursor": 8})
    assert applier.apply(first)["status"] == "applied"
    divergent = first.model_copy(
        update={
            "payload_hash": "different",
            "payload": {"title": "T", "content": "different"},
        }
    )
    assert applier.apply(divergent)["status"] == "conflict"
    assert store.get("n1")["content"] == "original"
    assert mirror.get("ds_1", "n1").object_hash == first.payload_hash


def test_apply_notes_tombstone_soft_deletes():
    store = InMemoryNotesStore()
    store.upsert_note("n1", {"title": "T", "content": "B"}, object_revision=1)
    mirror = NotesMirror(":memory:")
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    from tldw_chatbook.tldw_api import SyncV2Envelope

    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="tombstone",
        adapter_version=1,
        deleted=True,
        payload={"deleted_at": "t"},
        payload_hash="sha256:t",
        object_revision=2,
        server_cursor=11,
    )
    applier.apply(env)
    assert store.get("n1")["deleted"] is True


def test_apply_drops_stale_older_revision_envelope():
    from tldw_chatbook.tldw_api import SyncV2Envelope

    store = InMemoryNotesStore()
    mirror = NotesMirror(":memory:")
    mirror.record(
        "ds_1", "n1", object_revision=5, object_hash="sha256:newer", server_cursor=50
    )
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    stale = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="upsert",
        adapter_version=1,
        payload={"title": "OLD", "content": "OLD"},
        payload_hash="sha256:older",
        object_revision=3,
        server_cursor=30,
    )
    result = applier.apply(stale)
    assert result["status"] == "noop"
    assert store.upsert_calls == 0
    # mirror not rolled back
    assert mirror.get("ds_1", "n1").object_revision == 5


def test_apply_tombstone_reapply_is_noop():
    from tldw_chatbook.tldw_api import SyncV2Envelope

    store = InMemoryNotesStore()
    mirror = NotesMirror(":memory:")
    applier = SyncEnvelopeApplier(
        local_store=store, notes_mirror=mirror, dataset_id="ds_1"
    )
    env = SyncV2Envelope(
        client_envelope_id="c",
        dataset_id="ds_1",
        domain="notes.note",
        object_id="n1",
        operation="tombstone",
        adapter_version=1,
        deleted=True,
        payload={"deleted_at": "t"},
        payload_hash="sha256:t",
        object_revision=2,
        server_cursor=11,
    )
    applier.apply(env)
    before = store.delete_calls
    applier.apply(env)  # re-apply
    assert store.delete_calls == before  # no second soft-delete
