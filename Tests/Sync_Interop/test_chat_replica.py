"""Exercise the canonical Chat owner through ordinary file-backed product writes."""

import itertools
import sqlite3
from datetime import UTC, datetime

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.chat_replica import ChatReplicaOwner, ChatSyncHold
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.tldw_api import SyncV2Envelope, SyncV2PushResponse
from Tests.Chat.test_console_terminal_citation_persistence import (
    real_citation_stack_factory as real_citation_stack_factory,
)


def owner(db, **options):
    result = ChatReplicaOwner(
        db,
        server_profile_id="profile",
        authenticated_principal_id="alice",
        dataset_id="ds",
        device_id="one",
        **options,
    )
    result.bind()
    return result


@pytest.fixture
def db(tmp_path):
    database = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    yield database
    database.close_connection()


def accepted(request, cursor):
    event = request.envelopes[0]
    return SyncV2PushResponse(
        dataset_id="ds",
        accepted=[
            dict(
                client_envelope_id=event.client_envelope_id,
                domain=event.domain,
                object_id=event.object_id,
                object_revision=event.object_revision,
                server_cursor=cursor,
                apply_status="applied",
            )
        ],
    )


def incoming(domain, object_id, operation, payload, cursor, previous=None):
    return SyncV2Envelope(
        client_envelope_id=f"home-{cursor}",
        device_id="server-origin",
        routing_metadata={
            "origin": "server",
            "server_device_id": "server-origin",
            "server_owner_user_id": "alice",
        },
        dataset_id="ds",
        domain=domain,
        object_id=object_id,
        operation=operation,
        parent_id=payload.get("conversation_id"),
        deleted=operation == "tombstone",
        payload=payload,
        payload_hash=canonical_payload_hash(payload),
        object_revision=previous.object_revision + 1 if previous else 1,
        base_object_revision=previous.object_revision if previous else None,
        base_object_hash=previous.payload_hash if previous else None,
        base_server_cursor=previous.server_cursor if previous else None,
        server_cursor=cursor,
        apply_status="applied",
    )


def test_first_link_captures_edits_and_builds_parent_before_children(db):
    db.add_conversation({"id": "c", "title": "Original"})
    db.add_message(
        {"id": "z", "conversation_id": "c", "sender": "user", "content": "Question"}
    )
    db.add_message(
        {
            "id": "a",
            "conversation_id": "c",
            "parent_message_id": "z",
            "sender": "assistant",
            "content": "Reply",
        }
    )
    replica = owner(db)
    assert not replica.scan_page(limit=1)
    db.update_conversation("c", {"title": "Offline edit"}, 1)
    while not replica.scan_page(limit=1):
        pass
    seq = itertools.count(15)
    reserve = lambda cursor: next(seq)
    frozen = replica.next_request(reserve)
    assert frozen.envelopes[0].payload["title"] == "Original"
    # A reopened handle must reuse the sequence, bytes, and immutable local version.
    db.close_connection()
    replica = owner(db)
    assert replica.next_request(lambda c: pytest.fail("reserved twice")) == frozen
    replica.acknowledge(frozen, accepted(frozen, 30))
    replica.acknowledge(frozen, accepted(frozen, 30))
    observed = []
    for cursor in itertools.count(31):
        request = replica.next_request(reserve)
        if request is None:
            break
        event = request.envelopes[0]
        observed.append((event.object_id, event.payload))
        if event.object_id == "c":
            assert event.base_server_cursor == 30
            assert event.base_object_hash == frozen.envelopes[0].payload_hash
        replica.acknowledge(request, accepted(request, cursor))
    assert [obj for obj, payload in observed if obj != "c"] == ["z", "a"]
    assert any(obj == "c" and p["title"] == "Offline edit" for obj, p in observed)


def test_remote_tree_replay_and_native_update(db):
    replica = owner(db)
    first = incoming(
        "chat.conversation", "c", "upsert", {"title": "From home", "root_id": "c"}, 14
    )
    user = incoming(
        "chat.message",
        "u",
        "append",
        {
            "conversation_id": "c",
            "parent_message_id": None,
            "sender": "user",
            "content": "Hello",
        },
        15,
    )
    reply = incoming(
        "chat.message",
        "a",
        "append",
        {
            "conversation_id": "c",
            "parent_message_id": "u",
            "sender": "assistant",
            "content": "World",
        },
        16,
    )
    replica.apply(first)
    with pytest.raises(ChatSyncHold, match="parent"):
        replica.apply(reply)
    replica.apply(user)
    replica.apply(reply)
    db.close_connection()
    replica = owner(db)
    replica.apply(reply)
    assert db.get_conversation_by_id("c")["title"] == "From home"
    assert db.get_message_by_id("a")["parent_message_id"] == "u"
    assert db.get_message_by_id("a")["role"] == "assistant"
    assert replica.next_request(lambda c: 1) is None
    db.update_conversation("c", {"title": "Local reply"}, 1)
    delete = incoming(
        "chat.conversation", "c", "tombstone", {"id": "c", "deleted": True}, 19, first
    )
    with pytest.raises(ChatSyncHold):
        replica.apply(delete)
    assert db.get_conversation_by_id("c")["title"] == "Local reply"
    request = replica.next_request(lambda c: 1)
    assert request.envelopes[0].base_object_hash == first.payload_hash
    with pytest.raises(ChatSyncHold):
        replica.acknowledge(request, SyncV2PushResponse(dataset_id="other"))
    assert replica.next_request(lambda c: 5) == request


def test_unclaimed_collisions_and_transaction_failure_do_not_change_history(db):
    db.add_conversation({"id": "private", "title": "Private local title"})
    replica = owner(db)
    event = incoming(
        "chat.conversation", "private", "upsert", {"title": "Different home title"}, 2
    )
    with pytest.raises(ChatSyncHold, match="collision"):
        replica.apply(event)
    assert db.get_conversation_by_id("private")["title"] == "Private local title"
    with db.transaction() as cursor:
        cursor.execute("""CREATE TEMP TRIGGER fail_receipt BEFORE INSERT ON chat_sync_receipts
                          BEGIN SELECT RAISE(ABORT,'fail receipt'); END""")
    event = incoming("chat.conversation", "remote", "upsert", {"title": "Home"}, 3)
    with pytest.raises(sqlite3.IntegrityError):
        replica.apply(event)
    assert db.get_conversation_by_id("remote") is None
    assert (
        not db.get_connection().execute("SELECT 1 FROM chat_sync_receipts").fetchone()
    )


@pytest.mark.parametrize("auth_error", [PermissionError, ValueError, RuntimeError])
def test_off_account_write_is_content_free_and_never_published(db, auth_error):
    active = [True]

    def check():
        if not active[0]:
            raise auth_error("changed account")

    replica = owner(db, check_scope=check)
    active[0] = False
    db.add_conversation({"id": "b", "title": "Private to another account"})
    active[0] = True
    with pytest.raises(ChatSyncHold, match="unverified"):
        replica.next_request(lambda c: 1)
    row = (
        db.get_connection()
        .execute("SELECT payload_json FROM chat_sync_intents")
        .fetchone()
    )
    assert row[0] is None


def test_unknown_fields_or_immutable_message_edits_hold(db):
    replica = owner(db)
    parent = incoming("chat.conversation", "c", "upsert", {"title": "Chat"}, 1)
    replica.apply(parent)
    payload = {"conversation_id": "c", "sender": "user", "content": "First"}
    event = incoming("chat.message", "m", "append", payload, 2)
    with pytest.raises(ChatSyncHold):
        replica.apply(
            incoming("chat.message", "m", "append", {**payload, "private_blob": "x"}, 2)
        )
    replica.apply(event)
    with pytest.raises(ChatSyncHold):
        replica.apply(
            incoming(
                "chat.message",
                "m",
                "append",
                {**payload, "content": "Rewrite"},
                3,
                event,
            )
        )
    assert db.get_message_by_id("m")["content"] == "First"
    deleted = incoming(
        "chat.message",
        "m",
        "tombstone",
        {"id": "m", "conversation_id": "c", "deleted": True},
        4,
        event,
    )
    replica.apply(deleted)
    replica.apply(deleted)
    assert db.get_connection().execute(
        "SELECT content,deleted FROM messages WHERE id='m'"
    ).fetchone()[:] == ("First", 1)


def test_default_console_session_and_ordinary_messages_qualify(db):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import (
        ConsoleChatStore,
        ConsoleMessageRole,
    )

    replica = owner(db)
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.create_session(title="Console transcript")
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Question", persist=True
    )
    store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="Answer", persist=True
    )
    requests = []
    for sequence in range(1, 6):
        request = replica.next_request(lambda c, n=sequence: n)
        if request is None:
            break
        requests.append(request.envelopes[0])
        replica.acknowledge(request, accepted(request, sequence + 10))
    assert [e.domain for e in requests] == [
        "chat.conversation",
        "chat.message",
        "chat.message",
    ]
    assert requests[0].payload["assistant_kind"] is None
    assert requests[1].payload["content"] == "Question"
    assert requests[2].payload["parent_message_id"] == requests[1].object_id


def test_uncertain_response_retries_but_definitive_rejection_allows_other_chats(db):
    replica = owner(db)
    for key in ("first", "second"):
        db.add_conversation({"id": key, "title": key})
    request = replica.next_request(lambda c: 10)
    with pytest.raises(ChatSyncHold):
        replica.acknowledge(request, SyncV2PushResponse(dataset_id="ds"))
    assert replica.next_request(lambda c: 11) == request
    rejected = SyncV2PushResponse(
        dataset_id="ds",
        rejected=[
            {
                "client_envelope_id": request.envelopes[0].client_envelope_id,
                "error_code": "unsupported_operation",
                "message": "rejected",
            }
        ],
    )
    with pytest.raises(ChatSyncHold):
        replica.acknowledge(request, rejected)
    assert replica.next_request(lambda c: 11).envelopes[0].object_id == "second"
    assert db.get_conversation_by_id("first")["title"] == "first"


def test_personal_parent_delete_preserves_unpublished_local_reply(db):
    replica = owner(db)
    start = incoming("chat.conversation", "c", "upsert", {"title": "Home"}, 1)
    replica.apply(start)
    db.add_message(
        {"id": "offline", "conversation_id": "c", "sender": "user", "content": "Draft"}
    )
    with pytest.raises(ChatSyncHold):
        replica.apply(
            incoming(
                "chat.conversation",
                "c",
                "tombstone",
                {"id": "c", "deleted": True},
                2,
                start,
            )
        )
    assert db.get_conversation_by_id("c")["title"] == "Home"
    assert db.get_message_by_id("offline")["content"] == "Draft"


def test_inflight_assistant_cannot_publish_partial_text_and_releases_at_settlement(db):
    replica = owner(db)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Home"}, 1))
    db.add_message(
        {
            "id": "progress",
            "conversation_id": "c",
            "sender": "assistant",
            "content": "",
            "assistant_generation_state": "accepted",
        }
    )
    with pytest.raises(ChatSyncHold, match="unsettled"):
        replica.next_request(lambda c: 3)
    db.update_message(
        "progress",
        {"content": "Final text", "assistant_generation_state": "complete"},
        1,
    )
    request = replica.next_request(lambda c: 3)
    assert request.envelopes[0].payload["content"] == "Final text"
    replica.acknowledge(request, accepted(request, 2))
    assert replica.next_request(lambda c: 4) is None


def test_chat_queue_and_undo_queries_use_indexes_without_statistics(db):
    conn = db.get_connection()
    assert not conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='sqlite_stat1'"
    ).fetchone()
    queue = conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM chat_sync_intents WHERE domain=? AND object_id=? ORDER BY intent_id LIMIT 1",
        ("chat.message", "m"),
    ).fetchall()
    undo = conn.execute(
        "EXPLAIN QUERY PLAN SELECT 1 FROM chat_sync_undo_items WHERE message_id=? AND tombstone_version=?",
        ("m", 2),
    ).fetchall()
    assert any("chat_sync_intents_object" in row[3] for row in queue)
    assert any("chat_sync_undo_message" in row[3] for row in undo)
    review = conn.execute(
        "EXPLAIN QUERY PLAN SELECT 1 FROM chat_sync_review_holds WHERE conversation_id=? AND server_cursor<=?",
        ("c", 3),
    ).fetchall()
    assert any("chat_sync_review_conversation" in row[3] for row in review)


def test_receipt_probe_remembers_only_local_ack_and_outbox_skips_conflicted_tree(db):
    replica = owner(db)
    replica.apply(
        incoming("chat.conversation", "other-home", "upsert", {"title": "Other"}, 1)
    )
    assert replica.last_published() is None
    db.add_conversation({"id": "held", "title": "Colliding"})
    db.add_message(
        {
            "id": "held-child",
            "conversation_id": "held",
            "sender": "user",
            "content": "Draft",
        }
    )
    db.add_conversation({"id": "own", "title": "Independent"})
    collision = incoming("chat.conversation", "held", "upsert", {"title": "On home"}, 5)
    replica.hold_incoming(collision, "chat_identity_collision")
    assert replica.first_hold() == (5, "chat_identity_collision")
    req = replica.next_request(lambda c: 7)
    assert req.envelopes[0].object_id == "own"
    replica.acknowledge(req, accepted(req, 9))
    assert replica.last_published() == (9, req.envelopes[0].client_envelope_id)
    replica.apply(
        incoming("chat.conversation", "newer", "upsert", {"title": "Newer"}, 10)
    )
    assert owner(db).last_published() == (9, req.envelopes[0].client_envelope_id)


def test_stored_request_cannot_change_scope_or_body_on_retry(db):
    replica = owner(db)
    db.add_conversation({"id": "c", "title": "Allowed"})
    request = replica.next_request(lambda c: 3)
    event = request.envelopes[0]
    changed = event.model_copy(update={"payload": {"title": "Different"}})
    forged = request.model_copy(update={"envelopes": [changed]})
    with db.transaction() as cursor:
        cursor.execute(
            "UPDATE chat_sync_intents SET request_json=?", (forged.model_dump_json(),)
        )
    with pytest.raises(ChatSyncHold, match="request_mismatch"):
        replica.next_request(lambda c: pytest.fail("reserved twice"))


def test_streaming_console_settlement_sends_visible_answer_and_keeps_local_accounting(
    db,
):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import (
        ConsoleChatStore,
        ConsoleMessageRole,
    )
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.Chat.provider_usage import ProviderUsage

    replica = owner(db)
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.create_session(title="Streaming")
    user = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Question", persist=True
    )
    answer = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
        persist=True,
        defer_terminal_persistence=True,
        metadata=MessageMetadata(provider="local-provenance", model="source-model"),
    )
    store.set_message_usage(answer.id, ProviderUsage(uncached_input=7, output=6))
    store.append_stream_chunk(answer.id, "Exact ")
    store.append_stream_chunk(answer.id, "answer")
    done = store.mark_message_complete(answer.id)
    row = db.get_message_by_id(done.persisted_message_id)
    assert row["assistant_generation_state"] == "complete" and row["usage_json"]
    assert "source-model" in row["metadata_json"]
    sent = []
    for n in range(1, 5):
        req = replica.next_request(lambda c, n=n: n)
        if req is None:
            break
        sent.append(req.envelopes[0])
        replica.acknowledge(req, accepted(req, n))
    assert len(sent) == 3 and sent[-1].payload["content"] == "Exact answer"
    assert sent[-1].payload["parent_message_id"] == user.persisted_message_id
    assert "source-model" not in sent[-1].model_dump_json()


def test_wire_root_siblings_survive_console_legacy_flat_history_repair(db):
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )

    replica = owner(db)
    assert replica.apply(
        incoming("chat.conversation", "c", "upsert", {"title": "Roots"}, 1)
    )
    for n, key in enumerate(("left", "right"), 2):
        env = incoming(
            "chat.message",
            key,
            "append",
            {"conversation_id": "c", "sender": "user", "content": key},
            n,
        )
        assert replica.apply(env)
        assert not replica.apply(env)
    tree = ChatConversationService(db).get_conversation_tree("c")
    nodes = console_messages_from_conversation_tree(tree, db=db)
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    store.restore_persisted_session(
        workspace_id=None,
        title="Roots",
        persisted_conversation_id="c",
        all_nodes=nodes,
        active_leaf_persisted_id="right",
    )
    assert store.get_message(nodes[0].id).parent_message_id is None
    assert store.get_message(nodes[1].id).parent_message_id is None


@pytest.mark.parametrize(
    "kind", ["attachment_only", "attached_after_queue", "canvas_after_ack"]
)
def test_separate_authored_media_is_held_while_an_unrelated_chat_publishes(db, kind):
    from tldw_chatbook.Canvas.repository import CanvasRepository

    replica = owner(db)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Native"}, 1))
    if kind == "attachment_only":
        db.add_message(
            {
                "id": "m",
                "conversation_id": "c",
                "sender": "user",
                "content": "",
                "image_data": b"native-only",
                "image_mime_type": "image/png",
            }
        )
    else:
        db.add_message(
            {
                "id": "m",
                "conversation_id": "c",
                "sender": "assistant",
                "content": "Initial",
            }
        )
        if kind == "attached_after_queue":
            db.set_message_attachments(
                "m", [dict(position=1, data=b"native-only", mime_type="image/png")]
            )
        else:
            req = replica.next_request(lambda c: 1)
            replica.acknowledge(req, accepted(req, 2))
            CanvasRepository(db).create_canvas(
                "c",
                title="Canvas",
                source="<p>local work</p>",
                runtime_profile="canvas-v1",
                actor_kind="assistant",
                origin_message_id="m",
                origin_turn_id="t",
            )
    db.add_conversation({"id": "independent", "title": "Unrelated"})
    req = replica.next_request(lambda c: 8)
    assert req.envelopes[0].object_id == "independent"
    replica.acknowledge(req, accepted(req, 10))
    with pytest.raises(
        ChatSyncHold, match="canvas" if kind == "canvas_after_ack" else "attachment"
    ):
        replica.next_request(lambda c: 9)
    assert db.get_message_by_id("m") is not None


def test_citation_attached_to_acknowledged_message_creates_content_free_dependency_hold(
    real_citation_stack_factory,
):
    from Tests.Chat.test_console_terminal_citation_persistence import (
        _real_captured_builder,
    )

    stack = real_citation_stack_factory("cited-sync")
    replica = owner(stack.db)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Cited"}, 1))
    stack.db.add_message(
        {
            "id": "m",
            "conversation_id": "c",
            "sender": "assistant",
            "content": "Answer [S1]",
        }
    )
    request = replica.next_request(lambda c: 1)
    replica.acknowledge(request, accepted(request, 2))
    builder, prompt_id = _real_captured_builder(stack.repository)
    finished = datetime.now(UTC)
    attempt = builder.record_initial_answer_attempt(
        prompt_evidence_set_id=prompt_id,
        answer_body="Answer [S1]",
        completed_at=finished,
    )
    prepared = stack.repository.prepare_write(
        builder.seal(selected_attempt_id=attempt, sealed_at=finished)
    )
    with stack.db.transaction() as cursor:
        stack.repository.write_prepared(
            cursor,
            prepared,
            message_id="m",
            message_revision=1,
            message_body="Answer [S1]",
        )
    assert (
        stack.db.get_connection()
        .execute("SELECT count(*) FROM rag_message_trace_owners")
        .fetchone()[0]
        == 1
    )
    with pytest.raises(ChatSyncHold, match="citation"):
        replica.next_request(lambda c: 3)


def test_review_replays_exact_held_child_after_parent_arrives(db):
    replica = owner(db)
    child = incoming(
        "chat.message",
        "child",
        "append",
        {"conversation_id": "parent", "sender": "user", "content": "Held"},
        2,
    )
    with pytest.raises(ChatSyncHold) as held:
        replica.apply(child)
    replica.hold_incoming(child, held.value.code)
    assert owner(db).first_hold() == (2, "chat_parent_conversation_unavailable")
    assert replica.apply(
        incoming("chat.conversation", "parent", "upsert", {"title": "Parent"}, 3)
    )
    assert replica.apply(child)
    assert replica.first_hold() is None
    assert not replica.apply(child)


def test_high_first_revision_requires_home_owner_and_an_unbroken_base(db):
    replica = owner(db)
    event = incoming(
        "chat.conversation", "imported", "upsert", {"title": "First local version"}, 11
    )
    capture = {
        "source": "chat-first-link",
        "origin": "server",
        "server_device_id": "server-origin",
        "server_owner_user_id": "alice",
    }
    event = event.model_copy(update={"object_revision": 6, "routing_metadata": capture})
    with pytest.raises(ChatSyncHold):
        replica.apply(
            event.model_copy(
                update={
                    "routing_metadata": {**capture, "server_owner_user_id": "other"}
                }
            )
        )
    with pytest.raises(ChatSyncHold):
        replica.apply(event.model_copy(update={"routing_metadata": {}}))
    assert replica.apply(event)
    db.update_conversation("imported", {"title": "Native edit"}, 1)
    assert replica.next_request(lambda c: 1).envelopes[0].base_object_revision == 6


@pytest.mark.parametrize(
    "device,routing",
    [
        ("server-origin", {}),
        (
            "server-origin",
            {
                "origin": "server",
                "server_device_id": "wrong",
                "server_owner_user_id": "alice",
            },
        ),
        ("peer", {"origin": "server"}),
        ("peer", {"server_device_id": "server-origin"}),
        ("peer", {"server_owner_user_id": "alice"}),
    ],
)
def test_origin_claims_are_reserved_and_cannot_create_product_or_review_rows(
    db, device, routing
):
    replica = owner(db)
    event = incoming(
        "chat.conversation", "c", "upsert", {"title": "Identity"}, 1
    ).model_copy(update={"device_id": device, "routing_metadata": routing})
    with pytest.raises(ChatSyncHold, match="origin"):
        replica.apply(event)
    with pytest.raises(ChatSyncHold, match="origin"):
        replica.hold_incoming(event, "chat_invalid_origin")
    assert replica.first_hold() is None
    assert db.get_conversation_by_id("c") is None


def test_personal_chat_never_stages_or_blocks_on_workspace_history(db):
    db.add_conversation(dict(id="thread", title="Private", scope_type="workspace", workspace_id="project"))
    db.add_message(dict(id="question", conversation_id="thread", sender="user", content="Question"))
    replica = owner(db)
    while not replica.scan_page(limit=1):
        pass
    db.add_message(dict(id="answer", conversation_id="thread", sender="assistant", content="Answer"))
    db.update_conversation("thread", {"title": "Revised"}, 1)
    db.add_conversation(dict(id="personal", title="General"))
    request = replica.next_request(lambda cursor: 1)
    assert request.envelopes[0].object_id == "personal"
    with db.transaction() as cursor:
        assert not cursor.execute(
            "SELECT 1 FROM chat_sync_intents WHERE object_id IN ('thread','question','answer')"
        ).fetchone()


@pytest.mark.parametrize("explicit", [False, True])
def test_conversation_uses_shared_time_for_peer_title_edits(db, explicit):
    replica = owner(db)
    stamp = "2026-12-12T16:15:20.123456+00:00"
    accepted_at = "2026-12-12T16:15:21.123456+00:00"
    payload = {"title": "From home", "root_id": "c"}
    if explicit:
        payload["created_at"] = stamp
    first = incoming("chat.conversation", "c", "upsert", payload, 14)
    first.server_timestamp = accepted_at
    replica.apply(first)
    shared = stamp if explicit else accepted_at
    update = incoming(
        "chat.conversation",
        "c",
        "upsert",
        {**payload, "title": "Peer title", "created_at": shared},
        15,
        first,
    )
    assert replica.apply(update)
    assert db.get_conversation_by_id("c")["title"] == "Peer title"
    changed = incoming(
        "chat.conversation",
        "c",
        "upsert",
        {**update.payload, "created_at": "2026-12-13T00:00:00Z"},
        16,
        update,
    )
    with pytest.raises(ChatSyncHold, match="chat_creation_time_changed"):
        replica.apply(changed)


def test_invalid_fallback_time_leaves_no_conversation_or_receipt(db):
    replica = owner(db)
    first = incoming(
        "chat.conversation", "c", "upsert", {"title": "From home", "root_id": "c"}, 14
    )
    first.server_timestamp = "invalid"
    with pytest.raises(ChatSyncHold, match="chat_invalid_timestamp"):
        replica.apply(first)
    assert db.get_conversation_by_id("c") is None
    first.server_timestamp = None
    first.received_at_server = "2026-12-12T16:15:20Z"
    assert replica.apply(first)
    assert db.get_conversation_by_id("c")["created_at"] == datetime(
        2026, 12, 12, 16, 15, 20, tzinfo=UTC
    )


def _agent_request(db, key, parent, conversation="c"):
    from tldw_chatbook.Chat.message_metadata import MessageMetadata

    db.add_message(
        {
            "id": key, "conversation_id": conversation, "parent_message_id": parent,
            "sender": "user", "content": "SECRET task",
            "metadata_json": MessageMetadata(
                origin="queued_delegation", delegated_run_id="run-1"
            ).to_json(),
        }
    )


@pytest.mark.parametrize("first_link", [False, True], ids=["live", "first_link"])
@pytest.mark.parametrize("top", [False, True], ids=["inside", "at_the_start"])
def test_a_request_sent_to_an_agent_stays_local_without_holding_the_chat(
    db, first_link, top
):
    """ADR-137: later rows sync past it, joined to the last row that did."""
    replica = None if first_link else owner(db)
    db.add_conversation({"id": "c", "title": "Chat"})
    parent = None
    if not top:
        db.add_message(
            {"id": "u1", "conversation_id": "c", "sender": "user", "content": "Q"}
        )
        parent = "u1"
    _agent_request(db, "d1", parent)
    _agent_request(db, "d2", "d1")
    db.add_message(
        {
            "id": "u2", "conversation_id": "c", "parent_message_id": "d2",
            "sender": "user", "content": "later",
        }
    )
    replica = replica or owner(db)
    while not replica.scan_page():
        pass
    sent, sequence = {}, iter(range(1, 100))
    while (request := replica.next_request(lambda _c: next(sequence))) is not None:
        envelope = request.envelopes[0]
        sent[envelope.object_id] = envelope.payload.get("parent_message_id")
        assert "SECRET" not in request.model_dump_json()
        replica.acknowledge(request, accepted(request, next(sequence) + 100))
    assert sent == {"c": None, **({} if top else {"u1": None}), "u2": parent}
    db.soft_delete_message("d2", 1)
    assert replica.next_request(lambda _c: next(sequence)) is None


def test_a_chat_deleted_elsewhere_is_deleted_with_its_agent_request(db):
    """The request never syncs, so waiting for it would keep the chat for good."""
    replica = owner(db)
    first = incoming(
        "chat.conversation", "c", "upsert", {"title": "Chat", "root_id": "c"}, 14
    )
    replica.apply(first)
    replica.apply(
        incoming(
            "chat.message", "u", "append",
            {
                "conversation_id": "c", "parent_message_id": None, "sender": "user",
                "content": "Hello",
            },
            15,
        )
    )
    _agent_request(db, "d", "u")
    replica.apply(
        incoming(
            "chat.conversation", "c", "tombstone", {"id": "c", "deleted": True}, 16,
            first,
        )
    )
    assert db.get_conversation_by_id("c") is None


def test_a_reply_written_here_still_holds_a_delete_made_elsewhere(db):
    replica = owner(db)
    first = incoming(
        "chat.conversation", "c", "upsert", {"title": "Chat", "root_id": "c"}, 14
    )
    replica.apply(first)
    _agent_request(db, "d", None)
    db.add_message(
        {"id": "u", "conversation_id": "c", "parent_message_id": "d", "sender": "user",
         "content": "not sent yet"}
    )
    with pytest.raises(ChatSyncHold):
        replica.apply(
            incoming(
                "chat.conversation", "c", "tombstone", {"id": "c", "deleted": True},
                16, first,
            )
        )
    assert db.get_conversation_by_id("c") is not None
