"""Encrypted authored pin round trips use real SQLite targets."""

import json

from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.crypto import decrypt_sync_payload, generate_dataset_key
from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier
from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder


def test_encrypted_pin_round_trip_and_idempotent_receipt(tmp_path):
    key = generate_dataset_key()
    db = CharactersRAGDB(tmp_path / "target.db", client_id="target")
    try:
        cid = db.add_conversation({"id": "conversation", "metadata": '{"sibling":7}'})
        value = PrefillValue(text="  ENCRYPTED-AUTHORED-CANARY\n", enabled=False)
        envelope = SyncEnvelopeBuilder(
            dataset_id="dataset", device_id="device", dataset_key=key
        ).build_reasoning_prefill(cid, value, base_version=None, entity_version=1)
        clear = envelope.model_dump(mode="json")
        ciphertext = clear.pop("payload_ciphertext")
        assert "AUTHORED-CANARY" not in json.dumps(clear)
        payload = decrypt_sync_payload(json.loads(ciphertext), key=key)
        assert payload == {
            "version": 1,
            "conversation_id": cid,
            "reasoning_prefill": {"version": 1, "text": value.text, "enabled": False},
        }
        applier = SyncEnvelopeApplier(dataset_key=key, local_store=db)
        assert applier.apply(envelope) == {"status": "applied"}
        assert applier.apply(envelope) == {"status": "noop"}
        metadata = json.loads(db.get_conversation_by_id(cid)["metadata"])
        assert metadata["reasoning_prefill"]["text"] == value.text
        assert metadata["sibling"] == 7
        clear_pin = SyncEnvelopeBuilder(
            dataset_id="dataset", device_id="device", dataset_key=key
        ).build_reasoning_prefill(
            cid, None, base_version=envelope.payload_hash, entity_version=2
        )
        assert applier.apply(clear_pin) == {"status": "applied"}
        assert json.loads(db.get_conversation_by_id(cid)["metadata"]) == {
            "sibling": 7,
            "reasoning_prefill_configured_version": 1,
        }
    finally:
        db.close_connection()


def test_remote_pin_requires_matching_baseline_after_local_clear(tmp_path):
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )

    key = generate_dataset_key()
    builder = SyncEnvelopeBuilder(
        dataset_id="dataset", device_id="device", dataset_key=key
    )
    db = CharactersRAGDB(tmp_path / "target.db", client_id="target")
    try:
        cid = db.add_conversation({"id": "conversation", "metadata": '{"sibling":7}'})
        pins = ReasoningPrefillRepository(db)
        version = pins.write(cid, PrefillValue(text="local"), expected_version=1)
        pins.write(cid, None, expected_version=version)
        cleared = db.get_conversation_by_id(cid)
        assert json.loads(cleared["metadata"]) == {
            "sibling": 7,
            "reasoning_prefill_configured_version": 1,
        }
        applier = SyncEnvelopeApplier(dataset_key=key, local_store=db)
        remote = PrefillValue(text="remote", enabled=True)
        create = builder.build_reasoning_prefill(
            cid, remote, base_version=None, entity_version=2
        )
        result = applier.apply(create)
        assert result["status"] == "conflict"
        assert result["conflict"]["conflict_type"] == "reasoning_prefill_hash_mismatch"
        assert db.get_conversation_by_id(cid) == cleared

        clear = builder.build_reasoning_prefill(
            cid, None, base_version=None, entity_version=1
        )
        update = builder.build_reasoning_prefill(
            cid, remote, base_version=clear.payload_hash, entity_version=2
        )
        assert applier.apply(update) == {"status": "applied"}
        assert pins.read(cid)[0].value == remote
        assert applier.apply(update) == {"status": "noop"}
    finally:
        db.close_connection()


def test_unprojected_edits_coalesce_but_projected_chain_stays_immutable(
    tmp_path, monkeypatch
):
    from Tests.Sync_Interop.test_console_thinking_sync import _sync_repository
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer

    key = generate_dataset_key()
    db = CharactersRAGDB(tmp_path / "source.db", client_id="source-device")
    state = _sync_repository(tmp_path)
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": None,
    }
    state.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first",
        device_id="source-device",
        dataset_id="dataset-1",
        capabilities={"compatibility_flags": {"chat.reasoning_prefill.v1": True}},
    )
    producer = ChatSyncV2OutboxProducer(
        state_repository=state, dataset_keys={"dataset-1": key}, source=db
    )
    try:
        cid = db.add_conversation({"id": "conversation"})
        repo = ReasoningPrefillRepository(db)
        repo.write(cid, PrefillValue(text="A", enabled=False), expected_version=1)
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        first = state.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")[0][
            "envelope"
        ]
        repo.write(cid, PrefillValue(text="B-UNPROJECTED-CANARY"), expected_version=2)
        original = state._enqueue_sync_v2_outbox_in_transaction

        def fail(*args, **kwargs):
            raise OSError("outbox unavailable")

        monkeypatch.setattr(state, "_enqueue_sync_v2_outbox_in_transaction", fail)
        import pytest

        with pytest.raises(OSError):
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)
        repo.write(cid, PrefillValue(text="C-CURRENT-CANARY"), expected_version=3)
        monkeypatch.setattr(state, "_enqueue_sync_v2_outbox_in_transaction", original)
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        rows = state.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")
        assert len(rows) == 2
        second = rows[1]["envelope"]
        assert rows[0]["envelope"] == first
        assert second["base_version"] == first["payload_hash"]
        payload = decrypt_sync_payload(
            json.loads(second["payload_ciphertext"]), key=key
        )
        assert payload["reasoning_prefill"]["text"] == "C-CURRENT-CANARY"
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        assert (
            len(state.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")) == 2
        )
        assert (
            producer.reconcile_reasoning_prefill_intent(
                conversation_id=cid,
                conversation_version=2,
                payload_hash=first["payload_hash"],
                **scope,
            )["status"]
            == "skipped"
        )
        repo.write(cid, PrefillValue(text="D"), expected_version=4)
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        final = state.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")[-1][
            "envelope"
        ]
        assert final["base_version"] == second["payload_hash"]
    finally:
        db.close_connection()


def test_authenticated_duplicate_json_key_rejected_without_mutation(tmp_path):
    import base64

    from Cryptodome.Cipher import AES

    from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash

    key = generate_dataset_key()
    envelope = SyncEnvelopeBuilder(
        dataset_id="dataset", device_id="device", dataset_key=key
    ).build_reasoning_prefill(
        "conversation",
        PrefillValue(text="accepted"),
        base_version=None,
        entity_version=1,
    )
    raw = '{"version":1,"conversation_id":"conversation","reasoning_prefill":{"version":1,"text":"DUPLICATE-CANARY","text":"accepted","enabled":true}}'
    cipher = AES.new(key, AES.MODE_GCM)
    ciphertext, tag = cipher.encrypt_and_digest(raw.encode())

    def b64(data):
        return base64.b64encode(data).decode()

    forged = envelope.model_copy(
        update={
            "payload_ciphertext": json.dumps(
                {
                    "version": "sync_payload_v1",
                    "algorithm": "AES-256-GCM",
                    "nonce": b64(cipher.nonce),
                    "ciphertext": b64(ciphertext),
                    "tag": b64(tag),
                }
            ),
            "payload_hash": canonical_payload_hash(json.loads(raw)),
        }
    )
    db = CharactersRAGDB(tmp_path / "duplicate.db", client_id="target")
    try:
        db.add_conversation({"id": "conversation"})
        before = db.get_connection().total_changes
        result = SyncEnvelopeApplier(dataset_key=key, local_store=db).apply(forged)
        assert result["status"] == "conflict"
        assert db.get_connection().total_changes == before
        assert "CANARY" not in json.dumps(result)
    finally:
        db.close_connection()


def test_missing_conversation_is_retained_conflict(tmp_path):
    key = generate_dataset_key()
    envelope = SyncEnvelopeBuilder(
        dataset_id="dataset", device_id="device", dataset_key=key
    ).build_reasoning_prefill(
        "missing",
        PrefillValue(text="PRIVATE-CANARY"),
        base_version=None,
        entity_version=1,
    )
    db = CharactersRAGDB(tmp_path / "missing.db", client_id="target")
    try:
        result = SyncEnvelopeApplier(dataset_key=key, local_store=db).apply(envelope)
        assert (
            result["conflict"]["conflict_type"]
            == "reasoning_prefill_conversation_missing"
        )
        assert db.get_conversation_by_id("missing") is None
        assert "PRIVATE-CANARY" not in json.dumps(result)
    finally:
        db.close_connection()


async def test_incapable_peer_retains_pin_outbox_and_dispatches_plain_message(tmp_path):
    from Tests.Sync_Interop.test_local_first_sync_service import (
        FakeLocalFirstServer,
        RecordingLocalStore,
        _repo_with_profile,
    )
    from tldw_chatbook.Sync_Interop.local_first_sync_service import (
        LocalFirstSyncService,
    )

    key = generate_dataset_key()
    repo = _repo_with_profile(tmp_path, capabilities={"supported_domains": ["chat"]})
    builder = SyncEnvelopeBuilder(
        dataset_id="dataset-1", device_id="device-1", dataset_key=key
    )
    pin = builder.build_reasoning_prefill(
        "conversation",
        PrefillValue(text="WAIT-CANARY"),
        base_version=None,
        entity_version=1,
    )
    plain = builder.build_chat_message(
        conversation_id="conversation",
        message_id="message",
        role="user",
        content="ordinary",
    )
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": "workspace-1",
        "dataset_id": "dataset-1",
    }
    for envelope in (pin, plain):
        repo.enqueue_sync_v2_outbox_envelope(**scope, envelope=envelope)
    server = FakeLocalFirstServer()
    service = LocalFirstSyncService(
        server_service=server,
        state_repository=repo,
        local_store=RecordingLocalStore(),
        dataset_keys={"dataset-1": key},
    )
    await service.sync_once(
        server_profile_id="server-a",
        authenticated_principal_id="user-a",
        workspace_scope="workspace-1",
        domains=["chat"],
    )
    remaining = repo.list_sync_v2_outbox_entries(**scope, status="pending")
    assert len(remaining) == 1
    assert remaining[0]["envelope"]["stable_key"] == pin.stable_key
    pushed = next(call for call in server.calls if call[0] == "push")
    assert "conversation_reasoning_prefill" not in json.dumps(pushed)
    assert "ordinary" not in json.dumps(pushed)


async def test_received_pin_head_is_base_for_next_local_edit(tmp_path):
    from Tests.Sync_Interop.test_local_first_sync_service import (
        FakeLocalFirstServer,
        _repo_with_profile,
    )
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer
    from tldw_chatbook.Sync_Interop.local_first_sync_service import (
        LocalFirstSyncService,
    )

    key = generate_dataset_key()
    repo = _repo_with_profile(
        tmp_path,
        capabilities={
            "supported_domains": ["chat"],
            "compatibility_flags": {"chat.reasoning_prefill.v1": True},
        },
    )
    db = CharactersRAGDB(tmp_path / "receiving.db", client_id="device-1")
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": "workspace-1",
    }
    try:
        db.add_conversation({"id": "conversation"})
        incoming = (
            SyncEnvelopeBuilder(
                dataset_id="dataset-1", device_id="peer-device", dataset_key=key
            )
            .build_reasoning_prefill(
                "conversation",
                PrefillValue(text="REMOTE-A"),
                base_version=None,
                entity_version=1,
            )
            .model_copy(
                update={"server_cursor": 8, "server_sequence": 8, "object_revision": 1}
            )
        )
        server = FakeLocalFirstServer(pull_envelopes=[incoming.model_dump(mode="json")])
        service = LocalFirstSyncService(
            server_service=server,
            state_repository=repo,
            local_store=db,
            dataset_keys={"dataset-1": key},
        )
        await service.sync_once(**scope, domains=["chat"])
        head = repo.get_sync_v2_remote_head(
            **scope,
            dataset_id="dataset-1",
            domain="chat",
            object_id="conversation:reasoning_prefill",
        )
        assert head["payload_hash"] == incoming.payload_hash
        ReasoningPrefillRepository(db).write(
            "conversation", PrefillValue(text="LOCAL-C"), expected_version=2
        )
        producer = ChatSyncV2OutboxProducer(
            state_repository=repo, dataset_keys={"dataset-1": key}, source=db
        )
        assert (
            producer.reconcile_reasoning_prefill_intents(
                conversation_id="conversation", **scope
            )["status"]
            == "enqueued"
        )
        envelope = repo.list_sync_v2_outbox_entries(
            **scope, dataset_id="dataset-1", status="pending"
        )[0]["envelope"]
        assert envelope["base_version"] == incoming.payload_hash
    finally:
        db.close_connection()


def test_no_peer_or_uncommitted_source_never_consumes_local_intent(tmp_path):
    from Tests.Sync_Interop.test_console_thinking_sync import _sync_repository
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer
    from tldw_chatbook.Sync_Interop.reasoning_prefill_sync import (
        committed_prefill_intents,
    )

    db = CharactersRAGDB(tmp_path / "pending.db", client_id="source")
    repo = _sync_repository(tmp_path)
    producer = ChatSyncV2OutboxProducer(
        state_repository=repo,
        dataset_keys={"dataset-1": generate_dataset_key()},
        source=db,
    )
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": None,
    }
    try:
        cid = db.add_conversation({"id": "conversation"})
        ReasoningPrefillRepository(db).write(
            cid, PrefillValue(text="PENDING-CANARY"), expected_version=1
        )
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "reason"
            ]
            == "peer_reasoning_prefill_unsupported"
        )
        assert committed_prefill_intents(db, cid)
        with db.transaction():
            assert committed_prefill_intents(db, cid) == []
        with db.transaction() as connection:
            connection.execute(
                "UPDATE sync_log SET payload=json_set(payload,'$.metadata',?) WHERE entity='conversations'",
                ("{}",),
            )
        assert committed_prefill_intents(db, cid) == []
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "skipped"
        )
    finally:
        db.close_connection()


def test_plain_conversation_does_not_enqueue_pin_record(tmp_path):
    from Tests.Sync_Interop.test_console_thinking_sync import _sync_repository
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer

    db = CharactersRAGDB(tmp_path / "plain.db", client_id="source")
    repo = _sync_repository(tmp_path)
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": None,
    }
    repo.set_sync_v2_profile_state(
        **scope,
        profile_mode="local_first",
        device_id="source",
        dataset_id="dataset-1",
        capabilities={"compatibility_flags": {"chat.reasoning_prefill.v1": False}},
    )
    try:
        cid = db.add_conversation({"title": "Plain"})
        db.update_conversation(cid, {"title": "Plain edited"}, expected_version=1)
        result = ChatSyncV2OutboxProducer(
            state_repository=repo,
            dataset_keys={"dataset-1": generate_dataset_key()},
            source=db,
        ).reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)
        assert result["status"] == "enqueued"
        assert repo.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1") == []
    finally:
        db.close_connection()


def test_tampered_delivery_receipt_cannot_become_pin_baseline(tmp_path):
    from Tests.Sync_Interop.test_local_first_sync_service import _repo_with_profile
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer

    repo = _repo_with_profile(
        tmp_path,
        capabilities={"compatibility_flags": {"chat.reasoning_prefill.v1": True}},
    )
    key = generate_dataset_key()
    db = CharactersRAGDB(tmp_path / "receipt-proof.db", client_id="source")
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": "workspace-1",
    }
    producer = ChatSyncV2OutboxProducer(
        state_repository=repo, dataset_keys={"dataset-1": key}, source=db
    )
    try:
        cid = db.add_conversation({"id": "conversation"})
        pins = ReasoningPrefillRepository(db)
        pins.write(cid, PrefillValue(text="A"), expected_version=1)
        producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)
        with repo.transaction() as conn:
            conn.execute(
                "UPDATE sync_v2_source_projection_receipts SET source_payload_hash=?",
                ("sha256:" + "0" * 64,),
            )
        pins.write(cid, PrefillValue(text="B"), expected_version=2)
        result = producer.reconcile_reasoning_prefill_intents(
            conversation_id=cid, **scope
        )
        assert result["status"] == "skipped"
        assert (
            len(repo.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")) == 1
        )
    finally:
        db.close_connection()


def test_explicit_clear_with_no_known_head_is_published_create_only(tmp_path):
    from Tests.Sync_Interop.test_local_first_sync_service import _repo_with_profile
    from tldw_chatbook.Chat.reasoning_prefill_persistence import (
        ReasoningPrefillRepository,
    )
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer
    from tldw_chatbook.tldw_api import SyncV2Envelope

    repo = _repo_with_profile(
        tmp_path,
        capabilities={"compatibility_flags": {"chat.reasoning_prefill.v1": True}},
    )
    key = generate_dataset_key()
    db = CharactersRAGDB(tmp_path / "clear-source.db", client_id="source")
    target = CharactersRAGDB(tmp_path / "clear-target.db", client_id="target")
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": "workspace-1",
    }
    try:
        cid = db.add_conversation({"id": "conversation"})
        pins = ReasoningPrefillRepository(db)
        pins.write(cid, PrefillValue(text="IMPORTED"), expected_version=1)
        pins.write(cid, None, expected_version=2)
        # A later sibling edit prunes the clear's original source log row.
        db.update_conversation(cid, {"title": "Later title"}, expected_version=3)
        producer = ChatSyncV2OutboxProducer(
            state_repository=repo, dataset_keys={"dataset-1": key}, source=db
        )
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        rows = repo.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")
        assert len(rows) == 1
        envelope = SyncV2Envelope.model_validate(rows[0]["envelope"])
        assert envelope.base_version is None
        assert (
            decrypt_sync_payload(json.loads(envelope.payload_ciphertext), key=key)[
                "reasoning_prefill"
            ]
            is None
        )
        target.add_conversation({"id": cid})
        ReasoningPrefillRepository(target).write(
            cid, PrefillValue(text="UNKNOWN-REMOTE"), expected_version=1
        )
        assert (
            SyncEnvelopeApplier(dataset_key=key, local_store=target).apply(envelope)[
                "status"
            ]
            == "conflict"
        )
        assert (
            ReasoningPrefillRepository(target).read(cid)[0].value.text
            == "UNKNOWN-REMOTE"
        )
    finally:
        db.close_connection()
        target.close_connection()


def test_first_incoming_clear_survives_export_reconciliation_and_replay(tmp_path):
    from Tests.Sync_Interop.test_local_first_sync_service import _repo_with_profile
    from tldw_chatbook.Chat.Chat_Functions import generate_chat_history_content
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer

    repo = _repo_with_profile(
        tmp_path,
        capabilities={"compatibility_flags": {"chat.reasoning_prefill.v1": True}},
    )
    key = generate_dataset_key()
    db = CharactersRAGDB(tmp_path / "incoming-clear.db", client_id="target")
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": "workspace-1",
    }
    try:
        cid = db.add_conversation({"id": "conversation", "metadata": '{"sibling":7}'})
        envelope = SyncEnvelopeBuilder(
            dataset_id="dataset-1", device_id="device", dataset_key=key
        ).build_reasoning_prefill(cid, None, base_version=None, entity_version=1)
        applier = SyncEnvelopeApplier(dataset_key=key, local_store=db)
        assert applier.apply(envelope) == {"status": "applied"}
        row = db.get_conversation_by_id(cid)
        exported, _ = generate_chat_history_content(
            [{"role": "assistant", "content": "Visible answer"}],
            cid,
            None,
            db_instance=db,
        )
        assert json.loads(json.loads(exported)["metadata"]) == {
            "reasoning_prefill_configured_version": 1,
        }
        assert json.loads(row["metadata"])["sibling"] == 7
        version = row["version"]
        assert applier.apply(envelope) == {"status": "noop"}
        assert db.get_conversation_by_id(cid)["version"] == version
        producer = ChatSyncV2OutboxProducer(
            state_repository=repo, dataset_keys={"dataset-1": key}, source=db
        )
        assert (
            producer.reconcile_reasoning_prefill_intents(conversation_id=cid, **scope)[
                "status"
            ]
            == "enqueued"
        )
        assert (
            len(repo.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")) == 1
        )
    finally:
        db.close_connection()
