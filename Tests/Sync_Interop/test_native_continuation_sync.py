"""Actual local continuation V2 source intent and encrypted exchange boundaries."""

from dataclasses import replace

import pytest

from Tests.Chat.test_reasoning_prefill_tool_replay import _checkpoint
from Tests.Sync_Interop.test_console_thinking_sync import _sync_repository, _target_db
from tldw_chatbook.Chat.provider_continuation import (
    ContinuationResult,
    ContinuationRound,
    dump_provider_continuation_json,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.chat_outbox_producer import ChatSyncV2OutboxProducer
from tldw_chatbook.Sync_Interop.crypto import generate_dataset_key
from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.tldw_api import SyncV2Envelope


@pytest.mark.parametrize("peer_v2,writer_version", [(False, 2), (True, 2), (True, 1)])
def test_local_v2_source_intent_waits_for_peer_and_round_trips_whole_owner(
    tmp_path, peer_v2, writer_version
):
    source = CharactersRAGDB(tmp_path / "source.db", client_id="source-device")
    repository = _sync_repository(tmp_path)
    scope = {
        "server_profile_id": "server-a",
        "authenticated_principal_id": "user-a",
        "workspace_scope": None,
    }
    checkpoint = _checkpoint()
    round_ = checkpoint.rounds[0]
    checkpoint = replace(
        checkpoint,
        state="complete",
        rounds=(
            replace(
                round_,
                calls=(
                    replace(
                        round_.calls[0],
                        state="completed",
                        result=ContinuationResult("2"),
                    ),
                ),
            ),
            ContinuationRound("answer", ("generated final",), ()),
        ),
    )
    raw = dump_provider_continuation_json(checkpoint)
    try:
        source.add_conversation({"id": "conversation-1", "title": "Native sync"})
        message_id = source.add_message(
            {
                "id": "assistant-1",
                "conversation_id": "conversation-1",
                "sender": "assistant",
                "role": "assistant",
                "content": "answer",
                "provider_continuation_json": raw,
                "assistant_generation_state": "complete",
            }
        )
        row = source.get_message_by_id(message_id)
        payload_hash = canonical_payload_hash(
            {
                "role": "assistant",
                "content": "answer",
                "provider_continuation_json": raw,
                "assistant_generation_state": "complete",
            }
        )
        intent = source.read_committed_chat_sync_intent(
            message_id=message_id,
            message_version=row["version"],
            payload_hash=payload_hash,
        )
        assert intent is not None
        repository.set_sync_v2_profile_state(
            **scope,
            profile_mode="local_first",
            device_id="source-device",
            dataset_id="dataset-1",
            capabilities={
                "compatibility_flags": {"chat.provider_continuation.v2": peer_v2}
            },
        )
        dataset_key = generate_dataset_key()
        result = ChatSyncV2OutboxProducer(
            state_repository=repository,
            dataset_keys={"dataset-1": dataset_key},
            source=source,
        ).reconcile_chat_message_intent(
            **scope,
            message_id=message_id,
            message_version=row["version"],
            payload_hash=payload_hash,
        )
        if not peer_v2:
            assert result == {
                "status": "skipped",
                "reason": "peer_continuation_unsupported",
            }
            assert (
                repository.list_sync_v2_outbox_entries(**scope, dataset_id="dataset-1")
                == []
            )
            assert (
                source.read_committed_chat_sync_intent(
                    message_id=message_id,
                    message_version=row["version"],
                    payload_hash=payload_hash,
                )
                == intent
            )
        else:
            assert result["status"] == "enqueued"
            target = _target_db(tmp_path)
            try:
                target.continuation_round_trip_version = lambda: writer_version
                envelope = SyncV2Envelope.model_validate(
                    result["outbox_entry"]["envelope"]
                )
                applied = SyncEnvelopeApplier(
                    dataset_key=dataset_key, local_store=target
                ).apply(envelope)
                if writer_version == 1:
                    assert applied["status"] == "conflict"
                    assert target.get_message_by_id(message_id) is None
                else:
                    assert applied["status"] == "applied"
                    assert (
                        target.get_message_by_id(message_id)[
                            "provider_continuation_json"
                        ]
                        == raw
                    )
            finally:
                target.close_connection()
        assert source.get_message_by_id(message_id) == row
    finally:
        source.close_connection()
