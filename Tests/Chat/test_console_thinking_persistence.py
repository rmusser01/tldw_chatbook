"""Selected Console generations retain bounded thinking as one owner."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from Tests.Chat.test_console_dispatch_recovery import _database, _insert, _acceptance
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleVariant,
    ConsoleVariantSet,
)
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleThinkingCompatibilityError,
    require_thinking_persistence_support,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    MAX_THINKING_TEXT_BYTES,
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
    ThinkingEnvelope,
    ThinkingEnvelopeValidationError,
    dump_thinking_blocks_json,
    parse_thinking_blocks_json,
)
from tldw_chatbook.Chat.provider_usage import ProviderUsage
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationRound,
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
)
from tldw_chatbook.Sync_Interop.chat_sync_source import CharactersRAGDBChatSyncSource


def _thinking(text: str, *, status: str = "complete") -> ThinkingEnvelope:
    return ThinkingEnvelope(
        (
            DisplayableThinkingBlock(
                block_id="reasoning-1",
                round_ordinal=0,
                provider="llama_cpp",
                model="test-model",
                protocol="chat_completions",
                source_format="think_tag",
                status=status,
                text=text,
            ),
        )
    )


def _restored_store(db, conversation_id: str) -> tuple[ConsoleChatStore, str]:
    rows = db.get_messages_for_conversation(conversation_id, limit=100)
    nodes = [
        ConsoleChatMessage(
            id=str(row["id"]),
            role=ConsoleMessageRole(str(row["role"])),
            content=str(row.get("content") or ""),
            persisted_message_id=str(row["id"]),
            parent_message_id=row.get("parent_message_id"),
        )
        for row in rows
    ]
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.restore_persisted_session(
        title="thinking",
        workspace_id=None,
        persisted_conversation_id=conversation_id,
        all_nodes=nodes,
        active_leaf_persisted_id="assistant-1",
    )
    return store, session.id


def _continuation(content: str) -> ProviderContinuationCheckpoint:
    return ProviderContinuationCheckpoint(
        schema_version=1,
        checkpoint_revision=1,
        provider="moonshot",
        protocol="chat_completions",
        model="kimi-k3",
        api_base_url="https://api.moonshot.ai/v1",
        state="complete",
        rounds=(
            ContinuationRound(
                assistant_content=content,
                reasoning_blocks=("private reasoning",),
                calls=(),
            ),
        ),
    )


def _raw_semantic_corruption(db, sql: str, params: tuple[object, ...] = ()) -> None:
    """Authorize one deliberate inconsistent-row fixture write only."""

    with db.transaction() as cursor:
        connection = cursor.connection
        authorization = db._semantic_mutation_authorization_for_coordinator(connection)
        with authorization._authorize(
            message_id="assistant-1", operations={"message_update"}
        ):
            cursor.execute(sql, params)


def test_restore_hydrates_supported_thinking(tmp_path: Path) -> None:
    db, conversation_id, repository = _database(tmp_path / "supported.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    canonical = dump_thinking_blocks_json(_thinking("restored reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET thinking_blocks_json = ? WHERE id = 'assistant-1'",
        (canonical,),
    )

    store, _session_id = _restored_store(db, conversation_id)
    restored = store.get_message("assistant-1")

    assert restored.thinking == _thinking("restored reasoning")
    assert restored.opaque_thinking_json is None
    assert restored.thinking_actions_enabled is True


def test_restore_preserves_unknown_opaque_and_blocks_generation_mutations(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "unknown.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    raw = '{ "version" : 99, "future" : {"secret":"value"} }'
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET thinking_blocks_json = ? WHERE id = 'assistant-1'",
        (raw,),
    )
    store, _session_id = _restored_store(db, conversation_id)
    restored = store.get_message("assistant-1")

    assert restored.opaque_thinking_json == raw
    assert restored.thinking_warning == "Thinking data version is unsupported."
    assert restored.thinking_actions_enabled is False
    assert "secret" not in repr(restored)
    with pytest.raises(
        ConsoleThinkingCompatibilityError, match="newer thinking format"
    ):
        store.begin_variant_stream("assistant-1")
    with pytest.raises(
        ConsoleThinkingCompatibilityError, match="upgrade before editing"
    ):
        store.update_message_content("assistant-1", "must not commit")
    assert store.get_message("assistant-1").content == ""

    store.set_message_feedback("assistant-1", "up")
    durable = (
        db.get_connection()
        .execute("SELECT thinking_blocks_json FROM messages WHERE id = 'assistant-1'")
        .fetchone()
    )
    assert durable["thinking_blocks_json"] == raw


def test_persist_selected_generation_replaces_projection_and_refreshes_version(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "projection.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'old', assistant_generation_state = 'complete' "
        "WHERE id = 'assistant-1'",
    )
    store, _session_id = _restored_store(db, conversation_id)
    message = store._message_or_raise("assistant-1")
    message.content = "new answer"
    message.thinking = _thinking("new reasoning")
    message.assistant_generation_state = "complete"

    committed = store.persist_selected_generation("assistant-1")
    row = db.get_message_by_id("assistant-1")

    assert committed is True
    assert row["content"] == "new answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(message.thinking)
    assert message.provider_continuation_message_version == row["version"]


@pytest.mark.parametrize("route", ["settle", "persist"])
@pytest.mark.parametrize("sidecar", ["metadata", "sync"])
def test_committed_thinking_sidecar_failure_reconciles_exact_generation_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    sidecar: str,
) -> None:
    """Late thinking/public projection errors publish their committed row."""

    db, conversation_id, repository = _database(
        tmp_path / f"thinking-{route}-{sidecar}.sqlite"
    )
    _insert(db, repository, _acceptance(conversation_id))
    continuation = _continuation("stable answer")
    original_thinking = _thinking("original reasoning", status="failed")
    original_metadata = MessageMetadata(engine="original")
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'stable answer', thinking_blocks_json = ?, "
        "provider_continuation_json = ?, assistant_generation_state = 'failed', "
        "metadata_json = ? WHERE id = 'assistant-1'",
        (
            dump_thinking_blocks_json(original_thinking),
            dump_provider_continuation_json(continuation),
            original_metadata.to_json(),
        ),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    live.status = "failed"
    token = store.begin_generation_attempt(live.id)
    replacement = _thinking("late reasoning", status="failed")
    live.metadata = MessageMetadata(engine="replacement")
    if route == "persist":
        live.thinking = replacement

    def semantic_stats() -> tuple[int, int]:
        connection = db.get_connection()
        revisions = connection.execute(
            "SELECT COUNT(*) FROM console_trace_semantic_revisions "
            "WHERE source_message_id = 'assistant-1'"
        ).fetchone()[0]
        epoch = connection.execute(
            "SELECT epoch FROM console_trace_graph_epoch WHERE singleton_id = 1"
        ).fetchone()[0]
        return int(revisions), int(epoch)

    before_revisions, before_epoch = semantic_stats()
    if sidecar == "metadata":
        original_sidecar = store.persistence.update_message_metadata

        def fail_metadata(**_kwargs: object) -> None:
            raise RuntimeError("thinking metadata sidecar failed")

        monkeypatch.setattr(store.persistence, "update_message_metadata", fail_metadata)
    else:
        original_sidecar = store._enqueue_sync_v2_message_if_ready

        def fail_sync(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("thinking sync sidecar failed")

        monkeypatch.setattr(store, "_enqueue_sync_v2_message_if_ready", fail_sync)

    with pytest.raises(RuntimeError, match=f"thinking {sidecar} sidecar failed"):
        if route == "settle":
            store.settle_message_thinking(live.id, replacement, generation_token=token)
        else:
            store.persist_selected_generation(live.id)

    row = db.get_message_by_id("assistant-1")
    reconciled = store.get_message(live.id)
    assert row["content"] == reconciled.content == "stable answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(reconciled.thinking)
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(replacement)
    assert row["provider_continuation_json"] == dump_provider_continuation_json(
        reconciled.provider_continuation
    )
    assert reconciled.provider_continuation_message_version == row["version"]
    assert row["assistant_generation_state"] == "failed"
    assert reconciled.status == reconciled.assistant_generation_state == "failed"
    assert (
        reconciled.metadata.to_json() if reconciled.metadata is not None else None
    ) == row["metadata_json"]
    assert semantic_stats() == (before_revisions + 1, before_epoch + 1)

    if sidecar == "metadata":
        monkeypatch.setattr(
            store.persistence, "update_message_metadata", original_sidecar
        )
    else:
        monkeypatch.setattr(
            store, "_enqueue_sync_v2_message_if_ready", original_sidecar
        )
    if route == "settle":
        store.settle_message_thinking(live.id, replacement, generation_token=token)
    else:
        assert store.persist_selected_generation(live.id)
    assert semantic_stats() == (before_revisions + 1, before_epoch + 1)


def test_persisted_variant_swipe_uses_current_row_version_for_every_selection(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "swipe-version.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    original_thinking = dump_thinking_blocks_json(_thinking("original reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (original_thinking,),
    )
    store, _session_id = _restored_store(db, conversation_id)

    store.begin_variant_stream("assistant-1")
    store.replace_message_thinking("assistant-1", _thinking("new reasoning"))
    store.append_stream_chunk("assistant-1", "new answer")
    store.finalize_variant_stream("assistant-1")
    after_new = db.get_message_by_id("assistant-1")

    restored = store.select_variant("assistant-1", 0)
    after_original = db.get_message_by_id("assistant-1")

    assert restored.content == "original answer"
    assert restored.thinking == _thinking("original reasoning")
    assert after_original["content"] == "original answer"
    assert after_original["thinking_blocks_json"] == original_thinking
    assert after_original["version"] == after_new["version"] + 1
    assert restored.provider_continuation_message_version == after_original["version"]


def test_failed_variant_projection_preserves_live_and_durable_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, conversation_id, repository = _database(tmp_path / "swipe-failure.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    original_thinking = dump_thinking_blocks_json(_thinking("original reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (original_thinking,),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    live.variants = ConsoleVariantSet.from_generations(
        turn_id="assistant-1",
        generations=[
            ConsoleVariant(
                content="original answer",
                thinking=_thinking("original reasoning"),
                assistant_generation_state="complete",
            ),
            ConsoleVariant(
                content="alternative answer",
                thinking=_thinking("alternative reasoning"),
                assistant_generation_state="complete",
            ),
        ],
        selected_index=0,
    )

    def fail_projection(**_kwargs: object) -> int:
        raise RuntimeError("injected projection failure")

    monkeypatch.setattr(
        store.persistence,
        "replace_assistant_generation_projection",
        fail_projection,
    )

    with pytest.raises(RuntimeError, match="injected projection failure"):
        store.select_variant("assistant-1", 1)

    unchanged = store.get_message("assistant-1")
    durable = db.get_message_by_id("assistant-1")
    assert unchanged.variants is not None
    assert unchanged.variants.selected_index == 0
    assert unchanged.content == "original answer"
    assert unchanged.thinking == _thinking("original reasoning")
    assert durable["content"] == "original answer"
    assert durable["thinking_blocks_json"] == original_thinking


@pytest.mark.parametrize("failure_mode", ["incompatible", "writer"])
def test_select_variant_failure_preserves_pending_stream_and_full_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    db, conversation_id, repository = _database(
        tmp_path / f"pending-swipe-{failure_mode}.sqlite"
    )
    _insert(db, repository, _acceptance(conversation_id))
    usage = ProviderUsage(uncached_input=2, output=3)
    continuation = _continuation("original answer")
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "usage_json = ?, provider_continuation_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (
            dump_thinking_blocks_json(_thinking("original reasoning")),
            usage.to_json(),
            dump_provider_continuation_json(continuation),
        ),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    target = ConsoleVariant(
        content="alternative answer",
        thinking=_thinking("alternative reasoning"),
        assistant_generation_state="complete",
    )
    if failure_mode == "incompatible":
        target = ConsoleVariant(
            content="future answer",
            opaque_thinking_json='{"version":99,"secret":"future"}',
            thinking_actions_enabled=False,
        )
    live.variants = ConsoleVariantSet.from_generations(
        turn_id="assistant-1",
        generations=[store._generation_variant(live), target],
        selected_index=0,
    )
    live.status = "streaming"
    store.append_stream_chunk("assistant-1", " pending chunk")
    before_generation = store._generation_variant(live)
    before_buffer = tuple(store._stream_chunks_by_message["assistant-1"])
    before_count = store._stream_materialized_counts.get("assistant-1")
    before_row = dict(db.get_message_by_id("assistant-1"))

    if failure_mode == "writer":

        def fail_projection(**_kwargs: object) -> int:
            raise RuntimeError("injected projection failure")

        monkeypatch.setattr(
            store.persistence,
            "replace_assistant_generation_projection",
            fail_projection,
        )
        expected_error = RuntimeError
    else:
        expected_error = ConsoleThinkingCompatibilityError

    with pytest.raises(expected_error):
        store.select_variant("assistant-1", 1)

    unchanged = store._message_or_raise("assistant-1")
    after_generation = store._generation_variant(unchanged)
    assert replace(after_generation, id=before_generation.id) == before_generation
    assert unchanged.status == "streaming"
    assert unchanged.variants is not None
    assert unchanged.variants.selected_index == 0
    assert tuple(store._stream_chunks_by_message["assistant-1"]) == before_buffer
    assert store._stream_materialized_counts.get("assistant-1") == before_count
    assert dict(db.get_message_by_id("assistant-1")) == before_row


def test_successful_variant_projection_discards_superseded_pending_stream(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "pending-swipe-ok.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (dump_thinking_blocks_json(_thinking("original reasoning")),),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    target = ConsoleVariant(
        content="alternative answer",
        thinking=_thinking("alternative reasoning"),
        assistant_generation_state="complete",
    )
    live.variants = ConsoleVariantSet.from_generations(
        turn_id="assistant-1",
        generations=[store._generation_variant(live), target],
        selected_index=0,
    )
    live.status = "streaming"
    store.append_stream_chunk("assistant-1", " superseded chunk")

    selected = store.select_variant("assistant-1", 1)
    row = db.get_message_by_id("assistant-1")

    assert selected.content == "alternative answer"
    assert selected.thinking == _thinking("alternative reasoning")
    assert selected.status == "complete"
    assert selected.variants is not None
    assert selected.variants.selected_index == 1
    assert "assistant-1" not in store._stream_chunks_by_message
    assert "assistant-1" not in store._stream_materialized_counts
    assert row["content"] == "alternative answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(
        _thinking("alternative reasoning")
    )


@pytest.mark.parametrize("action", ["add", "select"])
def test_generation_outbox_candidate_owns_exact_target_variant_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    db, conversation_id, repository = _database(
        tmp_path / f"candidate-variants-{action}.sqlite"
    )
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    if action == "select":
        live.variants = ConsoleVariantSet.from_generations(
            turn_id="assistant-1",
            generations=[
                store._generation_variant(live),
                ConsoleVariant(
                    content="alternative answer",
                    assistant_generation_state="complete",
                ),
            ],
            selected_index=0,
        )
    captured: list[tuple[str, int, tuple[ConsoleVariant, ...]]] = []

    def capture_candidate(candidate: ConsoleChatMessage, **_kwargs: object) -> None:
        owner = store._message_or_raise("assistant-1")
        assert owner.content == "original answer"
        assert owner.thinking is None
        if action == "add":
            assert owner.variants is None
        else:
            assert owner.variants is not None
            assert owner.variants.selected_index == 0
        assert candidate.variants is not None
        captured.append(
            (
                candidate.variants.turn_id,
                candidate.variants.selected_index,
                tuple(candidate.variants.variants),
            )
        )

    monkeypatch.setattr(store, "_enqueue_sync_v2_message_if_ready", capture_candidate)

    if action == "add":
        result = store.add_variant("assistant-1", "manual alternative")
    else:
        result = store.select_variant("assistant-1", 1)

    assert len(captured) == 1
    assert result.variants is not None
    assert captured[0] == (
        result.variants.turn_id,
        result.variants.selected_index,
        tuple(result.variants.variants),
    )


def test_generation_with_thinking_refuses_incomplete_sync_producer_before_commit(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "incomplete-sync.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (dump_thinking_blocks_json(_thinking("original reasoning")),),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    live.variants = ConsoleVariantSet.from_generations(
        turn_id="assistant-1",
        generations=[
            store._generation_variant(live),
            ConsoleVariant(
                content="alternative answer",
                thinking=_thinking("alternative reasoning"),
                assistant_generation_state="complete",
            ),
        ],
        selected_index=0,
    )
    store.sync_v2_server_profile_id = "server-a"
    store.sync_v2_chat_producer = object()  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="committed-intent reconciliation"):
        store.select_variant("assistant-1", 1)

    row = db.get_message_by_id("assistant-1")
    assert row is not None
    assert row["content"] == "original answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(
        _thinking("original reasoning")
    )


def test_add_variant_writer_failure_keeps_live_variant_owner_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "candidate-add-fail.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (dump_thinking_blocks_json(_thinking("original reasoning")),),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    before_generation = store._generation_variant(live)
    before_row = dict(db.get_message_by_id("assistant-1"))

    def fail_projection(**_kwargs: object) -> int:
        raise RuntimeError("injected projection failure")

    monkeypatch.setattr(
        store.persistence,
        "replace_assistant_generation_projection",
        fail_projection,
    )

    with pytest.raises(RuntimeError, match="injected projection failure"):
        store.add_variant("assistant-1", "manual alternative")

    unchanged = store._message_or_raise("assistant-1")
    after_generation = store._generation_variant(unchanged)
    assert replace(after_generation, id=before_generation.id) == before_generation
    assert unchanged.variants is None
    assert dict(db.get_message_by_id("assistant-1")) == before_row


@pytest.mark.parametrize("action", ["add", "select"])
def test_content_only_fallback_rejects_clearing_current_generation_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    db, conversation_id, repository = _database(
        tmp_path / f"content-only-{action}.sqlite"
    )
    _insert(db, repository, _acceptance(conversation_id))
    original_thinking = dump_thinking_blocks_json(_thinking("original reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'original answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (original_thinking,),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    target = ConsoleVariant(
        content="manual alternative",
        assistant_generation_state="complete",
    )
    if action == "select":
        live.variants = ConsoleVariantSet.from_generations(
            turn_id="assistant-1",
            generations=[store._generation_variant(live), target],
            selected_index=0,
        )
    before_generation = store._generation_variant(live)
    before_row = dict(db.get_message_by_id("assistant-1"))
    monkeypatch.setattr(
        store.persistence,
        "replace_assistant_generation_projection",
        None,
    )

    with pytest.raises(RuntimeError, match="projection persistence is unavailable"):
        if action == "add":
            store.add_variant("assistant-1", "manual alternative")
        else:
            store.select_variant("assistant-1", 1)

    unchanged = store._message_or_raise("assistant-1")
    after_generation = store._generation_variant(unchanged)
    assert replace(after_generation, id=before_generation.id) == before_generation
    assert unchanged.variants is None or unchanged.variants.selected_index == 0
    assert dict(db.get_message_by_id("assistant-1")) == before_row


def test_add_variant_persists_one_evidence_free_complete_generation(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "manual-variant.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    old_thinking = dump_thinking_blocks_json(_thinking("old reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'old answer', thinking_blocks_json = ?, "
        "usage_json = ?, assistant_generation_state = 'complete' "
        "WHERE id = 'assistant-1'",
        (old_thinking, ProviderUsage(uncached_input=2, output=3).to_json()),
    )
    store, _session_id = _restored_store(db, conversation_id)

    added = store.add_variant("assistant-1", "manual alternative")
    row = db.get_message_by_id("assistant-1")

    assert added.content == "manual alternative"
    assert added.thinking is None
    assert added.usage is None
    assert added.provider_continuation is None
    assert added.assistant_generation_state == "complete"
    assert row["content"] == "manual alternative"
    assert row["thinking_blocks_json"] is None
    assert row["usage_json"] is None
    assert row["provider_continuation_json"] is None
    assert row["assistant_generation_state"] == "complete"


def test_add_variant_rejects_unknown_thinking_before_live_mutation(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "manual-unknown.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    raw = '{ "version" : 99, "future" : {"secret":"value"} }'
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'durable answer', thinking_blocks_json = ? "
        "WHERE id = 'assistant-1'",
        (raw,),
    )
    store, _session_id = _restored_store(db, conversation_id)

    with pytest.raises(ConsoleThinkingCompatibilityError):
        store.add_variant("assistant-1", "must not apply")

    unchanged = store.get_message("assistant-1")
    assert unchanged.content == "durable answer"
    assert unchanged.variants is None
    assert db.get_message_by_id("assistant-1")["thinking_blocks_json"] == raw


@pytest.mark.parametrize(
    "raw",
    [
        '{ "version" : 99, "future" : {"secret":"value"} }',
        json.dumps({"version": 1, "blocks": [{"text": "do-not-leak"}]}),
    ],
)
def test_prepare_retry_rejects_unreadable_thinking_before_provider_visible_mutation(
    tmp_path: Path, raw: str
) -> None:
    db, conversation_id, repository = _database(tmp_path / "retry-blocked.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'failed answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'failed' WHERE id = 'assistant-1'",
        (raw,),
    )
    store, _session_id = _restored_store(db, conversation_id)
    live = store._message_or_raise("assistant-1")
    live.status = "failed"

    with pytest.raises(ConsoleThinkingCompatibilityError):
        store.prepare_message_retry("assistant-1")

    unchanged = store.get_message("assistant-1")
    assert unchanged.content == "failed answer"
    assert unchanged.status == "failed"
    assert "assistant-1" not in store._failed_retry_message_ids


def test_first_terminal_create_persists_complete_generation_in_initial_row(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "atomic-create.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    store, session_id = _restored_store(db, conversation_id)
    message = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
        persist=True,
        defer_terminal_persistence=True,
    )
    live = store._message_or_raise(message.id)
    live.thinking = _thinking("atomic reasoning")
    live.provider_continuation = _continuation("atomic answer")
    live.assistant_generation_state = "streaming"
    usage = ProviderUsage(uncached_input=7, output=11)
    store.set_message_usage(message.id, usage)
    store.append_stream_chunk(message.id, "atomic answer")

    completed = store.mark_message_complete(message.id)
    row = db.get_message_by_id(message.id)

    assert completed.persisted_message_id == message.id
    assert row["version"] == 1
    assert row["content"] == "atomic answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(completed.thinking)
    assert row["usage_json"] == usage.to_json()
    assert row["provider_continuation_json"] == dump_provider_continuation_json(
        completed.provider_continuation
    )
    assert row["assistant_generation_state"] == "complete"
    assert completed.provider_continuation_message_version == 1


def test_failed_atomic_terminal_create_remains_unsaved_retryable_and_unrecorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, conversation_id, repository = _database(tmp_path / "atomic-failure.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    service = ChatPersistenceService(db)
    store, session_id = _restored_store(db, conversation_id)
    store.persistence = service
    message = store.append_message(
        session_id,
        role=ConsoleMessageRole.ASSISTANT,
        content="",
        persist=True,
        defer_terminal_persistence=True,
    )
    live = store._message_or_raise(message.id)
    live.thinking = _thinking("retryable reasoning")
    live.assistant_generation_state = "streaming"
    store.append_stream_chunk(message.id, "retryable answer")
    calls: list[dict[str, object]] = []

    def fail_create(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        raise RuntimeError("injected create failure")

    monkeypatch.setattr(service, "create_message", fail_create)

    with pytest.raises(
        RuntimeError, match="Terminal assistant persistence was refused"
    ):
        store.mark_message_complete(message.id)
    result = store.get_message(message.id)

    assert len(calls) == 1
    assert calls[0]["content"] == "retryable answer"
    assert calls[0]["thinking_blocks_json"] == dump_thinking_blocks_json(
        _thinking("retryable reasoning")
    )
    assert calls[0]["assistant_generation_state"] == "complete"
    assert db.get_message_by_id(message.id) is None
    assert result.persisted_message_id is None
    assert result.status == "streaming"
    assert result.assistant_generation_state == "streaming"
    assert message.id in store._pending_persistence_message_ids
    assert store.message_completion_generation(message.id) == 0


def test_malformed_known_thinking_is_content_free_and_blocks_generation(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "malformed.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    raw = json.dumps({"version": 1, "blocks": [{"text": "do-not-leak"}]})
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET thinking_blocks_json = ? WHERE id = 'assistant-1'",
        (raw,),
    )

    store, _session_id = _restored_store(db, conversation_id)
    restored = store.get_message("assistant-1")

    assert restored.thinking is None
    assert restored.opaque_thinking_json is None
    assert restored.thinking_warning is not None
    assert "do-not-leak" not in restored.thinking_warning
    assert restored.thinking_actions_enabled is False


def test_explicit_assistant_edit_clears_generation_provenance(tmp_path: Path) -> None:
    db, conversation_id, repository = _database(tmp_path / "edit.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    canonical = dump_thinking_blocks_json(_thinking("old reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'old answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (canonical,),
    )
    store, _session_id = _restored_store(db, conversation_id)

    edited = store.update_message_content("assistant-1", "human correction")
    row = db.get_message_by_id("assistant-1")

    assert edited.thinking is None
    assert edited.assistant_generation_state == "complete"
    assert row["content"] == "human correction"
    assert row["thinking_blocks_json"] is None
    assert row["provider_continuation_json"] is None
    assert row["assistant_generation_state"] == "complete"


@pytest.mark.parametrize(
    ("terminal", "expected_status"),
    [
        ("mark_message_complete", "complete"),
        ("mark_message_stopped", "stopped"),
        ("mark_message_failed", "failed"),
    ],
)
def test_normal_terminal_projects_paired_thinking_status(
    tmp_path: Path, terminal: str, expected_status: str
) -> None:
    db, conversation_id, repository = _database(
        tmp_path / f"terminal-{expected_status}.sqlite"
    )
    _insert(db, repository, _acceptance(conversation_id))
    db.get_connection().execute(
        "DELETE FROM console_dispatch_checkpoints WHERE assistant_message_id = "
        "'assistant-1'"
    )
    store, session_id = _restored_store(db, conversation_id)
    store._dispatch_recoveries_by_session.pop(session_id, None)
    live = store._message_or_raise("assistant-1")
    live.status = "streaming"
    live.content = "terminal answer"
    live.thinking = _thinking("terminal reasoning")
    live.assistant_generation_state = "streaming"

    getattr(store, terminal)("assistant-1")
    row = db.get_message_by_id("assistant-1")
    durable = parse_thinking_blocks_json(row["thinking_blocks_json"])

    assert row["assistant_generation_state"] == expected_status
    assert {block.status for block in durable.blocks} == {expected_status}


def test_local_persistence_advertises_exact_thinking_round_trip_v2(
    tmp_path: Path,
) -> None:
    db, _conversation_id, _repository = _database(tmp_path / "capability.sqlite")
    try:
        assert ChatPersistenceService(db).thinking_round_trip_version() == 2
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "persistence",
    [
        None,
        object(),
        pytest.param(
            type(
                "LegacyPersistence", (), {"thinking_round_trip_version": lambda self: 0}
            )(),
            id="legacy-v0",
        ),
        pytest.param(
            type(
                "FuturePersistence", (), {"thinking_round_trip_version": lambda self: 3}
            )(),
            id="future-v3",
        ),
        pytest.param(
            type(
                "BooleanTruePersistence",
                (),
                {"thinking_round_trip_version": lambda self: True},
            )(),
            id="boolean-true",
        ),
        pytest.param(
            type(
                "BooleanFalsePersistence",
                (),
                {"thinking_round_trip_version": lambda self: False},
            )(),
            id="boolean-false",
        ),
        pytest.param(
            type("ServerPersistence", (), {"server_mode": True})(),
            id="server-without-contract",
        ),
    ],
)
def test_persistent_thinking_preflight_refuses_before_provider_contact(
    persistence: object | None,
) -> None:
    provider_calls: list[str] = []

    def send() -> None:
        require_thinking_persistence_support(
            persistence,
            persistent=True,
            may_emit_thinking=True,
        )
        provider_calls.append("contacted")

    with pytest.raises(
        ConsoleThinkingCompatibilityError,
        match="cannot preserve model thinking version 1",
    ):
        send()
    assert provider_calls == []


@pytest.mark.parametrize(
    ("persistent", "may_emit_thinking", "persistence"),
    [
        (False, True, None),
        (True, False, object()),
        (
            True,
            True,
            type(
                "RoundTripV1",
                (),
                {"thinking_round_trip_version": lambda self: 1},
            )(),
        ),
    ],
    ids=["ephemeral", "ignored-disposition", "supported-local-v1"],
)
def test_thinking_preflight_keeps_unaffected_paths_reachable(
    persistent: bool,
    may_emit_thinking: bool,
    persistence: object | None,
) -> None:
    provider_calls: list[str] = []

    require_thinking_persistence_support(
        persistence,
        persistent=persistent,
        may_emit_thinking=may_emit_thinking,
    )
    provider_calls.append("contacted")

    assert provider_calls == ["contacted"]


class _NonDatabaseGenerationPersistence:
    def __init__(self) -> None:
        self.projections: list[dict[str, object]] = []

    def replace_assistant_generation_projection(self, **kwargs: object) -> int:
        self.projections.append(dict(kwargs))
        expected = kwargs["expected_version"]
        assert type(expected) is int
        return expected + 1


def _install_thinking_variant(store: ConsoleChatStore) -> ConsoleChatMessage:
    live = store._message_or_raise("assistant-1")
    live.thinking = _thinking("original reasoning")
    live.assistant_generation_state = "complete"
    live.variants = ConsoleVariantSet.from_generations(
        turn_id="assistant-1",
        generations=[
            store._generation_variant(live),
            ConsoleVariant(
                content="non-database answer",
                thinking=_thinking("non-database reasoning"),
                assistant_generation_state="complete",
            ),
        ],
        selected_index=0,
    )
    return live


def test_complete_projection_succeeds_on_non_database_adapter_without_sync(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "non-db-success.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    store, _session_id = _restored_store(db, conversation_id)
    persistence = _NonDatabaseGenerationPersistence()
    store.persistence = persistence  # type: ignore[assignment]
    _install_thinking_variant(store)

    selected = store.select_variant("assistant-1", 1)

    assert selected.content == "non-database answer"
    assert selected.thinking == _thinking("non-database reasoning")
    assert len(persistence.projections) == 1
    assert persistence.projections[0]["thinking_blocks_json"] == (
        dump_thinking_blocks_json(_thinking("non-database reasoning"))
    )


def test_configured_sync_without_committed_source_fails_before_non_db_write(
    tmp_path: Path,
) -> None:
    from tldw_chatbook.Sync_Interop.chat_outbox_producer import (
        ChatSyncV2OutboxProducer,
    )

    db, conversation_id, repository = _database(tmp_path / "non-db-sync.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    store, _session_id = _restored_store(db, conversation_id)
    persistence = _NonDatabaseGenerationPersistence()
    store.persistence = persistence  # type: ignore[assignment]
    live = _install_thinking_variant(store)
    before = store._generation_variant(live)
    store.sync_v2_server_profile_id = "server-a"
    store.sync_v2_chat_producer = ChatSyncV2OutboxProducer(
        state_repository=object(),
        source=None,
    )

    with pytest.raises(RuntimeError, match="committed-intent source"):
        store.select_variant("assistant-1", 1)

    assert persistence.projections == []
    after = store._generation_variant(store._message_or_raise("assistant-1"))
    assert replace(after, id=before.id) == before


def _memory_thinking_store(
    envelope: ThinkingEnvelope | None = None,
) -> tuple[ConsoleChatStore, str]:
    store = ConsoleChatStore()
    session = store.create_session(title="thinking-edit")
    message = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="the answer"
    )
    if envelope is not None:
        store.replace_message_thinking(message.id, envelope)
    return store, message.id


def test_edit_thinking_block_updates_text_and_persists_projection(
    tmp_path: Path,
) -> None:
    db, conversation_id, repository = _database(tmp_path / "edit-thinking.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    canonical = dump_thinking_blocks_json(_thinking("old reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'old answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (canonical,),
    )
    store, _session_id = _restored_store(db, conversation_id)

    edited = store.update_message_thinking_block(
        "assistant-1", "reasoning-1", "cleaned reasoning"
    )
    row = db.get_message_by_id("assistant-1")

    assert edited.content == "old answer"
    assert edited.thinking is not None
    assert edited.thinking.blocks[0].text == "cleaned reasoning"
    assert edited.thinking.blocks[0].block_id == "reasoning-1"
    assert edited.thinking.blocks[0].source_format == "think_tag"
    assert row["content"] == "old answer"
    assert row["thinking_blocks_json"] == dump_thinking_blocks_json(edited.thinking)


def test_edit_thinking_block_updates_selected_variant_envelope(tmp_path: Path) -> None:
    db, conversation_id, repository = _database(tmp_path / "edit-variant.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    store, _session_id = _restored_store(db, conversation_id)
    live = _install_thinking_variant(store)
    assert live.variants is not None
    content_before = live.content

    edited = store.update_message_thinking_block(
        "assistant-1", "reasoning-1", "cleaned reasoning"
    )
    message = store.get_message("assistant-1")

    assert message.variants is not None
    assert message.variants.selected_index == 0
    selected = message.variants.variants[0]
    assert selected.thinking is not None
    assert selected.thinking.blocks[0].text == "cleaned reasoning"
    other = message.variants.variants[1]
    assert other.thinking is not None
    assert other.thinking.blocks[0].text == "non-database reasoning"
    assert edited.thinking is not None
    assert edited.thinking.blocks[0].text == "cleaned reasoning"
    assert message.content == content_before


def test_edit_thinking_block_rejects_blank_text() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))

    with pytest.raises(ValueError, match="blank"):
        store.update_message_thinking_block(message_id, "reasoning-1", "   ")


def test_edit_thinking_block_rejects_unknown_block() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))

    with pytest.raises(ValueError, match="Unknown thinking block"):
        store.update_message_thinking_block(message_id, "missing-1", "new text")

    unchanged = store.get_message(message_id)
    assert unchanged.thinking is not None
    assert unchanged.thinking.blocks[0].text == "reasoning"


def test_edit_thinking_block_rejects_owner_without_thinking() -> None:
    store, message_id = _memory_thinking_store(None)

    with pytest.raises(ValueError, match="no thinking"):
        store.update_message_thinking_block(message_id, "reasoning-1", "new text")


def test_edit_thinking_block_rejects_proprietary_block() -> None:
    envelope = ThinkingEnvelope(
        (
            DisplayableThinkingBlock(
                block_id="reasoning-1",
                round_ordinal=0,
                provider="llama_cpp",
                model="test-model",
                protocol="chat_completions",
                source_format="think_tag",
                status="complete",
                text="visible reasoning",
            ),
            ProprietaryThinkingBlock(
                block_id="private-1",
                round_ordinal=1,
                provider="moonshot",
                model="kimi-k3",
                protocol="chat_completions",
                source_format="preserved_reasoning",
                status="complete",
            ),
        )
    )
    store, message_id = _memory_thinking_store(envelope)

    with pytest.raises(ValueError, match="Proprietary thinking"):
        store.update_message_thinking_block(message_id, "private-1", "leaked text")

    unchanged = store.get_message(message_id)
    assert isinstance(unchanged.thinking.blocks[1], ProprietaryThinkingBlock)


def test_edit_thinking_block_rejects_start_anchored_token_injection() -> None:
    envelope = ThinkingEnvelope(
        (
            DisplayableThinkingBlock(
                block_id="reasoning-1",
                round_ordinal=0,
                provider="llama_cpp",
                model="test-model",
                protocol="chat_completions",
                source_format="start_anchored_think",
                status="complete",
                text="honest reasoning",
            ),
        )
    )
    store, message_id = _memory_thinking_store(envelope)

    with pytest.raises(ValueError, match="think"):
        store.update_message_thinking_block(
            message_id, "reasoning-1", "cleaned <think>injected</think>"
        )

    unchanged = store.get_message(message_id)
    assert unchanged.thinking.blocks[0].text == "honest reasoning"


def test_edit_thinking_block_rejects_streaming_owner() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))
    store._message_or_raise(message_id).status = "streaming"

    with pytest.raises(ValueError, match="finish"):
        store.update_message_thinking_block(message_id, "reasoning-1", "new text")


def test_edit_thinking_block_rejects_disabled_generation_actions() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))
    store._message_or_raise(message_id).thinking_actions_enabled = False

    with pytest.raises(ConsoleThinkingCompatibilityError):
        store.update_message_thinking_block(message_id, "reasoning-1", "new text")


def test_edit_thinking_block_rejects_non_assistant_owner() -> None:
    store = ConsoleChatStore()
    session = store.create_session(title="user-row")
    user = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="hello"
    )

    with pytest.raises(ValueError, match="assistant"):
        store.update_message_thinking_block(user.id, "reasoning-1", "new text")


def test_edit_thinking_block_rejects_oversized_text() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))

    with pytest.raises(ThinkingEnvelopeValidationError):
        store.update_message_thinking_block(
            message_id, "reasoning-1", "x" * (MAX_THINKING_TEXT_BYTES + 1)
        )


def test_edit_thinking_block_rejects_stale_expected_text() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))

    with pytest.raises(ValueError, match="changed while editing"):
        store.update_message_thinking_block(
            message_id,
            "reasoning-1",
            "cleaned reasoning",
            expected_text="stale prefill text",
        )

    unchanged = store.get_message(message_id)
    assert unchanged.thinking is not None
    assert unchanged.thinking.blocks[0].text == "reasoning"


def test_edit_thinking_block_accepts_matching_expected_text() -> None:
    store, message_id = _memory_thinking_store(_thinking("reasoning"))

    edited = store.update_message_thinking_block(
        message_id,
        "reasoning-1",
        "cleaned reasoning",
        expected_text="reasoning",
    )

    assert edited.thinking is not None
    assert edited.thinking.blocks[0].text == "cleaned reasoning"


def test_thinking_edit_reconcile_records_sync_version_hash(tmp_path: Path) -> None:
    db, conversation_id, repository = _database(tmp_path / "edit-sync-hash.sqlite")
    _insert(db, repository, _acceptance(conversation_id))
    canonical = dump_thinking_blocks_json(_thinking("old reasoning"))
    _raw_semantic_corruption(
        db,
        "UPDATE messages SET content = 'old answer', thinking_blocks_json = ?, "
        "assistant_generation_state = 'complete' WHERE id = 'assistant-1'",
        (canonical,),
    )
    store, _session_id = _restored_store(db, conversation_id)

    class _ReconcileProducer:
        source = CharactersRAGDBChatSyncSource(db)

        def reconcile_chat_message_intent(self, **_kwargs: object) -> dict[str, object]:
            return {
                "status": "enqueued",
                "outbox_entry": {"envelope": {"payload_hash": "hash-after-edit"}},
            }

    store.sync_v2_server_profile_id = "server-a"
    store.sync_v2_chat_producer = _ReconcileProducer()

    store.update_message_thinking_block("assistant-1", "reasoning-1", "cleaned")

    stable_key = f"{conversation_id}:assistant-1"
    assert store._sync_v2_message_versions.get(stable_key) == "hash-after-edit"


@pytest.mark.parametrize("version", [1, 2])
def test_upgraded_persistence_preflight_accepts_ordinary_thinking(version):
    backend = type(
        "Backend", (), {"thinking_round_trip_version": lambda self: version}
    )()
    require_thinking_persistence_support(
        backend, persistent=True, may_emit_thinking=True
    )


def test_v2_suffix_refuses_v1_backend_before_live_owner_mutation(tmp_path):
    db, conversation_id, _repository = _database(tmp_path / "old-backend.sqlite")
    try:
        message_id = db.add_message(
            {
                "id": "assistant-1",
                "conversation_id": conversation_id,
                "sender": "assistant",
                "role": "assistant",
                "content": "answer",
            }
        )
        store, _session_id = _restored_store(db, conversation_id)
        store.persistence.thinking_round_trip_version = lambda: 1
        before = store.get_message(message_id)
        suffix = ThinkingEnvelope(
            (replace(_thinking("suffix").blocks[0], prefill_replay_eligible=False),)
        )
        with pytest.raises(ConsoleThinkingCompatibilityError):
            store.replace_message_thinking(message_id, suffix)
        assert store.get_message(message_id) == before
        assert db.get_message_by_id(message_id)["thinking_blocks_json"] is None
    finally:
        db.close_connection()


def test_v2_selected_generation_restore_and_edit_retain_eligibility(tmp_path):
    db, conversation_id, repository = _database(tmp_path / "v2-selected.sqlite")
    try:
        _insert(db, repository, _acceptance(conversation_id))
        suffix = ThinkingEnvelope(
            (replace(_thinking("suffix").blocks[0], prefill_replay_eligible=False),)
        )
        db.update_message(
            "assistant-1",
            {
                "content": "original",
                "thinking_blocks_json": dump_thinking_blocks_json(suffix),
                "assistant_generation_state": "complete",
            },
            1,
        )
        store, _session_id = _restored_store(db, conversation_id)
        assert store.get_message("assistant-1").thinking == suffix
        store.begin_variant_stream("assistant-1")
        store.replace_message_thinking("assistant-1", _thinking("unseeded"))
        store.append_stream_chunk("assistant-1", "new")
        store.finalize_variant_stream("assistant-1")
        restored = store.select_variant("assistant-1", 0)
        assert restored.thinking == suffix
        edited = store.update_message_thinking_block(
            "assistant-1", "reasoning-1", "edited suffix"
        )
        assert edited.thinking.blocks[0].prefill_replay_eligible is False
        assert (
            parse_thinking_blocks_json(
                db.get_message_by_id("assistant-1")["thinking_blocks_json"]
            )
            .blocks[0]
            .prefill_replay_eligible
            is False
        )
    finally:
        db.close_connection()


def test_initial_v2_generation_save_refuses_old_backend_without_partial_record(
    tmp_path,
):
    db, conversation_id, repository = _database(tmp_path / "v2-create.sqlite")
    try:
        _insert(db, repository, _acceptance(conversation_id))
        store, session_id = _restored_store(db, conversation_id)
        store.persistence.thinking_round_trip_version = lambda: 1
        message = store.append_message(
            session_id,
            role=ConsoleMessageRole.ASSISTANT,
            content="",
            persist=True,
            defer_terminal_persistence=True,
        )
        live = store._message_or_raise(message.id)
        live.thinking = ThinkingEnvelope(
            (replace(_thinking("suffix").blocks[0], prefill_replay_eligible=False),)
        )
        store.append_stream_chunk(message.id, "answer")
        with pytest.raises(ConsoleThinkingCompatibilityError):
            store.mark_message_complete(message.id)
        assert db.get_message_by_id(message.id) is None
        assert store.get_message(message.id).persisted_message_id is None
    finally:
        db.close_connection()
