"""Controller-level tests for regenerate-as-sibling (Phase A, Task 6).

``regenerate_message`` used to stream a replacement variant into the SAME
assistant message (``variant_mode=True`` -> ``begin_variant_stream`` /
``finalize_variant_stream``). It now forks a persisted SIBLING assistant
node under the anchor's own parent (``store.create_sibling``) and streams
into that new node normally (``variant_mode=False``), so a mid-conversation
regenerate creates a real branch instead of mutating history in place.
"""

import pytest

from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from Tests.console_provider_doubles import provider_resolution

pytestmark = pytest.mark.bootstrap_profile


class StreamingGateway:
    async def resolve_for_send(self, selection):
        return provider_resolution(base_url="http://127.0.0.1:9099")

    async def stream_chat(self, resolution, messages, **kwargs):
        for chunk in ("hel", "lo"):
            yield chunk


class FailingBeforeAnyChunkGateway(StreamingGateway):
    async def stream_chat(self, resolution, messages, **kwargs):
        raise RuntimeError("regen exploded")
        yield ""  # pragma: no cover - unreachable, keeps this an async generator


def _restored_failure_row(store, session_id, result):
    """The transcript-only failure row a failed regenerate leaves as the leaf.

    Since a14733851c a failed regenerate re-homes the provider-failure SYSTEM
    row from beneath the failed sibling onto the restored anchor, so the
    failure stays visible while the anchor's branch is active again.
    """
    row = store.get_message(store.active_leaf(session_id))
    assert row.role is ConsoleMessageRole.SYSTEM
    assert row.content == result.visible_copy
    return row


@pytest.mark.asyncio
async def test_regenerate_creates_sibling_and_streams_into_new_active_leaf():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hi")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="seed"
    )

    result = await controller.regenerate_message(a1.id)

    assert result.accepted is True

    # Two assistant children now live under a1's own parent.
    siblings, _index, count = store.siblings_at(a1.id)
    assert count == 2
    sibling_ids = {s.id for s in siblings}
    assert a1.id in sibling_ids

    # The active leaf moved to the NEW child, not a1.
    new_leaf_id = store.active_leaf(session.id)
    assert new_leaf_id != a1.id
    assert new_leaf_id in sibling_ids

    # The new child carries the freshly streamed text.
    new_message = store.get_message(new_leaf_id)
    assert new_message.content == "hello"
    assert new_message.status == "complete"

    # a1 is untouched and now off the active path.
    unchanged_a1 = store.get_message(a1.id)
    assert unchanged_a1.content == "seed"
    assert a1.id not in store.active_path_message_ids(session.id)


@pytest.mark.asyncio
async def test_regenerate_mid_conversation_forks_branch_and_preserves_old_tail():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    u1 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="q1")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="a1-seed"
    )
    u2 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="q2")
    a2 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="a2-seed"
    )

    result = await controller.regenerate_message(a1.id)

    assert result.accepted is True
    new_leaf_id = store.active_leaf(session.id)
    assert new_leaf_id not in {a1.id, a2.id}

    # Active path now runs straight from u1 to the new sibling -- the old
    # tail (u2, a2) has dropped off the visible branch.
    assert store.active_path_message_ids(session.id) == [u1.id, new_leaf_id]

    # The old tail is not deleted -- it is still reachable by swiping back.
    assert store.get_message(a1.id).content == "a1-seed"
    assert store.get_message(u2.id).content == "q2"
    assert store.get_message(a2.id).content == "a2-seed"
    store.set_active_leaf(session.id, a2.id)
    assert store.active_path_message_ids(session.id) == [u1.id, a1.id, u2.id, a2.id]


@pytest.mark.asyncio
async def test_regenerate_stream_failure_retains_failed_sibling_and_restores_anchor():
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.ensure_session()
    u1 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hi")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="seed"
    )

    controller.provider_gateway = FailingBeforeAnyChunkGateway()
    result = await controller.regenerate_message(a1.id)

    assert result.accepted is True
    assert "Provider stream failed:" in result.visible_copy

    # a1 is completely untouched by the failed regenerate.
    unchanged_a1 = store.get_message(a1.id)
    assert unchanged_a1.content == "seed"
    assert unchanged_a1.status == "complete"

    siblings, _index, count = store.siblings_at(a1.id)
    assert count == 2
    new_sibling = next(sibling for sibling in siblings if sibling.id != a1.id)
    assert new_sibling.status == "failed"
    # a14733851c: the anchor's branch is active again, and the transcript-only
    # failure row is re-homed beneath the anchor (it was under the sibling).
    failure_row = _restored_failure_row(store, session.id, result)
    assert store.active_path_message_ids(session.id) == [u1.id, a1.id, failure_row.id]
    assert {"role": "assistant", "content": "seed"} in (
        controller._provider_messages_for_session(session.id)
    )


def _refusing_rehome(monkeypatch, store, anchor_id, refused):
    """Make one re-home move fail as a dispatch checkpoint's guard, or not."""
    from tldw_chatbook.Chat.console_dispatch_repository import (
        CURSOR_REFUSAL,
        PENDING_BRANCH_REFUSAL,
    )

    real_delete, real_leaf = store.delete_message, store.set_active_leaf

    def delete(message_id, **kwargs):
        if refused in {"delete", "other"}:
            raise ValueError(PENDING_BRANCH_REFUSAL if refused == "delete" else "other")
        return real_delete(message_id, **kwargs)

    def set_leaf(session_id, message_id):
        if refused == "cursor" and message_id == anchor_id:
            raise RuntimeError(CURSOR_REFUSAL)
        return real_leaf(session_id, message_id)

    monkeypatch.setattr(store, "delete_message", delete)
    monkeypatch.setattr(store, "set_active_leaf", set_leaf)


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", ["delete", "cursor"])
async def test_a_failed_regenerate_keeps_its_sibling_when_a_dispatch_guard_refuses(
    monkeypatch, refused
):
    """TASK-33621.195: another window's reply can commit its checkpoint after
    this reply failed and before its re-home. The branch guard then refuses the
    failure row's delete, or the cursor guard the move back; the failed sibling
    stays, with its reason beneath it. Red before review r3: the guard's error
    escaped regenerate_message."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeAnyChunkGateway()
    )
    session = store.ensure_session()
    u1 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hi")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="seed"
    )
    _refusing_rehome(monkeypatch, store, a1.id, refused)

    result = await controller.regenerate_message(a1.id)

    assert result.accepted is True
    assert "Provider stream failed:" in result.visible_copy
    path = store.messages_for_session(session.id)
    assert [row.id for row in path][0] == u1.id and len(path) == 3
    failed, reason = path[1:]
    assert (failed.status, failed.id != a1.id) == ("failed", True)
    assert (reason.role, reason.content) == (
        ConsoleMessageRole.SYSTEM,
        result.visible_copy,
    )


@pytest.mark.asyncio
async def test_a_failed_regenerate_raises_any_other_rehome_error(monkeypatch):
    """Only the dispatch guards' own refusals are tolerated (TASK-33621.195)."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeAnyChunkGateway()
    )
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="Hi")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="seed"
    )
    _refusing_rehome(monkeypatch, store, a1.id, "other")

    with pytest.raises(ValueError, match="other"):
        await controller.regenerate_message(a1.id)


@pytest.mark.asyncio
async def test_regenerate_mid_conversation_failure_restores_selected_anchor_not_former_tail():
    store = ConsoleChatStore()
    controller = ConsoleChatController(
        store=store, provider_gateway=FailingBeforeAnyChunkGateway()
    )
    session = store.ensure_session()
    u1 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="q1")
    a1 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="a1-seed"
    )
    u2 = store.append_message(session.id, role=ConsoleMessageRole.USER, content="q2")
    a2 = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="a2-seed"
    )

    result = await controller.regenerate_message(a1.id)

    assert result.accepted is True
    assert "Provider stream failed:" in result.visible_copy
    # a14733851c: the selected anchor's branch, plus the re-homed failure row.
    failure_row = _restored_failure_row(store, session.id, result)
    assert store.active_path_message_ids(session.id) == [u1.id, a1.id, failure_row.id]
    assert store.get_message(u2.id).content == "q2"
    assert store.get_message(a2.id).content == "a2-seed"
    assert u2.id not in store.active_path_message_ids(session.id)
    assert a2.id not in store.active_path_message_ids(session.id)

    siblings, _index, count = store.siblings_at(a1.id)
    assert count == 2
    failed_sibling = next(sibling for sibling in siblings if sibling.id != a1.id)
    assert failed_sibling.status == "failed"

    provider_messages = controller._provider_messages_for_session(session.id)
    assert provider_messages[-1] == {
        "role": "assistant",
        "content": "a1-seed",
    }


@pytest.mark.asyncio
async def test_regenerate_on_leading_greeting_still_blocks_without_mutating_tree():
    """Blocking a regenerate (no user turn yet) must not fork a stray node."""
    store = ConsoleChatStore()
    controller = ConsoleChatController(store=store, provider_gateway=StreamingGateway())
    session = store.create_session(title="Chat with Elara")
    greeting = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Greetings.",
        persist=False,
    )

    result = await controller.regenerate_message(greeting.id)

    assert result.accepted is False
    # No sibling was created: the greeting still has no siblings at all.
    siblings, _index, count = store.siblings_at(greeting.id)
    assert count == 1
    assert store.get_message(greeting.id).content == "Greetings."


@pytest.mark.asyncio
async def test_regenerate_persists_new_sibling_when_store_has_persistence(tmp_path):
    """Critical regression: the regenerated sibling must be durably persisted.

    ``create_sibling`` defaults ``persist=False``. Before this fix,
    ``regenerate_message`` called it with no ``persist`` kwarg at all, so the
    freshly forked node was never registered in
    ``_pending_persistence_message_ids``. When the stream completed,
    ``mark_message_complete`` -> ``_persist_existing_message`` saw
    ``persisted_message_id is None`` and deferred to
    ``_persist_pending_message_if_ready``, which no-opped because the node's
    id was never marked pending -- so on a persistence-backed session (the
    normal production configuration, since ``chat_screen.py`` always wires
    real persistence when ``chachanotes_db`` exists), the regenerated reply
    was silently never written to the DB and vanished on resume.

    TASK-39164: this drove a narrow create-message fake, which a persisted
    chat outgrew -- the generation projection writer (67599acd6e), the
    pre-provider mix-in attempt save (7970fbcada) and the branch-mutation
    transaction each refuse it by design. It now drives the production
    persistence over a real ChaChaNotes file and reads the row back.
    """
    chat_db = CharactersRAGDB(tmp_path / "regenerate.sqlite", "regenerate-persist")
    try:
        store = ConsoleChatStore(persistence=ChatPersistenceService(chat_db))
        controller = ConsoleChatController(
            store=store, provider_gateway=StreamingGateway()
        )
        session = store.create_session(
            title="t", settings=ConsoleSessionSettings(provider="llama_cpp")
        )
        store.active_session_id = session.id
        u1 = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="Hi", persist=True
        )
        a1 = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content="seed", persist=True
        )

        result = await controller.regenerate_message(a1.id)

        assert result.accepted is True
        new_leaf_id = store.active_leaf(session.id)
        assert new_leaf_id != a1.id
        new_message = store.get_message(new_leaf_id)
        assert new_message.content == "hello"
        assert new_message.status == "complete"

        # The sibling must be durably persisted -- not left with a None id that
        # would make it silently vanish from the DB.
        assert new_message.persisted_message_id is not None
        row = chat_db.get_message_by_id(new_message.persisted_message_id)
        assert row is not None
        assert row["content"] == "hello"
        # ...as a durable sibling of the anchor, under the same user row.
        assert row["parent_message_id"] == store.get_message(u1.id).persisted_message_id
    finally:
        chat_db.close_connection()
