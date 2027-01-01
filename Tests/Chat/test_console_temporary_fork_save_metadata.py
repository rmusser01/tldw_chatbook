"""A temporary fork is saved with replies that have facts of their own (TASK-61231).

Saving a fork writes a fork-only record for a failed or stopped reply. A reply
that also had its own metadata made the whole save fail, although an ordinary
temporary chat with the same history could be saved.

The controller, store and SQLite file are real; only the provider is scripted.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio

from Tests.Chat.test_console_turn_resend import _controller
from Tests.Chat.test_reasoning_prefill_lifecycle import SeedGateway
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_DISPATCH_DISCARDED_COPY,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleDispatchSettlementError,
)
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Video_Generation.video_metadata import VideoGenerationMetadata

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


class _Gateway(SeedGateway):
    """Replies at once; ``fail_call`` fails and ``hold_call`` waits for a Stop."""

    def __init__(self):
        super().__init__()
        self.hold_call = None

    async def stream_chat(self, resolution, messages, **kwargs):
        call = len(self.user_turns)
        if call != self.hold_call:
            self.release[call].set()
            async for chunk in super().stream_chat(resolution, messages, **kwargs):
                yield chunk
            return
        self.user_turns.append("held")
        yield "partial"
        self.started[call].set()
        await self.release[call].wait()


@pytest_asyncio.fixture
async def app(tmp_path):
    db = CharactersRAGDB(tmp_path / "fork.sqlite", client_id="fork-save")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    gateway = _Gateway()
    controller = _controller(store, gateway)
    yield SimpleNamespace(
        db=db, store=store, gateway=gateway, controller=controller, session=None
    )
    await controller.shutdown()
    db.close()


def _start(app, *, character=False):
    owner = {}
    if character:
        character_id = int(app.db.add_character_card({"name": "Actor"}))
        owner = {
            "assistant_kind": "character",
            "assistant_id": str(character_id),
            "character_id": character_id,
        }
    app.session = app.store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
        ephemeral=True,
        **owner,
    )


def _fork(app):
    app.session = app.store.register_fork_snapshot(
        app.store.stage_fork_snapshot(
            app.store.issue_fork_fence(_reply(app).id),
            title="Fork",
            fork_session_id="fork",
            fork_conversation_id=None,
            destination_durable=False,
        ),
        activate=True,
    )


def _reply(app):
    rows = app.store.messages_for_session(app.session.id)
    return [row for row in rows if row.role is ConsoleMessageRole.ASSISTANT][-1]


async def _send(app, text, outcome="complete"):
    """Send ``text`` through the controller and end its reply as ``outcome``."""
    call = len(app.gateway.user_turns)
    app.gateway.fail_call = call if outcome == "failed" else None
    app.gateway.hold_call = call if outcome == "stopped" else None
    sending = asyncio.create_task(
        app.controller.submit_draft(text, session_id=app.session.id)
    )
    if outcome == "stopped":
        await asyncio.wait_for(app.gateway.started[call].wait(), 10)
        assert app.controller.stop_active_run()
    await sending
    assert _reply(app).status == outcome


def _save(app):
    """Save the chat; return its reopened turns and the last reply's stored facts."""
    conversation_id = app.store.promote_ephemeral_session(app.session.id)
    assert conversation_id
    tree = ChatConversationService(app.db).get_conversation_tree(
        conversation_id, depth_cap=100, root_limit=100
    )
    row = app.db.get_message_by_id(_reply(app).persisted_message_id)
    rows = console_messages_from_conversation_tree(tree, db=app.db)
    return (
        # A failed or stopped send also leaves a system row with its reason.
        [row for row in rows if row.role is not ConsoleMessageRole.SYSTEM],
        json.loads(row["metadata_json"]),
    )


@pytest.mark.parametrize("forked", [False, True])
async def test_a_failed_reply_with_a_reasoning_prefill_is_saved(app, forked):
    _start(app)
    await _send(app, "first")
    if forked:
        _fork(app)
    app.store.reasoning_prefill_state(app.session.id).set_next(PrefillValue(text="Go"))
    await _send(app, "second", "failed")
    assert _reply(app).metadata.reasoning_prefill_retry_required

    rows, facts = _save(app)

    assert facts["reasoning_prefill_retry_required"] is True
    assert [row.content for row in rows] == ["first", "reply-1", "second", "reply-2"]


@pytest.mark.parametrize("outcome", ["stopped", "failed"])
@pytest.mark.parametrize("forked", [False, True])
async def test_an_unfinished_character_reply_is_saved(app, forked, outcome):
    _start(app, character=True)
    await _send(app, "first")
    if forked:
        _fork(app)
    await _send(app, "second", outcome)
    text = _reply(app).content
    assert _reply(app).metadata.character_emote

    rows, facts = _save(app)

    assert facts["character_emote"]["fallback_reason"] == outcome
    assert [row.content for row in rows] == ["first", "reply-1", "second", text]


@pytest.mark.parametrize("outcome", ["complete", "failed"])
async def test_a_copied_reply_that_was_retried_in_the_fork_is_saved(app, outcome):
    """Retry writes a new answer into the copied row, which is then no copy."""
    _start(app, character=True)
    await _send(app, "first", "failed")
    _fork(app)
    assert not _reply(app).metadata.character_emote
    app.gateway.fail_call = 1 if outcome == "failed" else None

    await app.controller.retry_message(_reply(app).id)
    assert (_reply(app).status, _reply(app).content) == (outcome, "reply-2")
    emote = _reply(app).metadata.character_emote
    assert emote

    rows, facts = _save(app)

    assert facts["character_emote"]["fallback_reason"] == emote.fallback_reason
    assert [row.content for row in rows] == ["first", "reply-2"]


async def test_an_unfinished_reply_without_facts_keeps_its_label(app):
    """The fork record stays for every reply that has nothing else to store."""
    _start(app)
    await _send(app, "first", "failed")
    _fork(app)
    await _send(app, "second", "stopped")

    rows, facts = _save(app)

    assert facts["console_fork"]["status"] == "stopped"
    assert [row.status for row in rows] == ["complete", "failed", "complete", "stopped"]


@pytest.mark.parametrize("forked", [False, True])
async def test_a_reply_discarded_from_its_recovery_card_is_saved(
    app, monkeypatch, forked
):
    """Discard leaves the reply in the tree (TASK-63877); the save must take it."""
    _start(app)
    await _send(app, "first")
    if forked:
        _fork(app)
    await _send(app, "second", "stopped")
    with monkeypatch.context() as patch:
        # A temporary reply has no closing write, so its close is refused here.
        patch.setattr(app.store, "settle_dispatch_recovery", lambda *_a, **_k: False)
        with pytest.raises(ConsoleDispatchSettlementError):
            await app.controller.submit_draft("third", session_id=app.session.id)
    assert app.store.mark_dispatch_recovery_needed(app.session.id, _reply(app).id)
    assert (await app.controller.discard_dispatch_recovery(app.session.id)).accepted
    assert _reply(app).status == "discarded"

    rows, facts = _save(app)

    assert "console_fork" not in facts  # stored as in an ordinary temporary chat
    label = "stopped" if forked else "complete"  # only a fork keeps the label
    assert [(row.content, row.status) for row in rows] == [
        ("first", "complete"),
        ("reply-1", "complete"),
        ("second", "complete"),
        ("partial", label),
        ("third", "complete"),
        (CONSOLE_DISPATCH_DISCARDED_COPY, "complete"),
    ]
    assert rows[3].assistant_generation_state == "stopped"
    assert rows[5].assistant_generation_state == "discarded"


@pytest.mark.parametrize("saved_source", [False, True])
async def test_a_temporary_fork_holding_a_video_is_saved(app, saved_source):
    """A copied video keeps its own facts; they leave no room for the fork record."""
    app.session = app.store.create_session(
        settings=ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
        ephemeral=not saved_source,
    )
    await _send(app, "first")
    app.store.append_video_message(
        app.session.id,
        video_metadata=VideoGenerationMetadata(
            name="clip", prompt="animate", backend="minimax"
        ),
        persist=True,
    )
    if saved_source:
        await app.store.hydrate_session_library_policy(app.session.id)
    _fork(app)
    assert _reply(app).video_metadata.is_unavailable_tombstone

    rows, facts = _save(app)

    assert facts["video_generation"]["prompt"] == "animate"
    assert rows[-1].video_metadata.is_unavailable_tombstone
