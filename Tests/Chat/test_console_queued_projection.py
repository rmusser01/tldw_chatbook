"""The transcript row of one accepted, user-delegated request."""

import sqlite3
from types import SimpleNamespace

import pytest

from Tests.console_provider_doubles import persisted_console_store
from tldw_chatbook.Agents.agent_models import QueuedChildReceipt
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_queued_projection import (
    QueuedProjectionConflict,
    QueuedProjectionElsewhere,
    project_queued_delegation,
)
from tldw_chatbook.Chat.message_metadata import MessageMetadata

TEXT = "  review the parser\n"


@pytest.fixture(params=["saved", "temporary"])
def chat(tmp_path, request):
    saved = request.param == "saved"
    store = persisted_console_store(database_path=tmp_path / "chacha.sqlite")
    session = store.create_session(title="Research", ephemeral=not saved)
    first = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="earlier", persist=saved
    )
    receipt = QueuedChildReceipt(
        entry_id="entry-1",
        run_id="run-1",
        conversation_id=session.persisted_conversation_id or session.id,
        work_chain_id="chain-1",
        runtime_owner_id="owner-1",
        definition_id="definition-1",
        owner_message_id="delegated-1",
        source_parent_message_id=first.persisted_message_id or first.id,
    )

    def project(text=TEXT, **over):
        return project_queued_delegation(
            store, session.id, receipt, expected_native_leaf_id=first.id, text=text,
            agent="bug-hunter", **over,
        )

    return SimpleNamespace(
        store=store, session=session, first=first, project=project,
        saved=saved, db=store.persistence.db,
    )


def _saved_row(chat):
    with chat.db.transaction() as conn:
        row = conn.execute(
            "SELECT parent_message_id, content, sender, metadata_json "
            "FROM messages WHERE id = 'delegated-1'"
        ).fetchone()
    return dict(row) if row is not None else None


def _native(chat):
    return [row.id for row in chat.store.messages_for_session(chat.session.id)]


def _cursor(chat):
    return chat.db.get_conversation_active_cursor(
        chat.session.persisted_conversation_id
    )


def test_projection_writes_one_exact_row_and_a_retry_adopts_it(chat):
    for _attempt in range(2):
        row = chat.project()
        assert (row.id, row.role, row.content) == (
            "delegated-1", ConsoleMessageRole.USER, TEXT,
        )
        assert row.metadata.origin == "queued_delegation"
        assert row.metadata.delegated_run_id == "run-1"
        assert row.metadata.delegated_agent == "bug-hunter"
        assert _native(chat) == [chat.first.id, "delegated-1"]
    if not chat.saved:
        assert _saved_row(chat) is None
        return
    assert row.persisted_message_id == "delegated-1"
    saved = _saved_row(chat)
    assert MessageMetadata.from_json(saved["metadata_json"]) == row.metadata
    assert (saved["parent_message_id"], saved["content"], saved["sender"]) == (
        chat.first.persisted_message_id, TEXT, "user",
    )
    assert _cursor(chat) == ("delegated-1", None)


def test_projection_refuses_a_chat_that_moved_on(chat):
    """Neither a sibling nor a cursor move, whatever the user went on to do."""
    chat.store.append_message(
        chat.session.id, role=ConsoleMessageRole.USER, content="moved on",
        persist=chat.saved,
    )
    before = _native(chat)
    with pytest.raises(QueuedProjectionConflict):
        chat.project()
    assert _native(chat) == before
    assert _saved_row(chat) is None


@pytest.mark.parametrize("chat", ["saved"], indirect=True)
def test_delegated_projection_refuses_changed_durable_cursor(chat):
    """Another window moved the saved chat; this one has not reloaded it."""
    conversation = chat.session.persisted_conversation_id
    other = chat.store.persistence.create_message(
        conversation_id=conversation, sender="user", content="from elsewhere",
        parent_message_id=chat.first.persisted_message_id,
    )
    chat.db.set_conversation_active_leaf(conversation, other)
    before = _native(chat)
    with pytest.raises(QueuedProjectionConflict):
        chat.project()
    assert _native(chat) == before
    assert chat.store.active_leaf(chat.session.id) == chat.first.id
    assert _saved_row(chat) is None
    assert _cursor(chat) == (other, None)


@pytest.mark.parametrize("chat", ["saved"], indirect=True)
@pytest.mark.parametrize("step", ["insert", "cursor"])
def test_a_failed_write_leaves_nothing_and_can_be_retried(chat, monkeypatch, step):
    name = {"insert": "add_message_with_semantic_sidecars",
            "cursor": "set_conversation_active_leaf"}[step]
    with monkeypatch.context() as patch:
        def fail(*_args, **_kwargs):
            raise sqlite3.OperationalError("disk I/O error")

        patch.setattr(chat.db, name, fail)
        with pytest.raises(Exception):  # noqa: B017 - any failure keeps the gate
            chat.project()
        assert _native(chat) == [chat.first.id]
        assert _saved_row(chat) is None
    assert chat.project().id == "delegated-1"
    assert _cursor(chat) == ("delegated-1", None)


@pytest.mark.parametrize("chat", ["saved"], indirect=True)
def test_a_row_saved_before_its_failure_is_adopted_not_written_twice(chat):
    """The commit landed but its answer was lost, so only this window lacks it."""
    conversation = chat.session.persisted_conversation_id
    chat.store.persistence.create_message(
        conversation_id=conversation, sender="user", content=TEXT,
        message_id="delegated-1", parent_message_id=chat.first.persisted_message_id,
        metadata_json=MessageMetadata(
            origin="queued_delegation", delegated_run_id="run-1"
        ).to_json(),
    )
    chat.db.set_conversation_active_leaf(conversation, "delegated-1")
    # Giving up on it is not losing it, even from a chat that moved on.
    chat.store.set_active_leaf(chat.session.id, None)
    with pytest.raises(QueuedProjectionElsewhere):
        chat.project(adopt_only=True)
    chat.store.set_active_leaf(chat.session.id, chat.first.id)
    chat.db.set_conversation_active_leaf(conversation, "delegated-1")
    row = chat.project()
    assert row.persisted_message_id == "delegated-1"
    assert _native(chat) == [chat.first.id, "delegated-1"]
    with pytest.raises(QueuedProjectionConflict):
        chat.project("a different request")
