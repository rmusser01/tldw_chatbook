"""TASK-64391: a persona chat keeps its prompt template when forked or saved.

The template is the trusted source of the system prompt: a new display name is
filled into it. A chat that loses it keeps the old name in its prompt for good.
These tests use the real store and ``ChatPersistenceService`` on a SQLite file,
and reopen each chat in a second store, as after a restart.
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Chat.test_console_fork_fresh_lineage import _controller, _fork_and_commit
from Tests.Chat.test_console_settings_apply_store import _submission
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession, ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    apply_resume_settings_overrides,
    hydrate_console_session,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

pytestmark = pytest.mark.bootstrap_profile

_TEMPLATE = "Guide {{user}} as {{char}}."
_SETTINGS = ConsoleSessionSettings(
    provider="llama_cpp", model="test-model", streaming=False
)


def _persona_chat(
    store: ConsoleChatStore, *, ephemeral: bool = False
) -> ConsoleChatSession:
    session = store.create_session(
        title="Chat with Archivist",
        settings=_SETTINGS,
        assistant_kind="persona",
        assistant_id="local-persona-abc",
        assistant_name="Archivist",
        ephemeral=ephemeral,
    )
    store.seed_persona_roleplay(
        session.id, system_template=_TEMPLATE, global_default="Rowan"
    )
    assert session.settings.system_prompt == "Guide Rowan as Archivist."
    return session


async def _saved_chat(tmp_path):
    db, store, controller, _gateway = _controller(tmp_path)
    session = _persona_chat(store)
    result = await controller.submit_draft("hello", session_id=session.id)
    assert result.accepted is True, result
    return db, store, session


def _temporary_chat(tmp_path):
    db, store, _controller_, _gateway = _controller(tmp_path)
    session = _persona_chat(store, ephemeral=True)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="hi")
    return db, store, session


def _last_message(store: ConsoleChatStore, session: ConsoleChatSession):
    return store.get_message(store.active_path_message_ids(session.id)[-1])


def _temporary_fork(
    store: ConsoleChatStore, source: ConsoleChatSession
) -> ConsoleChatSession:
    snapshot = store.stage_fork_snapshot(
        store.issue_fork_fence(_last_message(store, source).id),
        title="Fork",
        fork_session_id=str(uuid4()),
        fork_conversation_id=None,
        destination_durable=False,
    )
    return store.register_fork_snapshot(snapshot)


def _saved_fork(db, store, source) -> ConsoleChatSession:
    _fork_and_commit(db, store, _last_message(store, source))
    (fork,) = [row for row in store.sessions() if row.fork_projection]
    return fork


def _rename_user(store, session, name: str) -> None:
    _session, persisted = store.set_session_user_display_name_override(
        session.id, name, global_default="Rowan"
    )
    assert persisted is True


async def _rename_user_from_settings(store, session, name: str) -> None:
    """Rename as the settings window does: plan now, write off-thread."""
    commit = store.commit_console_settings_live(
        _submission(store, session.id, submission_id=str(uuid4()), model="test-model")
    )
    _session, plan = store.prepare_session_user_display_name_override_for_commit(
        commit, name, global_default="Rowan"
    )
    result = await store.persist_roleplay_projection_plan_serialized(plan)
    assert result.persisted is True
    store.accept_roleplay_projection_persistence_result(result)


async def _reopen(db, conversation_id: str):
    """Open a saved chat in a new store, as after a restart."""
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    tree = ChatConversationService(db).get_conversation_tree(
        conversation_id, depth_cap=10_000, root_limit=10_000
    )
    session = await hydrate_console_session(
        app=SimpleNamespace(chachanotes_db=db),
        store=store,
        conversation_id=conversation_id,
        tree=tree,
        settings=apply_resume_settings_overrides(_SETTINGS, tree["conversation"]),
    )
    # The screen looks the persona's name up again on every reopen.
    if session.assistant_kind == "persona":
        session.assistant_name = "Archivist"
    return store, session


async def _assert_name_reaches_prompt_after_reopen(db, conversation_id: str) -> None:
    store, session = await _reopen(db, conversation_id)
    assert session.persona_system_template == _TEMPLATE

    _rename_user(store, session, "Sage")
    assert session.settings.system_prompt == "Guide Sage as Archivist."

    _store, reopened = await _reopen(db, conversation_id)
    assert reopened.settings.system_prompt == "Guide Sage as Archivist."
    assert reopened.persona_system_template == _TEMPLATE


@pytest.mark.asyncio
async def test_a_sent_persona_chat_keeps_its_template(tmp_path) -> None:
    db, _store, chat = await _saved_chat(tmp_path)

    await _assert_name_reaches_prompt_after_reopen(db, chat.persisted_conversation_id)


@pytest.mark.asyncio
async def test_a_name_changed_in_settings_keeps_the_template(tmp_path) -> None:
    db, _store, chat = await _saved_chat(tmp_path)
    store, session = await _reopen(db, chat.persisted_conversation_id)
    store.seed_persona_roleplay(
        session.id, system_template=_TEMPLATE, global_default="Rowan"
    )

    await _rename_user_from_settings(store, session, "Wren")

    _store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.settings.system_prompt == "Guide Wren as Archivist."
    assert reopened.persona_system_template == _TEMPLATE


@pytest.mark.asyncio
async def test_a_saved_fork_keeps_the_persona(tmp_path) -> None:
    db, store, chat = await _saved_chat(tmp_path)
    fork = _saved_fork(db, store, chat)

    assert fork.assistant_name == "Archivist"
    _rename_user(store, fork, "Wren")
    assert fork.settings.system_prompt == "Guide Wren as Archivist."
    await _assert_name_reaches_prompt_after_reopen(db, fork.persisted_conversation_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["saved", "temporary"])
async def test_a_temporary_fork_keeps_the_persona_and_saves_it(
    tmp_path, source
) -> None:
    db, store, chat = (
        await _saved_chat(tmp_path) if source == "saved" else _temporary_chat(tmp_path)
    )
    fork = _temporary_fork(store, chat)

    assert fork.assistant_name == "Archivist"
    _rename_user(store, fork, "Wren")
    assert fork.settings.system_prompt == "Guide Wren as Archivist."

    conversation_id = store.promote_ephemeral_session(fork.id)
    await _assert_name_reaches_prompt_after_reopen(db, conversation_id)


@pytest.mark.asyncio
async def test_a_saved_temporary_chat_keeps_the_template(tmp_path) -> None:
    db, store, chat = _temporary_chat(tmp_path)

    conversation_id = store.promote_ephemeral_session(chat.id)

    await _assert_name_reaches_prompt_after_reopen(db, conversation_id)


@pytest.mark.asyncio
async def test_a_prompt_typed_by_the_user_replaces_the_template(tmp_path) -> None:
    db, store, chat = await _saved_chat(tmp_path)

    _session, persisted = store.set_session_system_prompt(chat.id, "Be brief.")
    assert persisted is True

    for open_store, session in (
        (store, chat),
        await _reopen(db, chat.persisted_conversation_id),
    ):
        assert session.persona_system_template is None
        _rename_user(open_store, session, "Sage")
        assert session.settings.system_prompt == "Be brief."


@pytest.mark.asyncio
async def test_a_retry_finishes_a_typed_prompt_that_was_not_saved(
    tmp_path, monkeypatch
) -> None:
    db, store, chat = await _saved_chat(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_write_roleplay_context", lambda _write: False)
        _session, persisted = store.set_session_system_prompt(chat.id, "Be brief.")
        assert persisted is False

    _session, persisted = store.set_session_system_prompt(chat.id, "Be brief.")
    assert persisted is True

    _store, reopened = await _reopen(db, chat.persisted_conversation_id)
    assert reopened.persona_system_template is None
