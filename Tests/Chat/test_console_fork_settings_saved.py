"""TASK-61057: settings changed in a forked chat are saved with the fork.

A fork is registered by ``register_fork_snapshot``, not ``create_session``. It
used to skip the store's settings bookkeeping, so every later settings save in
the fork was dropped as stale without a warning.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from Tests.Chat.test_console_fork_fresh_lineage import (
    _SESSION,
    _controller,
    _fork_and_commit,
    _last,
    _send,
)
from Tests.Chat.test_console_settings_apply_store import _submission
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatSession,
    ConsoleChatStore,
    ConsoleSettingsComponent,
)
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextCompactionMode,
)

pytestmark = pytest.mark.bootstrap_profile

_BOTH = frozenset(
    {
        ConsoleSettingsComponent.GENERATION_SETTINGS,
        ConsoleSettingsComponent.CONTEXT_POLICY,
    }
)


def _fork_session(store: ConsoleChatStore) -> ConsoleChatSession:
    (fork,) = [row for row in store.sessions() if row.fork_projection]
    return fork


async def _apply(
    store: ConsoleChatStore,
    session_id: str,
    model: str,
    compaction: ContextCompactionMode,
):
    commit = store.commit_console_settings_live(
        _submission(
            store,
            session_id,
            submission_id=str(uuid4()),
            model=model,
            compaction=compaction,
        )
    )
    return await store.persist_console_settings_commit_serialized(commit)


def _saved(store: ConsoleChatStore, conversation_id: str):
    generation = store.persistence.get_conversation_generation_settings(conversation_id)
    policy = store.persistence.get_conversation_context_policy(conversation_id)
    return generation.snapshot.model, policy.overrides.compaction_mode


async def _chat(tmp_path, *, with_policy: bool = False) -> tuple:
    db, store, controller, _gateway = _controller(tmp_path)
    if with_policy:
        store.set_session_context_policy_overrides(
            _SESSION,
            ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.ASK),
        )
    await _send(controller, "hello")
    return db, store, _last(store, ConsoleMessageRole.ASSISTANT)


def _temporary_fork(store: ConsoleChatStore, boundary) -> ConsoleChatSession:
    snapshot = store.stage_fork_snapshot(
        store.issue_fork_fence(boundary.id),
        title="Fork",
        fork_session_id=str(uuid4()),
        fork_conversation_id=None,
        destination_durable=False,
    )
    return store.register_fork_snapshot(snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_policy", [False, True])
async def test_settings_changed_in_a_saved_fork_are_saved(
    tmp_path, with_policy
) -> None:
    db, store, boundary = await _chat(tmp_path, with_policy=with_policy)
    _fork_and_commit(db, store, boundary)
    fork = _fork_session(store)

    for model, compaction in (
        ("model-a", ContextCompactionMode.AUTOMATIC),
        ("model-b", ContextCompactionMode.OFF),
    ):
        outcome = await _apply(store, fork.id, model, compaction)

        assert outcome.written_components == _BOTH
        assert _saved(store, fork.persisted_conversation_id) == (model, compaction)


@pytest.mark.asyncio
async def test_compaction_changed_in_a_fork_of_a_chat_with_a_policy_is_saved(
    tmp_path,
) -> None:
    db, store, boundary = await _chat(tmp_path, with_policy=True)
    _fork_and_commit(db, store, boundary)
    fork = _fork_session(store)

    _session, persisted = store.set_session_context_policy_overrides(
        fork.id,
        ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.OFF),
    )

    assert persisted is True
    assert _saved(store, fork.persisted_conversation_id)[1] is ContextCompactionMode.OFF


@pytest.mark.asyncio
@pytest.mark.parametrize("with_policy", [False, True])
async def test_settings_changed_after_saving_a_temporary_fork_are_saved(
    tmp_path, with_policy
) -> None:
    _db, store, boundary = await _chat(tmp_path, with_policy=with_policy)
    fork = _temporary_fork(store, boundary)
    conversation_id = store.promote_ephemeral_session(fork.id)

    outcome = await _apply(store, fork.id, "model-a", ContextCompactionMode.OFF)

    assert outcome.written_components == _BOTH
    assert _saved(store, conversation_id) == ("model-a", ContextCompactionMode.OFF)


def test_context_settings_of_a_saved_temporary_chat_stay_editable(tmp_path) -> None:
    _db, store, _controller_, _gateway = _controller(tmp_path)
    chat = store.create_session(
        settings=store.session_settings(_SESSION), ephemeral=True
    )
    store.set_session_context_policy_overrides(
        chat.id,
        ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.ASK),
    )
    store.append_message(chat.id, role=ConsoleMessageRole.USER, content="hello")
    conversation_id = store.promote_ephemeral_session(chat.id)

    assert chat.settings_persistence_failures == {}
    _session, persisted = store.set_session_context_policy_overrides(
        chat.id,
        ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.OFF),
    )

    assert persisted is True
    policy = store.persistence.get_conversation_context_policy(conversation_id)
    assert policy.overrides.compaction_mode is ContextCompactionMode.OFF


@pytest.mark.asyncio
async def test_a_fork_has_a_voice_origin(tmp_path) -> None:
    _db, store, boundary = await _chat(tmp_path)
    fork = _temporary_fork(store, boundary)

    origin, _leaf, _saved_leaf = store.snapshot_voice_promotion_origin(fork.id)

    assert origin.session_id == fork.id


@pytest.mark.asyncio
async def test_a_closed_fork_refuses_settings_from_before_it_was_opened_again(
    tmp_path,
) -> None:
    _db, store, boundary = await _chat(tmp_path)
    snapshot = store.stage_fork_snapshot(
        store.issue_fork_fence(boundary.id),
        title="Fork",
        fork_session_id=str(uuid4()),
        fork_conversation_id=None,
        destination_durable=False,
    )
    fork = store.register_fork_snapshot(snapshot)
    before = _submission(store, fork.id, submission_id="before", model="model-a")
    store.close_session(fork.id)
    store.register_fork_snapshot(snapshot)

    with pytest.raises(ValueError, match="nothing applied"):
        store.commit_console_settings_live(before)
