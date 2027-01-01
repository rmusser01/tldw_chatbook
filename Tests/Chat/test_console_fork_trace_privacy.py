"""A fork keeps its source chat's own Capture and PII choices (TASK-64211).

ADR-337 decision 11: forks inherit future capture settings. The fork
configuration carried neither choice, so a fork of a Capture Off chat recorded
its traces as soon as the global default was On.

The controller, store, persistence and SQLite file are real; only the provider
gateway is a double.
"""

from __future__ import annotations

import sqlite3

import pytest

from Tests.Chat.test_console_fork_fresh_lineage import (
    _SESSION,
    _controller,
    _fork_and_commit,
    _last,
    _send,
)
from tldw_chatbook.Chat.console_capture_policy_repository import (
    CapturePolicyReadResult,
    CapturePolicyReadStatus,
    ConsoleCapturePolicyRepository,
)
from tldw_chatbook.Chat.console_chat_controller import CapturePolicyMutationStatus
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_project_instructions import (
    encode_project_context_json,
)
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

pytestmark = pytest.mark.bootstrap_profile


async def _choose(controller, session_id, *, capture=False, pii=True) -> None:
    """Set This conversation's choices as the Trace Privacy dialog does."""
    before = controller.capture_policy_snapshot(session_id)
    # The global defaults are the opposite, so an inherited choice is visible.
    assert (before.enabled, before.global_pii_redaction_enabled) == (True, False)
    result = await controller.replace_conversation_trace_privacy(
        session_id,
        capture_enabled=capture,
        pii_redaction_enabled=pii,
        expected_policy_revision=before.policy_revision,
    )
    assert result.status is CapturePolicyMutationStatus.APPLIED


def _effective(controller, session_id) -> tuple[bool, bool]:
    snapshot = controller.capture_policy_snapshot(session_id)
    return snapshot.effective_capture_enabled, snapshot.pii_redaction_enabled


def _unsent_chat(store, *, ephemeral=True):
    session = store.create_session(
        session_id="source",
        title="Source",
        settings=ConsoleSessionSettings(
            provider="llama_cpp", model="test-model", streaming=False
        ),
        ephemeral=ephemeral,
    )
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    boundary = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="a"
    )
    return session, boundary


def _stage(store, boundary, *, conversation_id=None):
    return store.stage_fork_snapshot(
        store.issue_fork_fence(boundary.id),
        title="Fork",
        fork_session_id="fork",
        fork_conversation_id=conversation_id,
    )


@pytest.mark.asyncio
async def test_a_saved_fork_keeps_capture_off_and_pii_redaction(tmp_path) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    await _send(controller, "question")
    await _choose(controller, _SESSION)
    assert _effective(controller, _SESSION) == (False, True)

    _fork_and_commit(db, store, _last(store, ConsoleMessageRole.ASSISTANT))

    fork = next(item for item in store.sessions() if item.id != _SESSION)
    # The live session has them before any read of the database ...
    assert (fork.capture_enabled_override, fork.pii_redaction_enabled_override) == (
        False,
        True,
    )
    # ... and the send policy, which reads the saved row first, agrees.
    assert _effective(controller, fork.id) == (False, True)
    assert _effective(controller, _SESSION) == (False, True)


@pytest.mark.asyncio
async def test_a_fork_saved_from_an_unsaved_chat_keeps_the_choices(tmp_path) -> None:
    _db, store, controller, _gateway = _controller(tmp_path)
    session, boundary = _unsent_chat(store, ephemeral=False)
    await _choose(controller, session.id)
    # Never sent, so the source has no conversation of its own to read from.
    assert session.persisted_conversation_id is None

    snapshot = _stage(store, boundary, conversation_id="fork-chat")
    assert snapshot.durable and snapshot.source_conversation_id is None
    store.persistence.fork_console_conversation_bundle(
        snapshot=snapshot,
        conversation_kwargs=ConsoleSessionController._fork_conversation_kwargs(
            snapshot
        ),
        policy_candidate=snapshot.configuration.library_policy,
        project_context_json=encode_project_context_json(
            snapshot.configuration.project_instruction_state
        ),
    )
    fork = store.register_fork_snapshot(snapshot)

    assert _effective(controller, fork.id) == (False, True)


@pytest.mark.asyncio
async def test_a_temporary_fork_keeps_the_choices_when_it_is_saved(tmp_path) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    source, boundary = _unsent_chat(store)
    await _choose(controller, source.id)

    fork = store.register_fork_snapshot(_stage(store, boundary))

    assert (fork.capture_enabled_override, fork.pii_redaction_enabled_override) == (
        False,
        True,
    )
    conversation_id = store.promote_ephemeral_session(fork.id)
    # Without the choice, saving would turn capture on (the global default).
    assert _effective(controller, fork.id) == (False, True)
    saved = ConsoleCapturePolicyRepository(db).read(conversation_id)
    assert saved.status is CapturePolicyReadStatus.FOUND
    assert (saved.policy.capture_enabled, saved.policy.pii_redaction_enabled) == (
        False,
        True,
    )


@pytest.mark.asyncio
async def test_a_fork_without_choices_follows_the_global_default(tmp_path) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    await _send(controller, "question")
    # A one-time Next send choice belongs to the source's next send only.
    store.set_session_next_trace_privacy(
        _SESSION,
        capture_enabled=False,
        pii_redaction_enabled=True,
        expected_policy_revision=store.capture_policy_state(_SESSION).policy_revision,
    )

    _fork_and_commit(db, store, _last(store, ConsoleMessageRole.ASSISTANT))

    fork = next(item for item in store.sessions() if item.id != _SESSION)
    assert _effective(controller, fork.id) == (True, False)
    saved = ConsoleCapturePolicyRepository(db).read(fork.persisted_conversation_id)
    assert saved.status is CapturePolicyReadStatus.ABSENT


@pytest.mark.asyncio
async def test_a_choice_changed_while_naming_the_fork_refuses_it(tmp_path) -> None:
    _db, store, controller, _gateway = _controller(tmp_path)
    source, boundary = _unsent_chat(store)
    fence = store.issue_fork_fence(boundary.id)

    await _choose(controller, source.id)

    assert store.validate_fork_fence(fence) is False


@pytest.mark.asyncio
async def test_a_chat_whose_choices_could_not_be_read_is_not_forked(
    tmp_path, monkeypatch
) -> None:
    """A failed read looks like "no choice"; the fork would keep that for good."""
    db, store, controller, _gateway = _controller(tmp_path)
    await _send(controller, "question")
    await _choose(controller, _SESSION)
    boundary = _last(store, ConsoleMessageRole.ASSISTANT)
    with monkeypatch.context() as broken:
        broken.setattr(
            store.capture_policy_repository,
            "read",
            lambda _conversation_id: CapturePolicyReadResult(
                CapturePolicyReadStatus.UNAVAILABLE_OR_CORRUPT, None
            ),
        )
        # What opening the saved chat does.
        store.hydrate_session_capture_policy(_SESSION)

        refused = store.fork_eligibility(boundary.id)
        assert refused.eligible is False
        assert "Open Trace Privacy" in refused.reason
        with pytest.raises(ValueError, match="Open Trace Privacy"):
            store.issue_fork_fence(boundary.id)

    assert [item.id for item in store.sessions()] == [_SESSION]
    with db.transaction() as cursor:
        count = cursor.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    assert count == 1

    store.hydrate_session_capture_policy(_SESSION)
    _fork_and_commit(db, store, boundary)
    fork = next(item for item in store.sessions() if item.id != _SESSION)
    assert _effective(controller, fork.id) == (False, True)


@pytest.mark.asyncio
async def test_a_fork_whose_choices_cannot_be_saved_is_not_created(
    tmp_path, monkeypatch
) -> None:
    db, store, controller, _gateway = _controller(tmp_path)
    await _send(controller, "question")
    await _choose(controller, _SESSION)

    def _full_disk(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(ConsoleCapturePolicyRepository, "_upsert", _full_disk)
    with pytest.raises(Exception, match="disk full"):
        _fork_and_commit(db, store, _last(store, ConsoleMessageRole.ASSISTANT))

    with db.transaction() as cursor:
        count = cursor.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    assert count == 1
