"""TASK-49400: a queued turn whose trace record fails must not lock its chat.

The turn is saved before its trace record is written. When that write failed,
the turn was marked failed only in memory: SQLite still listed it as the chat's
active dispatch, so every later send in the chat was refused.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from Tests.Chat.test_console_chat_start import _native_start_rig
from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _fail_trace_request_once,
    _force_capture_on,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus
from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain

pytestmark = pytest.mark.bootstrap_profile

_SESSION = "session-1"
_FAILED_COPY = "Accepted turn failed before provider dispatch."


def _console(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a Capture-On Console whose provider answers every send."""
    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)

    async def stream(**kwargs: Any) -> ConsoleSubmitResult:
        await kwargs["before_provider_dispatch"]()
        store.append_stream_chunk(kwargs["assistant_message_id"], "reply")
        store.mark_message_complete(kwargs["assistant_message_id"])
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=_SESSION
        )
        return ConsoleSubmitResult(
            True, True, terminal_status=ConsoleRunStatus.COMPLETED
        )

    async def submit_queued(prompt: Any, **kwargs: Any) -> ConsoleSubmitResult:
        return await controller.submit_draft(
            getattr(prompt, "text", prompt),
            session_id=kwargs["session_id"],
            origin=ConsoleSubmissionOrigin.QUEUED,
            queue_entry_id=kwargs["entry_id"],
            queue_authorization=kwargs["authorization"],
        )

    monkeypatch.setattr(controller, "_stream_assistant_response", stream)
    controller.prompt_queue_coordinator._submit_queued = submit_queued
    return db, store, controller


async def _send_then_fail_the_queued_follow_up(
    store: Any,
    controller: Any,
    monkeypatch: pytest.MonkeyPatch,
    queue: tuple[str, ...] = ("second",),
    leave_chat: bool = False,
) -> None:
    """Send "first"; queue ``queue`` behind it and fail its first trace record.

    ``leave_chat`` opens another chat while the first reply is being written.
    """
    append = controller.prompt_history.append
    restore: list[Any] = []

    async def queue_once_accepted(text: str) -> None:
        await append(text)
        if restore:
            return
        restore.append(
            _fail_trace_request_once(
                "missing_repository", store=store, monkeypatch=monkeypatch
            )
        )
        for follow_up in queue:
            queued = await controller.queue_prompt(
                _SESSION, text=follow_up, expected_revision=_queue_revision(controller)
            )
            assert queued.status is QueueMutationStatus.APPLIED
        if leave_chat:
            store.create_session()

    monkeypatch.setattr(controller.prompt_history, "append", queue_once_accepted)
    await controller.run_prompt_chain("first", session_id=_SESSION)
    restore[0]()


def _queue_revision(controller: Any) -> int:
    return controller.prompt_queue_registry.snapshot(_SESSION).revision


def _count(db: Any, table: str) -> int:
    return db.get_connection().execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _last_reply(store: Any) -> Any:
    return store.messages_for_session(_SESSION)[-1]


@pytest.mark.asyncio
async def test_a_failed_queued_turn_is_closed_and_the_next_send_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)

    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.FAILED
    assert _count(db, "console_dispatch_checkpoints") == 0
    reply = _last_reply(store)
    assert (reply.status, reply.content) == ("failed", _FAILED_COPY)
    saved = (
        db.get_connection()
        .execute(
            "SELECT content, assistant_generation_state FROM messages WHERE id = ?",
            (reply.persisted_message_id,),
        )
        .fetchone()
    )
    assert tuple(saved) == (_FAILED_COPY, "failed")
    # A background chat's failure notice names this reply, not the one before it.
    assert controller._ordinary_outcome_assistant_ids[_SESSION] == reply.id

    third = await controller.run_prompt_chain("third", session_id=_SESSION)

    assert third.accepted is True, third.visible_copy
    assert third.terminal_status is ConsoleRunStatus.COMPLETED
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
async def test_a_message_waiting_behind_the_failed_turn_is_sent_after_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, queue=("second", "third")
    )
    assert _count(db, "console_dispatch_checkpoints") == 0

    await controller.resume_prompt_queue(_SESSION)

    user, reply = store.messages_for_session(_SESSION)[-2:]
    assert (user.content, reply.content) == ("third", "reply")
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["closing_write", "showing_the_reply"])
async def test_a_failed_queued_turn_that_cannot_be_closed_offers_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """The closing write can fail for the same reason the trace record did."""
    db, store, controller = _console(tmp_path, monkeypatch)
    refused: list[bool] = []

    if fault == "closing_write":
        repository = type(store.persistence.console_dispatch_repository)
        settle = repository.settle_with_assistant

        def refuse_the_failed_turn(owner: Any, settlement: Any) -> Any:
            if settlement.terminal_state == "failed" and not refused:
                refused.append(True)
                raise RuntimeError("database is locked")
            return settle(owner, settlement)

        monkeypatch.setattr(repository, "settle_with_assistant", refuse_the_failed_turn)
    else:
        show = store._hydrate_durable_turn_owner_messages

        def refuse_the_second_turn(session_id: str, commit: Any, **kwargs: Any) -> Any:
            if store.get_message(commit.user_message_id).content == "second":
                refused.append(True)
                raise RuntimeError("Committed USER owner changed sessions.")
            return show(session_id, commit, **kwargs)

        monkeypatch.setattr(
            store, "_hydrate_durable_turn_owner_messages", refuse_the_second_turn
        )

    await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)

    assert refused
    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
    assert store.dispatch_recovery_for_presentation(_SESSION) is not None

    discarded = await controller.discard_dispatch_recovery(_SESSION)

    assert discarded.accepted is True, discarded.visible_copy
    assert _count(db, "console_dispatch_checkpoints") == 0
    third = await controller.run_prompt_chain("third", session_id=_SESSION)
    assert third.accepted is True, third.visible_copy


async def _fail_a_queued_first_send(
    store: Any, controller: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail the trace record of a queued message that is the chat's first."""
    restore = _fail_trace_request_once(
        "missing_repository", store=store, monkeypatch=monkeypatch
    )
    # The app opens a queue only behind an accepted send; open it by hand to
    # make the queued turn the chat's first.
    coordinator = controller.prompt_queue_coordinator
    begun = coordinator.registry.begin_chain(
        _SESSION, context_epoch=0, expected_revision=0
    )
    coordinator.registry.admit(
        _SESSION, text="first", expected_revision=begun.snapshot.revision
    )
    coordinator._chains[_SESSION] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=_SESSION
    )

    await coordinator._drain_waiting(_SESSION, ConsoleRunStatus.COMPLETED)
    restore()


@pytest.mark.asyncio
async def test_a_failed_queued_first_send_keeps_the_chat_it_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session learns the saved chat's ID, so the next send stays in it."""
    db, store, controller = _console(tmp_path, monkeypatch)

    await _fail_a_queued_first_send(store, controller, monkeypatch)

    saved = db.get_connection().execute("SELECT id FROM conversations").fetchall()
    assert [row[0] for row in saved] == [store.sessions()[0].persisted_conversation_id]
    second = await controller.run_prompt_chain("second", session_id=_SESSION)
    assert second.accepted is True, second.visible_copy
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("id_published", [True, False])
async def test_a_failed_first_send_still_ends_when_its_chat_id_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_published: bool
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    def fail_identity(session_id: str, commit: Any) -> None:
        if id_published:
            store.publish_committed_identity(session_id, commit.identity)
        raise RuntimeError("Durable Console Library policy is unavailable.")

    monkeypatch.setattr(store, "publish_durable_turn_identity", fail_identity)

    await _fail_a_queued_first_send(store, controller, monkeypatch)

    if not id_published:  # Then only its recovery card can close it.
        assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
        discarded = await controller.discard_dispatch_recovery(_SESSION)
        assert discarded.accepted is True, discarded.visible_copy
    else:
        assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.FAILED
    assert _count(db, "console_dispatch_checkpoints") == 0


@pytest.mark.asyncio
async def test_a_failed_agent_started_turn_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat an agent starts ends its failed turn on the same exit."""
    (
        controller,
        store,
        runs,
        _source,
        target,
        _chain,
        request,
    ) = await _native_start_rig(tmp_path)
    _force_capture_on(monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    try:
        await controller._chat_start.start(request)
        await asyncio.gather(*controller._chat_start.tasks())

        reply = store.messages_for_session(target.id)[-1]
        assert (reply.status, reply.content) == ("failed", _FAILED_COPY)
        assert _count(store.persistence.db, "console_dispatch_checkpoints") == 0
    finally:
        await controller.shutdown()
        runs.close()
