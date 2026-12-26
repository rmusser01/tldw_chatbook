"""TASK-49400: a queued turn whose trace record fails must not lock its chat.

The turn is saved before its trace record is written. When that write failed,
the turn was marked failed only in memory: SQLite still listed it as the chat's
active dispatch, so every later send in the chat was refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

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
    store: Any, controller: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Send "first"; queue "second" behind it and fail only its trace record."""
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
        queued = await controller.queue_prompt(
            _SESSION,
            text="second",
            expected_revision=controller.prompt_queue_registry.snapshot(
                _SESSION
            ).revision,
        )
        assert queued.status is QueueMutationStatus.APPLIED

    monkeypatch.setattr(controller.prompt_history, "append", queue_once_accepted)
    await controller.run_prompt_chain("first", session_id=_SESSION)
    restore[0]()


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
    assert db.get_message_by_id(reply.persisted_message_id)["content"] == _FAILED_COPY

    third = await controller.run_prompt_chain("third", session_id=_SESSION)

    assert third.accepted is True, third.visible_copy
    assert third.terminal_status is ConsoleRunStatus.COMPLETED
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
async def test_a_failed_queued_turn_that_cannot_be_closed_offers_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The closing write can fail for the same reason the trace record did."""
    db, store, controller = _console(tmp_path, monkeypatch)
    repository = store.persistence.console_dispatch_repository
    settle = type(repository).settle_with_assistant
    refused: list[str] = []

    def refuse_the_failed_turn(owner: Any, settlement: Any) -> Any:
        if settlement.terminal_state == "failed" and not refused:
            refused.append(settlement.assistant_message_id)
            raise RuntimeError("database is locked")
        return settle(owner, settlement)

    monkeypatch.setattr(
        type(repository), "settle_with_assistant", refuse_the_failed_turn
    )

    await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)

    assert refused
    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
    card = store.dispatch_recovery_for_presentation(_SESSION)
    assert card is not None and card.assistant_message_id == refused[0]

    discarded = await controller.discard_dispatch_recovery(_SESSION)

    assert discarded.accepted is True, discarded.visible_copy
    assert _count(db, "console_dispatch_checkpoints") == 0
    third = await controller.run_prompt_chain("third", session_id=_SESSION)
    assert third.accepted is True, third.visible_copy


@pytest.mark.asyncio
async def test_a_failed_queued_first_send_keeps_the_chat_it_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session learns the saved chat's ID, so the next send stays in it."""
    db, store, controller = _console(tmp_path, monkeypatch)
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

    saved = db.get_connection().execute("SELECT id FROM conversations").fetchall()
    assert [row[0] for row in saved] == [store.sessions()[0].persisted_conversation_id]
    second = await controller.run_prompt_chain("second", session_id=_SESSION)
    assert second.accepted is True, second.visible_copy
    assert _count(db, "conversations") == 1
