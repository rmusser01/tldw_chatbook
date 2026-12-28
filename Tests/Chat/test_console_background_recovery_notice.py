"""TASK-49402: a chat that is not open says when its response needs recovery.

A turn that cannot be closed after a failure leaves its chat blocked until the
user chooses Retry response or Discard. Only turns that completed or failed
raised a notice, so in a chat that was not open nothing announced it.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_automatic_library_preparation import (
    ConsoleChatStore as _AutomaticStore,
)
from Tests.Chat.test_console_automatic_library_preparation import (
    _PolicyCoordinator,
    _RagService,
    _StreamingFence,
)
from Tests.Chat.test_console_first_send_atomicity import _until, _WriteLockHolder
from Tests.Chat.test_console_queued_trace_failure import (
    _SESSION,
    _console,
    _send_then_fail_the_queued_follow_up,
)
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _fail_trace_request_once,
)
from tldw_chatbook.Chat import console_prompt_queue_coordinator as coordinator_module
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleDispatchRecoveryKind,
    ConsoleRunMarker,
    ConsoleRunState,
    ConsoleRunStatus,
    console_dispatch_recovery_held_elsewhere,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleDispatchSettlementError
from tldw_chatbook.Chat.console_library_policy import ConsoleAutoRetrieve
from tldw_chatbook.Chat.console_trace_errors import TraceCallPersistenceError
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.bootstrap_profile


class _Notices:
    """Record every notice a controller raises about a finished turn."""

    def __init__(self, controller: Any) -> None:
        self.outcomes: list[tuple[str, ConsoleRunStatus]] = []
        self.failures: list[str] = []
        self.sounds: list[tuple[str, str]] = []
        controller.notify_run_outcome = lambda sid, status: self.outcomes.append(
            (sid, status)
        )
        controller.notify_run_failure = self.failures.append
        controller.notify_audio_event = lambda kind, sid: self.sounds.append(
            (kind, sid)
        )

    def clear(self) -> None:
        for raised in (self.outcomes, self.failures, self.sounds):
            raised.clear()


def _refuse_the_closing_write(store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the write that would close the failed turn."""
    repository = type(store.persistence.console_dispatch_repository)
    settle = repository.settle_with_assistant

    def refuse(owner: Any, settlement: Any) -> Any:
        if settlement.terminal_state == "failed":
            raise RuntimeError("database is locked")
        return settle(owner, settlement)

    monkeypatch.setattr(repository, "settle_with_assistant", refuse)


def _refuse_to_settle_the_reply(
    store: Any,
    controller: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    leave_chat: bool,
    error: type[Exception] = ConsoleDispatchSettlementError,
) -> None:
    """End a sent turn on the exit an ordinary (not queued) message uses."""

    async def stream(**kwargs: Any) -> Any:
        await kwargs["before_provider_dispatch"]()
        if leave_chat:
            store.create_session()
        raise error()

    monkeypatch.setattr(controller, "_stream_assistant_response", stream)


@pytest.mark.asyncio
async def test_a_queued_turn_in_recovery_in_a_background_chat_raises_one_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    _refuse_the_closing_write(store, monkeypatch)

    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, leave_chat=True
    )

    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
    assert store.dispatch_recovery_for_presentation(_SESSION) is not None
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]
    assert notices.failures == []
    assert notices.sounds == [("run_failed", _SESSION)]
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.FINISHED_FAILED


@pytest.mark.asyncio
async def test_a_sent_turn_in_recovery_is_announced_once_until_its_chat_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    _refuse_to_settle_the_reply(store, controller, monkeypatch, leave_chat=True)

    await controller.run_prompt_chain("first", session_id=_SESSION)

    other = store.active_session_id
    assert other != _SESSION
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]
    reply_id = store.dispatch_recovery_for_session(_SESSION).assistant_message_id

    # A second exit of the same turn, and its queue chain ending on the error.
    controller._restore_dispatch_recovery_after_settlement_failure(_SESSION, reply_id)
    controller._publish_queue_chain_terminal(
        _SESSION, ConsoleRunStatus.FAILED, "turn:first"
    )
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]
    assert notices.sounds == [("run_failed", _SESSION)]

    # Opened, retried and left again: a retry that also fails is news.
    controller.switch_session(_SESSION)
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.NONE
    controller.switch_session(other)
    notices.clear()
    controller._restore_dispatch_recovery_after_settlement_failure(_SESSION, reply_id)
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]


@pytest.mark.asyncio
async def test_a_retry_that_ends_with_delivery_unknown_is_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This exit blocks the chat itself, without the shared recovery helper."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    _refuse_to_settle_the_reply(
        store, controller, monkeypatch, leave_chat=True, error=TraceCallPersistenceError
    )
    sent = await controller.run_prompt_chain("first", session_id=_SESSION)
    other = store.active_session_id
    controller.switch_session(_SESSION)
    controller.switch_session(other)
    notices.clear()
    # A trace pause leaves the owner out of recovery until this exit marks it.
    # Written here directly: that pause needs a gateway with a trace verifier.
    owner = store.dispatch_recovery_for_session(_SESSION)
    store._dispatch_recoveries_by_session[_SESSION] = owner.with_runtime_truth(
        runtime_active=True, recovery_needed=False
    )

    retried = await controller.resume_durable_postcommit(sent.preparation_id)

    assert retried.visible_copy.startswith("Delivery status is unknown.")
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]


@pytest.mark.asyncio
async def test_a_cancelled_send_that_cannot_be_closed_is_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This exit blocks the chat itself, without the shared recovery helper."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    _refuse_the_closing_write(store, monkeypatch)

    with _WriteLockHolder(tmp_path / "controller.sqlite"):
        send = asyncio.create_task(
            controller.submit_draft("first", session_id=_SESSION)
        )
        assert await _until(lambda: bool(store._durable_commit_in_flight))
        store.create_session()
        send.cancel()
        await asyncio.sleep(0.05)
    result = await asyncio.wait_for(asyncio.shield(send), timeout=15)

    assert result.visible_copy == "Accepted turn is retained for recovery."
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [True, False])
async def test_an_open_chat_in_recovery_raises_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queued: bool
) -> None:
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    if queued:
        _refuse_the_closing_write(store, monkeypatch)
        await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)
    else:
        _refuse_to_settle_the_reply(store, controller, monkeypatch, leave_chat=False)
        await controller.run_prompt_chain("first", session_id=_SESSION)

    assert store.active_session_id == _SESSION
    assert store.dispatch_recovery_for_presentation(_SESSION) is not None
    assert (notices.outcomes, notices.failures, notices.sounds) == ([], [], [])
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.NONE


@pytest.mark.asyncio
async def test_a_failed_turn_in_a_background_chat_still_raises_one_failure_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)

    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, leave_chat=True
    )

    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.FAILED
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.FAILED)]
    assert notices.sounds == [("run_failed", _SESSION)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "silent",
    ["refused_send", "paused_trace", "setup_probe", "held_elsewhere", "no_buttons"],
)
async def test_a_blocked_background_chat_with_nothing_to_choose_raises_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: str
) -> None:
    """Neither a refused send nor a paused one has a response to recover.

    A setup probe's chat is hidden, so nobody could act on its recovery. A
    reply another window is still writing has both of its actions disabled, and
    an unconfirmed reply's card says to send a new message instead.
    """
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    if silent == "setup_probe":
        monkeypatch.setattr(
            coordinator_module, "_setup_probe_in_flight", lambda session_id: True
        )
        _refuse_to_settle_the_reply(store, controller, monkeypatch, leave_chat=True)
        await controller.run_prompt_chain("first", session_id=_SESSION)
        assert store.dispatch_recovery_for_presentation(_SESSION) is not None
    elif silent == "paused_trace":
        pause = controller._handle_durable_trace_provenance_failure

        def leave_then_pause(*args: Any, **kwargs: Any) -> Any:
            store.create_session()
            return pause(*args, **kwargs)

        monkeypatch.setattr(
            controller, "_handle_durable_trace_provenance_failure", leave_then_pause
        )
        _fail_trace_request_once(
            "missing_repository", store=store, monkeypatch=monkeypatch
        )
        await controller.run_prompt_chain("first", session_id=_SESSION)
    else:
        if silent in ("held_elsewhere", "no_buttons"):
            _refuse_to_settle_the_reply(
                store, controller, monkeypatch, leave_chat=False
            )
            await controller.run_prompt_chain("first", session_id=_SESSION)
            owner = store.dispatch_recovery_for_session(_SESSION)
            owner = (
                console_dispatch_recovery_held_elsewhere(owner)
                if silent == "held_elsewhere"
                else replace(
                    owner, kind=ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED, actions=()
                )
            )
            assert owner.recovery_needed
            assert owner.held_elsewhere is (silent == "held_elsewhere")
            store._dispatch_recoveries_by_session[_SESSION] = owner
        store.create_session()
        controller._set_run_state(
            ConsoleRunState.blocked("Choose a provider first."), session_id=_SESSION
        )

    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
    assert (notices.outcomes, notices.sounds) == ([], [])
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.NONE


@pytest.mark.asyncio
@pytest.mark.parametrize("search_fails", [False, True])
async def test_a_retry_left_while_it_searches_is_announced_only_if_its_reply_fails(
    tmp_path: Path, search_fails: bool
) -> None:
    """The search hands the blocked state back, though the Retry goes on.

    A failed search refuses the Retry, which raises its own warning instead.
    """
    db = CharactersRAGDB(tmp_path / "retry.sqlite", "task49402")
    store = _AutomaticStore(persistence=ChatPersistenceService(db))
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.AUTOMATIC)
    store.create_session(session_id=_SESSION)
    service = _RagService()
    gateway = _StreamingFence()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
    bind_app(controller, SimpleNamespace(library_rag_search_service=service))
    notices = _Notices(controller)
    raised_before_the_request: list[int] = []

    async def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raised_before_the_request.append(len(notices.outcomes) + len(notices.sounds))
        raise ConsoleDispatchSettlementError("settlement failed")
        yield

    gateway.stream_chat = refuse
    search = service.search

    async def leave_then_search(*args: Any, **kwargs: Any) -> Any:
        if service.calls:
            controller.new_session()
            service.error = RuntimeError("search failed") if search_fails else None
        return await search(*args, **kwargs)

    service.search = leave_then_search
    await controller.submit_draft("tell me", session_id=_SESSION)
    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED

    retried = await controller.retry_dispatch_recovery(_SESSION)

    assert len(service.calls) == 2
    assert store.active_session_id != _SESSION
    if search_fails:
        assert retried.visible_copy.endswith("the retry was not sent.")
        assert raised_before_the_request == [0]
        assert (notices.outcomes, notices.sounds) == ([], [])
        return
    assert raised_before_the_request == [0, 0]
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.BLOCKED)]
    assert notices.sounds == [("run_failed", _SESSION)]


@pytest.mark.asyncio
@pytest.mark.parametrize("closes", [True, False])
async def test_an_empty_reply_in_a_background_chat_raises_one_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, closes: bool
) -> None:
    """It is announced once its reply is saved, or once that is refused.

    Sent outside a queue chain, as Regenerate and a card's Retry are: a chain
    holds the "failed" notice back until it ends.
    """
    db = CharactersRAGDB(tmp_path / "empty.sqlite", "task49402")
    store = _AutomaticStore(persistence=ChatPersistenceService(db))
    store.library_policy_coordinator = _PolicyCoordinator(ConsoleAutoRetrieve.NEVER)
    store.create_session(session_id=_SESSION)
    gateway = _StreamingFence()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=gateway,
        provider="llama_cpp",
        model="test-model",
        agent_runtime_enabled=False,
    )
    notices = _Notices(controller)

    async def leave_then_answer_nothing(*_args: Any, **kwargs: Any) -> Any:
        controller.new_session()
        return
        yield

    gateway.stream_chat = leave_then_answer_nothing
    if not closes:
        _refuse_the_closing_write(store, monkeypatch)

    await controller.submit_draft("tell me", session_id=_SESSION)

    status = ConsoleRunStatus.FAILED if closes else ConsoleRunStatus.BLOCKED
    state = controller.run_state_for(_SESSION)
    assert state.status is status
    # The empty reply ended the turn, not an error raised by the stand-in stream.
    assert not closes or state.visible_copy == "Provider stream ended without content."
    assert notices.outcomes == [(_SESSION, status)]
    assert notices.sounds == [("run_failed", _SESSION)]


@pytest.mark.asyncio
async def test_a_compaction_left_in_a_chat_in_recovery_raises_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compaction hands the blocked state back when it ends."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    _refuse_to_settle_the_reply(store, controller, monkeypatch, leave_chat=False)
    await controller.run_prompt_chain("first", session_id=_SESSION)
    blocked = controller.run_state_for(_SESSION)
    notices = _Notices(controller)

    async def leave_then_find_no_hooks(*_args: Any, **_kwargs: Any) -> None:
        assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.VALIDATING
        controller.new_session()

    controller._hooks_v2_runtime = SimpleNamespace(
        prepare_hooks_v2=leave_then_find_no_hooks
    )
    await controller._hooks_for_compaction(
        _SESSION, None, reason="manual", current=lambda: True, configuration=object()
    )

    assert controller.run_state_for(_SESSION) is blocked
    assert (notices.outcomes, notices.sounds) == ([], [])
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.NONE


@pytest.mark.asyncio
@pytest.mark.parametrize("completes", [True, False])
async def test_a_discard_left_while_it_finishes_the_send_raises_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completes: bool
) -> None:
    """Discard restores the owner before it settles it, or is refused."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    publish = store.publish_durable_turn_identity
    attempts: list[bool] = []

    def fail_then_leave(*args: Any, **kwargs: Any) -> Any:
        attempts.append(True)
        if len(attempts) == 2:
            controller.new_session()
        if len(attempts) == 1 or not completes:
            raise RuntimeError("injected publication failure")
        return publish(*args, **kwargs)

    monkeypatch.setattr(store, "publish_durable_turn_identity", fail_then_leave)
    await controller.submit_draft("first", session_id=_SESSION)
    assert store.dispatch_recovery_for_presentation(_SESSION) is not None
    notices = _Notices(controller)

    discarded = await controller.discard_dispatch_recovery(_SESSION)

    assert (discarded.accepted, len(attempts)) == (completes, 2)
    assert store.active_session_id != _SESSION
    assert (notices.outcomes, notices.sounds) == ([], [])
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.NONE


@pytest.mark.asyncio
async def test_an_earlier_failure_does_not_hide_a_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failed turn left the same marker, and its chat was not opened since."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)
    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, leave_chat=True
    )
    assert notices.outcomes == [(_SESSION, ConsoleRunStatus.FAILED)]
    assert controller.run_marker_for(_SESSION) is ConsoleRunMarker.FINISHED_FAILED

    _refuse_to_settle_the_reply(store, controller, monkeypatch, leave_chat=False)
    await controller.run_prompt_chain("third", session_id=_SESSION)

    assert notices.outcomes[1:] == [(_SESSION, ConsoleRunStatus.BLOCKED)]


@pytest.mark.asyncio
async def test_a_notice_that_fails_does_not_stop_the_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queued turn's owner is handed to its queue after the notice."""
    _db, store, controller = _console(tmp_path, monkeypatch)
    notices = _Notices(controller)

    def fail(*_args: Any) -> None:
        raise RuntimeError("no screen")

    controller.notify_run_outcome = fail
    _refuse_the_closing_write(store, monkeypatch)
    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, leave_chat=True
    )

    assert controller.prompt_queue_coordinator.controls_generation(_SESSION)
    assert _SESSION in controller.prompt_queue_coordinator._dispatch_recoveries
    assert notices.sounds == [("run_failed", _SESSION)]
