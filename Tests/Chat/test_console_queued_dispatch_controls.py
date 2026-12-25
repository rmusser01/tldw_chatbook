"""Stop all, Pause, Retry and Send against a queue with named entries."""

import asyncio

# ruff: noqa: F811 - fixtures are imported by name
import sqlite3
from threading import Event
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_fleet_wake import _settle
from Tests.Chat.test_console_queued_agent_entry import _finish, rig  # noqa: F401
from Tests.Chat.test_console_queued_dispatch import (  # noqa: F401
    _contents,
    _idle,
    _queue,
    _resume,
    _snapshot,
    agent,
    main,
)
from tldw_chatbook.Agents import agent_service
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
from tldw_chatbook.Chat import console_queued_dispatch as dispatch
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleDispatchCheckpointState,
)
from tldw_chatbook.Chat.console_prompt_queue import (
    PromptQueueMode,
    PromptQueuePauseReason,
)
from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]


def _queue_state(rig):
    snapshot = _snapshot(rig)
    return snapshot.mode, snapshot.pause_reason, snapshot.waiting_count


def _press_stop_all(rig, monkeypatch):
    """The Agent panel's own handler, on the real controller and bridge."""
    panel = object.__new__(ConsoleAgentController)
    conversation_id = rig.controller._agent_conversation_id(rig.session.id)
    monkeypatch.setattr(
        ConsoleAgentController, "_console_chat_controller", rig.controller
    )
    monkeypatch.setattr(
        ConsoleAgentController, "_ensure_console_agent_bridge",
        lambda self: rig.bridge, raising=False,
    )
    monkeypatch.setattr(
        ConsoleAgentController, "_current_console_rail_conversation_id",
        lambda self: conversation_id, raising=False,
    )
    return panel._cancel_all_console_agents()


async def test_stop_all_starts_no_replacement_agent(rig, monkeypatch):
    real = agent_service._setting
    monkeypatch.setattr(
        agent_service, "_setting",
        lambda key, default: (
            2 if key == "max_live_subagents" else real(key, default)
        ),
    )
    rig.gateway.child_gate = Event()
    _queue(rig, "@one", "@two", "@three")
    await _resume(rig)
    await _idle(rig)
    assert _contents(rig)[1:] == ["one", "two"]
    assert _press_stop_all(rig, monkeypatch) == 2
    rig.gateway.child_gate.set()
    await _finish()
    await _idle(rig)
    assert _contents(rig)[1:] == ["one", "two"]
    assert _queue_state(rig) == (
        PromptQueueMode.PAUSED, PromptQueuePauseReason.MANUAL, 1,
    )


async def test_stop_all_during_a_launch_starts_nothing_after_it(
    rig, agent, monkeypatch
):
    agent.gate = asyncio.Event()
    _queue(rig, "@one", "@two")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    _press_stop_all(rig, monkeypatch)
    agent.gate.set()
    await pressed
    assert agent.calls == ["one"]
    assert _queue_state(rig) == (
        PromptQueueMode.PAUSED, PromptQueuePauseReason.MANUAL, 1,
    )


async def test_pause_during_the_last_launch_ends_the_queue(rig, agent):
    agent.gate = asyncio.Event()
    _queue(rig, "@only task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    assert rig.controller.pause_prompt_queue_after_turn(
        rig.session.id, expected_revision=_snapshot(rig).revision
    ).applied
    agent.gate.set()
    await pressed
    assert _queue_state(rig) == (PromptQueueMode.DRAINING, None, 0)
    assert not rig.controller.prompt_queue_coordinator.controls_generation(
        rig.session.id
    )


async def test_pause_while_a_retry_checks_the_stop_is_kept(rig, agent, monkeypatch):
    queue, session_id = rig.controller.prompt_queue_coordinator, rig.session.id
    agent.outcomes = ["fleet"] * 2
    _queue(rig, "@only task")
    await _resume(rig)

    async def pressed_meanwhile():
        if _snapshot(rig).mode is PromptQueueMode.DRAINING:
            assert rig.controller.pause_prompt_queue_after_turn(
                session_id, expected_revision=_snapshot(rig).revision
            ).applied
        return False

    monkeypatch.setattr(queue, "_emergency_stop_holds", pressed_meanwhile)
    agent.fleet.set_max_live(3)
    await _idle(rig)
    assert agent.calls == ["only task"] * 2
    assert _queue_state(rig) == (
        PromptQueueMode.PAUSED, PromptQueuePauseReason.MANUAL, 1,
    )


def _completed():
    return ConsoleSubmitResult(
        True, True, "", terminal_status=ConsoleRunStatus.COMPLETED
    )


async def test_retried_main_turn_keeps_its_slot_and_notice_before_an_agent(
    rig, agent
):
    queue, ended = rig.controller.prompt_queue_coordinator, []
    queue.on_chain_terminal = lambda _session, status, _outcome: ended.append(status)
    _queue(rig, "@named task")

    async def retry(_authorization):
        return _completed()

    assert (await queue.recover_and_drain(rig.session.id, retry)).applied
    assert agent.calls == ["named task"]
    assert _snapshot(rig).total_count == 0
    assert len(ended) == 1


async def test_retry_waits_for_a_main_slot_even_before_an_agent(
    rig, agent, monkeypatch
):
    monkeypatch.setattr(type(rig.controller), "max_parallel_runs", 1)
    other = rig.store.create_session(title="Other", ephemeral=True)
    rig.controller._set_run_state(
        ConsoleRunState(status=ConsoleRunStatus.STREAMING, visible_copy=""),
        session_id=other.id,
    )
    _queue(rig, "@named task")
    ran = []

    async def retry(_authorization):
        ran.append(1)
        return _completed()

    result = await rig.controller.prompt_queue_coordinator.recover_and_drain(
        rig.session.id, retry
    )
    assert not result.applied and ran == [] and agent.calls == []


def _unwritten_row(rig, monkeypatch):
    real = dispatch.project_queued_delegation

    def fail(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(dispatch, "project_queued_delegation", fail)
    return lambda: monkeypatch.setattr(dispatch, "project_queued_delegation", real)


async def test_send_during_a_review_leaves_the_row_repairable(
    rig, agent, monkeypatch
):
    repair = _unwritten_row(rig, monkeypatch)
    _queue(rig, "@only task")
    await _resume(rig)
    repair()
    for send in (rig.controller.run_prompt_chain, rig.controller.submit_draft):
        refused = await send("hello", session_id=rig.session.id)
        assert not refused.accepted and refused.visible_copy
    before = _contents(rig)
    assert "hello" not in before
    await _resume(rig)
    assert _contents(rig) == [*before, "only task"]
    assert not rig.controller.prompt_queue_coordinator.controls_generation(
        rig.session.id
    )


async def test_send_during_a_review_does_not_strand_the_next_turn(
    rig, agent, monkeypatch
):
    queue, session_id = rig.controller.prompt_queue_coordinator, rig.session.id
    repair = _unwritten_row(rig, monkeypatch)
    _queue(rig, "@only task")
    await _resume(rig)
    repair()
    await rig.controller.run_prompt_chain("hello", session_id=session_id)
    rig.controller.clear_queued_prompts(
        session_id, expected_revision=_snapshot(rig).revision
    )

    async def turn():
        queue.turn_accepted(
            session_id, origin=ConsoleSubmissionOrigin.MANUAL,
            context_epoch=rig.store.conversation_context_epoch(session_id),
        )
        return _completed()

    await queue.run_prompt_chain(session_id, turn)
    assert not queue.controls_generation(session_id)


# --- waits that listened to the wrong place ---------------------------------


async def test_main_wait_hears_a_workflow_return_its_slot(
    rig, agent, main, monkeypatch
):
    """A workflow frees its slot without any other activity in the Console."""
    controller = rig.controller
    free = []
    monkeypatch.setattr(
        controller.prompt_queue_coordinator, "_can_reacquire_slot",
        lambda _session_id: bool(free),
    )
    _queue(rig, "@first task", "ask Main")
    await _resume(rig)
    assert main.prompts == []
    controller._fleet_wake.capture_loop_if_running()  # As the mounted app does.
    token = object()
    controller._fleet_wake._automatic_primary_claims["workflow"] = token
    free.append(1)
    await asyncio.to_thread(
        controller._fleet_wake.release_automatic_primary, "workflow", token
    )
    await _idle(rig)
    assert main.prompts == ["ask Main"]


async def test_fleet_wait_follows_a_replaced_fleet(rig, agent):
    fleets = rig.bridge._fleet_coordinators
    key = rig.controller._agent_conversation_id(rig.session.id)
    old = fleets[key]
    agent.outcomes = ["fleet"] * 3
    _queue(rig, "@first task")
    await _resume(rig)
    new = fleets[key] = FleetCoordinator(1, clock=lambda: 0.0)
    old.set_max_live(2)
    await _idle(rig)
    assert old._availability_observers == set()
    assert len(new._availability_observers) == 0  # Accepted on the recheck.
    assert _contents(rig)[1:] == ["first task"]


# --- notices, chat switches and closes around a queue ------------------------


def _set_status(rig, status, session_id=None):
    rig.controller._set_run_state(
        ConsoleRunState(status=status, visible_copy=""),
        session_id=session_id or rig.session.id,
    )


def _only_slot_taken(rig, monkeypatch):
    """Another chat holds Main's one slot; the call returned gives it back."""
    monkeypatch.setattr(type(rig.controller), "max_parallel_runs", 1)
    other = rig.store.create_session(title="Other", ephemeral=True)
    rig.controller.switch_session(rig.session.id)
    _set_status(rig, ConsoleRunStatus.STREAMING, other.id)
    return other, lambda: _set_status(rig, ConsoleRunStatus.COMPLETED, other.id)


async def test_a_notice_during_a_review_does_not_lose_the_row(
    rig, agent, monkeypatch
):
    repair = _unwritten_row(rig, monkeypatch)
    _queue(rig, "@only task")
    await _resume(rig)
    repair()
    rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.SYSTEM, content="Set up a provider."
    )
    await _resume(rig)
    assert _contents(rig)[-2:] == ["Set up a provider.", "only task"]
    assert not rig.controller.prompt_queue_coordinator.controls_generation(
        rig.session.id
    )


async def test_a_refused_send_while_an_agent_starts_does_not_lose_the_row(rig, agent):
    agent.gate = asyncio.Event()
    _queue(rig, "@only task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    refused = await rig.controller.submit_draft("hello", session_id=rig.session.id)
    assert not refused.accepted
    agent.gate.set()
    await pressed
    assert _contents(rig)[-1] == "only task"
    assert _queue_state(rig) == (PromptQueueMode.DRAINING, None, 0)


async def test_a_paused_main_prompt_is_sent_after_switching_chats(rig):
    other = rig.store.create_session(title="Other", ephemeral=True)
    rig.controller.switch_session(rig.session.id)
    _set_status(rig, ConsoleRunStatus.COMPLETED)
    _queue(rig, "ask Main")
    rig.controller.switch_session(other.id)
    await _resume(rig)
    assert len(rig.gateway.main_requests) == 1


async def test_a_waiting_main_prompt_is_sent_after_switching_chats(
    rig, agent, monkeypatch
):
    other, release = _only_slot_taken(rig, monkeypatch)
    _set_status(rig, ConsoleRunStatus.COMPLETED)
    _queue(rig, "@first task", "ask Main")
    await _resume(rig)
    assert _snapshot(rig).entries[0].wait_reason == "primary"
    rig.controller.switch_session(other.id)
    release()
    await _idle(rig)
    assert len(rig.gateway.main_requests) == 1


async def test_restoring_a_chat_while_main_waits_does_not_recurse(
    rig, agent, main, monkeypatch
):
    _only_slot_taken(rig, monkeypatch)
    _queue(rig, "@first task", "ask Main")
    await _resume(rig)
    assert _snapshot(rig).entries[0].wait_reason == "primary"
    restored = rig.store.create_session(title="Restored", ephemeral=True)
    rig.store._dispatch_recovery_queue_hydration_pending.add(restored.id)
    recovery = SimpleNamespace(
        checkpoint=SimpleNamespace(
            origin="queued", queue_entry_id="entry", preparation_id="preparation",
            state=next(iter(ConsoleDispatchCheckpointState)),
        ),
        error_code=None,
    )
    real = rig.store.dispatch_recovery_for_session
    monkeypatch.setattr(
        rig.store, "dispatch_recovery_for_session",
        lambda session_id: recovery if session_id == restored.id else real(session_id),
    )
    assert rig.controller.activity_for(restored.id) is not None
    await _idle(rig)
    assert main.prompts == []


@pytest.mark.parametrize("ending", ["accepted", "review"])
async def test_a_queue_of_agents_still_retries_a_held_back_wake(
    rig, agent, monkeypatch, ending
):
    queue, retries = rig.controller.prompt_queue_coordinator, []
    monkeypatch.setattr(
        rig.controller._fleet_wake, "retry_soon",
        lambda: retries.append(queue.controls_generation(rig.session.id)),
    )
    repair = _unwritten_row(rig, monkeypatch) if ending == "review" else None
    _queue(rig, "@only task")
    await _resume(rig)
    if repair:
        repair()
        await _resume(rig)
    assert retries and retries[-1] is False


async def test_a_failed_resume_of_a_review_announces_nothing(rig, agent, monkeypatch):
    ended = []
    rig.controller.prompt_queue_coordinator.on_chain_terminal = (
        lambda *args: ended.append(args)
    )
    _set_status(rig, ConsoleRunStatus.COMPLETED)
    _unwritten_row(rig, monkeypatch)
    _queue(rig, "@only task")
    for _press in range(3):
        await _resume(rig)
    assert ended == []


async def test_closing_a_chat_during_the_stop_check_ends_its_queue(
    rig, main, monkeypatch
):
    queue = rig.controller.prompt_queue_coordinator
    other, release = _only_slot_taken(rig, monkeypatch)
    release()
    _queue(rig, "ask Main")

    async def closed_meanwhile():
        queue.mark_closing(rig.session.id)
        _set_status(rig, ConsoleRunStatus.STREAMING, other.id)
        return False

    monkeypatch.setattr(queue, "_emergency_stop_holds", closed_meanwhile)
    await _resume(rig)
    assert main.prompts == []


async def test_a_refused_send_does_not_strand_a_waiting_queue(rig, agent):
    agent.outcomes = ["fleet"] * 2
    _queue(rig, "@only task")
    await _resume(rig)
    refused = await rig.controller.run_prompt_chain("hello", session_id=rig.session.id)
    assert not refused.accepted
    agent.fleet.set_max_live(5)
    await _idle(rig)
    assert agent.calls == ["only task"] * 3
    assert _contents(rig)[-1] == "only task"


async def test_leaving_during_a_launch_does_not_trap_the_next_visit(rig, agent):
    queue, session_id = rig.controller.prompt_queue_coordinator, rig.session.id
    agent.gate = asyncio.Event()
    _queue(rig, "@only task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    queue.shutdown()
    queue.reopen()

    async def turn():
        queue.turn_accepted(
            session_id, origin=ConsoleSubmissionOrigin.MANUAL,
            context_epoch=rig.store.conversation_context_epoch(session_id),
        )
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await queue.run_prompt_chain(session_id, turn)
    controlled = queue.controls_generation(session_id)
    agent.gate.set()
    await pressed
    assert not controlled


async def test_a_refused_send_during_preparation_does_not_stop_the_queue(rig):
    """With the real launcher, which checks the chat again before it starts."""
    refused = []

    async def send_meanwhile():
        if not refused:
            refused.append(
                await rig.controller.submit_draft("hello", session_id=rig.session.id)
            )

    rig.gateway.on_resolve = send_meanwhile
    _queue(rig, "@only task")
    await _resume(rig)
    await _finish()
    assert [result.accepted for result in refused] == [False]
    assert _contents(rig)[-1] == "only task"


async def test_removing_the_notice_an_agent_started_after_keeps_its_row(
    rig, agent, monkeypatch
):
    notice = rig.store.append_message(
        rig.session.id, role=ConsoleMessageRole.SYSTEM, content="Set up a provider."
    )
    repair = _unwritten_row(rig, monkeypatch)
    _queue(rig, "@only task")
    await _resume(rig)
    repair()
    rig.store.delete_message(notice.id)
    await _resume(rig)
    assert _contents(rig)[-1] == "only task"


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("press", ["clear", "remove"])
async def test_emptying_a_queue_retries_a_held_back_wake(
    rig, agent, monkeypatch, named, press
):
    agent.outcomes = ["fleet"] * 2
    _queue(rig, "@only task" if named else "ask Main")
    if named:
        await _resume(rig)
        assert _snapshot(rig).entries[0].wait_reason == "fleet"
    retries, session_id = [], rig.session.id
    rig.controller.prompt_queue_coordinator.publish_registry_change(session_id)
    monkeypatch.setattr(
        rig.controller._fleet_wake, "retry_soon", lambda: retries.append(1)
    )
    snapshot = _snapshot(rig)
    if press == "clear":
        rig.controller.clear_queued_prompts(
            session_id, expected_revision=snapshot.revision
        )
    else:
        rig.controller.remove_queued_prompt(
            session_id, entry_id=snapshot.entries[0].entry_id,
            expected_revision=snapshot.revision,
        )
    assert not rig.controller.prompt_queue_coordinator.controls_generation(session_id)
    assert retries == [1]


async def test_a_queued_agents_result_reaches_main_once_the_queue_ends(rig):
    """From the queue to the wake: real launch, settlement, claim and reply."""
    rig.gateway.release_main.set()
    rig.controller._fleet_wake.wire()
    _queue(rig, "@only task")
    await _resume(rig)
    await _finish()
    await _idle(rig)
    [run_id] = [
        row.metadata.delegated_run_id
        for row in rig.store.messages_for_session(rig.session.id)
        if row.metadata is not None and row.metadata.delegated_run_id
    ]
    assert await _settle(
        lambda: rig.db.get_run(run_id)["wake_delivered_at"] is not None, 20
    )
    [request] = rig.gateway.main_requests
    assert "child result" in str(request)
    assert _contents(rig)[-1] == "main answer"
    await asyncio.sleep(0.5)
    assert len(rig.gateway.main_requests) == 1
