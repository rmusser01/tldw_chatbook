"""Stop all, Pause, Retry and Send against a queue with named entries."""

import asyncio

# ruff: noqa: F811 - fixtures are imported by name
import sqlite3
from threading import Event

import pytest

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
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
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
    before = _contents(rig)
    for send in (rig.controller.run_prompt_chain, rig.controller.submit_draft):
        refused = await send("hello", session_id=rig.session.id)
        assert not refused.accepted and refused.visible_copy
    assert _contents(rig) == before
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
