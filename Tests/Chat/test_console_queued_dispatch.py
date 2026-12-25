"""How the queue sends named entries: order, transcript, waits and review."""

# ruff: noqa: F811 - fixtures are imported by name
import ast
import asyncio
import sqlite3
from pathlib import Path
from threading import Event
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_queued_agent_entry import _finish, rig  # noqa: F401
from tldw_chatbook.Agents.agent_models import QueuedChildReceipt
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator
from tldw_chatbook.Chat import console_queued_dispatch as dispatch
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_prompt_queue import (
    PromptQueueMode,
    PromptQueuePauseReason,
    PromptQueueReservation,
    QueueMutationStatus,
)
from tldw_chatbook.Chat.console_queued_delegation import (
    QueuedChildLaunchResult,
    QueuedLaunchAttempt,
    QueuedLaunchIdentity,
    _source_parent,
)
from tldw_chatbook.Chat.console_remote_models import ConsoleHostIdentity, ConsoleTarget
from tldw_chatbook.Chat.console_remote_receipts import ConsoleRemoteReceipts
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.Chat.message_metadata import is_delegated_message

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

temporary = pytest.mark.parametrize("rig", ["temporary"], indirect=True)
both_kinds = pytest.mark.parametrize("rig", ["saved", "temporary"], indirect=True)


def _snapshot(rig):
    return rig.controller.prompt_queue_registry.snapshot(rig.session.id)


def _admit(rig, text, *, named=True, machine=False, command_id=None):
    registry, session_id = rig.controller.prompt_queue_registry, rig.session.id
    entry_id = registry.allocate_entry_id()
    admitted = registry.admit(
        session_id, text=text, expected_revision=_snapshot(rig).revision,
        custody_request=ConsoleTurnCustodyRequest(
            turn_id=command_id or entry_id, session_id=session_id, draft=text,
            input_origin="command" if command_id else "composer",
            configuration=rig.controller.resolve_turn_configuration_snapshot(
                session_id
            ),
            target_definition_id=rig.definition_id if named else None,
        ),
        _target_display_name="reviewer" if named else "",
        _machine=machine,
    )
    assert admitted.applied, admitted
    return entry_id


def _queue(rig, *entries, command_id=None):
    """A paused queue: ``"@task"`` goes to the agent, anything else to Main."""
    registry, session_id = rig.controller.prompt_queue_registry, rig.session.id
    registry.begin_chain(
        session_id, context_epoch=rig.store.conversation_context_epoch(session_id),
        expected_revision=_snapshot(rig).revision,
    )
    ids = [
        _admit(rig, text.lstrip("@"), named=text[0] == "@", command_id=command_id)
        for text in entries
    ]
    assert registry.pause(
        session_id, reason=PromptQueuePauseReason.MANUAL,
        expected_revision=_snapshot(rig).revision,
    ).applied
    return ids


def _resume(rig):
    return rig.controller.resume_prompt_queue(rig.session.id)


async def _idle(rig):
    """Let released slots reach the queue and everything they start finish."""
    for _turn in range(5):
        await asyncio.sleep(0)
        while rig.controller._maintenance_background:
            await asyncio.wait(set(rig.controller._maintenance_background))


def _contents(rig):
    return [row.content for row in rig.store.messages_for_session(rig.session.id)]


@pytest.fixture
def main(rig):
    """Main's side of the queue, answering at once unless a test holds it."""
    seen = SimpleNamespace(prompts=[], gate=None)
    coordinator = rig.controller.prompt_queue_coordinator

    async def submit(prompt, *, session_id, entry_id, authorization):
        seen.prompts.append(prompt.text)
        rig.store.append_message(
            session_id, role=ConsoleMessageRole.USER, content=prompt.text,
            persist=not rig.session.ephemeral,
        )
        coordinator.turn_accepted(
            session_id, origin=ConsoleSubmissionOrigin.QUEUED,
            context_epoch=rig.store.conversation_context_epoch(session_id),
            entry_id=entry_id,
        )
        if seen.gate is not None:
            await seen.gate.wait()
        return ConsoleSubmitResult(
            True, True, "", terminal_status=ConsoleRunStatus.COMPLETED
        )

    coordinator.bind_runtime_submitter(submit)
    return seen


@pytest.fixture
def agent(rig, monkeypatch):
    """A scripted launcher: each call takes the next outcome, then accepts."""
    script = SimpleNamespace(outcomes=[], calls=[], gate=None, entered=Event())
    script.fleet = FleetCoordinator(1, clock=lambda: 0.0)
    rig.bridge._fleet_coordinators[
        rig.controller._agent_conversation_id(rig.session.id)
    ] = script.fleet

    async def submit(*, session_id, claim, authorization):
        coordinator = rig.controller.prompt_queue_coordinator
        assert coordinator.authorizes(authorization, session_id)
        script.calls.append(claim.prompt.text)
        leaf = rig.store.local_command_anchor_leaf(session_id)
        source = _source_parent(rig.store, rig.session)
        script.entered.set()
        if script.gate is not None:
            await script.gate.wait()
        outcome = script.outcomes.pop(0) if script.outcomes else "accepted"
        if callable(outcome):
            outcome = outcome()
        if outcome in ("fleet", "runtime_child"):
            return QueuedChildLaunchResult("capacity_wait", wait_reason=outcome)
        attempt = _attempt(rig, claim.prompt.entry_id, leaf, source)
        status, _, reason = outcome.partition(":")
        receipt = _receipt(attempt) if status == "accepted" else None
        return QueuedChildLaunchResult(
            status, receipt=receipt, reason=reason, attempt=attempt
        )

    monkeypatch.setattr(rig.controller, "submit_queued_agent", submit)
    return script


def _attempt(rig, entry_id, leaf, source):
    number = f"{entry_id}-run"
    return QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id=entry_id, run_id=number,
            conversation_id=rig.controller._agent_conversation_id(rig.session.id),
            runtime_owner_id="owner", definition_id=rig.definition_id,
            definition_fingerprint="fingerprint", owner_message_id=f"{entry_id}-row",
            source_parent_message_id=source,
        ),
        store=rig.db, session_incarnation=rig.session.incarnation_id, cancel=Event(),
        save_hold=rig.store.temporary_save_fence.hold(rig.session.id),
        source_leaf_id=leaf,
    )


def _receipt(attempt):
    identity = attempt.identity
    return QueuedChildReceipt(
        entry_id=identity.entry_id, run_id=identity.run_id,
        conversation_id=identity.conversation_id, work_chain_id="chain",
        runtime_owner_id=identity.runtime_owner_id,
        definition_id=identity.definition_id,
        owner_message_id=identity.owner_message_id,
        source_parent_message_id=identity.source_parent_message_id,
    )


# --- order and transcript ---------------------------------------------------


@both_kinds
async def test_two_children_then_main_preserves_acceptance_fifo_without_waiting_for_results(  # noqa: E501
    rig, main
):
    """End to end: the real launcher, with both agents still running."""
    rig.gateway.child_gate = Event()
    _queue(rig, "@first task", "@second task", "then ask Main")
    before = _contents(rig)
    result = await _resume(rig)
    assert result.applied
    assert main.prompts == ["then ask Main"]
    assert _contents(rig) == [*before, "first task", "second task", "then ask Main"]
    rows = rig.store.messages_for_session(rig.session.id)[len(before):]
    assert [is_delegated_message(row) for row in rows] == [
        True, True, False,
    ]
    assert not rig.controller.prompt_queue_coordinator.controls_generation(
        rig.session.id
    )
    for row in rows[:2]:
        assert row.metadata.delegated_run_id
    rig.gateway.child_gate.set()
    await _finish()


async def test_machine_named_claim_refuses_before_native_admission(rig, agent):
    [entry_id] = _queue(rig, "@review the parser")
    rig.controller.prompt_queue_coordinator._machine_entries[entry_id] = (None,) * 7
    await _resume(rig)
    snapshot = _snapshot(rig)
    assert agent.calls == []
    assert snapshot.waiting_count == 1
    assert snapshot.pause_reason is PromptQueuePauseReason.DISPATCH_REFUSED
    rig.controller.prompt_queue_coordinator._machine_entries.clear()


@pytest.mark.parametrize("successor", ["@next task", "ask Main"])
async def test_delayed_delegated_projection_gates_next_claim(
    rig, agent, main, monkeypatch, successor
):
    """The next entry is not claimed until the first one's row is written."""
    _queue(rig, "@first task", successor)
    seen = []
    real = dispatch.project_queued_delegation

    def project(*args, **kwargs):
        snapshot = _snapshot(rig)
        seen.append((snapshot.waiting_count, snapshot.claimed_count))
        assert rig.controller.prompt_queue_coordinator.controls_generation(
            rig.session.id
        )
        return real(*args, **kwargs)

    monkeypatch.setattr(dispatch, "project_queued_delegation", project)
    await _resume(rig)
    assert seen[0] == (1, 0)
    assert _contents(rig)[1:] == ["first task", successor.lstrip("@")]


@both_kinds
async def test_failed_delegated_projection_pauses_without_requeue(
    rig, agent, main, monkeypatch
):
    _queue(rig, "@first task", "ask Main")
    real = dispatch.project_queued_delegation
    failures = [sqlite3.OperationalError("disk I/O error")]

    def project(*args, **kwargs):
        if failures:
            raise failures.pop()
        return real(*args, **kwargs)

    monkeypatch.setattr(dispatch, "project_queued_delegation", project)
    await _resume(rig)
    snapshot = _snapshot(rig)
    assert (snapshot.mode, snapshot.waiting_count, snapshot.claimed_count) == (
        PromptQueueMode.PAUSED, 1, 0,
    )
    assert main.prompts == [] and len(_contents(rig)) == 1
    if rig.session.ephemeral:
        with pytest.raises(RuntimeError):
            rig.store.temporary_save_fence.require_unheld(rig.session)

    assert (await _resume(rig)).applied
    assert agent.calls == ["first task"]
    assert main.prompts == ["ask Main"]
    assert _contents(rig)[1:] == ["first task", "ask Main"]
    rig.store.temporary_save_fence.require_unheld(rig.session)


async def test_an_unsaved_request_says_when_only_clear_can_settle_it(
    rig, agent, monkeypatch
):
    """Another window moved the chat after the launch had checked it."""
    _queue(rig, "@first task")
    real = dispatch.project_queued_delegation

    def moved(*args, **kwargs):
        db, chat = rig.store.persistence.db, rig.session.persisted_conversation_id
        newer = db.add_message(
            {"conversation_id": chat, "sender": "user", "content": "elsewhere"}
        )
        db.set_conversation_active_leaf(chat, newer)
        monkeypatch.setattr(dispatch, "project_queued_delegation", real)
        return real(*args, **kwargs)

    monkeypatch.setattr(dispatch, "project_queued_delegation", moved)
    await _resume(rig)
    detail = (await _resume(rig)).detail
    assert "another window" in detail and "Clear" in detail
    assert "Resume tries again" not in detail
    assert agent.calls == ["first task"]


@pytest.mark.parametrize("committed", [True, False])
async def test_clear_at_zero_unsent_reconciles_entered_projection(
    rig, agent, monkeypatch, committed
):
    """Clear keeps a row that was saved, and never writes one that was not."""
    _queue(rig, "@only task")
    real, coordinator = (
        dispatch.project_queued_delegation, rig.controller.prompt_queue_coordinator
    )

    def lost_answer(store, session_id, receipt, **kwargs):
        if committed:
            row = real(store, session_id, receipt, **kwargs)
            store._rollback_new_tree_node(
                session_id, row.id,
                previous_active_leaf=kwargs["expected_native_leaf_id"],
                previous_updated_at=rig.session.updated_at,
            )
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(dispatch, "project_queued_delegation", lost_answer)
    await _resume(rig)
    assert _snapshot(rig).total_count == 0
    assert coordinator.controls_generation(rig.session.id)

    def unreadable(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    def clear():
        return rig.controller.clear_queued_prompts(
            rig.session.id, expected_revision=_snapshot(rig).revision
        )

    monkeypatch.setattr(dispatch, "project_queued_delegation", unreadable)
    clear()
    assert coordinator.controls_generation(rig.session.id)
    monkeypatch.setattr(dispatch, "project_queued_delegation", real)
    assert clear().status is QueueMutationStatus.APPLIED
    assert not coordinator.controls_generation(rig.session.id)
    assert _contents(rig)[1:] == (["only task"] if committed else [])
    assert agent.calls == ["only task"]
    # Without its row the result has no branch, so its delivery will say so.
    unwritten = rig.controller._fleet_wake.unwritten_requests
    assert len(unwritten) == (0 if committed else 1)


# --- a send to Main that waits for the user ----------------------------------


#: At its decision card, and while Retry or "Search without" works on it.
unsent = pytest.mark.parametrize(
    "state",
    [
        ConsoleTurnPreparationState.PAUSED,
        ConsoleTurnPreparationState.PREPARING,
        ConsoleTurnPreparationState.READY,
    ],
)


def _blocked_main_send(rig, entry_id, state):
    """While active, Main's own send of this entry is unfinished."""
    waiting = SimpleNamespace(state=state, queue_entry_id=entry_id)
    return patch.object(
        rig.store, "preparation_for_session", lambda _session_id: waiting
    )


@unsent
async def test_a_blocked_send_to_main_cannot_become_an_agents(rig, state):
    coordinator = rig.controller.prompt_queue_coordinator
    blocked, other = _queue(rig, "ask Main", "ask Main later")

    def give(entry_id):
        return coordinator.set_target(
            rig.session.id, entry_id=entry_id, definition_id=rig.definition_id,
            display_name="reviewer", expected_revision=_snapshot(rig).revision,
        )

    with _blocked_main_send(rig, blocked, state):
        refused = give(blocked)
        assert give(other).applied
    assert refused.status is QueueMutationStatus.INVALID and refused.detail
    assert _snapshot(rig).entries[0].target_definition_id is None
    assert give(blocked).applied


async def test_continue_never_sends_an_agents_prompt_to_main(rig):
    [entry_id] = _queue(rig, "@review the parser")
    before = _snapshot(rig)
    coordinator = rig.controller.prompt_queue_coordinator
    assert coordinator.reclaim_prepared_entry(rig.session.id, entry_id, "p") is None
    assert _snapshot(rig) == before


@unsent
async def test_no_agent_starts_behind_a_blocked_send(rig, agent, state):
    _queue(rig, "@review the parser")
    with _blocked_main_send(rig, "another-entry", state):
        await _resume(rig)
    snapshot = _snapshot(rig)
    assert agent.calls == []
    assert (snapshot.mode, snapshot.waiting_count) == (PromptQueueMode.PAUSED, 1)
    assert "unfinished" in rig.controller.prompt_queue_coordinator.delegations.refusal(
        rig.session.id
    )


@pytest.mark.parametrize("elsewhere", [False, True])
async def test_no_agent_starts_behind_a_reply_that_needs_the_user(
    rig, agent, elsewhere
):
    """Its request would follow a reply that may yet be discarded or retried."""
    _queue(rig, "@review the parser")
    with (
        patch.object(
            rig.store, "dispatch_recovery_blocks_submission", lambda _session_id: True
        ),
        patch.object(
            rig.store, "dispatch_recovery_held_elsewhere", lambda _session_id: elsewhere
        ),
    ):
        await _resume(rig)
    snapshot = _snapshot(rig)
    assert agent.calls == []
    assert (snapshot.mode, snapshot.waiting_count) == (PromptQueueMode.PAUSED, 1)
    refusal = rig.controller.prompt_queue_coordinator.delegations.refusal(
        rig.session.id
    )
    assert ("another window" if elsewhere else "unfinished") in refusal
    await _resume(rig)
    assert agent.calls == ["review the parser"]


# --- a prompt sent from the phone -------------------------------------------


@pytest.fixture
async def phone(rig):
    """A prompt the phone sent, queued here, with its real receipt."""
    host = ConsoleHostIdentity(server_epoch="epoch", console_id="console")

    async def execute(*_command):
        return {"state": "queued", "native_id": "turn"}

    receipts = ConsoleRemoteReceipts(
        SimpleNamespace(execute=execute), rig.db.command_receipts, host
    )
    runtime = SimpleNamespace(_remote_receipts=receipts, _remote_projection=None)
    runtime._observe_remote_custody = MethodType(
        ConsoleRuntime._observe_remote_custody, runtime
    )
    bind_app(rig.controller, SimpleNamespace(console_runtime=runtime))
    payload = {"text": "review the parser"}
    target = ConsoleTarget(
        server_epoch="epoch", console_id="console", session_id=rig.session.id,
        incarnation_id=rig.session.incarnation_id,
    )
    sent = await receipts.submit(receipts.issue("send", target, payload).token, payload)
    assert sent.state == "queued"
    _queue(rig, "@review the parser", command_id=sent.command_id)
    return lambda: receipts.query(sent.command_id)


async def test_the_phone_hears_that_an_agent_took_its_prompt(rig, agent, phone):
    await _resume(rig)
    assert agent.calls == ["review the parser"]
    receipt = phone()
    assert receipt.state == "accepted"
    assert receipt.native_id.endswith("-run")


async def test_the_phone_hears_it_once_an_unconfirmed_start_is_settled(
    rig, agent, phone, monkeypatch
):
    agent.outcomes = ["uncertain"]
    await _resume(rig)
    assert phone().state == "queued"
    monkeypatch.setattr(
        dispatch, "read_queued_launch_outcome",
        lambda attempt: QueuedChildLaunchResult(
            "accepted", receipt=_receipt(attempt), attempt=attempt
        ),
    )
    await _resume(rig)
    assert phone().state == "accepted"


async def test_a_refused_agent_leaves_the_phones_prompt_queued(rig, agent, phone):
    agent.outcomes = ["refused:definition_unavailable"]
    await _resume(rig)
    assert phone().state == "queued"


async def test_what_the_desktop_draft_holds_does_not_stop_the_phones_prompt(
    rig, agent, phone
):
    """The attachment belongs to the desktop's own next message."""
    coordinator = rig.controller.prompt_queue_coordinator
    with patch.object(coordinator, "_has_staged_rider", lambda _session_id: True):
        await _resume(rig)
    assert agent.calls == ["review the parser"]


async def test_an_error_in_a_launchs_own_bookkeeping_pauses_the_queue(
    rig, agent, monkeypatch
):
    _queue(rig, "@first task", "@second task")
    coordinator = rig.controller.prompt_queue_coordinator

    def broken(*_args):
        raise RuntimeError("bug")

    monkeypatch.setattr(coordinator.delegations, "_project", broken)
    with pytest.raises(RuntimeError):
        await _resume(rig)
    assert _snapshot(rig).mode is PromptQueueMode.PAUSED
    assert rig.session.id not in coordinator._chains


async def test_an_agents_prompt_does_not_wait_for_a_slot_of_mains(
    rig, agent, monkeypatch
):
    """Its wait began behind this chat's own reply; other chats fill Main's slots."""
    coordinator = rig.controller.prompt_queue_coordinator
    status = [ConsoleRunStatus.STREAMING]
    monkeypatch.setattr(coordinator, "_run_status", lambda _session_id: status[0])
    monkeypatch.setattr(coordinator, "_can_reacquire_slot", lambda _session_id: False)
    _queue(rig, "@first task")
    await _resume(rig)
    assert agent.calls == [] and coordinator.delegations.waiting(rig.session.id)
    status[0] = ConsoleRunStatus.COMPLETED
    coordinator.delegations.notify_primary()
    await _idle(rig)
    assert agent.calls == ["first task"]


# --- waiting for capacity ---------------------------------------------------


async def test_local_fleet_full_does_not_retry_on_provisional_runtime_release(
    rig, agent
):
    handle = agent.fleet.reserve("busy", None)
    capacity = rig.bridge.runtime_capacity

    def refused():
        # A launch takes a runtime slot before the fleet turns it down.
        capacity._notify(capacity._child_observers)
        return "fleet"

    agent.outcomes = [refused] * 3
    [entry_id] = _queue(rig, "@first task")
    before = _snapshot(rig).revision
    await _resume(rig)
    await _idle(rig)
    snapshot = _snapshot(rig)
    assert len(agent.calls) == 2  # The attempt and one race-closing recheck.
    assert snapshot.revision > before
    assert (snapshot.mode, snapshot.reservation) == (
        PromptQueueMode.DRAINING, PromptQueueReservation.RELEASED,
    )
    assert snapshot.entries[0].wait_reason == "fleet"
    assert snapshot.entries[0].can_edit_target
    token = rig.controller.prompt_queue_coordinator.delegations._waits[rig.session.id]
    capacity._notify(capacity._child_observers)
    await _idle(rig)
    assert len(agent.calls) == 2

    agent.fleet.finish(handle.handle_id, "done")  # The third scripted refusal.
    await _idle(rig)
    assert len(agent.calls) == 3
    waits = rig.controller.prompt_queue_coordinator.delegations._waits
    assert waits[rig.session.id] is token
    assert len(agent.fleet._availability_observers) == 1

    agent.fleet.set_max_live(2)
    await _idle(rig)
    assert len(agent.calls) == 4
    assert _contents(rig)[1:] == ["first task"]
    assert _snapshot(rig).total_count == 0
    assert waits == {} and agent.fleet._availability_observers == set()
    assert entry_id not in str(waits)


async def test_release_between_refusal_and_subscription_is_observed(rig, agent):
    """Nothing announces a slot freed just before the queue starts listening."""
    handle = agent.fleet.reserve("busy", None)

    def refused_then_freed():
        agent.fleet.finish(handle.handle_id, "done")
        return "fleet"

    agent.outcomes = [refused_then_freed]
    _queue(rig, "@first task")
    await _resume(rig)
    await _idle(rig)
    assert agent.calls == ["first task"] * 2
    assert _contents(rig)[1:] == ["first task"]


@pytest.mark.parametrize(
    "change", ["retarget", "remove", "clear", "pause", "stop", "close", "shutdown"]
)
async def test_old_wait_callback_cannot_launch_after_retarget_or_close(
    rig, agent, main, change
):
    agent.outcomes = ["fleet"] * 2
    [entry_id] = _queue(rig, "@first task")
    await _resume(rig)
    controller, session_id = rig.controller, rig.session.id
    coordinator = controller.prompt_queue_coordinator
    token = coordinator.delegations._waits[session_id]
    revision = _snapshot(rig).revision
    if change == "retarget":
        coordinator.set_target(
            session_id, entry_id=entry_id, definition_id=None, display_name="",
            expected_revision=revision,
        )
    elif change == "remove":
        controller.remove_queued_prompt(
            session_id, entry_id=entry_id, expected_revision=revision
        )
    elif change == "clear":
        controller.clear_queued_prompts(session_id, expected_revision=revision)
    elif change == "pause":
        assert controller.pause_prompt_queue_after_turn(
            session_id, expected_revision=revision
        ).applied
        assert _snapshot(rig).mode is PromptQueueMode.PAUSED
    elif change == "stop":
        coordinator.pause_for_stop(session_id)
    elif change == "close":
        coordinator.mark_closing(session_id)
        coordinator.remove_session(session_id)
    else:
        coordinator.shutdown()
    assert session_id not in coordinator.delegations._waits
    assert agent.fleet._availability_observers == set()
    coordinator.delegations._signal(session_id, token)
    await _idle(rig)
    assert agent.calls == ["first task"] * 2
    # Main has its own slot, so the retargeted entry goes to it at once.
    assert main.prompts == (["first task"] if change == "retarget" else [])
    if change not in ("close", "shutdown"):
        waits_on_user = change in ("pause", "stop")
        assert coordinator.controls_generation(session_id) is waits_on_user


async def test_editing_a_waiting_entry_keeps_its_wait(rig, agent):
    handle = agent.fleet.reserve("busy", None)
    agent.outcomes = ["fleet"] * 2
    [entry_id] = _queue(rig, "@first task")
    await _resume(rig)
    assert rig.controller.prompt_queue_registry.edit(
        rig.session.id, entry_id=entry_id, text="a better task",
        expected_revision=_snapshot(rig).revision,
    ).applied
    rig.controller.prompt_queue_coordinator.publish_registry_change(rig.session.id)
    await _idle(rig)
    assert agent.calls == ["first task"] * 2
    agent.fleet.finish(handle.handle_id, "done")
    await _idle(rig)
    assert _contents(rig)[1:] == ["a better task"]


async def test_cross_conversation_physical_release_retries_once(rig, agent):
    """A runtime wait listens to the shared child slots, not this chat's fleet."""
    agent.outcomes = ["runtime_child"] * 2
    capacity = rig.bridge.runtime_capacity
    _queue(rig, "@first task")
    await _resume(rig)
    handle = agent.fleet.reserve("unrelated", None)
    agent.fleet.finish(handle.handle_id, "done")
    capacity._notify_tool_available()
    await _idle(rig)
    assert len(agent.calls) == 2
    await asyncio.to_thread(capacity._notify, capacity._child_observers)
    await _idle(rig)
    assert len(agent.calls) == 3
    assert _contents(rig)[1:] == ["first task"]


async def test_main_wait_retries_after_plain_primary_completion(
    rig, agent, main, monkeypatch
):
    """Main cannot borrow the agent's turn: it waits for its own slot."""
    controller = rig.controller
    monkeypatch.setattr(type(controller), "max_parallel_runs", 1)
    other = rig.store.create_session(title="Other", ephemeral=True)
    _queue(rig, "@first task", "ask Main")
    controller._set_run_state(
        ConsoleRunState(status=ConsoleRunStatus.STREAMING, visible_copy=""),
        session_id=other.id,
    )
    assert (await _resume(rig)).applied  # The agent needs no Main slot.
    assert agent.calls == ["first task"]
    snapshot = _snapshot(rig)
    assert main.prompts == []
    assert snapshot.mode is PromptQueueMode.DRAINING
    assert snapshot.entries[0].wait_reason == "primary"
    controller._set_run_state(
        ConsoleRunState(status=ConsoleRunStatus.COMPLETED, visible_copy=""),
        session_id=other.id,
    )
    await _idle(rig)
    assert main.prompts == ["ask Main"]


# --- unknown outcomes -------------------------------------------------------


@pytest.mark.parametrize("verdict", ["committed", "rolled_back", "unreadable"])
async def test_resume_uncertain_queued_launch_reconciles_without_dispatch(
    rig, agent, main, monkeypatch, verdict
):
    agent.outcomes = ["uncertain:queued_launch_unconfirmed"]
    _queue(rig, "@first task", "@second task")
    await _resume(rig)
    held = _snapshot(rig)
    assert (held.mode, held.claimed_count, held.waiting_count) == (
        PromptQueueMode.PAUSED, 1, 1,
    )
    reads = []

    def read(attempt):
        reads.append(attempt)
        if verdict == "unreadable":
            return QueuedChildLaunchResult("uncertain", attempt=attempt)
        if verdict == "rolled_back":
            return QueuedChildLaunchResult("refused", reason="x", attempt=attempt)
        return QueuedChildLaunchResult(
            "already_accepted", receipt=_receipt(attempt), attempt=attempt
        )

    monkeypatch.setattr(dispatch, "read_queued_launch_outcome", read)
    result = await _resume(rig)
    assert len(reads) == 1
    assert agent.calls == ["first task"] and main.prompts == []
    after = _snapshot(rig)
    assert after.mode is PromptQueueMode.PAUSED
    if verdict == "unreadable":
        assert not result.applied and result.detail
        assert (after.claimed_count, after.waiting_count) == (1, 1)
        # Clear removes only what has not been sent.
        rig.controller.clear_queued_prompts(
            rig.session.id, expected_revision=after.revision
        )
        assert (_snapshot(rig).claimed_count, _snapshot(rig).waiting_count) == (1, 0)
        assert rig.controller.prompt_queue_coordinator.controls_generation(
            rig.session.id
        )
        return
    assert after.claimed_count == 0
    if verdict == "committed":
        assert _contents(rig)[1:] == ["first task"] and after.waiting_count == 1
        expected = ["first task", "second task"]
    else:
        assert _contents(rig)[1:] == [] and after.waiting_count == 2
        expected = ["first task", "first task", "second task"]
    await _resume(rig)
    assert agent.calls == expected
    assert _contents(rig)[1:] == ["first task", "second task"]


async def test_late_reconciliation_after_close_changes_nothing(
    rig, agent, monkeypatch
):
    agent.outcomes = ["uncertain:queued_launch_unconfirmed"]
    _queue(rig, "@first task")
    await _resume(rig)
    reading, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def read(attempt):
        loop.call_soon_threadsafe(reading.set)
        release.wait(10)
        return QueuedChildLaunchResult(
            "already_accepted", receipt=_receipt(attempt), attempt=attempt
        )

    monkeypatch.setattr(dispatch, "read_queued_launch_outcome", read)
    pressed = asyncio.ensure_future(_resume(rig))
    await reading.wait()
    coordinator = rig.controller.prompt_queue_coordinator
    coordinator.mark_closing(rig.session.id)
    coordinator.remove_session(rig.session.id)
    release.set()
    assert not (await pressed).applied
    assert len(_contents(rig)) == 1


async def test_quit_can_wait_for_a_check_whose_press_was_cancelled(
    rig, agent, monkeypatch
):
    """The read must end before quit retires the database it reads."""
    agent.outcomes = ["uncertain:queued_launch_unconfirmed"]
    _queue(rig, "@first task")
    await _resume(rig)
    reading, release, ended = Event(), Event(), Event()

    def read(attempt):
        reading.set()
        release.wait(10)
        ended.set()
        return QueuedChildLaunchResult("uncertain", attempt=attempt)

    monkeypatch.setattr(dispatch, "read_queued_launch_outcome", read)
    pressed = asyncio.ensure_future(_resume(rig))
    assert await asyncio.to_thread(reading.wait, 10)
    pressed.cancel()
    await asyncio.gather(pressed, return_exceptions=True)
    retained = tuple(rig.controller._maintenance_background)
    release.set()
    await asyncio.gather(*retained)
    assert retained and ended.is_set()


async def test_refused_launch_returns_to_the_head_paused(rig, agent):
    agent.outcomes = ["refused:provider_unavailable"]
    _queue(rig, "@first task", "@second task")
    await _resume(rig)
    snapshot = _snapshot(rig)
    assert agent.calls == ["first task"]
    assert (snapshot.mode, snapshot.pause_reason, snapshot.waiting_count) == (
        PromptQueueMode.PAUSED, PromptQueuePauseReason.DISPATCH_REFUSED, 2,
    )
    delegations = rig.controller.prompt_queue_coordinator.delegations
    assert delegations.refusal(rig.session.id) == "this chat's model is not ready"
    # A prompt given to Main instead has nothing left to explain.
    registry = rig.controller.prompt_queue_registry
    assert registry.set_target(
        rig.session.id, entry_id=snapshot.entries[0].entry_id, definition_id=None,
        display_name="Main agent", expected_revision=snapshot.revision,
    ).applied
    assert delegations.refusal(rig.session.id) == ""


async def test_a_refusal_is_told_only_for_the_prompt_and_agent_it_happened_to(
    rig, agent
):
    agent.outcomes = ["refused:definition_unavailable"]
    _queue(rig, "@first task", "@second task")
    await _resume(rig)
    delegations = rig.controller.prompt_queue_coordinator.delegations
    registry, session_id = rig.controller.prompt_queue_registry, rig.session.id
    assert delegations.refusal(session_id)
    [first, _second] = _snapshot(rig).entries

    def give(definition_id, name):
        assert registry.set_target(
            session_id, entry_id=first.entry_id, definition_id=definition_id,
            display_name=name, expected_revision=_snapshot(rig).revision,
        ).applied

    give("another-agent", "other")
    assert delegations.refusal(session_id) == ""
    give(rig.definition_id, "reviewer")
    assert delegations.refusal(session_id)
    assert registry.edit(
        session_id, entry_id=first.entry_id, text="another task",
        expected_revision=_snapshot(rig).revision,
    ).applied
    assert delegations.refusal(session_id) == ""
    assert registry.remove(
        session_id, entry_id=first.entry_id, expected_revision=_snapshot(rig).revision
    ).applied
    assert delegations.refusal(session_id) == ""


async def test_every_refusal_the_user_can_act_on_has_words():
    """A new refusal code needs a line here or in REFUSAL_COPY."""
    from tldw_chatbook.Agents import agent_routing, queued_child_launch
    from tldw_chatbook.Chat import console_queued_delegation

    def words(node):
        if isinstance(node, ast.IfExp):
            return words(node.body) | words(node.orelse)
        return {node.value} if isinstance(node, ast.Constant) else set()

    codes = set()
    for module in (agent_routing, queued_child_launch, console_queued_delegation):
        for call in ast.walk(ast.parse(Path(module.__file__).read_text("utf-8"))):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "id", getattr(call.func, "attr", ""))
            if name in {"_Refused", "RoutingError"}:
                codes |= words(call.args[0])
            elif name == "_abandon":
                codes |= words(call.args[1])
            elif call.args and words(call.args[0]) == {"refused"}:
                for keyword in call.keywords:
                    codes |= words(keyword.value) if keyword.arg == "reason" else set()
    unexplained = {
        "conversation_closing", "queued_launch_failed", "queued_launch_stopped",
        "emergency_stop",
        "override_disabled",  # Only for a model's own spawn arguments.
    }
    assert codes - unexplained == set(dispatch.REFUSAL_COPY) - {
        # The queue's own checks.
        "reply_elsewhere", "reply_unfinished", "send_blocked", "staged_sources",
    }


async def test_cancelled_drain_keeps_the_launch_and_pauses_the_rest(rig, agent):
    """The claim never goes back while its agent may already have started."""
    agent.gate = asyncio.Event()
    _queue(rig, "@first task", "@second task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    pressed.cancel()
    await asyncio.wait([pressed])
    assert _snapshot(rig).claimed_count == 1
    agent.gate.set()
    await _idle(rig)
    snapshot = _snapshot(rig)
    assert _contents(rig)[1:] == ["first task"]
    assert agent.calls == ["first task"]
    assert (snapshot.mode, snapshot.waiting_count, snapshot.claimed_count) == (
        PromptQueueMode.PAUSED, 1, 0,
    )


async def test_stop_during_a_launch_stops_the_queue_after_it(rig, agent):
    agent.gate = asyncio.Event()
    agent.outcomes = ["accepted"]
    _queue(rig, "@first task", "@second task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    rig.controller.prompt_queue_coordinator.pause_for_stop(rig.session.id)
    agent.gate.set()
    await pressed
    snapshot = _snapshot(rig)
    assert agent.calls == ["first task"]
    assert snapshot.pause_reason is PromptQueuePauseReason.STOPPED
    assert (snapshot.waiting_count, snapshot.claimed_count) == (1, 0)
    assert _contents(rig)[1:] == ["first task"]


async def test_pause_during_a_launch_pauses_once_it_has_answered(rig, agent):
    agent.gate = asyncio.Event()
    _queue(rig, "@first task", "@second task")
    pressed = asyncio.ensure_future(_resume(rig))
    await asyncio.to_thread(agent.entered.wait, 10)
    assert rig.controller.pause_prompt_queue_after_turn(
        rig.session.id, expected_revision=_snapshot(rig).revision
    ).applied
    agent.gate.set()
    await pressed
    snapshot = _snapshot(rig)
    assert agent.calls == ["first task"]
    assert _contents(rig)[1:] == ["first task"]
    assert (snapshot.pause_reason, snapshot.waiting_count) == (
        PromptQueuePauseReason.MANUAL, 1,
    )


@temporary
async def test_closing_a_private_chat_with_an_unsaved_row_frees_its_save(
    rig, agent, monkeypatch
):
    def fail(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(dispatch, "project_queued_delegation", fail)
    _queue(rig, "@first task")
    await _resume(rig)
    with pytest.raises(RuntimeError):
        rig.store.temporary_save_fence.require_unheld(rig.session)
    rig.controller.prompt_queue_coordinator.shutdown()
    rig.store.temporary_save_fence.require_unheld(rig.session)


# --- what the screen is told ------------------------------------------------


async def test_a_launch_with_no_main_turn_keeps_the_screen_refreshing(rig):
    """After Resume nothing else repaints the strip or the agent's row."""
    told = []
    rig.controller._fleet_wake.delivery_ui_hook = told.append
    refreshing = rig.controller.fleet_has_unsettled_children
    rig.gateway.child_gate, resolving = Event(), asyncio.Event()

    async def hold():
        resolving.set()
        assert refreshing()  # Starting: no agent exists yet.
        assert told == [rig.session.id]

    rig.gateway.on_resolve = hold
    _queue(rig, "@review the parser")
    assert not refreshing()
    await _resume(rig)
    assert resolving.is_set()
    assert told == [rig.session.id] * 2  # Once more when the agent is there.
    assert refreshing()
    rig.gateway.child_gate.set()
    await _finish()
    await _idle(rig)
    assert not refreshing()


async def test_a_wait_for_a_slot_keeps_the_screen_refreshing(rig, agent):
    agent.outcomes = ["fleet", "fleet"]
    agent.fleet.reserve("busy", None)
    _queue(rig, "@review the parser")
    await _resume(rig)
    assert rig.controller.prompt_queue_coordinator.delegations.waiting(rig.session.id)
    agent.fleet._live_ids.clear()  # Only the wait itself is left to report.
    assert rig.controller.fleet_has_unsettled_children()
