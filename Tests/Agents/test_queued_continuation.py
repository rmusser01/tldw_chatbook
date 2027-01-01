"""Who may continue a finished queued agent (TASK-41284)."""

# ruff: noqa: F811 - fixtures are imported by name

import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from Tests.Agents.conftest import join_fleet_children
from Tests.Agents.test_agent_service import fence
from Tests.Agents.test_automatic_child_scope import db, make_service, run  # noqa: F401
from Tests.DB.test_automatic_wake_attempts import claim
from tldw_chatbook.Agents.automatic_work_runtime import (
    AutomaticWorkContext,
    QueuedWakeSource,
)
from tldw_chatbook.Agents.fleet_coordinator import FleetCoordinator

pytestmark = pytest.mark.bootstrap_profile

REFUSED = "can only be continued from its original run scope"
CONVERSATION = "conversation"


@pytest.fixture
def queued(db, monkeypatch):
    """A finished queued agent whose transcript the shared fleet still holds."""
    db.automatic_work.recover(current_owner_id="owner")
    fleet = FleetCoordinator(max_live=3, clock=time.monotonic)
    reads = []
    for owner, name in ((fleet, "get_retained"), (db, "get_run_resolved_target")):
        real = getattr(owner, name)

        def recorded(*args, _name=name, _real=real):
            reads.append(_name)
            return _real(*args)

        monkeypatch.setattr(owner, name, recorded)
    return SimpleNamespace(db=db, fleet=fleet, reads=reads, shown=set())


def accept(queued, message="request"):
    """Accept and settle one queued request, shown on the branch in view."""
    receipt, _ = queued.db.accept_queued_child(
        entry_id=uuid4().hex, run_id=uuid4().hex, conversation_id=CONVERSATION,
        runtime_owner_id="owner", definition_id="definition",
        definition_fingerprint="fingerprint", owner_message_id=message,
        source_parent_message_id="earlier",
        run_fields={"task": "queued task", "budget": {"max_steps": 4}},
    )
    step = {"index": 10_000_010, "kind": "agent_run_completed", "status": "done"}
    assert queued.db.set_terminal_with_step(
        receipt.run_id, "done", "answer", step, queued_receipt=receipt
    )
    queued.shown.add(message)
    return receipt


def retain(queued, run_id, task="queued task"):
    handle = queued.fleet.reserve(task=task, agent=None)
    queued.fleet.attach_run(handle.handle_id, run_id)
    queued.fleet.finish(
        handle.handle_id, "done", result="answer",
        transcript=[
            {"role": "user", "content": task},
            {"role": "assistant", "content": "answer"},
        ],
    )
    return handle


def wake(queued, receipt):
    """The accepted wake that brought this request's result back."""
    attempt = uuid4().hex
    claim(queued.db, receipt.work_chain_id, [receipt.run_id], attempt=attempt)
    assert queued.db.automatic_work.accept_wake(attempt, owner_id="owner")
    context = AutomaticWorkContext(
        queued.db.automatic_work, receipt.work_chain_id, "owner", attempt,
        queued_source=QueuedWakeSource(
            frozenset({receipt.owner_message_id}), frozenset(),
            lambda sources: queued.shown.issuperset(sources),
        ),
    )
    context.mark_accepted()
    return context


def continue_agent(queued, context, target):
    """Let one turn send the agent a message; return its answer and the rows made."""
    before = {row["id"] for row in queued.db.list_runs(CONVERSATION)}
    service, chat = make_service(
        queued.db, context,
        [
            fence("send_to_agent", {"id": target, "message": "look again"}),
            fence("wait_agents", {}),
            "finished",
        ],
        {"queued task": ["looked again"], "helper task": ["helped again"]},
        fleet_coordinator=queued.fleet,
    )
    primary, _ = run(service)
    join_fleet_children(service)
    (step,) = [
        step for step in queued.db.get_run(primary)["steps"]
        if step.get("kind") == "tool_result" and step.get("tool_name") == "send_to_agent"
    ]
    made = [
        row for row in queued.db.list_runs(CONVERSATION)
        if row["id"] not in before | {primary}
    ]
    calls = [call for calls in chat.child_calls.values() for call in calls]
    return str(step), made, calls


def launches(queued, receipt):
    return queued.db.automatic_work.snapshot(receipt.work_chain_id).used["child_launch"]


def refused(queued, receipt, answer):
    text, made, calls = answer
    assert REFUSED in text
    assert "looked again" not in text and not made and not calls
    assert queued.reads == []
    assert launches(queued, receipt) == 0


@pytest.mark.parametrize("by", ["handle", "run"])
def test_an_ordinary_turn_cannot_continue_a_queued_agent(queued, by):
    receipt = accept(queued)
    handle = retain(queued, receipt.run_id)
    target = handle.handle_id if by == "handle" else receipt.run_id
    refused(queued, receipt, continue_agent(queued, None, target))


def test_another_requests_wake_cannot_continue_it(queued):
    receipt, other = accept(queued), accept(queued, "other request")
    handle = retain(queued, receipt.run_id)
    answer = continue_agent(queued, wake(queued, other), handle.handle_id)
    refused(queued, receipt, answer)
    assert launches(queued, other) == 0


def test_its_own_wake_continues_it_once(queued):
    receipt = accept(queued)
    handle = retain(queued, receipt.run_id)
    text, made, calls = continue_agent(queued, wake(queued, receipt), handle.handle_id)
    assert REFUSED not in text
    (resumed,) = made
    assert resumed["resumed_from_run_id"] == receipt.run_id
    assert resumed["work_chain_id"] == receipt.work_chain_id
    assert len(calls) == 1 and launches(queued, receipt) == 1


def test_its_own_wake_cannot_continue_it_from_a_sibling_branch(queued):
    """A descendant belongs under the reply that started it, not just the request."""
    receipt = accept(queued)
    primary = queued.db.create_run(
        conversation_id=CONVERSATION, agent_kind="primary",
        work_chain_id=receipt.work_chain_id, assistant_message_id="spawning reply",
    )
    queued.db.set_status(primary, "done", "on it")
    helper = queued.db.create_run(
        conversation_id=CONVERSATION, agent_kind="subagent", parent_run_id=primary,
        task="helper task",
    )
    queued.db.set_status(helper, "done", "helped")
    handle = retain(queued, helper, task="helper task")
    context = wake(queued, receipt)
    refused(queued, receipt, continue_agent(queued, context, handle.handle_id))

    queued.shown.add("spawning reply")
    text, made, _ = continue_agent(queued, context, handle.handle_id)
    assert REFUSED not in text and len(made) == 1


def test_leaving_the_branch_during_setup_launches_nothing(queued, monkeypatch):
    receipt = accept(queued)
    handle = retain(queued, receipt.run_id)
    real = queued.db.get_run_resolved_target

    def leave(*args):
        queued.shown.clear()
        return real(*args)

    monkeypatch.setattr(queued.db, "get_run_resolved_target", leave)
    text, made, calls = continue_agent(queued, wake(queued, receipt), handle.handle_id)
    assert REFUSED in text
    assert not made and not calls and launches(queued, receipt) == 0


def test_a_run_history_that_cannot_be_read_refuses(queued, monkeypatch):
    receipt = accept(queued)
    handle = retain(queued, receipt.run_id)

    def unreadable(*_args):
        raise OSError("unavailable")

    monkeypatch.setattr(queued.db, "queued_wake_sources", unreadable)
    refused(queued, receipt, continue_agent(queued, None, handle.handle_id))


def test_an_ordinary_agent_is_still_continued_by_any_turn(queued):
    chain = queued.db.automatic_work.create_chain(
        CONVERSATION, root_submission_id="manual"
    )
    ordinary = queued.db.create_run(
        conversation_id=CONVERSATION, agent_kind="subagent", work_chain_id=chain,
        task="helper task",
    )
    queued.db.set_status(ordinary, "done", "helped")
    handle = retain(queued, ordinary, task="helper task")
    text, made, _ = continue_agent(queued, None, handle.handle_id)
    assert REFUSED not in text and len(made) == 1
