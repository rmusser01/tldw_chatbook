"""Native start and read-only reconciliation of one queued child launch."""

import sqlite3
import threading
from contextlib import closing
from dataclasses import replace
from threading import Event

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Agents.conftest import join_fleet_children
from Tests.Agents.test_fleet_runtime import FLEET_CFG, make_fleet_service
from Tests.DB.test_queued_agent_delegation import accept
from tldw_chatbook.Agents.agent_models import AgentDefinition, definition_fingerprint

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("temporary", [False, True])
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("matching_commit", "already_accepted"),
        ("verified_rollback", "refused"),
        ("absent_without_proof", "uncertain"),
        ("wrong_requested_run", "uncertain"),
        ("wrong_fingerprint", "uncertain"),
        ("unreadable", "uncertain"),
        ("writer_active", "uncertain"),
    ],
)
def test_resume_launch_readback_is_read_only(
    tmp_path, monkeypatch, temporary, case, expected
):
    from tldw_chatbook.Chat.console_queued_delegation import (
        QueuedLaunchAttempt,
        QueuedLaunchIdentity,
        read_queued_launch_outcome,
    )

    with closing(owned_agent_runs_db(":memory:" if temporary else tmp_path / "runs.sqlite")) as db:
        db.automatic_work.recover(current_owner_id="owner")
        identity = QueuedLaunchIdentity(
            entry_id="queued-entry",
            run_id="queued-run",
            conversation_id="conversation",
            runtime_owner_id="owner",
            definition_id="definition",
            definition_fingerprint="fingerprint",
            owner_message_id="queued-message",
            source_parent_message_id="parent-message",
        )
        if case not in {"verified_rollback", "absent_without_proof"}:
            receipt, created = accept(db)
            assert created
        if case == "wrong_requested_run":
            identity = replace(identity, run_id="different-run")
        elif case == "wrong_fingerprint":
            identity = replace(identity, definition_fingerprint="different")
        attempt = QueuedLaunchAttempt(
            identity=identity, store=db, session_incarnation="session-incarnation",
            cancel=Event(),
        )
        if case != "writer_active":
            attempt.writer_returned(rolled_back=case == "verified_rollback")
        if case in {"unreadable", "writer_active"}:
            def unreadable(*args, **kwargs):
                if case == "writer_active":
                    pytest.fail("readback ran before the writer returned")
                raise sqlite3.OperationalError("unreadable")

            monkeypatch.setattr(db, "read_queued_child_attempt", unreadable)

        def snapshot():
            with db.connection() as conn:
                return tuple(
                    tuple(tuple(row) for row in conn.execute(f"SELECT * FROM {table}"))
                    for table in (
                        "agent_runs", "automatic_work_chains", "automatic_work_reservations"
                    )
                )

        before = snapshot()
        monkeypatch.setattr(
            db, "accept_queued_child",
            lambda **_: pytest.fail("reconciliation cannot accept a launch"),
        )
        outcome = read_queued_launch_outcome(attempt)
        assert outcome.status == expected
        assert outcome.receipt == (receipt if expected == "already_accepted" else None)
        if expected == "uncertain":
            assert outcome.attempt is attempt
        assert snapshot() == before


@pytest.mark.parametrize("earlier_owner", [None, "earlier-process"])
def test_a_store_this_app_run_never_claimed_refuses_provably(tmp_path, earlier_owner):
    """The start-up audit failed: nothing can be written, and that is known."""
    with closing(owned_agent_runs_db(tmp_path / "runs.sqlite")) as db:
        if earlier_owner is not None:
            db.automatic_work.recover(current_owner_id=earlier_owner)
        service, chat, fleet = make_service(db, [])
        result = launch(service, make_attempt(db))
        assert (result.status, result.reason) == (
            "refused", "queued_acceptance_rolled_back",
        )
        assert db.list_runs("conversation") == [] == chat.calls
        assert_idle(service, fleet)


def test_fields_refused_before_the_transaction_are_a_proved_rollback(tmp_path):
    with closing(owned_agent_runs_db(tmp_path / "runs.sqlite")) as db:
        db.automatic_work.recover(current_owner_id="owner")
        rolled_back = []
        with pytest.raises(ValueError):
            accept(
                db, run_fields={"status": "done"},
                on_rolled_back=lambda: rolled_back.append(True),
            )
        assert rolled_back == [True]


RESEARCHER = AgentDefinition(name="researcher", instructions="Cite every source.")


@pytest.fixture(params=[False, True], ids=["saved", "temporary"])
def runs(request, tmp_path):
    with closing(owned_agent_runs_db(":memory:" if request.param else tmp_path / "runs.sqlite")) as db:
        db.automatic_work.recover(current_owner_id="owner")
        yield db


def make_attempt(db, run_id="queued-run"):
    from tldw_chatbook.Chat.console_queued_delegation import (
        QueuedLaunchAttempt,
        QueuedLaunchIdentity,
    )

    return QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id="queued-entry",
            run_id=run_id,
            conversation_id="conversation",
            runtime_owner_id="owner",
            definition_id="definition",
            definition_fingerprint=definition_fingerprint(RESEARCHER),
            owner_message_id="queued-message",
            source_parent_message_id=None,
        ),
        store=db,
        session_incarnation="session-incarnation",
        cancel=Event(),
    )


def launch(service, attempt):
    from tldw_chatbook.Chat.console_queued_delegation import start_queued_child

    return start_queued_child(
        service, attempt, task="work", definition=RESEARCHER,
        config=FLEET_CFG, api_endpoint="llama_cpp",
    )


def make_service(db, replies, **kwargs):
    """A service whose parent script is empty: any main-model call is a fault."""
    service, chat, fleet = make_fleet_service(
        db, [], {"work": replies} if replies else {}, **kwargs
    )
    service.settled = []
    service._on_child_settled = lambda run_id, status: service.settled.append(
        (run_id, status)
    )
    return service, chat, fleet


def settled_at(db, run_id="queued-run"):
    with db.connection() as conn:
        return conn.execute(
            "SELECT queued_settled_at FROM agent_runs WHERE id=?", (run_id,)
        ).fetchone()[0]


def assert_idle(service, fleet):
    assert service.runtime_capacity.snapshot().executions == ()
    assert fleet.live_count() == 0


def test_direct_launch_uses_only_task_and_named_instructions(runs):
    service, chat, fleet = make_service(runs, ["child result"])
    result = launch(service, make_attempt(runs))
    join_fleet_children(service)

    assert result.status == "accepted"
    assert len(chat.parent_calls) == 0
    assert len(chat.child_calls["work"]) == 1
    rows = [row for row in chat.calls[0]["messages_payload"] if row["role"] == "user"]
    assert [row["content"] for row in rows] == ["work"]
    assert "Cite every source." in str(chat.calls[0])
    run = runs.get_run("queued-run")
    assert (run["status"], run["result"], run["parent_run_id"]) == (
        "done", "child result", None,
    )
    assert run["agent_definition"] == "researcher"
    assert run["work_chain_id"] == result.receipt.work_chain_id
    assert run["resolved_provider"] == "llama_cpp"
    assert settled_at(runs)
    assert service.settled == [("queued-run", "done")]
    assert_idle(service, fleet)


def test_run_row_stores_the_same_safe_summary_as_an_ordinary_spawn(runs):
    from tldw_chatbook.Agents.agent_service import _safe_agent_task_summary

    task = "Use api_key=sk-abcdefghijklmnopqrstuvwxyz123456 " + "x" * 20_000
    service, chat, _fleet = make_fleet_service(runs, [], {task: ["done"]})
    from tldw_chatbook.Chat.console_queued_delegation import start_queued_child

    start_queued_child(
        service, make_attempt(runs), task=task, definition=RESEARCHER,
        config=FLEET_CFG, api_endpoint="llama_cpp",
    )
    join_fleet_children(service)
    assert len(chat.calls) == 1
    stored = runs.get_run("queued-run")["task"]
    assert stored == _safe_agent_task_summary(task) != task


def test_duplicate_acceptance_never_starts_twice(runs):
    service, chat, fleet = make_service(runs, ["child result"])
    first = launch(service, make_attempt(runs))
    join_fleet_children(service)
    second_service, second_chat, second_fleet = make_service(runs, [])
    second = launch(second_service, make_attempt(runs, run_id="another-run"))

    assert (second.status, second.receipt) == ("already_accepted", first.receipt)
    assert second_chat.calls == []
    assert [row["id"] for row in runs.list_runs("conversation")] == ["queued-run"]
    assert second_service.settled == []
    assert_idle(second_service, second_fleet)


def test_stop_after_commit_settles_the_receipt_without_any_model_call(runs, monkeypatch):
    service, chat, fleet = make_service(runs, [])
    attempt = make_attempt(runs)
    accept_child = runs.accept_queued_child

    def accept_then_stop(**kwargs):
        accepted = accept_child(**kwargs)
        attempt.cancel.set()
        return accepted

    monkeypatch.setattr(runs, "accept_queued_child", accept_then_stop)
    result = launch(service, attempt)

    assert result.status == "accepted"
    assert result.reason == "queued_launch_not_started"
    assert chat.calls == []
    assert service._fleet_threads == {}
    assert runs.get_run("queued-run")["status"] == "cancelled"
    assert settled_at(runs)
    assert service.settled == [("queued-run", "cancelled")]
    assert_idle(service, fleet)


def test_running_child_stops_on_the_attempts_original_event(runs):
    entered = Event()
    attempt = make_attempt(runs)

    def reply():
        entered.set()
        assert attempt.cancel.wait(5)
        return "late"

    service, chat, fleet = make_service(runs, [reply])
    launch(service, attempt)
    assert entered.wait(5)
    assert list(service._fleet_cancels.values()) == [attempt.cancel]
    assert service.cancel_subagent(fleet.snapshot()[0].handle_id)
    join_fleet_children(service)
    assert runs.get_run("queued-run")["status"] == "cancelled"
    assert_idle(service, fleet)


def test_stop_before_acceptance_writes_nothing(runs):
    service, chat, fleet = make_service(runs, [])
    attempt = make_attempt(runs)
    attempt.cancel.set()
    result = launch(service, attempt)
    assert (result.status, result.reason) == ("refused", "queued_launch_stopped")
    assert runs.list_runs("conversation") == []
    assert attempt.writer_rollback_observation() is True
    assert_idle(service, fleet)


@pytest.mark.parametrize("wait", ["fleet", "runtime_child"])
def test_full_capacity_waits_without_writing(runs, wait):
    service, chat, fleet = make_service(runs, [], max_live=1)
    if wait == "fleet":
        assert fleet.reserve(task="other", agent=None)
    else:
        service.runtime_capacity.max_child_executions = 0
        service.runtime_capacity._refresh_limits = lambda: None
    result = launch(service, make_attempt(runs))
    assert (result.status, result.wait_reason) == ("capacity_wait", wait)
    assert runs.list_runs("conversation") == []
    assert service.runtime_capacity.snapshot().executions == ()


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("before_commit", "refused"),
        ("after_commit", "already_accepted"),
        ("unreadable", "uncertain"),
    ],
)
def test_acceptance_exception_reconciles_the_real_commit(
    runs, monkeypatch, failure, expected
):
    service, chat, fleet = make_service(runs, [])
    attempt = make_attempt(runs)
    if failure == "before_commit":
        def explode(*args, **kwargs):
            raise RuntimeError("chain insert failed")

        monkeypatch.setattr(runs.automatic_work, "_create_chain", explode)
    else:
        accept_child = runs.accept_queued_child

        def commit_then_raise(**kwargs):
            accept_child(**kwargs)
            raise sqlite3.OperationalError("policy restore failed")

        monkeypatch.setattr(runs, "accept_queued_child", commit_then_raise)
    if failure == "unreadable":
        def unreadable(**kwargs):
            raise sqlite3.OperationalError("unreadable")

        monkeypatch.setattr(runs, "read_queued_child_attempt", unreadable)

    result = launch(service, attempt)

    assert result.status == expected
    assert result.attempt is attempt
    assert chat.calls == []
    rows = runs.list_runs("conversation")
    if failure == "before_commit":
        assert rows == []
    else:
        assert len(rows) == 1
    if failure == "after_commit":
        assert rows[0]["status"] == "error"
        assert settled_at(runs)
        assert service.settled == [("queued-run", "error")]
    elif failure == "unreadable":
        assert rows[0]["status"] == "running"
        assert settled_at(runs) is None
    assert_idle(service, fleet)


def test_thread_that_never_starts_settles_the_accepted_receipt(runs, monkeypatch):
    service, chat, fleet = make_service(runs, [])
    real_start = threading.Thread.start

    def refuse(thread):
        if thread.name.startswith("fleet-"):
            raise RuntimeError("can't start new thread")
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    result = launch(service, make_attempt(runs))
    assert (result.status, result.reason) == ("accepted", "queued_launch_not_started")
    assert runs.get_run("queued-run")["status"] == "error"
    assert settled_at(runs)
    assert service.settled == [("queued-run", "error")]
    assert_idle(service, fleet)


@pytest.mark.parametrize("case", ["stopped", "rolled back"])
def test_a_launch_that_wrote_nothing_leaves_no_failed_agent(runs, monkeypatch, case):
    service, chat, fleet = make_service(runs, [])
    attempt, freed = make_attempt(runs), []
    fleet.subscribe_availability(lambda: freed.append(True))
    if case == "stopped":
        attempt.cancel.set()
        monkeypatch.setattr(attempt.cancel, "is_set", _second_time_on())
    else:
        def refuse(*_args, on_rolled_back, **_kwargs):
            on_rolled_back()
            raise sqlite3.OperationalError("disk")

        monkeypatch.setattr(runs, "accept_queued_child", refuse)
    result = launch(service, attempt)
    assert result.status == "refused"
    assert fleet.snapshot() == []  # what the Inspector lists
    assert freed  # and the slot's release was still announced
    assert_idle(service, fleet)


def _second_time_on():
    """A Stop that lands after the launch's own first check."""
    seen = []

    def is_set():
        seen.append(True)
        return len(seen) > 1

    return is_set


def test_start_error_after_worker_entry_retains_capacity(runs, monkeypatch):
    entered, release = Event(), Event()
    real_start = threading.Thread.start

    def reply():
        entered.set()
        assert release.wait(5)
        return "late"

    def start_then_raise(thread):
        real_start(thread)
        if thread.name.startswith("fleet-"):
            assert entered.wait(5)
            raise RuntimeError("start raised after entry")

    monkeypatch.setattr(threading.Thread, "start", start_then_raise)
    service, chat, fleet = make_service(runs, [reply])
    result = launch(service, make_attempt(runs))
    assert (result.status, result.reason) == ("accepted", "queued_start_unproven")
    assert service.runtime_capacity.snapshot().child_executions == 1
    release.set()
    join_fleet_children(service)
    assert len(runs.list_runs("conversation")) == 1
    assert service.settled == [("queued-run", "cancelled")]


def _hooked(service, *hooks):
    from tldw_chatbook.Agents.hooks_v2.budgets import HookBudgetOwner
    from tldw_chatbook.Agents.hooks_v2.engine import HookEngine
    from tldw_chatbook.Agents.hooks_v2.lifecycle import HookSessionLifecycle

    engine = HookEngine(hooks, lambda *_: True, HookBudgetOwner())
    service._hooks_v2_engine = engine
    service._hooks_v2_lifecycle = HookSessionLifecycle(engine, "session")
    service._hooks_v2_session_id = "session"
    service._hooks_v2_turn_id = "queued-run"
    return engine


async def _launch_hooked(service, db):
    import asyncio

    from tldw_chatbook.Agents.activation import worker_guard

    def run():
        result = launch(service, make_attempt(db))
        join_fleet_children(service)
        return result

    return await asyncio.to_thread(worker_guard(service)(run))


@pytest.mark.asyncio
async def test_child_start_hook_can_refuse_before_anything_is_written(runs):
    from Tests.Agents.test_hooks_v2_execution import command

    service, chat, fleet = make_service(runs, [])
    engine = _hooked(
        service, command("raise SystemExit(1)", name="SubagentStart", effects=["deny"])
    )
    try:
        result = await _launch_hooked(service, runs)
    finally:
        await engine.close()
    assert (result.status, result.reason) == ("refused", "child_start_hook_refused")
    assert chat.calls == [] == runs.list_runs("conversation")
    assert_idle(service, fleet)


@pytest.mark.asyncio
async def test_child_hooks_narrow_the_budget_and_observe_the_settled_run(runs, tmp_path):
    import asyncio
    import json
    import time

    from Tests.Agents.test_hooks_v2_execution import command

    seen = tmp_path / "events.jsonl"
    record = (
        "import json,sys;from pathlib import Path;event=json.load(sys.stdin);"
        f"Path({str(seen)!r}).open('a').write(json.dumps(event)+'\\n');"
    )
    service, chat, fleet = make_service(runs, ["child result"])
    engine = _hooked(
        service,
        command(
            record + 'print(json.dumps({"version":2,"decision":"pass",'
            '"child_limits":{"tool_ids":[],"budget_caps":{"max_model_turns":3}}}))',
            name="SubagentStart", effects=["child_limits"], id="start",
        ),
        command(
            record + 'print(\'{"version":2,"decision":"pass"}\')',
            name="SubagentStop", effects=[], id="stop",
        ),
    )
    try:
        result = await _launch_hooked(service, runs)
        # The settled run is announced without holding the worker.
        deadline = time.monotonic() + 10
        while seen.read_text().count("\n") < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
    finally:
        await engine.close()
    assert result.status == "accepted"
    run = runs.get_run("queued-run")
    assert (run["status"], run["budget"]["max_model_turns"]) == ("done", 3)
    events = [json.loads(line) for line in seen.read_text().splitlines()]
    assert [event["event"] for event in events] == ["SubagentStart", "SubagentStop"]
    assert events[1]["data"]["child_run_id"] == "queued-run"
    assert_idle(service, fleet)


@pytest.mark.asyncio
async def test_hooks_observe_the_accepted_run_when_its_body_never_begins(
    runs, monkeypatch
):
    from Tests.Agents.test_hooks_v2_execution import command

    service, chat, fleet = make_service(runs, [])
    engine = _hooked(
        service,
        command(
            'print(\'{"version":2,"decision":"pass"}\')',
            name="SubagentStop", effects=[], id="stop",
        ),
    )
    stopped = []
    monkeypatch.setattr(
        service, "_install_child_stop",
        lambda child, status, parent, cancel: stopped.append((child, status, parent)),
    )

    def fail(**_kwargs):
        raise RuntimeError("no body")

    monkeypatch.setattr(service, "_run_owned", fail)
    try:
        result = await _launch_hooked(service, runs)
    finally:
        await engine.close()
    assert result.status == "accepted"
    assert stopped == [("queued-run", "error", "queued-run")]
    assert runs.get_run("queued-run")["status"] == "error"
    assert fleet.live_count() == 0


@pytest.mark.asyncio
async def test_stop_during_required_hook_preflight_prevents_dispatch(runs, tmp_path):
    import asyncio
    import time

    from Tests.Agents.test_hooks_v2_execution import command
    from tldw_chatbook.Agents.activation import worker_guard

    entered = tmp_path / "entered"
    release = tmp_path / "release"
    service, chat, fleet = make_service(runs, [])
    engine = _hooked(
        service,
        command(
            "from pathlib import Path;import time;"
            f"Path({str(entered)!r}).write_text('x');"
            f"exec({f'while not Path({str(release)!r}).exists(): time.sleep(0.01)'!r});"
            'print(\'{"version":2,"decision":"pass"}\')',
            name="SubagentStart", effects=["deny"],
        ),
    )
    attempt = make_attempt(runs)
    try:
        started = asyncio.create_task(
            asyncio.to_thread(worker_guard(service)(launch), service, attempt)
        )
        deadline = time.monotonic() + 10
        while not entered.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert entered.exists()
        attempt.cancel.set()
        release.write_text("x")
        result = await started
    finally:
        await engine.close()
    assert (result.status, result.reason) == ("refused", "queued_launch_stopped")
    assert chat.calls == [] == runs.list_runs("conversation")
    assert_idle(service, fleet)
