"""Temporary Chat Save against queued launches whose outcome is still open."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Agents.conftest import join_fleet_children
from Tests.Agents.test_fleet_runtime import FLEET_CFG, make_fleet_service
from Tests.Chat.test_console_chat_store_atomic_promotion import _store
from Tests.DB.test_queued_agent_delegation import accept
from tldw_chatbook.Agents.agent_models import AgentDefinition, RunBudget
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_queued_delegation import (
    TEMPORARY_SAVE_BLOCKED_COPY,
    QueuedChildLaunchResult,
    QueuedLaunchAttempt,
    QueuedLaunchFenced,
    QueuedLaunchIdentity,
    TemporarySaveBlocked,
    read_queued_launch_outcome,
    settle_queued_projection,
    start_queued_child,
)
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def chat(tmp_path):
    db, _service, store = _store(tmp_path)
    session = store.create_session(title="Private", ephemeral=True)
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
    with closing(AgentRunsDB(":memory:")) as runs:
        runs.automatic_work.recover(current_owner_id="owner")
        yield SimpleNamespace(db=db, store=store, session=session, runs=runs)
    db.close_connection()


def _attempt(chat):
    return QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id="queued-entry",
            run_id="queued-run",
            conversation_id="conversation",
            runtime_owner_id="owner",
            definition_id="definition",
            definition_fingerprint="fingerprint",
            owner_message_id="queued-message",
            source_parent_message_id="parent-message",
        ),
        store=chat.runs,
        session_incarnation="incarnation",
        cancel=Event(),
        save_hold=chat.store.temporary_save_fence.hold(chat.session.id),
    )


def _assert_save_refused(chat):
    with pytest.raises(TemporarySaveBlocked, match=TEMPORARY_SAVE_BLOCKED_COPY):
        chat.store.promote_ephemeral_session(chat.session.id)
    assert chat.session.ephemeral
    assert chat.session.persisted_conversation_id is None
    with chat.db.transaction() as cursor:
        assert cursor.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0


def _assert_save_works(chat):
    saved = chat.store.promote_ephemeral_session(chat.session.id)
    assert saved is not None
    assert not chat.session.ephemeral


def test_save_waits_for_a_committed_launch_until_its_projection_settles(chat):
    attempt = _attempt(chat)
    accept(chat.runs)
    _assert_save_refused(chat)

    attempt.writer_returned(rolled_back=False)
    _assert_save_refused(chat)  # the writer returned; nobody has read its outcome

    outcome = read_queued_launch_outcome(attempt)
    assert outcome.status == "already_accepted"
    _assert_save_refused(chat)  # committed, but its transcript row is not settled

    settle_queued_projection(outcome)
    _assert_save_works(chat)


def test_proved_rollback_releases_save(chat):
    attempt = _attempt(chat)
    attempt.writer_returned(rolled_back=True)
    _assert_save_refused(chat)

    assert read_queued_launch_outcome(attempt).status == "refused"
    _assert_save_works(chat)


def test_repeated_unreadable_outcome_keeps_save_fenced(chat, monkeypatch):
    attempt = _attempt(chat)
    accept(chat.runs)
    attempt.writer_returned(rolled_back=True)

    def unreadable(**_):
        raise sqlite3.OperationalError("unreadable")

    with monkeypatch.context() as patch:
        patch.setattr(chat.runs, "read_queued_child_attempt", unreadable)
        for _ in range(3):
            uncertain = read_queued_launch_outcome(attempt)
            assert uncertain.status == "uncertain"
            _assert_save_refused(chat)
            with pytest.raises(ValueError):
                settle_queued_projection(uncertain)

    settle_queued_projection(read_queued_launch_outcome(attempt))
    _assert_save_works(chat)


def test_each_hold_fences_save_on_its_own(chat):
    """A drained child does not release an unresolved attempt, or the reverse."""
    fence = chat.store.temporary_save_fence
    child, attempt = fence.hold(chat.session.id), fence.hold(chat.session.id)
    child.release()
    child.release()
    _assert_save_refused(chat)
    attempt.release()
    _assert_save_works(chat)


def test_active_save_refuses_a_new_launch(chat, monkeypatch):
    seen = []
    promote = chat.store._promote_ephemeral_session_atomically

    def during_save(*args, **kwargs):
        with pytest.raises(RuntimeError, match="save is already in progress"):
            chat.store.temporary_save_fence.hold(chat.session.id)
        seen.append(True)
        return promote(*args, **kwargs)

    monkeypatch.setattr(
        chat.store, "_promote_ephemeral_session_atomically", during_save
    )
    _assert_save_works(chat)
    assert seen == [True]
    # Saved work uses the durable store, so it has nothing to hold.
    assert chat.store.temporary_save_fence.hold(chat.session.id) is None


def test_close_is_not_blocked_and_a_late_release_spares_the_replacement(chat):
    fence, session_id = chat.store.temporary_save_fence, chat.session.id
    original = fence.hold(session_id)
    chat.store.close_session(session_id)

    chat.session = chat.store.create_session(
        title="Replacement", ephemeral=True, session_id=session_id
    )
    chat.store.append_message(
        session_id, role=ConsoleMessageRole.USER, content="hello again"
    )
    replacement = fence.hold(session_id)
    original.release()
    _assert_save_refused(chat)
    replacement.release()
    _assert_save_works(chat)


def test_refused_save_does_not_cancel_the_response_rule_source(chat, monkeypatch):
    calls = []
    monkeypatch.setattr(
        chat.store,
        "invalidate_response_rule_source",
        lambda *args: calls.append(args),
    )
    hold = chat.store.temporary_save_fence.hold(chat.session.id)
    _assert_save_refused(chat)
    assert calls == []
    hold.release()


@pytest.mark.parametrize("status", ["capacity_wait", "refused", "uncertain"])
def test_only_an_accepted_launch_can_settle_a_projection(chat, status):
    attempt = _attempt(chat)
    with pytest.raises(ValueError):
        settle_queued_projection(QueuedChildLaunchResult(status, attempt=attempt))
    _assert_save_refused(chat)


def test_launch_that_starts_after_the_first_check_still_refuses_save(chat, monkeypatch):
    holds = []
    monkeypatch.setattr(
        chat.store,
        "invalidate_response_rule_source",
        lambda *_: holds.append(chat.store.temporary_save_fence.hold(chat.session.id)),
    )
    _assert_save_refused(chat)
    assert len(holds) == 1


@pytest.mark.asyncio
async def test_save_button_explains_the_wait(chat):
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

    notices = []
    chat.store.active_session_id = chat.session.id
    screen = SimpleNamespace(
        _ensure_console_chat_store=lambda: chat.store,
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: notices.append((message, kwargs))
        ),
    )
    chat.store.temporary_save_fence.hold(chat.session.id)
    await ConsoleSessionController._promote_console_temporary_session(screen)
    assert notices == [
        (TEMPORARY_SAVE_BLOCKED_COPY, {"severity": "warning", "markup": False})
    ]
    assert chat.session.ephemeral


def _start(chat, attempt, replies, **kwargs):
    service, _model, fleet = make_fleet_service(chat.runs, [], replies, **kwargs)
    result = start_queued_child(
        service, attempt, task="work", definition=AgentDefinition(name="helper"),
        config=FLEET_CFG, api_endpoint="llama_cpp", continuation_durability="ephemeral",
    )
    return service, fleet, result


def _two_holds(chat):
    return replace(
        _attempt(chat), child_hold=chat.store.temporary_save_fence.hold(chat.session.id)
    )


def test_save_waits_for_the_running_child_after_its_projection_settles(chat):
    entered, release = Event(), Event()

    def reply():
        entered.set()
        assert release.wait(5)
        return "done"

    service, _fleet, result = _start(chat, _two_holds(chat), {"work": [reply]})
    assert result.status == "accepted"
    assert entered.wait(5)
    settle_queued_projection(result)
    _assert_save_refused(chat)
    release.set()
    join_fleet_children(service)
    _assert_save_works(chat)


def test_finished_child_still_holds_save_until_its_projection_settles(chat):
    service, _fleet, result = _start(chat, _two_holds(chat), {"work": ["done"]})
    join_fleet_children(service)
    _assert_save_refused(chat)
    settle_queued_projection(result)
    _assert_save_works(chat)


def test_launch_that_wrote_nothing_leaves_save_available(chat):
    attempt = _two_holds(chat)
    attempt.cancel.set()
    _service, _fleet, result = _start(chat, attempt, {})
    assert result.status == "refused"
    _assert_save_works(chat)


def _starting_bridge(tmp_path):
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    db = owned_agent_runs_db(tmp_path / "bridge-runs.db", client_id="t")
    return ConsoleAgentBridge(
        agent_runs_db=db, store=ConsoleChatStore(), provider_gateway=None
    ), db


def _starting_attempt(db, conversation_id="conv"):
    return QueuedLaunchAttempt(
        identity=QueuedLaunchIdentity(
            entry_id="entry", run_id="run", conversation_id=conversation_id,
            runtime_owner_id="owner", definition_id="definition",
            definition_fingerprint="fingerprint", owner_message_id="message",
            source_parent_message_id=None,
        ),
        store=db, session_incarnation="incarnation", cancel=Event(),
    )


def test_stop_all_reaches_only_this_conversations_starting_launch(tmp_path):
    bridge, db = _starting_bridge(tmp_path)
    mine, other = _starting_attempt(db), _starting_attempt(db, "other")
    with bridge.starting_launches.register(mine), bridge.starting_launches.register(other):
        assert bridge.cancel_all_subagents("conv") == 1
        assert mine.cancel.is_set() and not other.cancel.is_set()
        # A second press has nothing new to stop.
        assert bridge.cancel_all_subagents("conv") == 0
    assert bridge.cancel_all_subagents("other") == 0
    assert not other.cancel.is_set()


def test_close_refuses_a_new_launch_and_waits_for_a_starting_one(tmp_path):
    import asyncio

    bridge, db = _starting_bridge(tmp_path)

    async def close():
        with bridge.starting_launches.register(_starting_attempt(db)):
            assert bridge.fence_fleet("conv", generation=1)
            waiter = asyncio.create_task(bridge.await_fleet_terminal("conv"))
            await asyncio.sleep(0)
            assert not waiter.done()
            assert not bridge.release_fleet_fence("conv", generation=1)
            with pytest.raises(QueuedLaunchFenced):
                with bridge.starting_launches.register(_starting_attempt(db)):
                    pytest.fail("a closing conversation admitted a launch")
        assert await asyncio.wait_for(waiter, 5)
        assert bridge.release_fleet_fence("conv", generation=1)

    asyncio.run(close())
    with bridge.starting_launches.register(_starting_attempt(db)):
        pass


# --- launching through the bridge's shared preparation ---------------------


class _DelegationGateway:
    """Blocks the main model until released and records every request."""

    def __init__(self, child_gate=None):
        self.main_entered, self.release_main = Event(), Event()
        self.child_entered, self.child_gate = Event(), child_gate
        self.main_requests, self.child_requests = [], []

    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        import asyncio

        from Tests.Agents.test_agent_service import SUBAGENT_PROMPT_PREFIX

        wait = asyncio.get_running_loop().run_in_executor
        if str(messages[0].get("content", "")).startswith(SUBAGENT_PROMPT_PREFIX):
            self.child_requests.append([dict(row) for row in messages])
            self.child_entered.set()
            if self.child_gate is not None:
                await wait(None, self.child_gate.wait, 10)
            yield "child result"
            return
        self.main_requests.append([dict(row) for row in messages])
        self.main_entered.set()
        await wait(None, self.release_main.wait, 10)
        yield "main answer"


REVIEWER = AgentDefinition(name="reviewer", instructions="Cite every source.")


@pytest.fixture
def console(tmp_path):
    from Tests.Chat import test_console_agent_bridge as helpers

    gateway = _DelegationGateway()
    bridge, db, store, session, assistant_id = helpers._bridge_with_gateway(
        tmp_path / "bridge", gateway
    )
    db.automatic_work.recover(current_owner_id="owner")
    yield SimpleNamespace(
        helpers=helpers, gateway=gateway, bridge=bridge, db=db, store=store,
        session=session, assistant_id=assistant_id,
    )
    gateway.release_main.set()
    if gateway.child_gate is not None:
        gateway.child_gate.set()
    helpers._join_fleet_threads()


def _delegate(console, attempt=None, **over):
    kwargs = dict(
        task="review the parser",
        definition=REVIEWER,
        session_id=console.session.id,
        resolution=console.helpers._test_resolution(),
        model="test-model",
        still_current=lambda: True,
    )
    kwargs.update(over)
    return console.bridge.launch_queued_child(
        attempt or _starting_attempt(console.db, "conv-1"), **kwargs
    )


def test_queued_child_preparation_preserves_primary_generation_and_service(console):
    from concurrent.futures import ThreadPoolExecutor

    bridge, gateway = console.bridge, console.gateway
    with ThreadPoolExecutor(1) as pool:
        main = pool.submit(
            console.helpers._run, bridge, console.store, console.session,
            console.assistant_id,
        )
        assert gateway.main_entered.wait(10)
        service = bridge._fleet_services["conv-1"]
        inflight = set(bridge._inflight_turn_message_ids)
        live = {key: row.status for key, row in bridge._live["conv-1"].items()}

        result = _delegate(console)
        console.helpers._join_fleet_threads()

        assert (result.status, result.reason) == ("accepted", "")
        assert bridge._fleet_services["conv-1"] is service
        assert bridge._inflight_turn_message_ids == inflight
        assert {
            key: bridge._live["conv-1"][key].status for key in live
        } == live
        gateway.release_main.set()
        outcome = main.result(10)
    assert (outcome.status, outcome.final_text) == ("done", "main answer")
    assert console.store.get_message(console.assistant_id).content == "main answer"
    assert len(gateway.main_requests) == 1
    run = console.db.get_run("run")
    assert (run["status"], run["result"], run["parent_run_id"]) == (
        "done", "child result", None,
    )


def test_bridge_launch_sends_only_the_task_and_named_instructions(console):
    result = _delegate(console)
    console.helpers._join_fleet_threads()

    assert result.status == "accepted"
    assert console.gateway.main_requests == []
    [request] = console.gateway.child_requests
    assert [row["content"] for row in request if row["role"] == "user"] == [
        "review the parser"
    ]
    assert "Cite every source." in str(request)
    # Nothing was appended to the chat, and no generation was started for it.
    assert [row.content for row in console.store.messages_for_session(console.session.id)] == [
        "hi", "",
    ]


@pytest.mark.parametrize(
    ("setting", "value"),
    [("max_live_subagents", 1), ("subagents_outlive_turn", False)],
)
def test_launch_refuses_before_acceptance_when_background_agents_are_off(
    console, monkeypatch, setting, value
):
    from tldw_chatbook.Agents import agent_service

    original = agent_service._setting
    monkeypatch.setattr(
        agent_service, "_setting",
        lambda key, default: value if key == setting else original(key, default),
    )
    result = _delegate(console)
    assert (result.status, result.reason) == ("refused", "background_agents_off")
    assert console.db.get_run("run") is None
    assert console.gateway.child_requests == []


def test_the_helper_limit_of_a_reply_does_not_stop_a_picked_agent(console):
    """TASK-659's limit counts a reply's own launches; the user made this one."""
    result = _delegate(console, run_budget=RunBudget(max_subagents=0))
    console.helpers._join_fleet_threads()

    assert (result.status, result.reason) == ("accepted", "")
    assert len(console.gateway.child_requests) == 1


def test_launch_rechecks_the_claim_after_preparation(console):
    checks = []

    def still_current():
        checks.append(bool(console.bridge.starting_launches.services("conv-1")))
        return False

    result = _delegate(console, still_current=still_current)
    # The recheck runs once the child is reachable by Stop All and close.
    assert checks == [True]
    assert (result.status, result.reason) == ("refused", "queued_claim_changed")
    assert console.db.get_run("run") is None
    assert console.gateway.child_requests == []


def test_preparation_failure_is_a_refusal_that_writes_nothing(console, monkeypatch):
    monkeypatch.setattr(
        console.bridge, "_conversation_fleet_coordinator",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("broken")),
    )
    attempt = _starting_attempt(console.db, "conv-1")
    result = _delegate(console, attempt)
    assert (result.status, result.reason) == ("refused", "queued_launch_failed")
    assert attempt.writer_rollback_observation() is True
    assert not console.bridge.starting_launches.any("conv-1")
    assert console.db.get_run("run") is None


def test_stop_all_cancels_committed_queued_child_before_handle_attachment(
    console, monkeypatch
):
    attempt = _starting_attempt(console.db, "conv-1")
    accept_queued_child = console.db.accept_queued_child

    def commit_then_stop(**kwargs):
        accepted = accept_queued_child(**kwargs)
        console.bridge.cancel_all_subagents("conv-1")
        return accepted

    monkeypatch.setattr(console.db, "accept_queued_child", commit_then_stop)
    result = _delegate(console, attempt)
    console.helpers._join_fleet_threads()
    assert result.status == "accepted"
    assert console.db.get_run("run")["status"] == "cancelled"
    assert console.gateway.child_requests == []
    assert not console.bridge._fleet_has_live_children("conv-1")


def test_stop_all_reaches_the_child_after_its_launch_returns(console):
    console.gateway.child_gate = Event()
    assert _delegate(console).status == "accepted"
    assert console.gateway.child_entered.wait(10)
    assert console.bridge._fleet_has_live_children("conv-1")
    assert console.bridge.cancel_all_subagents("conv-1") == 1
    console.gateway.child_gate.set()
    console.helpers._join_fleet_threads()
    assert console.db.get_run("run")["status"] == "cancelled"
    assert not console.bridge._fleet_has_live_children("conv-1")


def test_unstarted_queued_child_leaves_a_siblings_settlement_count_alone(
    console, monkeypatch
):
    """A launch that never entered its worker must not count itself out."""
    console.gateway.child_gate = Event()
    assert _delegate(console).status == "accepted"
    assert console.gateway.child_entered.wait(10)
    drained = []
    console.bridge.on_fleet_drained("test", drained.append)

    second = _starting_attempt(console.db, "conv-1")
    second = replace(second, identity=replace(
        second.identity, entry_id="entry-2", run_id="run-2"
    ))
    accept_queued_child = console.db.accept_queued_child

    def commit_then_stop(**kwargs):
        accepted = accept_queued_child(**kwargs)
        second.cancel.set()
        return accepted

    monkeypatch.setattr(console.db, "accept_queued_child", commit_then_stop)
    assert _delegate(console, second).status == "accepted"
    assert console.db.get_run("run-2")["status"] == "cancelled"
    assert drained == []
    console.gateway.child_gate.set()
    console.helpers._join_fleet_threads()
    assert [sorted(child.run_id for child in event.children) for event in drained] == [
        ["run", "run-2"]
    ]


@pytest.mark.parametrize("decision", ["proceed", "cancel"])
def test_project_instructions_need_consent_before_acceptance(
    console, tmp_path, decision
):
    from tldw_chatbook.Agents.project_instruction_resolver import (
        InstructionSource,
        StartupInstructionCandidate,
    )

    seen = []

    def confirm(snapshot):
        seen.append(console.db.get_run("run"))
        return decision

    result = _delegate(
        console,
        resolution=console.helpers._native_resolution(),
        startup_instruction_candidate=StartupInstructionCandidate(
            binding_id="b", binding_root=tmp_path, locator_fingerprint="f" * 64,
            dispatch_started_wall_ns=1, outcomes=(),
            source=InstructionSource(
                canonical_path=tmp_path / "AGENTS.md", relative_path="AGENTS.md",
                scope=".", kind="standard", body="WORKSPACE_RULE", byte_count=14,
                digest="a" * 64,
            ),
        ),
        confirm_project_instruction_dispatch=confirm,
    )
    console.helpers._join_fleet_threads()
    assert seen == [None]
    if decision == "proceed":
        assert result.status == "accepted"
        assert "WORKSPACE_RULE" in str(console.gateway.child_requests)
    else:
        assert (result.status, result.reason) == (
            "refused", "project_instructions_declined",
        )
        assert console.db.get_run("run") is None
        assert console.gateway.child_requests == []
