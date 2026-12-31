"""The Console's own entry point for one claimed, user-delegated queue entry."""

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.console_close_helpers import close_controller_session
from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_agent_bridge import _join_fleet_threads
from Tests.Chat.test_console_local_review_hook import _FakeService
from Tests.Chat.test_console_queued_delegation import _DelegationGateway
from Tests.console_provider_doubles import persisted_console_store
from tldw_chatbook.Agents.agent_models import AgentDefinition
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleMessageRole,
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.Chat.console_dispatch_checkpoint import (
    ConsoleEgressClass,
    ConsoleResolvedDestination,
)
from tldw_chatbook.Chat.console_prompt_queue import PromptQueuePauseReason
from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
    _AUTHORIZATION_KEY,
    QueueGenerationAuthorization,
    _PromptChain,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution
from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest
from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.asyncio,
    pytest.mark.usefixtures("shut_down_console_controllers"),
]

REVIEWER = AgentDefinition(name="reviewer", instructions="Cite every source.")


class _Gateway(_DelegationGateway):
    """The delegation gateway, plus the readiness check a controller makes."""

    ready = True
    on_resolve = None
    reasoning_replay = None

    async def resolve_for_send(self, selection):
        if self.on_resolve is not None:
            await self.on_resolve()
        return ConsoleProviderResolution(
            ready=self.ready, provider="llama_cpp", model="test-model",
            base_url="http://127.0.0.1:9099", visible_copy="",
            resolved_destination=ConsoleResolvedDestination(
                provider="llama_cpp", model="test-model",
                endpoint_identity="http://127.0.0.1:9099",
                egress_class=ConsoleEgressClass.ON_DEVICE,
            ),
            reasoning_replay=self.reasoning_replay,
        )


@pytest.fixture(params=["saved"])
def rig(tmp_path, request):
    temporary = request.param == "temporary"
    gateway = _Gateway()
    store = persisted_console_store(database_path=tmp_path / "chacha.sqlite")
    with closing(owned_agent_runs_db(tmp_path / "runs.db", client_id="t")) as db:
        bridge = ConsoleAgentBridge(
            agent_runs_db=db, store=store, provider_gateway=gateway
        )
        controller = ConsoleChatController(
            store=store, provider_gateway=gateway, provider="llama_cpp",
            model="test-model", agent_bridge=bridge, agent_runtime_enabled=True,
        )
        db.automatic_work.recover(
            current_owner_id=controller._fleet_wake.runtime_owner_id
        )
        session = store.create_session(title="Research", ephemeral=temporary)
        store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="an earlier question",
            persist=not temporary,
        )
        yield SimpleNamespace(
            gateway=gateway, store=store, db=db, bridge=bridge,
            controller=controller, session=session,
            definition_id=db.create_agent_definition(REVIEWER),
        )
        if gateway.child_gate is not None:
            gateway.child_gate.set()
        _join_fleet_threads()


def _claim(rig, text="review the parser", **over):
    """Queue one named prompt and claim it, as the queue's drain does."""
    controller, session_id = rig.controller, rig.session.id
    registry = controller.prompt_queue_registry
    registry.begin_chain(
        session_id,
        context_epoch=rig.store.conversation_context_epoch(session_id),
        expected_revision=registry.snapshot(session_id).revision,
    )
    entry_id = registry.allocate_entry_id()
    admitted = registry.admit(
        session_id, text=text,
        expected_revision=registry.snapshot(session_id).revision,
        custody_request=ConsoleTurnCustodyRequest(
            turn_id=entry_id, session_id=session_id, draft=text,
            configuration=controller.resolve_turn_configuration_snapshot(session_id),
            target_definition_id=rig.definition_id, **over,
        ),
        _target_display_name="reviewer",
    )
    assert admitted.applied, admitted
    claim = registry.claim_next(
        session_id, expected_revision=registry.snapshot(session_id).revision
    ).claim
    coordinator = controller.prompt_queue_coordinator
    coordinator._chains[session_id] = _PromptChain(current_entry_id=entry_id)
    return dict(
        session_id=session_id, claim=claim,
        authorization=QueueGenerationAuthorization(
            coordinator, session_id, _key=_AUTHORIZATION_KEY
        ),
    )


def _rows(db):
    with db.connection() as conn:
        return {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
            for table in ("agent_runs", "automatic_work_chains")
        }


def _assert_refused(rig, result, reason):
    assert (result.status, result.reason) == ("refused", reason)
    assert rig.gateway.child_requests == [] and rig.gateway.main_requests == []
    assert set(_rows(rig.db).values()) == {0}
    assert not rig.bridge.starting_launches.any(
        rig.controller._agent_conversation_id(rig.session.id)
    )
    # Save, Stop All and close have nothing left to wait for.
    rig.store.temporary_save_fence.require_unheld(rig.session)


async def _finish():
    await asyncio.to_thread(_join_fleet_threads)


async def test_saved_chat_entry_starts_its_named_agent(rig):
    before = [row.id for row in rig.store.messages_for_session(rig.session.id)]
    claimed = _claim(rig)
    result = await rig.controller.submit_queued_agent(**claimed)
    await _finish()

    assert (result.status, result.reason) == ("accepted", "")
    [request] = rig.gateway.child_requests
    assert [row["content"] for row in request if row["role"] == "user"] == [
        "review the parser"
    ]
    assert "Cite every source." in str(request)
    assert "an earlier question" not in str(request)
    assert rig.gateway.main_requests == []
    receipt = result.receipt
    leaf = rig.store.get_message(rig.store.active_leaf(rig.session.id))
    assert receipt.entry_id == claimed["claim"].prompt.entry_id
    assert receipt.conversation_id == rig.session.persisted_conversation_id
    assert receipt.source_parent_message_id == leaf.persisted_message_id
    assert receipt.definition_id == rig.definition_id
    assert rig.db.get_run(receipt.run_id)["status"] == "done"
    assert [row.id for row in rig.store.messages_for_session(rig.session.id)] == before


async def test_no_agent_starts_from_a_copy_another_window_moved_on(rig):
    """Its request could never be added after the message shown here."""
    conversation = rig.session.persisted_conversation_id
    db = rig.store.persistence.db
    newer = db.add_message(
        {"conversation_id": conversation, "sender": "user", "content": "elsewhere"}
    )
    db.set_conversation_active_leaf(conversation, newer)
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    _assert_refused(rig, result, "chat_moved_on")


async def test_a_launch_waits_for_the_start_up_audit(rig, monkeypatch):
    """Until the audit has claimed the store, an acceptance would be refused."""
    from tldw_chatbook.Chat import console_queued_delegation as delegation

    order, read = [], delegation._read_definition

    async def audited():
        order.append("audit")
        return True

    def reading(*args):
        order.append("agent")
        return read(*args)

    monkeypatch.setattr(rig.controller._fleet_wake, "wait_for_recovery", audited)
    monkeypatch.setattr(delegation, "_read_definition", reading)
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    assert result.status == "accepted" and order[0] == "audit"


@pytest.mark.parametrize("rig", ["saved", "temporary"], indirect=True)
async def test_no_agent_starts_after_a_failed_start_up_audit(rig, monkeypatch):
    """Its result could not be delivered, and hooks would have run for nothing."""
    async def failed():
        return False

    monkeypatch.setattr(rig.controller._fleet_wake, "wait_for_recovery", failed)
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    assert (result.status, result.reason) == ("refused", "recovery_incomplete")
    assert rig.db.list_runs(rig.session.id) == []


@pytest.mark.parametrize("rig", ["temporary"], indirect=True)
async def test_a_chat_saved_during_the_audit_is_refused_as_being_saved(rig, monkeypatch):
    """The launch began under the Temporary Chat's id, and so did any Stop."""
    async def saved_meanwhile():
        rig.store.promote_ephemeral_session(rig.session.id)
        return True

    monkeypatch.setattr(
        rig.controller._fleet_wake, "wait_for_recovery", saved_meanwhile
    )
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    assert (result.status, result.reason) == ("refused", "chat_saving")
    assert rig.gateway.child_requests == []


async def test_an_agents_tools_are_not_remembered_as_mains(rig, monkeypatch):
    """What Main is shown as sending next is Main's own tool list."""
    remembered = []
    monkeypatch.setattr(
        rig.bridge, "_remember_tool_surface", lambda *a, **k: remembered.append(a)
    )
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    assert result.status == "accepted" and remembered == []


async def test_child_gets_the_sessions_tools(rig):
    """Nothing is offered on trust: the same composition as a reply is used."""
    from tldw_chatbook.Chat import console_provider_composition as composition

    seen = []
    compose = composition.compose_turn_tools

    async def spy(*args, **kwargs):
        tools = await compose(*args, **kwargs)
        seen.append(tools)
        return tools

    composition.compose_turn_tools = spy
    try:
        result = await rig.controller.submit_queued_agent(**_claim(rig))
    finally:
        composition.compose_turn_tools = compose
    await _finish()
    assert result.status == "accepted"
    [tools] = seen
    assert tools.bridge["builtin_gate"] is not None
    assert tools.bridge["review_tool_calls"] is not None
    assert "calculator" in str(rig.gateway.child_requests)
    assert "new_chat" in str(rig.gateway.child_requests)


@pytest.mark.parametrize(
    ("policy", "mode"), [("auto", "current"), ("include", "all"), ("exclude", "off")]
)
async def test_child_follows_the_chats_thinking_history(
    rig, monkeypatch, policy, mode
):
    """As a helper of Main in the same chat does, on the chat's own model."""
    modes, compose = [], AgentService._compose_native_child

    def spy(*args, **kwargs):
        composed = compose(*args, **kwargs)
        modes.append(composed[0]["config"].reasoning_replay.mode)
        return composed

    monkeypatch.setattr(AgentService, "_compose_native_child", spy)
    rig.gateway.reasoning_replay = ReasoningReplayPolicy("current", "default")
    rig.store.set_session_thinking_history_policy(rig.session.id, policy)

    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()

    assert result.status == "accepted" and modes == [mode]


async def test_child_gets_no_more_tools_than_a_limited_chat(rig):
    """Full agent tools are off: naming an agent does not turn them on.

    Nor does a sibling still at work, which does widen a Main turn.
    """
    rig.bridge._light_tool_surface = lambda: True
    rig.gateway.child_gate = Event()
    results = []
    for text in ("first task", "second task"):
        claimed = _claim(rig, text)
        results.append(await rig.controller.submit_queued_agent(**claimed))
        _settle_claim(rig, claimed)
    assert [result.status for result in results] == ["accepted", "accepted"]
    rig.gateway.child_gate.set()
    await _finish()
    for result in results:
        assert rig.db.get_run(result.receipt.run_id)["status"] == "done"
    assert len(rig.gateway.child_requests) == 2
    for request in map(str, rig.gateway.child_requests):
        assert "calculator" in request
        for name in ("new_chat", "fork_chat", "web_fetch", "spawn_subagent"):
            assert name not in request


async def _template_request(rig, *tools):
    """What an agent with its own tool list is offered in a limited chat."""
    rig.bridge._light_tool_surface = lambda: True
    bind_app(rig.controller, SimpleNamespace(unified_mcp_service=_FakeService()))
    rig.db.update_agent_definition(
        rig.definition_id, replace(REVIEWER, tool_allowlist=tools)
    )
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    assert result.status == "accepted", result
    [request] = map(str, rig.gateway.child_requests)
    return request


async def test_agent_with_its_own_tool_list_gets_exactly_that_list(rig):
    """A template's tools do not depend on the chat's Full agent tools switch."""
    request = await _template_request(rig, "web_fetch")
    assert "web_fetch" in request
    for name in (
        "calculator", "web_search", "new_chat", "fork_chat", "spawn_subagent",
        "run_skill_script", "install_skill", "find_tools", "load_tools",
    ):
        assert name not in request, name


async def test_tool_switched_off_for_the_chat_stays_off_for_a_template(rig):
    """The chat's own Off is the user's choice, not the default small set."""
    rig.store.set_tool_overrides(
        rig.session.id,
        ConsoleSessionToolOverrides(
            disabled_tools=frozenset({"local:web_fetch"}),
            read_status=ToolOverrideReadStatus.VALID,
        ),
    )
    request = await _template_request(rig, "web_fetch", "calculator")
    assert "calculator" in request and "web_fetch" not in request


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("deleted", "definition_unavailable"),
        ("disabled", "definition_unavailable"),
        ("runtime_off", "agent_runtime_off"),
        ("not_ready", "provider_unavailable"),
        ("emergency_stop", "emergency_stop"),
    ],
)
async def test_unavailable_entry_is_refused_before_acceptance(
    rig, monkeypatch, change, reason
):
    claimed = _claim(rig)
    if change == "deleted":
        rig.db.soft_delete_agent_definition(rig.definition_id)
    elif change == "disabled":
        rig.db.update_agent_definition(
            rig.definition_id, replace(REVIEWER, enabled=False)
        )
    elif change == "runtime_off":
        monkeypatch.setattr(
            type(rig.controller), "_agent_dispatch_is_eligible",
            lambda *a, **k: False,
        )
    elif change == "not_ready":
        rig.gateway.ready = False
    else:
        from tldw_chatbook.Chat import console_automatic_submission

        async def held():
            return "Stopped."

        monkeypatch.setattr(
            console_automatic_submission, "emergency_stop_turn_refusal", held
        )
    _assert_refused(rig, await rig.controller.submit_queued_agent(**claimed), reason)


async def test_task_that_calls_a_skill_is_refused(rig, monkeypatch):
    """A child cannot run skills, and Main must not run it instead."""
    claimed = _claim(rig, "$summarize the parser")
    prompt = claimed["claim"].prompt
    request = prompt.custody_request
    maximum = dict(request.configuration.skill_context_maximum)
    maximum["available_skills"] = ({"name": "summarize"},)
    object.__setattr__(
        prompt, "custody_request",
        replace(request, configuration=replace(
            request.configuration, skill_context_maximum=maximum
        )),
    )
    _assert_refused(
        rig, await rig.controller.submit_queued_agent(**claimed),
        "skill_task_unsupported",
    )


async def test_tools_left_to_read_later_are_refused_once_their_source_changed(
    rig, monkeypatch
):
    """Settings saved after queueing must not widen what the agent gets."""
    claimed = _claim(rig)
    prompt = claimed["claim"].prompt
    request = prompt.custody_request
    object.__setattr__(
        prompt, "custody_request",
        replace(request, configuration=replace(
            request.configuration, mcp_capture_pending=True
        )),
    )
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_configuration_preparation"
        ".original_mcp_capture_matches",
        lambda *a, **k: False,
    )
    _assert_refused(
        rig, await rig.controller.submit_queued_agent(**claimed),
        "queued_sources_changed",
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("claim_returned", "queued_claim_changed"),
        ("definition_changed", "queued_claim_changed"),
        ("path_changed", "queued_claim_changed"),
        ("stop_all", "queued_launch_stopped"),
        ("closed", "queued_claim_changed"),
        ("replaced", "queued_claim_changed"),
    ],
)
async def test_changes_while_preparing_prevent_acceptance(rig, change, reason):
    """The provider check is one of the waits a user can act during."""
    claimed = _claim(rig)
    session_id = rig.session.id
    entry_id = claimed["claim"].prompt.entry_id
    conversation_id = rig.controller._agent_conversation_id(session_id)

    async def act():
        rig.gateway.on_resolve = None
        if change == "claim_returned":
            rig.controller.prompt_queue_coordinator._return_claim(
                session_id, entry_id, PromptQueuePauseReason.DISPATCH_REFUSED
            )
        elif change == "definition_changed":
            rig.db.update_agent_definition(
                rig.definition_id, replace(REVIEWER, instructions="Be brief.")
            )
        elif change == "path_changed":
            rig.store.append_message(
                session_id, role=ConsoleMessageRole.ASSISTANT, content="late reply"
            )
        elif change == "stop_all":
            assert rig.bridge.cancel_all_subagents(conversation_id) == 1
        else:
            rig.store.close_session(session_id)
            if change == "replaced":
                rig.store.create_session(title="New", session_id=session_id)

    rig.gateway.on_resolve = act
    _assert_refused(rig, await rig.controller.submit_queued_agent(**claimed), reason)


async def test_close_stops_a_launch_that_is_still_preparing(rig):
    claimed = _claim(rig)
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold():
        entered.set()
        await release.wait()

    rig.gateway.on_resolve = hold
    launch = asyncio.create_task(rig.controller.submit_queued_agent(**claimed))
    await asyncio.wait_for(entered.wait(), 10)
    close_controller_session(rig.controller, rig.session.id)
    release.set()
    _assert_refused(
        rig, await asyncio.wait_for(launch, 10), "queued_launch_stopped"
    )


async def test_cancelled_caller_stops_the_launch_and_frees_it(rig):
    claimed = _claim(rig)
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold():
        entered.set()
        await release.wait()

    rig.gateway.on_resolve = hold
    launch = asyncio.create_task(rig.controller.submit_queued_agent(**claimed))
    await asyncio.wait_for(entered.wait(), 10)
    launch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await launch
    release.set()
    await asyncio.gather(*rig.controller._maintenance_background)
    assert set(_rows(rig.db).values()) == {0}
    assert rig.gateway.child_requests == []
    assert not rig.bridge.starting_launches.any(
        rig.controller._agent_conversation_id(rig.session.id)
    )


# --- Temporary Chats -------------------------------------------------------

temporary = pytest.mark.parametrize("rig", ["temporary"], indirect=True)


async def test_stop_all_before_the_launch_is_registered_still_counts(rig, monkeypatch):
    """Reading the named agent is the first wait, before there is an attempt."""
    from tldw_chatbook.Chat import console_queued_delegation as delegation

    claimed, read = _claim(rig), delegation._read_definition
    conversation_id = rig.controller._agent_conversation_id(rig.session.id)

    def stopped_meanwhile(*args):
        monkeypatch.setattr(delegation, "_read_definition", read)
        rig.bridge.cancel_all_subagents(conversation_id)
        return read(*args)

    monkeypatch.setattr(delegation, "_read_definition", stopped_meanwhile)
    _assert_refused(
        rig, await rig.controller.submit_queued_agent(**claimed),
        "queued_launch_stopped",
    )


@temporary
async def test_a_chat_saved_just_before_the_hold_is_refused_as_being_saved(
    rig, monkeypatch
):
    """A saved chat needs no hold, but this launch still names the temporary one."""
    claimed, fence = _claim(rig), rig.store.temporary_save_fence
    hold = fence.hold

    def saved_first(session_id):
        if rig.session.ephemeral:
            rig.store.promote_ephemeral_session(session_id)
        return hold(session_id)

    monkeypatch.setattr(fence, "hold", saved_first)
    result = await rig.controller.submit_queued_agent(**claimed)
    assert (result.status, result.reason) == ("refused", "chat_saving")
    assert rig.gateway.child_requests == []


@temporary
async def test_a_chat_saved_as_the_launch_reads_its_id_is_refused_as_being_saved(
    rig, monkeypatch
):
    """Trying again is enough, so the user is not told to reopen the chat."""
    claimed, read = _claim(rig), rig.controller._agent_conversation_id

    def saved_after(session_id):
        conversation_id = read(session_id)
        if rig.session.ephemeral:
            rig.store.promote_ephemeral_session(session_id)
        return conversation_id

    monkeypatch.setattr(rig.controller, "_agent_conversation_id", saved_after)
    result = await rig.controller.submit_queued_agent(**claimed)
    assert (result.status, result.reason) == ("refused", "chat_saving")
    assert rig.gateway.child_requests == []


@temporary
async def test_refused_second_save_hold_releases_the_first(rig, monkeypatch):
    claimed, fence = _claim(rig), rig.store.temporary_save_fence
    hold, taken = fence.hold, []

    def once(session_id):
        if taken:
            raise RuntimeError("save in progress")
        taken.append(hold(session_id))
        return taken[0]

    monkeypatch.setattr(fence, "hold", once)
    _assert_refused(
        rig, await rig.controller.submit_queued_agent(**claimed), "chat_saving"
    )


@temporary
async def test_cancelled_launch_leaves_the_verdict_to_its_running_worker(rig):
    """Only the worker knows whether it accepted, so nobody else may say so."""
    entered, release, attempts = Event(), Event(), []
    launch = rig.bridge.launch_queued_child

    def gated(*, attempt, **kwargs):
        attempts.append(attempt)
        entered.set()
        assert release.wait(30)
        return launch(attempt=attempt, **kwargs)

    rig.bridge.launch_queued_child = gated
    caller = asyncio.ensure_future(rig.controller.submit_queued_agent(**_claim(rig)))
    assert await asyncio.to_thread(entered.wait, 30)
    [task] = [
        t for t in asyncio.all_tasks()
        if getattr(t.get_coro(), "__name__", "") == "_launch_claimed"
    ]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    [attempt] = attempts
    try:
        assert attempt.writer_rollback_observation() is None
        assert attempt.cancel.is_set()
        with pytest.raises(RuntimeError):
            rig.store.temporary_save_fence.require_unheld(rig.session)
    finally:
        release.set()
    async with asyncio.timeout(30):
        while attempt.writer_rollback_observation() is None:
            await asyncio.sleep(0.01)
    await _finish()
    assert rig.gateway.child_requests == []
    rig.store.temporary_save_fence.require_unheld(rig.session)


@temporary
async def test_temporary_entry_writes_no_saved_run(rig):
    settled = []
    rig.bridge.on_fleet_child_settled("test", settled.append)
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    assert (result.status, result.reason) == ("accepted", "")
    assert set(_rows(rig.db).values()) == {0}
    store = result.attempt.store
    assert store is not rig.db and store.is_memory_db
    run = store.get_run(result.receipt.run_id)
    assert (run["status"], run["result"]) == ("done", "child result")
    assert result.receipt.conversation_id == rig.session.id
    assert result.receipt.source_parent_message_id == rig.store.active_leaf(
        rig.session.id
    )
    # Saved-chat completion consumers read the saved run store.
    assert settled == []


def _settle_claim(rig, claimed):
    registry = rig.controller.prompt_queue_registry
    assert registry.settle_claim(
        rig.session.id, entry_id=claimed["claim"].prompt.entry_id,
        expected_revision=registry.snapshot(rig.session.id).revision,
    ).applied


@temporary
async def test_temporary_chat_keeps_one_private_store_until_it_closes(rig):
    claimed = _claim(rig)
    first = await rig.controller.submit_queued_agent(**claimed)
    await _finish()
    _settle_claim(rig, claimed)
    second = await rig.controller.submit_queued_agent(**_claim(rig))
    await _finish()
    private = first.attempt.store
    assert second.attempt.store is private

    # The runtime closes in this order: fence, drain, then release.
    impact = rig.controller.lifecycle_impact(session_id=rig.session.id)
    ticket = rig.controller.begin_session_close(
        rig.session.id, expected_revision=impact.revision
    )
    assert private.get_run(first.receipt.run_id) is not None
    rig.controller.finalize_session_close(ticket)
    assert rig.bridge.release_fleet_fence(
        rig.session.id, generation=ticket.generation
    )
    with pytest.raises(sqlite3.ProgrammingError):
        private.get_run(first.receipt.run_id)


@temporary
async def test_temporary_save_waits_for_the_running_agent(rig):
    from tldw_chatbook.Chat.console_queued_delegation import (
        TemporarySaveBlocked,
        settle_queued_projection,
    )

    rig.gateway.child_gate = Event()
    result = await rig.controller.submit_queued_agent(**_claim(rig))
    assert result.status == "accepted"
    settle_queued_projection(result)
    with pytest.raises(TemporarySaveBlocked):
        rig.store.temporary_save_fence.require_unheld(rig.session)
    rig.gateway.child_gate.set()
    await _finish()
    rig.store.temporary_save_fence.require_unheld(rig.session)
