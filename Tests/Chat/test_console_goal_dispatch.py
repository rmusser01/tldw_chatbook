"""Real native provider requests require committed goal authority and fresh history."""

import importlib
import sqlite3

import pytest
from Tests.Chat.console_controller_factory import bind_runtime_app, bound_app

pytestmark = pytest.mark.bootstrap_profile

from Tests.Chat.test_goal_conversation_provisioning import service
from Tests.Chat.test_goal_conversation_provisioning import stores as _stores_fixture

stores = _stores_fixture
from Tests.Chat.test_automatic_provider_budget import resolution, response
from Tests.console_provider_doubles import until_provider_starts
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_project_instructions import (
    ProjectInstructionControlState,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway


def goal_module():
    spec = importlib.util.find_spec("tldw_chatbook.Chat.console_goal_runs")
    assert spec is not None, "native goal coordinator missing"
    return importlib.import_module(spec.name)


def build_goal_rig(stores, monkeypatch, provider=None, *, resolved=None, app=None):
    """``app``: the app the runtime runs on (its stores are set here)."""
    mod = goal_module()
    runs, persistence, registry, req = stores
    monkeypatch.setenv("TLDW_AGENTS_GOAL_RUNS_ENABLED", "true")
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "false")
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return provider(**kwargs) if provider else response()

    gateway = ConsoleProviderGateway(chat_api_call_fn=generate)

    async def resolve(_selection):
        return resolved or resolution()

    gateway.resolve_for_send = resolve
    req = req.model_copy(
        update={"provider": mod.goal_provider_ref(resolved or resolution())}
    )
    owner = service((runs, persistence, registry, req))
    goal = owner.create(req, launch_id="start")
    store = ConsoleChatStore(persistence=persistence)
    session = store.create_session(
        session_id=goal.conversation_id,
        workspace_id="workspace",
        project_instruction_state=ProjectInstructionControlState.legacy_disabled(),
    )
    session.persisted_conversation_id = goal.conversation_id
    bridge = ConsoleAgentBridge(
        agent_runs_db=runs, store=store, provider_gateway=gateway
    )
    from types import SimpleNamespace

    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    if app is None:
        app = SimpleNamespace(app_config={})
    app.workspace_registry_service = registry
    app.chachanotes_db = persistence.db
    app.local_chat_conversation_service = ChatConversationService(persistence.db)
    runtime = ConsoleRuntime(app)
    runs._goal_test_runtimes = [*getattr(runs, "_goal_test_runtimes", ()), runtime]
    runtime._chat_store = store
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=True,
    )
    runtime.set_agent_bridge(bridge)
    controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    coordinator = mod.ConsoleGoalCoordinator(controller, owner)
    controller._goal_coordinator = coordinator
    coordinator.bind_runtime_submitter(runtime._submit_goal_iteration)
    return goal, store, session, controller, coordinator, gateway, calls


@pytest.mark.asyncio
async def test_goal_native_dispatch_is_automatic_fresh_and_returns_exact_native_outcome(
    stores, monkeypatch
):
    goal, store, session, _controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    # A saved earlier turn, as production transcripts are (TASK-39044). Its
    # unsaved twin is the TASK-39119 test below.
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="OLD PRIVATE TRANSCRIPT",
        persist=True,
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id and result.outcome.status == "done", result
        assert result.outcome.final_text == "finished"
        assert result.goal_id == goal.id and result.ordinal == 1
        assert len(calls) == 1
        assert "OLD PRIVATE TRANSCRIPT" not in str(calls[0])
        assert "Repair fixture" in str(calls[0])
        assert stores[0].get_run(result.native_run_id)["work_chain_id"] == goal.chain_id
        assert stores[0].automatic_work.snapshot(goal.chain_id).used["generation"] == 1
        assert stores[0].goal_runs.get(goal.id).status != "completed"
        rows = store.messages_for_session(session.id)
        assert any(
            getattr(m.metadata, "origin", None) == "goal_iteration" for m in rows
        )
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_a_goal_iteration_carries_an_always_on_plugin_rule(stores, monkeypatch):
    """TASK-49394: a goal starts without a user row, so the rule had no place and
    the accepted iteration stopped at "Plugin instructions are unavailable"."""
    from types import SimpleNamespace

    from Tests.Chat.test_console_project_instruction_traces import _use_plugin_rules

    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    _use_plugin_rules(SimpleNamespace(controller=controller), monkeypatch)
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id and result.outcome.status == "done", result
        assert len(calls) == 1
        rows = calls[0]["messages_payload"]
        notice = [row for row in rows if row["role"] == "user"][-1]["content"]
        assert notice.index("ALWAYS_RULE_BODY") < notice.index("Repair fixture")
        assert str(rows).count("ALWAYS_RULE_BODY") == 1
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_a_goal_iteration_takes_no_mixin_anchor_from_an_unsaved_earlier_turn(
    stores, monkeypatch
):
    """TASK-39119: a goal iteration writes no USER row, so the chat's last
    USER row is an earlier turn's. The iteration anchored its mix-in attempt
    there and was blocked while that row was unsaved, held back here by
    never persisting it."""
    goal, store, session, _controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="OLD PRIVATE TRANSCRIPT",
        persist=False,
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id and result.outcome.status == "done", result
        assert len(calls) == 1
        anchors = (
            stores[1]
            .db.get_connection()
            .execute("SELECT user_message_id FROM console_prompt_mixin_attempts")
            .fetchall()
        )
        assert anchors == [], f"the goal iteration recorded mix-in attempts: {anchors}"
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier_user_row", [False, True])
async def test_a_goal_iteration_reply_is_the_durable_active_leaf(
    stores, monkeypatch, earlier_user_row
):
    """TASK-39119 review r12p-rev2 C1: the pre-provider reply row must still
    become the durable active leaf, or a restored goal chat walks from the
    iteration's notice and loses the reply."""
    goal, store, session, _controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    if earlier_user_row:
        store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="OLD PRIVATE TRANSCRIPT",
            persist=True,
        )
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id and result.outcome.status == "done", result
        reply = next(
            row
            for row in reversed(store.messages_for_session(session.id))
            if row.role is ConsoleMessageRole.ASSISTANT
        )
        leaf = (
            stores[1]
            .db.get_connection()
            .execute(
                "SELECT active_leaf_message_id FROM conversations WHERE id=?",
                (goal.conversation_id,),
            )
            .fetchone()[0]
        )
        rows = {
            row.persisted_message_id: row
            for row in store.messages_for_session(session.id)
        }
        assert leaf == reply.persisted_message_id, (
            "the durable leaf is not the iteration's reply: "
            f"{getattr(rows.get(leaf), 'role', None)} {reply.persisted_message_id!r}"
        )
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_a_failed_goal_iteration_reply_is_saved_as_failed(stores, monkeypatch):
    """TASK-39119 review: with no mix-in attempt, a goal iteration's reply row
    still gets its pre-provider save, so a failed reply is kept as failed."""

    def provider_down(**_kwargs):
        raise RuntimeError("provider down")

    goal, store, session, _controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch, provider_down
    )
    try:
        await coordinator.dispatch_once(goal.id)
        assert calls, "the iteration never reached the provider"
        rows = (
            stores[1]
            .db.get_connection()
            .execute(
                "SELECT content, deleted, assistant_generation_state FROM messages "
                "WHERE conversation_id=? AND lower(sender)='assistant'",
                (goal.conversation_id,),
            )
            .fetchall()
        )
        assert [tuple(row) for row in rows] == [("", 0, "failed")], rows
        from tldw_chatbook.Chat.console_message_actions import (
            ConsoleMessageActionService,
        )

        reply = next(
            row
            for row in reversed(store.messages_for_session(session.id))
            if row.role is ConsoleMessageRole.ASSISTANT
        )
        offered = [
            (action.action_id, action.label)
            for action in ConsoleMessageActionService().available_actions(reply)
            if action.action_id in {"retry", "regenerate"}
        ]
        assert offered == [("retry", "Retry")], offered
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True], ids=["capture-off", "capture-on"])
@pytest.mark.parametrize("rule", [False, True], ids=["no-rule", "rule"])
async def test_retrying_a_failed_goal_reply_is_refused_and_frees_the_chat(
    stores, monkeypatch, rule, capture
):
    """TASK-49394 review: the chat has no user message to retry from. Retry
    raised, and the chat stayed on "A run is already running in this tab."."""
    from types import SimpleNamespace

    from Tests.Chat.test_console_project_instruction_traces import _use_plugin_rules
    from tldw_chatbook.Chat.console_action_capture import _capture_mode
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

    def provider_down(**_kwargs):
        raise RuntimeError("provider down")

    goal, store, session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch, provider_down
    )
    if rule:
        _use_plugin_rules(SimpleNamespace(controller=controller), monkeypatch)
    try:
        await coordinator.dispatch_once(goal.id)
        reply = store.messages_for_session(session.id)[-1]
        assert reply.role is ConsoleMessageRole.ASSISTANT and calls
        sent = len(calls)
        controller.set_next_trace_privacy(
            session.id,
            capture_enabled=capture,
            pii_redaction_enabled=False,
            expected_policy_revision=controller.capture_policy_snapshot(
                session.id
            ).policy_revision,
        )
        # The rig's gateway has no trace store, which alone would turn capture off.
        monkeypatch.setattr(ConsoleProviderGateway, "supports_durable_capture", True)
        assert _capture_mode(controller, session.id)[0] is (
            ConsoleTraceCaptureMode.CAPTURE_ON
            if capture
            else ConsoleTraceCaptureMode.CAPTURE_OFF
        )
        for _press in range(2):
            result = await controller.retry_message(reply.id)
            assert not result.accepted
            assert result.visible_copy.startswith("Nothing to retry")
            assert controller.run_state.status.value == "blocked"
        assert len(calls) == sent
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_completed", [False, True])
async def test_failed_acceptance_never_calls_preparation_or_provider(
    stores, monkeypatch, commit_completed
):
    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    helpers = []
    original = controller._apply_skill_substitution

    async def preparation(*args, **kwargs):
        helpers.append(True)
        return await original(*args, **kwargs)

    controller._apply_skill_substitution = preparation

    original_accept = stores[0].automatic_work.accept_goal_iteration

    def fail(*args, **kwargs):
        if commit_completed:
            original_accept(*args, **kwargs)
        raise sqlite3.OperationalError("injected commit failure")

    monkeypatch.setattr(stores[0].automatic_work, "accept_goal_iteration", fail)
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id is None
        assert calls == [] and helpers == []
        assert controller.in_flight_run_count() == 0
        snapshot = stores[0].automatic_work.snapshot(goal.chain_id)
        assert snapshot.reserved["generation"] == 0
        assert snapshot.used["generation"] == int(commit_completed)
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_cancellation_during_preparation_retains_primary_until_own_cleanup(
    stores, monkeypatch
):
    import asyncio

    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    entered, release = asyncio.Event(), asyncio.Event()
    original = controller._apply_skill_substitution

    async def blocked(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    controller._apply_skill_substitution = blocked
    task = asyncio.create_task(coordinator.dispatch_once(goal.id))
    try:
        # TASK-39168 follow-up: the preparation hold's start, or the dispatch's
        # end naming its result -- not a 2 s clock.
        await until_provider_starts(entered, task)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert controller.in_flight_run_count() == 1
        release.set()
        result = await task
        assert calls == []
        assert controller.in_flight_run_count() == 0
        assert result.native_run_id is None or result.outcome.status == "cancelled"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await gateway.aclose()


@pytest.mark.asyncio
async def test_goal_rejects_plain_route_before_acceptance(stores, monkeypatch):
    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    controller._agent_runtime_enabled = False
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert calls == []
        assert result.reason_code == "native_goal_required"
        snapshot = stores[0].automatic_work.snapshot(goal.chain_id)
        assert snapshot.used["generation"] == 0 and snapshot.reserved["generation"] == 0
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_both_coordinators_wait_for_one_runtime_audit(stores, monkeypatch):
    import asyncio
    import threading

    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    recover = stores[0].automatic_work.recover
    audits = []

    def delayed(**kwargs):
        # TASK-39168 follow-up: no clock bound that could let the audit finish
        # early under load; the test's finally releases it.
        audits.append(kwargs["current_owner_id"])
        loop.call_soon_threadsafe(entered.set)
        release.wait()
        return recover(**kwargs)

    monkeypatch.setattr(stores[0].automatic_work, "recover", delayed)
    controller.fleet_wake.start_recovery()
    task = asyncio.create_task(coordinator.dispatch_once(goal.id))
    try:
        await until_provider_starts(entered, task)
        await asyncio.sleep(0.02)
        assert calls == [] and not task.done()
        release.set()
        result = await task
        assert result.native_run_id
        assert audits == [coordinator._owner_id]
        assert await controller.fleet_wake.wait_for_recovery()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await gateway.aclose()


@pytest.mark.asyncio
async def test_iteration_budget_has_typed_reason_and_never_becomes_manual(
    stores, monkeypatch
):
    from tldw_chatbook.Agents.goal_models import GoalToolScope

    runs, persistence, registry, req = stores
    req = req.model_copy(
        update={
            "policy": req.policy.model_copy(update={"iteration_model_turns": 1}),
            "tool_scope": GoalToolScope(
                catalog_tools=("builtin:get_current_datetime",),
            ),
        }
    )

    def provider(**kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "clock",
                                "type": "function",
                                "function": {
                                    "name": "get_current_datetime",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        }

    goal, _store, _session, _controller, coordinator, gateway, calls = build_goal_rig(
        (runs, persistence, registry, req), monkeypatch, provider
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
        from enum import Enum

        assert isinstance(result.termination_reason, Enum), (
            "termination reason must be typed"
        )
        assert result.termination_reason.value == "model_turn_limit"
        assert len(calls) == 1
        assert any(
            tool["function"]["name"] == "get_current_datetime"
            for tool in calls[0]["tools"]
        )
        assert any(
            step.kind == "tool_result"
            and step.tool_name == "get_current_datetime"
            and step.tool_outcome == "success"
            for step in result.outcome.steps
        )
        assert runs.automatic_work.snapshot(goal.chain_id).used["model_call"] == 1
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_failed_startup_audit_is_shared_and_never_allows_goal_calls(
    stores, monkeypatch
):
    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    audits = []

    def failed(**kwargs):
        audits.append(kwargs["current_owner_id"])
        raise sqlite3.OperationalError("startup failure")

    monkeypatch.setattr(stores[0].automatic_work, "recover", failed)
    controller.fleet_wake.start_recovery()
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert not await controller.fleet_wake.wait_for_recovery()
        assert result.reason_code == "history_unavailable"
        assert calls == []
        assert len(audits) == 1
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_lazy_goal_service_attachment_does_not_revoke_live_fleet_owner(tmp_path):
    import asyncio

    from Tests.Chat.test_automatic_wake_budget import (
        close_rig,
        queue_result,
        result_for,
    )
    from Tests.Chat.test_console_fleet_wake import _controller_rig, _settle
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    rig = _controller_rig(tmp_path)
    controller, ledger, gateway = rig[7], rig[2].automatic_work, rig[5]
    runtime = ConsoleRuntime(bound_app(controller))
    runtime.set_chat_store(rig[3])
    runtime.set_provider_gateway(gateway)
    runtime.set_agent_bridge(rig[6])
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    gateway.stream_gate = asyncio.Event()
    controller.fleet_wake.start_recovery()
    assert await controller.fleet_wake.wait_for_recovery()
    chain = ledger.create_chain(rig[4].id, root_submission_id="manual")
    queue_result(rig, result_for(rig, chain))
    try:
        assert await _settle(lambda: gateway.payloads)
        goal_coordinator = runtime.ensure_goal_coordinator()
        assert goal_coordinator._owner_id == controller.fleet_wake._owner_id
        assert (
            ledger.check_active(chain, owner_id=goal_coordinator._owner_id).status
            == "active"
        )
        assert runtime.ensure_goal_coordinator() is goal_coordinator
    finally:
        gateway.stream_gate.set()
        await runtime.dispose()
        await close_rig(rig)


@pytest.mark.asyncio
async def test_repeated_start_cannot_reprovision_an_accepted_attempt(
    stores, monkeypatch
):
    import asyncio
    import threading

    loop = asyncio.get_running_loop()
    entered, release, starts = asyncio.Event(), threading.Event(), []

    def provider(**kwargs):
        # TASK-39168: no clock bound to fail a passing run. Only the first call
        # holds (the test's finally releases it), so a regression that calls
        # the provider again fails on its assertion instead of hanging.
        starts.append(kwargs)
        loop.call_soon_threadsafe(entered.set)
        if len(starts) == 1:
            release.wait()
        return response()

    goal, _store, _session, _controller, coordinator, gateway, _calls = build_goal_rig(
        stores, monkeypatch, provider
    )
    task = asyncio.create_task(coordinator.dispatch_once(goal.id))
    try:
        await until_provider_starts(entered, task)
        monkeypatch.setattr(
            coordinator.service.persistence,
            "provision_goal_conversation",
            lambda intent: pytest.fail("accepted launch must not run setup again"),
        )
        again = coordinator.service.create(goal.request, launch_id=goal.launch_id)
        assert again.status == goal.status
        assert again.iteration_count == 1
        assert coordinator._active.context.check().used["generation"] == 1
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await gateway.aclose()


@pytest.mark.asyncio
async def test_goal_authorization_cannot_be_forged_or_moved_to_another_session(
    stores, monkeypatch
):
    import asyncio
    import threading

    from tldw_chatbook.Chat.console_chat_models import ConsoleSubmissionOrigin

    loop = asyncio.get_running_loop()
    entered, release, starts = asyncio.Event(), threading.Event(), []

    def provider(**kwargs):
        # TASK-39168: no clock bound to fail a passing run. Only the first call
        # holds (the test's finally releases it), so a regression that calls
        # the provider again fails on its assertion instead of hanging.
        starts.append(kwargs)
        loop.call_soon_threadsafe(entered.set)
        if len(starts) == 1:
            release.wait()
        return response()

    goal, store, session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch, provider
    )
    try:
        with pytest.raises(PermissionError):
            await controller.submit_draft(
                "untrusted",
                session_id=session.id,
                origin=ConsoleSubmissionOrigin.GOAL_ITERATION,
                goal_authorization=object(),
            )
        assert calls == []
        task = asyncio.create_task(coordinator.dispatch_once(goal.id))
        try:
            await until_provider_starts(entered, task)
            other = store.create_session(workspace_id="workspace")
            other.persisted_conversation_id = goal.conversation_id
            blocked = await controller.submit_draft("manual alias", session_id=other.id)
            assert not blocked.accepted and len(calls) == 1
            with pytest.raises(PermissionError):
                await controller.submit_draft(
                    "retarget",
                    session_id=other.id,
                    origin=ConsoleSubmissionOrigin.GOAL_ITERATION,
                    goal_authorization=coordinator._active,
                )
            assert len(calls) == 1
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_live_goal_disablement_at_resolution_refunds_before_acceptance(
    stores, monkeypatch
):
    goal, _store, _session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    helpers = []
    original = controller._apply_skill_substitution

    async def helper(*args, **kwargs):
        helpers.append(True)
        return await original(*args, **kwargs)

    controller._apply_skill_substitution = helper

    async def disable_on_resolution(_selection):
        monkeypatch.setenv("TLDW_AGENTS_GOAL_RUNS_ENABLED", "false")
        return resolution()

    gateway.resolve_for_send = disable_on_resolution
    try:
        result = await coordinator.dispatch_once(goal.id)
        snapshot = stores[0].automatic_work.snapshot(goal.chain_id)
        assert snapshot.used["generation"] == 0
        assert snapshot.reserved["generation"] == 0
        assert calls == [] and helpers == []
        assert result.native_run_id is None
        assert (
            stores[0]
            .automatic_work.read_goal_attempt(
                result.attempt_id, owner_id=coordinator._owner_id
            )
            .state
            == "aborted"
        )
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
async def test_goal_outgoing_request_distinguishes_tool_work_from_final_report(
    stores, monkeypatch
):
    goal, _, _, _, co, gateway, calls = build_goal_rig(stores, monkeypatch)
    try:
        await co.dispatch_once(goal.id)
        outgoing = str(calls[0])
        assert "For the FINAL iteration report after authorized tool work" in outgoing
        assert (
            "Intermediate tool calls must follow the available tool protocol"
            in outgoing
        )
    finally:
        await co.shutdown()
        await gateway.aclose()


@pytest.mark.asyncio
async def test_last_accepted_iteration_can_finish_its_remaining_model_turn(
    stores, monkeypatch
):
    """The generation cap fences successors, not the admitted final increment."""
    from tldw_chatbook.Agents.goal_models import GoalToolScope

    runs, persistence, registry, req = stores
    req = req.model_copy(
        update={
            "policy": req.policy.model_copy(
                update={"iterations": 1, "iteration_model_turns": 2}
            ),
            "tool_scope": GoalToolScope(
                catalog_tools=("builtin:get_current_datetime",),
            ),
        }
    )
    count = 0

    def provider(**kwargs):
        nonlocal count
        count += 1
        message = {"content": "finished final admitted increment"}
        if count == 1:
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": "clock",
                        "type": "function",
                        "function": {
                            "name": "get_current_datetime",
                            "arguments": "{}",
                        },
                    }
                ],
            }
        return {
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }

    goal, _, _, _, co, gateway, calls = build_goal_rig(
        (runs, persistence, registry, req), monkeypatch, provider
    )
    try:
        result = await co.dispatch_once(goal.id)
        assert result.outcome.status == "done", result
        assert result.outcome.final_text == "finished final admitted increment"
        assert len(calls) == 2
        assert any(
            tool["function"]["name"] == "get_current_datetime"
            for tool in calls[0]["tools"]
        )
        assert any(
            step.kind == "tool_result"
            and step.tool_name == "get_current_datetime"
            and step.tool_outcome == "success"
            for step in result.outcome.steps
        )
        spent = runs.automatic_work.snapshot(goal.chain_id)
        assert spent.used["generation"] == 1 and spent.used["model_call"] == 2
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("successor", [False, True])
async def test_goal_authorization_cannot_bypass_retired_received_claim(
    stores, monkeypatch, successor
):
    from tldw_chatbook.Chat.console_received_turn import received_turn_claim_for

    goal, store, session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    original_admission = controller.hook_admission_reason
    original_prepare = controller._prepare_submission_hooks
    prepared, claims = [], []

    async def retire_after_admission():
        reason = await original_admission()
        claim = received_turn_claim_for(store, session.id)
        assert claim is not None and store.received_turn_is_current(claim)
        assert store.release_received_turn(claim)
        if successor:
            claims.append(store.claim_received_turn(session.id, "new-manual-receipt"))
            assert claims[-1] is not None
        return reason

    async def observe_prepare(*args, **kwargs):
        prepared.append(True)
        return await original_prepare(*args, **kwargs)

    monkeypatch.setattr(controller, "hook_admission_reason", retire_after_admission)
    monkeypatch.setattr(controller, "_prepare_submission_hooks", observe_prepare)
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id is None and calls == []
        assert prepared == [], "Goal authority bypassed its retired admission claim"
        if successor:
            assert store.received_turn_for_session(session.id) is claims[0]
    finally:
        for claim in claims:
            store.release_received_turn(claim)
        await gateway.aclose()


@pytest.mark.asyncio
async def test_a_goal_iteration_from_a_cold_console_builds_the_skill_trust_it_captures(
    stores, monkeypatch
):
    """TASK-41903: a goal iteration captures its configuration synchronously,
    as the launch wake did (TASK-41507). Before Console skill discovery has
    built the app's skill trust service, that capture found the slot empty
    and refused with ``console_capture_source_not_ready``; nothing reached
    the provider."""
    from types import SimpleNamespace

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook import config

    # The app's own MCP service (at the profile's data folder, as in the app)
    # and skills stack, with the skill trust service not built yet. A bare
    # stand-in has neither, so its capture never reads the trust slot.
    real = _build_test_app(user_data_dir=config.get_user_data_dir())
    scope = real.skills_scope_service
    app = SimpleNamespace(
        app_config={},
        unified_mcp_service=real.unified_mcp_service,
        skills_scope_service=scope,
        _skills_scope_service=scope,
        ensure_local_skill_trust_service=real.ensure_local_skill_trust_service,
    )
    goal, _store, session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch, app=app
    )
    local = scope.local_service
    assert vars(real)["_local_skill_trust_service"] is None, "precondition: cold"
    assert vars(local)["_trust_service"] is None, "precondition: cold"
    # Precondition: this rig's synchronous capture is the one that refuses cold.
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    with pytest.raises(RecoveryRequired, match="console_capture_source_not_ready"):
        controller.resolve_runtime_turn_configuration_snapshot(session.id)
    assert vars(local)["_trust_service"] is None, "precondition: still cold"
    submit, raised = coordinator._runtime_submitter, []

    async def recorded(*args, **kwargs):
        try:
            return await submit(*args, **kwargs)
        except Exception as exc:  # the coordinator keeps only UNKNOWN_EFFECT
            raised.append(exc)
            raise

    coordinator.bind_runtime_submitter(recorded)
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert raised == []
        assert result.native_run_id and result.outcome.status == "done", result
        assert len(calls) == 1
        assert vars(local)["_trust_service"] is not None
    finally:
        await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phone_first", [False, True])
async def test_phone_and_goal_resume_share_stable_owner_and_admitted_iteration(
    stores, monkeypatch, phone_first
):
    from tldw_chatbook.Chat.chat_conversation_scope_service import (
        ChatConversationScopeService,
    )

    goal, store, original, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    runtime = stores[0]._goal_test_runtimes[-1]
    app = runtime._app
    app.console_runtime = runtime
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=app.local_chat_conversation_service, server_service=None
    )
    runtime._provider_gateway = gateway
    runtime._agent_bridge = controller._agent_bridge
    runtime._agent_runs_db = stores[0]
    store.close_session(original.id)
    try:
        if phone_first:
            phone = await runtime.open_remote_conversation(goal.conversation_id)
            restored = await coordinator.restore_session(goal.id, app=app)
        else:
            restored = await coordinator.restore_session(goal.id, app=app)
            phone = await runtime.open_remote_conversation(goal.conversation_id)
        assert restored is phone
        assert phone.id == phone.persisted_conversation_id == goal.conversation_id
        assert phone.workspace_id == goal.request.binding.workspace_id
        assert len(store.sessions()) == 1
        result = await coordinator.dispatch_once(goal.id)
        assert result.native_run_id and result.outcome.status == "done", result
        assert len(calls) == 1
        assert stores[0].automatic_work.snapshot(goal.chain_id).used["generation"] == 1
        with stores[0].connection() as connection:
            attempt = connection.execute(
                "SELECT a.session_id,a.conversation_id FROM automatic_wake_attempts a JOIN goal_iterations i ON i.attempt_id=a.id WHERE i.goal_id = ?",
                (goal.id,),
            ).fetchone()
        assert tuple(attempt) == (phone.id, goal.conversation_id)
        assert store._sessions[phone.id] is phone
    finally:
        await gateway.aclose()
