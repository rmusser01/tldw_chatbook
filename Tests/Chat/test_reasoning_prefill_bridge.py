"""Actual native Console bridge, runtime and HTTP boundary integration."""

import asyncio
import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_console_agent_bridge import _run
from Tests.Chat.test_local_reasoning_prefill import SEED, supported
from tldw_chatbook.Agents.agent_models import RUN_DONE
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Utils.token_counter import estimate_tokens


@contextmanager
def native_harness(tmp_path, streaming, reply, ordinary_call=None):
    posted = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/model",
                    "chat_template_caps": {
                        "supports_tools": True,
                        "supports_tool_calls": True,
                    },
                },
            )
        payload = json.loads(request.content)
        posted.append(payload)
        return reply(len(posted), payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    gateway = ConsoleProviderGateway(
        http_client=client,
        chat_api_call_fn=ordinary_call
        or (
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("Native tools escaped protected HTTP transport")
            )
        ),
    )
    prepared_calls = []
    original_prepare = gateway.prepare_chat_request

    def capture_prepared(*args, **kwargs):
        prepared = original_prepare(*args, **kwargs)
        prepared_calls.append(prepared)
        return prepared

    gateway.prepare_chat_request = capture_prepared
    gateway.resolve_reasoning_prefill = lambda target: replace(
        supported(target), supports_tools=True, supports_response_prefill=True
    )
    resolution = asyncio.run(
        gateway._resolve_reasoning_history(
            ConsoleProviderResolution(
                provider="llama_cpp",
                execution_key="llama_cpp",
                continuation_protocol="chat_completions",
                model="alias",
                base_url="http://localhost:9099",
                ready=True,
                streaming=streaming,
            ),
            {},
        )
    )
    resolution = replace(
        resolution,
        reasoning_replay=ReasoningReplayPolicy("all", "fixture", native_tools=True),
    )
    chat_db = CharactersRAGDB(tmp_path / "chat.sqlite", "native-bridge")
    db = owned_agent_runs_db(tmp_path / "runs.sqlite", client_id="native-bridge")
    store = ConsoleChatStore(persistence=ChatPersistenceService(chat_db))
    session = store.create_session(title="Native bridge")
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="hi", persist=True
    )
    aid = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="", persist=True
    ).id
    bridge = ConsoleAgentBridge(
        agent_runs_db=db,
        store=store,
        provider_gateway=gateway,
        native_tools_enabled=lambda: True,
    )
    try:
        yield SimpleNamespace(
            posted=posted,
            prepared=prepared_calls,
            gateway=gateway,
            bridge=bridge,
            store=store,
            session=session,
            aid=aid,
            resolution=resolution,
            db=db,
        )
    finally:
        db.close()
        chat_db.close()
        asyncio.run(client.aclose())


pytestmark = pytest.mark.bootstrap_profile


def record_routes(monkeypatch, controller):
    """Record each turn's admitted route beside the route it is dispatched on."""
    from tldw_chatbook.Chat import console_ordinary_tree

    admitted, dispatched = [], []
    admit = console_ordinary_tree.admit_ordinary_turn

    async def recorded(*args, agent_eligible, **kwargs):
        admitted.append("agent" if agent_eligible else "direct")
        return await admit(*args, agent_eligible=agent_eligible, **kwargs)

    def dispatching(route, run):
        async def reply(**kwargs):
            dispatched.append(route)
            return await run(**kwargs)

        return reply

    monkeypatch.setattr(console_ordinary_tree, "admit_ordinary_turn", recorded)
    for route, name in (
        ("agent", "_run_agent_reply"),
        ("direct", "_run_direct_provider_reply"),
    ):
        monkeypatch.setattr(
            controller, name, dispatching(route, getattr(controller, name))
        )
    return admitted, dispatched


def wire_reply(payload, message, usage=None):
    if payload["stream"]:
        body = {"choices": [{"delta": message}]}
        if usage is not None:
            body["usage"] = usage
        return httpx.Response(
            200, text="data: " + json.dumps(body) + "\n\ndata: [DONE]\n\n"
        )
    body = {"choices": [{"message": message}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def run_native(harness, **kwargs):
    return _run(
        harness.bridge,
        harness.store,
        harness.session,
        harness.aid,
        resolution=harness.resolution,
        model="alias",
        reasoning_prefill=SEED,
        response_prefill="Answer: ",
        **kwargs,
    )


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("reported_usage", [False, True])
def test_actual_native_bridge_owns_first_seed_and_all_completed_tool_rounds(
    tmp_path, monkeypatch, streaming, reported_usage
):
    from tldw_chatbook.Agents import agent_service

    original_bound = agent_service.bound_history_for_send
    active_checked = []

    def checked_bound(rows, **kwargs):
        # Current-run owners use the canonical key. The candidate callback
        # must reject removing active replay even when eviction is disabled.
        from tldw_chatbook.Chat.console_prepared_request import CONTINUATION_OWNER_KEY

        if any(CONTINUATION_OWNER_KEY in row for row in rows):
            without_owner = [row for row in rows if CONTINUATION_OWNER_KEY not in row]
            with pytest.raises(ValueError, match="Active continuation owner"):
                kwargs["count_fn"](without_owner, "alias")
            active_checked.append(True)
        return original_bound(rows, **kwargs)

    monkeypatch.setattr(agent_service, "bound_history_for_send", checked_bound)

    def reply(ordinal, payload):
        message = {
            "content": "Final answer" if ordinal == 3 else "",
            "reasoning_content": SEED.value.text + "first generated"
            if ordinal == 1
            else "later generated",
        }
        if ordinal < 3:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": f"call-{ordinal}",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": json.dumps({"expression": f"{ordinal}+1"}),
                    },
                }
            ]
        return wire_reply(
            payload,
            message,
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            if reported_usage
            else None,
        )

    with native_harness(tmp_path, streaming, reply) as h:
        outcome = run_native(h)
        assert len(active_checked) == 2
        assert outcome.status == RUN_DONE, (
            len(h.posted),
            [(step.kind, step.summary) for step in outcome.steps],
        )
        assert outcome.final_text == "Final answer"
        assert len(h.posted) == 3
        assert h.posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text
        assert h.posted[0]["messages"][-1]["content"] == "Answer: "
        assert all(payload["tools"] for payload in h.posted)
        for payload in h.posted[1:]:
            rounds = [row for row in payload["messages"] if row.get("tool_calls")]
            assert rounds[0]["reasoning_content"] == SEED.value.text + "first generated"
            assert payload["messages"][-1]["role"] == "tool"
        expected_tokens = (
            45
            if reported_usage
            else sum(p.accounting.total_input_tokens for p in h.prepared)
            + estimate_tokens("Final answer", "alias", provider="llama_cpp")
        )
        assert outcome.total_tokens == expected_tokens
        saved = h.store.get_message(h.aid)
        assert saved.provider_continuation.state == "complete"
        assert saved.provider_continuation.schema_version == 4
        assert len(saved.provider_continuation.rounds) == 3
        assert SEED.value.text not in "".join(
            block.text for block in saved.thinking.blocks
        )


@pytest.mark.parametrize("streaming", [True, False])
def test_native_empty_final_fails_once_with_no_unowned_retry(tmp_path, streaming):
    def reply(ordinal, payload):
        return wire_reply(
            payload,
            {
                "content": "",
                "reasoning_content": SEED.value.text + "generated but no answer",
            },
        )

    with native_harness(tmp_path, streaming, reply) as h:
        outcome = run_native(h)
        assert outcome.status == "error"
        assert "final answer" in " ".join(step.summary for step in outcome.steps)
        assert len(h.posted) == 1
        assert "empty" not in " ".join(step.kind for step in outcome.steps)
        assert not any("Retrying" in step.summary for step in outcome.steps)
        assert h.store.get_message(h.aid).provider_continuation is None
        assert SEED.value.text not in " ".join(step.summary for step in outcome.steps)


@pytest.mark.parametrize("fleet_limit", [1, 4])
def test_actual_native_primary_scope_survives_inline_and_fleet_children(
    tmp_path, monkeypatch, fleet_limit
):
    from tldw_chatbook.Agents import agent_service
    from tldw_chatbook.Internal_Prompts import get_internal_prompt

    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            fleet_limit
            if key == agent_service.MAX_LIVE_SUBAGENTS_KEY
            else original_setting(key, default)
        ),
    )
    import threading

    child_finished = threading.Event()
    children = []

    def ordinary_call(**kwargs):
        children.append(kwargs)
        child_finished.set()
        return {"choices": [{"message": {"content": "child answer"}}]}

    def reply(ordinal, payload):
        if ordinal > 1:
            assert child_finished.wait(5)
        message = {
            "content": "Parent answer" if ordinal > 1 else "",
            "reasoning_content": SEED.value.text + "parent generated"
            if ordinal == 1
            else "parent final generated",
        }
        if ordinal == 1:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "spawn-1",
                    "type": "function",
                    "function": {
                        "name": "spawn_subagent",
                        "arguments": json.dumps({"task": "child task"}),
                    },
                }
            ]
        return wire_reply(payload, message)

    with native_harness(tmp_path, False, reply, ordinary_call) as h:
        outcome = run_native(
            h, session_system_prompt=get_internal_prompt("agents.subagent_system")
        )
        assert outcome.status == RUN_DONE, [
            (step.kind, step.summary) for step in outcome.steps
        ]
        assert len(h.posted) == 2
        assert len(children) == 1
        assert h.posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text
        assert (
            h.posted[1]["messages"][-2]["reasoning_content"]
            == SEED.value.text + "parent generated"
        )
        assert SEED.value.text not in json.dumps(children, default=str)
        assert "Answer: " not in json.dumps(children, default=str)
        assert h.store.get_message(h.aid).content == "Parent answer"
        assert "child answer" not in h.store.get_message(h.aid).content
        child_runs = [
            row for row in h.db.list_runs("conv-1") if row["agent_kind"] == "subagent"
        ]
        assert len(child_runs) == 1
        assert child_runs[0]["status"] == RUN_DONE


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("child_failure", [None, RuntimeError, asyncio.CancelledError])
def test_child_before_primary_cannot_consume_native_first_call(
    tmp_path, monkeypatch, threaded, child_failure
):
    import threading

    from tldw_chatbook.Agents.run_context import (
        CurrentRunActor,
        current_model_run_cancellation,
        use_model_run_cancellation,
        use_run_actor,
    )
    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter

    original_scope = _StreamingModelAdapter.run_scope
    children = []

    @contextmanager
    def child_before_primary(adapter, run_id, agent_kind):
        with original_scope(adapter, run_id, agent_kind):
            if agent_kind != "primary":
                yield
                return
            errors = []
            primary_cancellation = current_model_run_cancellation()
            assert primary_cancellation is not None

            def run_child():
                try:
                    with (
                        adapter.child_lifeline(),
                        use_run_actor(
                            CurrentRunActor(
                                kind="subagent",
                                run_id="fixture-child",
                                parent_run_id=run_id,
                            )
                        ),
                        use_model_run_cancellation(threading.Event().is_set),
                        original_scope(adapter, "fixture-child", "subagent"),
                    ):
                        adapter.chat_call(
                            messages_payload=[
                                {"role": "user", "content": "early child"}
                            ],
                            model="alias",
                            api_endpoint="llama_cpp",
                            tools=[
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "parameters": {"type": "object"},
                                    },
                                }
                            ],
                        )
                        if child_failure is not None:
                            raise child_failure("Fixture child termination")
                except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - capture child outcome
                    errors.append(exc)

            if threaded:
                worker = threading.Thread(target=run_child)
                worker.start()
                worker.join(timeout=10)
                assert not worker.is_alive()
            else:
                run_child()
            assert len(errors) == (0 if child_failure is None else 1)
            if errors:
                assert isinstance(errors[0], child_failure)
            assert adapter._thread_loop.run_scope == (run_id, "primary")
            assert current_model_run_cancellation() is primary_cancellation
            yield
        assert getattr(adapter._thread_loop, "run_scope", None) is None

    monkeypatch.setattr(_StreamingModelAdapter, "run_scope", child_before_primary)

    def ordinary_call(**kwargs):
        children.append(kwargs)
        return {"choices": [{"message": {"content": "early child answer"}}]}

    def reply(ordinal, payload):
        return wire_reply(
            payload,
            {
                "content": "First primary answer",
                "reasoning_content": SEED.value.text + "only primary generated",
            },
        )

    with native_harness(tmp_path, False, reply, ordinary_call) as h:
        outcome = run_native(h)
        assert outcome.status == RUN_DONE, [
            (step.kind, step.summary) for step in outcome.steps
        ]
        assert len(children) == len(h.posted) == 1
        assert h.posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text
        assert h.posted[0]["messages"][-1]["content"] == "Answer: "
        assert SEED.value.text not in json.dumps(children, default=str)
        assert h.store.get_message(h.aid).content == "First primary answer"


def test_old_persistent_backend_refuses_seeded_local_tools_before_http(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        ChatPersistenceService,
        "continuation_round_trip_version",
        staticmethod(lambda: 1),
        raising=False,
    )
    with native_harness(
        tmp_path,
        False,
        lambda ordinal, payload: wire_reply(payload, {"content": "must not dispatch"}),
    ) as h:
        outcome = run_native(h)
        assert outcome.status == "error"
        assert h.posted == []
        assert "preserve" in " ".join(step.summary for step in outcome.steps)


def test_actual_controller_routes_native_plus_answer_prefix_through_agent(tmp_path):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    def reply(ordinal, payload):
        return wire_reply(
            payload,
            {
                "content": "Controller answer",
                "reasoning_content": SEED.value.text + "controller generated",
            },
        )

    with native_harness(tmp_path, False, reply) as h:

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp",
                model="alias",
                base_url="http://localhost:9099",
                pinned_prefill="Answer: ",
            ),
        )
        h.store.reasoning_prefill_state(h.session.id).set_next(SEED.value)
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        result = asyncio.run(
            controller.submit_draft("Controller question", session_id=h.session.id)
        )
        assert result.accepted, result
        assert len(h.posted) == 1
        assert h.posted[0]["tools"]
        assert h.posted[0]["messages"][-1]["content"] == "Answer: "
        assert h.posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text
        assert h.db.list_runs(controller._agent_conversation_id(h.session.id))
        saved = h.store.messages_for_session(h.session.id)[-1]
        assert saved.content == "Controller answer"
        assert SEED.value.text not in "".join(
            block.text for block in saved.thinking.blocks
        )
        assert h.store.reasoning_prefill_state(h.session.id).next_value is None


@pytest.mark.parametrize(
    "leased,disabled,pinned",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_preview_native_selection_is_read_only_and_matches_reservation(
    leased, disabled, pinned
):
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.Chat.reasoning_prefill_state import ReasoningPrefillState

    state = ReasoningPrefillState()
    state.set_next(PrefillValue(text="Next", enabled=not disabled))
    if pinned:
        state.set_pinned(PrefillValue(text="Pin"))
    if leased:
        state.reserve("accepted")
    before = state.inspect()
    preview = state.preview_snapshot()
    assert state.preview_snapshot() == preview
    assert state.inspect() == before
    accepted = state.reserve("later")
    assert ((preview.value, preview.source, preview.revision) if preview else None) == (
        (accepted.value, accepted.source, accepted.revision) if accepted else None
    )
    if preview:
        assert preview.submission_id != accepted.submission_id


@pytest.mark.parametrize(
    "scenario",
    [
        None,
        "stale_version",
        "stale_token",
        "preflight",
        "non_active",
        "warm_resume",
        "warm_discard",
        "warm_rearm",
        "warm_failed",
    ],
)
def test_native_tool_recovery_preserves_cold_and_warm_ownership(tmp_path, scenario):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatMessage
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    interrupted = True

    def reply(ordinal, payload):
        if ordinal == 1:
            return wire_reply(
                payload,
                {
                    "content": "Before tool",
                    "reasoning_content": SEED.value.text + "generated",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "cold-call",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression":"1+1"}',
                            },
                        }
                    ],
                },
            )
        if interrupted:
            return httpx.Response(400, json={"error": "fixture failure"})
        return wire_reply(
            payload,
            {"content": "Recovered answer", "reasoning_content": "recovered generated"},
        )

    with native_harness(tmp_path, False, reply) as h:

        async def initial_resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = initial_resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        h.store.reasoning_prefill_state(h.session.id).set_next(SEED.value)
        initial_controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        submitted = asyncio.run(
            initial_controller.submit_draft(
                "Interrupted question", session_id=h.session.id
            )
        )
        assert submitted.accepted
        original = h.store.interrupted_provider_continuation_message(h.session.id)
        assert original is not None
        assert original.provider_continuation.state == "active"
        state = h.store.reasoning_prefill_state(h.session.id)
        assert state.next_value == SEED.value
        if scenario and scenario.startswith("warm_"):
            assert state.inspect()["reservation_count"] == 1
            interrupted = scenario == "warm_failed"
            newer = (
                SEED.value.model_copy(update={"text": "Later"})
                if scenario == "warm_rearm"
                else None
            )
            if newer:
                state.set_next(newer)
            recovered = asyncio.run(
                initial_controller.recover_provider_continuation(
                    "discard" if scenario == "warm_discard" else "resume",
                    original.id,
                    original.provider_continuation_message_version,
                )
            )
            assert recovered is not interrupted
            assert state.inspect()["reservation_count"] == int(interrupted)
            assert (
                original.id in initial_controller._reasoning_prefill_retry_contexts
            ) is interrupted
            assert state.next_value == (SEED.value if interrupted else newer)
            if scenario == "warm_discard":
                rows = h.store.messages_for_session(h.session.id)
                assert rows[-1].role is ConsoleMessageRole.SYSTEM
                assert "Agent run failed" in rows[-1].content
                assert rows[-2].content == "Interrupted question"
                assert original.id not in h.store.active_path_message_ids(h.session.id)
            return
        persistence = h.store.persistence
        rows = persistence.db.get_messages_for_conversation(
            h.session.persisted_conversation_id, limit=100
        )
        store = ConsoleChatStore(persistence=persistence)
        store.restore_persisted_session(
            title="Cold native",
            workspace_id=None,
            persisted_conversation_id=h.session.persisted_conversation_id,
            all_nodes=[
                ConsoleChatMessage(
                    id=str(row["id"]),
                    role=ConsoleMessageRole(row["role"]),
                    content=str(row.get("content") or ""),
                    persisted_message_id=str(row["id"]),
                    parent_message_id=row.get("parent_message_id"),
                )
                for row in rows
            ],
            active_leaf_persisted_id=original.persisted_message_id,
        )
        session_id = store.active_session_id
        owner = store.get_message(original.persisted_message_id)
        assert owner.provider_continuation == original.provider_continuation
        prior_blocks = owner.thinking.blocks
        assert prior_blocks and SEED.value.text not in "".join(
            block.text for block in prior_blocks
        )
        assert store.reasoning_prefill_state(session_id).preview_snapshot() is None
        store.replace_session_settings(
            session_id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        h.gateway._reasoning_metadata_cache.clear()
        h.gateway._native_metadata_cache.clear()
        fresh_reads = []

        async def resolve(*args, **kwargs):
            fresh = await h.gateway._resolve_reasoning_history(h.resolution, {})
            fresh_reads.append(fresh)
            return replace(
                fresh,
                reasoning_replay=h.resolution.reasoning_replay,
                ready=scenario != "preflight",
            )

        h.gateway._resolve_for_send_unclassified = resolve
        bridge = ConsoleAgentBridge(
            agent_runs_db=h.db,
            store=store,
            provider_gateway=h.gateway,
            native_tools_enabled=lambda: True,
        )
        controller = ConsoleChatController(
            store=store,
            provider_gateway=h.gateway,
            agent_bridge=bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        interrupted = False
        posted_before = len(h.posted)
        if scenario in {"stale_token", "non_active"}:
            token = store.begin_generation_attempt(owner.id)
            if scenario == "stale_token":
                store.begin_generation_attempt(owner.id)
            else:
                store._message_or_raise(owner.id).provider_continuation = replace(
                    owner.provider_continuation, state="complete"
                )
            before = store.get_message(owner.id)
            with pytest.raises((RuntimeError, ValueError)):
                store.prepare_provider_continuation_resume(
                    owner.id,
                    expected_message_version=owner.provider_continuation_message_version,
                    generation_token=token,
                )
            assert store.get_message(owner.id) == before
            assert len(h.posted) == posted_before
            return
        if scenario is not None:
            before = store.get_message(owner.id)
            recovered = asyncio.run(
                controller.recover_provider_continuation(
                    "resume",
                    owner.id,
                    owner.provider_continuation_message_version
                    - (scenario == "stale_version"),
                )
            )
            assert not recovered
            after = store.get_message(owner.id)
            assert (after.content, after.thinking, after.provider_continuation) == (
                before.content,
                before.thinking,
                before.provider_continuation,
            )
            assert len(h.posted) == posted_before
            return
        recovered = asyncio.run(
            controller.recover_provider_continuation(
                "resume", owner.id, owner.provider_continuation_message_version
            )
        )
        assert recovered, (
            store.get_message(owner.id).provider_continuation_warning,
            owner.provider_continuation_message_version,
            owner.provider_continuation_actions_enabled,
            len(fresh_reads),
            [(c.state) for r in owner.provider_continuation.rounds for c in r.calls],
        )
        assert fresh_reads and h.gateway._native_metadata_cache
        owner = store.get_message(owner.id)
        assert owner.provider_continuation.state == "complete"
        assert owner.content == "Recovered answer"
        assert owner.provider_continuation.rounds[0].assistant_content == "Before tool"
        assert owner.thinking.blocks[: len(prior_blocks)] == prior_blocks
        new_block = owner.thinking.blocks[-1]
        assert new_block.round_ordinal >= len(original.provider_continuation.rounds)
        assert new_block.block_id not in {block.block_id for block in prior_blocks}
        assert new_block.text == "recovered generated"
        assert (
            h.posted[-1]["messages"][-2]["reasoning_content"]
            == SEED.value.text + "generated"
        )
        assert h.posted[-1]["messages"][-1]["role"] == "tool"
        assert sum(1 for row in h.posted[-1]["messages"] if row.get("tool_calls")) == 1


def ready_preview_runtime(harness, monkeypatch):
    from tldw_chatbook.Agents import agent_service

    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            False if key == "run_log_enabled" else original_setting(key, default)
        ),
    )
    with harness.store.progress_owner_scope(
        harness.session.id, message_store=harness.bridge.message_store
    ) as owner_id:
        harness.bridge.message_store.open_inbox(owner_id)


@pytest.mark.parametrize(
    ("fail_preparation", "with_memory"), [(False, False), (False, True), (True, False)]
)
def test_native_context_prepares_exact_input_without_serializing_seed(
    tmp_path, fail_preparation, with_memory, monkeypatch
):
    from dataclasses import asdict

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    with native_harness(
        tmp_path, False, lambda *_: pytest.fail("Preview dispatched")
    ) as h:

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp",
                model="alias",
                base_url="http://localhost:9099",
                pinned_prefill="Answer: ",
            ),
        )
        state = h.store.reasoning_prefill_state(h.session.id)
        state.set_next(SEED.value)
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=False,
            provider="llama_cpp",
            model="alias",
        )
        original_prepare = h.gateway.prepare_chat_request

        def prepare(*args, **kwargs):
            result = original_prepare(*args, **kwargs)
            if fail_preparation and kwargs.get("reasoning_prefill") is not None:
                raise ValueError("Fixture preparation refused")
            return result

        h.gateway.prepare_chat_request = prepare
        ready_preview_runtime(h, monkeypatch)
        if with_memory:
            first = h.store.messages_for_session(h.session.id)[0]
            h.store.set_session_context_summary(
                h.session.id, "Earlier memory", first.id
            )
        before = state.inspect()
        snapshot = asyncio.run(
            controller.build_context_snapshot("Preview draft", session_id=h.session.id)
        )
        assert h.prepared and h.prepared[-1].reasoning_prefill is not None
        assert state.inspect() == before
        assert not h.posted
        assert json.dumps(SEED.value.text)[1:-1] not in json.dumps(
            asdict(snapshot), default=str
        )
        if fail_preparation:
            assert "error" in snapshot.next_send_payload
        else:
            assert (
                snapshot.next_send_payload["reasoning_prefill"]["input_tokens"]
                == h.prepared[-1].accounting.total_input_tokens
            )
            assert snapshot.next_send_payload["response_prefill"]["text"] == "Answer: "
            assert (
                snapshot.next_send_payload["response_prefill"]["agent_loop_bypassed"]
                is True
            )
            if with_memory:
                memory_row = next(
                    row
                    for row in snapshot.next_send_payload["system"]
                    if "Earlier memory" in row["content"]
                )
                assert any(
                    row.get("role") == "system"
                    and row["content"] == memory_row["content"]
                    for row in h.prepared[-1].messages
                )
                assert "_tldw_context_owner" not in repr(snapshot.next_send_payload)
            rows = h.prepared[-1].messages
            assert rows[-1]["reasoning_content"] == SEED.value.text
            assert rows[-1]["content"] == "Answer: "
            assert sum(row.get("content") == "Answer: " for row in rows) == 1


@pytest.mark.asyncio
async def test_native_memory_preflight_scopes_seed_to_main_preparation():
    from Tests.Chat.test_console_context_compaction import (
        _controller_preflight_fixture,
        _resolution,
    )
    from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode

    controller, _store, session, assistant, gateway, rows = (
        _controller_preflight_fixture(ContextCompactionMode.AUTOMATIC)
    )
    original = gateway.prepare_chat_request
    calls = []

    def prepare(resolution, messages, **kwargs):
        calls.append((messages, dict(kwargs)))
        # This compaction fixture tests orchestration with an ordinary provider;
        # native wire/counting is exercised by the actual local gateway above.
        kwargs.pop("reasoning_prefill", None)
        kwargs.pop("response_prefill", None)
        return original(resolution, messages, **kwargs)

    gateway.prepare_chat_request = prepare
    _, result = await controller._apply_conversation_memory_preflight(
        session_id=session.id,
        resolution=_resolution(),
        provider_messages=rows,
        assistant_message_id=assistant.id,
        agent_tools_enabled=False,
        reasoning_prefill=SEED,
        response_prefill="Answer: ",
    )
    assert result is None
    assert gateway.calls == 1
    assert calls[0][1]["reasoning_prefill"] is SEED
    main = [kwargs for _, kwargs in calls if kwargs.get("reasoning_prefill") is SEED]
    auxiliary = [
        (messages, kwargs)
        for messages, kwargs in calls
        if "reasoning_prefill" not in kwargs
    ]
    assert len(main) >= 2 and auxiliary
    assert all(kwargs["response_prefill"] == "Answer: " for kwargs in main)
    assert all(SEED.value.text not in repr(messages) for messages, _ in auxiliary)


@pytest.mark.parametrize("backend_version", [1, 4])
def test_local_native_selected_generation_keeps_exact_owner_and_thinking(
    tmp_path, backend_version
):
    def reply(ordinal, payload):
        message = {
            "content": "Final answer" if ordinal > 1 else "",
            "reasoning_content": SEED.value.text + "generated"
            if ordinal == 1
            else "final generated",
        }
        if ordinal == 1:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "variant-call",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    with native_harness(tmp_path, False, reply) as h:
        assert run_native(h).status == RUN_DONE
        original = h.store.get_message(h.aid)
        token = h.store.begin_generation_attempt(h.aid)
        h.store.begin_variant_stream(h.aid, generation_token=token)
        h.store.append_stream_chunk(h.aid, "Unseeded alternative")
        h.store.finalize_variant_stream(h.aid)
        alternative = h.store.get_message(h.aid)
        assert (
            alternative.provider_continuation is None and alternative.thinking is None
        )
        before = h.store.persistence.db.get_message_by_id(h.aid)
        h.store.persistence.db.continuation_round_trip_version = lambda: backend_version
        if backend_version == 1:
            with pytest.raises(RuntimeError, match="provider continuation version"):
                h.store.select_variant(h.aid, 0)
            assert h.store.get_message(h.aid) == alternative
            assert h.store.persistence.db.get_message_by_id(h.aid) == before
        else:
            selected = h.store.select_variant(h.aid, 0)
            assert (
                selected.content,
                selected.thinking,
                selected.provider_continuation,
            ) == (original.content, original.thinking, original.provider_continuation)
            other = h.store.select_variant(h.aid, 1)
            assert other.provider_continuation is None and other.thinking is None


@pytest.mark.parametrize("new_seed", [False, True])
def test_context_snapshot_never_serializes_saved_protected_owner(
    tmp_path, new_seed, monkeypatch
):
    from dataclasses import asdict

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    def reply(ordinal, payload):
        message = {
            "content": "Final answer" if ordinal > 1 else "",
            "reasoning_content": SEED.value.text + "generated"
            if ordinal == 1
            else "final generated",
        }
        if ordinal == 1:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "preview-call",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    with native_harness(tmp_path, False, reply) as h:
        ready_preview_runtime(h, monkeypatch)
        assert run_native(h).status == RUN_DONE
        token = h.store.begin_generation_attempt(h.aid)
        h.store.begin_variant_stream(h.aid, generation_token=token)
        h.store.append_stream_chunk(h.aid, "Alternative")
        h.store.finalize_variant_stream(h.aid)
        h.store.select_variant(h.aid, 0)
        original = h.store.get_message(h.aid)
        assert original.variants is not None
        persisted_before = h.store.persistence.db.get_message_by_id(h.aid)
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        if new_seed:
            h.store.reasoning_prefill_state(h.session.id).set_next(SEED.value)

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        snapshot = asyncio.run(
            controller.build_context_snapshot("Next question", session_id=h.session.id)
        )
        assert "error" not in snapshot.next_send_payload
        assert json.dumps(SEED.value.text)[1:-1] not in json.dumps(
            asdict(snapshot), default=str
        )
        if new_seed:
            assert len(h.prepared[-1].continuation_groups) == 1
        assert h.store.get_message(h.aid) == original
        assert h.store.persistence.db.get_message_by_id(h.aid) == persisted_before


@pytest.mark.parametrize("project", [False, True])
@pytest.mark.parametrize("chat_create", [False, True])
def test_first_request_preview_reuses_runtime_plan_and_captured_tool_mode(
    tmp_path, project, monkeypatch, chat_create
):
    from tldw_chatbook.Agents import agent_service

    original_setting = agent_service._setting
    monkeypatch.setattr(
        agent_service,
        "_setting",
        lambda key, default: (
            False if key == "run_log_enabled" else original_setting(key, default)
        ),
    )
    from tldw_chatbook.Agents.project_instruction_resolver import (
        StartupInstructionCandidate,
    )

    def reply(ordinal, payload):
        return wire_reply(
            payload,
            {"content": "Answer", "reasoning_content": SEED.value.text + "generated"},
        )

    with native_harness(tmp_path, False, reply) as h:
        with h.store.progress_owner_scope(
            h.session.id, message_store=h.bridge.message_store
        ) as owner_id:
            h.bridge.message_store.open_inbox(owner_id)
        candidate = (
            StartupInstructionCandidate("fixture", tmp_path, "fixture", 0, None, ())
            if project
            else None
        )
        h.bridge._native_tools_enabled = lambda: False
        preview = h.bridge.build_project_instruction_preview_request(
            candidate=candidate,
            session_id=h.session.id,
            resolution=h.resolution,
            fallback_model="alias",
            session_system_prompt="",
            agent_messages=[{"role": "user", "content": "hi"}],
            native_tools_enabled=True,
            fork_chat_enabled=chat_create,
            new_chat_enabled=chat_create,
        )
        assert preview is not None
        payload, snapshot = preview
        assert (snapshot is not None) == project
        assert payload["tools"]
        assert not h.posted
        prepared = h.gateway.prepare_chat_request(
            h.resolution,
            payload["messages"],
            tools=payload["tools"],
            reasoning_prefill=SEED,
            response_prefill="Answer: ",
        )
        assert (
            run_native(
                h,
                native_tools_enabled=True,
                request_chat_create_confirm=(
                    lambda *_args, **_kwargs: pytest.fail("Preview callback executed")
                )
                if chat_create
                else None,
                execute_agent_chat_create=(
                    lambda *_args, **_kwargs: pytest.fail("Preview callback executed")
                )
                if chat_create
                else None,
            ).status
            == RUN_DONE
        )
        assert prepared.messages == h.prepared[-1].messages, h.prepared[-1].messages[0][
            "content"
        ]
        assert (
            prepared.accounting.total_input_tokens
            == h.prepared[-1].accounting.total_input_tokens
        )
        assert prepared.tools == h.prepared[-1].tools


@pytest.mark.parametrize("unavailable", ["cold", "run_log"])
def test_native_context_marks_runtime_only_accounting_unavailable(
    tmp_path, monkeypatch, unavailable
):
    from tldw_chatbook.Agents import agent_service
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    with native_harness(
        tmp_path, False, lambda *_: pytest.fail("Preview dispatched")
    ) as h:

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        h.store.reasoning_prefill_state(h.session.id).set_next(SEED.value)
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        if unavailable == "run_log":
            with h.store.progress_owner_scope(
                h.session.id, message_store=h.bridge.message_store
            ) as owner_id:
                h.bridge.message_store.open_inbox(owner_id)
        else:
            original = agent_service._setting
            monkeypatch.setattr(
                agent_service,
                "_setting",
                lambda key, default: (
                    False if key == "run_log_enabled" else original(key, default)
                ),
            )
        before = h.store.reasoning_prefill_state(h.session.id).inspect()
        snapshot = asyncio.run(
            controller.build_context_snapshot("Question", session_id=h.session.id)
        )
        assert "error" not in snapshot.next_send_payload
        assert snapshot.next_send_payload["reasoning_prefill"]["input_tokens"] is None
        assert snapshot.next_send_payload["reasoning_prefill"]["unavailable"]
        assert not h.prepared and not h.posted
        assert h.store.reasoning_prefill_state(h.session.id).inspect() == before
        if unavailable == "cold":
            assert h.bridge._message_store is None


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_native_unavailable_preflight_preserves_history_and_skips_auxiliary(
    manual,
):
    from Tests.Chat.test_console_context_compaction import (
        _controller_preflight_fixture,
        _resolution,
    )
    from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode

    controller, _store, session, assistant, gateway, rows = (
        _controller_preflight_fixture(ContextCompactionMode.AUTOMATIC)
    )
    original = gateway.prepare_chat_request

    def prepare(resolution, messages, **kwargs):
        kwargs.pop("reasoning_prefill", None)
        kwargs.pop("response_prefill", None)
        return original(resolution, messages, **kwargs)

    gateway.prepare_chat_request = prepare
    controller._context_accounting_by_session[session.id] = "stale"
    output, result = await controller._apply_conversation_memory_preflight(
        session_id=session.id,
        resolution=_resolution(),
        provider_messages=rows,
        assistant_message_id=assistant.id,
        agent_tools_enabled=True,
        reasoning_prefill=SEED,
        response_prefill="Answer: ",
        manual_action=manual,
    )
    assert gateway.calls == 0
    assert (result is not None) == manual
    assert controller.context_breakdown_accounting(session.id) is None
    assert [row["content"] for row in output] == [row["content"] for row in rows]


def test_actual_native_bridge_refuses_mandatory_overflow_before_http(tmp_path):
    with native_harness(
        tmp_path, False, lambda *_: pytest.fail("Over-budget native dispatched")
    ) as h:
        original = h.gateway.prepare_chat_request

        def oversized(*args, **kwargs):
            prepared = original(*args, **kwargs)
            return replace(prepared, known_overflow=True)

        h.gateway.prepare_chat_request = oversized
        result = run_native(h)
        assert result.status == "error"
        assert h.posted == []
        assert "input ceiling" in " ".join(step.summary for step in result.steps)


@pytest.mark.parametrize("streaming", [False, True])
def test_historical_completed_owner_cannot_authorize_failed_seed_retry(
    tmp_path, streaming
):
    from tldw_chatbook.Chat.console_history_budget import ProviderContinuationSidecar
    from tldw_chatbook.Chat.console_prepared_request import CONTINUATION_OWNER_KEY

    def reply(ordinal, payload):
        if ordinal == 3:
            return httpx.Response(503, json={"error": "temporary fixture failure"})
        message = {
            "content": "Historical answer"
            if ordinal == 2
            else "Unexpected retry"
            if ordinal > 3
            else "",
            "reasoning_content": SEED.value.text + "generated"
            if ordinal == 1
            else "final generated",
        }
        if ordinal == 1:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "historical-call",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    with native_harness(tmp_path, streaming, reply) as h:
        assert run_native(h).status == RUN_DONE
        prior = h.store.get_message(h.aid)
        assert prior.provider_continuation.state == "complete"
        h.store.append_message(
            h.session.id,
            role=ConsoleMessageRole.USER,
            content="Second question",
            persist=True,
        )
        current = h.store.append_message(
            h.session.id, role=ConsoleMessageRole.ASSISTANT, content="", persist=True
        )
        state = h.store.reasoning_prefill_state(h.session.id)
        state.set_next(SEED.value)
        snapshot = state.reserve("second")
        state.begin_attempt("second", "attempt")
        result = _run(
            h.bridge,
            h.store,
            h.session,
            current.id,
            resolution=h.resolution,
            model="alias",
            reasoning_prefill=snapshot,
            agent_messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": prior.content,
                    CONTINUATION_OWNER_KEY: prior.id,
                },
                {"role": "user", "content": "Second question"},
            ],
            continuation_sidecar=(
                ProviderContinuationSidecar(prior.id, prior.provider_continuation),
            ),
            continuation_target=h.gateway.continuation_restore_target(h.resolution),
            continuation_owner_key=CONTINUATION_OWNER_KEY,
        )
        assert len(h.posted) == 3
        assert result.status == "error"
        state.settle("second", attempt_id="attempt", outcome="failed", dispatched=True)
        assert state.next_value == SEED.value
        assert (
            h.store.get_message(prior.id).provider_continuation
            == prior.provider_continuation
        )


@pytest.mark.parametrize("agent", [False, True])
@pytest.mark.parametrize("eligible", [False, True])
def test_native_context_optional_thinking_matches_dispatch_policy(
    tmp_path, monkeypatch, agent, eligible
):
    from dataclasses import asdict

    from Tests.Chat.test_console_thinking_history import _displayable
    from tldw_chatbook.Chat.console_chat_controller import (
        NATIVE_MESSAGE_ID_KEY,
        ConsoleChatController,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Chat.console_thinking_history import (
        ThinkingHistorySerializationError,
    )
    from tldw_chatbook.Chat.thinking_blocks import ThinkingEnvelope

    with native_harness(
        tmp_path,
        False,
        lambda _, payload: wire_reply(
            payload,
            {
                "content": "Prior answer",
                "reasoning_content": SEED.value.text + "generated",
            },
        ),
    ) as h:
        assert run_native(h).status == RUN_DONE
        h.posted.clear()
        h.prepared.clear()
        h.store.replace_message_thinking(
            h.aid,
            ThinkingEnvelope(
                (
                    replace(
                        _displayable("OPTIONAL-HISTORY-CANARY", model="alias"),
                        prefill_replay_eligible=eligible,
                    ),
                )
            ),
        )

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        h.store.set_session_thinking_history_policy(h.session.id, "include")
        h.store.reasoning_prefill_state(h.session.id).set_next(SEED.value)
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=agent,
            provider="llama_cpp",
            model="alias",
        )
        controller._provider_messages_for_session(
            h.session.id,
            annotate_ids=True,
            turn_context=controller.resolve_turn_execution_context(h.session.id),
        )
        h.store.set_session_project_instruction_state(
            h.session.id,
            replace(
                h.store.sessions()[0].project_instruction_state,
                project_instructions_enabled=False,
            ),
        )
        ready_preview_runtime(h, monkeypatch)
        captured = []
        original = h.gateway.prepare_chat_request

        def capture(resolution, messages, **kwargs):
            captured.append((messages, kwargs))
            return original(resolution, messages, **kwargs)

        h.gateway.prepare_chat_request = capture
        snapshot = asyncio.run(
            controller.build_context_snapshot("Next question", session_id=h.session.id)
        )
        assert captured, "Native preview did not reach request preparation."
        messages, kwargs = captured[-1]
        expected_kwargs = {
            **kwargs,
            "thinking_sidecar": controller._provider_thinking_sidecar_for_session(
                h.session.id
            ),
            "thinking_policy": "include",
            "thinking_owner_key": NATIVE_MESSAGE_ID_KEY,
        }
        if eligible:
            expected = original(h.resolution, messages, **expected_kwargs)
            actual = h.prepared[-2]
            assert "OPTIONAL-HISTORY-CANARY" in repr(actual.messages)
            assert actual.messages == expected.messages
            assert (
                snapshot.next_send_payload["reasoning_prefill"]["input_tokens"]
                == expected.accounting.total_input_tokens
            )
        else:
            with pytest.raises(ThinkingHistorySerializationError):
                original(h.resolution, messages, **expected_kwargs)
            assert "error" in snapshot.next_send_payload
        assert json.dumps(SEED.value.text)[1:-1] not in json.dumps(
            asdict(snapshot), default=str
        )
        assert h.posted == []


@pytest.mark.parametrize("fail_second", [False, True])
@pytest.mark.parametrize("evict_historical", [False, True])
def test_controller_preserves_historical_owner_key_on_next_native_turn(
    tmp_path, monkeypatch, fail_second, evict_historical
):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    def reply(ordinal, payload):
        if ordinal == 3 and fail_second:
            return httpx.Response(503, json={"error": "temporary fixture failure"})
        message = {
            "content": "Historical answer"
            if ordinal == 2
            else "Next answer"
            if ordinal >= 3
            else "",
            "reasoning_content": SEED.value.text + "generated"
            if ordinal in {1, 3}
            else "later generated",
        }
        if ordinal == 1:
            message["tool_calls"] = [
                {
                    "index": 0,
                    "id": "controller-old-call",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"1+1"}',
                    },
                }
            ]
        return wire_reply(payload, message)

    with native_harness(tmp_path, False, reply) as h:

        async def resolve(*args, **kwargs):
            return h.resolution

        h.gateway._resolve_for_send_unclassified = resolve
        h.store.replace_session_settings(
            h.session.id,
            ConsoleSessionSettings(
                provider="llama_cpp", model="alias", base_url="http://localhost:9099"
            ),
        )
        controller = ConsoleChatController(
            store=h.store,
            provider_gateway=h.gateway,
            agent_bridge=h.bridge,
            agent_runtime_enabled=True,
            provider="llama_cpp",
            model="alias",
        )
        state = h.store.reasoning_prefill_state(h.session.id)
        state.set_next(SEED.value)
        assert asyncio.run(
            controller.submit_draft("First question", session_id=h.session.id)
        ).accepted
        prior = next(
            m
            for m in h.store.messages_for_session(h.session.id)
            if m.provider_continuation is not None
        )
        assert prior.provider_continuation.state == "complete"
        counted = []
        if evict_historical:
            from tldw_chatbook.Agents import agent_service
            from tldw_chatbook.Chat.console_chat_controller import NATIVE_MESSAGE_ID_KEY

            def evict(rows, **kwargs):
                # Drop the completed historical turn as a whole, keeping the
                # system prefix and current user turn for the actual adapter.
                retained = [row for row in rows if row.get("role") == "system"]
                current_index = max(
                    i for i, row in enumerate(rows) if row.get("role") == "user"
                )
                retained.extend(rows[current_index:])
                assert any(row.get(NATIVE_MESSAGE_ID_KEY) == prior.id for row in rows)
                assert kwargs["count_fn"](rows, "alias") > kwargs["count_fn"](
                    retained, "alias"
                )
                counted.append(True)
                return retained

            monkeypatch.setattr(agent_service, "bound_history_for_send", evict)
        state.set_next(SEED.value)
        assert asyncio.run(
            controller.submit_draft("Second question", session_id=h.session.id)
        ).accepted
        assert len(h.posted) == 3
        assert h.posted[-1]["messages"][-1]["reasoning_content"] == SEED.value.text
        assert bool(counted) == evict_historical
        assert any(
            row.get("reasoning_content") == SEED.value.text + "generated"
            and row.get("tool_calls")
            for row in h.posted[-1]["messages"]
        ) == (not evict_historical)
        assert all(
            not key.startswith(("_native", "_tldw"))
            for payload in h.posted
            for row in payload["messages"]
            for key in row
        )
        current = [
            m
            for m in h.store.messages_for_session(h.session.id)
            if m.role is ConsoleMessageRole.ASSISTANT
        ][-1]
        assert current.status == ("failed" if fail_second else "complete")
        assert state.next_value == (SEED.value if fail_second else None)
        assert (
            h.store.get_message(prior.id).provider_continuation
            == prior.provider_continuation
        )
