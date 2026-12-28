"""Native reasoning compatibility must agree with admission before a user echo."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.Chat.test_reasoning_prefill_bridge import record_routes
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.UI.Console_Modules.reasoning_prefill import compatibility

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.mark.parametrize("route", ["manual", "queue", "editor"])
async def test_agent_without_native_tools_refuses_before_acceptance(tmp_path, route):
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            h.app.app_config["console"]["native_tool_calls"] = False
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            assert not gateway.candidate.tools_enabled
            state = h.store.reasoning_prefill_state(s.id)
            seed = PrefillValue(text="Seed")
            state.set_next(seed)
            if route == "queue":
                registry = h.controller.prompt_queue_registry
                started = registry.begin_chain(
                    s.id,
                    context_epoch=h.store.conversation_context_epoch(s.id),
                    expected_revision=0,
                )
                assert started.applied
                queued = await h.controller.queue_prompt(
                    s.id, text="Hello", expected_revision=started.snapshot.revision
                )
                assert not queued.applied
                assert queued.snapshot.total_count == 0
                reason = queued.detail
            elif route == "manual":
                result = await h.controller.submit_draft("Hello", session_id=s.id)
                assert not result.accepted
                reason = result.visible_copy
            else:
                screen = SimpleNamespace(
                    _ensure_console_chat_controller=lambda: h.controller
                )
                supported, reason = compatibility(screen, s.id)
                assert not supported
            assert "native tool" in reason.lower()
            assert seed.text not in reason
            assert not h.store.messages_for_session(s.id)
            assert not posted
            assert state.next_value == seed
            assert state.inspect()["reservation_count"] == 0


async def test_plain_and_character_routes_without_native_tools_remain_allowed(tmp_path):
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            h.store.reasoning_prefill_state(s.id).set_next(PrefillValue(text="Seed"))
            screen = SimpleNamespace(
                _ensure_console_chat_controller=lambda: h.controller
            )
            assert compatibility(screen, s.id)[0]
            result = await h.controller.submit_draft("Hello", session_id=s.id)
            assert result.accepted and len(posted) == 1
            assert qa._last_assistant(h, s.id).status == "complete"
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            h.app.app_config["console"]["native_tool_calls"] = False
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            s.assistant_kind = "character"
            s.assistant_id = None
            gateway.candidate = await qa.capture_target(h, s.id)
            h.store.reasoning_prefill_state(s.id).set_next(PrefillValue(text="Seed"))
            screen = SimpleNamespace(
                _ensure_console_chat_controller=lambda: h.controller
            )
            assert compatibility(screen, s.id)[0]


async def test_editor_blocks_persistent_backend_without_thinking_v2(tmp_path):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder([]))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            h.store.persistence.thinking_round_trip_version = lambda: 1
            screen = SimpleNamespace(
                _ensure_console_chat_controller=lambda: h.controller
            )
            for ephemeral in (False, True):
                s = h.store.create_session(ephemeral=ephemeral)
                qa.configure_session(
                    h, s.id, "llama_cpp", "local-model", streaming=False
                )
                gateway.candidate = await qa.capture_target(h, s.id)
                supported, reason = compatibility(screen, s.id)
                assert supported is ephemeral
                if not ephemeral:
                    assert "version 2" in reason


@pytest.mark.parametrize(
    "missing", ["server_tools", "continuation_v4", "override", "temporary"]
)
async def test_agent_requires_tool_capability_and_durable_continuation(
    tmp_path, missing
):
    from tldw_chatbook.Chat.local_reasoning import reasoning_override_key

    posted = []
    default = responder(posted)
    config = {**CONFIG, "console": dict(CONFIG["console"])}
    if missing == "override":
        key = reasoning_override_key(
            "llama_cpp", "http://127.0.0.1:9099", "local-model"
        )
        config["console"]["reasoning_native_tool_overrides"] = {key: True}

    def respond(request):
        response = default(request)
        if request.url.path == "/props" and missing in {"server_tools", "override"}:
            metadata = response.json()
            del metadata["chat_template_caps"]
            return httpx.Response(200, json=metadata)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(config, client=client)
        async with qa.qualification_runtime(config, tmp_path, gateway, tools=True) as h:
            s = h.store.create_session(ephemeral=missing == "temporary")
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            if missing in {"continuation_v4", "temporary"}:
                h.store.persistence.continuation_round_trip_version = lambda: 1
            state = h.store.reasoning_prefill_state(s.id)
            seed = PrefillValue(text="Seed")
            state.set_next(seed)
            screen = SimpleNamespace(
                _ensure_console_chat_controller=lambda: h.controller
            )
            supported, reason = compatibility(screen, s.id)
            if missing in {"override", "temporary"}:
                assert supported, reason
                result = await h.controller.submit_draft("Hello", session_id=s.id)
                assert result.accepted and len(posted) == 1
                assert qa._last_assistant(h, s.id).status == "complete"
                return
            result = await h.controller.submit_draft("Hello", session_id=s.id)
            assert not result.accepted, (supported, reason, result)
            assert not supported
            expected = "native tool" if missing == "server_tools" else "version 4"
            assert expected in reason.lower()
            assert expected in result.visible_copy.lower()
            registry = h.controller.prompt_queue_registry
            started = registry.begin_chain(
                s.id,
                context_epoch=h.store.conversation_context_epoch(s.id),
                expected_revision=0,
            )
            assert started.applied
            queued = await h.controller.queue_prompt(
                s.id, text="Hello", expected_revision=started.snapshot.revision
            )
            assert not queued.applied
            assert expected in queued.detail.lower()
            assert queued.snapshot.total_count == 0
            assert state.inspect()["reservation_count"] == 0
            assert state.next_value == seed
            assert not h.store.messages_for_session(s.id)
            assert not posted


@pytest.mark.parametrize("changed", [False, True])
async def test_refresh_after_acceptance_keeps_only_original_native_target(
    tmp_path, monkeypatch, changed
):
    from tldw_chatbook.Chat import console_provider_gateway as mod

    clock = [100.0]
    monkeypatch.setattr(mod, "monotonic", lambda: clock[0])
    posted, observed = [], []
    default = responder(posted)

    def respond(request):
        response = default(request)
        if request.url.path == "/props":
            observed.append(clock[0])
            if changed and clock[0] > 100:
                return httpx.Response(
                    200, json={**response.json(), "build_info": "other"}
                )
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            state = h.store.reasoning_prefill_state(s.id)
            seed = PrefillValue(text="Seed")
            state.set_next(seed)

            def expire():
                clock[0] += mod.REASONING_METADATA_TTL_SECONDS + 1

            h.controller.on_submission_accepted = expire
            result = await h.controller.submit_draft("Hello", session_id=s.id)
            assert result.accepted
            assert clock[0] > 100 and observed[-1] == clock[0]
            assert state.inspect()["reservation_count"] == 0
            if changed:
                assert not posted
                assert state.next_value == seed
            else:
                assert len(posted) == 1
                assert posted[0]["messages"][-1]["reasoning_content"] == seed.text
                assert qa._last_assistant(h, s.id).status == "complete"
                assert state.next_value is None


async def test_turn_with_both_prefills_is_admitted_on_the_agent_route_it_runs(
    tmp_path, monkeypatch
):
    """TASK-49483: the turn's own reservation hides its seed from the editor.

    No shipped destination accepts both prefills, so this one is qualified here.
    """
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            admitted, dispatched = record_routes(monkeypatch, h.controller)
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            qualify = gateway.resolve_reasoning_prefill
            monkeypatch.setattr(
                gateway,
                "resolve_reasoning_prefill",
                lambda target: replace(
                    qualify(replace(target, response_prefill=False)),
                    target=target,
                    supports_response_prefill=True,
                ),
            )
            h.store.reasoning_prefill_state(s.id).set_next(PrefillValue(text="Seed"))
            h.store.set_session_one_shot_prefill(s.id, "Answer: ")
            result = await h.controller.submit_draft("Hello", session_id=s.id)
            assert result.accepted
            assert (admitted, dispatched) == (["agent"], ["agent"])
            assert qa._last_assistant(h, s.id).status == "complete", result.visible_copy
            assert len(posted) == 1


async def test_queued_turn_is_not_admitted_on_a_seed_typed_after_it(
    tmp_path, monkeypatch
):
    """TASK-49483: a later seed belongs to the next turn, not to a queued one."""
    posted = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(posted))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            admitted, dispatched = record_routes(monkeypatch, h.controller)
            entered, release = asyncio.Event(), asyncio.Event()
            run_direct = h.controller._run_direct_provider_reply

            async def held(**kwargs):
                entered.set()
                await release.wait()
                return await run_direct(**kwargs)

            monkeypatch.setattr(h.controller, "_run_direct_provider_reply", held)
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            h.store.replace_session_settings(
                s.id, replace(s.settings, pinned_prefill="Answer: ")
            )
            chain = asyncio.create_task(
                h.controller.run_prompt_chain("First", session_id=s.id)
            )
            try:
                await asyncio.wait_for(entered.wait(), 30)
                queued = await h.controller.queue_prompt(
                    s.id,
                    text="Second",
                    expected_revision=h.controller.prompt_queue_registry.snapshot(
                        s.id
                    ).revision,
                )
                assert queued.applied
                later = PrefillValue(text="For a later turn")
                state = h.store.reasoning_prefill_state(s.id)
                state.set_next(later)
            finally:
                release.set()
                await chain
            assert len(posted) == 2
            assert dispatched == ["direct", "direct"]
            assert admitted == dispatched
            assert state.next_value == later
