"""Native reasoning compatibility must agree with admission before a user echo."""

from types import SimpleNamespace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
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
