"""Managed plugin sealing and local native reasoning own incompatible checkpoints."""

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.console_controller_factory import bind_app, bound_app
from Tests.Chat.test_console_agent_bridge import _run
from Tests.Chat.test_local_reasoning_prefill import SEED
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG, wire_reply
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Agents.activation import worker_guard
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleMessageRole
from tldw_chatbook.Chat.console_endpoint_provenance import ConsoleEndpointProvenance
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.requires_cleanup,
    pytest.mark.asyncio,
]


@pytest.fixture
async def managed_native(native_console, tmp_path):
    rig = native_console
    installed = await rig.install()
    posted = []
    metadata = responder([])

    def respond(request):
        if request.method == "GET":
            return metadata(request)
        payload = json.loads(request.content)
        posted.append(payload)
        message = {"content": "Done", "reasoning_content": "final reasoning"}
        if len(posted) == 1:
            tools = {item["function"]["name"] for item in payload["tools"]}
            function = (
                {"name": "calculator", "arguments": '{"expression":"1+1"}'}
                if "calculator" in tools
                else {"name": "find_tools", "arguments": '{"query":"calculator"}'}
            )
            message = {
                "content": "",
                "reasoning_content": SEED.value.text + "generated",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": function,
                    }
                ],
            }
        return wire_reply(payload, message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        runs = owned_agent_runs_db(tmp_path / "runs.sqlite", client_id="managed-native")
        bridge = ConsoleAgentBridge(
            agent_runs_db=runs,
            store=rig.store,
            provider_gateway=gateway,
            skills_service=rig.skills,
        )
        controller = ConsoleChatController(
            store=rig.store,
            provider_gateway=gateway,
            agent_bridge=bridge,
            skills_service=rig.skills,
            provider="llama_cpp",
            model="local-model",
        )
        bind_app(controller, bound_app(rig.controller))
        try:
            rig.store.replace_session_settings(
                rig.session.id,
                ConsoleSessionSettings(
                    provider="llama_cpp",
                    model="local-model",
                    base_url="http://127.0.0.1:9099",
                    streaming=False,
                    max_tokens=256,
                ),
            )
            harness = SimpleNamespace(
                controller=controller,
                gateway=gateway,
                posted=posted,
                store=rig.store,
                session=rig.session,
                bridge=bridge,
                service=rig.service,
                installation_id=installed.installation_id,
            )
            gateway.candidate = await qa.capture_target(harness, rig.session.id)
            assert gateway.candidate.tools_enabled
            yield harness
        finally:
            await controller.shutdown()
            runs.close()


async def test_editor_reports_managed_native_refusal_without_leasing(managed_native):
    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import (
        compatibility,
        inspector_rows,
    )

    h = managed_native
    state = h.store.reasoning_prefill_state(h.session.id)
    state.set_next(SEED.value)
    screen = SimpleNamespace(
        _ensure_console_chat_controller=lambda: h.controller,
        _console_chat_store=h.store,
    )
    supported, reason = compatibility(screen, h.session.id)
    assert not supported
    assert "managed plugin" in reason.lower()
    assert "disable" in reason.lower()
    assert SEED.value.text not in reason
    assert inspector_rows(screen, h.session.id)[0].status == "blocked"
    assert not h.posted
    assert state.inspect()["reservation_count"] == 0
    assert state.next_value == SEED.value

    disable = await h.service.review_activation(
        h.installation_id, workspace_id="workspace-a", intent="disabled"
    )
    await h.service.commit(disable, disable.operation_id)
    assert compatibility(screen, h.session.id)[0]
    assert inspector_rows(screen, h.session.id)[0].status == "ready"


async def test_managed_skill_refuses_native_tool_prefill_before_acceptance(
    managed_native,
):
    h = managed_native
    state = h.store.reasoning_prefill_state(h.session.id)
    state.set_next(SEED.value)
    result = await h.controller.submit_draft("Calculate 1+1", session_id=h.session.id)
    assert not result.accepted, (result, len(h.posted))
    assert "managed plugin" in result.visible_copy.lower()
    assert "disable" in result.visible_copy.lower()
    assert SEED.value.text not in result.visible_copy
    assert h.posted == []
    assert not h.store.messages_for_session(h.session.id)
    assert state.next_value == SEED.value
    assert state.inspect()["reservation_count"] == 0

    # Keeping the plugin installed but disabled removes its seal requirement.
    disable = await h.service.review_activation(
        h.installation_id, workspace_id="workspace-a", intent="disabled"
    )
    await h.service.commit(disable, disable.operation_id)
    retry = await h.controller.submit_draft("Calculate 1+1", session_id=h.session.id)
    assert retry.accepted, retry.visible_copy
    assert len(h.posted) == 2, h.controller.run_state_for(h.session.id)
    assert h.posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text
    checkpoint = h.store.get_message(retry.assistant_message_id).provider_continuation
    assert checkpoint.schema_version == 4
    assert checkpoint.state == "complete"


async def test_deferred_managed_skill_refuses_before_echo(managed_native, monkeypatch):
    from tldw_chatbook.Chat import console_ordinary_tree
    from tldw_chatbook.Chat.console_configuration_capture import (
        capture_skill_context_maximum,
    )

    h = managed_native
    state = h.store.reasoning_prefill_state(h.session.id)
    state.set_next(SEED.value)
    pending = replace(
        h.controller.resolve_turn_configuration_snapshot(h.session.id),
        skill_capture_pending=True,
        skill_context_maximum={"available_skills": (), "blocked_skills": ()},
    )
    original = console_ordinary_tree.admit_ordinary_turn
    finalized = []

    async def finish_skills(controller, session, configuration, *args, **kwargs):
        # This fixture has no mounted screen. Supply its deferred catalog at the
        # same admission boundary, after the actual native seed reservation.
        tree, config = await original(
            controller, session, configuration, *args, **kwargs
        )
        assert config.skill_capture_pending
        assert state.inspect()["reservation_count"] == 1
        maximum = capture_skill_context_maximum(bound_app(controller), "workspace-a")
        assert any(row.get("plugin_owned") for row in maximum["available_skills"])
        finalized.append(maximum["plugin_run_id"])
        return tree, replace(
            config, skill_capture_pending=False, skill_context_maximum=maximum
        )

    monkeypatch.setattr(console_ordinary_tree, "admit_ordinary_turn", finish_skills)
    try:
        result = await h.controller.submit_draft(
            "Calculate 1+1", session_id=h.session.id, configuration=pending
        )
        assert len(finalized) == 1
        assert not result.accepted, result
        assert "managed plugin" in result.visible_copy.lower()
        assert not h.store.messages_for_session(h.session.id)
        assert h.posted == []
        assert state.next_value == SEED.value
        assert state.inspect()["reservation_count"] == 0
    finally:
        for run_id in finalized:
            await h.service.retire_pending(run_id)


@pytest.mark.parametrize("durable", [True, False])
async def test_bridge_rejects_only_durable_managed_native_tools(
    managed_native, durable
):
    h = managed_native
    config = h.controller.resolve_turn_configuration_snapshot(h.session.id)
    maximum = config.skill_context_maximum
    assert any(row.get("plugin_owned") for row in maximum["available_skills"])
    resolution = await h.gateway.resolve_for_send(config.provider_selection)
    if not durable:
        resolution = replace(
            resolution, endpoint_provenance=ConsoleEndpointProvenance.EPHEMERAL_SESSION
        )
    h.store.append_message(
        h.session.id,
        role=ConsoleMessageRole.USER,
        content="Calculate 1+1",
        persist=True,
    )
    owner = h.store.append_message(
        h.session.id, role=ConsoleMessageRole.ASSISTANT, content="", persist=True
    )
    turn = asyncio.to_thread(
        worker_guard(h.bridge)(_run),
        h.bridge,
        h.store,
        h.session,
        owner.id,
        conversation_id=h.session.persisted_conversation_id,
        skills_context=maximum,
        workspace_id="workspace-a",
        plugin_cancel_root=threading.Event().set,
        native_tools_enabled=True,
        resolution=resolution,
        reasoning_prefill=SEED,
        model="local-model",
    )
    try:
        if durable:
            with pytest.raises(PrefillUnsupportedError, match="managed plugin"):
                await turn
            assert h.posted == []
        else:
            outcome = await turn
            assert outcome.status == "done", (outcome, len(h.posted))
            assert len(h.posted) == 2
            assert h.posted[1]["messages"][-1]["role"] == "tool"
    finally:
        await h.service.retire_pending(maximum["plugin_run_id"])
    assert h.store.get_message(owner.id).provider_continuation is None
