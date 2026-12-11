import json

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
from tldw_chatbook.Chat.reasoning_prefill_state import MAX_PREFILL_RESERVATIONS


@pytest.mark.asyncio
async def test_delete_failed_native_message_releases_reservation(tmp_path):
    calls = []
    mock_response = responder([])

    def respond(request):
        if request.method == "GET":
            return mock_response(request)
        calls.append(json.loads(request.content))
        raise httpx.ConnectError("synthetic failure", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            session = h.store.create_session(ephemeral=True)
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=False
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_pinned(PrefillValue(text="Seed"))
            for index in range(MAX_PREFILL_RESERVATIONS):
                result = await h.controller.submit_draft(
                    f"Question {index}", session_id=session.id
                )
                assert result.accepted
                assistant = qa._last_assistant(h, session.id)
                assert assistant.status == "failed"
                h.controller.clear_original_attempts_for_session(session.id)
                h.store.delete_message(assistant.id)
            print(
                "after delete:",
                state.inspect()["failed_count"],
                "failed reservations,",
                len(calls),
                "POSTs",
            )
            result = await h.controller.submit_draft(
                "Next question", session_id=session.id
            )
            assert result.accepted


@pytest.mark.asyncio
async def test_release_qualification_accepts_evidenced_indented_seed():
    from pathlib import Path

    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.reasoning_prefill import PrefillSnapshot
    from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

    # Retained same-build/model evidence. Only HTTP is simulated.
    artifact = Path("backlog/docs/evidence/reasoning-prefill-2026-09-13")
    fixture = json.loads((artifact / "whitespace.json").read_text())
    report = json.loads((artifact / "console-release-no-tools.json").read_text())
    facts = report["cases"][0]["target"]
    exact_seed = fixture["request"]["messages"][-1]["reasoning_content"]
    post = []

    def respond(request):
        post.append(json.loads(request.content))
        return httpx.Response(200, json=fixture["responses"]["v1/chat/completions"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            base_url="http://127.0.0.1:9099",
            model="local-model",
            ready=True,
            streaming=False,
        )
        from tldw_chatbook.Chat.local_reasoning import reasoning_override_key
        import time

        key = reasoning_override_key("llama_cpp", resolution.base_url, resolution.model)
        gateway._native_metadata_cache[key] = (
            time.monotonic() + 60,
            facts["server_version"],
            facts["template_sha256"],
            facts["served_model_sha256"],
        )
        target = gateway._local_prefill_target(resolution)
        assert resolve_native_prefill(target).status == "supported"
        prepared = gateway.prepare_chat_request(
            resolution,
            fixture["request"]["messages"][:1],
            reasoning_prefill=PrefillSnapshot(
                "review-turn", PrefillValue(text=exact_seed), "next_send", 1
            ),
        )
        try:
            result = [
                event async for event in gateway.stream_chat(resolution, prepared)
            ]
        finally:
            assert post[0]["messages"][-1]["reasoning_content"] == exact_seed
        assert "42" in result


@pytest.mark.asyncio
async def test_native_tools_refresh_unchanged_target_when_metadata_expires(
    tmp_path, monkeypatch
):
    from Tests.Chat.test_reasoning_prefill_bridge import wire_reply
    import tldw_chatbook.Chat.console_provider_gateway as mod

    clock = [100.0]
    monkeypatch.setattr(mod, "monotonic", lambda: clock[0])
    calls = []
    props = []
    mock_response = responder([])

    def respond(request):
        if request.method == "GET":
            if request.url.path == "/props":
                props.append(clock[0])
            return mock_response(request)
        data = json.loads(request.content)
        calls.append(data)
        if len(calls) == 1:
            clock[0] += mod.REASONING_METADATA_TTL_SECONDS + 1
            return wire_reply(
                data,
                {
                    "content": "",
                    "reasoning_content": "Seed suffix",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression":"1+1"}',
                            },
                        }
                    ],
                },
            )
        return wire_reply(
            data, {"content": "Final answer", "reasoning_content": "Later reasoning"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(CONFIG, tmp_path, gateway, tools=True) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            h.store.reasoning_prefill_state(s.id).set_next(PrefillValue(text="Seed"))
            result = await h.controller.submit_draft(
                "Use calculator once and then answer", session_id=s.id
            )
            owner = qa._last_assistant(h, s.id)
            print(
                "TTL tool check:",
                props,
                len(calls),
                owner.status,
                result.terminal_status,
            )
            assert len(calls) == 2
            assert owner.content == "Final answer"


@pytest.mark.asyncio
async def test_sync_clear_invalidates_live_pin_before_next_send(tmp_path):
    from tldw_chatbook.Sync_Interop.crypto import generate_dataset_key
    from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
    from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier

    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(responder(calls))
    ) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            s = h.store.create_session()
            qa.configure_session(h, s.id, "llama_cpp", "local-model", streaming=False)
            gateway.candidate = await qa.capture_target(h, s.id)
            original = PrefillValue(text="Seed")
            await qa.apply_editor(h, s.id, "pinned", original)
            first = await h.controller.submit_draft("First question", session_id=s.id)
            assert first.accepted and len(calls) == 1
            assert qa._last_assistant(h, s.id).status == "complete"
            cid = s.persisted_conversation_id
            key = generate_dataset_key()
            builder = SyncEnvelopeBuilder(
                dataset_id="dataset", device_id="remote", dataset_key=key
            )
            old = builder.build_reasoning_prefill(
                cid, original, base_version=None, entity_version=1
            )
            clear = builder.build_reasoning_prefill(
                cid, None, base_version=old.payload_hash, entity_version=2
            )
            applied = SyncEnvelopeApplier(
                dataset_key=key, local_store=h.database
            ).apply(clear)
            assert applied == {"status": "applied"}
            assert "reasoning_prefill" not in json.loads(
                h.database.get_conversation_by_id(cid)["metadata"]
            )
            second = await h.controller.submit_draft("Second question", session_id=s.id)
            assert second.accepted and len(calls) == 2
            assert calls[1]["messages"][-1].get("reasoning_content") is None
