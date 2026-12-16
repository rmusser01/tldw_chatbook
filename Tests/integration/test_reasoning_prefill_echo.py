"""Native answer publication must follow the provider's declared reasoning echo."""

import json
from contextlib import nullcontext

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.Chat.test_reasoning_prefill_bridge import wire_reply
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


async def _submit(tmp_path, streaming, reply, monkeypatch):
    posted = []
    metadata = responder([])

    def respond(request):
        if request.method == "GET":
            return metadata(request)
        payload = json.loads(request.content)
        posted.append(payload)
        return reply(payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = qa.qualification_gateway(CONFIG, client=client)
        async with qa.qualification_runtime(
            CONFIG, tmp_path, gateway, tools=False
        ) as h:
            session = h.store.create_session()
            qa.configure_session(
                h, session.id, "llama_cpp", "local-model", streaming=streaming
            )
            gateway.candidate = await qa.capture_target(h, session.id)
            state = h.store.reasoning_prefill_state(session.id)
            state.set_next(PrefillValue(text="Seed"))
            chunks = []
            append = h.store.append_stream_chunk

            def observe(message_id, chunk):
                append(message_id, chunk)
                chunks.append(chunk)

            monkeypatch.setattr(h.store, "append_stream_chunk", observe)
            result = await h.controller.submit_draft("Question", session_id=session.id)
            assert result.accepted
            assert len(posted) == 1
            assert posted[0]["stream"] is streaming
            assert posted[0]["messages"][-1]["reasoning_content"] == "Seed"
            owner = qa._last_assistant(h, session.id)
            saved = h.database.get_message_by_id(owner.persisted_message_id)
            return result, owner, saved, "".join(chunks)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("partial", [False, True], ids=["missing", "incomplete"])
async def test_unverified_echo_never_reaches_answer_or_history(
    tmp_path, monkeypatch, streaming, partial
):
    message = {"content": "Seed first thought accidentally returned as an answer"}
    if partial:
        message["reasoning_content"] = "Se"
    result, owner, saved, chunks = await _submit(
        tmp_path, streaming, lambda payload: wire_reply(payload, message), monkeypatch
    )
    assert owner.status == saved["assistant_generation_state"] == "failed"
    assert json.loads(saved["metadata_json"])["reasoning_prefill_retry_required"]
    assert owner.thinking is None
    assert saved["thinking_blocks_json"] is None
    for text in (chunks, result.visible_copy, owner.content, saved["content"]):
        assert "Seed" not in text
        assert "first thought" not in text
    assert "Seed" not in saved["metadata_json"]


async def test_answer_after_split_echo_preserves_generated_output(
    tmp_path, monkeypatch
):
    def reply(payload):
        events = [
            {"reasoning_content": "Se"},
            {"reasoning_content": "ed generated", "content": "An"},
            {"content": "swer"},
        ]
        body = "".join(
            "data: " + json.dumps({"choices": [{"delta": event}]}) + "\n\n"
            for event in events
        )
        return httpx.Response(200, text=body + "data: [DONE]\n\n")

    _, owner, saved, chunks = await _submit(tmp_path, True, reply, monkeypatch)
    assert owner.status == "complete"
    assert chunks == owner.content == saved["content"] == "Answer"
    assert "".join(block.text for block in owner.thinking.blocks) == " generated"
    assert "Seed" not in saved["thinking_blocks_json"]


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("scoped", [False, True], ids=["direct", "bridge"])
async def test_empty_stream_retry_captures_only_verified_answer(valid, scoped):
    from Tests.Chat.test_local_reasoning_prefill import SEED, supported
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
        ConsoleProviderStreamSignals,
    )
    from tldw_chatbook.Chat.reasoning_prefill_output import PrefillEchoError

    metadata = responder([])
    usage = {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}

    def respond(request):
        if request.method == "GET":
            return metadata(request)
        payload = json.loads(request.content)
        if payload["stream"]:
            return wire_reply(payload, {}, usage)
        message = {"content": "Answer" if valid else "Unverified private answer"}
        if valid:
            message["reasoning_content"] = SEED.value.text + "generated"
        return wire_reply(payload, message)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="local-model",
            base_url="http://localhost:9099",
            ready=True,
            streaming=True,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
        output = []
        with nullcontext() if valid else pytest.raises(PrefillEchoError):
            async for event in gateway.stream_chat(
                resolution,
                [{"role": "user", "content": "Question"}],
                reasoning_prefill=SEED,
                signals=signals.new_usage_call() if scoped else signals,
            ):
                output.append(event)
        assert signals.completed_usage_payloads == [usage]
        assert not signals._active_usage_payloads
        if scoped:
            # The bridge keeps its own single exchange for this call.
            (answer,) = signals.exchange_captures()
        else:
            initial, answer = signals.exchange_captures()
            assert "retry_of" in answer.request
            assert initial.response["content"] == ""
        assert answer.status == ("complete" if valid else "error")
        assert answer.response["content"] == ("Answer" if valid else "")
        assert [item for item in output if isinstance(item, str)] == (
            ["Answer"] if valid else []
        )
