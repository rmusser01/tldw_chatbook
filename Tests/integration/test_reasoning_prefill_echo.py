"""Native answer publication must follow the provider's declared reasoning echo."""

import json
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace

import httpx
import pytest

from Helper_Scripts.QA import reasoning_prefill as qa
from Tests.Chat.test_console_provider_gateway import (
    _capture_on_prepared_request,
    _SettlementBoundary,
)
from Tests.Chat.test_local_reasoning_prefill import SEED, supported
from Tests.Chat.test_reasoning_prefill_bridge import wire_reply
from Tests.integration.test_reasoning_prefill_end_to_end import CONFIG
from Tests.integration.test_reasoning_prefill_final_fixes import responder
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
)
from tldw_chatbook.Chat.console_trace_models import TraceCallState
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    ConsoleTraceCaptureMode,
)
from tldw_chatbook.Chat.reasoning_prefill import PrefillUnsupportedError, PrefillValue
from tldw_chatbook.Chat.reasoning_prefill_output import PrefillEchoError
from tldw_chatbook.Chat.session_usage import session_usage
from tldw_chatbook.Provider_Contract import ChatProviderError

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


@asynccontextmanager
async def _native_exchange(reply, *, streaming, signals):
    metadata = responder([])
    boundaries = []

    def boundary_factory(*_args):
        boundary = _SettlementBoundary()
        boundary.identity = SimpleNamespace(
            run_id="native", call_sequence=len(boundaries)
        )
        boundaries.append(boundary)
        return boundary

    def respond(request):
        if request.method == "GET":
            return metadata(request)
        return reply(json.loads(request.content))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, trace_call_boundary_factory=boundary_factory
        )
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            model="local-model",
            base_url="http://localhost:9099",
            ready=True,
            streaming=streaming,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        if signals is None:
            stream = gateway.stream_chat(
                resolution,
                [{"role": "user", "content": "Question"}],
                reasoning_prefill=SEED,
            )
            yield stream, boundaries
            return
        control = _capture_on_prepared_request(gateway, resolution)
        prepared = gateway.prepare_chat_request(
            resolution,
            control.semantic,
            reasoning_prefill=SEED,
            route=ConsoleRequestRoute.FRESH,
            capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
        )
        yield (
            gateway.stream_chat(
                resolution,
                prepared,
                signals=signals,
                route=ConsoleRequestRoute.FRESH,
                capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
            ),
            boundaries,
        )


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("scoped", [False, True], ids=["direct", "bridge"])
async def test_empty_stream_retry_captures_only_verified_answer(valid, scoped):
    stream_usage = {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}
    retry_usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    def reply(payload):
        if payload["stream"]:
            return wire_reply(payload, {}, stream_usage)
        message = {"content": "Answer" if valid else "Unverified private answer"}
        if valid:
            message["reasoning_content"] = SEED.value.text + "generated"
        return wire_reply(payload, message, retry_usage)

    signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    view = signals.new_usage_call() if scoped else signals
    output = []
    async with _native_exchange(reply, streaming=True, signals=view) as (
        stream,
        traces,
    ):
        before = session_usage().snapshot()
        with nullcontext() if valid else pytest.raises(PrefillEchoError):
            async for event in stream:
                output.append(event)
        after = session_usage().snapshot()

    assert signals.completed_usage_payloads == [stream_usage, retry_usage]
    assert not signals._active_usage_payloads
    assert after.exact_tokens - before.exact_tokens == 15
    assert after.calls - before.calls == 2
    if scoped:
        assert view.logical_usage_snapshots() == (stream_usage, retry_usage)
    initial, answer = signals.exchange_captures()
    assert (initial.run_tag, initial.seq) == ("native", 0)
    assert (answer.run_tag, answer.seq) == ("native", 1)
    assert "retry_of" in answer.request
    assert initial.response["content"] == ""
    assert initial.status == "error"
    assert json.loads(initial.usage_json)["uncached_input"] == 5
    assert json.loads(answer.usage_json)["uncached_input"] == 7
    assert json.loads(answer.usage_json)["output"] == 3
    assert answer.status == ("complete" if valid else "error")
    assert answer.response["content"] == ("Answer" if valid else "")
    assert [item for item in output if isinstance(item, str)] == (
        ["Answer"] if valid else []
    )
    first, retry = traces
    assert first.settlements == [(None, TraceCallState.ERROR, stream_usage)]
    ((response, outcome, usage),) = retry.settlements
    assert usage == retry_usage
    assert outcome == (TraceCallState.COMPLETE if valid else TraceCallState.ERROR)
    if not valid:
        assert response is None


@pytest.mark.parametrize(
    "streaming,message,error",
    [
        (False, {"content": "Private answer"}, PrefillEchoError),
        (
            False,
            {"content": "Private answer", "reasoning_content": " F"},
            PrefillEchoError,
        ),
        (False, {}, PrefillEchoError),
        (True, {"reasoning_content": " F"}, PrefillEchoError),
        (False, {"reasoning_content": SEED.value.text}, PrefillUnsupportedError),
        (True, {"reasoning_content": SEED.value.text}, PrefillUnsupportedError),
    ],
    ids=[
        "missing",
        "partial",
        "empty",
        "partial-stream",
        "no-answer",
        "no-answer-stream",
    ],
)
async def test_failed_echo_or_empty_answer_is_an_exchange_error(
    streaming, message, error
):
    signals = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    async with _native_exchange(
        lambda payload: wire_reply(payload, message, usage),
        streaming=streaming,
        signals=signals,
    ) as (stream, traces):
        with pytest.raises(error):
            await anext(stream)
    (capture,) = signals.exchange_captures()
    assert capture.status == "error"
    assert capture.response["content"] == ""
    assert traces[0].settlements == [(None, TraceCallState.ERROR, usage)]


async def test_native_retry_without_signals_still_records_usage_in_session_ledger():
    def reply(payload):
        if payload["stream"]:
            return wire_reply(payload, {}, {"prompt_tokens": 5, "completion_tokens": 0})
        return wire_reply(
            payload,
            {"content": "Answer", "reasoning_content": SEED.value.text},
            {"prompt_tokens": 7, "completion_tokens": 3},
        )

    async with _native_exchange(reply, streaming=True, signals=None) as (stream, _):
        before = session_usage().snapshot()
        output = [event async for event in stream]
        after = session_usage().snapshot()
    assert output == ["Answer"]
    assert after.exact_tokens - before.exact_tokens == 15
    assert after.calls - before.calls == 2


async def test_native_retry_http_failure_preserves_both_exchange_owners():
    usage = {"prompt_tokens": 5, "completion_tokens": 0}

    def reply(payload):
        if payload["stream"]:
            return wire_reply(payload, {}, usage)
        return httpx.Response(503, text="Unverified private answer")

    aggregate = ConsoleProviderStreamSignals(exchange_capture_enabled=True)
    view = aggregate.new_usage_call()
    async with _native_exchange(reply, streaming=True, signals=view) as (
        stream,
        traces,
    ):
        with pytest.raises(ChatProviderError):
            await anext(stream)
    first, retry = aggregate.exchange_captures()
    assert "retry_of" in retry.request
    assert first.status == retry.status == "error"
    assert first.response["content"] == retry.response["content"] == ""
    assert view.logical_usage_snapshots() == (usage, None)
    assert aggregate.completed_usage_payloads == [usage]
    assert not aggregate._active_usage_payloads
    assert traces[0].settlements == [(None, TraceCallState.ERROR, usage)]
    assert traces[1].settlements == [(None, TraceCallState.ERROR, None)]
