"""Native reasoning tool owners remain exact and target-bound."""

import json
from dataclasses import replace

import pytest

from tldw_chatbook.Chat.provider_continuation import (
    ContinuationCall,
    ContinuationConflictError,
    ContinuationRestoreTarget,
    ContinuationResult,
    ContinuationRound,
    ContinuationValidationError,
    NativeContinuationTarget,
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
    parse_provider_continuation_json,
    validate_continuation_restore,
)


def _native_target():
    return NativeContinuationTarget(
        endpoint_key="sha256:destination",
        server_version="server-build",
        template_sha256="a" * 64,
        served_model_sha256="b" * 64,
    )


def _checkpoint():
    return ProviderContinuationCheckpoint(
        schema_version=4,
        checkpoint_revision=1,
        provider="llama_cpp",
        protocol="chat_completions",
        model="qualified-model",
        api_base_url="http://localhost:9099/v1",
        state="active",
        rounds=(
            ContinuationRound(
                assistant_content="",
                reasoning_blocks=(" \tSeed generated",),
                calls=(
                    ContinuationCall(
                        call_id="call-1",
                        name="calculator",
                        arguments='{"expression":"1+1"}',
                        state="pending",
                    ),
                ),
            ),
        ),
        native_target=_native_target(),
    )


def test_local_v4_checkpoint_round_trips_exact_protected_tool_reasoning():
    checkpoint = _checkpoint()
    raw = dump_provider_continuation_json(checkpoint)
    assert parse_provider_continuation_json(raw) == checkpoint
    assert json.loads(raw)["native_target"] == {
        "endpoint_key": "sha256:destination",
        "server_version": "server-build",
        "template_sha256": "a" * 64,
        "served_model_sha256": "b" * 64,
    }
    assert "Seed" not in repr(checkpoint)


@pytest.mark.parametrize(
    "field,value",
    [
        ("endpoint_key", "changed"),
        ("server_version", "changed"),
        ("template_sha256", "c" * 64),
        ("served_model_sha256", "d" * 64),
    ],
)
def test_local_restore_requires_every_current_native_target_fact(field, value):
    checkpoint = _checkpoint()
    target = ContinuationRestoreTarget(
        provider="llama_cpp",
        model=checkpoint.model,
        protocol="chat_completions",
        api_base_url=checkpoint.api_base_url,
        native_target=replace(_native_target(), **{field: value}),
    )
    with pytest.raises(ContinuationConflictError):
        validate_continuation_restore(checkpoint, target)
    validate_continuation_restore(
        checkpoint, replace(target, native_target=_native_target())
    )


def test_local_v4_cannot_be_downgraded_or_restored_without_fresh_context():
    checkpoint = _checkpoint()
    with pytest.raises(ContinuationValidationError):
        dump_provider_continuation_json(replace(checkpoint, schema_version=1))
    target = ContinuationRestoreTarget(
        provider="llama_cpp",
        model=checkpoint.model,
        protocol="chat_completions",
        api_base_url=checkpoint.api_base_url,
    )
    with pytest.raises(ContinuationConflictError):
        validate_continuation_restore(checkpoint, target)


def test_local_completed_final_round_requires_preceding_real_tool_owner():
    checkpoint = _checkpoint()
    final = ContinuationRound(
        assistant_content="answer", reasoning_blocks=("final thought",), calls=()
    )
    call = replace(
        checkpoint.rounds[0].calls[0], state="completed", result=ContinuationResult("2")
    )
    completed = replace(
        checkpoint,
        state="complete",
        rounds=(replace(checkpoint.rounds[0], calls=(call,)), final),
    )
    assert (
        parse_provider_continuation_json(dump_provider_continuation_json(completed))
        == completed
    )
    with pytest.raises(ContinuationValidationError):
        dump_provider_continuation_json(replace(completed, rounds=(final,)))


def test_seeded_deepseek_tool_owner_keeps_legacy_v1_final_shape():
    from tldw_chatbook.Chat.provider_continuation import build_native_tool_continuation

    target = ContinuationRestoreTarget(
        provider="deepseek",
        model="model",
        protocol="chat_completions",
        api_base_url="https://api.deepseek.com/beta",
    )
    calls = [
        {
            "id": "tool-1",
            "function": {"name": "calculator", "arguments": '{"expression":"1+1"}'},
        }
    ]
    initial = build_native_tool_continuation(
        current=None,
        target=target,
        assistant_content="",
        reasoning_text=" \tSeedgenerated",
        tool_calls=calls,
    )
    assert initial.schema_version == 1
    assert initial.rounds[0].reasoning_blocks == (" \tSeedgenerated",)
    completed_call = replace(
        initial.rounds[0].calls[0], state="completed", result=ContinuationResult("2")
    )
    current = replace(
        initial, rounds=(replace(initial.rounds[0], calls=(completed_call,)),)
    )
    final = build_native_tool_continuation(
        current=current,
        target=target,
        assistant_content="answer",
        reasoning_text="later",
        tool_calls=[],
    )
    assert final.state == "complete"
    assert final.rounds == current.rounds
    assert (
        parse_provider_continuation_json(dump_provider_continuation_json(final))
        == final
    )
    assert "native_target" not in json.loads(dump_provider_continuation_json(final))


def test_immediate_final_never_creates_a_durable_seed_owner():
    from tldw_chatbook.Chat.provider_continuation import build_native_tool_continuation

    target = ContinuationRestoreTarget(
        provider="llama_cpp",
        model="model",
        protocol="chat_completions",
        api_base_url="http://localhost:9099",
        native_target=_native_target(),
    )
    assert (
        build_native_tool_continuation(
            current=None,
            target=target,
            assistant_content="answer",
            reasoning_text="Seedgenerated",
            tool_calls=[],
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("stale_at", [None, "prepare", "dispatch", "replacement"])
async def test_actual_local_native_tool_response_keeps_full_owner_and_suffix(
    streaming, stale_at
):
    import httpx

    from Tests.Chat.test_local_reasoning_prefill import SEED, supported
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
        ProviderThinkingDelta,
        ProviderToolCalls,
    )

    posted = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/model",
                },
            )
        payload = json.loads(request.content)
        posted.append(payload)
        if len(posted) == 2:
            message = {"content": "Final answer", "reasoning_content": "after tools"}
            if payload["stream"]:
                return httpx.Response(
                    200,
                    text="data: "
                    + json.dumps(
                        {"choices": [{"delta": message, "finish_reason": "stop"}]}
                    )
                    + "\n\ndata: [DONE]\n\n",
                )
            return httpx.Response(
                200, json={"choices": [{"message": message, "finish_reason": "stop"}]}
            )
        if payload["stream"]:
            fragments = [
                {"reasoning_content": SEED.value.text[:4]},
                {"reasoning_content": SEED.value.text[4:] + "generated"},
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "tool-1",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression":',
                            },
                        }
                    ]
                },
                {"tool_calls": [{"index": 0, "function": {"arguments": '"1+1"}'}}]},
            ]
            text = "".join(
                "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"
                for delta in fragments
            )
            return httpx.Response(
                200,
                text=text
                + 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": SEED.value.text + "generated",
                            "tool_calls": [
                                {
                                    "id": "tool-1",
                                    "type": "function",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"expression":"1+1"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client,
            chat_api_call_fn=lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("Native request entered ordinary transport")
            ),
        )
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), supports_tools=True
        )
        resolution = await gateway._resolve_reasoning_history(
            ConsoleProviderResolution(
                provider="llama_cpp",
                execution_key="llama_cpp",
                model="alias",
                base_url="http://localhost:9099",
                ready=True,
                streaming=streaming,
            ),
            {},
        )
        await gateway.refresh_native_continuation_identity(resolution)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "calculator",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                    },
                },
            }
        ]
        prepared = gateway.prepare_chat_request(
            resolution,
            [{"role": "user", "content": "Solve"}],
            tools=tools,
            reasoning_prefill=SEED,
        )
        output = [item async for item in gateway.stream_chat(resolution, prepared)]
        assert (
            "".join(
                item.text for item in output if isinstance(item, ProviderThinkingDelta)
            )
            == "generated"
        )
        assert all(
            item.prefill_replay_eligible is False
            for item in output
            if isinstance(item, ProviderThinkingDelta)
        )
        terminal = [item for item in output if isinstance(item, ProviderToolCalls)][-1]
        assert terminal.metadata.provider_continuation.rounds[0].reasoning_blocks == (
            SEED.value.text + "generated",
        )
        assert terminal.tool_calls[0]["function"]["arguments"] == '{"expression":"1+1"}'
        from tldw_chatbook.Chat.console_prepared_request import (
            CONTINUATION_OWNER_KEY,
            build_console_request,
        )
        from tldw_chatbook.Chat.provider_continuation import (
            ContinuationOwnerGroup,
            transition_provider_call,
        )

        checkpoint = terminal.metadata.provider_continuation
        checkpoint = transition_provider_call(
            checkpoint, call_id="tool-1", expected_revision=1, target="executing"
        )
        checkpoint = transition_provider_call(
            checkpoint,
            call_id="tool-1",
            expected_revision=2,
            target="completed",
            result=ContinuationResult("2"),
        )
        rows = [
            {"role": "user", "content": "Solve"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": list(terminal.tool_calls),
                CONTINUATION_OWNER_KEY: "owner",
            },
            {"role": "tool", "tool_call_id": "tool-1", "content": "2"},
        ]
        group = ContinuationOwnerGroup("owner", checkpoint, checkpoint.rounds)
        target = ContinuationRestoreTarget(
            provider="llama_cpp",
            model=checkpoint.model,
            protocol="chat_completions",
            api_base_url=checkpoint.api_base_url,
            native_target=checkpoint.native_target,
        )
        semantic = build_console_request(
            rows, tools=tools, continuation_groups=(group,)
        )
        if stale_at == "prepare":
            gateway._native_metadata_cache.clear()
            with pytest.raises(ContinuationConflictError):
                gateway.prepare_chat_request(
                    resolution, semantic, continuation_target=target
                )
            assert len(posted) == 1
            return
        followup = gateway.prepare_chat_request(
            resolution, semantic, continuation_target=target
        )
        if stale_at in {"dispatch", "replacement"}:
            if stale_at == "dispatch":
                gateway._native_metadata_cache.clear()
            else:
                gateway._native_metadata_cache = {
                    key: (*value[:3], "f" * 64)
                    for key, value in gateway._native_metadata_cache.items()
                }
            with pytest.raises(ContinuationConflictError):
                _ = [item async for item in gateway.stream_chat(resolution, followup)]
            assert len(posted) == 1
            return
        later = [item async for item in gateway.stream_chat(resolution, followup)]
        assert "Final answer" in later
        final = [item for item in later if isinstance(item, ProviderToolCalls)][
            -1
        ].metadata.provider_continuation
        assert final.state == "complete"
        assert final.rounds[0] == checkpoint.rounds[0]
        assert final.rounds[-1].reasoning_blocks == ("after tools",)
    assert len(posted) == 2
    assert (
        posted[1]["messages"][-2]["reasoning_content"] == SEED.value.text + "generated"
    )
    assert posted[1]["messages"][-1]["role"] == "tool"
    assert posted[0]["tools"] == tools
    assert posted[0]["messages"][-1]["reasoning_content"] == SEED.value.text


@pytest.mark.parametrize(
    "field",
    ["endpoint_key", "server_version", "template_sha256", "served_model_sha256"],
)
def test_local_v4_missing_fresh_identity_never_reads_as_valid(field):
    raw = json.loads(dump_provider_continuation_json(_checkpoint()))
    del raw["native_target"][field]
    with pytest.raises(ContinuationValidationError):
        parse_provider_continuation_json(raw)


def test_local_v4_rejects_unknown_identity_fields_without_private_errors():
    raw = json.loads(dump_provider_continuation_json(_checkpoint()))
    raw["native_target"]["seed"] = "PRIVATE-CANARY"
    with pytest.raises(ContinuationValidationError) as exc:
        parse_provider_continuation_json(raw)
    assert "PRIVATE-CANARY" not in str(exc.value)
    assert exc.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "streaming, malformed",
    [
        (True, "missing-name"),
        (False, "missing-name"),
        (True, "invalid-json"),
        (True, "null-entry"),
        (False, "null-entry"),
        (True, "string-container"),
        (False, "string-container"),
    ],
)
async def test_native_malformed_response_fails_once_without_private_error(
    streaming, malformed
):
    import httpx

    from Tests.Chat.test_local_reasoning_prefill import SEED, supported
    from tldw_chatbook.Chat.Chat_Deps import ChatProviderError
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )

    posted = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/model",
                },
            )
        posted.append(request)
        message = {
            "tool_calls": [
                {"index": 0, "id": "PRIVATE-CANARY", "function": {"arguments": "{}"}}
            ]
        }
        if malformed == "null-entry":
            message["tool_calls"] = [None]
        elif malformed == "string-container":
            message["tool_calls"] = "invalid-PRIVATE-CANARY"
        if streaming:
            data = (
                "PRIVATE-CANARY"
                if malformed == "invalid-json"
                else json.dumps({"choices": [{"delta": message}]})
            )
            return httpx.Response(200, text="data: " + data + "\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), supports_tools=True
        )
        resolution = await gateway._resolve_reasoning_history(
            ConsoleProviderResolution(
                provider="llama_cpp",
                execution_key="llama_cpp",
                model="alias",
                base_url="http://localhost:9099",
                ready=True,
                streaming=streaming,
            ),
            {},
        )
        await gateway.refresh_native_continuation_identity(resolution)
        prepared = gateway.prepare_chat_request(
            resolution,
            [{"role": "user", "content": "Solve"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            reasoning_prefill=SEED,
        )
        with pytest.raises(ChatProviderError) as exc:
            _ = [item async for item in gateway.stream_chat(resolution, prepared)]
        assert "PRIVATE-CANARY" not in str(exc.value)
        assert len(posted) == 1


@pytest.mark.asyncio
async def test_ordinary_local_tools_keep_existing_generic_route():
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )

    calls = []

    def ordinary(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": "ordinary answer"}}]}

    gateway = ConsoleProviderGateway(chat_api_call_fn=ordinary)
    resolution = ConsoleProviderResolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="alias",
        base_url="http://localhost:9099",
        ready=True,
        streaming=False,
    )
    tools = [
        {
            "type": "function",
            "function": {"name": "calculator", "parameters": {"type": "object"}},
        }
    ]
    prepared = gateway.prepare_chat_request(
        resolution, [{"role": "user", "content": "Solve"}], tools=tools
    )
    result = [item async for item in gateway.stream_chat(resolution, prepared)]
    assert "ordinary answer" in result
    assert len(calls) == 1
    assert calls[0]["tools"] == tools
    assert "native_prefill_request" not in calls[0]


def test_shared_round_projection_requires_results_for_dispatch_but_recovers_pending_stubs():
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.provider_continuation import continuation_round_messages

    checkpoint = _checkpoint()
    with pytest.raises(ContinuationValidationError):
        continuation_round_messages(checkpoint.rounds, require_results=True)
    recovered = ConsoleProviderGateway().expand_provider_continuation(checkpoint)
    assert len(recovered) == 1
    assert recovered[0]["reasoning_content"] == " \tSeed generated"
    assert recovered[0]["tool_calls"][0]["id"] == "call-1"
    round_ = checkpoint.rounds[0]
    call = replace(round_.calls[0], state="completed", result=ContinuationResult("2"))
    rows = continuation_round_messages(
        (replace(round_, calls=(call,)),), require_results=True
    )
    assert rows[0] == recovered[0]
    assert rows[1] == {"role": "tool", "tool_call_id": "call-1", "content": "2"}
