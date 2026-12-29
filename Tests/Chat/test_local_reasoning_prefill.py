"""Local native input requires fresh identity and one preserved wire owner."""

import hashlib
import json
from dataclasses import replace

import httpx
import pytest

from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillCapability,
    PrefillSnapshot,
    PrefillTarget,
    PrefillUnsupportedError,
    PrefillValue,
)
from tldw_chatbook.LLM_Calls.reasoning_prefill import build_native_prefill_payload

pytestmark = pytest.mark.bootstrap_profile


SEED = PrefillSnapshot("turn", PrefillValue(text=" First,\nλ "), "next_send", 1)
TARGET = PrefillTarget(
    provider="llama_cpp",
    api_mode="chat_completions",
    endpoint_key="test",
    model="alias",
    server_version="test-build",
    template_sha256="f" * 64,
    served_model_sha256="a" * 64,
    thinking_enabled=None,
    tools_enabled=False,
    response_prefill=False,
)


def supported(target):
    return PrefillCapability(
        target=target,
        status="supported",
        reason_code="qualified",
        wire_format="llamacpp_reasoning",
        echo="full",
        supports_tools=False,
        supports_response_prefill=False,
        evidence_ref="test-only",
    )


def test_native_projection_preserves_exact_seed_and_default_thinking():
    source = {"model": "alias", "messages": [{"role": "user", "content": "Solve"}]}
    result = build_native_prefill_payload(
        source, target=TARGET, capability=supported(TARGET), seed=SEED
    )
    assert result["messages"] == [
        source["messages"][0],
        {"role": "assistant", "content": "", "reasoning_content": " First,\nλ "},
    ]
    assert "chat_template_kwargs" not in result
    assert len(source["messages"]) == 1


@pytest.mark.parametrize(
    "field", ["server_version", "template_sha256", "served_model_sha256"]
)
def test_missing_local_identity_refuses_even_test_qualification(field):
    target = replace(TARGET, **{field: None})
    with pytest.raises(PrefillUnsupportedError):
        build_native_prefill_payload(
            {"messages": []}, target=target, capability=supported(target), seed=SEED
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_fresh_metadata_reaches_prepared_and_actual_local_wire(streaming):
    posted = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "test-build",
                    "chat_template": "test-template",
                    "model_path": "/private/model.gguf",
                },
            )
        posted.append(json.loads(request.content))
        message = {
            "content": "done",
            "reasoning_content": SEED.value.text + "continued",
        }
        if posted[-1]["stream"]:
            return httpx.Response(
                200,
                text="data: "
                + json.dumps({"choices": [{"delta": message}]})
                + "\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
            streaming=streaming,
        )
        with pytest.raises(PrefillUnsupportedError):
            gateway.prepare_chat_request(
                resolution,
                [{"role": "user", "content": "Solve"}],
                reasoning_prefill=SEED,
            )
        await gateway.refresh_native_continuation_identity(resolution)
        resolution = await gateway._resolve_reasoning_history(resolution, {})
        assert "/private/model.gguf" not in repr(gateway._native_metadata_cache)
        prepared = gateway.prepare_chat_request(
            resolution, [{"role": "user", "content": "Solve"}], reasoning_prefill=SEED
        )
        assert (
            prepared.reasoning_prefill_capability.target.served_model_sha256
            == hashlib.sha256(b"/private/model.gguf").hexdigest()
        )
        output = [item async for item in gateway.stream_chat(resolution, prepared)]
        assert "done" in output
    assert len(posted) == 1
    assert posted[0]["messages"][-1] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": " First,\nλ ",
    }
    assert posted[0].get("chat_template_kwargs", {}).get("enable_thinking") is not False
    assert sum("reasoning_content" in row for row in posted[0]["messages"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["expired", "failure", "build_info", "chat_template", "model_path"]
)
async def test_identity_expiry_failure_and_replacement_refuse_old_owner(
    monkeypatch, change
):
    import tldw_chatbook.Chat.console_provider_gateway as module

    now = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    props = {
        "build_info": "build",
        "chat_template": "template",
        "model_path": "/private/original.gguf",
    }
    posts = []

    def respond(request):
        if request.url.path == "/props":
            return (
                httpx.Response(503)
                if change == "failure" and now[0] > 100
                else httpx.Response(200, json=props)
            )
        posts.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "done",
                            "reasoning_content": SEED.value.text + "continued",
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
            streaming=False,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        prepared = gateway.prepare_chat_request(
            resolution, [{"role": "user", "content": "Solve"}], reasoning_prefill=SEED
        )
        now[0] += module.REASONING_METADATA_TTL_SECONDS + 1
        if change in props:
            props[change] += "-changed"
        if change != "expired":
            await gateway.refresh_native_continuation_identity(resolution)
        with pytest.raises(PrefillUnsupportedError):
            _ = [item async for item in gateway.stream_chat(resolution, prepared)]
    assert posts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["terminal", "empty-eof", "role-only-eof", "partial-answer", "partial-batch"],
)
async def test_stream_fallback_preserves_same_native_owner(case):
    from tldw_chatbook.Chat.Chat_Deps import ChatProviderError
    from tldw_chatbook.Chat.console_provider_gateway import ProviderToolCalls

    tools = None
    stream_body = "data: [DONE]\n\n" if case == "terminal" else ""
    if case == "role-only-eof":
        stream_body = 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
    if case in {"partial-answer", "partial-batch"}:
        delta = {"reasoning_content": SEED.value.text + "continued"}
        if case == "partial-answer":
            delta["content"] = "par"
        else:
            tools = [{"type": "function", "function": {"name": "calculator"}}]
            delta["tool_calls"] = [
                {
                    "index": 0,
                    "id": "tool-1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{}"},
                }
            ]
        stream_body = "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"

    posts = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        posts.append(json.loads(request.content))
        if posts[-1]["stream"]:
            return httpx.Response(200, text=stream_body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "done",
                            "reasoning_content": SEED.value.text + "continued",
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), supports_tools=bool(tools)
        )
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        stream = gateway.stream_chat(
            resolution,
            [{"role": "user", "content": "Solve"}],
            tools=tools,
            reasoning_prefill=SEED,
        )
        if "[DONE]" not in stream_body:
            with pytest.raises(ChatProviderError):
                async for item in stream:
                    assert not isinstance(item, ProviderToolCalls)
                    if case in {"empty-eof", "role-only-eof"}:
                        pytest.fail("Incomplete native stream produced output")
            assert [item["stream"] for item in posts] == [True]
            return
        output = [item async for item in stream]
        assert "done" in output
    assert [item["stream"] for item in posts] == [True, False]
    assert posts[0]["messages"] == posts[1]["messages"]
    assert posts[1].get("chat_template_kwargs", {}).get("enable_thinking") is not False


@pytest.mark.asyncio
async def test_direct_llama_stream_tool_call_arguments_keep_the_watchdog_fed(
    monkeypatch,
):
    """TASK-47845: the direct llama.cpp path accumulates tool calls too.

    Its argument fragments, one every 0.05 s for about a second, must reach a
    0.3 s stall watchdog as progress; the merged call still ends the stream.
    """
    import asyncio

    from tldw_chatbook.Chat import console_tool_call_stream as stream_module
    from tldw_chatbook.Chat.console_provider_gateway import (
        ProviderToolCallProgress,
        ProviderToolCalls,
    )
    from tldw_chatbook.Chat.stream_stall_watchdog import watch_content_stalls

    monkeypatch.setattr(stream_module, "_TOOL_CALL_PROGRESS_INTERVAL_SECONDS", 0.02)
    tools = [{"type": "function", "function": {"name": "calculator"}}]
    pieces = ['{"expression": "'] + ["1+"] * 18 + ['1"}']
    frames = [{"reasoning_content": SEED.value.text + "continued"}]
    frames.append(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "tool-1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": ""},
                }
            ]
        }
    )
    frames += [
        {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}
        for piece in pieces
    ]

    async def body():
        for delta in frames:
            await asyncio.sleep(0.05)
            yield ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()
        yield b"data: [DONE]\n\n"

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        return httpx.Response(200, content=body())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), supports_tools=True
        )
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        stream = gateway.stream_chat(
            resolution,
            [{"role": "user", "content": "Solve"}],
            tools=tools,
            reasoning_prefill=SEED,
        )
        # The first window also covers request setup; the gaps are the point.
        watched = watch_content_stalls(stream, 0.3, first_item_timeout_seconds=5.0)
        items = [item async for item in watched]

    assert isinstance(items[-1], ProviderToolCalls)
    assert items[-1].tool_calls[0]["function"]["arguments"] == "".join(pieces)
    progress = [item for item in items if isinstance(item, ProviderToolCallProgress)]
    assert len(progress) >= 10
    assert {item.name for item in progress} == {"calculator"}
    assert not any(isinstance(item, str) and item.strip() for item in items)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "cut_off"),
    [
        ('{"path": "a.txt", "content": "half a fi', True),
        # PR #4418 review round 2: json.loads raises RecursionError here.
        ('{"path": "a.txt", "content": ' + "[" * 100_000, True),
        ('{"path": "a.txt"}', False),
    ],
    ids=["cut-off", "cut-off-deeply-nested", "complete"],
)
async def test_direct_llama_tool_call_cut_off_at_max_tokens_names_the_tool(
    arguments, cut_off
):
    """PR #4319 review (Important 1): the direct native route refused a call
    cut off by Max tokens as "Native local tool response is invalid." while
    the generic route ran it with ``{}`` arguments. Both now say the same:
    the reply stopped at Max tokens while writing that tool. A call whose
    arguments are complete still runs (negative control)."""
    from tldw_chatbook.Chat.console_provider_gateway import ProviderToolCalls
    from tldw_chatbook.Provider_Contract import ChatProviderError

    tools = [{"type": "function", "function": {"name": "fs_write"}}]
    call = {"index": 0, "id": "tool-1", "type": "function"}
    frames = [
        {"choices": [{"delta": {"reasoning_content": SEED.value.text + "go"}}]},
        {"choices": [{"delta": {"tool_calls": [
            {**call, "function": {"name": "fs_write", "arguments": arguments}}
        ]}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        return httpx.Response(200, content=body + "data: [DONE]\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = lambda target: replace(
            supported(target), supports_tools=True
        )
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
        )
        await gateway.refresh_native_continuation_identity(resolution)

        async def collect():
            return [
                item
                async for item in gateway.stream_chat(
                    resolution,
                    [{"role": "user", "content": "Write it"}],
                    tools=tools,
                    reasoning_prefill=SEED,
                )
            ]

        if not cut_off:
            items = await collect()
            assert isinstance(items[-1], ProviderToolCalls)
            assert items[-1].tool_calls[0]["function"]["arguments"] == arguments
            return
        with pytest.raises(ChatProviderError) as stopped:
            await collect()
    assert stopped.value.status_code == 400
    assert stopped.value.console_copy == (
        "Stopped at Max tokens while writing fs_write. Raise Max tokens (Chat "
        "settings ▸ Model and generation, Ctrl+O), then send again."
    )
    # PR #4418 review round 3: the direct route never projects the error, so
    # it is raised without the decoder's error (its .doc is the arguments).
    assert stopped.value.__context__ is None
    assert stopped.value.provider == "llama_cpp"


@pytest.mark.asyncio
async def test_controller_readiness_bootstrap_refreshes_before_sync_custody():
    from uuid import uuid4

    from Tests.Chat.test_reasoning_prefill_lifecycle import _arm_controller
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        assert request.url.path == "/props"
        return httpx.Response(
            200,
            json={
                "build_info": "build",
                "chat_template": "template",
                "model_path": "/private/model",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client, config_provider=dict)
        gateway.resolve_reasoning_prefill = lambda target: (
            supported(target)
            if target.server_version
            else replace(
                supported(target), status="unverified", reason_code="missing_identity"
            )
        )
        controller, store, session_id = _arm_controller(gateway)
        store.reasoning_prefill_state(session_id).set_next(SEED.value)
        configuration = controller.resolve_turn_configuration_snapshot(session_id)
        request = ConsoleTurnCustodyRequest(
            turn_id=str(uuid4()),
            session_id=session_id,
            draft="Solve",
            configuration=configuration,
        )
        with pytest.raises(PrefillUnsupportedError):
            controller.capture_reasoning_prefill_request(request)
        await controller.prepare_reasoning_prefill_admission(session_id, configuration)
        accepted = controller.capture_reasoning_prefill_request(
            replace(request, turn_id=str(uuid4()))
        )
        assert accepted.reasoning_prefill.value.text == " First,\nλ "
        assert accepted.reasoning_prefill_target.server_version == "build"


@pytest.mark.asyncio
async def test_capture_on_retains_native_wire_and_excludes_runtime_owner():
    from Tests.Chat.test_console_provider_gateway import _capture_on_prepared_request
    from tldw_chatbook.Chat.console_trace_provenance import (
        ConsoleRequestRoute,
        ConsoleTraceCaptureMode,
    )

    shadows = []
    posts = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        posts.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "done",
                            "reasoning_content": SEED.value.text + "continued",
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=dict, trace_shadow_sink=shadows.append
        )
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            execution_key="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
            streaming=False,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        control = _capture_on_prepared_request(gateway, resolution)
        prepared = gateway.prepare_chat_request(
            resolution,
            control.semantic,
            reasoning_prefill=SEED,
            route=ConsoleRequestRoute.FRESH,
            capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
        )
        output = [
            item
            async for item in gateway.stream_chat(
                resolution,
                prepared,
                route=ConsoleRequestRoute.FRESH,
                capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
            )
        ]
        assert [item for item in output if isinstance(item, str)] == ["done"]
    assert len(shadows) == 1 and shadows[0].available
    captured = json.dumps(shadows[0].boundary_kwargs)
    assert "reasoning_content" in captured
    assert "native_prefill_request" not in captured
    assert "submission_id" not in captured
    assert "reasoning_prefill_capability" not in captured
    assert posts[0]["messages"][-1]["reasoning_content"] == SEED.value.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["edit", "consume", "navigate", "navigate_back", "configuration"]
)
async def test_readiness_rejects_changed_origin_or_seed_before_reservation(change):
    import asyncio

    from Tests.Chat.test_reasoning_prefill_lifecycle import _arm_controller

    entered, release = asyncio.Event(), asyncio.Event()

    async def respond(request):
        if request.url.path == "/props":
            entered.set()
            await release.wait()
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"data": [{"id": "test-model"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client, config_provider=dict)
        controller, store, session_id = _arm_controller(gateway)
        state = store.reasoning_prefill_state(session_id)
        state.set_next(SEED.value)
        configuration = controller.resolve_turn_configuration_snapshot(session_id)
        pending = asyncio.create_task(
            controller.prepare_reasoning_prefill_admission(session_id, configuration)
        )
        await asyncio.wait_for(entered.wait(), 2)
        if change == "edit":
            state.set_next(PrefillValue(text="Replacement"))
        elif change == "consume":
            state.reserve("other")
            state.begin_attempt("other", "attempt")
            state.settle(
                "other", attempt_id="attempt", outcome="complete", dispatched=True
            )
        elif change in {"navigate", "navigate_back"}:
            store.create_session(title="Other")
            if change == "navigate_back":
                store.switch_session(session_id)
        else:
            controller.model = "different"
        release.set()
        with pytest.raises(PrefillUnsupportedError):
            await pending
        assert state.inspect()["reservation_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("failure", ["redirect", "private_error", "late_expiry"])
async def test_final_local_boundary_refuses_redirects_private_errors_and_expiry(
    monkeypatch, streaming, failure
):
    import tldw_chatbook.Chat.console_provider_gateway as module

    now = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    posts = []

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        posts.append(str(request.url))
        if failure == "redirect":
            if request.url.host == "localhost":
                return httpx.Response(
                    307,
                    headers={"location": "http://replacement:9099/v1/chat/completions"},
                )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "wrong"}}]}
            )
        if failure == "private_error":
            raise httpx.ReadError(SEED.value.text, request=request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "wrong"}}]}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
            streaming=streaming,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        prepared = gateway.prepare_chat_request(
            resolution, [{"role": "user", "content": "Solve"}], reasoning_prefill=SEED
        )

        async def before_dispatch():
            if failure == "late_expiry":
                now[0] += module.REASONING_METADATA_TTL_SECONDS + 1

        with pytest.raises(Exception) as caught:
            _ = [
                item
                async for item in gateway.stream_chat(
                    resolution, prepared, before_provider_dispatch=before_dispatch
                )
            ]
        error = caught.value
        while error is not None:
            assert SEED.value.text not in str(error)
            error = error.__context__
    assert not any("replacement" in url for url in posts)
    if failure == "late_expiry":
        assert posts == []
    elif failure == "private_error":
        assert len(posts) == 1


def test_recorded_complete_llama_boundary_matches_native_projection():
    from pathlib import Path

    record = json.loads(
        Path(
            "backlog/docs/evidence/reasoning-prefill-2026-09-13/render-reasoning_content.json"
        ).read_text()
    )
    authored = PrefillSnapshot(
        "record", PrefillValue(text="First, compute the units digit: "), "next_send", 1
    )
    target = replace(TARGET, thinking_enabled=True)
    projected = build_native_prefill_payload(
        {
            "messages": [
                {"role": "user", "content": "What is 17 + 25? Give a short answer."}
            ],
            "chat_template_kwargs": {"enable_thinking": True},
        },
        target=target,
        capability=supported(target),
        seed=authored,
    )
    assert projected == record["request"]
    prompt = record["response"]["prompt"]
    assert prompt.endswith(
        "<|turn>model\n<|channel>thought\nFirst, compute the units digit: "
    )
    assert prompt.count(authored.value.text) == 1


def test_vllm_boolean_qwen_continuation_remains_closed_and_unqualified():
    from pathlib import Path

    from transformers.utils.chat_template_utils import render_jinja_template

    from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

    template = Path("Tests/fixtures/reasoning_templates/qwen38.jinja").read_text()
    rendered, _ = render_jinja_template(
        [
            [
                {"role": "user", "content": "Solve"},
                {"role": "assistant", "content": "", "reasoning_content": " First,\n"},
            ]
        ],
        chat_template=template,
        continue_final_message=True,
        add_generation_prompt=False,
    )
    assert rendered[0].endswith("First,\n</think>")
    assert " First," not in rendered[0]
    target = replace(TARGET, provider="vllm")
    assert resolve_native_prefill(target).status == "unverified"
    with pytest.raises(PrefillUnsupportedError):
        build_native_prefill_payload(
            {"messages": []}, target=target, capability=supported(target), seed=SEED
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True])
async def test_ui_dispatch_bootstraps_local_identity_before_atomic_acceptance(queued):
    from uuid import uuid4

    from Tests.Chat.test_reasoning_prefill_lifecycle import _arm_controller, arm_queue
    from Tests.UI.test_console_prompt_queue import _calls, _ui_controller
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"data": [{"id": "test-model"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client, config_provider=dict)
        gateway.resolve_reasoning_prefill = lambda target: (
            supported(target)
            if target.server_version
            else replace(
                supported(target), status="unverified", reason_code="missing_identity"
            )
        )
        controller, store, session_id = _arm_controller(gateway)
        store.reasoning_prefill_state(session_id).set_next(SEED.value)
        configuration = controller.resolve_turn_configuration_snapshot(session_id)
        if queued:
            arm_queue(controller, session_id)
            state = store.reasoning_prefill_state(session_id)
            state.set_next(None)
            await controller.queue_prompt(
                session_id,
                text="Already waiting",
                expected_revision=controller.prompt_queue_registry.snapshot(
                    session_id
                ).revision,
            )
            state.set_next(SEED.value)
        ui = _ui_controller(controller, _calls())
        ui._capture_configuration = lambda _: configuration
        accepted = []

        def launch(draft, owner_id):
            request = ConsoleTurnCustodyRequest(
                turn_id=str(uuid4()),
                session_id=owner_id,
                draft=draft,
                configuration=configuration,
            )
            accepted.append(controller.capture_reasoning_prefill_request(request))
            return request.turn_id

        ui._launch_chain = launch
        result = await ui.dispatch("Solve", session_id=session_id)
        if queued:
            waiting = controller.prompt_queue_registry._states[session_id].waiting
            accepted = [
                entry.custody_request for entry in waiting if entry.text == "Solve"
            ]
        assert len(accepted) == 1, result
        assert accepted[0].reasoning_prefill.value == SEED.value
        assert accepted[0].reasoning_prefill_target.server_version == "build"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("body_kind", ["malformed", "error"])
async def test_success_status_provider_failures_do_not_retain_private_error_data(
    streaming, body_kind
):
    from loguru import logger

    from tldw_chatbook.Chat.Chat_Deps import ChatProviderError
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderStreamSignals

    broken = [False]

    def respond(request):
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "build_info": "build",
                    "chat_template": "template",
                    "model_path": "/private/model",
                },
            )
        payload = json.loads(request.content)
        if not broken[0]:
            body = {
                "choices": [
                    {
                        "delta" if payload["stream"] else "message": {
                            "content": "done",
                            "reasoning_content": SEED.value.text + "continued",
                        }
                    }
                ]
            }
        else:
            body = {"error": {"message": SEED.value.text}}
        raw = (
            json.dumps(body)
            if body_kind == "error" or not broken[0]
            else SEED.value.text
        )
        return httpx.Response(
            200,
            text=("data: " + raw + "\n\ndata: [DONE]\n\n")
            if payload["stream"]
            else raw,
        )

    logs = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        gateway.resolve_reasoning_prefill = supported
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
            streaming=streaming,
        )
        await gateway.refresh_native_continuation_identity(resolution)
        resolution = await gateway._resolve_reasoning_history(resolution, {})
        prepared = gateway.prepare_chat_request(
            resolution, [{"role": "user", "content": "Solve"}], reasoning_prefill=SEED
        )
        assert "done" in [
            item async for item in gateway.stream_chat(resolution, prepared)
        ]
        broken[0] = True
        sink = logger.add(lambda entry: logs.append(str(entry)))
        try:
            try:
                items = [
                    item
                    async for item in gateway.stream_chat(
                        resolution,
                        prepared,
                        signals=ConsoleProviderStreamSignals(
                            exchange_capture_enabled=False
                        ),
                    )
                ]
            except (ChatProviderError, json.JSONDecodeError) as exc:
                error = exc
                while error is not None:
                    assert SEED.value.text not in str(error)
                    assert SEED.value.text not in str(getattr(error, "doc", ""))
                    error = error.__context__
            else:
                assert SEED.value.text not in repr(items)
        finally:
            logger.remove(sink)
    assert SEED.value.text not in "".join(logs)
