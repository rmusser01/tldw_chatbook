"""Server-first context limits, bounded discovery, and shared consumers."""

import asyncio
from dataclasses import replace

import httpx
import pytest

from Tests.private_profile import private_profile_test
from tldw_chatbook.Chat.console_context_window import (
    ContextWindowCache,
    ContextWindowTarget,
    resolve_context_window,
)
from tldw_chatbook.Chat.console_session_settings import build_console_context_estimate
from tldw_chatbook.model_capabilities import ModelCapabilities


@pytest.fixture(autouse=True)
def known_capabilities(monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.model_capabilities._global_capabilities", ModelCapabilities({})
    )


@pytest.fixture(autouse=True)
def enabled_egress_policy(monkeypatch):
    """Exercise real URL policy with isolated settings and no host exemptions."""
    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)


@pytest.mark.parametrize("value", [None, 0, -1, True, "128000", 1.5, 10**400])
def test_invalid_server_window_uses_exact_model_before_family(value):
    result = resolve_context_window("openai", "gpt-4o", server_tokens=value)
    assert result.tokens == 128000
    assert result.source == "model catalog"


def test_priority_and_unknown_system_fallback():
    assert resolve_context_window("openai", "gpt-4o", server_tokens=4096).tokens == 4096
    assert resolve_context_window("anthropic", "unknown").tokens == 200000
    result = resolve_context_window("llama_cpp", "unknown.gguf")
    assert (result.tokens, result.verified) == (32000, False)
    estimate = build_console_context_estimate(
        [], "llama_cpp", "unknown.gguf", token_counter=lambda *args: 0
    )
    assert estimate.token_limit == result.tokens
    assert estimate.token_limit_verified is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "family,path,payload",
    [
        ("llama_cpp", "/props", {"default_generation_settings": {"n_ctx": 8192}}),
        ("vllm", "/v1/models", {"data": [{"id": "selected", "max_model_len": 8192}]}),
        (
            "ollama",
            "/api/ps",
            {"models": [{"name": "selected", "context_length": 8192}]},
        ),
    ],
)
async def test_server_capacity_and_authorization_are_cached(family, path, payload):
    calls = []

    async def handler(request):
        calls.append(request)
        assert request.url.path == path
        if path == "/props":
            assert dict(request.url.params) == {
                "model": "selected",
                "autoload": "false",
            }
        assert request.headers["authorization"] == "Bearer fake-test-key"
        return httpx.Response(200, json=payload)

    cache = ContextWindowCache()
    target = ContextWindowTarget(
        "custom-ep:a", family, "http://localhost:9000", "selected", "fake-test-key"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await cache.resolve(target, client)
        second = await cache.resolve(target, client)
    assert first == second
    assert (first.tokens, first.source, first.verified) == (
        8192,
        "server metadata",
        True,
    )
    assert len(calls) == 1
    assert "fake-test-key" not in repr(target)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "http://169.254.169.254",
        "http://[fd00:ec2::254]",
        "http://100.100.100.200",
        "http://metadata.google.internal",
    ],
)
async def test_metadata_egress_is_denied_before_request(endpoint):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200, json={"default_generation_settings": {"n_ctx": 8192}}
        )

    cache = ContextWindowCache()
    target = ContextWindowTarget("llama_cpp", "llama_cpp", endpoint, "selected")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await cache.resolve(target, client)
        assert await cache.resolve(target, client) == result
    assert requests == []
    assert result.tokens == 32000
    assert result.verified is False


@pytest.mark.asyncio
async def test_single_flight_and_identity_isolation():
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def handler(request):
        calls.append(request)
        entered.set()
        await release.wait()
        return httpx.Response(
            200, json={"data": [{"id": "selected", "max_model_len": 64000}]}
        )

    cache = ContextWindowCache()
    target = ContextWindowTarget(
        "custom-ep:a", "custom", "http://localhost:9000", "selected"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        one = asyncio.create_task(cache.resolve(target, client))
        await entered.wait()
        two = asyncio.create_task(cache.resolve(target, client))
        await asyncio.sleep(0)
        release.set()
        assert (await one).tokens == (await two).tokens == 64000
        assert len(calls) == 1
        for changes in (
            {"owner": "custom-ep:b"},
            {"api_key": "different"},
            {"model": "other"},
            {"endpoint": "http://localhost:9001"},
        ):
            await cache.resolve(replace(target, **changes), client)
        assert len(calls) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"data": [{"id": "other", "max_model_len": 999999}]},
        {"data": [{"id": "selected", "max_model_len": True}]},
        {"data": []},
    ],
)
async def test_invalid_or_unrelated_metadata_falls_back(payload):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        result = await ContextWindowCache().resolve(
            ContextWindowTarget("vllm", "vllm", "http://localhost:9000", "selected"),
            client,
        )
    assert result.tokens == 32000
    assert not result.verified


@pytest.mark.asyncio
async def test_timeout_failure_is_cached_from_completion_and_cancellation_settles_waiters():
    entered = asyncio.Event()
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        entered.set()
        await asyncio.Event().wait()

    target = ContextWindowTarget(
        "custom", "custom", "http://localhost:9000", "selected"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cache = ContextWindowCache(timeout=0.02)
        assert (await cache.resolve(target, client)).tokens == 32000
        assert (await cache.resolve(target, client)).tokens == 32000
        assert calls == 1
        cache = ContextWindowCache()
        entered.clear()
        leader = asyncio.create_task(cache.resolve(target, client))
        await entered.wait()
        follower = asyncio.create_task(cache.resolve(target, client))
        await asyncio.sleep(0)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        assert (await asyncio.wait_for(follower, 0.2)).tokens == 32000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(302, headers={"Location": "http://other.invalid"}),
        httpx.Response(200, content=b"x" * 262145),
        httpx.Response(200, content=b"not json"),
    ],
)
async def test_failed_oversized_or_redirected_metadata_is_optional(response):
    calls = []

    def handler(request):
        calls.append(request)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await ContextWindowCache().resolve(
            ContextWindowTarget(
                "custom", "custom", "http://localhost:9000", "selected"
            ),
            client,
        )
    assert result.tokens == 32000
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_gateway_display_preparation_and_compaction_share_remote_capacity():
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    async def handler(request):
        if request.url.path == "/props":
            return httpx.Response(
                200, json={"default_generation_settings": {"n_ctx": 12000}}
            )
        return httpx.Response(200, json={"status": "ok"})

    settings = ConsoleSessionSettings(
        provider="llama_cpp",
        model="selected",
        base_url="http://localhost:9000",
        max_tokens=1024,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        remote = await gateway.resolve_context_window(settings)
        resolution = await gateway.resolve_for_send(
            ConsoleProviderSelection(
                provider=settings.provider,
                base_url=settings.base_url,
                explicit_model=settings.model,
                max_tokens=settings.max_tokens,
            )
        )
        prepared = gateway.prepare_chat_request(
            resolution, [{"role": "user", "content": "hello"}]
        )
        estimate = build_console_context_estimate(
            [],
            settings.provider,
            settings.model,
            context_window=gateway.cached_context_window(settings),
        )
        state = build_console_context_control_state(
            settings=settings, estimate=estimate
        )
    assert (
        remote.tokens
        == estimate.token_limit
        == prepared.capacity.context_window_tokens
        == state.model_window_tokens
        == 12000
    )
    assert (
        state.safe_input_ceiling_tokens
        == prepared.capacity.effective_input_ceiling_tokens
        == 10464
    )
    assert state.resolved_policy.can_compact
    assert state.resolved_policy.safety_verified


def test_estimated_capacity_keeps_automatic_budget_without_claiming_verification():
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
    from tldw_chatbook.Widgets.Console.console_context_controls import (
        build_console_context_control_state,
    )

    gateway = ConsoleProviderGateway()
    resolution = ConsoleProviderResolution(
        provider="llama_cpp",
        base_url="http://localhost:9000",
        model="unlisted",
        ready=True,
        max_tokens=1024,
    )
    prepared = gateway.prepare_chat_request(
        resolution, [{"role": "user", "content": "hello"}]
    )
    estimate = build_console_context_estimate([], "llama_cpp", "unlisted")
    state = build_console_context_control_state(
        settings=ConsoleSessionSettings(
            provider="llama_cpp", model="unlisted", max_tokens=1024
        ),
        estimate=estimate,
    )
    assert prepared.capacity.context_window_tokens == estimate.token_limit == 32000
    assert not prepared.capacity.safety_verified
    assert prepared.capacity.limit_source == "estimated"
    assert state.resolved_policy.can_compact
    assert not state.resolved_policy.safety_verified


@pytest.mark.asyncio
async def test_custom_registry_metadata_uses_family_and_entry_credential():
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    calls = []

    def handler(request):
        calls.append(request)
        assert request.url.path == "/v1/models"
        assert request.headers["Authorization"] == "Bearer entry-key"
        return httpx.Response(
            200, json={"data": [{"id": "selected", "context_length": 48000}]}
        )

    config = {
        "custom_endpoints": {
            "gpu-node": {
                "display_name": "GPU",
                "family": "openai_compatible",
                "base_url": "http://localhost:9000/v1",
                "models": ["selected"],
                "api_key_env": "ENTRY_KEY",
            }
        },
        "api_settings": {"custom": {"api_key": "wrong-family-key"}},
    }
    settings = ConsoleSessionSettings(provider="custom-ep:gpu-node", model="selected")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client,
            config_provider=lambda: config,
            environ={"ENTRY_KEY": "entry-key"},
        )
        window = await gateway.resolve_context_window(settings)
        resolution = await gateway.resolve_for_send(
            ConsoleProviderSelection(
                provider=settings.provider, explicit_model=settings.model
            )
        )
        assert resolution.ready
        assert (
            window
            == resolution.context_window
            == gateway.cached_context_window(settings)
        )
        assert window.tokens == 48000
        assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.loopback_network
@private_profile_test
async def test_real_http_transport_reads_serving_capacity(
    request,
):
    """Exercise the real client over loopback, with an isolated metadata server."""
    import json

    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    requests = []

    async def serve(reader, writer):
        try:
            requests.append(await reader.readuntil(b"\r\n\r\n"))
            body = json.dumps(
                {"default_generation_settings": {"n_ctx": 48000}}
            ).encode()
            writer.write(
                f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        gateway = ConsoleProviderGateway()
        try:
            result = await gateway.resolve_context_window(
                ConsoleSessionSettings(
                    provider="llama_cpp",
                    model="local/model",
                    base_url=f"http://127.0.0.1:{port}",
                )
            )
            assert result.tokens == 48000
            assert b"autoload=false" in requests[0]
            assert b"model=local%2Fmodel" in requests[0]
        finally:
            await gateway.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta,expected",
    [
        # Real llama.cpp /v1/models record: serving window and training bound.
        ({"n_vocab": 151936, "n_ctx": 8192, "n_ctx_train": 32768, "n_embd": 4096}, 8192),
        # Router mode with the model registered but not yet loaded: the slot
        # n_ctx serves 0 (rejected) and only the training bound remains.
        ({"n_vocab": 151936, "n_ctx": 0, "n_ctx_train": 32768}, 32768),
    ],
)
async def test_llama_cpp_custom_endpoint_model_list_reports_nested_meta(
    meta, expected
):
    """TASK-35079: llama.cpp reports its window under /v1/models meta.n_ctx,
    which the flat-key record scan never read -- custom-endpoint users always
    saw the 32k application fallback."""
    record = {
        "id": "selected",
        "object": "model",
        "created": 1760000000,
        "owned_by": "llamacpp",
        "aliases": ["qwen"],
        "meta": meta,
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"object": "list", "data": [record]}
            )
        )
    ) as client:
        result = await ContextWindowCache().resolve(
            ContextWindowTarget(
                "custom", "custom", "http://localhost:9000", "selected"
            ),
            client,
        )
    assert (result.tokens, result.source, result.verified) == (
        expected,
        "server metadata",
        True,
    )


@pytest.mark.asyncio
async def test_flat_model_keys_outrank_nested_meta():
    """TASK-35079 review: proxies (LiteLLM etc.) merge shapes -- a record can
    carry both a flat max_model_len and llama.cpp's meta.n_ctx. The flat
    serving value keeps precedence."""
    record = {
        "id": "selected",
        "max_model_len": 16384,
        "meta": {"n_ctx": 8192, "n_ctx_train": 32768},
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"object": "list", "data": [record]}
            )
        )
    ) as client:
        result = await ContextWindowCache().resolve(
            ContextWindowTarget(
                "custom", "custom", "http://localhost:9000", "selected"
            ),
            client,
        )
    assert (result.tokens, result.source, result.verified) == (
        16384,
        "server metadata",
        True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", ["8192", ["n_ctx", 8192], 8192, None])
async def test_non_dict_meta_is_skipped(meta):
    """TASK-35079 review: a meta of any non-dict shape must not crash the
    scan or yield a window; the record simply carries none."""
    record = {"id": "selected", "meta": meta}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"object": "list", "data": [record]}
            )
        )
    ) as client:
        result = await ContextWindowCache().resolve(
            ContextWindowTarget(
                "custom", "custom", "http://localhost:9000", "selected"
            ),
            client,
        )
    assert (result.tokens, result.verified) == (32000, False)


@pytest.mark.asyncio
async def test_windowless_probe_logs_one_credential_free_debug_line():
    """TASK-35079: a supported-family probe that completes without a usable
    window must be diagnosable from the log, without credentials, and
    unsupported families (never probed) must stay silent."""
    from loguru import logger

    records = []
    sink = logger.add(lambda message: records.append(str(message)), level="DEBUG")
    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, json={"data": [{"id": "other", "max_model_len": 999999}]}
                )
            )
        ) as client:
            result = await ContextWindowCache().resolve(
                ContextWindowTarget(
                    "custom", "custom", "http://localhost:9000", "selected"
                ),
                client,
            )
            assert result.tokens == 32000
            probe_lines = [
                line for line in records if "probe found no usable window" in line
            ]
            assert len(probe_lines) == 1
            assert "family=custom" in probe_lines[0]
            assert "http://localhost:9000" in probe_lines[0]

            await ContextWindowCache().resolve(
                ContextWindowTarget(
                    "openai", "openai", "https://api.openai.com/v1", "gpt-x"
                ),
                client,
            )
        assert (
            len([line for line in records if "probe found no usable window" in line])
            == 1
        )
    finally:
        logger.remove(sink)


@pytest.mark.asyncio
async def test_failed_probe_is_not_retried_on_every_send(monkeypatch):
    """TASK-32923: failures were cached for 5 s, so an unreachable or slow
    metadata endpoint added up to the 1 s probe timeout to nearly every send.
    """
    from tldw_chatbook.Chat import console_context_window

    clock = [1000.0]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    target = ContextWindowTarget("custom", "custom", "http://localhost:9000", "m")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cache = ContextWindowCache()
        await cache.resolve(target, client)
        clock[0] += 30
        await cache.resolve(target, client)
        assert len(calls) == 1
        clock[0] += 31
        await cache.resolve(target, client)
        assert len(calls) == 2


@pytest.mark.asyncio
async def test_openrouter_is_not_probed():
    """OpenRouter's model list (~750 KB) always exceeds the 256 KB cap, so the
    probe could only ever download 256 KB and fail; the catalog answers."""
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"x" * 262145)

    target = ContextWindowTarget(
        "openrouter", "openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-x"
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await ContextWindowCache().resolve(target, client)
    assert calls == []
    assert result.tokens == 200000  # upstream provider fallback, as before


@pytest.mark.asyncio
async def test_send_boundary_does_not_reprobe_a_failing_server_per_send(
    monkeypatch,
):
    """Qodo review on #2820 (integration): drive the real send boundary, not
    the cache directly. A local server whose metadata probe fails must not be
    re-probed on every send within the cache window."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )

    probes = []

    async def handler(request):
        if request.url.path == "/props":
            probes.append(request)
            return httpx.Response(503)
        return httpx.Response(200, json={"status": "ok"})

    selection = ConsoleProviderSelection(
        provider="llama_cpp",
        base_url="http://localhost:9000",
        explicit_model="selected",
        max_tokens=1024,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = await gateway.resolve_for_send(selection)
        # task-33081: metadata probes are background refreshes now -- drain
        # them before counting, then hold the send boundary to the same
        # no-reprobe-within-the-cache-window contract.
        await asyncio.gather(
            *set(gateway._context_window_refreshes),
            *list(gateway._reasoning_metadata_refreshes.values()),
        )
        after_first_send = len(probes)
        from tldw_chatbook.Chat import console_context_window

        clock = [console_context_window.monotonic()]
        monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
        for _ in range(4):
            clock[0] += 10  # 40 s of sends: past the old 5 s, inside 60 s
            resolution = await gateway.resolve_for_send(selection)
            await asyncio.gather(
                *set(gateway._context_window_refreshes),
                *list(gateway._reasoning_metadata_refreshes.values()),
            )
    assert resolution.ready
    assert after_first_send >= 1
    assert len(probes) == after_first_send


@pytest.mark.asyncio
async def test_resolve_for_send_never_waits_on_metadata():
    """task-33081: a slow metadata endpoint must not delay the send itself."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )

    entered, release = asyncio.Event(), asyncio.Event()
    props_calls = 0

    async def handler(request):
        nonlocal props_calls
        if request.url.path == "/props":
            props_calls += 1
            entered.set()
            await release.wait()
            return httpx.Response(
                200, json={"default_generation_settings": {"n_ctx": 8192}}
            )
        return httpx.Response(200, json={"data": [{"id": "selected"}]})

    selection = ConsoleProviderSelection(
        provider="llama_cpp",
        base_url="http://localhost:9000",
        explicit_model="selected",
        max_tokens=1024,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        first = await asyncio.wait_for(gateway.resolve_for_send(selection), 0.5)
        assert first.ready
        # No probe answer yet: local-table fallback, unverified, immediate.
        assert first.context_window.verified is False

        await entered.wait()
        refreshes = set(gateway._context_window_refreshes) | set(
            gateway._reasoning_metadata_refreshes.values()
        )
        assert refreshes, "send path must schedule background metadata refreshes"
        release.set()
        await asyncio.gather(*refreshes)

        second = await gateway.resolve_for_send(selection)
        assert second.ready
        assert (second.context_window.tokens, second.context_window.verified) == (
            8192,
            True,
        )
        assert props_calls >= 1


@pytest.mark.asyncio
async def test_answered_endpoint_is_not_retried_on_the_failure_ttl():
    """task-33081: only transport failures retry on the short TTL."""
    cache = ContextWindowCache(success_ttl=60, failure_ttl=0.05)

    async def answered(request):
        return httpx.Response(200, json={"data": [{"id": "other"}]})

    answered_target = ContextWindowTarget("vllm", "vllm", "http://localhost:9000", "m")
    async with httpx.AsyncClient(transport=httpx.MockTransport(answered)) as client:
        await cache.resolve(answered_target, client)
    await asyncio.sleep(0.15)
    assert cache.needs_refresh(answered_target) is False

    def unreachable(request):
        raise httpx.ConnectError("endpoint down")

    failed_target = ContextWindowTarget("vllm", "vllm", "http://localhost:9001", "m")
    async with httpx.AsyncClient(transport=httpx.MockTransport(unreachable)) as client:
        await cache.resolve(failed_target, client)
    await asyncio.sleep(0.15)
    assert cache.needs_refresh(failed_target) is True


@pytest.mark.asyncio
async def test_declared_oversized_content_length_is_not_downloaded():
    """task-33081: a Content-Length over the cap aborts before reading the body."""

    class _BoomStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # pragma: no cover - must never run
            raise AssertionError("oversized metadata body must not be downloaded")
            yield b""

    oversized = httpx.Response(
        200,
        headers={"Content-Length": str(300_000)},
        stream=_BoomStream(),
    )
    target = ContextWindowTarget("custom", "custom", "http://localhost:9000", "m")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: oversized)
    ) as client:
        result = await ContextWindowCache().resolve(target, client)
    assert result.verified is False


@pytest.mark.asyncio
async def test_cancelled_leader_caches_on_the_failure_ttl():
    """task-33081 (Qodo round): a cancelled probe must not pin an
    unverified fallback for a full success TTL."""
    cache = ContextWindowCache(success_ttl=60, failure_ttl=0.05)
    entered = asyncio.Event()

    async def handler(request):
        entered.set()
        await asyncio.Event().wait()

    target = ContextWindowTarget("custom", "custom", "http://localhost:9000", "m")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        leader = asyncio.create_task(cache.resolve(target, client))
        await entered.wait()
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        # Immediately after cancellation the record is still "fresh" only
        # on the failure TTL; waiting past it allows a new probe.
        await asyncio.sleep(0.15)
        assert cache.needs_refresh(target) is True


@pytest.mark.asyncio
async def test_overlapping_sends_share_one_reasoning_metadata_refresh(monkeypatch):
    """task-33081 (Qodo round): concurrent sends must not race two /props
    probes for one metadata key."""
    from tldw_chatbook.Chat import console_context_window as window
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderSelection,
    )

    entered, release = asyncio.Event(), asyncio.Event()
    props = reasoning = 0
    real_read = window.read_local_reasoning_metadata

    async def counted_read(*args, **kwargs):
        nonlocal reasoning
        reasoning += 1
        entered.set()
        return await real_read(*args, **kwargs)

    # TASK-47850 review round 1: the reasoning read and the context-window probe (a
    # separate consumer with its own single-flight cache) ask the same
    # /props?model=&autoload=false, so the reasoning reads are counted here.
    monkeypatch.setattr(window, "read_local_reasoning_metadata", counted_read)

    async def handler(request):
        nonlocal props
        if request.url.path == "/props":
            props += 1
            await release.wait()
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"id": "selected"}]})

    selection = ConsoleProviderSelection(
        provider="llama_cpp",
        base_url="http://localhost:9000",
        explicit_model="selected",
        max_tokens=1024,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        first = await asyncio.wait_for(gateway.resolve_for_send(selection), 0.5)
        await entered.wait()
        second = await asyncio.wait_for(gateway.resolve_for_send(selection), 0.5)
        assert first.ready and second.ready
        in_flight = dict(gateway._reasoning_metadata_refreshes)
        assert len(in_flight) <= 1
        await asyncio.wait_for(gateway.resolve_for_send(selection), 0.5)
        assert gateway._reasoning_metadata_refreshes.keys() <= set(in_flight)
        release.set()
        await asyncio.gather(
            *gateway._context_window_refreshes,
            *gateway._reasoning_metadata_refreshes.values(),
        )
        assert reasoning == 1  # one reasoning read for three sends
        assert props - reasoning == 1  # and one window probe


def _stranded_ciphertext() -> str:
    from tldw_chatbook.Utils.config_encryption import ConfigEncryption

    return ConfigEncryption().encrypt_value("server-key", "stranded-master-pw")


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["api_settings", "custom_endpoint"])
async def test_a_still_encrypted_key_is_never_probed_keyless(shape):
    # TASK-34100.4 review (F4): with the server's key still `enc:`, readiness
    # already blocks the send, yet opening Chat settings probed the
    # key-protected server with no key and it logged a 401.
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, json={"error": "unauthorized"})

    if shape == "api_settings":
        config = {
            "api_settings": {
                "llama_cpp": {
                    "api_url": "http://127.0.0.1:8181",
                    "api_key": _stranded_ciphertext(),
                }
            }
        }
        provider = "llama_cpp"
    else:
        config = {
            "custom_endpoints": {
                "home": {
                    "display_name": "Home llama",
                    "family": "llama_cpp",
                    "base_url": "http://127.0.0.1:8181",
                    "models": ["selected"],
                    "api_key": _stranded_ciphertext(),
                }
            }
        }
        provider = "custom-ep:home"
    settings = ConsoleSessionSettings(provider=provider, model="selected")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=lambda: config, environ={}
        )
        await gateway.resolve_context_window(settings)

    assert calls == []


#: What the live llama-server reported (TASK-47843): n_ctx 262,144.
_SERVED_WINDOW = (262144, "server metadata", True)


def _window_facts(window):
    return (window.tokens, window.source, window.verified)


@pytest.mark.asyncio
async def test_a_server_window_outlives_its_freshness_and_a_failed_reprobe(
    monkeypatch,
):
    """TASK-47843 AC#1: a probe's answer was kept 60 s, after which every send
    planned against the 32,000-token fallback again, so a multi-minute agent
    run lost its tools. The last window this exact server reported stays in
    effect while a refresh is due, a failed re-probe keeps it, and no other
    server, model, owner or credential borrows it."""
    from tldw_chatbook.Chat import console_context_window

    clock = [1000.0]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    up = [True]

    def handler(request):
        if not up[0]:
            raise httpx.ConnectError("server restarting")
        return httpx.Response(
            200, json={"default_generation_settings": {"n_ctx": 262144}}
        )

    target = ContextWindowTarget(
        "llama_cpp", "llama_cpp", "http://localhost:9000", "qwen"
    )
    cache = ContextWindowCache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await cache.resolve(target, client)
        # Review (Critical 1): idle long past the stale bound, no re-probe.
        clock[0] += 10 * console_context_window.METADATA_SUCCESS_TTL
        assert cache.needs_refresh(target) is True
        assert _window_facts(cache.cached(target)) == _SERVED_WINDOW
        up[0] = False
        assert _window_facts(await cache.resolve(target, client)) == _SERVED_WINDOW
    assert _window_facts(cache.cached(target)) == _SERVED_WINDOW
    for changes in (
        {"endpoint": "http://localhost:9001"},
        {"model": "other"},
        {"owner": "custom-ep:home"},
        {"api_key": "other-key"},
    ):
        assert cache.cached(replace(target, **changes)).verified is False, changes


async def _settle_window_warms(gateway):
    # The warm runs on a later loop turn (or the 0.05 s readiness poll),
    # resolves the chat's send target, then the gateway's background refresh.
    await asyncio.sleep(0.1)
    while pending := {
        *gateway._context_window_refreshes,
        *gateway._reasoning_metadata_refreshes.values(),
    }:
        await asyncio.gather(*pending)


@pytest.fixture
def _window_probe_only(monkeypatch):
    """Leave only the window probe on the wire. Since TASK-47850's review round 1 the
    reasoning read asks the same ``/props?model=&autoload=false``, so these
    tests, which count window probes, take it out instead."""
    from tldw_chatbook.Chat import console_context_window as window

    async def unavailable(*_args, **_kwargs):
        raise httpx.ConnectError("the reasoning read is not under test")

    monkeypatch.setattr(window, "read_local_reasoning_metadata", unavailable)


def _llama_server(probed, *, models=(), delay=0.0):
    async def handler(request):
        if request.url.path == "/props":
            await asyncio.sleep(delay)
            if "autoload" in request.url.params:  # the window probe
                probed.append(request.url.params.get("model"))
            return httpx.Response(
                200, json={"default_generation_settings": {"n_ctx": 262144}}
            )
        return httpx.Response(200, json={"data": [{"id": name} for name in models]})

    return handler


@pytest.mark.asyncio
@pytest.mark.usefixtures("_window_probe_only")
async def test_choosing_a_model_or_opening_a_chat_starts_the_window_probe():
    """TASK-47843 AC#2: the window was probed only after a send, so a chat's
    first send after its model was chosen, or after it opened, always planned
    against the unverified fallback. Opening a chat and choosing another
    model each start the probe for that exact selection, with no send."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    probed = []
    settings = ConsoleSessionSettings(
        provider="llama_cpp",
        model="qwen-a",
        base_url="http://localhost:9000",
        max_tokens=1024,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_server(probed))
    ) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        runtime = ConsoleRuntime(app=None)
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            session = store.create_session(settings=settings)
            await _settle_window_warms(gateway)
            assert probed == ["qwen-a"]
            assert (
                _window_facts(gateway.cached_context_window(settings))
                == _SERVED_WINDOW
            )

            chosen = replace(settings, model="qwen-b")
            store.replace_session_settings(session.id, chosen)
            await _settle_window_warms(gateway)
            assert probed == ["qwen-a", "qwen-b"]
            assert (
                _window_facts(gateway.cached_context_window(chosen))
                == _SERVED_WINDOW
            )
        finally:
            await runtime.dispose()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_window_probe_only")
async def test_a_chat_opened_before_first_paint_is_probed_after_it():
    """ADR-097: serving-metadata discovery stays off the ``_ui_ready`` census
    (Tests/Performance/test_ui_ready_module_census.py). A chat restored while
    the app is still booting is probed once the app is ready, not before."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    probed = []
    app = SimpleNamespace(_ui_ready=False)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_server(probed))
    ) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        runtime = ConsoleRuntime(app=app)
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            store.create_session(
                settings=ConsoleSessionSettings(
                    provider="llama_cpp",
                    model="qwen",
                    base_url="http://localhost:9000",
                )
            )
            await asyncio.sleep(0.2)
            assert probed == []
            assert gateway._context_window_refreshes == set()
            app._ui_ready = True
            await _settle_window_warms(gateway)
            assert probed == ["qwen"]
        finally:
            await runtime.dispose()


@pytest.mark.asyncio
async def test_a_llama_cpp_server_window_is_probed_without_a_model_id():
    """TASK-47843 review (Major): llama.cpp's ``/props`` reports the server's
    own window, but the probe returned nothing for a blank model id, so a
    chat whose Model was left blank (normal for one loaded model) planned as
    4,096 tokens. The per-server probe no longer needs a model id."""
    probed = []
    target = ContextWindowTarget(
        "llama_cpp", "llama_cpp", "http://localhost:9000", ""
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_server(probed))
    ) as client:
        window = await ContextWindowCache().resolve(target, client)
    assert _window_facts(window) == _SERVED_WINDOW
    assert probed == [None]  # no model selects nothing on a router


@pytest.mark.asyncio
async def test_a_kept_window_drops_after_three_unconfirmed_probes_in_a_row(
    monkeypatch,
):
    """TASK-47843 review: a window kept past its freshness had no bound, and a
    probe that answered without a window relabelled the old value "server
    metadata" forever. A restart with a smaller ``-c`` replaces it on the
    next probe; the last reported window is dropped only by the third
    re-probe in a row that failed or reported none, and a report resets the
    count. PR #4319 review round 2: the bound was wall time since the first
    such probe, so one 503 during a llama.cpp reload and four idle minutes
    planned the next send on the unverified fallback."""
    from tldw_chatbook.Chat import console_context_window

    ttl = console_context_window.METADATA_SUCCESS_TTL
    clock = [1000.0]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    served = [262144]  # a window, 0 for none, or None for a 503

    def handler(request):
        if served[0] is None:
            return httpx.Response(503)
        props = {"default_generation_settings": {"n_ctx": served[0]}}
        return httpx.Response(200, json=props if served[0] else {})

    target = ContextWindowTarget(
        "llama_cpp", "llama_cpp", "http://localhost:9000", "qwen"
    )
    cache = ContextWindowCache()

    async def probe(answer):
        served[0] = answer
        clock[0] += ttl + 1
        return _window_facts(await cache.resolve(target, client))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await cache.resolve(target, client)
        kept = (8192, "server metadata", True)
        assert await probe(8192) == kept  # restarted with -c 8192

        assert await probe(None) == kept  # one 503 while it reloads
        clock[0] += 4 * 60  # the reviewer's idle gap before the next send
        assert _window_facts(cache.cached(target)) == kept
        clock[0] += 100 * ttl
        assert _window_facts(cache.cached(target)) == kept

        assert await probe(0) == kept  # the second miss in a row
        third = await probe(None)
        assert third[1] != "server metadata" and third[2] is False
        assert cache.cached(target).verified is False
        clock[0] += 100 * ttl
        assert cache.cached(target).verified is False

        # A report restarts the window and resets the count: two more
        # misses keep it, the third in a row drops it again.
        assert await probe(4096) == (4096, "server metadata", True)
        assert await probe(None) == (4096, "server metadata", True)
        assert await probe(0) == (4096, "server metadata", True)
        assert (await probe(None))[2] is False


@pytest.mark.asyncio
async def test_a_cancelled_re_probe_is_not_a_miss(monkeypatch):
    """PR #4319 review round 3: a cancelled probe got no answer, so it must
    not count toward the three misses that drop a kept window. The settings
    modal's exclusive worker cancels a re-probe whenever it restarts; three
    such cancellations dropped the window although the server never said
    anything. Real misses still drop it."""
    from tldw_chatbook.Chat import console_context_window

    ttl = console_context_window.METADATA_SUCCESS_TTL
    clock = [1000.0]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    served = [8192]  # a window, None for a 503, or "hang" to block until cancelled
    entered = asyncio.Event()

    async def handler(request):
        entered.set()
        if served[0] == "hang":
            await asyncio.Event().wait()
        if served[0] is None:
            return httpx.Response(503)
        return httpx.Response(
            200, json={"default_generation_settings": {"n_ctx": served[0]}}
        )

    target = ContextWindowTarget(
        "llama_cpp", "llama_cpp", "http://localhost:9000", "qwen"
    )
    cache = ContextWindowCache()
    kept = (8192, "server metadata", True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert _window_facts(await cache.resolve(target, client)) == kept
        served[0] = "hang"
        for _ in range(3):
            clock[0] += ttl + 1
            entered.clear()
            task = asyncio.ensure_future(cache.resolve(target, client))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert _window_facts(cache.cached(target)) == kept

        served[0] = None
        for _ in range(2):
            clock[0] += ttl + 1
            assert _window_facts(await cache.resolve(target, client)) == kept
        clock[0] += ttl + 1
        assert _window_facts(await cache.resolve(target, client))[2] is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("_window_probe_only")
async def test_a_settings_write_on_a_worker_loop_warms_on_the_app_loop():
    """TASK-47843 review: a settings write made inside a worker thread's own
    ``asyncio.run`` loop warmed on that short-lived loop; the loop closed,
    cancelled the probe, and the failure record it left suppressed the app
    loop's refresh. The warm runs on the app's own loop."""
    import threading
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    probed = []
    chosen = ConsoleSessionSettings(
        provider="llama_cpp", model="qwen", base_url="http://localhost:9000"
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_server(probed, delay=0.2))
    ) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        runtime = ConsoleRuntime(app=SimpleNamespace(_loop=asyncio.get_running_loop()))
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            session = store.create_session(
                settings=ConsoleSessionSettings(provider="openai", model="gpt-x")
            )

            async def write_on_worker_loop():
                store.replace_session_settings(session.id, chosen)
                await asyncio.sleep(0.05)  # then the worker loop closes

            worker = threading.Thread(
                target=asyncio.run, args=(write_on_worker_loop(),)
            )
            worker.start()
            await asyncio.to_thread(worker.join, 10)
            await _settle_window_warms(gateway)
            assert (
                _window_facts(gateway.cached_context_window(chosen))
                == _SERVED_WINDOW
            )
            assert probed == ["qwen"]
        finally:
            await runtime.dispose()


def _count_warm_io(gateway):
    """Count the warm's send resolutions per model."""
    from collections import Counter

    resolves = Counter()
    real = gateway.resolve_for_send

    async def counting(selection, **kwargs):
        resolves[selection.explicit_model] += 1
        return await real(selection, **kwargs)

    gateway.resolve_for_send = counting
    return resolves


def _llama_chat(model):
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    return ConsoleSessionSettings(
        provider="llama_cpp", model=model, base_url="http://localhost:9000"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_window_probe_only")
async def test_the_warm_coalesces_and_skips_a_fresh_or_unchanged_target(monkeypatch):
    """P0 review round 2: every chat switch and every settings write (system
    prompt, display name, prefill) ran ``resolve_for_send``, an uncached
    llama.cpp GET each time, and nothing coalesced them. Rapid switching now
    resolves each chat at most once, a fresh window makes no I/O, and a write
    that cannot change the target does not warm."""
    from tldw_chatbook.Chat import console_context_window
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    clock = [console_context_window.monotonic()]
    monkeypatch.setattr(console_context_window, "monotonic", lambda: clock[0])
    probed, requests = [], []
    serve = _llama_server(probed, delay=0.2)

    async def handler(request):
        requests.append(request.url.path)
        return await serve(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolves = _count_warm_io(gateway)
        runtime = ConsoleRuntime(app=None)
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            first = store.create_session(settings=_llama_chat("qwen-a"))
            second = store.create_session(settings=_llama_chat("qwen-b"))
            for _ in range(10):  # while the probes are still in flight
                store.switch_session(first.id)
                store.switch_session(second.id)
                await asyncio.sleep(0.01)
            await _settle_window_warms(gateway)
            assert resolves == {"qwen-a": 1, "qwen-b": 1}
            assert sorted(probed) == ["qwen-a", "qwen-b"]

            seen = len(requests)
            store.switch_session(first.id)  # its window is fresh: no I/O
            await _settle_window_warms(gateway)
            assert (len(requests), resolves["qwen-a"]) == (seen, 1)

            clock[0] += 10 * console_context_window.METADATA_SUCCESS_TTL
            store.set_session_system_prompt(first.id, "Be brief.")
            await _settle_window_warms(gateway)
            assert (len(requests), resolves["qwen-a"]) == (seen, 1)

            store.switch_session(second.id)  # reopened with a stale window
            await _settle_window_warms(gateway)
            assert resolves["qwen-b"] == 2
        finally:
            await runtime.dispose()


@pytest.mark.asyncio
async def test_a_blank_model_chats_send_reads_the_report_its_warm_resolved():
    """TASK-47850 review round 3: a blank-model chat's send selection is built before
    its resolve, so it reads the model a warm resolved. A restored chat's
    first send after the open warm reads that model's report, and a reopen
    after the server's model changed (a router reload) re-resolves, so the
    next send reads the new one."""
    from dataclasses import replace

    from tldw_chatbook.Chat import console_provider_support as support
    from tldw_chatbook.Chat.console_chat_controller import (
        build_console_provider_selection_from_settings,
    )
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    served = {"model": "qwen-a", "levels": ["low", "medium"]}

    async def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": served["model"]}]})
        if request.url.path == "/props":
            assert request.url.params.get("model") == served["model"]
            caps = {"reasoning_effort_levels": served["levels"]}
            return httpx.Response(200, json={"chat_template_caps": caps})
        return httpx.Response(200, json={"status": "ok"})

    def sent_effort(store, session_id):
        settings = store.effective_session_settings(session_id)
        return build_console_provider_selection_from_settings(
            replace(settings, reasoning_effort="medium"),
            app_config={},
            workspace_context=None,
        ).reasoning_effort

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        runtime = ConsoleRuntime(app=None)
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            other = store.create_session(settings=_llama_chat("qwen-x"))
            blank = store.create_session(settings=_llama_chat(None))
            store.switch_session(blank.id)
            await _settle_window_warms(gateway)
            assert sent_effort(store, blank.id) == "medium"  # qwen-a lists it

            served.update(model="qwen-b", levels=["low", "xhigh"])
            store.switch_session(other.id)
            store.switch_session(blank.id)  # reopened: re-resolved
            await _settle_window_warms(gateway)
            assert support.server_reasoning_report("http://localhost:9000")[0] == {
                "low",
                "xhigh",
            }
            assert sent_effort(store, blank.id) is None  # qwen-b does not
        finally:
            await runtime.dispose()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_window_probe_only")
async def test_the_warm_keeps_no_raw_key_and_a_bounded_memory(monkeypatch):
    """PR #4319 review (Minor 4): the warm's memory of what each chat last
    resolved grew one entry per chat forever and held the targets themselves,
    raw API key included. It keeps only the window keys (credential digest,
    never the key) for a bounded number of chats. (It counts window probes, so
    the reasoning read's same ``/props`` request is taken out, as above.)"""
    import hashlib

    from tldw_chatbook.Chat import console_provider_support
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    secret = "sk-warm-secret-4319"
    config = {"api_settings": {"llama_cpp": {"api_key": secret}}}
    monkeypatch.setattr(console_provider_support, "_WARM_RESOLVED_MAX", 2)
    probed = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_server(probed))
    ) as client:
        gateway = ConsoleProviderGateway(
            http_client=client, config_provider=lambda: config
        )
        runtime = ConsoleRuntime(app=None)
        runtime.set_provider_gateway(gateway)
        store = ConsoleChatStore()
        runtime.set_chat_store(store)
        try:
            sessions = [
                store.create_session(settings=_llama_chat(model))
                for model in ("qwen-a", "qwen-b", "qwen-c")
            ]
            await _settle_window_warms(gateway)
            state = console_provider_support._WARM_STATES[gateway]
        finally:
            await runtime.dispose()

    assert sorted(probed) == ["qwen-a", "qwen-b", "qwen-c"]
    assert len(state.resolved) == 2  # the bound, whichever finished last
    assert set(state.resolved) <= {session.id for session in sessions}
    digest = hashlib.sha256(secret.encode()).hexdigest()
    for keys in state.resolved.values():
        for key in keys:
            assert type(key) is tuple and all(type(part) is str for part in key)
            assert secret not in key and digest in key
