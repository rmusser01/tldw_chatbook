"""Bounded llama.cpp observations and the shared Console capacity contract."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import platform
from datetime import timezone
from pathlib import Path

import httpx
import pytest

from tldw_chatbook.LLM_Management import llamacpp_observations as observations
from tldw_chatbook.LLM_Management.llamacpp_connection import LlamaCppConnectionTarget
from tldw_chatbook.LLM_Management.llamacpp_launch_preview import configured_context_size

_TARGET = LlamaCppConnectionTarget(
    "https://127.0.0.1:8443/tenant", "org/test model", "external_server", 1
)
_PROPS = {
    "model_alias": _TARGET.model_id,
    "model_path": "/private/PAYLOAD.gguf",
    "default_generation_settings": {"n_ctx": 4096, "prompt": "PRIVATE_PROMPT"},
    "n_ctx": 32768,
    "total_slots": 2,
}


@pytest.fixture(autouse=True)
def enabled_egress_policy(monkeypatch):
    """Keep URL policy active with an isolated configuration."""
    from tldw_chatbook.Utils import egress

    monkeypatch.setattr(egress, "_config_enabled", lambda: True)
    monkeypatch.setattr(egress, "_config_allowed_hosts", frozenset)


@pytest.mark.parametrize(
    ("args", "env", "expected"),
    [
        (("--ctx-size", "4096"), {"LLAMA_ARG_CTX_SIZE": "8192"}, 4096),
        (("-c=3072",), {}, 3072),
        ((), {"LLAMA_ARG_CTX_SIZE": "1024"}, 1024),
        (("--ctx-size", "0"), {}, None),
        (("-c",), {}, None),
        (("-c", "1024", "--ctx-size", "4096"), {}, None),
        ((), {"LLAMA_ARG_CTX_SIZE": "99999999999"}, None),
        ((), {}, None),
    ],
)
def test_configured_context_uses_only_bounded_frozen_launch_values(args, env, expected):
    assert configured_context_size(args, env) == expected


@pytest.mark.asyncio
async def test_exact_prefixed_reads_share_console_slot_capacity_and_drop_private_data(
    caplog,
):
    from tldw_chatbook.Chat.console_context_window import (
        ContextWindowCache,
        ContextWindowTarget,
    )

    requests = []

    def serve(request):
        requests.append(request.url.path)
        assert request.method == "GET"
        assert request.url.scheme == "https" and request.url.port == 8443
        assert "cookie" not in request.headers
        assert request.headers["authorization"] == "Bearer PRIVATE_KEY"
        assert request.url.params["model"] == _TARGET.model_id
        assert request.url.params["autoload"] == "false"
        if request.url.path == "/tenant/props" and len(requests) == 1:
            return httpx.Response(
                200, json=_PROPS, headers={"Set-Cookie": "session=PRIVATE_COOKIE"}
            )
        if request.url.path == "/tenant/props":
            return httpx.Response(200, json=_PROPS)
        return httpx.Response(
            200,
            content=(
                b"# HELP llamacpp:prompt_tokens_seconds PRIVATE_PROMPT\n"
                b"llamacpp:prompt_tokens_seconds 24.5\n"
                b"llamacpp:predicted_tokens_seconds 8e1\n"
                b"llamacpp:kv_cache_usage_ratio 0.125\n"
                b"llamacpp:kv_cache_tokens 9.8e1\n"
                b'llamacpp:kv_cache_tokens{file="/private/PAYLOAD",secret="PRIVATE_KEY"} 4\n'
                b"llamacpp:prompt_tokens_total 1800\n"
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await observations.observe_runtime(
            _TARGET, credential="PRIVATE_KEY", current=lambda: True, client=client
        )
        client.cookies.clear()
        console = await ContextWindowCache().resolve(
            ContextWindowTarget(
                "test", "llama_cpp", _TARGET.base_url, _TARGET.model_id, "PRIVATE_KEY"
            ),
            client,
        )
    assert result.properties == observations.ServingProperties(4096, 2)
    assert console.tokens == result.properties.per_slot
    assert console.verified and console.source == "server metadata"
    assert result.metrics == observations.ServingMetrics(24.5, 80.0, 0.125, 98)
    assert result.checked_at.tzinfo == timezone.utc
    assert requests == ["/tenant/props", "/tenant/metrics", "/tenant/props"]
    for secret in ("PRIVATE_PROMPT", "PRIVATE_KEY", "/private/PAYLOAD"):
        assert secret not in repr(result)
        assert secret not in caplog.text


@pytest.mark.asyncio
async def test_observation_filters_wire_logs_only_in_its_own_task(caplog):
    entered = asyncio.Event()
    release = asyncio.Event()
    wire = logging.getLogger("httpcore.http11")
    caplog.set_level(logging.DEBUG, logger=wire.name)

    async def serve(request):
        wire.debug("headers=%s", {"Set-Cookie": "PRIVATE_COOKIE"})
        entered.set()
        await release.wait()
        return httpx.Response(200, json={**_PROPS, "endpoint_metrics": False})

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        task = asyncio.create_task(
            observations.observe_runtime(
                _TARGET, credential=None, current=lambda: True, client=client
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            wire.debug("independent task")
        finally:
            release.set()
            await task
    assert "PRIVATE_COOKIE" not in caplog.text
    assert "independent task" in caplog.text


@pytest.mark.parametrize(
    ("status", "properties"),
    [
        (404, {}),
        (401, {}),
        (200, {"model_alias": "other-model"}),
        (200, {"model_alias": _TARGET.model_id, "role": "router"}),
        (200, {"default_generation_settings": {"n_ctx": "invalid"}}),
    ],
)
@pytest.mark.asyncio
async def test_unverified_properties_do_not_authorize_metrics(status, properties):
    def serve(request):
        assert request.url.path == "/tenant/props"
        return httpx.Response(status, json=properties)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await observations.observe_runtime(
            _TARGET, credential=None, current=lambda: True, client=client
        )
    assert result.properties is None and result.metrics is None
    assert result.checked_at.tzinfo == timezone.utc


@pytest.mark.parametrize(
    ("enabled", "metrics_status", "metrics_body", "expected_calls"),
    [
        (False, 200, b"llamacpp:prompt_tokens_seconds 99", 1),
        (True, 501, b"PRIVATE_PROMPT", 2),
        (True, 404, b"PRIVATE_PROMPT", 2),
        (True, 200, b"llamacpp:prompt_tokens_seconds nope", 2),
        (True, 200, b"llamacpp:prompt_tokens_total 800", 2),
    ],
)
@pytest.mark.asyncio
async def test_optional_metrics_failure_keeps_properties_and_timestamp(
    enabled, metrics_status, metrics_body, expected_calls
):
    requests = []

    def serve(request):
        requests.append(request.url.path)
        if request.url.path == "/tenant/props":
            return httpx.Response(200, json={**_PROPS, "endpoint_metrics": enabled})
        return httpx.Response(metrics_status, content=metrics_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await observations.observe_runtime(
            _TARGET, credential=None, current=lambda: True, client=client
        )
    assert result.properties == observations.ServingProperties(4096, 2)
    assert result.metrics is None and result.checked_at.tzinfo == timezone.utc
    assert len(requests) == expected_calls


@pytest.mark.parametrize("unrelated_model", [None, "another"])
@pytest.mark.asyncio
async def test_legacy_props_and_kv_metrics_require_one_exact_model(unrelated_model):
    paths = []

    def serve(request):
        path = request.url.path
        paths.append(path)
        if path == "/tenant/props":
            legacy = {
                key: value for key, value in _PROPS.items() if key != "model_alias"
            }
            return httpx.Response(200, json=legacy)
        if path == "/tenant/v1/models":
            ids = [_TARGET.model_id]
            if unrelated_model:
                ids.append(unrelated_model)
            return httpx.Response(
                200, json={"data": [{"id": model_id} for model_id in ids]}
            )
        assert path == "/tenant/metrics"
        return httpx.Response(200, text="llamacpp:kv_cache_tokens 2.048e3\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await observations.observe_runtime(
            _TARGET, credential=None, current=lambda: True, client=client
        )
    assert paths[:2] == ["/tenant/props", "/tenant/v1/models"]
    if unrelated_model:
        assert len(paths) == 2 and result.properties is None and result.metrics is None
    else:
        assert result.properties == observations.ServingProperties(4096, 2)
        assert result.metrics == observations.ServingMetrics(kv_tokens=2048)


def test_rejects_ambiguous_and_out_of_range_samples_without_deriving_values():
    result = observations._metrics(
        b"llamacpp:prompt_tokens_seconds 80\n"
        b"llamacpp:prompt_tokens_seconds 81\n"
        b"llamacpp:predicted_tokens_seconds 0\n"
        b"llamacpp:kv_cache_usage_ratio 1.5\n"
        b"llamacpp:kv_cache_tokens 9223372036854775808\n"
        b"llamacpp:prompt_seconds_total 0.01\n"
        b"llamacpp:prompt_tokens_total 1000\n"
        b"llamacpp:kv_cache_hits_total 50\n"
    )
    assert result == observations.ServingMetrics(decode_rate=0.0)
    for value in (b"-3", b"NaN", b"+Inf", b"1e301", b"1e-99999 trailing"):
        assert observations._metrics(b"llamacpp:prompt_tokens_seconds " + value) is None


@pytest.mark.parametrize("changed_context", [True, "32768", 0, -3, 2**31])
def test_props_reject_invalid_capacities_without_reading_training_or_top_level_values(
    changed_context,
):
    props = {
        **_PROPS,
        "total_slots": True,
        "default_generation_settings": {"n_ctx": changed_context, "n_ctx_train": 32768},
    }
    result, _, _ = observations._properties(
        httpx.Response(200, json=props).content, _TARGET.model_id
    )
    assert result is None


class _Oversize(httpx.AsyncByteStream):
    """Yield a chunked body that crosses the cap without a declared length."""

    async def __aiter__(self):
        for _ in range(9):
            yield b"x" * 8192


@pytest.mark.parametrize("where", ["props", "metrics"])
@pytest.mark.parametrize("failure", ["redirect", "declared", "chunked", "compressed"])
@pytest.mark.asyncio
async def test_refuses_redirects_and_oversized_or_encoded_responses(where, failure):
    def serve(request):
        assert request.url.host == "127.0.0.1" and request.url.port == 8443
        route = request.url.path.removeprefix("/tenant/")
        if route != where:
            assert route == "props"
            return httpx.Response(200, json=_PROPS)
        if failure == "redirect":
            return httpx.Response(
                307, headers={"Location": "https://127.0.0.1:9555/private"}
            )
        if failure == "declared":
            return httpx.Response(200, headers={"Content-Length": "65537"})
        if failure == "compressed":
            return httpx.Response(200, headers={"Content-Encoding": "gzip"})
        return httpx.Response(200, stream=_Oversize())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(serve), follow_redirects=True
    ) as client:
        result = await observations.observe_runtime(
            _TARGET, credential="PRIVATE_KEY", current=lambda: True, client=client
        )
    assert result.metrics is None
    assert (result.properties is None) == (where == "props")


@pytest.mark.asyncio
async def test_deadline_keeps_completed_properties_but_not_stalled_metrics(monkeypatch):
    monkeypatch.setattr(observations, "_REFRESH_TIMEOUT", 0.1)
    release = asyncio.Event()

    async def serve(request):
        if request.url.path == "/tenant/props":
            return httpx.Response(200, json=_PROPS)
        await release.wait()
        pytest.fail("The request must time out before the response is released")

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        result = await observations.observe_runtime(
            _TARGET, credential=None, current=lambda: True, client=client
        )
    assert result.properties == observations.ServingProperties(4096, 2)
    assert result.metrics is None


@pytest.mark.asyncio
async def test_stale_response_cannot_issue_second_request_or_return_observation():
    current = True

    def serve(request):
        nonlocal current
        assert request.url.path == "/tenant/props"
        current = False
        return httpx.Response(200, json=_PROPS)

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        assert (
            await observations.observe_runtime(
                _TARGET, credential=None, current=lambda: current, client=client
            )
            is None
        )


@pytest.mark.asyncio
async def test_protected_metadata_origin_is_rejected_before_http():
    target = LlamaCppConnectionTarget(
        "http://169.254.169.254", "model", "external_server", 1
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _: pytest.fail(
                "An observation must pass the egress policy before HTTP"
            )
        )
    ) as client:
        result = await observations.observe_runtime(
            target, credential="PRIVATE_KEY", current=lambda: True, client=client
        )
    assert result.properties is None and result.metrics is None


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.loopback_network
@pytest.mark.skipif(
    os.environ.get("CHATBOOK_TEST_OBSERVATIONS_LIVE") != "1",
    reason="opt in with CHATBOOK_TEST_OBSERVATIONS_LIVE=1",
)
async def test_native_lab_observations_with_and_without_metrics():
    """Use the real Lab, launch claim, server and HTTP transport."""
    import socket
    from contextlib import closing

    from textual.widgets import Button, Collapsible, Input, Select, Static

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_llm_gguf_source_modes import _deterministic_models_mount
    from tldw_chatbook.Constants import TAB_LLM
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import server_lifecycle
    from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    def asset(name):
        value = os.environ.get(name, "")
        if not value:
            pytest.fail(f"Set {name} for the native observations check")
        return Path(value).resolve(strict=True)

    executable = asset("CHATBOOK_TEST_LLAMA_SERVER")
    model = asset("CHATBOOK_TEST_LLAMA_MODEL")
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == os.environ.get("CHATBOOK_TEST_LLAMA_MODEL_SHA256")

    async def wait_for(predicate):
        async with asyncio.timeout(40):
            while not (result := predicate()):  # noqa: ASYNC110 - observe mounted state
                await asyncio.sleep(0.05)
            return result

    with pytest.MonkeyPatch.context() as mount_settings:
        _deterministic_models_mount.__wrapped__(mount_settings)
        app = _build_test_app()
        async with app.run_test(size=(120, 40)):
            await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
            await wait_for(
                lambda: (
                    app.screen.query("#llamacpp-observation-status")
                    and app.screen.query("#llamacpp-start-server-button")
                    and app.screen.query("#llamacpp-gguf-source-mode")
                )
            )
            screen = app.screen
            view = screen.query_one(LlamaCppSetupView)
            selector = view.query_one("#llamacpp-connection-model", Select)
            await wait_for(lambda: selector.is_mounted and not view._hydrating)
            panel = view.query_one("#llamacpp-observations", Collapsible)
            panel.collapsed = False
            status = view.query_one("#llamacpp-observation-status", Static)
            refresh = view.query_one("#llamacpp-observe", Button)
            start = screen.query_one("#llamacpp-start-server-button", Button)
            stop = screen.query_one("#llamacpp-stop-server-button", Button)
            screen.query_one("#llamacpp-exec-path", Input).value = str(executable)
            screen.query_one("#llamacpp-model-path", Input).value = str(model)
            screen.query_one("#llamacpp-host", Input).value = "127.0.0.1"
            source_mode = screen.query_one("#llamacpp-gguf-source-mode", Select)
            source_mode.value = "external"
            await wait_for(lambda: source_mode.value == "external")
            for metrics, shared_context in (
                (False, False),
                (True, False),
                (True, True),
            ):
                with closing(socket.socket()) as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = str(listener.getsockname()[1])
                screen.query_one("#llamacpp-port", Input).value = port
                screen.query_one("#llamacpp-additional-args", Input).value = (
                    "--ctx-size 1024 --parallel 2 --gpu-layers 0 --threads 2 "
                    "--batch-size 64 --ubatch-size 64 --fit off --device none "
                    "--no-mmproj --verbosity 4 --api-prefix /observations"
                    + (" --metrics" if metrics else "")
                    + (" --kv-unified" if shared_context else "")
                )
                await wait_for(lambda: not start.disabled)
                start.press()
                try:
                    target = await wait_for(lambda: view.owner.snapshot().target)
                    assert target.base_url == f"http://127.0.0.1:{port}/observations"
                    assert target.runtime_owner == "lab_process"
                    async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                        props = await client.get(target.base_url + "/props")
                        props.raise_for_status()
                        build = props.json()["build_info"]
                        assert build in {"b13144-279ba5e94", "b13145-efa8709c5"}
                        if metrics:
                            response = await client.post(
                                target.base_url + "/v1/chat/completions",
                                json={
                                    "model": target.model_id,
                                    "messages": [
                                        {"role": "user", "content": "Say hello."}
                                    ],
                                    "max_tokens": 8,
                                    "stream": False,
                                },
                            )
                            response.raise_for_status()
                            assert response.json()["choices"][0]["message"]["content"]
                    await wait_for(lambda: not refresh.disabled)
                    refresh.press()
                    result = await wait_for(lambda: view._observation)
                    claim = server_lifecycle.current_server_claim(app, "llamacpp")
                    assert claim._configured_context == 1024
                    total = await wait_for(claim._diagnostics.context_total)
                    assert total == 1024
                    await wait_for(
                        lambda: (
                            "Total runtime context  1,024 tokens"
                            in str(status.renderable)
                        )
                    )
                    assert result.properties.slots == 2
                    per_slot = 1024 if shared_context else 512
                    assert result.properties.per_slot == per_slot
                    text = str(status.renderable)
                    assert "Configured context  1,024 tokens" in text
                    assert f"Context per slot  {per_slot:,} tokens" in text
                    assert "Total runtime context  1,024 tokens" in text
                    assert "Server slots  2" in text
                    if metrics:
                        assert result.metrics.prompt_rate > 0
                        assert result.metrics.decode_rate > 0
                        assert "Reported generation rate" in text
                    else:
                        assert "Metrics unavailable" in text
                    print(
                        f"{build} {platform.mac_ver()[0]} {platform.machine()}; "
                        f"per-slot={result.properties.per_slot}, slots=2, total={total}; "
                        f"metrics={metrics}, shared={shared_context}; {result.metrics!s}",
                        flush=True,
                    )
                finally:
                    claim = server_lifecycle.current_server_claim(app, "llamacpp")
                    if claim is not None:
                        if not stop.disabled:
                            stop.press()
                            await wait_for(
                                lambda: (
                                    server_lifecycle.current_server_claim(
                                        app, "llamacpp"
                                    )
                                    is None
                                )
                            )
                        else:
                            await server_lifecycle.stop_server_process(
                                app,
                                "llamacpp",
                                "observation check",
                                expected_claim=claim,
                            )
                await wait_for(lambda: view._observation is None)
    with model.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
