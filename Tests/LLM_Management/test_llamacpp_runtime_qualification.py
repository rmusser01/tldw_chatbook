"""Bounded inference and launch evidence for one registered llama.cpp process."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from tldw_chatbook.LLM_Management import llamacpp_connection as connection
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink


def _target():
    owner = connection.LlamaCppConnectionOwner()
    request = owner.begin(
        "https://127.0.0.1:9876/tenant",
        runtime_owner="lab_process",
        live_check=lambda: True,
    )
    assert owner.accept(
        connection.LlamaCppProbeResult(
            request, "ready", ("chatbook-llamacpp",), "chatbook-llamacpp"
        )
    )
    return owner, owner.snapshot().target


def _props():
    return {
        "build_info": "b13145-efa8709c5",
        "model_path": "/private/example/model.gguf",
        "model_alias": "chatbook-llamacpp",
        "total_slots": 1,
        "default_generation_settings": {"n_ctx": 512},
    }


def _completion():
    return {
        "model": "chatbook-llamacpp",
        "system_fingerprint": "b13145-efa8709c5",
        "choices": [
            {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
        ],
        "usage": {"completion_tokens": 2},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "bad-model",
        "wrong-model-path",
        "different-build",
        "empty",
        "over-budget",
        "oversize",
        "compressed",
        "redirect",
        "stale",
    ],
)
async def test_qualification_uses_exact_alias_and_requires_real_bounded_inference(
    failure,
    caplog,
):
    caplog.set_level(logging.INFO, logger="httpx")
    caplog.set_level(logging.DEBUG, logger="httpcore.http11")
    owner, target = _target()
    request_paths = []

    def respond(request):
        logging.getLogger("httpcore.http11").debug("private-header-sentinel")
        request_paths.append((request.method, request.url.path))
        assert request.url.host == "127.0.0.1"
        assert request.headers["authorization"] == "Bearer private-exact-credential"
        if request.method == "GET":
            payload = _props()
            if failure == "wrong-model-path":
                payload["model_path"] = "/different/model.gguf"
            return httpx.Response(200, json=payload)
        body = json.loads(request.content)
        assert body["model"] == "chatbook-llamacpp"
        assert body["max_tokens"] == 8
        assert body["stream"] is False
        assert len(body["messages"]) == 1
        assert "private" not in body["messages"][0]["content"]
        payload = _completion()
        if failure == "bad-model":
            payload["model"] = "other"
        elif failure == "different-build":
            payload["system_fingerprint"] = "b13146-efa8709c5"
        elif failure == "empty":
            payload["choices"][0]["message"]["content"] = "   "
        elif failure == "over-budget":
            payload["usage"]["completion_tokens"] = 9
        elif failure == "oversize":
            return httpx.Response(200, content=b"a" * (65 * 1024))
        elif failure == "compressed":
            return httpx.Response(200, headers={"content-encoding": "br"})
        elif failure == "redirect":
            return httpx.Response(307, headers={"location": "https://example.test/"})
        elif failure == "stale":
            owner.invalidate()
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        kwargs = dict(
            expected_model_path="/private/example/model.gguf",
            current=lambda: owner.is_current(target),
            credential="private-exact-credential",
            client=client,
        )
        if failure:
            with pytest.raises(RuntimeError) as refused:
                await connection.check_runtime_inference(target, **kwargs)
            assert "private" not in str(refused.value)
            assert "example.test" not in str(refused.value)
        else:
            observed = await connection.check_runtime_inference(target, **kwargs)
            assert (observed.build, observed.context_size, observed.slots) == (
                "b13145 (efa8709c5)",
                512,
                1,
            )
    expected = [("GET", "/tenant/props")]
    if failure != "wrong-model-path":
        expected.append(("POST", "/tenant/v1/chat/completions"))
    assert request_paths == expected
    assert "/tenant/" not in caplog.text
    assert "private-header-sentinel" not in caplog.text


@pytest.mark.asyncio
async def test_external_connection_cannot_submit_qualification():
    target = connection.LlamaCppConnectionTarget(
        "http://127.0.0.1:8080", "chatbook-llamacpp", "external_server", 1
    )

    def unexpected(_request):
        pytest.fail("an external connection received a qualification request")

    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as client:
        with pytest.raises(RuntimeError, match="owned"):
            await connection.check_runtime_inference(
                target,
                expected_model_path="/some/model.gguf",
                current=lambda: True,
                client=client,
            )


_CPU_STARTUP = (
    b"0.00.182.225 I llama_context: n_batch               = 64\n"
    b"0.00.182.225 I llama_context: n_ubatch              = 32\n"
    b"0.00.182.225 I llama_context: flash_attn            = disabled\n"
    b"0.00.183.283 I sched_reserve:        CPU compute buffer size =     1.00 MiB\n"
    b"0.00.182.397 I llama_kv_cache: size = 1.00 MiB (512 cells), K (f16): 0.50 MiB, V (f16): 0.50 MiB\n"
    b"0.00.174.915 I cmn  common_param: system_info: n_threads = 2 (n_threads_batch = 4) / 8 | CPU : ...\n"
)


def _feed_startup(sink, payload):
    for line in payload.splitlines():
        sink.feed_startup_line(line)


def test_startup_evidence_requires_cpu_and_conflicting_observations_are_ineligible():
    sink = DiagnosticSink()
    _feed_startup(sink, _CPU_STARTUP)
    evidence = sink.cpu_qualification_settings()
    assert evidence == (
        ("batch_size", 64),
        ("cache_type_k", "f16"),
        ("cache_type_v", "f16"),
        ("flash_attention", "off"),
        ("threads", 2),
        ("threads_batch", 4),
        ("ubatch_size", 32),
    )
    sink.feed_startup_line(
        b"llama_init_from_model:      Metal compute buffer size =     1.00 MiB"
    )
    assert sink.cpu_qualification_settings() is None


def test_unknown_or_ambiguous_launch_settings_do_not_make_evidence(tmp_path):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llamacpp_runtime_qualification as qualification,
    )

    model = tmp_path / "local.gguf"
    model.write_bytes(b"test model")
    args = ("--gpu-layers", "0", "--flash-attn", "off")
    settings = qualification.capture_qualification_launch(model, args, {})
    assert settings is not None and settings.model_path == model.resolve()
    assert (
        qualification.capture_qualification_launch(
            model, (*args, "--verbosity", "4"), {}
        )
        is not None
    )
    for invalid_args, env in (
        ((*args, "--verbosity", "1"), {}),
        ((), {}),
        ((*args, "--n-gpu-layers=0"), {}),
        ((*args, "--lora", str(model)), {}),
        (args, {"GGML_BACKEND_PATH": "/not/verified"}),
    ):
        assert (
            qualification.capture_qualification_launch(model, invalid_args, env) is None
        )
    model.write_bytes(b"other model")
    assert not settings.model_is_current()


def test_missing_cpu_or_flash_observation_is_insufficient():
    sink = DiagnosticSink()
    _feed_startup(
        sink, _CPU_STARTUP.replace(b"CPU compute buffer", b"unknown compute buffer")
    )
    assert sink.cpu_qualification_settings() is None
    sink = DiagnosticSink()
    _feed_startup(sink, _CPU_STARTUP.replace(b" = disabled", b" = auto"))
    assert sink.cpu_qualification_settings() is None


def test_changed_model_locator_with_a_symlink_loop_refuses_evidence(tmp_path):
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llamacpp_runtime_qualification as qualification,
    )

    model = tmp_path / "model.gguf"
    model.write_bytes(b"model")
    locator = tmp_path / "selected.gguf"
    locator.symlink_to(model)
    args = ("--gpu-layers", "0", "--flash-attn", "off")
    launch = qualification.capture_qualification_launch(locator, args, {})
    assert launch is not None
    locator.unlink()
    locator.symlink_to(locator)
    assert not launch.model_is_current()
    assert qualification.capture_qualification_launch(locator, args, {}) is None
