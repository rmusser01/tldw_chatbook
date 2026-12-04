from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from unittest.mock import Mock

import httpx
import pytest

from tldw_chatbook.Provider_Contract import ChatConfigurationError
from tldw_chatbook.LLM_Calls.qwencloud import normalize_qwencloud_base_url
from tldw_chatbook.LLM_Provider_Catalog import openai_compatible_model_discovery
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_merge import (
    resolve_discovered_model_capability_status,
)
from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
    build_models_url,
    discover_openai_compatible_models,
    fingerprint_endpoint,
    normalize_models_response,
    supports_openai_compatible_model_discovery,
)


def test_chat_completions_url_maps_to_models_url():
    assert (
        build_models_url("https://api.example.test/v1/chat/completions", "custom")
        == "https://api.example.test/v1/models"
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/responses",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/responses/",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions/",
    ],
)
def test_qwencloud_models_url_normalizes_base_and_both_request_endpoints(endpoint):
    original_endpoint = endpoint

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert (
        build_models_url(endpoint, "qwencloud")
        == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models"
    )
    assert endpoint == original_endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://workspace.example/api/v2",
        "https://workspace.example/api/v2/",
        "https://workspace.example/api/v2/responses",
        "https://workspace.example/api/v2/responses/",
        "https://workspace.example/api/v2/chat/completions",
        "https://workspace.example/api/v2/chat/completions/",
    ],
)
def test_qwencloud_custom_prefix_normalizes_base_and_request_endpoints(endpoint):
    original_endpoint = endpoint

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert (
        build_models_url(endpoint, "qwencloud")
        == "https://workspace.example/api/v2/models"
    )
    assert endpoint == original_endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://workspace.example/api/v2/responses/extra",
        "https://workspace.example/api/v2/chat/completions/extra",
        "https://user:secret@/api/v2/responses",
        "https://user:secret@[::1/compatible-mode/v1/responses?api_key=secret",
    ],
)
def test_qwencloud_discovery_rejects_lookalike_or_malformed_paths(endpoint):
    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is False


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://workspace.example/api//v2",
        "https://workspace.example/api/v2/./responses",
        "https://workspace.example/api/v2/../responses",
        "https://workspace.example/api/v2/%zz/responses",
        "https://workspace.example/api/v2/models/models",
        "https://workspace.example/api/v2/models/responses",
        "https://workspace.example/api/v2/models/chat/completions",
        "https://workspace.example/api/v2/chat/completions/bridge/responses",
        "https://workspace.example%evil/api/v2",
        "https://workspace.example|evil/api/v2",
        "https://workspace.example^evil/api/v2",
        "https://workspace.example:/api/v2",
        "https://workspace.example\\@evil.example/api/v2",
        "https://workspace.example\x1f.evil/api/v2",
    ],
)
def test_qwencloud_discovery_rejects_structurally_unsafe_endpoints(endpoint):
    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is False


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://workspace.example/api%2fv2",
        "https://workspace.example/api%252Fv2",
        "https://workspace.example/api%5Cv2",
        "https://workspace.example/api/v2/%2e/responses",
        "https://workspace.example/api/v2/%2E%2e/responses",
        "https://workspace.example/api/v2/%252e%252e/responses",
        "https://workspace.example/api/v2/res%70onses",
        "https://workspace.example/api/v2/RES%70ONSES",
        "https://workspace.example/api/v2/chat/%63ompletions",
        "https://workspace.example/api/v2/mod%65ls",
        "https://workspace.example/api/v2/res%2570onses",
        "https://workspace.example/api/v2/chat/%2563ompletions",
        "https://workspace.example/api/v2/mod%2565ls",
        "https://workspace.example/api/v2/res%252570onses",
    ],
)
def test_qwencloud_discovery_rejects_encoded_endpoint_structure(endpoint):
    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is False


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        (
            "https://workspace.example/tenant%20alpha/api/v2",
            "https://workspace.example/tenant%20alpha/api/v2/models",
        ),
        (
            "https://workspace.example/caf%C3%A9/api/v2/responses",
            "https://workspace.example/caf%C3%A9/api/v2/models",
        ),
        (
            "https://workspace.example/tenant%2520alpha/api/v2/chat/completions",
            "https://workspace.example/tenant%2520alpha/api/v2/models",
        ),
        (
            "https://workspace.example/mod%65ls/api/v2/chat/completions",
            "https://workspace.example/mod%65ls/api/v2/models",
        ),
    ],
)
def test_qwencloud_discovery_preserves_safe_encoded_prefix_data(endpoint, expected):
    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert build_models_url(endpoint, "qwencloud") == expected


@pytest.mark.parametrize(
    ("endpoint", "expected_base"),
    [
        ("https://workspace.example", "https://workspace.example"),
        ("https://workspace.example/api/v2", "https://workspace.example/api/v2"),
        (
            "https://workspace.example/api/v2/responses",
            "https://workspace.example/api/v2",
        ),
        (
            "https://workspace.example/api/v2/chat/completions/",
            "https://workspace.example/api/v2",
        ),
        (
            "https://workspace.example/api/RESPONSES",
            "https://workspace.example/api/RESPONSES",
        ),
        (
            "https://workspace.example/tenant-responses/api/v2",
            "https://workspace.example/tenant-responses/api/v2",
        ),
        (
            "https://workspace.example/completion-gateway/api/v2",
            "https://workspace.example/completion-gateway/api/v2",
        ),
        (
            "https://workspace.example/api/v2/responses-extra",
            "https://workspace.example/api/v2/responses-extra",
        ),
        (
            "https://workspace.example/api/v2/chat/completions-extra",
            "https://workspace.example/api/v2/chat/completions-extra",
        ),
        (
            "https://workspace.example/api/v2/myresponses",
            "https://workspace.example/api/v2/myresponses",
        ),
    ],
)
def test_qwencloud_discovery_matches_runtime_base_contract(endpoint, expected_base):
    original_endpoint = endpoint

    assert normalize_qwencloud_base_url(endpoint) == expected_base
    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert build_models_url(endpoint, "qwencloud") == f"{expected_base}/models"
    assert endpoint == original_endpoint


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:secret-canary@workspace.example/api/v2",
        "https://workspace.example/api/v2?api_key=secret-canary",
        "https://workspace.example/api/v2#secret-canary",
        "https://[fe80::1%25eth0]:8000/api/v2",
    ],
    ids=(
        "credential-userinfo",
        "api-key-query",
        "fragment-secret",
        "ipv6-zone",
    ),
)
def test_qwencloud_discovery_rejects_runtime_invalid_endpoint_without_secret_output(
    endpoint,
):
    with pytest.raises(ChatConfigurationError):
        normalize_qwencloud_base_url(endpoint)

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is False
    assert "secret-canary" not in build_models_url(endpoint, "qwencloud")
    assert "secret-canary" not in fingerprint_endpoint(endpoint)


def test_qwencloud_discovery_rejects_oversized_endpoint_before_classification():
    endpoint = f"https://workspace.example/{'a' * 2000}"

    with pytest.raises(ChatConfigurationError):
        normalize_qwencloud_base_url(endpoint)

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is False


def test_catalog_rejects_oversized_endpoint_before_url_parsing(monkeypatch):
    endpoint = f"https://workspace.example/{'a' * 2000}"
    parser = Mock(side_effect=AssertionError("oversized endpoint was parsed"))
    monkeypatch.setattr(openai_compatible_model_discovery, "urlparse", parser)

    assert supports_openai_compatible_model_discovery("vllm", endpoint) is False
    assert fingerprint_endpoint(endpoint) == endpoint
    parser.assert_not_called()


def test_qwencloud_discovery_preserves_valid_ipv6_port():
    endpoint = "https://[2001:db8::1]:8443/api/v2/responses/"

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert (
        build_models_url(endpoint, "qwencloud")
        == "https://[2001:db8::1]:8443/api/v2/models"
    )


def test_non_qwen_discovery_refuses_a_scoped_ipv6_zone_id_as_the_save_does():
    """TASK-39041 rewrote PR #1562's pin, which kept this endpoint listing.
    Owner decision (2026-11-06): refuse it everywhere, as the save and TTS do;
    zone ids are link-local only."""
    endpoint = "http://[fe80::1%25eth0]:8000/v1"

    assert supports_openai_compatible_model_discovery("vllm", endpoint) is False


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://workspace.example%evil/v1",
        "http://workspace.example|evil/v1",
        "http://workspace.example^evil/v1",
        "http://workspace.example/v1//",
        "http://workspace.example/%zz/v1/chat/completions",
        "http://workspace.example/../v1/chat/completions",
        "http://workspace.example/api%2fv1/chat/completions",
        "http://workspace.example/res%70onses/v1/chat/completions",
        "http://workspace.example/v1/chat/completions/chat/completions",
    ],
)
def test_non_qwen_discovery_still_rejects_malformed_endpoint_structure(endpoint):
    assert supports_openai_compatible_model_discovery("vllm", endpoint) is False


def test_qwencloud_discovery_preserves_safe_reserved_word_inside_custom_prefix():
    endpoint = "https://workspace.example/models/api/v2/chat/completions"

    assert supports_openai_compatible_model_discovery("qwencloud", endpoint) is True
    assert (
        build_models_url(endpoint, "qwencloud")
        == "https://workspace.example/models/api/v2/models"
    )


def test_responses_suffix_is_not_broadly_inferred_for_other_endpoint_shapes():
    for endpoint in (
        "https://api.example.test/v1/responses",
        "https://api.example.test/api/v2/responses",
        "https://api.example.test/compatible-mode/v1/responses",
    ):
        assert supports_openai_compatible_model_discovery("openai", endpoint) is False
        assert build_models_url(endpoint, "openai") == endpoint


def test_llamacpp_completion_url_maps_to_v1_models():
    assert (
        build_models_url("http://127.0.0.1:9099/completion", "llama_cpp")
        == "http://127.0.0.1:9099/v1/models"
    )


def test_llamacpp_completion_url_drops_userinfo():
    assert (
        build_models_url("https://user:secret@example.test/completion", "llama_cpp")
        == "https://example.test/v1/models"
    )


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("localhost:8000", "http://localhost:8000/v1/models"),
        ("https://api.example.test", "https://api.example.test/v1/models"),
        (
            "https://api.example.test/api/v1/chat/completions",
            "https://api.example.test/api/v1/models",
        ),
        (
            "https://api.example.test/openai/v1/chat/completions",
            "https://api.example.test/openai/v1/models",
        ),
        (
            "https://api.example.test/inference/v1/chat/completions",
            "https://api.example.test/inference/v1/models",
        ),
    ],
)
def test_common_base_and_prefixed_openai_paths_map_to_models(endpoint, expected):
    assert supports_openai_compatible_model_discovery("custom", endpoint) is True
    assert build_models_url(endpoint, "custom") == expected


@pytest.mark.parametrize(
    ("provider", "endpoint", "expected"),
    [
        # ADR-179 Phase 2 Task 5: the Fireworks engine preset's default
        # base URL carries the /inference/v1 served-path prefix, which is
        # NOT a bare /v1 -- without the explicit-path entry the discovery
        # gate rejects it and catalog auto-refresh never fires for
        # fireworks. The other two inference-cloud preset defaults use the
        # standard /v1 shape the gate has always accepted.
        (
            "fireworks",
            "https://api.fireworks.ai/inference/v1",
            "https://api.fireworks.ai/inference/v1/models",
        ),
        (
            "together",
            "https://api.together.xyz/v1",
            "https://api.together.xyz/v1/models",
        ),
        (
            "cerebras",
            "https://api.cerebras.ai/v1",
            "https://api.cerebras.ai/v1/models",
        ),
    ],
)
def test_inference_cloud_default_base_urls_pass_the_gate(provider, endpoint, expected):
    assert supports_openai_compatible_model_discovery(provider, endpoint) is True
    assert build_models_url(endpoint, provider) == expected


def test_space_separated_provider_label_can_infer_openai_compatible_base_url():
    assert (
        supports_openai_compatible_model_discovery("Local LLM", "http://127.0.0.1:8000")
        is True
    )


@pytest.mark.parametrize(
    "provider", ["anthropic", "google", "cohere", "huggingface", "ollama"]
)
def test_native_provider_base_urls_do_not_infer_openai_compatibility(provider):
    assert (
        supports_openai_compatible_model_discovery(provider, "https://api.example.test")
        is False
    )


@pytest.mark.parametrize(
    "provider", ["anthropic", "google", "cohere", "huggingface", "ollama"]
)
def test_native_provider_explicit_openai_compatible_paths_are_eligible(provider):
    assert (
        supports_openai_compatible_model_discovery(
            provider,
            "https://api.example.test/v1",
        )
        is True
    )


def test_malformed_endpoint_port_is_not_eligible_and_does_not_crash():
    endpoint = "https://user:secret@example.test:bad/v1/models"

    assert supports_openai_compatible_model_discovery("custom", endpoint) is False
    # TASK-38963 review r10e-rev3, rewritten on purpose: an endpoint discovery
    # and the contract both refuse gets the sentinel, never its host or path.
    assert fingerprint_endpoint(endpoint) == "https://[invalid-endpoint]"


@pytest.mark.parametrize(
    ("endpoint", "models_url"),
    [
        ("http://127.0.0.1:5001/api/v1/generate", "http://127.0.0.1:5001/v1/models"),
        ("http://localhost:5001/api/v1/generate/", "http://localhost:5001/v1/models"),
        (
            "https://kobold.example.test/proxy/api/v1/generate",
            "https://kobold.example.test/proxy/v1/models",
        ),
        # The contract decodes an unreserved escape before it matches the route.
        ("http://127.0.0.1:5001/api/v1/gen%65rate", "http://127.0.0.1:5001/v1/models"),
    ],
)
def test_native_kobold_generate_lists_where_the_endpoint_contract_says(
    endpoint, models_url
):
    """TASK-35832, rewritten on purpose (was refused as native): koboldcpp's
    template endpoint lists at the URL Switch model probes, its root's
    /v1/models, which the endpoint contract names."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        resolve_provider_endpoint,
    )

    assert supports_openai_compatible_model_discovery("koboldcpp", endpoint) is True
    assert build_models_url(endpoint, "koboldcpp") == models_url
    assert resolve_provider_endpoint("koboldcpp", endpoint).models_url == models_url


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://127.0.0.1:5001/v1/api/v1/generate",
        "http://127.0.0.1:5001/v1/models/api/v1/generate",
        "http://127.0.0.1:5001/api/v1/generate?key=secret",
    ],
)
def test_kobold_generate_the_endpoint_contract_refuses_is_not_eligible(endpoint):
    """TASK-35832 AC#3: an API suffix before the native route is ambiguous."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        resolve_provider_endpoint,
    )

    assert resolve_provider_endpoint("koboldcpp", endpoint).errors
    assert supports_openai_compatible_model_discovery("koboldcpp", endpoint) is False


@pytest.mark.parametrize(
    ("endpoint", "models_url"),
    [
        ("http://127.0.0.1:5001", "http://127.0.0.1:5001/v1/models"),
        ("http://localhost:5001/", "http://localhost:5001/v1/models"),
        ("localhost:5001", "http://localhost:5001/v1/models"),
        ("http://127.0.0.1:5001/kobold", "http://127.0.0.1:5001/kobold/v1/models"),
        (
            "https://kobold.example.test/proxy/",
            "https://kobold.example.test/proxy/v1/models",
        ),
        # The contract matches the native route case and all, so this is a
        # prefix root too.
        (
            "http://127.0.0.1:5001/API/V1/GENERATE",
            "http://127.0.0.1:5001/API/V1/GENERATE/v1/models",
        ),
    ],
)
def test_kobold_root_and_prefix_roots_list_where_switch_model_probes(
    endpoint, models_url
):
    """TASK-36380 AC#1, rewritten on purpose (TASK-35832 pinned the prefix
    roots refused): Switch model probes a koboldcpp root's or prefix root's
    /v1/models, and Discover lists from that same URL."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        ConnectionProbeAvailability,
        connection_probe_availability,
        resolve_provider_endpoint,
    )

    assert connection_probe_availability("koboldcpp", endpoint) is (
        ConnectionProbeAvailability.MODELS_ROUTE
    )
    assert resolve_provider_endpoint("koboldcpp", endpoint).models_url == models_url
    assert supports_openai_compatible_model_discovery("koboldcpp", endpoint) is True
    assert build_models_url(endpoint, "koboldcpp") == models_url


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:5001",
        "http://localhost:5001/v1",
        "http://localhost:5001/v1/models",
        "http://localhost:5001/v1/chat/completions",
        "http://localhost:5001/api/v1/generate",
        "http://localhost:5001/kobold",
        # The generic rules read these two as models routes; the contract
        # reads /models as a prefix root and refuses /v1/openai.
        "http://localhost:5001/models",
        "http://localhost:5001/v1/openai",
        "http://localhost:5001/v1/api/v1/generate",
        "http://localhost:5001/v1?key=secret",
        "http://[fe80::1%25eth0]:5001/v1",
        "ftp://localhost:5001/v1",
    ],
)
def test_kobold_discovery_lists_exactly_where_switch_model_probes(endpoint):
    """TASK-36380: one source of truth. koboldcpp's Discover models is
    eligible exactly when Switch model's probe is, at the contract's URL."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        ConnectionProbeAvailability,
        connection_probe_availability,
        resolve_provider_endpoint,
    )

    probes = connection_probe_availability("koboldcpp", endpoint) is (
        ConnectionProbeAvailability.MODELS_ROUTE
    )
    assert supports_openai_compatible_model_discovery("koboldcpp", endpoint) is probes
    if probes:
        assert build_models_url(endpoint, "koboldcpp") == (
            resolve_provider_endpoint("koboldcpp", endpoint).models_url
        )


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:5001/chat/completions/x",
        "http://localhost:5001/responses/kobold",
        "http://localhost:5001/models/chat/completions",
        "http://localhost:5001/%252541",
        "http://localhost:5001/" + "k" * 1990,
    ],
)
def test_kobold_shapes_discoverys_url_checks_refuse_stay_refused(endpoint):
    """TASK-36380 AC#1, a recorded gap: discovery's own URL checks run first
    and refuse a non-final request tail, a double escape or an endpoint over
    2,000 characters, though Switch model probes them. None is a shape
    koboldcpp's native send uses; Settings shows its generic copy."""
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        ConnectionProbeAvailability,
        connection_probe_availability,
    )

    assert connection_probe_availability("koboldcpp", endpoint) is (
        ConnectionProbeAvailability.MODELS_ROUTE
    )
    reason = openai_compatible_model_discovery.contract_refusal_reason
    assert supports_openai_compatible_model_discovery("koboldcpp", endpoint) is False
    assert reason("koboldcpp", endpoint) is None


def test_a_kobold_endpoint_the_contract_refuses_gives_the_contracts_reason():
    """TASK-36380 AC#2: Settings names why the contract refuses a koboldcpp
    endpoint. TASK-38963's review gives every provider the contract's reason
    (rewritten on purpose: vllm got None, and Settings asked a refused host
    for an http:// /v1 endpoint it already was)."""
    reason = openai_compatible_model_discovery.contract_refusal_reason

    ambiguous = "http://localhost:5001/v1/api/v1/generate"
    assert reason("koboldcpp", ambiguous) == "Endpoint path has ambiguous API suffixes."
    assert reason("koboldcpp", "http://localhost:5001/v1?key=x") == (
        "Endpoint URL must not include a query."
    )
    assert reason("koboldcpp", "http://localhost:5001") is None
    assert reason("vllm", ambiguous) == "Endpoint path has ambiguous API suffixes."
    assert reason("vllm", "http://localhost:8000/v1") is None


def test_kobold_with_explicit_v1_endpoint_is_eligible():
    assert (
        supports_openai_compatible_model_discovery(
            "koboldcpp",
            "http://127.0.0.1:5001/v1",
        )
        is True
    )


def test_ollama_native_tags_is_not_eligible_in_v1():
    assert (
        supports_openai_compatible_model_discovery(
            "ollama",
            "http://127.0.0.1:11434/api/tags",
        )
        is False
    )


def test_normalizes_openai_models_response_to_raw_model_ids():
    payload = {"data": [{"id": "gpt-4.1"}, {"id": "gpt-4.1-mini"}]}

    models = normalize_models_response(
        payload,
        provider="OpenAI",
        provider_list_key="OpenAI",
        endpoint_fingerprint="abc",
        now_iso="2026-06-04T12:00:00Z",
    )

    assert [model.model_id for model in models] == ["gpt-4.1", "gpt-4.1-mini"]
    assert models[0].source == "runtime_discovered"


def test_response_metadata_does_not_include_sensitive_headers():
    payload = {
        "data": [
            {
                "id": "model-a",
                "owned_by": "org",
                "api_key": "secret",
                "sessionToken": "secret",
                "metadata": {
                    "access_token": "secret",
                    "accessToken": "secret",
                    "auth_token": "secret",
                    "bearerToken": "secret",
                    "client_secret": "secret",
                    "credential": "secret",
                    "id_token": "secret",
                    "privateKey": "secret",
                    "private_key": "secret",
                    "refreshToken": "secret",
                    "refresh_token": "secret",
                    "session_token": "secret",
                    "safe": "visible",
                },
                "variants": [
                    {"token": "secret"},
                    {"bearer_token": "secret"},
                    {"safe": "visible"},
                ],
            }
        ]
    }

    models = normalize_models_response(
        payload,
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="abc",
        now_iso="2026-06-04T12:00:00Z",
    )

    assert "authorization" not in {key.lower() for key in models[0].metadata_raw_safe}
    assert "api_key" not in models[0].metadata_raw_safe
    assert "sessionToken" not in models[0].metadata_raw_safe
    assert "access_token" not in models[0].metadata_raw_safe["metadata"]
    assert "accessToken" not in models[0].metadata_raw_safe["metadata"]
    assert "auth_token" not in models[0].metadata_raw_safe["metadata"]
    assert "bearerToken" not in models[0].metadata_raw_safe["metadata"]
    assert "client_secret" not in models[0].metadata_raw_safe["metadata"]
    assert "credential" not in models[0].metadata_raw_safe["metadata"]
    assert "id_token" not in models[0].metadata_raw_safe["metadata"]
    assert "privateKey" not in models[0].metadata_raw_safe["metadata"]
    assert "private_key" not in models[0].metadata_raw_safe["metadata"]
    assert "refreshToken" not in models[0].metadata_raw_safe["metadata"]
    assert "refresh_token" not in models[0].metadata_raw_safe["metadata"]
    assert "session_token" not in models[0].metadata_raw_safe["metadata"]
    assert models[0].metadata_raw_safe["metadata"]["safe"] == "visible"
    assert "token" not in models[0].metadata_raw_safe["variants"][0]
    assert "bearer_token" not in models[0].metadata_raw_safe["variants"][1]
    assert models[0].metadata_raw_safe["variants"][2]["safe"] == "visible"


def test_duplicate_model_ids_preserve_first_occurrence():
    payload = {
        "data": [
            {"id": "model-a", "owned_by": "first"},
            {"id": "model-b", "owned_by": "second"},
            {"id": "model-a", "owned_by": "duplicate"},
        ]
    }

    models = normalize_models_response(
        payload,
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="abc",
        now_iso="2026-06-04T12:00:00Z",
    )

    assert [model.model_id for model in models] == ["model-a", "model-b"]
    assert models[0].metadata_raw_safe["owned_by"] == "first"


@pytest.mark.parametrize(
    "payload",
    [
        {"data": "not-a-list"},
        {"data": [{"object": "model"}]},
        {"data": [{"id": ""}]},
    ],
)
def test_invalid_models_response_raises_value_error(payload):
    with pytest.raises(ValueError, match="Invalid models response"):
        normalize_models_response(
            payload,
            provider="Custom",
            provider_list_key="Custom",
            endpoint_fingerprint="abc",
            now_iso="2026-06-04T12:00:00Z",
        )


def test_endpoint_fingerprint_redacts_credentials_and_query_params():
    fingerprint = fingerprint_endpoint(
        "https://user:secret@example.test:8443/v1/models?api_key=secret&debug=1"
    )

    assert fingerprint == "https://example.test:8443/v1/models"
    assert "secret" not in fingerprint
    assert "api_key" not in fingerprint


def test_endpoint_fingerprint_redacts_credentials_for_unsupported_scheme():
    fingerprint = fingerprint_endpoint(
        "ftp://user:secret@example.test/v1/models?api_key=secret"
    )

    # TASK-38963 review r10e-rev3, rewritten on purpose: an endpoint discovery
    # and the contract both refuse gets the sentinel, never its host or path.
    assert fingerprint == "ftp://[invalid-endpoint]"
    assert "secret" not in fingerprint
    assert "api_key" not in fingerprint


def test_endpoint_fingerprint_redacts_credentials_for_host_only_malformed_port():
    fingerprint = fingerprint_endpoint(
        "user:secret@example.test:bad/v1/models?api_key=secret"
    )

    # TASK-38963 review r10e-rev3, rewritten on purpose: an endpoint discovery
    # and the contract both refuse gets the sentinel, never its host or path.
    assert fingerprint == "[invalid-endpoint]"
    assert "secret" not in fingerprint
    assert "api_key" not in fingerprint


def test_endpoint_fingerprint_redacts_credentials_for_unparseable_authority():
    fingerprint = fingerprint_endpoint(
        "https://user:secret@[::1/v1/models?api_key=secret"
    )

    assert fingerprint == "https://[invalid-endpoint]"
    assert "user" not in fingerprint
    assert "secret" not in fingerprint
    assert "api_key" not in fingerprint


def test_endpoint_with_userinfo_but_no_host_is_not_eligible_or_leaky():
    endpoint = "https://user:secret@/v1"

    assert supports_openai_compatible_model_discovery("custom", endpoint) is False
    assert fingerprint_endpoint(endpoint) == "https://[invalid-endpoint]"


@pytest.mark.asyncio
async def test_malformed_endpoint_reports_distinct_error_kind():
    """TASK-367: a malformed URL (e.g. a dropped 'h' → invalid scheme) must be
    reported as a distinct 'malformed_endpoint' error, not misdiagnosed as a
    missing-/v1-path 'unsupported_endpoint' problem."""
    malformed = await discover_openai_compatible_models(
        provider="custom",
        provider_list_key="custom",
        endpoint="ttp://127.0.0.1:9099/v1",
        api_key=None,
    )
    assert malformed.status == "unsupported"
    assert malformed.error.kind == "malformed_endpoint"

    # A valid URL whose PATH is not OpenAI-compatible stays unsupported_endpoint.
    # TASK-35832, rewritten on purpose: koboldcpp's bare native route now
    # lists, so the example is the one the endpoint contract calls ambiguous.
    unsupported = await discover_openai_compatible_models(
        provider="koboldcpp",
        provider_list_key="koboldcpp",
        endpoint="http://127.0.0.1:5001/v1/api/v1/generate",
        api_key=None,
    )
    assert unsupported.status == "unsupported"
    assert unsupported.error.kind == "unsupported_endpoint"


@pytest.mark.asyncio
async def test_kobold_native_endpoint_discovers_from_its_roots_v1_models():
    """TASK-35832 AC#1: the request goes to the root's /v1/models."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "kobold-served"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="koboldcpp",
            provider_list_key="koboldcpp",
            endpoint="http://127.0.0.1:5001/api/v1/generate",
            api_key=None,
            client=client,
        )

    assert result.status == "success", result.error
    assert [model.model_id for model in result.models] == ["kobold-served"]
    assert [str(request.url) for request in requests] == [
        "http://127.0.0.1:5001/v1/models"
    ]
    assert result.endpoint_fingerprint == "http://127.0.0.1:5001/api/v1/generate"


@pytest.mark.asyncio
async def test_discovers_models_with_authorization_header_when_api_key_present():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"data": [{"id": "runtime-a"}, {"id": "runtime-b"}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1/chat/completions",
            api_key="test-key",
            client=client,
        )

    assert result.status == "success"
    assert [model.model_id for model in result.models] == ["runtime-a", "runtime-b"]
    assert str(requests[0].url) == "https://api.example.test/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert "test-key" not in (result.endpoint_fingerprint or "")


@pytest.mark.asyncio
async def test_discovery_owned_async_client_uses_context_manager(monkeypatch):
    events: list[str] = []

    class FakeAsyncClient:
        # `verify` is injected by the TLS-trust-aware factory
        # (Utils.tls_trust.build_httpx_async_client); the stub accepts and
        # ignores it, same as the real httpx.AsyncClient constructor.
        def __init__(self, *, timeout, verify=True):
            events.append(f"init:{timeout}")

        async def __aenter__(self):
            events.append("enter")
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            events.append("exit")

        def stream(
            self, method, url, headers=None, params=None, follow_redirects=False
        ):
            del headers, params, follow_redirects
            events.append(f"stream:{method}:{url}")
            response = httpx.Response(
                200,
                json={"data": [{"id": "runtime-a"}]},
                request=httpx.Request(method, url),
            )

            class StreamContext:
                async def __aenter__(self):
                    events.append("stream-enter")
                    return response

                async def __aexit__(self, exc_type, exc, traceback):
                    del exc_type, exc, traceback
                    events.append("stream-exit")
                    await response.aclose()

            return StreamContext()

        async def aclose(self):
            events.append("manual-close")

    monkeypatch.setattr(
        openai_compatible_model_discovery.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    result = await discover_openai_compatible_models(
        provider="Custom",
        provider_list_key="Custom",
        endpoint="https://api.example.test/v1",
        api_key=None,
    )

    assert result.status == "success"
    assert events == [
        "init:10.0",
        "enter",
        "stream:GET:https://api.example.test/v1/models",
        "stream-enter",
        "stream-exit",
        "exit",
    ]


@pytest.mark.asyncio
async def test_discovery_returns_typed_error_for_invalid_response():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": "invalid"})
        )
    ) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "invalid_response"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [["runtime-a"], [{"name": "no-id"}], [[{"id": "nested"}]]])
async def test_bare_array_listing_of_non_model_objects_stays_invalid(body):
    """TASK-34361 accepts Together's bare array, but only of model objects.

    Args:
        body: A bare JSON array whose entries are not model objects with an id.
    """
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    ) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "invalid_response"


@pytest.mark.asyncio
async def test_discovery_returns_typed_error_for_non_json_response():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text="not-json")
        )
    ) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "invalid_response"


@pytest.mark.asyncio
async def test_discovery_returns_typed_error_for_request_failure():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "request_failed"


@pytest.mark.asyncio
async def test_discovery_returns_typed_error_for_unsupported_endpoint():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    ) as client:
        result = await discover_openai_compatible_models(
            provider="ollama",
            provider_list_key="Ollama",
            endpoint="http://127.0.0.1:11434/api/tags",
            api_key=None,
            client=client,
        )

    assert result.status == "unsupported"
    assert result.error is not None
    assert result.error.kind == "unsupported_endpoint"


def test_openrouter_api_v1_path_maps_to_models():
    assert (
        supports_openai_compatible_model_discovery(
            "openrouter", "https://openrouter.ai/api/v1"
        )
        is True
    )
    assert (
        build_models_url("https://openrouter.ai/api/v1", "openrouter")
        == "https://openrouter.ai/api/v1/models"
    )


@pytest.mark.parametrize(
    ("provider", "base_url", "models_url"),
    [
        (
            "moonshot",
            "https://api.moonshot.ai/v1",
            "https://api.moonshot.ai/v1/models",
        ),
        (
            "zai",
            "https://api.z.ai/api/paas/v4",
            "https://api.z.ai/api/paas/v4/models",
        ),
    ],
)
def test_kimi_zai_hosted_paths_map_to_models(provider, base_url, models_url):
    assert supports_openai_compatible_model_discovery(provider, base_url) is True
    assert build_models_url(base_url, provider) == models_url


def test_anthropic_uses_x_api_key_headers():
    from tldw_chatbook.LLM_Provider_Catalog.openai_compatible_model_discovery import (
        build_discovery_auth_headers,
    )

    headers = build_discovery_auth_headers("anthropic", "sk-ant-test")
    assert headers == {"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"}
    assert build_discovery_auth_headers("openai", "sk-test") == {
        "Authorization": "Bearer sk-test"
    }
    assert build_discovery_auth_headers("anthropic", None) == {}


@pytest.mark.asyncio
async def test_anthropic_paginates_with_after_id():
    requests: list[dict] = []
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(dict(request.url.params))
        seen_headers.update({k.lower(): v for k, v in request.headers.items()})
        page = len(requests)
        payload = (
            {
                "data": [{"id": f"claude-{page}"}],
                "has_more": True,
                "last_id": f"claude-{page}",
            }
            if page == 1
            else {
                "data": [{"id": "claude-2"}],
                "has_more": False,
                "last_id": "claude-2",
            }
        )
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await discover_openai_compatible_models(
            provider="anthropic",
            provider_list_key="Anthropic",
            endpoint="https://api.anthropic.com/v1",
            api_key="sk-ant-test",
            client=client,
        )
    assert result.status == "success"
    assert [m.model_id for m in result.models] == ["claude-1", "claude-2"]
    assert requests[0] == {"limit": "100"}
    assert requests[1] == {"limit": "100", "after_id": "claude-1"}
    # Anthropic auth headers, not Bearer:
    assert seen_headers["x-api-key"] == "sk-ant-test"
    assert seen_headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in seen_headers


@pytest.mark.asyncio
async def test_openai_does_not_paginate():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "limit" not in dict(request.url.params)
        return httpx.Response(200, json={"data": [{"id": "gpt-x"}]})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint="https://api.openai.com/v1",
            api_key="sk-test",
            client=client,
        )
    assert result.status == "success"
    assert calls == 1


@pytest.mark.asyncio
async def test_discovery_maps_401_to_missing_credentials():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(401))
    ) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint="https://api.openai.com/v1",
            api_key="sk-bad",
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "missing_credentials"


@pytest.mark.asyncio
async def test_discovery_maps_404_to_unsupported_model_listing():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(404))
    ) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint="https://api.openai.com/v1",
            api_key="sk-test",
            client=client,
        )

    assert result.status == "unsupported"
    assert result.error is not None
    assert result.error.kind == "unsupported_endpoint"


@pytest.mark.asyncio
async def test_discovery_maps_500_to_request_failed():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    ) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint="https://api.openai.com/v1",
            api_key="sk-test",
            client=client,
        )

    assert result.status == "error"
    assert result.error is not None
    assert result.error.kind == "request_failed"


class _ObservedStream(httpx.AsyncByteStream):
    def __init__(self, chunks, *, gate: asyncio.Event | None = None):
        self.chunks = chunks
        self.gate = gate
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if self.gate is not None:
                await self.gate.wait()
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_discovery_streams_and_rejects_oversized_body_before_json_decode():
    maximum = openai_compatible_model_discovery.MODEL_DISCOVERY_RESPONSE_MAX_BYTES
    stream = _ObservedStream((b'{"data":', b'"' + b"x" * maximum + b'"}'))

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        )
    ) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.models == ()
    assert result.error is not None
    assert result.error.kind == "invalid_response"
    assert "large" in result.error.message.casefold()
    assert stream.closed is True


@pytest.mark.parametrize("content_encoding", ("gzip", "deflate", "br"))
@pytest.mark.asyncio
async def test_discovery_rejects_encoded_body_at_raw_network_boundary(
    content_encoding: str,
):
    stream = _ObservedStream((b"compressed-expansion-bomb",))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(
            200,
            headers={"content-encoding": content_encoding},
            stream=stream,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.models == ()
    assert result.error is not None
    assert result.error.kind == "invalid_response"
    assert "compressed" in result.error.message.casefold()
    assert stream.closed is True


@pytest.mark.asyncio
async def test_discovery_cancellation_closes_streamed_response():
    gate = asyncio.Event()
    stream = _ObservedStream((b'{"data": []}',), gate=gate)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=stream)
        )
    ) as client:
        task = asyncio.create_task(
            discover_openai_compatible_models(
                provider="Custom",
                provider_list_key="Custom",
                endpoint="https://api.example.test/v1",
                api_key=None,
                client=client,
            )
        )
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert stream.closed is True


@pytest.mark.asyncio
async def test_discovery_rejects_model_count_over_bound_without_partial_cache_data():
    maximum = openai_compatible_model_discovery.DISCOVERED_MODEL_MAX_COUNT
    payload = {"data": [{"id": f"model-{index}"} for index in range(maximum + 1)]}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=json.dumps(payload))
        )
    ) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "error"
    assert result.models == ()
    assert result.error is not None
    assert result.error.kind == "invalid_response"


@pytest.mark.parametrize(
    "model_id",
    [
        "x" * 121,
        "unsafe\nmodel",
        "unsafe\x00model",
    ],
)
def test_normalize_models_rejects_unsafe_or_oversized_model_ids(model_id):
    with pytest.raises(ValueError, match="model id"):
        normalize_models_response(
            {"data": [{"id": model_id}]},
            provider="Custom",
            provider_list_key="Custom",
            endpoint_fingerprint="https://api.example.test/v1",
            now_iso="2026-08-12T00:00:00Z",
        )


@pytest.mark.parametrize(
    "metadata",
    [
        {
            "nested": {
                "nested": {
                    "nested": {
                        "nested": {
                            "nested": {
                                "nested": {"nested": {"nested": {"nested": "too-deep"}}}
                            }
                        }
                    }
                }
            }
        },
        {"many": list(range(300))},
        {"large": ["x" * 5000]},
        {"not_finite": float("nan")},
        {"pricing": {f"tier_{n}": {"input": n, "output": n} for n in range(90)}},
        {"blob": ["x" * 4000 for _ in range(5)]},  # 20 KB serialized, over 16 KiB
        {"k" * 129: 1},  # key over MODEL_METADATA_MAX_KEY_CHARS
    ],
)
def test_normalize_models_keeps_a_model_but_none_of_its_unbounded_metadata(metadata):
    """TASK-34363: one model's oversized details used to reject the whole list.

    Only the field that breaks a bound is dropped; the model's other details stay.

    Args:
        metadata: Model details that exceed one of the metadata bounds.
    """
    models = normalize_models_response(
        {"data": [{"id": "safe-model", "owned_by": "kept", "metadata": metadata},
                  {"id": "plain", "owned_by": "x"}]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    assert [model.model_id for model in models] == ["safe-model", "plain"]
    assert dict(models[0].metadata_raw_safe) == {"id": "safe-model", "owned_by": "kept"}
    assert models[1].metadata_raw_safe["owned_by"] == "x"


def test_a_model_with_a_huge_number_of_fields_is_handled_without_quadratic_work():
    """Qodo #3019: 100k tiny top-level fields must not stall discovery."""
    model = {"id": "wide", **{f"k{n}": n for n in range(100_000)}}
    started = time.monotonic()
    models = normalize_models_response(
        {"data": [model, {"id": "plain", "owned_by": "x"}]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    assert time.monotonic() - started < 2.0
    assert [found.model_id for found in models] == ["wide", "plain"]
    assert dict(models[0].metadata_raw_safe) == {}


def test_many_small_fields_under_the_field_cap_drop_largest_first():
    """200 fields that fit one by one but not together: the biggest go, in one sorted pass."""
    model = {"id": "many", **{f"k{n}": list(range(n % 7)) for n in range(200)}}
    (found,) = normalize_models_response(
        {"data": [model]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    kept = dict(found.metadata_raw_safe)
    assert kept["id"] == "many" and 0 < len(kept) < len(model)
    # Every dropped field is at least as large as every kept list field.
    dropped_sizes = [len(value) for name, value in model.items() if name not in kept]
    kept_sizes = [len(value) for name, value in kept.items() if name != "id"]
    assert min(dropped_sizes) >= max(kept_sizes)


def test_fields_that_only_overflow_together_lose_the_largest_and_keep_the_vision_hint():
    """Vercel's shape: each field fits alone, tiered pricing pushes the total over 256 items."""
    model = {
        "id": "openai/gpt-5.6-sol",
        "modalities": {"input": ["text", "image"], "output": ["text"]},
        "extras": list(range(60)),
        "pricing": {f"tier_{n}": {"input": n, "output": n} for n in range(68)},
    }
    (discovered,) = normalize_models_response(
        {"data": [model]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    assert set(discovered.metadata_raw_safe) == {"id", "modalities", "extras"}
    assert tuple(discovered.metadata_raw_safe["modalities"]["input"]) == (
        "text",
        "image",
    )
    # Kept AND read: the hint still marks the model as vision-capable (TASK-34402).
    assert (
        resolve_discovered_model_capability_status(
            "Custom", discovered.model_id, discovered.metadata_raw_safe
        )
        == "inferred"
    )


def test_shrinking_a_listing_drops_the_capability_hint_last():
    """TASK-34402: the hint can be one of the largest fields and must outlive the rest.

    200 two-item lists and a ``capabilities`` block overflow the item bound
    together. Largest-first eviction used to take the block before any list.
    """
    model = {
        "id": "vendor/many-small-fields",
        "capabilities": {
            "completion_chat": True,
            "function_calling": True,
            "fine_tuning": False,
            "vision": True,
        },
        **{f"field_{n:03d}": [n, n] for n in range(200)},
    }
    (discovered,) = normalize_models_response(
        {"data": [model]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    kept = discovered.metadata_raw_safe
    assert "capabilities" in kept and 1 < len(kept) < len(model)
    assert (
        resolve_discovered_model_capability_status(
            "Custom", discovered.model_id, kept
        )
        == "inferred"
    )


def test_hint_fields_that_overflow_by_themselves_lose_the_largest_first():
    """Two hint fields that each fit, but not together: the bound still holds."""
    model = {
        "id": "vendor/two-large-hints",
        "architecture": {f"detail_{n:03d}": n for n in range(200)},
        "capabilities": {
            "vision": True,
            **{f"flag_{n:03d}": False for n in range(100)},
        },
    }
    (discovered,) = normalize_models_response(
        {"data": [model]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    kept = discovered.metadata_raw_safe
    assert "capabilities" in kept and "architecture" not in kept
    assert (
        resolve_discovered_model_capability_status(
            "Custom", discovered.model_id, kept
        )
        == "inferred"
    )


def _linear_reference(model: dict) -> dict:
    """The eviction as it was first written: re-measure after every dropped field."""
    discovery = openai_compatible_model_discovery
    try:
        return discovery._safe_model_metadata(model)
    except ValueError:
        pass
    if len(model) > discovery.MODEL_METADATA_MAX_ITEMS:
        return {}
    kept = {}
    for key, value in model.items():
        try:
            discovery._safe_model_metadata({key: value})
        except ValueError:
            continue
        kept[key] = value
    order = sorted(
        kept,
        key=lambda name: (
            name not in discovery.CAPABILITY_HINT_KEYS,
            len(json.dumps(kept[name])),
        ),
        reverse=True,
    )
    for name in order:
        try:
            return discovery._safe_model_metadata(kept)
        except ValueError:
            del kept[name]
    return {}


def test_bisected_eviction_keeps_exactly_what_dropping_one_field_at_a_time_kept():
    """The bisection is a faster way to the same answer, never a different one."""
    rng = random.Random(34402)
    hint_names = sorted(openai_compatible_model_discovery.CAPABILITY_HINT_KEYS)

    def value(depth: int = 0):
        kind = rng.randrange(7 if depth < 2 else 4)
        if kind == 0:
            return rng.randrange(10**6)
        if kind == 1:
            return "x" * rng.choice([1, 8, 80, 900, 5000])
        if kind == 2:
            return rng.choice([True, False, None, 1.5, float("nan")])
        if kind == 3:
            return [rng.randrange(9) for _ in range(rng.choice([1, 3, 40, 130, 300]))]
        if kind == 4:
            return [value(depth + 1) for _ in range(rng.randrange(6))]
        return {
            f"k{n}": value(depth + 1) for n in range(rng.choice([1, 2, 6, 30, 120]))
        }

    discovery = openai_compatible_model_discovery

    def fits_alone(name: str, field) -> bool:
        """Whether the field survives on its own (an over-long string scrubs to nothing)."""
        try:
            return bool(discovery._safe_model_metadata({name: field}))
        except ValueError:
            return False

    records = []
    for _ in range(90):
        names = [f"field_{n:03d}" for n in range(rng.choice([2, 9, 20, 40, 70]))]
        names += rng.sample(hint_names, rng.randrange(len(hint_names) + 1))
        rng.shuffle(names)
        records.append({name: value() for name in names})
    # Few items, many bytes: these can only overflow the serialized-size bound.
    byte_heavy = [
        {f"text_{n:02d}": "x" * 900 for n in range(30)},
        {"capabilities": {"vision": True}, **{f"t{n}": "y" * 2000 for n in range(12)}},
        {f"text_{n:02d}": "z" * rng.choice([600, 900, 1500]) for n in range(40)},
    ]

    differing = together = 0
    for model in records + byte_heavy:
        expected = _linear_reference(model)
        got = discovery._bounded_model_metadata(model)
        differing += got != expected or list(got) != list(expected)
        alone = sum(fits_alone(name, field) for name, field in model.items())
        # Lost a field that was fine on its own: the together stage, the bisect.
        together += len(expected) < alone

    assert differing == 0
    assert together > 20, "the generator stopped producing records the bisect has to trim"
    for model in byte_heavy:
        kept = discovery._bounded_model_metadata(model)
        assert 0 < len(kept) < len(model), "a byte-heavy record was not trimmed by size"


def test_trimming_a_record_of_many_small_fields_takes_a_handful_of_measurements(
    monkeypatch,
):
    """255 two-item lists overflow together; they used to cost 255 full re-measurements."""
    model = {f"field_{n:03d}": [n, n] for n in range(255)}
    real = openai_compatible_model_discovery._safe_model_metadata
    whole_record: list[int] = []

    def counting(payload):
        if len(payload) > 1:
            whole_record.append(len(payload))
        return real(payload)

    monkeypatch.setattr(
        openai_compatible_model_discovery, "_safe_model_metadata", counting
    )

    kept = openai_compatible_model_discovery._bounded_model_metadata(model)

    assert 0 < len(kept) < len(model)
    assert len(whole_record) <= 12, whole_record


@pytest.mark.asyncio
async def test_a_listing_is_normalised_off_the_event_loop(monkeypatch):
    """Bounding a large listing is CPU work; on the loop it froze the UI (TASK-34402)."""
    loop_thread = threading.get_ident()
    real = openai_compatible_model_discovery.normalize_models_response
    ran_on: list[int] = []

    def recording(*args, **kwargs):
        ran_on.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(
        openai_compatible_model_discovery, "normalize_models_response", recording
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "runtime-a"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="Custom",
            provider_list_key="Custom",
            endpoint="https://api.example.test/v1/chat/completions",
            api_key="test-key",
            client=client,
        )

    assert result.status == "success"
    assert ran_on and loop_thread not in ran_on


def test_normalize_models_drops_an_oversized_field_but_keeps_the_model():
    """TASK-34361: Together's 16 KB chat templates rejected the whole listing."""
    models = normalize_models_response(
        {"data": [{"id": "templated", "context_length": 8192,
                   "config": {"chat_template": "x" * 16_317, "stop": ["</s>"]}}]},
        provider="Custom",
        provider_list_key="Custom",
        endpoint_fingerprint="https://api.example.test/v1",
        now_iso="2026-08-12T00:00:00Z",
    )

    assert [model.model_id for model in models] == ["templated"]
    assert dict(models[0].metadata_raw_safe["config"]) == {"stop": ("</s>",)}
    assert models[0].metadata_raw_safe["context_length"] == 8192


@pytest.mark.asyncio
async def test_discovery_handles_a_real_openai_sized_catalog():
    """A production-sized OpenAI catalog must discover, not fail closed.

    Live incident: DISCOVERED_MODEL_MAX_COUNT aliased MODEL_IDS_MAX_COUNT
    (100), but api.openai.com returns 128 models for an ordinary account,
    so first-run discovery with a *valid* key returned
    "The models endpoint returned too many models" and listed nothing.
    Every mocked catalog in this file is far under the bound, so nothing
    caught it. This pins the bound above the real-world shape it must
    accommodate; the over-bound rejection itself is still asserted by
    test_discovery_rejects_model_count_over_bound_without_partial_cache_data.
    """
    observed_openai_catalog_size = 128
    assert (
        openai_compatible_model_discovery.DISCOVERED_MODEL_MAX_COUNT
        > observed_openai_catalog_size
    ), "the discovery bound must stay above real provider catalogs"

    payload = {
        "data": [
            {"id": f"model-{index}"} for index in range(observed_openai_catalog_size)
        ]
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=json.dumps(payload))
        )
    ) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="openai",
            endpoint="https://api.openai.com/v1",
            api_key=None,
            client=client,
        )

    assert result.status == "success"
    assert result.error is None
    assert len(result.models) == observed_openai_catalog_size


def _refused(request: httpx.Request) -> httpx.Response:
    import errno

    raise httpx.ConnectError("secret refused URL") from OSError(
        errno.ECONNREFUSED, "Connection refused"
    )


def _timed_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("secret slow URL", request=request)


def _unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("secret dns URL", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "status", "kind", "category"),
    [
        (lambda request: httpx.Response(401), "error", "missing_credentials", "unauthorized"),
        (lambda request: httpx.Response(403), "error", "missing_credentials", "forbidden"),
        (lambda request: httpx.Response(404), "unsupported", "unsupported_endpoint", "http_status"),
        (lambda request: httpx.Response(503), "error", "request_failed", "http_status"),
        (_timed_out, "error", "request_failed", "timeout"),
        (_refused, "error", "request_failed", "connection_refused"),
        (_unreachable, "error", "request_failed", "connection_error"),
    ],
    ids=["401", "403", "404", "503", "timeout", "refused", "connect-error"],
)
async def test_discovery_error_names_its_bounded_failure_category(
    handler, status, kind, category
):
    """TASK-33005.4 (AC#3/#4): Settings 't' reports a timeout, a refused
    connection and a rejected key each in its own words, so the discovery
    error carries the probe's bounded category beside its kind."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await discover_openai_compatible_models(
            provider="openai",
            provider_list_key="OpenAI",
            endpoint="https://api.example.test/v1",
            api_key="sk-secret-test-key",
            client=client,
        )

    assert (result.status, result.error.kind, result.error.category) == (
        status,
        kind,
        category,
    )
    assert "secret" not in repr(result)


@pytest.mark.asyncio
async def test_discovery_refused_before_any_request_has_no_failure_category():
    """A shape the client will not request reports no transport category: a
    caller can tell "nothing was sent" from "the server said 404"."""
    result = await discover_openai_compatible_models(
        provider="anthropic",
        provider_list_key="Anthropic",
        endpoint="https://api.anthropic.com",
        api_key="sk-secret-test-key",
    )

    assert result.status == "unsupported"
    assert result.error.category is None
