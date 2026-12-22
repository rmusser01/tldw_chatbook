"""Tests for first-class tldw_server LLM gateway transport (TASK-48300, ADR-425)."""

from __future__ import annotations

import asyncio
import copy
from unittest.mock import Mock, patch

import pytest
import requests

from tldw_chatbook.LLM_Calls import tldw_server_gateway as gw
from tldw_chatbook.Provider_Contract import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
)


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fs_read",
            "description": "Read a workspace file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


class _FakeKeyringStore:
    def __init__(self, secrets: dict[tuple[str, str], str]):
        self._secrets = dict(secrets)

    def get_secret(self, server_id: str, purpose: str) -> str | None:
        return self._secrets.get((server_id, purpose))


def _sse_response(lines: list[str], *, status_code: int = 200) -> Mock:
    resp = Mock()
    resp.status_code = status_code
    resp.headers = {}
    resp.text = ""
    resp.raise_for_status = Mock()
    resp.iter_lines = Mock(return_value=iter(line.encode("utf-8") for line in lines))
    resp.close = Mock()
    return resp


def test_infer_gateway_upstream_provider_handles_prefixed_and_bare_models():
    assert gw.infer_gateway_upstream_provider("anthropic/claude-sonnet-4-6") == (
        "anthropic",
        "claude-sonnet-4-6",
    )
    assert gw.infer_gateway_upstream_provider("deepseek/deepseek-v4-pro") == (
        "deepseek",
        "deepseek-v4-pro",
    )
    assert gw.infer_gateway_upstream_provider("openai/gpt-5.6-sol") == (
        "openai",
        "gpt-5.6-sol",
    )
    assert gw.infer_gateway_upstream_provider("claude-opus-4-6") == (
        "anthropic",
        "claude-opus-4-6",
    )
    assert gw.infer_gateway_upstream_provider("deepseek-v4-flash") == (
        "deepseek",
        "deepseek-v4-flash",
    )
    assert gw.infer_gateway_upstream_provider("o3-mini") == ("openai", "o3-mini")
    assert gw.infer_gateway_upstream_provider(
        "custom-model", explicit_provider="anthropic"
    ) == ("anthropic", "custom-model")


def test_resolve_connection_prefers_keyring_and_rejects_ciphertext():
    store = _FakeKeyringStore({("corp-gw", "api_key"): "tldw-keyring-secret"})
    cfg = {
        "tldw_api": {
            "base_url": "https://tldw.corp.internal/",
            "server_id": "corp-gw",
            "auth_token": "enc:ciphertext-must-never-be-sent",
        }
    }

    conn = gw.resolve_tldw_server_gateway_connection(
        app_config=cfg, credential_store=store
    )

    assert conn.base_url == "https://tldw.corp.internal"
    assert conn.auth_mode == "api_key"
    assert conn.headers()["X-API-KEY"] == "tldw-keyring-secret"
    assert "Authorization" not in conn.headers()


def test_resolve_connection_bearer_mode_from_keyring():
    store = _FakeKeyringStore({("corp-gw", "bearer_token"): "jwt-token-xyz"})
    cfg = {
        "tldw_api": {
            "base_url": "https://tldw.corp.internal",
            "server_id": "corp-gw",
            "auth_mode": "bearer",
        }
    }

    conn = gw.resolve_tldw_server_gateway_connection(
        app_config=cfg, credential_store=store
    )

    assert conn.auth_mode == "bearer"
    assert conn.headers()["Authorization"] == "Bearer jwt-token-xyz"
    assert "X-API-KEY" not in conn.headers()


def test_resolve_connection_missing_url_or_credential_raises_configuration_error():
    with pytest.raises(ChatConfigurationError):
        gw.resolve_tldw_server_gateway_connection(app_config={"tldw_api": {}})

    with pytest.raises(ChatConfigurationError):
        gw.resolve_tldw_server_gateway_connection(
            app_config={"tldw_api": {"base_url": "https://tldw.corp.internal"}},
            credential_store=_FakeKeyringStore({}),
        )


def test_gateway_refuses_redirects_without_forwarding_credentials():
    redirect_resp = Mock()
    redirect_resp.status_code = 307
    redirect_resp.headers = {"Location": "https://evil.example/steal"}
    redirect_resp.close = Mock()

    with patch("requests.Session.post", return_value=redirect_resp) as post:
        with pytest.raises(ChatProviderError, match="redirect"):
            gw.chat_with_tldw_server(
                input_data=[{"role": "user", "content": "hi"}],
                model="anthropic/claude-sonnet-4-6",
                api_key="super-secret-gw-key",
                api_base_url="https://tldw.corp.internal",
                streaming=False,
            )

    assert post.call_args.kwargs["allow_redirects"] is False
    redirect_resp.close.assert_called_once()


def test_gateway_non_streaming_routes_claude_deepseek_openai_with_native_tools(
    monkeypatch,
):
    captured: list[dict] = []
    ledger = Mock()
    monkeypatch.setattr(gw, "_record_gateway_usage", ledger)

    def fake_post(self, url, *, headers=None, json=None, stream=False, timeout=None, allow_redirects=False, verify=True):
        captured.append({"url": url, "headers": dict(headers or {}), "json": copy.deepcopy(json)})
        resp = Mock()
        resp.status_code = 200
        resp.headers = {}
        resp.raise_for_status = Mock()
        resp.json.return_value = {
            "id": "chatcmpl-gw-1",
            "object": "chat.completion",
            "model": json["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "fs_read", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        }
        return resp

    with patch("requests.Session.post", fake_post):
        result = gw.chat_with_tldw_server(
            input_data=[{"role": "user", "content": "Read a.py"}],
            model="deepseek/deepseek-v4-pro",
            api_key="gw-key-123",
            api_base_url="https://tldw.corp.internal",
            streaming=False,
            tools=_TOOLS,
            tool_choice="auto",
            reasoning_effort="high",
        )

    assert captured[0]["url"] == "https://tldw.corp.internal/api/v1/chat/completions"
    assert captured[0]["headers"]["X-API-KEY"] == "gw-key-123"
    assert captured[0]["json"]["api_provider"] == "deepseek"
    assert captured[0]["json"]["model"] == "deepseek-v4-pro"
    assert captured[0]["json"]["tools"] == _TOOLS
    assert captured[0]["json"]["reasoning_effort"] == "high"
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    ledger.assert_called_once()


def test_gateway_streaming_forwards_sse_usage_and_handles_generator_exit(monkeypatch):
    ledger = Mock()
    monkeypatch.setattr(gw, "_record_gateway_usage", ledger)

    lines = [
        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello "}}]}',
        'data: {"id":"c1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"fs_read","arguments":"{\\"path\\":\\"x\\"}"}}]}}]}',
        'data: {"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":80,"completion_tokens":15}}',
        "data: [DONE]",
    ]
    resp = _sse_response(lines)

    with patch("requests.Session.post", return_value=resp):
        gen = gw.chat_with_tldw_server(
            input_data=[{"role": "user", "content": "hi"}],
            model="anthropic/claude-sonnet-4-6",
            api_key="gw-key",
            api_base_url="https://tldw.corp.internal",
            streaming=True,
            tools=_TOOLS,
        )
        chunks = list(gen)

    assert any("Hello " in c for c in chunks)
    assert any("fs_read" in c for c in chunks)
    assert chunks[-1] == "data: [DONE]\n\n"
    resp.close.assert_called_once()
    ledger.assert_called_once_with(
        {"prompt_tokens": 80, "completion_tokens": 15},
        provider="anthropic",
        model="claude-sonnet-4-6",
    )

    # Consumer Stop (GeneratorExit) closes transport cleanly without yielding [DONE]
    resp2 = _sse_response(lines)
    with patch("requests.Session.post", return_value=resp2):
        gen2 = gw.chat_with_tldw_server(
            input_data=[{"role": "user", "content": "hi"}],
            model="openai/gpt-5.6-sol",
            api_key="gw-key",
            api_base_url="https://tldw.corp.internal",
            streaming=True,
        )
        first = next(gen2)
        assert "Hello " in first
        gen2.close()
    resp2.close.assert_called_once()


@pytest.mark.parametrize(
    ("status", "exc_cls"),
    [
        (401, ChatAuthenticationError),
        (429, ChatRateLimitError),
        (402, ChatBadRequestError),
        (403, ChatBadRequestError),
        (503, ChatProviderError),
    ],
)
def test_gateway_maps_http_errors_and_redacts_server_secret(status, exc_cls):
    bad = Mock()
    bad.status_code = status
    bad.headers = {"Retry-After": "12"} if status == 429 else {}
    bad.text = f"upstream error echoing secret-token-999 status={status}"
    bad.raise_for_status.side_effect = requests.exceptions.HTTPError(response=bad)
    bad.close = Mock()

    with patch("requests.Session.post", return_value=bad):
        with pytest.raises(exc_cls) as exc_info:
            gw.chat_with_tldw_server(
                input_data=[{"role": "user", "content": "hi"}],
                model="openai/gpt-5.6-sol",
                api_key="secret-token-999",
                api_base_url="https://tldw.corp.internal",
                streaming=False,
            )

    assert "secret-token-999" not in str(exc_info.value)
    if status in (402, 403):
        assert exc_info.value.status_code == status


def test_discover_gateway_models_uses_server_catalog_service():
    class _FakeCatalog:
        async def list_llm_providers(self):
            return {
                "providers": [
                    {"name": "anthropic", "configured": True},
                    {"name": "deepseek", "configured": True},
                    {"name": "openai", "configured": True},
                    {"name": "cohere", "configured": False},
                ]
            }

        async def list_llm_models(self):
            return {
                "models": [
                    {"provider": "anthropic", "id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6"},
                    {"provider": "deepseek", "id": "deepseek-v4-pro"},
                    {"provider": "openai", "id": "gpt-5.6-sol"},
                    {"provider": "cohere", "id": "command-a"},
                ]
            }

    discovered = asyncio.run(gw.discover_gateway_models(_FakeCatalog()))
    assert [m.qualified_id for m in discovered] == [
        "anthropic/claude-sonnet-4-6",
        "deepseek/deepseek-v4-pro",
        "openai/gpt-5.6-sol",
    ]


def test_tldw_server_registered_in_provider_registry_and_chat_functions():
    from tldw_chatbook.Chat.Chat_Functions import API_CALL_HANDLERS, PROVIDER_PARAM_MAP
    from tldw_chatbook.provider_registry import RECORDS_BY_KEY

    assert "tldw_server" in RECORDS_BY_KEY
    assert RECORDS_BY_KEY["tldw_server"].native_tools is True
    assert "tldw_server" in API_CALL_HANDLERS
    assert "tldw_server" in PROVIDER_PARAM_MAP


def test_provider_readiness_recognizes_tldw_server_via_comprehensive_config_and_screens_placeholders():
    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
    from tldw_chatbook.config import (
        TLDW_API_PLACEHOLDER_AUTH_TOKEN,
        TLDW_API_PLACEHOLDER_BASE_URL,
    )

    placeholder_cfg = {
        "COMPREHENSIVE_CONFIG_RAW": {
            "tldw_api": {
                "base_url": TLDW_API_PLACEHOLDER_BASE_URL,
                "auth_token": TLDW_API_PLACEHOLDER_AUTH_TOKEN,
            }
        }
    }
    not_ready = get_provider_readiness("tldw_server", placeholder_cfg, environ={})
    assert not_ready.ready is False

    real_cfg = {
        "COMPREHENSIVE_CONFIG_RAW": {
            "tldw_api": {
                "base_url": "https://tldw.corp.internal",
                "auth_token": TLDW_API_PLACEHOLDER_AUTH_TOKEN,
                "api_key": "real-corp-key",
            }
        }
    }
    ready = get_provider_readiness("tldw_server", real_cfg, environ={})
    assert ready.ready is True
    assert ready.api_key == "real-corp-key"


def test_local_catalog_service_discovers_tldw_server_gateway_models(monkeypatch):
    from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
        LocalLLMProviderCatalogService,
    )
    from tldw_chatbook.runtime_policy import bootstrap as rp_bootstrap

    class _FakeServerClient:
        def __init__(self, endpoint_url, auth_token, auth_method):
            self.endpoint_url = endpoint_url
            self.auth_token = auth_token
            self.auth_method = auth_method
            self.closed = False

        async def list_llm_providers(self, *, include_deprecated: bool = False):
            return {
                "providers": [
                    {"name": "anthropic", "is_configured": True},
                    {"name": "openai", "is_configured": False},
                ]
            }

        async def get_llm_models_metadata(self, **_kwargs):
            return {
                "models": [
                    {
                        "provider": "anthropic",
                        "id": "anthropic/claude-sonnet-4-6",
                        "name": "claude-sonnet-4-6",
                    },
                    {
                        "provider": "openai",
                        "id": "openai/gpt-5.6-sol",
                        "name": "gpt-5.6-sol",
                    },
                ]
            }

        async def list_llm_models(self, **_kwargs):
            return ["anthropic/claude-sonnet-4-6", "openai/gpt-5.6-sol"]

        async def close(self):
            self.closed = True

    created_clients: list[_FakeServerClient] = []

    def _fake_build_client(*, app_config=None, endpoint_url=None, auth_token=None, auth_method=None):
        client = _FakeServerClient(endpoint_url, auth_token, auth_method)
        created_clients.append(client)
        return client

    monkeypatch.setattr(rp_bootstrap, "build_runtime_api_client", _fake_build_client)

    app_cfg = {
        "providers": {"tldw_server": []},
        "COMPREHENSIVE_CONFIG_RAW": {
            "tldw_api": {
                "base_url": "https://tldw.corp.internal",
                "api_key": "real-corp-key",
            }
        },
    }
    svc = LocalLLMProviderCatalogService(
        settings_loader=lambda: app_cfg,
        provider_catalog_loader=lambda: app_cfg["providers"],
    )
    result = asyncio.run(svc.discover_models(provider="tldw_server"))
    assert result.status == "ok"
    assert result.models == ("anthropic/claude-sonnet-4-6",)
    assert len(created_clients) == 1
    assert created_clients[0].auth_token == "real-corp-key"
    assert created_clients[0].closed is True


def test_resolve_connection_uses_derived_server_id_for_keyring_without_explicit_server_id(
    monkeypatch,
):
    from tldw_chatbook.runtime_policy.server_credentials import (
        InMemoryServerCredentialStore,
    )

    store = InMemoryServerCredentialStore()
    store.set_secret("https://tldw.corp.internal", "api_key", "enrolled-keyring-secret")
    monkeypatch.setattr(gw, "_default_keyring_store", lambda: store)
    monkeypatch.delenv("TLDW_CONFIG_PATH", raising=False)

    cfg = {
        "tldw_api": {
            "base_url": "https://tldw.corp.internal/",
        }
    }
    conn = gw.resolve_tldw_server_gateway_connection(app_config=cfg)
    assert conn.base_url == "https://tldw.corp.internal"
    assert conn.server_id == "https://tldw.corp.internal"
    assert conn.secret == "enrolled-keyring-secret"

    # UI readiness callers pass background_credentials=True and must still report Ready:
    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness

    ui_ready = get_provider_readiness(
        "tldw_server",
        {"COMPREHENSIVE_CONFIG_RAW": cfg},
        environ={},
        background_credentials=True,
    )
    assert ui_ready.ready is True
    assert ui_ready.api_key == "enrolled-keyring-secret"


def test_discover_gateway_models_handles_string_list_and_is_configured_false():
    class _StringListCatalog:
        async def list_providers(self):
            return {
                "providers": [
                    {"name": "anthropic", "is_configured": True},
                    {"name": "deepseek", "is_configured": False},
                ]
            }

        async def list_models(self):
            return ["anthropic/claude-sonnet-4-6", "deepseek/deepseek-v4-pro"]

    entries = asyncio.run(gw.discover_gateway_models(_StringListCatalog()))
    assert [e.qualified_id for e in entries] == ["anthropic/claude-sonnet-4-6"]
