"""First-class tldw_server LLM gateway transport for local Console agent loops (TASK-48300, ADR-425).

Routes Claude, DeepSeek, and ChatGPT inference through an enrolled ``tldw_server``
(``POST <base_url>/api/v1/chat/completions``) using keyring-backed server credentials
(``runtime_policy/server_credentials.py``) and ``ServerLLMProviderCatalogService``
discovery, while keeping all workspace tools, hooks, and approvals local.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import threading
import time
from typing import Any

from loguru import logger
import requests

from tldw_chatbook.LLM_Calls.anthropic_thinking import strip_anthropic_thinking_extras
from tldw_chatbook.LLM_Calls.provider_reason import rate_limit_reason
from tldw_chatbook.Utils.egress import create_owned_default_session
from tldw_chatbook.Provider_Contract import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
)
from tldw_chatbook.Utils.sensitive_llm_logging import (
    is_sensitive_llm_request,
    safe_llm_error_detail,
    safe_llm_request_payload_summary,
)
from tldw_chatbook.Utils.tls_trust import requests_verify
from tldw_chatbook.config import resolve_tldw_api_config, without_ciphertext

_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_KNOWN_UPSTREAM_PROVIDERS = frozenset(
    {"anthropic", "deepseek", "openai", "google", "mistral", "openrouter", "groq"}
)
_DEFAULT_ALLOWED_GATEWAY_PROVIDERS = frozenset({"anthropic", "deepseek", "openai"})


@dataclass(frozen=True, slots=True)
class TldwServerGatewayConnection:
    """Resolved enrolled ``tldw_server`` origin and credential for one request."""

    base_url: str
    auth_mode: str
    secret: str = ""
    server_id: str | None = None

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(base_url={self.base_url!r}, "
            f"auth_mode={self.auth_mode!r}, secret='<redacted>')"
        )

    def headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.auth_mode in {"bearer", "custom_token"}:
            hdrs["Authorization"] = f"Bearer {self.secret}"
        else:
            hdrs["X-API-KEY"] = self.secret
        return hdrs


@dataclass(frozen=True, slots=True)
class GatewayModelEntry:
    """One model discovered from ``tldw_server`` for local agent routing."""

    provider: str
    model_id: str
    display_name: str

    @property
    def qualified_id(self) -> str:
        return f"{self.provider}/{self.model_id}"


def infer_gateway_upstream_provider(
    model: str | None,
    *,
    explicit_provider: str | None = None,
) -> tuple[str | None, str]:
    """Resolve ``(upstream_provider, upstream_model)`` for ``tldw_server`` routing."""
    raw_model = str(model or "").strip()
    if explicit_provider and str(explicit_provider).strip():
        norm_exp = str(explicit_provider).strip().lower()
        if "/" in raw_model:
            prefix, rest = raw_model.split("/", 1)
            if prefix.strip().lower() == norm_exp and rest.strip():
                return norm_exp, rest.strip()
        return norm_exp, raw_model
    if "/" in raw_model:
        prefix, rest = raw_model.split("/", 1)
        norm_prefix = prefix.strip().lower()
        if norm_prefix in _KNOWN_UPSTREAM_PROVIDERS and rest.strip():
            return norm_prefix, rest.strip()
    lowered = raw_model.lower()
    if lowered.startswith("claude"):
        return "anthropic", raw_model
    if lowered.startswith("deepseek"):
        return "deepseek", raw_model
    if (
        lowered.startswith("gpt-")
        or lowered.startswith("chatgpt-")
        or lowered.startswith(("o1", "o3", "o4"))
    ):
        return "openai", raw_model
    return None, raw_model


_DEFAULT_KEYRING_STORE_LOCK = threading.Lock()
_DEFAULT_KEYRING_STORE: Any | None = None


def _default_keyring_store() -> Any | None:
    global _DEFAULT_KEYRING_STORE
    if _DEFAULT_KEYRING_STORE is not None:
        return _DEFAULT_KEYRING_STORE
    with _DEFAULT_KEYRING_STORE_LOCK:
        if _DEFAULT_KEYRING_STORE is not None:
            return _DEFAULT_KEYRING_STORE
        try:
            from tldw_chatbook.runtime_policy.server_credentials import (
                build_default_server_credential_store,
            )

            _DEFAULT_KEYRING_STORE = build_default_server_credential_store()
            return _DEFAULT_KEYRING_STORE
        except Exception:
            return None


def _read_keyring_secret(
    store: Any,
    server_id: str,
    purpose: str,
    *,
    profile_id: str | None = None,
) -> str | None:
    if store is None or not server_id:
        return None
    val: Any = None
    get_scoped = getattr(store, "get_scoped_secret", None)
    if callable(get_scoped):
        try:
            from tldw_chatbook.runtime_policy.server_credentials import (
                ServerCredentialScope,
            )

            scope = ServerCredentialScope(
                server_profile_id=profile_id or server_id,
                normalized_origin=server_id,
                credential_type=purpose,
            )
            val = get_scoped(scope)
        except Exception:
            val = None
    if val is None:
        try:
            val = store.get_secret(server_id, purpose)
        except Exception:
            return None
    cleaned = without_ciphertext(val)
    if isinstance(cleaned, str) and cleaned.strip():
        return cleaned.strip()
    return None


def _resolve_active_server_binding(
    app_config: Mapping[str, Any] | None,
    normalized_base: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve ``(active_server_id, credential_profile_id)`` via runtime_policy."""
    active_server_id: str | None = None
    profile_id: str | None = None
    try:
        from tldw_chatbook.runtime_policy.bootstrap import (
            _normalize_server_identity,
            derive_configured_server_binding,
        )

        if app_config is not None:
            binding = derive_configured_server_binding(app_config)
            active_server_id = binding.active_server_id
        if not active_server_id and normalized_base:
            active_server_id, _label = _normalize_server_identity(normalized_base)
    except Exception:
        active_server_id = normalized_base or None
    try:
        from tldw_chatbook.runtime_policy.server_context import (
            default_server_credential_profile_id,
        )

        profile_id = default_server_credential_profile_id()
    except Exception:
        profile_id = None
    return active_server_id, profile_id


def _screen_placeholder_base_url(raw_base: str) -> str:
    try:
        from tldw_chatbook.config import TLDW_API_PLACEHOLDER_BASE_URL

        if raw_base.rstrip("/") == str(TLDW_API_PLACEHOLDER_BASE_URL).rstrip("/"):
            return ""
    except Exception:
        pass
    return raw_base


def _screen_placeholder_auth_token(value: object) -> str | None:
    try:
        from tldw_chatbook.config import resolve_tldw_api_auth_token

        resolved = resolve_tldw_api_auth_token(value)
        if resolved is None:
            return None
        cleaned = without_ciphertext(resolved)
        return cleaned.strip() if isinstance(cleaned, str) and cleaned.strip() else None
    except Exception:
        cleaned = without_ciphertext(value)
        return cleaned.strip() if isinstance(cleaned, str) and cleaned.strip() else None


def resolve_tldw_server_gateway_connection(
    *,
    app_config: Mapping[str, Any] | None = None,
    api_key: str | None = None,
    api_base_url: str | None = None,
    auth_mode: str | None = None,
    credential_store: Any | None = None,
    server_id: str | None = None,
    allow_keyring: bool = True,
) -> TldwServerGatewayConnection:
    """Resolve ``tldw_server`` URL and keyring/config credentials fail-closed."""
    effective_app_config: Mapping[str, Any] | None = app_config
    if effective_app_config is not None:
        api_cfg: Mapping[str, Any] = resolve_tldw_api_config(effective_app_config)
        if not api_cfg:
            raw_section = effective_app_config.get("tldw_api")
            api_cfg = raw_section if isinstance(raw_section, Mapping) else {}
    else:
        try:
            from tldw_chatbook.config import get_runtime_config_snapshot

            effective_app_config = get_runtime_config_snapshot().values
            api_cfg = resolve_tldw_api_config(effective_app_config)
        except Exception:
            api_cfg = {}

    # Also allow explicit [api_settings.tldw_server] overrides when present.
    provider_settings: Mapping[str, Any] = {}
    if isinstance(effective_app_config, Mapping):
        raw_api_settings = effective_app_config.get("api_settings")
        if isinstance(raw_api_settings, Mapping):
            raw_srv = raw_api_settings.get("tldw_server")
            if isinstance(raw_srv, Mapping):
                provider_settings = raw_srv

    raw_base_candidate = str(
        api_base_url
        or api_cfg.get("base_url")
        or api_cfg.get("api_url")
        or api_cfg.get("url")
        or provider_settings.get("api_base_url")
        or provider_settings.get("base_url")
        or ""
    ).strip()
    raw_base = (
        raw_base_candidate
        if api_base_url
        else _screen_placeholder_base_url(raw_base_candidate)
    )
    if not raw_base:
        raise ChatConfigurationError(
            provider="tldw_server",
            message="tldw_server gateway base URL is not configured ([tldw_api].base_url).",
        )
    normalized_base = raw_base.rstrip("/")

    derived_server_id, profile_id = _resolve_active_server_binding(
        effective_app_config, normalized_base
    )
    resolved_server_id = str(
        server_id
        or api_cfg.get("server_id")
        or api_cfg.get("active_server_id")
        or derived_server_id
        or ""
    ).strip()
    mode = str(auth_mode or api_cfg.get("auth_mode") or "").strip().lower()

    explicit_secret = without_ciphertext(api_key)
    secret: str | None = (
        explicit_secret.strip()
        if isinstance(explicit_secret, str) and explicit_secret.strip()
        else None
    )

    store = credential_store
    if secret is None and resolved_server_id and (allow_keyring or store is not None):
        if store is None:
            store = _default_keyring_store()
        if mode in {"bearer", "custom_token"}:
            secret = _read_keyring_secret(
                store, resolved_server_id, "bearer_token", profile_id=profile_id
            ) or _read_keyring_secret(
                store, resolved_server_id, "access_token", profile_id=profile_id
            )
        else:
            secret = _read_keyring_secret(
                store, resolved_server_id, "api_key", profile_id=profile_id
            )
            if secret is None:
                bearer = _read_keyring_secret(
                    store, resolved_server_id, "bearer_token", profile_id=profile_id
                ) or _read_keyring_secret(
                    store, resolved_server_id, "access_token", profile_id=profile_id
                )
                if bearer:
                    secret = bearer
                    mode = "bearer"

    if secret is None:
        cfg_token = _screen_placeholder_auth_token(api_cfg.get("auth_token"))
        cfg_key = without_ciphertext(api_cfg.get("api_key")) or without_ciphertext(
            provider_settings.get("api_key")
        )
        cfg_bearer = without_ciphertext(api_cfg.get("bearer_token"))
        if mode in {"bearer", "custom_token"}:
            candidate = cfg_bearer or cfg_token
        else:
            candidate = cfg_token or cfg_key
            if not candidate and cfg_bearer:
                candidate = cfg_bearer
                mode = "bearer"
        if isinstance(candidate, str) and candidate.strip():
            secret = candidate.strip()

    if not secret:
        raise ChatConfigurationError(
            provider="tldw_server",
            message=(
                "tldw_server gateway credentials are not configured. "
                "Sign in to tldw_server or configure [tldw_api] credentials."
            ),
        )

    final_mode = mode if mode in {"api_key", "bearer", "custom_token"} else "api_key"
    return TldwServerGatewayConnection(
        base_url=normalized_base,
        auth_mode=final_mode,
        secret=secret,
        server_id=resolved_server_id or None,
    )


def _record_gateway_usage(usage: Mapping[str, Any], *, provider: str, model: str) -> None:
    try:
        from tldw_chatbook.Chat.usage_recorder import get_active_usage_recorder

        recorder = get_active_usage_recorder()
        if recorder is not None:
            recorder.record_provider_payload(
                dict(usage), provider=provider, model=model
            )
    except Exception:
        pass


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def _raise_gateway_http_error(
    response: Any, *, secret: str
) -> None:
    status = int(getattr(response, "status_code", 0) or 0)
    raw_body = str(getattr(response, "text", "") or "")
    detail = _redact_secret(safe_llm_error_detail(raw_body[:400]), secret)
    if status == 401:
        raise ChatAuthenticationError(
            provider="tldw_server",
            message=f"tldw_server gateway authentication failed (401): {detail}",
        )
    if status == 429:
        retry_after_raw = (getattr(response, "headers", None) or {}).get("Retry-After")
        retry_after: float | None = None
        if retry_after_raw is not None:
            try:
                retry_after = float(retry_after_raw)
            except (TypeError, ValueError):
                retry_after = None
        exc = ChatRateLimitError(
            provider="tldw_server",
            message=f"tldw_server gateway rate limited (429): {detail}",
            provider_reason=rate_limit_reason(raw_body, secrets=(secret,)),
        )
        if retry_after is not None:
            exc.retry_after = retry_after
        raise exc
    if 400 <= status < 500:
        raise ChatBadRequestError(
            provider="tldw_server",
            message=f"tldw_server gateway rejected request ({status}): {detail}",
            status_code=status,
        )
    raise ChatProviderError(
        provider="tldw_server",
        message=f"tldw_server gateway error ({status}): {detail}",
        status_code=status or 502,
    )


def chat_with_tldw_server(
    input_data: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
    system_message: str | None = None,
    temp: float | None = None,
    maxp: float | None = None,
    topp: float | None = None,
    streaming: bool | None = False,
    max_tokens: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    stop: str | list[str] | None = None,
    response_format: dict[str, Any] | None = None,
    user: str | None = None,
    reasoning_effort: str | None = None,
    thinking_effort: str | None = None,
    thinking_budget_tokens: int | None = None,
    api_base_url: str | None = None,
    api_provider: str | None = None,
    auth_mode: str | None = None,
    app_config: Mapping[str, Any] | None = None,
    credential_store: Any | None = None,
    request_timeout: float | None = None,
    **extra_kwargs: Any,
) -> dict[str, Any] | Any:
    """Send a local Console chat/agent request through ``tldw_server`` gateway."""
    del extra_kwargs
    conn = resolve_tldw_server_gateway_connection(
        app_config=app_config,
        api_key=api_key,
        api_base_url=api_base_url,
        auth_mode=auth_mode,
        credential_store=credential_store,
    )
    upstream_provider, upstream_model = infer_gateway_upstream_provider(
        model, explicit_provider=api_provider
    )
    if not upstream_model:
        raise ChatConfigurationError(
            provider="tldw_server",
            message="A model ID is required for tldw_server gateway requests.",
        )

    api_messages: list[dict[str, Any]] = []
    has_system = any(
        isinstance(m, Mapping) and m.get("role") == "system" for m in input_data
    )
    if system_message and not has_system:
        api_messages.append({"role": "system", "content": system_message})
    if upstream_provider == "anthropic":
        api_messages.extend(dict(m) for m in input_data)
    else:
        api_messages.extend(strip_anthropic_thinking_extras(input_data))

    is_streaming = bool(streaming)
    payload: dict[str, Any] = {
        "model": upstream_model,
        "messages": api_messages,
        "stream": is_streaming,
    }
    if upstream_provider:
        payload["api_provider"] = upstream_provider
    if temp is not None:
        payload["temperature"] = temp
    top_p_val = topp if topp is not None else maxp
    if top_p_val is not None:
        payload["top_p"] = top_p_val
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if tools is not None:
        payload["tools"] = tools
    if payload.get("tools") and tool_choice is not None:
        payload["tool_choice"] = tool_choice
    elif tool_choice == "none":
        payload["tool_choice"] = "none"
    if stop is not None:
        payload["stop"] = stop
    if response_format is not None:
        payload["response_format"] = response_format
    if user is not None:
        payload["user"] = user
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if thinking_effort is not None:
        payload["thinking_effort"] = thinking_effort
    if thinking_budget_tokens is not None:
        payload["thinking_budget_tokens"] = thinking_budget_tokens
    if is_streaming:
        payload["stream_options"] = {"include_usage": True}

    if not is_sensitive_llm_request():
        logger.debug(
            "tldw_server Gateway Payload (safe fields only): {}",
            safe_llm_request_payload_summary(payload),
        )

    api_url = f"{conn.base_url}/api/v1/chat/completions"
    headers = conn.headers()
    timeout = float(request_timeout) if request_timeout is not None else 180.0
    usage_provider = upstream_provider or "tldw_server"
    tls_verify = requests_verify()

    if is_streaming:
        def _stream_generator():
            session_ctx = create_owned_default_session()
            session = session_ctx.__enter__()
            response = None
            final_usage: dict[str, Any] | None = None
            try:
                response = session.post(
                    api_url,
                    headers=headers,
                    json=payload,
                    stream=True,
                    timeout=timeout,
                    allow_redirects=False,
                    verify=tls_verify,
                )
                if (
                    response.status_code == 400
                    and "stream_options" in payload
                    and "stream_options" in (getattr(response, "text", "") or "")
                ):
                    response.close()
                    retry_payload = {
                        k: v for k, v in payload.items() if k != "stream_options"
                    }
                    response = session.post(
                        api_url,
                        headers=headers,
                        json=retry_payload,
                        stream=True,
                        timeout=timeout,
                        allow_redirects=False,
                        verify=tls_verify,
                    )
                if response.status_code in _REDIRECT_STATUS_CODES:
                    response.close()
                    raise ChatProviderError(
                        provider="tldw_server",
                        message=(
                            "tldw_server gateway returned a redirect; refusing to "
                            "forward server credentials."
                        ),
                        status_code=response.status_code,
                    )
                if response.status_code >= 400:
                    _raise_gateway_http_error(response, secret=conn.secret)
                response.raise_for_status()

                for raw_line in response.iter_lines():
                    line = (
                        raw_line.decode("utf-8")
                        if isinstance(raw_line, bytes)
                        else str(raw_line)
                    ).strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_body = line.removeprefix("data:").strip()
                    if data_body == "[DONE]":
                        break
                    if '"usage"' in data_body:
                        try:
                            parsed = json.loads(data_body)
                            u = parsed.get("usage")
                            if isinstance(u, dict) and u:
                                final_usage = u
                        except json.JSONDecodeError:
                            pass
                    yield f"{line}\n\n"

                if final_usage is not None:
                    _record_gateway_usage(
                        final_usage, provider=usage_provider, model=upstream_model
                    )
            except ChatProviderError:
                raise
            except (ChatAuthenticationError, ChatRateLimitError, ChatBadRequestError):
                raise
            except requests.exceptions.HTTPError as exc:
                _raise_gateway_http_error(exc.response or response, secret=conn.secret)
            except requests.exceptions.RequestException as exc:
                msg = _redact_secret(safe_llm_error_detail(str(exc)), conn.secret)
                raise ChatProviderError(
                    provider="tldw_server",
                    message=f"tldw_server gateway transport error: {msg}",
                    status_code=504,
                ) from None
            finally:
                if response is not None:
                    response.close()
                session_ctx.__exit__(None, None, None)
            yield "data: [DONE]\n\n"

        return _stream_generator()

    # Non-streaming path
    try:
        with create_owned_default_session() as session:
            response = session.post(
                api_url,
                headers=headers,
                json=payload,
                stream=False,
                timeout=timeout,
                allow_redirects=False,
                verify=tls_verify,
            )
            try:
                if response.status_code in _REDIRECT_STATUS_CODES:
                    raise ChatProviderError(
                        provider="tldw_server",
                        message=(
                            "tldw_server gateway returned a redirect; refusing to "
                            "forward server credentials."
                        ),
                        status_code=response.status_code,
                    )
                if response.status_code >= 400:
                    _raise_gateway_http_error(response, secret=conn.secret)
                response.raise_for_status()
                body = response.json()
            finally:
                response.close()
    except (
        ChatAuthenticationError,
        ChatRateLimitError,
        ChatBadRequestError,
        ChatProviderError,
    ):
        raise
    except requests.exceptions.HTTPError as exc:
        _raise_gateway_http_error(exc.response, secret=conn.secret)
    except requests.exceptions.RequestException as exc:
        msg = _redact_secret(safe_llm_error_detail(str(exc)), conn.secret)
        raise ChatProviderError(
            provider="tldw_server",
            message=f"tldw_server gateway transport error: {msg}",
            status_code=504,
        ) from None

    if isinstance(body, Mapping):
        usage = body.get("usage")
        if isinstance(usage, Mapping) and usage:
            _record_gateway_usage(
                usage, provider=usage_provider, model=upstream_model
            )
        return dict(body)
    return {
        "id": f"chatcmpl-tldw-gw-{time.time_ns()}",
        "object": "chat.completion",
        "model": upstream_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": str(body)},
                "finish_reason": "stop",
            }
        ],
    }


async def discover_gateway_models(
    catalog_service: Any,
    *,
    allowed_providers: Sequence[str] | None = None,
) -> list[GatewayModelEntry]:
    """Discover configured upstream models via ``ServerLLMProviderCatalogService``."""
    allowed = (
        frozenset(str(p).strip().lower() for p in allowed_providers if str(p).strip())
        if allowed_providers is not None
        else _DEFAULT_ALLOWED_GATEWAY_PROVIDERS
    )
    list_providers_fn = getattr(
        catalog_service, "list_providers", None
    ) or getattr(catalog_service, "list_llm_providers", None)
    list_models_fn = (
        getattr(catalog_service, "list_model_metadata", None)
        or getattr(catalog_service, "get_llm_models_metadata", None)
        or getattr(catalog_service, "list_models", None)
        or getattr(catalog_service, "list_llm_models", None)
    )
    if not callable(list_providers_fn) or not callable(list_models_fn):
        raise TypeError(
            "catalog_service must expose list_providers/list_models or list_llm_providers/list_llm_models"
        )
    providers_resp = await list_providers_fn()
    raw_providers = (
        providers_resp.get("providers")
        if isinstance(providers_resp, Mapping)
        else providers_resp
    ) or []
    configured_providers: set[str] = set()
    saw_provider_rows = False
    for row in raw_providers:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or row.get("provider") or row.get("id") or "").strip().lower()
        if not name:
            continue
        saw_provider_rows = True
        is_ready = True
        for key in ("is_configured", "configured", "enabled", "available"):
            if key in row and row[key] is not None:
                is_ready = bool(row[key])
                break
        if is_ready:
            configured_providers.add(name)

    models_resp = await list_models_fn()
    raw_models = (
        models_resp.get("models")
        if isinstance(models_resp, Mapping)
        else models_resp
    ) or []
    entries: list[GatewayModelEntry] = []
    seen: set[str] = set()
    for row in raw_models:
        if isinstance(row, str):
            model_id = row.strip()
            prov_raw = ""
            display_raw = ""
        elif isinstance(row, Mapping):
            model_id = str(row.get("id") or row.get("model") or row.get("name") or "").strip()
            prov_raw = str(row.get("provider") or row.get("api_provider") or "").strip().lower()
            display_raw = str(row.get("display_name") or row.get("label") or "").strip()
        else:
            continue
        if not model_id:
            continue
        inferred_prov, clean_model = infer_gateway_upstream_provider(
            model_id, explicit_provider=prov_raw or None
        )
        if not inferred_prov:
            continue
        if allowed and inferred_prov not in allowed:
            continue
        if saw_provider_rows and inferred_prov not in configured_providers:
            continue
        qualified = f"{inferred_prov}/{clean_model}"
        if qualified in seen:
            continue
        seen.add(qualified)
        display = display_raw or clean_model
        entries.append(
            GatewayModelEntry(
                provider=inferred_prov,
                model_id=clean_model,
                display_name=display,
            )
        )
    return entries
