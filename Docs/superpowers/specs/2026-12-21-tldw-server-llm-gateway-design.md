# `tldw_server` Local-Agent LLM Gateway Transport Design (`TASK-48300`)

**Date:** 2026-12-21  
**Task:** [TASK-48300](../../../backlog/tasks/task-48300%20-%20Add-first-class-tldw-server-LLM-gateway-transport-for-local-Console-agent-loops.md)  
**ADR:** [ADR-425](../../../backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md)  
**Authoritative modules:** `tldw_chatbook/LLM_Calls/tldw_server_gateway.py`, `tldw_chatbook/provider_registry.py`, `tldw_chatbook/Chat/Chat_Functions.py`

## Problem

For a 200-developer deployment routing Claude, DeepSeek, and ChatGPT through `tldw_server`, local Console coding agents must keep tool execution (`fs_*`, `git_*`, `shell_exec`, hooks, sandboxes) strictly local while sending model inference requests through the enrolled `tldw_server` gateway—with zero raw upstream provider API keys distributed to developer laptops.

`ServerLLMProviderCatalogService` already discovers server-configured providers/models and `runtime_policy/server_credentials.py` already stores server credentials in the cross-platform OS keyring, but Chatbook has no first-class `tldw_server` provider in `provider_registry.py` / `API_CALL_HANDLERS`.

## Design

1. **Dedicated gateway module (`tldw_chatbook/LLM_Calls/tldw_server_gateway.py`):**
   - **`resolve_tldw_server_gateway_connection(app_config=..., api_key=..., api_base_url=..., auth_mode=..., credential_store=..., server_id=...) -> TldwServerGatewayConnection`:**
     - Resolves `base_url` from explicit override or `resolve_tldw_api_config(app_config)` (`[tldw_api] base_url`).
     - Resolves credentials in strict order: explicit `api_key` → OS keyring (`runtime_policy/server_credentials.py`: `api_key`, `bearer_token`, `access_token`) → `[tldw_api]` config (`auth_token`/`api_key`/`bearer_token`, rejecting `enc:` ciphertext via `without_ciphertext`).
     - Produces exact auth header (`X-API-KEY` for `api_key` mode, `Authorization: Bearer <token>` for `bearer` mode).
   - **`infer_gateway_upstream_provider(model, explicit_provider=None) -> tuple[str | None, str]`:**
     - Parses explicit `"<provider>/<model>"` (e.g., `"anthropic/claude-sonnet-4-6"`, `"deepseek/deepseek-v4-pro"`, `"openai/gpt-5.6-sol"`), or infers `anthropic` (`claude-*`), `deepseek` (`deepseek-*`), `openai` (`gpt-*`, `o1*`, `o3*`, `o4*`, `chatgpt-*`) while returning `(upstream_provider, upstream_model)`.
   - **`chat_with_tldw_server(...)`:**
     - Sends POST to `<base_url>/api/v1/chat/completions` via `create_owned_default_session()` with `allow_redirects=False` and `verify=requests_verify()`.
     - Refuses any 3xx redirect (`301/302/303/307/308`) with `ChatProviderError` so credentials never leave the enrolled server origin.
     - Includes `api_provider` in the request payload when resolved, forwards `tools`, `tool_choice`, `reasoning_effort`, `thinking` / `thinking_budget_tokens` (Anthropic), strips foreign `anthropic_thinking_blocks` when upstream is non-Anthropic, and requests `stream_options: {"include_usage": True}` (with 400 retry without `stream_options` if rejected).
     - Maps 401 → `ChatAuthenticationError`, 429 → `ChatRateLimitError` (with `Retry-After` + redacted `provider_reason`), 402/403/4xx → `ChatBadRequestError` (preserving status code for ADR-110 credit-terminal fallback), 5xx/network → `ChatProviderError`, missing config → `ChatConfigurationError`. Redacts the server token from all errors/logs.
     - Streams UTF-8 SSE lines preserving text, `tool_calls`, `reasoning_content`, and usage recording via `_session_ledger()`, with `response.close()` in `finally` and `data: [DONE]\n\n` outside `finally` (`GeneratorExit` safe).
   - **`discover_gateway_models(catalog_service, *, allowed_providers=...) -> list[GatewayModelEntry]`:**
     - Async helper over `ServerLLMProviderCatalogService.list_llm_providers` + `list_llm_models`, returning canonical `<provider>/<model>` entries for configured upstream providers (`anthropic`, `deepseek`, `openai`, etc.) with zero local API keys required.
2. **Registry & dispatch wiring:**
   - Register `TLDW_SERVER` (`key="tldw_server"`, `config_key="TldwServer"`, `native_tools=True`, `reasoning_effort=True`, `defaults_settings_section="tldw_api"`) in `tldw_chatbook/provider_registry.py`.
   - Register lazy handler `"tldw_server"` in `Chat/Chat_Functions.py::API_CALL_HANDLERS`, `PROVIDER_PARAM_MAP`, and `NATIVE_RULE_TIMEOUT_ENDPOINTS`.
