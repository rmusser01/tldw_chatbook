# ADR-425: `tldw_server` Local-Agent LLM Gateway, Native Tool Protocol Completeness, and OAuth Subscription Lifecycle

Status: Proposed 2026-12-21
Date: 2026-12-21
Related Tasks: [TASK-48300](../tasks/task-48300%20-%20Add-first-class-tldw-server-LLM-gateway-transport-for-local-Console-agent-loops.md), [TASK-48301](../tasks/task-48301%20-%20Implement-OpenAI-Responses-API-native-tool-calling-and-streaming-function-calls.md), [TASK-48302](../tasks/task-48302%20-%20Preserve-Anthropic-signed-thinking-blocks-across-multi-turn-tool-calls.md), [TASK-48303](../tasks/task-48303%20-%20Add-native-OAuth-login-refresh-rotation-and-gateway-failover-for-Claude-and-ChatGPT-subscriptions.md), [TASK-48304](../tasks/task-48304%20-%20Complete-DeepSeek-discovery-cache-accounting-keyring-default-and-cooldown-failover.md)
Related ADRs: [ADR-012](012-provider-credential-settings-boundary.md), [ADR-020](020-automatic-model-catalog-refresh.md), [ADR-063](063-hosted-provider-wire-and-durable-tool-continuation.md), [ADR-064](064-deepseek-dual-api-provider-boundary.md), [ADR-110](110-cross-provider-agent-fallback-chain.md), [ADR-179](179-unified-provider-registry-and-hosted-engine.md)

## Context

To deploy Chatbook as a primary coding-agent harness for 200 engineers—routing Claude (Anthropic), DeepSeek, and ChatGPT (OpenAI) through Chatbook alongside Antigravity (Google models)—local Console agent loops must execute tools against the developer's local workspace while authenticating inference through two enterprise-ready mechanisms:

1. **Direct API keys centralized behind `tldw_server` as an LLM gateway** (so raw provider keys are never distributed to 200 developer laptops).
2. **Individual OAuth subscriptions** (Claude Pro/Max and ChatGPT/Codex), with graceful failover to the `tldw_server` gateway on subscription quota exhaustion.

Auditing `origin/dev` (`6c94ae77cb`) identified five structural gaps:

- **`tldw_server` gateway seam is unwired for local agent loops:** `ServerLLMProviderCatalogService` (`LLM_Provider_Catalog/server_llm_provider_catalog_service.py`) already discovers server-configured providers/models and `runtime_policy/server_credentials.py` already stores server credentials in the cross-platform OS keyring (macOS Keychain, Linux SecretService/KWallet, Windows Credential Manager with UTF-16 chunking), yet `ConsoleProviderGateway` and `provider_registry.py` have no first-class `tldw_server` LLM gateway transport. `ServerChatLoopService` executes tools server-side rather than against the developer's local workspace.
- **OpenAI Responses API lacks native tool calling:** `_openai_use_responses_api` routes reasoning requests (GPT-5.x, o3/o4-mini, GPT-6-luna with reasoning enabled) to `/responses`, where `LLM_Calls/openai_protocol.py` only extracts `output_text`—nested Chat function schemas are not translated to flat Responses tools, `function_call` items and `response.function_call_arguments.delta` events are ignored, and `function_call_output` continuations are absent.
- **Anthropic multi-turn tool calls drop signed thinking blocks:** `chat_with_anthropic` converts assistant `tool_calls` turns into `text` + `tool_use` blocks only, discarding `thinking` (with cryptographic `signature`) and `redacted_thinking` blocks required by Anthropic's Messages API whenever Extended or Adaptive Thinking is active during tool loops.
- **OAuth lifecycle is incomplete:** `LLM_Calls/anthropic_subscription.py` only performs a read-only borrow of Claude Code's token without login or refresh rotation, and ChatGPT/Codex has zero OAuth support.
- **Local provider credential storage & DeepSeek polish:** Direct LLM provider keys default to plaintext in `config.toml` (OS keyring in `config.py` is MCP-only); DeepSeek has `auto_refresh=False`, omits top-level `prompt_cache_hit_tokens` parsing in `ProviderUsage`, and ADR-110 fallback refuses mid-continuation or multi-route cooldown rotation.

## Decision

1. **First-class `tldw_server` LLM Gateway provider (`tldw_server` / gateway-routed providers):**
   - Local Console agent runs may route Claude, DeepSeek, and ChatGPT inference through the enrolled `tldw_server` (`[tldw_api] base_url`) while keeping all tool execution (`fs_*`, `git_*`, `shell_exec`, hooks, sandboxes) strictly local.
   - Gateway authentication reuses `runtime_policy/server_credentials.py` (OS keyring `X-API-KEY` or Bearer/JWT) and `TLDWAPIClient`'s no-redirect credential safety boundary; raw upstream provider keys never touch the developer's machine.
   - Model discovery reuses `ServerLLMProviderCatalogService` (`list_llm_providers`, `list_llm_models`, `get_llm_models_metadata`).
   - Gateway requests carry explicit upstream provider identity (`api_provider`: `anthropic` | `openai` | `deepseek`) and preserve provider-native capabilities (streaming tool calls, prompt caching, reasoning/thinking blocks, and disjoint cache/token usage).

2. **Complete OpenAI Responses API native tool calling:**
   - `LLM_Calls/openai_protocol.py` and `chat_with_openai` implement end-to-end Responses native tool calling: canonical Chat-to-flat Responses function schema translation (`type="function"`, top-level `name`/`description`/`parameters`/`strict`), `function_call` output item extraction, streaming `response.output_item.added` / `response.function_call_arguments.delta` / `response.output_item.done` translation into canonical Chat SSE tool-call deltas, `function_call_output` input translation on subsequent tool turns, and `response.reasoning_summary_text.delta` / `encrypted_content` handling.
   - Tool-bearing Responses streams emit `finish_reason="tool_calls"` and preserve normalized `ProviderUsage` (including `input_tokens_details.cached_tokens`).

3. **Anthropic signed thinking replay across tool turns (amending ADR-063):**
   - `chat_with_anthropic` and the Console gateway capture Anthropic `thinking` (with `signature`) and `redacted_thinking` blocks in private per-turn continuation/thinking state and replay them verbatim before `tool_use` blocks on subsequent rounds within the same Anthropic conversation turn.
   - When switching providers mid-conversation (Anthropic ↔ OpenAI ↔ DeepSeek), provider-private thinking signatures are stripped cleanly during cross-provider projection so the target provider never receives foreign block types.

4. **Native OAuth subscription login, refresh rotation, and gateway failover:**
   - Chatbook owns interactive PKCE/device OAuth login and atomic refresh-token rotation for Claude and ChatGPT/Codex subscriptions, storing OAuth tokens exclusively in the cross-platform OS keyring (`runtime_policy/server_credentials.py` chunked backend, never plaintext `config.toml`).
   - Existing read-only Claude Code credential discovery remains an opt-in fallback when native OAuth is unconfigured.
   - Subscription routes may configure `tldw_server` gateway as an automatic failover target on 429 / quota-exhausted responses with per-route cooldown tracking.

5. **OS keyring default for direct provider keys & DeepSeek first-class parity (amending ADR-012 & ADR-020):**
   - Extend the cross-platform OS keyring backend to cover direct `[api_settings.<provider>]` API keys by default when a secure OS keyring is available (with explicit env-var precedence preserved and plaintext TOML downgraded to explicit opt-in / legacy migration).
   - Enable `auto_refresh=True` for DeepSeek in `provider_registry.py` and `AUTO_REFRESH_PROVIDER_LIST_KEYS`; parse top-level `prompt_cache_hit_tokens` in `ProviderUsage.from_provider_payload` when `prompt_tokens_details` is absent; and complete `TASK-15677` (ADR-064) alongside `TASK-18922` (`/model --once`).

## Consequences

- 200 developers can run Claude, DeepSeek, and ChatGPT locally over their repos with zero raw API keys on disk, or use OAuth subscriptions with automatic failover to the org gateway.
- Reasoning models across all three providers (OpenAI GPT-5.x/o3/o4-mini/GPT-6-luna, Claude 4.x/5.x extended & adaptive thinking, DeepSeek V4/R-series) work end-to-end with native tool calling.
- Provider-private thinking signatures stay isolated from logs, FTS, and cross-provider history projection.

## Alternatives Considered

- **Pointing `custom-hosted` at `tldw_server`:** Rejected because `custom-hosted` does not reuse `server_credentials.py` keyring auth, skips `ServerLLMProviderCatalogService`, and loses Anthropic caching/thinking and OpenAI Responses native tool semantics.
- **Using `ServerChatLoopService` for developer coding:** Rejected because server-side loops cannot access local developer repos, git worktrees, local toolchains, or local hooks.
- **Keeping read-only Claude Code OAuth borrow only:** Rejected because tokens expire without refresh and ChatGPT/Codex has no equivalent borrow path.
