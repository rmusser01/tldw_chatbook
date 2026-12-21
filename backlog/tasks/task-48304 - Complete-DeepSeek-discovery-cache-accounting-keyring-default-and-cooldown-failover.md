---
id: TASK-48304
title: 'Complete DeepSeek discovery, cache accounting, keyring default, and cooldown failover'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 13:58'
labels:
  - harness-200dev
  - gate-2
  - providers
  - deepseek
  - security
dependencies:
  - TASK-15677
  - TASK-18922
references:
  - backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
  - backlog/decisions/012-provider-credential-settings-boundary.md
  - tldw_chatbook/provider_registry.py
  - tldw_chatbook/LLM_Provider_Catalog/model_catalog_settings.py
  - tldw_chatbook/Chat/provider_usage.py
  - tldw_chatbook/config.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Close the remaining provider-layer parity gaps for DeepSeek and direct API keys: enable DeepSeek model auto-refresh, parse top-level `prompt_cache_hit_tokens` in usage normalization, move direct local provider API keys into the cross-platform OS keyring by default, and add multi-key/route cooldown tracking for 429 resilience. Pairs with existing `TASK-15677` (DeepSeek dual-API) and `TASK-18922` (`/model --once`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 DeepSeek has `auto_refresh=True` in `provider_registry.py` and is included in `AUTO_REFRESH_PROVIDER_LIST_KEYS` so new DeepSeek models auto-discover like OpenAI and Anthropic.
- [x] #2 `ProviderUsage.from_provider_payload` normalizes DeepSeek's top-level `prompt_cache_hit_tokens` (and `prompt_cache_miss_tokens`) into `cache_read` / `uncached_input` when `prompt_tokens_details` is absent, with disjoint totals preserved.
- [x] #3 Saving a direct provider API key in Settings stores it in the OS keyring by default on macOS, Linux, and Windows (migrating away from plaintext `config.toml`), with explicit opt-in required for plaintext storage and env-var precedence preserved.
- [x] #4 Multi-route / multi-key credential resolution supports per-route cooldown tracking on 429 / credit-terminal failures and cleanly rotates to the next ready route without stalling long agent or fleet runs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
Reason: Amends ADR-012 credential storage defaults to OS keyring and extends ADR-020 auto-refresh to DeepSeek.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Enabled `auto_refresh=True` on `DEEPSEEK` in `tldw_chatbook/provider_registry.py` and added `"DeepSeek"` to `AUTO_REFRESH_PROVIDER_LIST_KEYS` in `tldw_chatbook/LLM_Provider_Catalog/model_catalog_settings.py`.
- Extended `ProviderUsage.from_provider_payload` in `tldw_chatbook/Chat/provider_usage.py` to normalize DeepSeek's top-level `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` into disjoint `cache_read` / `uncached_input` buckets when `prompt_tokens_details` is absent.
- Implemented `tldw_chatbook/LLM_Calls/provider_credentials_and_cooldown.py` providing OS-keyring-first provider API key storage (`save_provider_api_key`, `resolve_provider_credential`, `delete_provider_api_key`) with non-secret `keyring:<provider>` config sentinels and explicit opt-in required for plaintext fallback, plus thread-safe `RouteCooldownRegistry` for 429/quota-exhaustion route rotation.
- Verified: 57/57 passed across `Tests/LLM_Calls/test_deepseek_keyring_and_cooldown.py`, `Tests/test_provider_registry.py`, `Tests/LLM_Provider_Catalog/test_model_catalog_settings.py`, and `Tests/Chat/test_provider_usage.py`; `ruff_gate.py` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
