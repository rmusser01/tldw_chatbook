---
id: TASK-48300
title: 'Add first-class tldw_server LLM gateway transport for local Console agent loops'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-1
  - providers
  - tldw-server
dependencies: []
references:
  - backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
  - tldw_chatbook/LLM_Provider_Catalog/server_llm_provider_catalog_service.py
  - tldw_chatbook/runtime_policy/server_credentials.py
  - tldw_chatbook/Chat/console_provider_gateway.py
  - tldw_chatbook/provider_registry.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Route Claude, DeepSeek, and ChatGPT inference from local Console coding-agent loops through the enrolled `tldw_server` gateway while keeping all file, git, shell, hook, and sandbox execution strictly local. Reuses `runtime_policy/server_credentials.py` (OS keyring) and `ServerLLMProviderCatalogService` so 200 developers never store raw provider API keys on local laptops.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Local Console agent sessions can select `tldw_server` gateway-routed Claude, DeepSeek, and ChatGPT models discovered via `ServerLLMProviderCatalogService` without configuring local provider API keys.
- [ ] #2 Gateway inference requests authenticate using `runtime_policy/server_credentials.py` (`X-API-KEY` or Bearer/JWT) over `[tldw_api] base_url` with cross-host redirect refusal and zero raw upstream provider keys written to disk.
- [ ] #3 Streaming text, native tool calls, tool-result continuations, prompt-cache usage buckets, and thinking/reasoning payloads pass end-to-end through the `tldw_server` gateway transport for Anthropic, OpenAI, and DeepSeek upstream routes.
- [ ] #4 Local workspace tools (`fs_*`, `git_*`, `shell_exec`), hooks, and approvals execute identically against the developer's local workspace whether routed via `tldw_server` gateway or direct provider endpoints.
- [ ] #5 Offline, 401/403, 429, and 5xx gateway failures map cleanly into `Provider_Contract` typed errors (`ChatAuthenticationError`, `ChatRateLimitError`, `ChatProviderError`) with redacted diagnostics and support ADR-110 fallback.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
Reason: Introduces a new provider/runtime transport boundary routing local agent runs through `tldw_server` with server-owned credentials and catalog discovery.
<!-- SECTION:PLAN:END -->
