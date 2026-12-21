---
id: TASK-48303
title: 'Add native OAuth login, refresh rotation, and gateway failover for Claude and ChatGPT subscriptions'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-2
  - providers
  - oauth
dependencies:
  - TASK-48300
  - TASK-48301
  - TASK-48302
references:
  - backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
  - tldw_chatbook/LLM_Calls/anthropic_subscription.py
  - tldw_chatbook/runtime_policy/server_credentials.py
  - tldw_chatbook/Agents/fallback_chain.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give developers first-class OAuth subscription sign-in and automatic refresh-token rotation for both Claude (Pro/Max) and ChatGPT/Codex stored in the cross-platform OS keyring, with configurable automatic failover to the `tldw_server` gateway when a subscription hits rate limits or quota exhaustion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Settings and CLI expose interactive PKCE/device OAuth sign-in, status, and sign-out for Claude and ChatGPT/Codex subscriptions, persisting access/refresh tokens exclusively in the OS keyring (macOS Keychain, Linux SecretService/KWallet, Windows Credential Manager) with zero plaintext tokens in `config.toml`.
- [ ] #2 Expired or near-expiry OAuth access tokens refresh atomically with single-flight locking across concurrent tabs/subagents and re-prompt cleanly only when the refresh token itself is revoked or expired.
- [ ] #3 Existing read-only Claude Code credential discovery (`anthropic_subscription.py`) remains supported as an explicit fallback when native Chatbook OAuth is not signed in.
- [ ] #4 When an OAuth subscription route receives a quota/rate-limit exhaustion failure (429 after bounded backoff or quota-terminal error), the agent loop can automatically fail over to the configured `tldw_server` gateway route with a visible transcript notice and per-route cooldown.
- [ ] #5 Tests cover PKCE/device token exchange, single-flight refresh rotation, keyring failure fail-closed behavior, and OAuth-to-gateway failover without live network calls.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
Reason: Introduces OAuth authentication lifecycle, keyring token storage, and subscription-to-gateway failover policy.
<!-- SECTION:PLAN:END -->
