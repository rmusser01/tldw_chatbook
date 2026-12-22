# Design Spec: Native OAuth Subscriptions, Single-Flight Refresh Rotation, and Gateway Failover (`TASK-48303`)

- **Date:** 2026-12-21
- **Task:** `TASK-48303`
- **ADR:** `backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md`
- **ADR required:** yes (`backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md`)

## Architecture

- **`tldw_chatbook/LLM_Calls/oauth_subscriptions.py`**:
  - Supports **Claude** (`claude`) and **ChatGPT/Codex** (`chatgpt`) OAuth subscriptions with RFC 7636 PKCE (`S256`) authorization-code exchange and RFC 8628 device-code flow for headless/SSH terminals.
  - **`OAuthTokenBundle`** masks `access_token` and `refresh_token` in `repr`/`str` so tokens never enter logs or tracebacks.
  - **`OAuthKeyringStore`** stores serialized token bundles exclusively in the OS keyring (`tldw_chatbook.oauth_subscriptions`), failing closed (`OAuthKeyringUnavailableError`) when no secure OS keyring backend is available (zero plaintext tokens in `config.toml`).
  - **`OAuthTokenManager`** implements per-provider single-flight double-checked locking around refresh-token rotation so concurrent Console tabs/subagents issue exactly one refresh request per expiry window and persist rotated access+refresh tokens atomically. Revoked/expired refresh tokens (`invalid_grant`, HTTP 400/401) raise `OAuthReauthRequiredError`.
  - Explicit read-only fallback: when `provider == "claude"` and no native Chatbook OAuth bundle is present, `resolve_access_token("claude", allow_claude_code_fallback=True)` falls back to `anthropic_subscription.read_claude_code_credential()`.
  - **`OAuthGatewayFailoverController`** composes `OAuthTokenManager` + `RouteCooldownRegistry` (`TASK-48304`): on 429 rate-limit exhaustion or quota-terminal errors (402/403), places the OAuth route in cooldown and returns a structured failover decision to `tldw_server` gateway with a visible transcript notice.
