"""Tests for TASK-48303: OAuth PKCE/device login, single-flight refresh rotation, keyring fail-closed, and gateway failover."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest

from tldw_chatbook.LLM_Calls.anthropic_subscription import SubscriptionCredential
from tldw_chatbook.LLM_Calls import oauth_subscriptions as oauth
from tldw_chatbook.LLM_Calls.provider_credentials_and_cooldown import (
    InMemoryProviderKeyring,
    RouteCooldownRegistry,
)


def test_pkce_and_device_flow_exchange_and_secret_masking():
    verifier, challenge = oauth.generate_pkce_pair()
    assert len(verifier) >= 43
    assert challenge != verifier
    url = oauth.build_authorization_url(
        "claude",
        redirect_uri="http://127.0.0.1:8765/callback",
        state="st-123",
        code_challenge=challenge,
    )
    assert "code_challenge_method=S256" in url
    assert "state=st-123" in url

    def fake_post(endpoint, body):
        if body.get("grant_type") == "authorization_code":
            return 200, {
                "access_token": "tok-access-secret",
                "refresh_token": "tok-refresh-secret",
                "expires_in": 3600,
                "account_email": "dev@corp.example",
            }
        if endpoint.endswith("/device/code"):
            return 200, {
                "device_code": "dev-code-1",
                "user_code": "ABCD-1234",
                "verification_uri": "https://auth.openai.com/device",
                "expires_in": 600,
                "interval": 5,
            }
        if body.get("device_code") == "dev-code-pending":
            return 400, {"error": "authorization_pending"}
        return 200, {
            "access_token": "chatgpt-access-1",
            "refresh_token": "chatgpt-refresh-1",
            "expires_in": 1800,
        }

    bundle = oauth.exchange_authorization_code(
        "claude",
        code="auth-code-1",
        code_verifier=verifier,
        redirect_uri="http://127.0.0.1:8765/callback",
        http_post=fake_post,
        now=1000.0,
    )
    assert bundle.access_token == "tok-access-secret"
    assert bundle.refresh_token == "tok-refresh-secret"
    assert bundle.expires_at == 4600.0
    # Secret tokens must NEVER appear in repr/str:
    assert "tok-access-secret" not in repr(bundle)
    assert "tok-refresh-secret" not in str(bundle)

    prompt = oauth.start_device_flow("chatgpt", http_post=fake_post)
    assert prompt.user_code == "ABCD-1234"
    with pytest.raises(oauth.OAuthDevicePendingError):
        oauth.poll_device_token("chatgpt", device_code="dev-code-pending", http_post=fake_post)
    cg_bundle = oauth.poll_device_token(
        "chatgpt", device_code=prompt.device_code, http_post=fake_post, now=2000.0
    )
    assert cg_bundle.provider == "chatgpt"
    assert cg_bundle.access_token == "chatgpt-access-1"


def test_single_flight_refresh_rotation_runs_once_under_concurrency():
    kr = InMemoryProviderKeyring()
    store = oauth.OAuthKeyringStore(keyring_backend=kr)
    # Seed an already-expired Claude bundle:
    store.save(
        oauth.OAuthTokenBundle(
            provider="claude",
            access_token="old-access",
            refresh_token="old-refresh",
            expires_at=900.0,
        )
    )

    refresh_calls = 0
    calls_lock = threading.Lock()

    def slow_refresh(_url, payload):
        nonlocal refresh_calls
        assert payload["grant_type"] == "refresh_token"
        assert payload["refresh_token"] == "old-refresh"
        time.sleep(0.05)
        with calls_lock:
            refresh_calls += 1
        return 200, {
            "access_token": "new-rotated-access",
            "refresh_token": "new-rotated-refresh",
            "expires_in": 3600,
        }

    mgr = oauth.OAuthTokenManager(store, http_post=slow_refresh)

    def worker():
        return mgr.resolve_access_token("claude", now=1000.0)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [f.result() for f in [pool.submit(worker) for _ in range(6)]]

    assert refresh_calls == 1
    assert all(r.access_token == "new-rotated-access" for r in results)
    assert sum(1 for r in results if r.refreshed) == 1
    persisted = store.load("claude")
    assert persisted is not None
    assert persisted.refresh_token == "new-rotated-refresh"


def test_revoked_refresh_token_prompts_reauth_and_claude_code_fallback_works():
    kr = InMemoryProviderKeyring()
    store = oauth.OAuthKeyringStore(keyring_backend=kr)

    # When not signed into native Chatbook OAuth, explicit Claude Code fallback works:
    borrowed = SubscriptionCredential(
        access_token="sk-ant-oat01-borrowed",
        expires_at_ms=int((time.time() + 3600) * 1000),
        subscription_type="max",
        source_path="keychain",
    )
    mgr = oauth.OAuthTokenManager(
        store,
        http_post=lambda _u, _p: (400, {"error": "invalid_grant"}),
        claude_code_reader=lambda: borrowed,
    )
    resolved = mgr.resolve_access_token("claude", allow_claude_code_fallback=True)
    assert resolved.source == "claude_code_fallback"
    assert resolved.access_token == "sk-ant-oat01-borrowed"

    # When fallback is disabled, raises OAuthReauthRequiredError:
    with pytest.raises(oauth.OAuthReauthRequiredError):
        mgr.resolve_access_token("claude", allow_claude_code_fallback=False)

    # When a native bundle's refresh token is revoked (invalid_grant), raises OAuthReauthRequiredError:
    store.save(
        oauth.OAuthTokenBundle(
            provider="chatgpt",
            access_token="expired-cg",
            refresh_token="revoked-refresh",
            expires_at=500.0,
        )
    )
    with pytest.raises(oauth.OAuthReauthRequiredError, match="invalid_grant"):
        mgr.resolve_access_token("chatgpt", now=1000.0)


def test_oauth_keyring_fails_closed_when_unavailable():
    class _InsecureBackend:
        pass

    store = oauth.OAuthKeyringStore(keyring_backend=_InsecureBackend())
    with pytest.raises(oauth.OAuthKeyringUnavailableError):
        store.save(
            oauth.OAuthTokenBundle(
                provider="claude",
                access_token="tok",
                refresh_token="ref",
                expires_at=9999.0,
            )
        )
    assert store.status("claude")["state"] == "keyring_unavailable"


def test_oauth_to_tldw_server_gateway_failover_with_cooldown_and_notice():
    reg = RouteCooldownRegistry(rate_limit_base_seconds=60.0, quota_cooldown_seconds=600.0)
    ctrl = oauth.OAuthGatewayFailoverController(reg)

    # Healthy OAuth route selected first:
    d0 = ctrl.select_execution_route("claude", gateway_configured=True, now=100.0)
    assert d0.route == "oauth"
    assert d0.transcript_notice is None

    # 429 rate-limit triggers cooldown + failover to tldw_server gateway with notice:
    d1 = ctrl.record_oauth_failure(
        "claude", status_code=429, retry_after_seconds=45.0, gateway_configured=True, now=100.0
    )
    assert d1 is not None
    assert d1.route == "tldw_server_gateway"
    assert d1.upstream_provider == "anthropic"
    assert d1.transcript_notice is not None
    assert "tldw_server" in d1.transcript_notice

    # Subsequent calls during cooldown go directly to gateway without stalling:
    d2 = ctrl.select_execution_route("claude", gateway_configured=True, now=120.0)
    assert d2.route == "tldw_server_gateway"
    assert d2.cooldown_remaining_seconds == pytest.approx(25.0)

    # After cooldown expires, OAuth is tried again:
    d3 = ctrl.select_execution_route("claude", gateway_configured=True, now=150.0)
    assert d3.route == "oauth"


def test_oauth_exchange_rejects_csrf_state_mismatch_and_chunks_large_jwt_bundles():
    with pytest.raises(oauth.OAuthError, match="CSRF"):
        oauth.exchange_authorization_code(
            "anthropic",
            code="code-1",
            code_verifier="ver-1",
            redirect_uri="http://127.0.0.1:8765/cb",
            expected_state="expected-state",
            received_state="tampered-state",
            http_post=lambda _u, _p: (200, {"access_token": "never"}),
        )

    class _ChunkCheckingKeyring(InMemoryProviderKeyring):
        def set_password(self, svc, acct, pw):
            assert len(pw) <= 1024
            super().set_password(svc, acct, pw)

    kr = _ChunkCheckingKeyring()
    store = oauth.OAuthKeyringStore(keyring_backend=kr)
    big_bundle = oauth.OAuthTokenBundle(
        provider="chatgpt",
        access_token="eyJ" + ("a" * 2400),
        refresh_token="rt_" + ("b" * 400),
        expires_at=time.time() + 3600,
    )
    store.save(big_bundle)
    loaded = store.load("openai")
    assert loaded is not None
    assert loaded.access_token == big_bundle.access_token
    assert loaded.refresh_token == big_bundle.refresh_token
    assert store.delete("openai") is True
    assert store.load("openai") is None


def test_provider_readiness_oauth_subscription_uses_keyless_source_and_respects_background(
    monkeypatch,
):
    from tldw_chatbook.Chat.provider_readiness import (
        OAUTH_SUBSCRIPTION_SOURCE,
        get_provider_readiness,
    )
    from tldw_chatbook.LLM_Calls import oauth_subscriptions as oa
    import time

    fake_backend = InMemoryProviderKeyring()
    store = oa.OAuthKeyringStore(keyring_backend=fake_backend)
    now = time.time()
    store.save(
        oa.OAuthTokenBundle(
            provider="chatgpt",
            access_token="secret-oauth-bearer-123",
            refresh_token="ref-123",
            expires_at=now + 3600.0,
        )
    )
    orig_mgr_cls = oa.OAuthTokenManager
    monkeypatch.setattr(oa, "OAuthTokenManager", lambda: orig_mgr_cls(store=store))

    app_cfg = {
        "api_settings": {
            "openai": {
                "auth_source": "oauth_subscription",
            }
        }
    }
    readiness = get_provider_readiness("openai", app_cfg, environ={}, background_credentials=True)
    assert readiness.ready is True
    assert readiness.api_key is None
    assert readiness.api_key_source == OAUTH_SUBSCRIPTION_SOURCE

    # Expired token with background_credentials=True fails closed without attempting network refresh
    store.save(
        oa.OAuthTokenBundle(
            provider="chatgpt",
            access_token="expired-oauth",
            refresh_token="ref-123",
            expires_at=now - 60.0,
        )
    )
    expired = get_provider_readiness("openai", app_cfg, environ={}, background_credentials=True)
    assert expired.ready is False


def test_resolve_provider_credential_keyring_respects_source_and_never_leaks_sentinel():
    from tldw_chatbook.Chat.provider_readiness import resolve_provider_credential
    from tldw_chatbook.config import resolve_provider_api_key

    assert resolve_provider_api_key("keyring:openai") is None

    # credential_source="none" must not touch keyring
    key, src, env_var = resolve_provider_credential(
        "openai",
        {"credential_source": "none", "api_key": "keyring:openai"},
        environ={"OPENAI_API_KEY": "sk-env"},
    )
    assert (key, src, env_var) == (None, None, None)

    # credential_source="environment" must use env var instead of keyring
    key2, src2, env_var2 = resolve_provider_credential(
        "openai",
        {"credential_source": "environment", "api_key": "keyring:openai", "api_key_env_var": "OPENAI_API_KEY"},
        environ={"OPENAI_API_KEY": "sk-env-123"},
    )
    assert key2 == "sk-env-123"
    assert src2 == "env:OPENAI_API_KEY"
    assert env_var2 == "OPENAI_API_KEY"
