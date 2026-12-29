"""Native OAuth login (PKCE/device), single-flight refresh rotation, OS keyring storage, and gateway failover (TASK-48303, ADR-425)."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import secrets
import threading
import time
from typing import Any, Literal
from urllib.parse import urlencode

from tldw_chatbook.LLM_Calls.anthropic_subscription import (
    read_claude_code_credential,
)
from tldw_chatbook.LLM_Calls.provider_credentials_and_cooldown import (
    RouteCooldownRegistry,
    _is_usable_keyring_backend,
    _resolve_backend,
)

OAuthProviderId = Literal["claude", "chatgpt"]
OAUTH_KEYRING_SERVICE = "tldw_chatbook.oauth_subscriptions"
DEFAULT_REFRESH_LEEWAY_SECONDS = 90.0


class OAuthError(RuntimeError):
    """Base error for OAuth subscription lifecycle failures (secret-free)."""


class OAuthKeyringUnavailableError(OAuthError):
    """Raised when no secure OS keyring backend is available (fails closed)."""


class OAuthReauthRequiredError(OAuthError):
    """Raised when a refresh token is missing, expired, or revoked and re-login is needed."""


class OAuthDevicePendingError(OAuthError):
    """Raised during device-flow polling while authorization is still pending."""


@dataclass(frozen=True, slots=True)
class OAuthProviderConfig:
    """Static OAuth 2.0 endpoint descriptor for one subscription provider."""

    provider: OAuthProviderId
    display_name: str
    client_id: str
    authorize_url: str
    token_url: str
    device_code_url: str
    scopes: tuple[str, ...]
    gateway_upstream_provider: str


CLAUDE_OAUTH_CONFIG = OAuthProviderConfig(
    provider="claude",
    display_name="Claude Subscription",
    client_id="9d1c250a-e61b-44d9-88ed-5944d1962f5e",
    authorize_url="https://claude.ai/oauth/authorize",
    token_url="https://console.anthropic.com/v1/oauth/token",
    device_code_url="https://console.anthropic.com/v1/oauth/device/code",
    scopes=("org:create_api_key", "user:profile", "user:inference"),
    gateway_upstream_provider="anthropic",
)

CHATGPT_OAUTH_CONFIG = OAuthProviderConfig(
    provider="chatgpt",
    display_name="ChatGPT / Codex Subscription",
    client_id="app_EMoamEEZ73f0CkXaXp7hrann",
    authorize_url="https://auth.openai.com/oauth/authorize",
    token_url="https://auth.openai.com/oauth/token",
    device_code_url="https://auth.openai.com/oauth/device/code",
    scopes=("openid", "profile", "email", "offline_access"),
    gateway_upstream_provider="openai",
)

OAUTH_PROVIDER_CONFIGS: dict[OAuthProviderId, OAuthProviderConfig] = {
    "claude": CLAUDE_OAUTH_CONFIG,
    "chatgpt": CHATGPT_OAUTH_CONFIG,
}


def get_oauth_provider_config(provider: str) -> OAuthProviderConfig:
    norm = str(provider or "").strip().lower()
    if norm in ("anthropic", "claude"):
        return CLAUDE_OAUTH_CONFIG
    if norm in ("openai", "chatgpt", "codex"):
        return CHATGPT_OAUTH_CONFIG
    raise ValueError(f"Unsupported OAuth subscription provider: {provider!r}")


@dataclass(frozen=True)
class OAuthTokenBundle:
    """Keyring-persisted OAuth token bundle with masked secrets in repr/str."""

    provider: OAuthProviderId
    access_token: str = field(repr=False)
    refresh_token: str = field(default="", repr=False)
    expires_at: float = 0.0
    token_type: str = "Bearer"
    scope: str = ""
    account_hint: str = ""

    def is_expired(
        self,
        *,
        now: float | None = None,
        leeway_seconds: float = DEFAULT_REFRESH_LEEWAY_SECONDS,
    ) -> bool:
        if self.expires_at <= 0.0:
            return False
        ts = time.time() if now is None else float(now)
        return ts + max(0.0, float(leeway_seconds)) >= self.expires_at

    def to_storage_json(self) -> str:
        return json.dumps(
            {
                "provider": self.provider,
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "expires_at": self.expires_at,
                "token_type": self.token_type,
                "scope": self.scope,
                "account_hint": self.account_hint,
            },
            sort_keys=True,
        )

    @classmethod
    def from_storage_json(cls, raw: str) -> OAuthTokenBundle | None:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        provider = data.get("provider")
        access = data.get("access_token")
        if provider not in ("claude", "chatgpt") or not isinstance(access, str) or not access.strip():
            return None
        return cls(
            provider=provider,
            access_token=access.strip(),
            refresh_token=str(data.get("refresh_token") or "").strip(),
            expires_at=float(data.get("expires_at") or 0.0),
            token_type=str(data.get("token_type") or "Bearer"),
            scope=str(data.get("scope") or ""),
            account_hint=str(data.get("account_hint") or ""),
        )

    def __repr__(self) -> str:
        return (
            f"OAuthTokenBundle(provider={self.provider!r}, "
            f"has_refresh={bool(self.refresh_token)}, "
            f"expires_at={self.expires_at:.0f}, account={self.account_hint!r})"
        )

    __str__ = __repr__


@dataclass(frozen=True, slots=True)
class DeviceAuthorizationPrompt:
    """RFC 8628 device authorization challenge returned to CLI/Settings."""

    provider: OAuthProviderId
    device_code: str = field(repr=False)
    user_code: str = ""
    verification_uri: str = ""
    expires_in: int = 600
    interval: int = 5


@dataclass(frozen=True, slots=True)
class ResolvedOAuthToken:
    """Active bearer token returned to provider adapters."""

    provider: OAuthProviderId
    access_token: str = field(repr=False)
    source: Literal["chatbook_oauth", "claude_code_fallback"] = "chatbook_oauth"
    refreshed: bool = False


HttpPostFn = Callable[[str, Mapping[str, Any]], tuple[int, Mapping[str, Any]]]


def _default_http_post(
    url: str, payload: Mapping[str, Any]
) -> tuple[int, Mapping[str, Any]]:
    import httpx

    with httpx.Client(timeout=20.0, follow_redirects=False) as client:
        resp = client.post(
            url,
            data=dict(payload),
            headers={"Accept": "application/json"},
        )
        try:
            body = resp.json()
        except Exception:
            body = {"error": f"http_{resp.status_code}"}
        return resp.status_code, body if isinstance(body, Mapping) else {}


def generate_pkce_pair() -> tuple[str, str]:
    """Generate an RFC 7636 PKCE ``(code_verifier, code_challenge)`` S256 pair."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_authorization_url(
    provider: str,
    *,
    redirect_uri: str,
    state: str,
    code_challenge: str,
) -> str:
    """Build the PKCE OAuth authorization URL for browser sign-in."""
    cfg = get_oauth_provider_config(provider)
    params = {
        "response_type": "code",
        "client_id": cfg.client_id,
        "redirect_uri": redirect_uri,
        "scope": " ".join(cfg.scopes),
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{cfg.authorize_url}?{urlencode(params)}"


def _bundle_from_token_response(
    cfg: OAuthProviderConfig,
    body: Mapping[str, Any],
    *,
    fallback_refresh_token: str = "",
    now: float | None = None,
) -> OAuthTokenBundle:
    access = body.get("access_token")
    if not isinstance(access, str) or not access.strip():
        raise OAuthError(f"{cfg.display_name} token response missing access_token")
    refresh = body.get("refresh_token")
    refresh_str = (
        refresh.strip()
        if isinstance(refresh, str) and refresh.strip()
        else fallback_refresh_token
    )
    ts = time.time() if now is None else float(now)
    expires_in = body.get("expires_in")
    expires_at = (
        ts + max(1.0, float(expires_in))
        if isinstance(expires_in, (int, float)) and expires_in > 0
        else 0.0
    )
    return OAuthTokenBundle(
        provider=cfg.provider,
        access_token=access.strip(),
        refresh_token=refresh_str,
        expires_at=expires_at,
        token_type=str(body.get("token_type") or "Bearer"),
        scope=str(body.get("scope") or " ".join(cfg.scopes)),
        account_hint=str(body.get("account_email") or body.get("sub") or ""),
    )


def exchange_authorization_code(
    provider: str,
    *,
    code: str,
    code_verifier: str,
    redirect_uri: str,
    expected_state: str | None = None,
    received_state: str | None = None,
    http_post: HttpPostFn = _default_http_post,
    now: float | None = None,
) -> OAuthTokenBundle:
    """Exchange a PKCE authorization code for an OAuth token bundle."""
    if expected_state is not None:
        if not isinstance(received_state, str) or not secrets.compare_digest(
            expected_state, received_state
        ):
            raise OAuthError("OAuth callback state mismatch (CSRF check failed)")
    cfg = get_oauth_provider_config(provider)
    status, body = http_post(
        cfg.token_url,
        {
            "grant_type": "authorization_code",
            "client_id": cfg.client_id,
            "code": code,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
        },
    )
    if status != 200:
        err = str(body.get("error") or f"http_{status}")
        raise OAuthError(f"{cfg.display_name} code exchange failed ({err})")
    return _bundle_from_token_response(cfg, body, now=now)


def start_device_flow(
    provider: str,
    *,
    http_post: HttpPostFn = _default_http_post,
) -> DeviceAuthorizationPrompt:
    """Start RFC 8628 device authorization for headless/SSH terminals."""
    cfg = get_oauth_provider_config(provider)
    status, body = http_post(
        cfg.device_code_url,
        {"client_id": cfg.client_id, "scope": " ".join(cfg.scopes)},
    )
    if status != 200 or not isinstance(body.get("device_code"), str):
        err = str(body.get("error") or f"http_{status}")
        raise OAuthError(f"{cfg.display_name} device flow start failed ({err})")
    return DeviceAuthorizationPrompt(
        provider=cfg.provider,
        device_code=str(body["device_code"]),
        user_code=str(body.get("user_code") or ""),
        verification_uri=str(body.get("verification_uri") or ""),
        expires_in=int(body.get("expires_in") or 600),
        interval=max(1, int(body.get("interval") or 5)),
    )


def poll_device_token(
    provider: str,
    *,
    device_code: str,
    http_post: HttpPostFn = _default_http_post,
    now: float | None = None,
) -> OAuthTokenBundle:
    """Poll the token endpoint once for a pending RFC 8628 device authorization."""
    cfg = get_oauth_provider_config(provider)
    status, body = http_post(
        cfg.token_url,
        {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "client_id": cfg.client_id,
            "device_code": device_code,
        },
    )
    if status == 200:
        return _bundle_from_token_response(cfg, body, now=now)
    err = str(body.get("error") or f"http_{status}")
    if err in ("authorization_pending", "slow_down"):
        raise OAuthDevicePendingError(err)
    raise OAuthError(f"{cfg.display_name} device authorization failed ({err})")


class OAuthKeyringStore:
    """Fail-closed OS keyring persistence for OAuth token bundles (zero config.toml writes)."""

    def __init__(self, *, keyring_backend: Any | None = None) -> None:
        self._keyring_backend = keyring_backend

    def _require_backend(self) -> Any:
        try:
            backend = _resolve_backend(self._keyring_backend)
        except Exception as exc:
            raise OAuthKeyringUnavailableError(
                "OS keyring backend could not be initialized."
            ) from exc
        if not _is_usable_keyring_backend(backend):
            raise OAuthKeyringUnavailableError(
                "No secure OS keyring backend available; refusing plaintext OAuth token storage."
            )
        return backend

    _CHUNK_SIZE = 1024  # Safe under Windows Credential Manager's 2,560-byte UTF-16 limit

    @staticmethod
    def _account(provider: OAuthProviderId) -> str:
        return f"oauth:{provider}"

    def save(self, bundle: OAuthTokenBundle) -> None:
        backend = self._require_backend()
        payload = bundle.to_storage_json()
        base_acct = self._account(bundle.provider)
        try:
            if len(payload) <= self._CHUNK_SIZE:
                backend.set_password(OAUTH_KEYRING_SERVICE, base_acct, payload)
                return
            chunks = [
                payload[i : i + self._CHUNK_SIZE]
                for i in range(0, len(payload), self._CHUNK_SIZE)
            ]
            for idx, chunk in enumerate(chunks):
                backend.set_password(
                    OAUTH_KEYRING_SERVICE, f"{base_acct}::chunk:{idx}", chunk
                )
            backend.set_password(
                OAUTH_KEYRING_SERVICE,
                base_acct,
                json.dumps({"chunked": True, "count": len(chunks)}),
            )
        except Exception as exc:
            raise OAuthKeyringUnavailableError(
                f"Failed to persist {bundle.provider} OAuth bundle in OS keyring."
            ) from exc

    def load(self, provider: str) -> OAuthTokenBundle | None:
        cfg = get_oauth_provider_config(provider)
        backend = self._require_backend()
        base_acct = self._account(cfg.provider)
        try:
            raw = backend.get_password(OAUTH_KEYRING_SERVICE, base_acct)
        except Exception as exc:
            raise OAuthKeyringUnavailableError(
                f"Failed to read {cfg.provider} OAuth bundle from OS keyring."
            ) from exc
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            meta = json.loads(raw)
        except json.JSONDecodeError:
            meta = None
        if isinstance(meta, dict) and meta.get("chunked") is True and isinstance(meta.get("count"), int):
            parts: list[str] = []
            for idx in range(meta["count"]):
                piece = backend.get_password(
                    OAUTH_KEYRING_SERVICE, f"{base_acct}::chunk:{idx}"
                )
                if not isinstance(piece, str):
                    return None
                parts.append(piece)
            raw = "".join(parts)
        return OAuthTokenBundle.from_storage_json(raw)

    def delete(self, provider: str) -> bool:
        cfg = get_oauth_provider_config(provider)
        backend = self._require_backend()
        base_acct = self._account(cfg.provider)
        try:
            raw = backend.get_password(OAUTH_KEYRING_SERVICE, base_acct)
            if isinstance(raw, str) and '"chunked"' in raw:
                try:
                    meta = json.loads(raw)
                    if isinstance(meta, dict) and isinstance(meta.get("count"), int):
                        for idx in range(meta["count"]):
                            try:
                                backend.delete_password(
                                    OAUTH_KEYRING_SERVICE, f"{base_acct}::chunk:{idx}"
                                )
                            except Exception:
                                pass
                except Exception:
                    pass
            backend.delete_password(OAUTH_KEYRING_SERVICE, base_acct)
            return True
        except Exception:
            return False

    def status(self, provider: str, *, now: float | None = None) -> dict[str, Any]:
        cfg = get_oauth_provider_config(provider)
        try:
            bundle = self.load(cfg.provider)
        except OAuthKeyringUnavailableError:
            return {"provider": cfg.provider, "state": "keyring_unavailable"}
        if bundle is None:
            return {"provider": cfg.provider, "state": "signed_out"}
        return {
            "provider": cfg.provider,
            "state": "needs_refresh" if bundle.is_expired(now=now) else "ready",
            "has_refresh_token": bool(bundle.refresh_token),
            "account_hint": bundle.account_hint,
        }


class OAuthTokenManager:
    """Single-flight OAuth token resolver & atomic refresh rotator."""

    def __init__(
        self,
        store: OAuthKeyringStore | None = None,
        *,
        http_post: HttpPostFn = _default_http_post,
        leeway_seconds: float = DEFAULT_REFRESH_LEEWAY_SECONDS,
        claude_code_reader: Callable[[], Any] = read_claude_code_credential,
    ) -> None:
        self._store = store or OAuthKeyringStore()
        self._http_post = http_post
        self._leeway = max(0.0, float(leeway_seconds))
        self._claude_code_reader = claude_code_reader
        self._locks: dict[OAuthProviderId, threading.Lock] = {
            "claude": threading.Lock(),
            "chatgpt": threading.Lock(),
        }

    def save_login_bundle(self, bundle: OAuthTokenBundle) -> None:
        with self._locks[bundle.provider]:
            self._store.save(bundle)

    def sign_out(self, provider: str) -> bool:
        cfg = get_oauth_provider_config(provider)
        with self._locks[cfg.provider]:
            return self._store.delete(cfg.provider)

    def resolve_access_token(
        self,
        provider: str,
        *,
        allow_claude_code_fallback: bool = True,
        allow_refresh: bool = True,
        now: float | None = None,
    ) -> ResolvedOAuthToken:
        """Return a valid access token, atomically refreshing under single-flight lock."""
        cfg = get_oauth_provider_config(provider)
        bundle = self._store.load(cfg.provider)
        if bundle is None:
            if cfg.provider == "claude" and allow_claude_code_fallback:
                borrowed = self._claude_code_reader()
                if borrowed is not None and not borrowed.expired:
                    return ResolvedOAuthToken(
                        provider="claude",
                        access_token=borrowed.access_token,
                        source="claude_code_fallback",
                        refreshed=False,
                    )
            raise OAuthReauthRequiredError(
                f"{cfg.display_name} is not signed in. Sign in via Settings or CLI."
            )

        if not bundle.is_expired(now=now, leeway_seconds=self._leeway):
            return ResolvedOAuthToken(
                provider=cfg.provider,
                access_token=bundle.access_token,
                source="chatbook_oauth",
                refreshed=False,
            )

        if not allow_refresh:
            raise OAuthReauthRequiredError(
                f"{cfg.display_name} access token expired and background refresh is disabled."
            )

        with self._locks[cfg.provider]:
            # Double-checked read after acquiring the single-flight lock:
            # a sibling thread/subagent may already have rotated the token.
            current = self._store.load(cfg.provider)
            if current is None:
                raise OAuthReauthRequiredError(
                    f"{cfg.display_name} credentials were removed; sign in again."
                )
            if not current.is_expired(now=now, leeway_seconds=self._leeway):
                return ResolvedOAuthToken(
                    provider=cfg.provider,
                    access_token=current.access_token,
                    source="chatbook_oauth",
                    refreshed=False,
                )
            if not current.refresh_token:
                raise OAuthReauthRequiredError(
                    f"{cfg.display_name} access token expired and no refresh token is stored; sign in again."
                )
            status, body = self._http_post(
                cfg.token_url,
                {
                    "grant_type": "refresh_token",
                    "client_id": cfg.client_id,
                    "refresh_token": current.refresh_token,
                },
            )
            if status in (400, 401, 403):
                err = str(body.get("error") or f"http_{status}")
                raise OAuthReauthRequiredError(
                    f"{cfg.display_name} refresh token rejected ({err}); sign in again."
                )
            if status != 200:
                err = str(body.get("error") or f"http_{status}")
                raise OAuthError(
                    f"{cfg.display_name} token refresh failed ({err})"
                )
            rotated = _bundle_from_token_response(
                cfg,
                body,
                fallback_refresh_token=current.refresh_token,
                now=now,
            )
            self._store.save(rotated)
            return ResolvedOAuthToken(
                provider=cfg.provider,
                access_token=rotated.access_token,
                source="chatbook_oauth",
                refreshed=True,
            )


def resolve_oauth_subscription_bearer(
    provider_key: str,
    app_config: Mapping[str, Any] | None,
    *,
    manager: OAuthTokenManager | None = None,
) -> str | None:
    """Resolve an OAuth subscription Bearer token iff ``auth_source == 'oauth_subscription'``."""
    if not isinstance(app_config, Mapping):
        return None
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return None
    from tldw_chatbook.config import ProviderSettingsError, provider_settings_for_key

    try:
        section = provider_settings_for_key(api_settings, provider_key)
    except ProviderSettingsError:
        return None
    if not isinstance(section, Mapping):
        return None
    if str(section.get("auth_source") or "").strip().lower() != "oauth_subscription":
        return None
    from tldw_chatbook.Provider_Contract import ChatConfigurationError

    try:
        resolved = (manager or OAuthTokenManager()).resolve_access_token(provider_key)
        return resolved.access_token
    except OAuthError as exc:
        raise ChatConfigurationError(
            provider=provider_key,
            message=f"{provider_key} OAuth subscription credential unavailable: {exc}",
        ) from None


@dataclass(frozen=True, slots=True)
class ExecutionRouteDecision:
    """Route chosen by ``OAuthGatewayFailoverController`` for an agent turn."""

    route: Literal["oauth", "tldw_server_gateway"]
    upstream_provider: str
    transcript_notice: str | None = None
    cooldown_remaining_seconds: float = 0.0


class OAuthGatewayFailoverController:
    """Coordinate OAuth subscription primary execution with ``tldw_server`` gateway failover."""

    def __init__(
        self,
        cooldowns: RouteCooldownRegistry | None = None,
    ) -> None:
        self._cooldowns = cooldowns or RouteCooldownRegistry()

    @staticmethod
    def _oauth_route_key(provider: OAuthProviderId) -> str:
        return f"{provider}:oauth"

    def select_execution_route(
        self,
        provider: str,
        *,
        gateway_configured: bool,
        now: float | None = None,
    ) -> ExecutionRouteDecision:
        """Select OAuth when ready, or fail over to ``tldw_server`` while OAuth cools down."""
        cfg = get_oauth_provider_config(provider)
        oauth_key = self._oauth_route_key(cfg.provider)
        remaining = self._cooldowns.remaining_cooldown_seconds(oauth_key, now=now)
        if remaining <= 0.0:
            return ExecutionRouteDecision(
                route="oauth",
                upstream_provider=cfg.gateway_upstream_provider,
            )
        if gateway_configured:
            return ExecutionRouteDecision(
                route="tldw_server_gateway",
                upstream_provider=cfg.gateway_upstream_provider,
                transcript_notice=(
                    f"{cfg.display_name} is rate-limited/quota-exhausted "
                    f"(cooldown {int(round(remaining))}s remaining); "
                    f"failing over to tldw_server gateway ({cfg.gateway_upstream_provider})."
                ),
                cooldown_remaining_seconds=remaining,
            )
        return ExecutionRouteDecision(
            route="oauth",
            upstream_provider=cfg.gateway_upstream_provider,
            cooldown_remaining_seconds=remaining,
        )

    def record_oauth_failure(
        self,
        provider: str,
        *,
        status_code: int | None,
        retry_after_seconds: float | None = None,
        gateway_configured: bool = False,
        now: float | None = None,
    ) -> ExecutionRouteDecision | None:
        """Record an OAuth 429/402/403 failure and return a failover decision if eligible."""
        cfg = get_oauth_provider_config(provider)
        oauth_key = self._oauth_route_key(cfg.provider)
        if status_code == 429:
            self._cooldowns.record_rate_limit(
                oauth_key, retry_after_seconds=retry_after_seconds, now=now
            )
        elif status_code in (402, 403):
            self._cooldowns.record_quota_exhausted(oauth_key, now=now)
        else:
            return None
        if not gateway_configured:
            return None
        return self.select_execution_route(
            cfg.provider, gateway_configured=True, now=now
        )

    def record_oauth_success(self, provider: str) -> None:
        cfg = get_oauth_provider_config(provider)
        self._cooldowns.record_success(self._oauth_route_key(cfg.provider))


__all__ = [
    "CHATGPT_OAUTH_CONFIG",
    "CLAUDE_OAUTH_CONFIG",
    "DeviceAuthorizationPrompt",
    "ExecutionRouteDecision",
    "OAUTH_KEYRING_SERVICE",
    "OAUTH_PROVIDER_CONFIGS",
    "OAuthDevicePendingError",
    "OAuthError",
    "OAuthGatewayFailoverController",
    "OAuthKeyringStore",
    "OAuthKeyringUnavailableError",
    "OAuthProviderConfig",
    "OAuthProviderId",
    "OAuthReauthRequiredError",
    "OAuthTokenBundle",
    "OAuthTokenManager",
    "ResolvedOAuthToken",
    "build_authorization_url",
    "exchange_authorization_code",
    "generate_pkce_pair",
    "get_oauth_provider_config",
    "poll_device_token",
    "resolve_oauth_subscription_bearer",
    "start_device_flow",
]
