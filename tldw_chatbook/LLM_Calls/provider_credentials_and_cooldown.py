"""OS-keyring provider API key storage and per-route 429/quota cooldown registry (TASK-48304, ADR-425)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
import threading
import time
from typing import Any

from tldw_chatbook.runtime_policy.server_credentials import (
    is_secure_keyring_backend,
)

PROVIDER_KEYRING_SERVICE = "tldw_chatbook.provider_api_keys"
KEYRING_SENTINEL_PREFIX = "keyring:"
DEFAULT_RATE_LIMIT_BASE_SECONDS = 30.0
DEFAULT_RATE_LIMIT_MAX_SECONDS = 300.0
DEFAULT_QUOTA_COOLDOWN_SECONDS = 900.0


class ProviderKeyringUnavailableError(RuntimeError):
    """Raised when secure OS keyring storage is unavailable and plaintext was not opted into."""


def _normalize_provider_key(provider_key: str) -> str:
    cleaned = str(provider_key or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        raise ValueError("provider_key must be non-empty")
    return cleaned


def keyring_marker_for(provider_key: str) -> str:
    """Return the non-secret config.toml sentinel referring to the OS keyring entry."""
    return f"{KEYRING_SENTINEL_PREFIX}{_normalize_provider_key(provider_key)}"


def is_keyring_marker(value: object) -> bool:
    return isinstance(value, str) and value.strip().startswith(KEYRING_SENTINEL_PREFIX)


def _resolve_backend(keyring_backend: Any | None) -> Any:
    if keyring_backend is not None:
        return keyring_backend
    import keyring

    return keyring.get_keyring()


def _is_usable_keyring_backend(backend: Any) -> bool:
    if backend is None:
        return False
    # Accept explicitly injected test/in-memory stores that expose get/set/delete
    # as well as secure OS keyring backends (Keychain, SecretService, WinVault).
    if getattr(backend, "_is_in_memory_provider_keyring", False):
        return True
    return is_secure_keyring_backend(backend)


class InMemoryProviderKeyring:
    """Deterministic in-memory keyring backend for unit tests (never persists to disk)."""

    _is_in_memory_provider_keyring = True

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self._store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self._store:
            raise KeyError(username)
        del self._store[(service, username)]


@dataclass(frozen=True, slots=True)
class ProviderApiKeySaveResult:
    """Outcome of persisting a direct provider API key."""

    provider_key: str
    storage: str  # "keyring" or "plaintext_opt_in"
    config_value: str


def save_provider_api_key(
    provider_key: str,
    api_key: str,
    *,
    keyring_backend: Any | None = None,
    allow_plaintext_fallback: bool = False,
) -> ProviderApiKeySaveResult:
    """Store a direct provider API key in the OS keyring by default (ADR-425).

    Args:
        provider_key: Canonical provider key (e.g., ``"deepseek"``, ``"openai"``).
        api_key: Secret API key value (must be non-blank).
        keyring_backend: Optional injected keyring backend for tests.
        allow_plaintext_fallback: Explicit opt-in required to return plaintext for
            ``config.toml`` if no secure OS keyring is available.

    Returns:
        ``ProviderApiKeySaveResult`` containing ``storage`` and the safe value to
        write into ``config.toml`` (``keyring:<provider>`` when stored in keyring).

    Raises:
        ValueError: If ``api_key`` is blank.
        ProviderKeyringUnavailableError: If no secure keyring backend is available
            and ``allow_plaintext_fallback`` is ``False``.
    """
    norm = _normalize_provider_key(provider_key)
    secret = str(api_key or "").strip()
    if not secret:
        raise ValueError("api_key must be non-empty")

    backend: Any | None = None
    try:
        backend = _resolve_backend(keyring_backend)
    except Exception:
        backend = None

    if _is_usable_keyring_backend(backend):
        try:
            backend.set_password(PROVIDER_KEYRING_SERVICE, f"provider:{norm}", secret)
            return ProviderApiKeySaveResult(
                provider_key=norm,
                storage="keyring",
                config_value=keyring_marker_for(norm),
            )
        except Exception as exc:
            if not allow_plaintext_fallback:
                raise ProviderKeyringUnavailableError(
                    f"Failed to store {norm} API key in OS keyring; pass allow_plaintext_fallback=True to opt into plaintext config."
                ) from exc

    if allow_plaintext_fallback:
        return ProviderApiKeySaveResult(
            provider_key=norm,
            storage="plaintext_opt_in",
            config_value=secret,
        )
    raise ProviderKeyringUnavailableError(
        f"No secure OS keyring backend available for {norm}; explicit plaintext opt-in is required."
    )


def delete_provider_api_key(
    provider_key: str,
    *,
    keyring_backend: Any | None = None,
) -> bool:
    """Delete a stored provider API key from the OS keyring if present."""
    norm = _normalize_provider_key(provider_key)
    try:
        backend = _resolve_backend(keyring_backend)
    except Exception:
        return False
    if not _is_usable_keyring_backend(backend):
        return False
    try:
        backend.delete_password(PROVIDER_KEYRING_SERVICE, f"provider:{norm}")
        return True
    except Exception:
        return False


def resolve_provider_credential(
    provider_key: str,
    *,
    env_var_names: Sequence[str] = (),
    config_value: object = None,
    env: Mapping[str, str] | None = None,
    keyring_backend: Any | None = None,
) -> tuple[str | None, str]:
    """Resolve a provider API key with precedence: env var -> OS keyring -> config value.

    Returns:
        ``(secret_or_none, source_label)`` where ``source_label`` is one of
        ``"env:<VAR>"``, ``"keyring"``, ``"config"``, or ``"missing"``.
    """
    norm = _normalize_provider_key(provider_key)
    env_map = os.environ if env is None else env
    for var_name in env_var_names:
        raw_env = env_map.get(var_name)
        if isinstance(raw_env, str) and raw_env.strip():
            return raw_env.strip(), f"env:{var_name}"

    marker_target = norm
    if is_keyring_marker(config_value):
        marker_target = _normalize_provider_key(
            str(config_value).strip()[len(KEYRING_SENTINEL_PREFIX) :]
        )

    try:
        backend = _resolve_backend(keyring_backend)
    except Exception:
        backend = None
    if _is_usable_keyring_backend(backend):
        try:
            kr_val = backend.get_password(
                PROVIDER_KEYRING_SERVICE, f"provider:{marker_target}"
            )
            if isinstance(kr_val, str) and kr_val.strip():
                return kr_val.strip(), "keyring"
        except Exception:
            pass

    if isinstance(config_value, str):
        stripped = config_value.strip()
        if stripped and not is_keyring_marker(stripped) and not stripped.startswith("enc:"):
            return stripped, "config"
    return None, "missing"


@dataclass(frozen=True, slots=True)
class RouteCooldownState:
    """Snapshot of a route's cooldown window after rate-limit or quota failure."""

    route_key: str
    reason: str
    consecutive_failures: int
    available_at: float


class RouteCooldownRegistry:
    """Thread-safe per-route cooldown tracker for 429 / quota-terminal resilience."""

    def __init__(
        self,
        *,
        rate_limit_base_seconds: float = DEFAULT_RATE_LIMIT_BASE_SECONDS,
        rate_limit_max_seconds: float = DEFAULT_RATE_LIMIT_MAX_SECONDS,
        quota_cooldown_seconds: float = DEFAULT_QUOTA_COOLDOWN_SECONDS,
    ) -> None:
        self._base = max(1.0, float(rate_limit_base_seconds))
        self._max = max(self._base, float(rate_limit_max_seconds))
        self._quota = max(1.0, float(quota_cooldown_seconds))
        self._lock = threading.Lock()
        self._states: dict[str, RouteCooldownState] = {}

    def record_rate_limit(
        self,
        route_key: str,
        *,
        retry_after_seconds: float | None = None,
        now: float | None = None,
    ) -> RouteCooldownState:
        """Place ``route_key`` in bounded exponential backoff (or ``Retry-After``)."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            prev = self._states.get(route_key)
            failures = (prev.consecutive_failures + 1) if prev else 1
            if retry_after_seconds is not None and retry_after_seconds > 0:
                delay = min(max(float(retry_after_seconds), 1.0), self._quota)
            else:
                delay = min(self._base * (2 ** (failures - 1)), self._max)
            state = RouteCooldownState(
                route_key=route_key,
                reason="rate_limit",
                consecutive_failures=failures,
                available_at=ts + delay,
            )
            self._states[route_key] = state
            return state

    def record_quota_exhausted(
        self,
        route_key: str,
        *,
        cooldown_seconds: float | None = None,
        now: float | None = None,
    ) -> RouteCooldownState:
        """Place ``route_key`` in extended cooldown after quota/credit exhaustion."""
        ts = time.monotonic() if now is None else float(now)
        delay = (
            self._quota
            if cooldown_seconds is None
            else max(1.0, float(cooldown_seconds))
        )
        with self._lock:
            prev = self._states.get(route_key)
            failures = (prev.consecutive_failures + 1) if prev else 1
            state = RouteCooldownState(
                route_key=route_key,
                reason="quota_exhausted",
                consecutive_failures=failures,
                available_at=ts + delay,
            )
            self._states[route_key] = state
            return state

    def record_success(self, route_key: str) -> None:
        """Clear cooldown and failure count after a successful call."""
        with self._lock:
            self._states.pop(route_key, None)

    def remaining_cooldown_seconds(
        self, route_key: str, *, now: float | None = None
    ) -> float:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            state = self._states.get(route_key)
            if state is None:
                return 0.0
            return max(0.0, state.available_at - ts)

    def is_ready(self, route_key: str, *, now: float | None = None) -> bool:
        return self.remaining_cooldown_seconds(route_key, now=now) <= 0.0

    def select_ready_route(
        self, candidates: Sequence[str], *, now: float | None = None
    ) -> str | None:
        """Return the first candidate route not currently in cooldown."""
        ts = time.monotonic() if now is None else float(now)
        for route in candidates:
            if self.is_ready(route, now=ts):
                return route
        return None

    def next_ready_route_with_wait(
        self, candidates: Sequence[str], *, now: float | None = None
    ) -> tuple[str | None, float]:
        """Return ``(route_key, wait_seconds)`` for the soonest available route."""
        if not candidates:
            return None, 0.0
        ts = time.monotonic() if now is None else float(now)
        best_route = candidates[0]
        best_wait = self.remaining_cooldown_seconds(best_route, now=ts)
        if best_wait <= 0.0:
            return best_route, 0.0
        for route in candidates[1:]:
            wait = self.remaining_cooldown_seconds(route, now=ts)
            if wait <= 0.0:
                return route, 0.0
            if wait < best_wait:
                best_route = route
                best_wait = wait
        return best_route, best_wait


__all__ = [
    "InMemoryProviderKeyring",
    "KEYRING_SENTINEL_PREFIX",
    "PROVIDER_KEYRING_SERVICE",
    "ProviderApiKeySaveResult",
    "ProviderKeyringUnavailableError",
    "RouteCooldownRegistry",
    "RouteCooldownState",
    "delete_provider_api_key",
    "is_keyring_marker",
    "keyring_marker_for",
    "resolve_provider_credential",
    "save_provider_api_key",
]
