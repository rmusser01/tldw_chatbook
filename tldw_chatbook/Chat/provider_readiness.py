"""Provider readiness resolution and nonblocking subscription snapshots for UI."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Optional
from unicodedata import category as unicode_category

# "Valid provider API key" has exactly ONE definition in this codebase --
# PR-T2 Task 7 -- shared with `config.py`'s `_normalize_legacy_provider_
# api_key` (the credential bridge that keeps this module's readiness check
# and the actual spend path from disagreeing about the same config).
#
# The definition lives in `config.py`, NOT here, even though this module
# used it first: `config` is the dependency root nearly every other module
# in this app (including this one) already imports directly, so `config`
# importing FROM `Chat.provider_readiness` inverted the natural layering.
# A first attempt at sharing this check did exactly that (a function-local
# import inside `config.py`) and it reproduced a real cycle -- `config` ->
# `Chat/__init__` -> `server_chat_conversation_service` -> `runtime_policy.
# bootstrap` -> back into `config` -- that broke standalone collection of
# `Tests/RuntimePolicy/` (hidden in a full-suite run only by alphabetical
# import ordering happening to load `config` cleanly first). Importing
# `config` from here instead is the direction every other Chat submodule
# already takes, and cannot cycle back: `config.py`'s own top-level
# imports (`DB.*`, `Utils.*`) never reach into `Chat`.
from ..provider_registry import (  # noqa: F401 - compatibility readiness exports
    ALL_RECORDS,
    KEYLESS_PROVIDER_KEYS,
    PROVIDERS_REQUIRING_API_KEY_KEYS,
    PROVIDERS_REQUIRING_BASE_URL_KEYS,
    default_api_key_env_var,
    normalize_provider_config_key,
)
from ..Provider_Contract import ChatConfigurationError
from .provider_test_evidence import (
    ConfigurationFacet,
    ConfigurationIssueCode,
    ProviderDraftIdentity,
    ProviderReadinessSnapshot,
    ProviderReadinessVerdict,
    ProviderTestEvidence,
    model_facet,
    provider_readiness_verdict,
)

# TASK-26022: readiness label for the borrowed Claude Code credential. The
# token itself is NEVER carried on a readiness record (the call path re-reads
# it); the source string is the AC#5 "which credential is in use" signal.
SUBSCRIPTION_SOURCE = "subscription:claude_code"
OAUTH_SUBSCRIPTION_SOURCE = "subscription:oauth"

# Derived from the registry records (TASK-36946.1); see provider_registry.
#: Providers that dispatch without a credential. Membership is what makes a
#: provider dispatchable at all through the readiness gate (`KNOWN_PROVIDER_
#: KEYS` below), so it must be kept in terms of what `Chat/Chat_Functions.
#: py`'s `API_CALL_HANDLERS` can actually dispatch -- normalized through
#: `provider_config_key`, since that is the only form this module ever sees.
#:
#: `custom_openai_api`, `custom_openai_api_2` and `mlx_lm` are here for
#: exactly that reason (PR-T2 review round 3, finding I2): the dispatch
#: table's own keys are `"custom-openai-api"`, `"custom-openai-api-2"` and
#: `"mlx_lm"` -- verbatim spellings a self-hoster puts in `default_api_
#: endpoint` and which DO dispatch -- but `provider_config_key` normalizes
#: the hyphens to `custom_openai_api`/`custom_openai_api_2`, neither of
#: which is the same key as the `custom`/`custom_2` entries above (those
#: are the `[api_settings.custom]` tables, a different provider row). Left
#: out, all three fell to the "Unknown provider" branch below and a
#: previously-working Run button went permanently disabled with copy that
#: named no remedy.
KNOWN_PROVIDER_KEYS = PROVIDERS_REQUIRING_API_KEY_KEYS | KEYLESS_PROVIDER_KEYS


def is_valid_provider_api_key(value: object) -> bool:
    """Keep the public validator lazy and share config's credential policy."""
    from ..config import is_valid_provider_api_key as validate

    return validate(value)


def is_self_hosted_provider(provider: str | None) -> bool:
    """Whether ``provider`` names a self-hosted endpoint (TASK-34100.5).

    A keyless provider, or any custom endpoint (``custom``, ``custom_2``,
    the ``custom-openai-api`` handler keys, the ``custom-hosted`` engine key
    and a registry ``custom-ep:<slug>`` selection). The app cannot know such
    a server's context window or how long its first token takes.

    Args:
        provider: A provider, execution or selection key.

    Returns:
        True for a self-hosted endpoint.
    """
    key = provider_config_key(provider)
    return key in KEYLESS_PROVIDER_KEYS or key.startswith("custom")

_STRICT_HOSTED_PROVIDER_KEYS = frozenset({"moonshot", "zai"})
#: ADR-179: engine-driven providers whose workspace host is per-account, so
#: no default base URL can ship (``provider_registry`` records carry
#: ``default_base_url=None`` for these). A resolved API key alone must not
#: mark them ready -- the send path (``LLM_Calls/hosted_provider_engine``)
#: raises on a missing base URL -- so readiness blocks with copy naming the
#: workspace URL until one of ``_BASE_URL_SETTING_KEYS`` is configured.
#: ``PROVIDERS_REQUIRING_BASE_URL_KEYS`` (imported above) derives from the
#: records' ``base_url_required`` field.
#: Blocking copy per :data:`PROVIDERS_REQUIRING_BASE_URL_KEYS` entry:
#: (reason, what to set, example value, how the path is handled), from the
#: record's base-URL wording so a new per-account preset needs no edit here
#: (TASK-36946.3).
_BASE_URL_RECOVERY = {
    normalize_provider_config_key(record.key): (
        record.base_url_missing_reason,
        record.base_url_setting,
        record.base_url_example,
        record.base_url_path_note,
    )
    for record in ALL_RECORDS
    if record.base_url_required
}
#: Setting aliases that satisfy :data:`PROVIDERS_REQUIRING_BASE_URL_KEYS`,
#: in the same precedence order ``provider_setup_persistence`` persists
#: endpoint keys (its ``_ENDPOINT_KEY_PRECEDENCE``).
_BASE_URL_SETTING_KEYS = (
    "api_base_url",
    "api_base",
    "base_url",
    "api_url",
    "endpoint",
)
_PROVIDER_KEY_PATTERN = re.compile(r"[a-z0-9_.]+")
_ENV_VAR_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNSAFE_TEXT_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})
_MAX_PROVIDER_CHARS = 256
_MAX_PROVIDER_KEY_CHARS = 128
_MAX_SOURCE_CHARS = 256
_MAX_ENV_VAR_CHARS = 128
_MAX_REASON_CHARS = 128
_MAX_RECOVERY_CHARS = 1024
#: ADR-343: the readiness reason for a ``custom-ep:<slug>`` id whose registry
#: entry is gone (TASK-33002.12).
ENDPOINT_NOT_FOUND_REASON = "Endpoint not found"
STILL_ENCRYPTED_REASON = "Saved API key is still encrypted"
#: TASK-34100.4.1: the one sentence a settings surface that can re-enter or
#: clear the key shows for it (Web Search, Speech & TTS); reuse it rather
#: than rewording. A surface without a clear action keeps the lead-in only.
STILL_ENCRYPTED_REENTER_OR_CLEAR = f"{STILL_ENCRYPTED_REASON} — re-enter or clear it."
_CONFIGURATION_STATE_BY_REASON: dict[
    str, tuple[ConfigurationFacet, ConfigurationIssueCode | None]
] = {
    "Ready": ("configured", None),
    # TASK-26022: subscription-mode states (AC#5). Both blocked states map to
    # credential_missing -- the remedy is external (log in with Claude Code).
    "Ready (Claude subscription)": ("configured", None),
    "Claude subscription credential is expired": ("incomplete", "credential_missing"),
    "No Claude subscription credential found": ("incomplete", "credential_missing"),
    "Checking Claude subscription credential": ("incomplete", "credential_missing"),
    "Select a provider": ("incomplete", "provider_missing"),
    "Missing API key": ("incomplete", "credential_missing"),
    # TASK-34100.4 review round 2 (F-R2-2): the saved key is still `enc:`
    # ciphertext (a locked session, or a key left under an earlier master
    # password). Never sent, never Ready -- even for a provider that needs
    # no key, whose server evidently asks for one.
    STILL_ENCRYPTED_REASON: ("incomplete", "credential_missing"),
    # ADR-179: keyed provider whose per-account workspace host is
    # unconfigured. The credential is present; the endpoint is the missing
    # half, so the structured issue is endpoint_missing, and the blocked
    # record still never retains the credential.
    "Missing workspace URL": ("incomplete", "endpoint_missing"),
    # Same shape for Azure's resource host and Cloudflare's account URL
    # (TASK-33505/33507).
    "Missing resource URL": ("incomplete", "endpoint_missing"),
    "Missing account URL": ("incomplete", "endpoint_missing"),
    "Invalid provider settings": ("incomplete", "invalid_settings"),
    "Unknown provider": ("incomplete", "invalid_settings"),
    ENDPOINT_NOT_FOUND_REASON: ("incomplete", "endpoint_missing"),
}
_PERSISTED_CREDENTIAL_SOURCES = frozenset({"none", "stored", "environment"})
_STILL_ENCRYPTED_RECOVERY = (
    "Re-enter or clear it in Settings > Providers & Models; it was encrypted "
    "with a master password this session does not have."
)


def _validate_safe_text(value: object, *, label: str, max_chars: int) -> None:
    if (
        type(value) is not str
        or not value
        or len(value) > max_chars
        or not value.isprintable()
        or any(
            unicode_category(character) in _UNSAFE_TEXT_CATEGORIES
            for character in value
        )
    ):
        raise ValueError(f"{label} is invalid.")


def safe_provider_label(text: str, fallback: str) -> str:
    """Return ``text`` when ``ProviderReadiness.provider`` can carry it.

    An ADR-343 entry's ``display_name`` is user text the registry accepts
    but the record rejects (a no-break space, a ZWJ emoji, a tab), and a
    rejected record is an unhandled ValueError that kills Settings on open
    (TASK-33002.12), so such a name reads as ``fallback`` instead.

    Args:
        text: Candidate user-facing provider label.
        fallback: Label to use when ``text`` is not carriable.

    Returns:
        ``text`` or ``fallback``.
    """
    try:
        _validate_safe_text(text, label="Provider", max_chars=_MAX_PROVIDER_CHARS)
    except ValueError:
        return fallback
    return text


def _validate_provider_key(provider_key: object) -> None:
    if type(provider_key) is not str:
        raise ValueError("Provider key is invalid.")
    if provider_key and (
        len(provider_key) > _MAX_PROVIDER_KEY_CHARS
        or _PROVIDER_KEY_PATTERN.fullmatch(provider_key) is None
    ):
        raise ValueError("Provider key is invalid.")


def _validate_env_var(env_var: object) -> None:
    if (
        type(env_var) is not str
        or len(env_var) > _MAX_ENV_VAR_CHARS
        or _ENV_VAR_PATTERN.fullmatch(env_var) is None
        or not env_var.isprintable()
        or any(
            unicode_category(character) in _UNSAFE_TEXT_CATEGORIES
            for character in env_var
        )
    ):
        raise ValueError("Environment variable is invalid.")


@dataclass(frozen=True)
class ProviderReadiness:
    """Current readiness state for the selected Chat provider."""

    provider: str
    provider_key: str
    requires_api_key: bool
    ready: bool
    api_key: str | None = field(repr=False)
    api_key_source: str | None
    env_var: str | None
    reason: str
    recovery: str | None

    def __post_init__(self) -> None:
        """Reject legacy boolean states that contradict their structured truth."""
        from ..config import is_valid_provider_api_key

        if type(self.ready) is not bool or type(self.requires_api_key) is not bool:
            raise ValueError("Provider readiness flags are invalid.")
        _validate_safe_text(
            self.provider,
            label="Provider",
            max_chars=_MAX_PROVIDER_CHARS,
        )
        _validate_provider_key(self.provider_key)
        _validate_safe_text(
            self.reason,
            label="Provider reason",
            max_chars=_MAX_REASON_CHARS,
        )
        if self.recovery is not None:
            _validate_safe_text(
                self.recovery,
                label="Provider recovery",
                max_chars=_MAX_RECOVERY_CHARS,
            )
        if self.env_var is not None:
            _validate_env_var(self.env_var)

        structured_state = _CONFIGURATION_STATE_BY_REASON.get(self.reason)
        if structured_state is None:
            raise ValueError("Provider reason is not a supported readiness state.")
        configuration_facet, configuration_issue = structured_state
        if self.ready != (configuration_facet == "configured"):
            raise ValueError("Provider readiness state is inconsistent.")
        if self.ready and self.recovery is not None:
            raise ValueError("Ready provider state is inconsistent.")
        if not self.ready and self.recovery is None:
            raise ValueError("Blocked provider recovery is missing.")
        object.__setattr__(self, "_configuration_facet", configuration_facet)
        object.__setattr__(self, "_configuration_issue", configuration_issue)

        if self.reason == "Select a provider":
            if (
                self.provider != "No provider"
                or self.provider_key
                or self.requires_api_key
                or self.env_var is not None
            ):
                raise ValueError("Provider selection state is inconsistent.")
        elif not self.provider_key:
            raise ValueError("Provider key is required for the selected provider.")
        if self.reason == "Missing API key" and not self.requires_api_key:
            raise ValueError("Keyless provider cannot report a missing API key.")
        if self.reason == "Unknown provider" and not self.requires_api_key:
            raise ValueError("Unknown provider credential state is inconsistent.")

        has_key = self.api_key is not None
        has_source = self.api_key_source is not None
        subscription_source = self.api_key_source in {
            SUBSCRIPTION_SOURCE,
            OAUTH_SUBSCRIPTION_SOURCE,
        }
        # TASK-26022: the subscription source is deliberately key-less -- the
        # borrowed token never rides a readiness record (AC#3); the call path
        # reads the credential file itself.
        if has_key != has_source and not (subscription_source and not has_key):
            raise ValueError("Provider credential source is inconsistent.")
        if not self.ready and (has_key or has_source):
            raise ValueError("Blocked provider cannot retain a credential.")
        if self.ready and self.requires_api_key and not has_source:
            raise ValueError("Ready keyed provider requires a credential source.")
        if has_key:
            if not is_valid_provider_api_key(self.api_key):
                raise ValueError("Provider credential state is invalid.")
            source = self.api_key_source
            assert source is not None
            _validate_safe_text(
                source,
                label="Provider credential source",
                max_chars=_MAX_SOURCE_CHARS,
            )
            if source.startswith("env:"):
                if self.env_var is None or source != f"env:{self.env_var}":
                    raise ValueError("Environment credential source is inconsistent.")
            elif source != f"config:api_settings.{self.provider_key}.api_key":
                raise ValueError("Provider credential source is invalid.")

    @property
    def configuration_facet(self) -> ConfigurationFacet:
        """Compatibility-safe structured view of configuration readiness."""
        return self._configuration_facet

    @property
    def configuration_issue(self) -> ConfigurationIssueCode | None:
        """Return a bounded explanation for an incomplete legacy state."""
        return self._configuration_issue

    @property
    def subscription_status(
        self,
    ) -> Literal["pending", "ready", "expired", "missing"] | None:
        """Expose bounded subscription state for UI copy without credential data."""
        return {
            "Checking Claude subscription credential": "pending",
            "Claude subscription credential is expired": "expired",
            "No Claude subscription credential found": "missing",
            "Ready (Claude subscription)": "ready",
        }.get(self.reason)

    def snapshot(
        self,
        *,
        selected_model: object = "",
        evidence: ProviderTestEvidence | None = None,
        current_identity: ProviderDraftIdentity | None = None,
    ) -> ProviderReadinessSnapshot:
        """Combine legacy configuration readiness with current test evidence."""
        evidence_is_current = bool(
            evidence is not None
            and current_identity is not None
            and evidence.identity == current_identity
            and current_identity.provider_key == self.provider_key
        )
        if evidence is not None and not evidence_is_current:
            endpoint = "changed_since_test"
        else:
            endpoint = evidence.endpoint if evidence is not None else "not_tested"
        return ProviderReadinessSnapshot(
            configuration=self.configuration_facet,
            endpoint=endpoint,
            model=model_facet(
                selected_model,
                endpoint if evidence_is_current else "not_tested",
                evidence.model_ids if evidence_is_current else (),
            ),
            category=evidence.category if evidence_is_current else None,
            configuration_issue=self.configuration_issue,
        )

    def verdict(
        self,
        *,
        selected_model: object = "",
        evidence: ProviderTestEvidence | None = None,
        current_identity: ProviderDraftIdentity | None = None,
    ) -> ProviderReadinessVerdict:
        """Return one structured verdict while preserving legacy properties."""
        return provider_readiness_verdict(
            self.snapshot(
                selected_model=selected_model,
                evidence=evidence,
                current_identity=current_identity,
            )
        )

    @property
    def user_message(self) -> str:
        """User-facing readiness text that never includes secret values."""
        if self.ready:
            if self.requires_api_key:
                source = self.api_key_source or "configured credentials"
                return f"{self.provider} is ready. API key found via {source}."
            return f"{self.provider} is ready. No API key is required."

        if self.recovery:
            return f"{self.provider} is not ready: {self.reason}. {self.recovery}"
        return f"{self.provider} is not ready: {self.reason}."


def provider_config_key(provider: str | None) -> str:
    """Return the normalized key used under ``api_settings``."""
    return normalize_provider_config_key(provider)


def uses_claude_subscription(
    provider: str | None,
    app_config: Mapping[str, object],
    *,
    provider_settings: Mapping[str, object] | None = None,
) -> bool:
    """Whether ``provider``'s readiness reads the Claude subscription credential.

    Only Anthropic with ``[api_settings.anthropic] auth_source =
    "claude_subscription"`` does (TASK-26022 AC#5); the table is the first
    normalised match, as readiness resolves it. Readiness, the mounted
    Personas poll, Settings' saved choice, the first-run listing copy and the
    Anthropic send all ask this, so none can drift (TASK-42478).

    Args:
        provider: Display provider name or key.
        app_config: Loaded app configuration.
        provider_settings: Anthropic's table when the caller already resolved
            it from ``app_config``; looked up when omitted.

    Returns:
        True only for that pair; False otherwise, including for provider
        settings that do not resolve.
    """
    if provider_config_key(provider) != "anthropic":
        return False
    from tldw_chatbook.LLM_Calls.anthropic_subscription import (
        AUTH_SOURCE_SUBSCRIPTION,
        anthropic_auth_source,
    )

    if provider_settings is None:
        from ..config import ProviderSettingsError, provider_settings_for_key

        try:
            provider_settings = provider_settings_for_key(
                app_config.get("api_settings", {}), "anthropic"
            )
        except ProviderSettingsError:
            return False
    return anthropic_auth_source(provider_settings) == AUTH_SOURCE_SUBSCRIPTION


def required_base_url_target(provider: str | None) -> str | None:
    """Name what a provider that ships no base URL needs set (ADR-179).

    Args:
        provider: A provider id or alias.

    Returns:
        E.g. "resource host" for Azure, or None when a default URL ships.
    """
    recovery = _BASE_URL_RECOVERY.get(provider_config_key(provider))
    return recovery[1] if recovery else None


def _requires_api_key(provider_key: str) -> bool:
    """Return True unless the provider is known to work without credentials."""
    return provider_key not in KEYLESS_PROVIDER_KEYS


def _resolved_hosted_api_key(
    provider_key: str,
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
) -> str | None:
    """Validate hosted readiness through the provider's send resolver."""
    if provider_key == "moonshot":
        from tldw_chatbook.LLM_Calls.moonshot import resolve_moonshot_request

        return resolve_moonshot_request(
            app_config=app_config,
            environ=environ,
        ).api_key
    if provider_key == "zai":
        from tldw_chatbook.LLM_Calls.zai import resolve_zai_request

        return resolve_zai_request(
            app_config=app_config,
            environ=environ,
        ).api_key
    return None


def configured_workspace_base_url(
    provider_settings: Mapping[str, object],
) -> str | None:
    """Return the first configured workspace base URL alias, if any.

    Single source of the base-URL setting aliases shared by readiness, the
    hosted-provider engine's settings fallback (ADR-179, Qodo finding 2),
    and the model catalog's engine branch: a URL spelled under any of
    ``_BASE_URL_SETTING_KEYS`` resolves identically on every surface
    (ready gate, send resolution, model discovery), in the precedence order
    ``provider_setup_persistence`` persists endpoint keys.

    Args:
        provider_settings: One provider's ``api_settings.*`` table.

    Returns:
        The first non-empty alias value (stripped), or ``None`` when no
        alias is configured.
    """
    for key in _BASE_URL_SETTING_KEYS:
        value = provider_settings.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _configured_base_url(
    provider_settings: Mapping[str, object],
) -> str | None:
    """Legacy private spelling; delegates to the shared helper above."""
    return configured_workspace_base_url(provider_settings)


def _invalid_settings_readiness(
    provider_name: str,
    provider_key: str,
) -> ProviderReadiness:
    return ProviderReadiness(
        provider=provider_name,
        provider_key=provider_key,
        requires_api_key=_requires_api_key(provider_key),
        ready=False,
        api_key=None,
        api_key_source=None,
        env_var=None,
        reason="Invalid provider settings",
        recovery=(
            f"Replace api_settings.{provider_key} with one valid configuration "
            "table in Advanced Config or config.toml."
        ),
    )


def configured_provider_credential_source(
    provider_settings: Mapping[str, object],
) -> str | None:
    """Return one explicit persisted auth decision, or legacy mode when absent."""

    value = provider_settings.get("credential_source")
    if type(value) is not str:
        return None
    normalized = value.strip().lower()
    return normalized if normalized in _PERSISTED_CREDENTIAL_SOURCES else None


def resolve_provider_credential(
    provider_key: str,
    provider_settings: Mapping[str, object],
    *,
    environ: Mapping[str, str],
) -> tuple[str | None, str | None, str | None]:
    """Resolve the selected credential without overriding an explicit auth mode."""
    from ..config import resolve_provider_api_key as _valid_api_key

    selected_source = configured_provider_credential_source(provider_settings)
    if selected_source == "none":
        return None, None, None

    raw_api_key = provider_settings.get("api_key")
    env_var_value = provider_settings.get("api_key_env_var")
    configured_env_var = (
        env_var_value.strip()
        if isinstance(env_var_value, str) and env_var_value.strip()
        else None
    )
    if (
        selected_source in (None, "stored")
        and isinstance(raw_api_key, str)
        and raw_api_key.strip().lower().startswith("keyring:")
    ):
        from tldw_chatbook.LLM_Calls.provider_credentials_and_cooldown import (
            KEYRING_SENTINEL_PREFIX,
            resolve_provider_credential as resolve_keyring_provider_credential,
        )

        ref_provider = (
            raw_api_key.strip()[len(KEYRING_SENTINEL_PREFIX) :].strip() or provider_key
        )
        resolved_secret, _source_label = resolve_keyring_provider_credential(
            ref_provider,
            config_value=raw_api_key,
            env=environ,
        )
        if resolved_secret:
            return (
                resolved_secret,
                f"config:api_settings.{provider_key}.api_key",
                None,
            )
        if selected_source == "stored":
            return None, None, None
    configured_key = _valid_api_key(raw_api_key)

    if selected_source == "stored":
        if configured_key is None:
            return None, None, None
        return (
            configured_key,
            f"config:api_settings.{provider_key}.api_key",
            None,
        )

    env_var = configured_env_var
    if selected_source is None and env_var is None:
        env_var = default_api_key_env_var(provider_key)
    if selected_source is None and configured_key is not None:
        return (
            configured_key,
            f"config:api_settings.{provider_key}.api_key",
            None,
        )
    env_key = _valid_api_key(environ.get(env_var, "")) if env_var else None
    if env_key is None:
        return None, None, env_var
    return env_key, f"env:{env_var}", env_var


def provider_credential_source(
    provider: str | None,
    app_config: Mapping[str, object],
    *,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Say where a provider's key comes from, whether or not it can send yet.

    Readiness drops the source while a send is impossible -- Azure,
    Cloudflare and Databricks before their base URL is set -- yet the key is
    saved all the same, so Settings says so, offers Clear and lists the
    provider as Configured (TASK-33007.2 AC#2, AC#4).

    Args:
        provider: A provider id or alias; a custom endpoint id has no table.
        app_config: The configuration holding ``api_settings``.
        environ: Environment mapping, injectable for tests.

    Returns:
        ``"config:api_settings.<key>.api_key"``, ``"env:<VAR>"``, or ``None``.
    """
    from ..config import ProviderSettingsError, provider_settings_for_key

    provider_key = provider_config_key((provider or "").strip())
    try:
        _validate_provider_key(provider_key)
        settings = provider_settings_for_key(
            app_config.get("api_settings", {}), provider_key
        )
    except (ValueError, ProviderSettingsError):
        return None
    env = os.environ if environ is None else environ
    return resolve_provider_credential(provider_key, settings, environ=env)[1]


def custom_endpoint_family_readiness(
    family_key: str,
    app_config: Mapping[str, object],
    *,
    environ: Mapping[str, str] | None = None,
    background_credentials: bool = False,
) -> ProviderReadiness:
    """The family readiness an ADR-343 custom endpoint entry rides.

    The family slot's own saved key (``[api_settings.<family>] api_key``) is
    never the entry's credential, so a keyless family blocked only because
    that key is still ``enc:`` ciphertext reads as ready here; the caller
    then applies the entry's own credential rule
    (``custom_endpoint_missing_key_readiness``). TASK-34100.4 review (F3):
    every path that read the family readiness directly -- Settings, the
    Console header, the send gateway, sub-agent routing -- blocked an entry
    with a working key of its own, with recovery naming the wrong page.

    Args:
        family_key: The entry family's readiness key (``llama_cpp`` ...).
        app_config: Loaded app configuration.
        environ: Environment mapping, injectable for deterministic tests.
        background_credentials: Forwarded to ``get_provider_readiness``.

    Returns:
        The family readiness, with only that stranded-credential block lifted.
    """
    family = get_provider_readiness(
        family_key,
        app_config,
        environ=environ,
        background_credentials=background_credentials,
    )
    if (
        not family.ready
        and family.reason == STILL_ENCRYPTED_REASON
        and not family.requires_api_key
    ):
        return replace(family, ready=True, reason="Ready", recovery=None)
    return family


def _custom_endpoint_readiness(
    provider_name: str,
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
    background_credentials: bool,
) -> ProviderReadiness | None:
    """Resolve an ADR-343 ``custom-ep:<slug>`` id through its registry entry.

    A registry id is not an ``api_settings`` key: canonicalized, it becomes
    ``custom_ep:<slug>``, which no readiness record can carry (TASK-33002.12:
    opening Settings on such a default killed the app). Readiness is the
    entry family's readiness plus the entry's own API-key rule, as Console
    decides it; the family record's credential is dropped, since it belongs
    to the family's slot table and never to the entry (the send path resolves
    the entry's own credential).

    Args:
        provider_name: Stripped provider id from the caller.
        app_config: Loaded app configuration holding the registry.
        environ: Environment mapping for credential resolution.
        background_credentials: Forwarded to the family readiness check.

    Returns:
        The entry's readiness, an "Endpoint not found" state for a dangling
        slug, or None when ``provider_name`` is not a registry id.
    """
    # Lazy: the registry imports console_session_settings, which imports this module.
    from .console_session_settings import custom_endpoint_missing_key_readiness
    from .custom_endpoint_registry import (
        CUSTOM_ENDPOINT_ID_PREFIX,
        SLUG_PATTERN,
        canonical_custom_endpoint_id,
        entry_for,
        family_execution_key,
    )

    registry_id = canonical_custom_endpoint_id(provider_name)
    if registry_id is None:
        return None
    entry = entry_for(app_config, registry_id)
    if entry is None:
        # A hand-edited id is echoed only when it is a real slug.
        slug = registry_id.removeprefix(CUSTOM_ENDPOINT_ID_PREFIX)
        return ProviderReadiness(
            provider=(
                registry_id if SLUG_PATTERN.fullmatch(slug) else "Custom endpoint"
            ),
            provider_key="custom",
            requires_api_key=False,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=None,
            reason=ENDPOINT_NOT_FOUND_REASON,
            recovery=(
                "No custom endpoint with that id is saved. Choose another "
                "provider, or recreate the endpoint under Custom endpoints."
            ),
        )
    family_key = family_execution_key(entry.family)
    family = custom_endpoint_family_readiness(
        family_key,
        app_config,
        environ=environ,
        background_credentials=background_credentials,
    )
    if family.ready:
        missing_key = custom_endpoint_missing_key_readiness(entry, family_key, environ)
        if missing_key is not None:
            return missing_key
        # The slot's env var is not the entry's either (the Test row printed it).
        family = replace(family, api_key=None, api_key_source=None, env_var=None)
    return replace(
        family, provider=safe_provider_label(entry.display_name, registry_id)
    )


def get_provider_readiness(
    provider: str | None,
    app_config: Mapping[str, object],
    *,
    environ: Mapping[str, str] | None = None,
    background_credentials: bool = False,
) -> ProviderReadiness:
    """Resolve whether the selected provider has enough credentials to send.

    Args:
        provider: Display provider name from the Chat selector.
        app_config: Loaded app configuration.
        environ: Environment mapping, injectable for deterministic tests.
        background_credentials: Use a nonblocking subscription snapshot for UI
            checks. Send-time callers keep synchronous credential resolution.

    Returns:
        Readiness state. If a key is found, it is returned for call wiring but
        never included in ``user_message``.
    """
    from ..config import (
        ProviderSettingsError,
        is_encrypted_config_value,
        provider_settings_for_key,
    )

    provider_name = (provider or "").strip()
    provider_key = provider_config_key(provider_name)
    env = environ if environ is not None else os.environ

    registry_readiness = _custom_endpoint_readiness(
        provider_name, app_config, env, background_credentials
    )
    if registry_readiness is not None:
        return registry_readiness

    if not provider_name:
        return ProviderReadiness(
            provider="No provider",
            provider_key="",
            requires_api_key=False,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=None,
            reason="Select a provider",
            recovery="Choose a provider and model before sending.",
        )

    try:
        _validate_provider_key(provider_key)
    except ValueError:
        # A hand-edited id no record can carry ("foo:bar", "custom-ep:" with
        # no slug, "CUSTOM-EP:<slug>" -- registry ids are case-sensitive)
        # raised here and killed Settings on open (TASK-33002.12). Report
        # only: the record keeps rejecting the key everywhere else.
        return ProviderReadiness(
            provider=safe_provider_label(provider_name, "Provider"),
            provider_key="unknown",
            requires_api_key=True,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=None,
            reason="Unknown provider",
            recovery="That is not a valid provider id. Choose a supported provider.",
        )

    api_settings = app_config.get("api_settings", {})
    try:
        provider_settings = provider_settings_for_key(api_settings, provider_key)
    except ProviderSettingsError:
        return _invalid_settings_readiness(provider_name, provider_key)

    requires_api_key = _requires_api_key(provider_key)

    # TASK-26022 (AC#5): explicit subscription mode for Anthropic. Reported as
    # its own source so subscription vs API key is visible at a glance; the
    # token never rides the record. Missing/expired blocks with the
    # refresh-in-Claude-Code copy -- never a silent API-key fallback.
    if uses_claude_subscription(
        provider_name, app_config, provider_settings=provider_settings
    ):
        from tldw_chatbook.LLM_Calls.anthropic_subscription import (
            subscription_credential_status,
        )

        subscription_status = subscription_credential_status(
            background=background_credentials
        )
        if subscription_status == "ready":
            return ProviderReadiness(
                provider=provider_name,
                provider_key=provider_key,
                requires_api_key=requires_api_key,
                ready=True,
                api_key=None,
                api_key_source=SUBSCRIPTION_SOURCE,
                env_var=None,
                reason="Ready (Claude subscription)",
                recovery=None,
            )
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=requires_api_key,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=None,
            reason={
                "pending": "Checking Claude subscription credential",
                "expired": "Claude subscription credential is expired",
                "missing": "No Claude subscription credential found",
            }[subscription_status],
            recovery=(
                "Credential check is running in the background."
                if subscription_status == "pending"
                else (
                    "Refresh it in the tool that owns it (log in with Claude Code), "
                    'or set [api_settings.anthropic] auth_source back to "api_key".'
                )
            ),
        )

    if (
        provider_key in {"anthropic", "openai"}
        and str(provider_settings.get("auth_source") or "").strip().lower()
        == "oauth_subscription"
    ):
        from tldw_chatbook.LLM_Calls.oauth_subscriptions import (
            OAuthError,
            OAuthTokenManager,
        )

        try:
            OAuthTokenManager().resolve_access_token(
                provider_key, allow_refresh=not background_credentials
            )
            return ProviderReadiness(
                provider=provider_name,
                provider_key=provider_key,
                requires_api_key=requires_api_key,
                ready=True,
                api_key=None,
                api_key_source=OAUTH_SUBSCRIPTION_SOURCE,
                env_var=None,
                reason="Ready",
                recovery=None,
            )
        except OAuthError:
            return ProviderReadiness(
                provider=provider_name,
                provider_key=provider_key,
                requires_api_key=requires_api_key,
                ready=False,
                api_key=None,
                api_key_source=None,
                env_var=None,
                reason="Missing API key",
                recovery=(
                    f"Sign in with OAuth for {provider_name} or switch auth_source to api_key."
                ),
            )

    if provider_key == "tldw_server":
        from tldw_chatbook.LLM_Calls.tldw_server_gateway import (
            resolve_tldw_server_gateway_connection,
        )

        env_key = env.get("TLDW_API_KEY") if isinstance(env, Mapping) else None
        try:
            conn = resolve_tldw_server_gateway_connection(
                app_config=app_config,
                api_key=env_key or None,
            )
            return ProviderReadiness(
                provider=provider_name,
                provider_key=provider_key,
                requires_api_key=requires_api_key,
                ready=True,
                api_key=conn.secret,
                api_key_source=(
                    "env:TLDW_API_KEY"
                    if env_key
                    else f"config:api_settings.{provider_key}.api_key"
                ),
                env_var="TLDW_API_KEY" if env_key else None,
                reason="Ready",
                recovery=None,
            )
        except ChatConfigurationError as exc:
            is_url_error = "base URL" in str(exc)
            return ProviderReadiness(
                provider=provider_name,
                provider_key=provider_key,
                requires_api_key=requires_api_key,
                ready=False,
                api_key=None,
                api_key_source=None,
                env_var="TLDW_API_KEY",
                reason="Missing resource URL" if is_url_error else "Missing API key",
                recovery=(
                    "Configure [tldw_api] base_url and sign in to tldw_server "
                    "(or set TLDW_API_KEY)."
                ),
            )

    configured_key, configured_source, env_var = resolve_provider_credential(
        provider_key,
        provider_settings,
        environ=env,
    )
    if env_var is not None:
        try:
            _validate_env_var(env_var)
        except ValueError:
            # A hand-edited api_key_env_var no record can carry raised from
            # every return below and killed Settings while it composed.
            return _invalid_settings_readiness(provider_name, provider_key)
    if configured_key and provider_key in _STRICT_HOSTED_PROVIDER_KEYS:
        try:
            configured_key = _resolved_hosted_api_key(provider_key, app_config, env)
        except ChatConfigurationError:
            return _invalid_settings_readiness(provider_name, provider_key)
    # ADR-179: a resolved key is not enough for a provider whose workspace
    # host is per-account -- without an explicit base URL the send path
    # cannot reach any endpoint, so readiness blocks with copy naming the
    # workspace URL instead of reporting a ready state that cannot send.
    if (
        configured_key
        and provider_key in PROVIDERS_REQUIRING_BASE_URL_KEYS
        and _configured_base_url(provider_settings) is None
    ):
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=requires_api_key,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=env_var,
            reason=_BASE_URL_RECOVERY[provider_key][0],
            recovery=(
                f"Set api_base_url to your {provider_name} "
                f"{_BASE_URL_RECOVERY[provider_key][1]} under "
                f"[api_settings.{provider_key}] (for example "
                f"{_BASE_URL_RECOVERY[provider_key][2]}); "
                f"{_BASE_URL_RECOVERY[provider_key][3]}"
            ),
        )
    if configured_key:
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=requires_api_key,
            ready=True,
            api_key=configured_key,
            api_key_source=configured_source,
            env_var=env_var,
            reason="Ready",
            recovery=None,
        )

    # Only a source that reads the saved key can be blocked by it: "none"
    # sends nothing, and "environment" never reads it -- that source falls
    # through to "Missing API key", which names the unset variable (Qodo
    # round, PR #3000).
    if configured_provider_credential_source(provider_settings) in (
        None,
        "stored",
    ) and is_encrypted_config_value(provider_settings.get("api_key")):
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=requires_api_key,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=env_var,
            reason=STILL_ENCRYPTED_REASON,
            recovery=_STILL_ENCRYPTED_RECOVERY,
        )

    if provider_key not in KNOWN_PROVIDER_KEYS and not provider_settings:
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=True,
            ready=False,
            api_key=None,
            api_key_source=None,
            env_var=env_var,
            reason="Unknown provider",
            recovery=f"Choose a supported provider or add api_key under [api_settings.{provider_key}].",
        )

    if not requires_api_key:
        return ProviderReadiness(
            provider=provider_name,
            provider_key=provider_key,
            requires_api_key=False,
            ready=True,
            api_key=None,
            api_key_source=None,
            env_var=env_var,
            reason="Ready",
            recovery=None,
        )

    recovery_target = f"api_key under [api_settings.{provider_key}]"
    if env_var:
        recovery = f"Set {env_var} or add {recovery_target}."
    else:
        recovery = f"Add {recovery_target}."

    return ProviderReadiness(
        provider=provider_name,
        provider_key=provider_key,
        requires_api_key=True,
        ready=False,
        api_key=None,
        api_key_source=None,
        env_var=env_var,
        reason="Missing API key",
        recovery=recovery,
    )


@dataclass(frozen=True)
class ChatApiKeyFieldState:
    """Render + persistence state for the inline Chat-Defaults API-key input."""

    value: str  # masked prefill value; "" when nothing should be shown
    disabled: bool  # True for keyless providers or a locked/encrypted config
    placeholder: str  # hint shown when the box is empty
    can_persist: bool  # whether a user-entered value should be written on save


def chat_api_key_field_state(
    readiness: ProviderReadiness,
    *,
    locked: bool,
) -> ChatApiKeyFieldState:
    """Map provider readiness to the inline API-key field's UI/persistence state.

    Args:
        readiness: Resolved readiness for the currently selected provider.
        locked: True when config encryption is enabled but no session password is
            available (stored values are ciphertext and must not be shown/saved).

    Returns:
        The field state to render and the flag for whether a typed value is savable.
    """
    if not readiness.requires_api_key:
        return ChatApiKeyFieldState(
            value="",
            disabled=True,
            placeholder="No API key needed for this provider.",
            can_persist=False,
        )
    if locked:
        return ChatApiKeyFieldState(
            value="",
            disabled=True,
            placeholder="Unlock config to edit keys.",
            can_persist=False,
        )
    source = readiness.api_key_source or ""
    if source.startswith("config:") and readiness.api_key:
        return ChatApiKeyFieldState(
            value=readiness.api_key,
            disabled=False,
            placeholder="Enter API key",
            can_persist=True,
        )
    if source.startswith("env:") and readiness.env_var:
        return ChatApiKeyFieldState(
            value="",
            disabled=False,
            placeholder=f"Detected from ${readiness.env_var} — leave blank to keep it",
            can_persist=True,
        )
    return ChatApiKeyFieldState(
        value="",
        disabled=False,
        placeholder="Enter your API key to start using this provider",
        can_persist=True,
    )


def chat_api_key_value_to_persist(
    new_value: object,
    field_state: ChatApiKeyFieldState,
) -> str | None:
    """Return the API-key value to persist, or None to skip the write.

    Skips when the field is non-persistable, blank, a placeholder, or unchanged
    from the currently displayed value.

    Args:
        new_value: The raw value typed in the field.
        field_state: The ChatApiKeyFieldState for the selected provider.

    Returns:
        The stripped value to persist, or None to skip the write.
    """
    from ..config import is_valid_provider_api_key

    if not field_state.can_persist:
        return None
    candidate = new_value.strip() if isinstance(new_value, str) else ""
    if not is_valid_provider_api_key(candidate):
        return None
    if candidate == field_state.value:
        return None
    return candidate


def configured_provider_is_ready(provider: str) -> bool:
    """Readiness for a fallback candidate, reusing the Chat check."""
    from tldw_chatbook.config import load_cli_config_and_ensure_existence

    return bool(
        get_provider_readiness(
            provider, load_cli_config_and_ensure_existence()
        ).ready
    )


PROVIDER_API_KEY_MAX_LENGTH = 4096


def validate_navigation_provider_key(value: object) -> str:
    """Normalize and validate one provider key from navigation context.

    Args:
        value: External provider label or key.

    Returns:
        The normalized provider configuration key.

    Raises:
        ValueError: If the provider cannot be represented by the key contract.
    """

    from ..Utils.input_validation import validate_navigation_context_text

    raw_provider = validate_navigation_context_text(
        value,
        name="provider",
        max_length=128,
    )
    provider = provider_config_key(raw_provider)
    allowed = "abcdefghijklmnopqrstuvwxyz0123456789_"
    if (
        not provider
        or not provider[0].isalnum()
        or any(character not in allowed for character in provider)
    ):
        raise ValueError("provider is invalid")
    return provider


def provider_api_key_validation_error(
    api_key: object,
    max_length: int = PROVIDER_API_KEY_MAX_LENGTH,
) -> Optional[str]:
    """Return a validation error for a provider API key, or None when valid.

    Args:
        api_key: User-entered provider API key. Empty values are allowed so
            optional local-key fields can represent "not configured."
        max_length: Maximum allowed key length.

    Returns:
        A user-facing validation error, or None when the value is acceptable.
    """
    from ..config import is_valid_provider_api_key
    from ..Utils.input_validation import sanitize_string, validate_text_input

    key = str(api_key or "")
    if not key:
        return None

    sanitized = sanitize_string(key, max_length=max_length)
    if (
        sanitized != key
        or any(char in key for char in "\r\n\t")
        or not validate_text_input(key, max_length=max_length, allow_html=False)
    ):
        return f"API key must be a single-line value under {max_length} characters."

    if not is_valid_provider_api_key(key):
        return "API key looks like a placeholder; paste a real key."
    return None


def validate_provider_api_key(
    api_key: object,
    max_length: int = PROVIDER_API_KEY_MAX_LENGTH,
) -> bool:
    """Validate provider API-key input without leaking the value.

    Args:
        api_key: User-entered provider API key.
        max_length: Maximum allowed key length.

    Returns:
        True when the value is empty or a usable single-line provider key.
    """
    return provider_api_key_validation_error(api_key, max_length=max_length) is None
