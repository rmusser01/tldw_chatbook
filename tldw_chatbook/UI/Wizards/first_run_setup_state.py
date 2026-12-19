"""Pure state contracts for the first-run setup wizard.

No Textual imports, no I/O — every function is a pure transform over the
in-memory app config, mirroring Chat/console_onboarding_state.py. The wizard
Screen owns rendering and persistence; this module owns every decision.

Note on ``any_provider_configured``: it checks api_key / api_key_env_var
only, never endpoint-URL keys (api_url, api_base_url, ...). See that
function's docstring for the UAT incident that made endpoint-checking
actively wrong -- the shipped config.toml template ships ~12 default
[api_settings.*] endpoint URLs, which made every fresh install look
"configured" and the wizard never auto-offered.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
from unicodedata import category as unicode_category

from tldw_chatbook.Utils.Utils import elide_path_middle

if TYPE_CHECKING:
    from tldw_chatbook.Chat.provider_setup_persistence import ProviderSetupMutation

WIZARD_STATE_SECTION = "first_run"
SETUP_STARTED_KEY = "setup_started"
SETUP_COMPLETED_KEY = "setup_completed"
SETUP_DRAFT_VERSION = 1

DRAFT_VERSION_KEY = "draft_version"
DRAFT_TRACK_KEY = "draft_track"
DRAFT_ACTIVE_STEP_KEY = "active_step_id"
DRAFT_VALUES_KEY = "draft_values"
DRAFT_RESUME_ATTEMPTED_KEY = "resume_attempted"
SETUP_DRAFT_KEYS = (
    DRAFT_VERSION_KEY,
    DRAFT_TRACK_KEY,
    DRAFT_ACTIVE_STEP_KEY,
    DRAFT_VALUES_KEY,
    DRAFT_RESUME_ATTEMPTED_KEY,
)

_MAX_SETUP_DRAFT_FIELDS = 64
_MAX_SETUP_DRAFT_BYTES = 16 * 1024
_MAX_PROVIDER_CHARS = 128
_MAX_ENDPOINT_CHARS = 4096
_MAX_CREDENTIAL_CHARS = 8192
_MAX_IDENTITY_COUNTER = 2**63 - 1
_SECRET_FIELD_TOKENS = ("api_key", "credential", "password", "token", "secret")
_CREDENTIAL_SOURCES = frozenset({"none", "draft", "environment", "stored"})
_ENDPOINT_REQUIRED_PROVIDER_KEYS = frozenset(
    {"custom", "custom_2", "llama_cpp", "local_llamacpp"}
)
_UNSAFE_TEXT_CATEGORIES = frozenset({"Cc", "Cf", "Cs"})
_ENV_VAR_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")

_PLACEHOLDER_MARKERS = ("<", ">")

FirstRunCredentialSource = Literal["none", "draft", "environment", "stored"]
FirstRunSummaryAction = Literal[
    "start_chatting", "review_provider", "explore_home", "review_settings"
]


def is_untouched_default_session(
    session: object,
    messages: object,
    draft: object,
    staged_attachments: object,
) -> bool:
    """Delegate first-run eligibility to Console's canonical pure predicate."""

    from tldw_chatbook.Chat.console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatSession
    from tldw_chatbook.Chat.console_chat_store import (
        is_untouched_default_session as console_session_is_untouched,
    )

    if (
        not isinstance(session, ConsoleChatSession)
        or session.workspace_id != CONSOLE_GLOBAL_WORKSPACE_ID
    ):
        return False
    try:
        return console_session_is_untouched(
            session,
            messages,  # type: ignore[arg-type]
            draft,  # type: ignore[arg-type]
            staged_attachments,  # type: ignore[arg-type]
        )
    except (TypeError, ValueError):
        return False


class _CredentialValueOwner:
    """Provide an in-memory value slot that dataclass serialization cannot see."""

    __slots__ = ("_value",)


@dataclass(frozen=True, slots=True, init=False)
class ProviderCredentialDraft(_CredentialValueOwner):
    """One bounded credential decision whose value is never a dataclass field."""

    source: FirstRunCredentialSource = field(init=False)
    revision: int = field(init=False)

    def __init__(
        self,
        source: FirstRunCredentialSource,
        value: str,
        revision: int = 0,
    ) -> None:
        if type(source) is not str or source not in _CREDENTIAL_SOURCES:
            raise ValueError("Credential source is invalid.")
        if type(revision) is not int or not 0 <= revision <= _MAX_IDENTITY_COUNTER:
            raise ValueError("Credential revision is invalid.")
        if type(value) is not str or len(value) > _MAX_CREDENTIAL_CHARS:
            raise ValueError("Credential value is invalid.")
        if any(
            unicode_category(character) in _UNSAFE_TEXT_CATEGORIES
            for character in value
        ):
            raise ValueError("Credential value is invalid.")
        if source in {"none", "stored"} and value:
            raise ValueError("Credential value conflicts with its source.")
        if source == "environment" and _ENV_VAR_PATTERN.fullmatch(value) is None:
            raise ValueError("Credential environment variable is invalid.")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "_value", value)

    def __getattribute__(self, name: str) -> object:
        if name == "_value":
            raise AttributeError("credential value is memory-only")
        return object.__getattribute__(self, name)

    def __init_subclass__(cls, **kwargs: object) -> None:
        del cls, kwargs
        raise TypeError("ProviderCredentialDraft is sealed.")

    def __copy__(self) -> object:
        raise TypeError("Provider credentials are memory-only.")

    def __deepcopy__(self, memo: object) -> object:
        del memo
        raise TypeError("Provider credentials are memory-only.")

    def __reduce__(self) -> object:
        raise TypeError("Provider credentials are memory-only.")

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError("Provider credentials are memory-only.")


def _credential_value_for_boundary(credential: ProviderCredentialDraft) -> str:
    """Reveal a credential only to the first-run probe/persistence boundaries."""

    if type(credential) is not ProviderCredentialDraft:
        raise ValueError("Credential draft is invalid.")
    return object.__getattribute__(credential, "_value")


@dataclass(frozen=True, slots=True)
class FirstRunProviderDraft:
    """The provider connection staged between Provider and Model."""

    provider: str
    endpoint: str
    credential: ProviderCredentialDraft = field(repr=False)
    discovery_endpoint: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.provider) is not str
            or not self.provider
            or len(self.provider) > _MAX_PROVIDER_CHARS
            or self.provider != self.provider.strip()
            or _contains_unsafe_text(self.provider)
        ):
            raise ValueError("Provider is invalid.")
        if (
            type(self.endpoint) is not str
            or len(self.endpoint) > _MAX_ENDPOINT_CHARS
            or _contains_unsafe_text(self.endpoint)
        ):
            raise ValueError("Endpoint is invalid.")
        if (
            type(self.discovery_endpoint) is not str
            or len(self.discovery_endpoint) > _MAX_ENDPOINT_CHARS
            or _contains_unsafe_text(self.discovery_endpoint)
        ):
            raise ValueError("Discovery endpoint is invalid.")
        if type(self.credential) is not ProviderCredentialDraft:
            raise ValueError("Credential draft is invalid.")


@dataclass(frozen=True, slots=True)
class FirstRunModelDiscoveryKey:
    """Secret-free identity for model discovery against one exact connection."""

    provider_key: str
    connection_identity: tuple[str, str]
    credential_source: FirstRunCredentialSource
    credential_revision: int

    def __post_init__(self) -> None:
        from tldw_chatbook.Chat.provider_test_evidence import ProviderDraftIdentity

        if (
            type(self.credential_revision) is not int
            or not 0 <= self.credential_revision <= _MAX_IDENTITY_COUNTER
        ):
            raise ValueError("Credential revision is invalid.")
        if (
            type(self.credential_source) is not str
            or self.credential_source not in _CREDENTIAL_SOURCES
        ):
            raise ValueError("Credential source is invalid.")
        try:
            ProviderDraftIdentity(
                provider_key=self.provider_key,
                connection_identity=self.connection_identity,
                credential_source=self.credential_source,
                credential_revision=self.credential_revision,
                draft_generation=0,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Model discovery identity is invalid.") from exc


def _contains_unsafe_text(value: str) -> bool:
    return any(
        unicode_category(character) in _UNSAFE_TEXT_CATEGORIES for character in value
    )


def build_first_run_model_discovery_key(
    provider_draft: FirstRunProviderDraft,
) -> FirstRunModelDiscoveryKey:
    """Build a canonical cache/evidence key without reading credential value."""

    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        canonical_connection_identity,
        resolve_provider_endpoint,
    )

    if type(provider_draft) is not FirstRunProviderDraft:
        raise ValueError("Provider draft is invalid.")
    provider_key = _first_run_provider_owner_key(provider_draft.provider)
    endpoint = provider_draft.discovery_endpoint or provider_draft.endpoint
    if not endpoint:
        from tldw_chatbook.Chat.console_provider_endpoints import (
            builtin_provider_endpoint,
        )

        endpoint = builtin_provider_endpoint(provider_key) or ""
    resolution = resolve_provider_endpoint(provider_key, endpoint)
    identity = canonical_connection_identity(provider_key, endpoint)
    if resolution.errors or identity is None:
        raise ValueError("Provider endpoint is invalid.")
    return FirstRunModelDiscoveryKey(
        provider_key=resolution.provider_key,
        connection_identity=identity,
        credential_source=provider_draft.credential.source,
        credential_revision=provider_draft.credential.revision,
    )


def _first_run_provider_owner_key(provider: object) -> str:
    """Return one shared provider owner key without reading configuration."""

    from tldw_chatbook.Chat.provider_setup_persistence import canonical_provider_key

    return canonical_provider_key(provider)


def _validate_first_run_app_config(
    app_config: object, provider: str
) -> Mapping[str, object]:
    """Reject malformed matching provider tables before constructing a write."""

    if type(app_config) is not dict:
        raise TypeError("Application configuration is invalid.")
    api_settings = app_config.get("api_settings")
    if api_settings is None:
        return app_config
    if type(api_settings) is not dict:
        raise TypeError("Provider configuration is invalid.")
    target = _first_run_provider_owner_key(provider)
    for index, (configured_provider, settings) in enumerate(api_settings.items()):
        if index >= 256:
            raise ValueError("Provider configuration is too large.")
        try:
            configured_owner = _first_run_provider_owner_key(configured_provider)
        except ValueError:
            continue
        if configured_owner != target:
            continue
        if type(settings) is not dict:
            raise TypeError("Provider configuration is invalid.")
    return app_config


def _first_run_provider_settings(
    app_config: Mapping[str, object], provider: str
) -> Mapping[str, object]:
    """Return the same owned provider table selected by shared persistence."""

    api_settings = app_config.get("api_settings")
    if type(api_settings) is not dict:
        return {}
    target = _first_run_provider_owner_key(provider)
    exact = api_settings.get(target)
    if type(exact) is dict:
        return exact
    for index, (configured_provider, settings) in enumerate(api_settings.items()):
        if index >= 256:
            raise ValueError("Provider configuration is too large.")
        try:
            configured_owner = _first_run_provider_owner_key(configured_provider)
        except ValueError:
            continue
        if configured_owner == target and type(settings) is dict:
            return settings
    return {}


def resolve_first_run_provider_draft(
    provider_draft: FirstRunProviderDraft,
    app_config: object,
) -> FirstRunProviderDraft:
    """Resolve an untouched endpoint without turning blank into implicit clear."""

    if type(provider_draft) is not FirstRunProviderDraft:
        raise ValueError("Provider draft is invalid.")
    config = _validate_first_run_app_config(app_config, provider_draft.provider)
    endpoint, discovery_endpoint = _resolve_first_run_provider_endpoints(
        provider_draft.provider,
        provider_draft.endpoint,
        config,
    )
    return replace(
        provider_draft,
        endpoint=endpoint,
        discovery_endpoint=discovery_endpoint,
    )


def _resolve_first_run_provider_endpoints(
    provider: str,
    editable_endpoint: str,
    app_config: Mapping[str, object],
) -> tuple[str, str]:
    """Resolve persisted and runtime endpoints without credential state."""

    from tldw_chatbook.Chat.console_provider_endpoints import (
        effective_provider_discovery_endpoint,
        first_configured_endpoint,
    )
    from tldw_chatbook.Chat.provider_setup_persistence import (
        MLX_HOST_PORT_PROVIDER_KEYS,
        mlx_host_port,
        mlx_saved_endpoint,
    )
    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        koboldcpp_route_refusal,
        resolve_provider_endpoint,
    )

    endpoint = editable_endpoint.strip()
    owner_key = _first_run_provider_owner_key(provider)
    provider_settings = _first_run_provider_settings(app_config, provider)
    if owner_key in MLX_HOST_PORT_PROVIDER_KEYS:
        # TASK-41145: MLX-LM's endpoint is its host and port, shown and saved
        # as http://<host>:<port>/v1; its api_url is never read.
        endpoint = mlx_saved_endpoint(
            mlx_host_port(endpoint) if endpoint else provider_settings
        )
    elif not endpoint:
        endpoint = first_configured_endpoint(provider_settings) or ""
    if endpoint and owner_key not in MLX_HOST_PORT_PROVIDER_KEYS:
        resolution = resolve_provider_endpoint(owner_key, endpoint)
        if resolution.errors or resolution.persisted_endpoint is None:
            raise ValueError("Provider endpoint is invalid.")
        if refusal := koboldcpp_route_refusal(owner_key, resolution.chat_url):
            raise ValueError(refusal)
        endpoint = resolution.persisted_endpoint
    if owner_key in _ENDPOINT_REQUIRED_PROVIDER_KEYS:
        if not endpoint:
            raise ValueError("Provider endpoint is required.")
    discovery_endpoint = effective_provider_discovery_endpoint(
        owner_key,
        endpoint or None,
        provider_settings,
    )
    if discovery_endpoint:
        discovery_resolution = resolve_provider_endpoint(owner_key, discovery_endpoint)
        if discovery_resolution.errors or discovery_resolution.chat_url is None:
            raise ValueError("Provider discovery endpoint is invalid.")
        discovery_endpoint = _first_run_discovery_base(
            owner_key, discovery_endpoint, discovery_resolution.chat_url
        )
    return endpoint, discovery_endpoint or ""


def _first_run_discovery_base(owner_key: str, raw: str, chat_url: str) -> str:
    """The endpoint discovery is handed: Google's own API base for Gemini.

    TASK-34100.2 AC#5 (gap-03): Gemini is listed from Google's models.list,
    so it keeps Google's API base, which the generic endpoint contract would
    otherwise rewrite to ``.../v1beta/v1/chat/completions``. Every other
    provider keeps the chat URL it always staged. (AC#4's engine presets get
    their API base from dev's TASK-34100.6 staging,
    ``first_run_model_discovery._first_run_discovery_staged_settings``; review
    v5r2 TE-1 found a second strip here had no effect, so it is gone.)

    Args:
        owner_key: The shared owner key of the provider being set up.
        raw: The validated discovery endpoint before contract rewriting.
        chat_url: The contract's chat URL for ``raw``.

    Returns:
        The discovery endpoint to stage.
    """
    if owner_key == "google":
        return raw.rstrip("/")
    return chat_url


def build_current_first_run_model_discovery_key(
    *,
    provider: object,
    editable_endpoint: object,
    credential_source: object,
    credential_revision: object,
    app_config: object,
) -> FirstRunModelDiscoveryKey:
    """Resolve a current secret-free discovery key for persistence CAS."""

    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        canonical_connection_identity,
    )

    if (
        type(provider) is not str
        or type(editable_endpoint) is not str
        or len(editable_endpoint) > _MAX_ENDPOINT_CHARS
        or _contains_unsafe_text(editable_endpoint)
        or type(credential_source) is not str
        or credential_source not in _CREDENTIAL_SOURCES
        or type(credential_revision) is not int
        or not 0 <= credential_revision <= _MAX_IDENTITY_COUNTER
    ):
        raise ValueError("Provider discovery identity is invalid.")
    config = _validate_first_run_app_config(app_config, provider)
    _, discovery_endpoint = _resolve_first_run_provider_endpoints(
        provider,
        editable_endpoint,
        config,
    )
    provider_key = _first_run_provider_owner_key(provider)
    identity = canonical_connection_identity(provider_key, discovery_endpoint)
    if identity is None:
        raise ValueError("Provider discovery identity is invalid.")
    return FirstRunModelDiscoveryKey(
        provider_key=provider_key,
        connection_identity=identity,
        credential_source=credential_source,
        credential_revision=credential_revision,
    )


def validate_first_run_model_id(model_id: object) -> str:
    """Return one model id the combined provider save writes (TASK-35712).

    The save's own check (``is_writable_model_id``, ``MAX_MODEL_ID_CHARS``),
    not a copy of it: this id feeds the same save Settings does.
    """
    from tldw_chatbook.Chat.provider_setup_persistence import is_writable_model_id

    if type(model_id) is not str:
        raise ValueError("Model is invalid.")
    model = model_id.strip()
    if not is_writable_model_id(model):
        raise ValueError("Model is invalid.")
    return model


#: Local registry records whose chat path cannot stream: KoboldCpp's native
#: ``/api/v1/generate`` handler forces streaming off, so writing it on would
#: record a choice the handler ignores.
_LOCAL_NON_STREAMING_RECORD_KEYS = frozenset({"koboldcpp"})


def _local_streaming_owner_keys() -> frozenset[str]:
    """Owner keys of the local servers setup turns streaming on for.

    TASK-34100.2 AC#10: derived from the provider registry's ``local``
    records (Custom / Custom 2 are the LM Studio-style OpenAI-compatible
    slots), so a local server added to the registry later streams too.
    """
    from tldw_chatbook.provider_registry import ALL_RECORDS

    keys: set[str] = set()
    for record in ALL_RECORDS:
        if (
            record.classification != "local"
            or record.key in _LOCAL_NON_STREAMING_RECORD_KEYS
        ):
            continue
        try:
            keys.add(_first_run_provider_owner_key(record.key))
        except ValueError:
            continue  # a registry record setup cannot own (custom-hosted)
    return frozenset(keys)


#: TASK-34100.2 AC#10: local OpenAI-compatible providers whose setup commit
#: turns streaming on.
FIRST_RUN_LOCAL_STREAMING_PROVIDER_KEYS = _local_streaming_owner_keys()


def build_first_run_provider_commit(
    provider_draft: FirstRunProviderDraft,
    model_id: object,
    app_config: object,
    *,
    credential_only: bool = False,
) -> ProviderSetupMutation:
    """Delegate one validated first-run provider/default commit to its owner.

    ``credential_only`` (TASK-34100.7 AC#1, Model skipped): save the staged
    connection only; ``model_id`` must be "" and ``[chat_defaults]`` stays.
    """

    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import resolve_provider_endpoint
    from tldw_chatbook.Chat.provider_setup_persistence import (
        ProviderSetupDraft,
        ProviderSetupMutation,
        build_provider_setup_mutation,
    )

    if type(provider_draft) is not FirstRunProviderDraft:
        raise ValueError("Provider draft is invalid.")
    config = _validate_first_run_app_config(app_config, provider_draft.provider)
    effective_draft = resolve_first_run_provider_draft(provider_draft, config)
    if credential_only and model_id != "":
        raise ValueError("Model is invalid.")
    model = "" if credential_only else validate_first_run_model_id(model_id)
    if effective_draft.endpoint:
        resolution = resolve_provider_endpoint(
            _first_run_provider_owner_key(effective_draft.provider),
            effective_draft.endpoint,
        )
        if resolution.errors:
            raise ValueError("Provider endpoint is invalid.")

    credential = provider_draft.credential
    credential_value = _credential_value_for_boundary(credential)
    resolved_env_var = None
    # TASK-34100.2 AC#10: a local OpenAI-compatible server streams its first
    # reply (the Custom sections used to ship streaming off).
    streams = (
        _first_run_provider_owner_key(effective_draft.provider)
        in FIRST_RUN_LOCAL_STREAMING_PROVIDER_KEYS
    )

    def shared_draft(source: str) -> ProviderSetupDraft:
        return ProviderSetupDraft(
            provider=effective_draft.provider,
            model=model,
            endpoint=effective_draft.endpoint,
            credential_source=source,
            credential_revision=credential.revision,
            draft_generation=0,
            credential_value=(
                credential_value
                if credential.source == "draft" and credential_value
                else None
            ),
            credential_env_var=(
                credential_value
                if credential.source == "environment"
                else resolved_env_var
                if source == "environment"
                else None
            ),
        )

    if credential.source == "none":
        from tldw_chatbook.Chat.provider_readiness import (
            get_provider_readiness,
            resolve_provider_credential,
        )

        readiness = get_provider_readiness(
            effective_draft.provider, config, background_credentials=True
        )
        key_source = readiness.api_key_source
        if readiness.subscription_status is None:
            _, key_source, resolved_env_var = resolve_provider_credential(
                _first_run_provider_owner_key(effective_draft.provider),
                _first_run_provider_settings(config, effective_draft.provider),
                environ=os.environ,
            )
        if str(key_source or "").startswith("config:"):
            source = "stored"
        elif str(key_source or "").startswith("env:"):
            source = "environment"
        else:
            source = "none"
        mutation = build_provider_setup_mutation(
            shared_draft(source),
            config,
            preserve_credentials=readiness.subscription_status is not None,
            record_environment_credentials=not credential_only,
            enable_streaming=streams,
            credential_only=credential_only,
        )
    else:
        # TASK-34100.6 AC#6 (coverage-08): every other exported key is recorded
        # by its variable's name (api_key_env_var) in the same write -- no
        # secret and no credential_source (review v3r1, R1-04).
        mutation = build_provider_setup_mutation(
            shared_draft(
                "none"
                if credential.source == "draft" and not credential_value
                else credential.source
            ),
            config,
            record_environment_credentials=not credential_only,
            enable_streaming=streams,
            credential_only=credential_only,
        )
    if type(mutation) is not ProviderSetupMutation:
        raise ValueError("Provider setup mutation is invalid.")
    return mutation


#: TASK-21143 (UAT S-1/M-2/N-7): how the last model-discovery probe for the
#: CURRENT provider identity ended. "" means no failure is known — either
#: the probe succeeded, never ran, or its identity was superseded (the
#: wizard's existing per-discovery-key invalidation guarantees staleness
#: never reaches these values).
PROVIDER_PROBE_NONE = ""
PROVIDER_PROBE_AUTH = "authentication"
PROVIDER_PROBE_CONNECTION = "connection"
#: TASK-33008 (capture 06a): the server refused a check that carried no key.
#: Nothing was rejected; the server wants a key and none was set.
PROVIDER_PROBE_KEY_REQUIRED = "key_required"
#: TASK-34100.6 review round 2 (R2-02): the server answered, with an HTTP
#: error (429, 5xx, ...) -- a failure, but never 'couldn't be reached'.
PROVIDER_PROBE_SERVER_ERROR = "server_error"
#: Review round 2 (found live, g6-r2fix/41): the server answered, but over
#: the wrong transport -- plain HTTP at an https:// address, or a
#: certificate that isn't trusted. Failures, never 'couldn't be reached'.
PROVIDER_PROBE_PLAIN_HTTP = "plain_http"
PROVIDER_PROBE_CERTIFICATE = "certificate"
#: Model's transport categories (first_run_model_discovery) -> the above.
_TRANSPORT_PROBE_FAILURES = {
    "plain HTTP": PROVIDER_PROBE_PLAIN_HTTP,
    "untrusted certificate": PROVIDER_PROBE_CERTIFICATE,
}


def classify_discovery_failure(
    discovery_state: str, failure_category: str, *, key_sent: bool = True
) -> str:
    """Collapse a discovery UI outcome into the trust-chain's states.

    Args:
        discovery_state: The model step's discovery state string
            ("available", "connection_failed", "listing_unavailable", ...).
        failure_category: The human category rendered with a failure
            ("authentication", "connection error", "request failed", ...).
        key_sent: Whether the check carried a key (see
            ``discovery_sends_a_key``).

    Returns:
        PROVIDER_PROBE_AUTH for a key the server refused,
        PROVIDER_PROBE_KEY_REQUIRED for a refusal when no key was sent,
        PROVIDER_PROBE_SERVER_ERROR for an HTTP error answer ("HTTP 503"),
        PROVIDER_PROBE_PLAIN_HTTP / PROVIDER_PROBE_CERTIFICATE for a server
        that answered over the wrong transport,
        PROVIDER_PROBE_CONNECTION for any other failed probe, and
        PROVIDER_PROBE_NONE when discovery did not fail (including
        "listing_unavailable", which is a provider capability, not an
        error in the user's setup).
    """
    if discovery_state != "connection_failed":
        return PROVIDER_PROBE_NONE
    if failure_category == "authentication":
        return PROVIDER_PROBE_AUTH if key_sent else PROVIDER_PROBE_KEY_REQUIRED
    if failure_category.startswith("HTTP "):
        return PROVIDER_PROBE_SERVER_ERROR
    return _TRANSPORT_PROBE_FAILURES.get(failure_category, PROVIDER_PROBE_CONNECTION)


def discovery_sends_a_key(provider_draft: object) -> bool:
    """Whether model discovery for ``provider_draft`` carries a key.

    The same rule as ``_first_run_discovery_staged_settings``: source "none",
    or a typed draft with no text, sends an empty key. Without a draft the
    answer is unknown and counts as sent, so the copy stays the rejected-key
    wording it always was.
    """
    if type(provider_draft) is not FirstRunProviderDraft:
        return True
    credential = provider_draft.credential
    if credential.source == "draft":
        return bool(_credential_value_for_boundary(credential))
    return credential.source != "none"


class ProbeFailureCopy(NamedTuple):
    """What each surface says about one failed check ({display}: the provider)."""

    model_line: str  # the Model step's status line
    provider_line: str  # the Provider step's status while its Next is allowed
    confirm: str  # the Model step's Next asks this before it moves on
    provider_notice: str  # pinned on Provider when you come back to it
    summary_detail: str  # the Summary's Provider row


PROBE_FAILURE_COPY: dict[str, ProbeFailureCopy] = {
    PROVIDER_PROBE_AUTH: ProbeFailureCopy(
        "Authentication failed — this API key was rejected. Go Back to fix it, "
        "or enter a model ID below.",
        "{display} rejected this API key. Update it, or continue anyway.",
        "The API key failed an authentication check, so this model setup is "
        "unverified. Continue anyway?",
        "The last connection check failed: this API key was rejected. Update "
        "it, or continue anyway.",
        "saved, but the key failed an authentication check",
    ),
    PROVIDER_PROBE_KEY_REQUIRED: ProbeFailureCopy(
        "{display} needs an API key and none was set. Go Back to add one, or "
        "enter a model ID below.",
        "{display} needs an API key and none was set. Add one under "
        "Authentication, or continue anyway.",
        "The server needs an API key and none was set, so this model setup is "
        "unverified. Continue anyway?",
        "The last connection check failed: the server needs an API key and "
        "none was set. Add one under Authentication, or continue anyway.",
        "saved, but the server needs an API key and none was set",
    ),
    PROVIDER_PROBE_CONNECTION: ProbeFailureCopy(
        "",  # the Model step names the server it could not reach
        "Couldn't discover models for {display}. You can continue anyway.",
        "The server couldn't be reached, so this model setup is unverified. "
        "Continue anyway?",
        "The last connection check couldn't reach the server. Check it's "
        "running, or continue anyway.",
        "saved, but the server couldn't be reached when models were checked",
    ),
    # TASK-34100.6 review round 2 (R2-02, g6-r2fix/41): a server that answered
    # is never 'couldn't be reached'; Model's line names it
    # (first_run_model_discovery.connection_failed_text).
    PROVIDER_PROBE_SERVER_ERROR: ProbeFailureCopy(
        "",
        "{display} answered with an error. Check the server, or continue anyway.",
        "The server answered with an error, so this model setup is unverified. "
        "Continue anyway?",
        "The last connection check got an error answer from the server. Check "
        "the server, or continue anyway.",
        "saved, but the server answered with an error when models were checked",
    ),
    PROVIDER_PROBE_PLAIN_HTTP: ProbeFailureCopy(
        "",
        "{display} speaks plain HTTP — use http:// in its address, or continue "
        "anyway.",
        "The server speaks plain HTTP at an https:// address, so this model "
        "setup is unverified. Continue anyway?",
        "The last connection check found a plain-HTTP server — change the "
        "address to http://, or continue anyway.",
        "saved, but the server speaks plain HTTP — its address needs http://",
    ),
    PROVIDER_PROBE_CERTIFICATE: ProbeFailureCopy(
        "",
        "{display}'s certificate isn't trusted — add your CA in Settings ▸ "
        "Network, or continue anyway.",
        "The server's certificate isn't trusted, so this model setup is "
        "unverified. Continue anyway?",
        "The last connection check found a server whose certificate isn't "
        "trusted — add your CA bundle in Settings ▸ Network, or continue anyway.",
        "saved, but the server's certificate isn't trusted",
    ),
}


#: A listing that cannot list (no model list, or a Claude subscription's):
#: the Model step's status line, over its model ID field.
MODEL_LISTING_UNAVAILABLE_LINE = (
    "Model listing unavailable; enter the model ID used by this endpoint."
)
#: The same cause on the Provider step, which has no model ID field (as each
#: ``ProbeFailureCopy`` pairs a ``model_line`` with a ``provider_line``).
PROVIDER_LISTING_UNAVAILABLE_LINE = (
    "Model listing unavailable; you can enter the model ID on the next step."
)
#: The owner's decision of 2026-10-17 (PR #3144, D2): after a 403 to a check
#: that sent no key, each line adds that the server may want a key, where the
#: step's key field is (Provider's Authentication section is below its line;
#: Model has none, so the key is one step Back).
PROVIDER_KEYLESS_REFUSAL_HINT = "If this server needs a key, add one under Authentication."
MODEL_KEYLESS_REFUSAL_HINT = "If this server needs a key, go Back to add one."


#: TASK-34100.6 (review provider-03): Back to a keyed provider whose key a
#: definitive 401 rejected. Next refuses that key there, so the notice never
#: offers to continue anyway as ``PROVIDER_PROBE_AUTH``'s does.
PROVIDER_REFUSED_KEY_NOTICE = (
    "The last connection check failed: this API key was rejected. Update it, "
    "then continue."
)


def probe_failure_copy(probe_failure: str) -> ProbeFailureCopy:
    """Copy for a failed check; an unclassified one reads as a connection failure."""
    return PROBE_FAILURE_COPY.get(
        probe_failure, PROBE_FAILURE_COPY[PROVIDER_PROBE_CONNECTION]
    )


def probe_failure_summary_detail(probe_failure: str) -> str:
    """The summary row's honest wording for a failed probe.

    Args:
        probe_failure: One of the PROVIDER_PROBE_* classifications.

    Returns:
        Human wording for the Provider row's detail, or "" when there is
        no failure to describe.
    """

    copy = PROBE_FAILURE_COPY.get(probe_failure)
    return copy.summary_detail if copy else ""


def probe_failure_confirm_text(probe_failure: str) -> str:
    """Model's 'Continue anyway?' question for a known failure, or ""."""
    copy = PROBE_FAILURE_COPY.get(probe_failure)
    return copy.confirm if copy else ""


def probe_failure_return_notice(probe_failure: str) -> str:
    """The notice Provider shows on Back after a failed check, or ""."""
    copy = PROBE_FAILURE_COPY.get(probe_failure)
    return copy.provider_notice if copy else ""


def apply_probe_failure_to_summary_rows(
    rows: tuple["SummaryRow", ...], probe_failure: str
) -> tuple["SummaryRow", ...]:
    """Overlay a known probe failure onto the config-derived summary rows.

    ``build_summary_rows`` reads the config file, and a saved-but-broken
    key is indistinguishable from a working one there — exactly the UAT
    S-1 incident where the summary said "✓ Provider" minutes after the
    probe got a 401. The overlay downgrades the Provider row to
    ROW_ATTENTION with the failure spelled out; rows the config already
    marks unconfigured are left alone (their message is more specific).
    """
    if not probe_failure:
        return rows
    detail = probe_failure_summary_detail(probe_failure)
    return tuple(
        replace(row, state=ROW_ATTENTION, detail=detail)
        if row.label == "Provider" and row.state == ROW_CONFIGURED
        else row
        for row in rows
    )


def middle_truncate_path(path_text: str, max_chars: int) -> str:
    """Middle-truncate a filesystem path for one-line display (UAT S-4).

    The summary's config path used to hard-wrap mid-character across two
    lines. Keeps the start (which disambiguates the profile root) and the
    tail (the filename users recognize), joining with a single ellipsis.

    Tier-2 review S21 [D4]: this was a re-roll of
    ``Utils.Utils.elide_path_middle`` that had drifted into the exact
    failure that helper's docstring says it exists to prevent. A plain
    midpoint split eats into the BASENAME::

        middle_truncate_path(".../config_for_my_work_profile.toml", 40)
            -> '/Users/macbook-dev/…my_work_profile.toml'
        elide_path_middle(".../config_for_my_work_profile.toml", 40)
            -> '/Users/m…config_for_my_work_profile.toml'

    -- on the Summary screen, whose entire job is an honest read-back of
    what landed on disk. Delegated rather than deleted so the one caller
    keeps the UAT-S-4 name and the ``max_chars`` floor.

    Args:
        path_text: The path to display.
        max_chars: Display budget in cells; floored at 8.

    Returns:
        ``path_text`` unchanged when it fits, else an elided string of at
        most ``max_chars`` characters that keeps the filename intact.
    """
    return elide_path_middle(path_text, max(max_chars, 8))


def build_first_run_summary_actions(
    *,
    provider_configured: bool,
    model_configured: bool,
    provider_probe_failed: bool = False,
) -> tuple[FirstRunSummaryAction, FirstRunSummaryAction, FirstRunSummaryAction]:
    """Return the exact primary, secondary, and tertiary summary hierarchy.

    TASK-21143: ``provider_probe_failed`` covers the saved-but-broken case
    (UAT S-1) — "configured" means written to disk, never "working", so a
    key that failed its authentication probe still counted as configured
    and the ``review_provider`` primary this function already had was
    unreachable exactly when it mattered most.
    """

    if type(provider_configured) is not bool or type(model_configured) is not bool:
        raise ValueError("Summary readiness must use booleans.")
    if type(provider_probe_failed) is not bool:
        raise ValueError("Summary probe state must use booleans.")
    primary: FirstRunSummaryAction = (
        "start_chatting"
        if provider_configured and model_configured and not provider_probe_failed
        else "review_provider"
    )
    return primary, "explore_home", "review_settings"


def coerce_wizard_flag(raw: Any) -> bool:
    """Tolerantly parse a persisted wizard flag.

    Args:
        raw: Whatever the TOML loader produced for the key.

    Returns:
        True only for bool True, int 1, or the string "true" (case-insensitive).
    """
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw == 1
    if isinstance(raw, str):
        return raw.strip().lower() == "true"
    return False


def _is_real_secret(value: Any) -> bool:
    """A non-empty string that is not a generic template placeholder."""
    if not isinstance(value, str) or not value.strip():
        return False
    stripped = value.strip()
    return not (
        stripped.startswith(_PLACEHOLDER_MARKERS[0])
        and stripped.endswith(_PLACEHOLDER_MARKERS[1])
    )


def _is_real_provider_api_key(value: Any) -> bool:
    """Return the shared canonical provider-credential validity decision."""
    from tldw_chatbook.config import is_valid_provider_api_key

    return is_valid_provider_api_key(value)


def any_provider_configured(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Return True when any provider has a real, user-supplied credential.

    Walks the NESTED ``app_config["api_settings"]`` dict. Do not replace this
    with config.get_detected_api_providers(): that helper matches
    "api_settings.<p>" as a top-level key and always returns [].

    Deliberately does NOT check endpoint-URL keys (api_url, api_base_url,
    etc.). UAT incident: the shipped config.toml template (config.py's
    CONFIG_TOML_CONTENT) pre-populates roughly a dozen [api_settings.*]
    blocks with default local-server endpoint URLs -- llama.cpp
    http://localhost:8080, Ollama, vLLM, the HuggingFace router, and more --
    on EVERY fresh install, none of them entered by the user. Counting those
    template defaults as "configured" made a truly fresh install
    indistinguishable from an already-configured one, so the wizard never
    auto-offered in the real app (confirmed live via tmux UAT; every
    existing unit test used a synthetic config and missed it because none
    reproduced the template's baked-in endpoint defaults).

    Consequence accepted deliberately: a user who has hand-configured a
    local endpoint only (no API key at all) will still get exactly ONE
    auto-offer of the wizard. Skipping it persists ``setup_completed``, so
    it never re-offers -- the same one-time-then-never-again behavior the
    upgrader path already relies on.
    """
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return False
    for settings in api_settings.values():
        if not isinstance(settings, Mapping):
            continue
        if _is_real_provider_api_key(settings.get("api_key")):
            return True
        env_var = settings.get("api_key_env_var")
        if (
            isinstance(env_var, str)
            and env_var.strip()
            and _is_real_provider_api_key(environ.get(env_var.strip()))
        ):
            return True
    return False


def _wizard_flag(app_config: Mapping[str, object], key: str) -> bool:
    section = app_config.get(WIZARD_STATE_SECTION)
    if not isinstance(section, Mapping):
        return False
    return coerce_wizard_flag(section.get(key))


def _api_settings_entry_for_provider(
    app_config: Mapping[str, object], provider_value: str
) -> Mapping[str, object]:
    """The ``api_settings.<key>`` block matching ``provider_value``, or ``{}``.

    ``api_settings`` is always keyed by the raw provider_key form (e.g.
    "openai", "llama_cpp" -- see the ``[api_settings.*]`` headings in
    config.py's ``CONFIG_TOML_CONTENT``), which is also the exact form
    ``ProviderStep._display_value_for`` persists into
    ``chat_defaults.provider``. Comparing case-insensitively is a small
    extra safety margin (costs nothing, and the shipped template's OWN
    default ``chat_defaults.provider = "OpenAI"`` happens to use the
    capitalized display form rather than the wizard's raw-key form --
    matching case-insensitively doesn't change the outcome there, since
    ``[api_settings.openai]`` carries no endpoint field at all, but it keeps
    this helper from silently depending on that particular template detail
    staying inconsistent).
    """
    if not provider_value:
        return {}
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return {}
    target = provider_value.strip().lower()
    for key, settings in api_settings.items():
        if str(key).strip().lower() == target and isinstance(settings, Mapping):
            return settings
    return {}


def _summary_key_counts(
    settings: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """``any_provider_configured``'s per-provider test, under ``credential_source``.

    ``"none"`` counts nothing, ``"stored"`` only the table's key,
    ``"environment"`` only the variable it names; unset, either (the offer
    gate's rule, with no default variable added).
    """
    from tldw_chatbook.Chat.provider_readiness import (
        configured_provider_credential_source,
    )

    source = configured_provider_credential_source(settings)
    if source == "none":
        return False
    if source != "environment" and _is_real_provider_api_key(settings.get("api_key")):
        return True
    if source == "stored":
        return False
    env_var = settings.get("api_key_env_var")
    return (
        isinstance(env_var, str)
        and bool(env_var.strip())
        and _is_real_provider_api_key(environ.get(env_var.strip()))
    )


def provider_summary_configured(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Whether the Summary step's Provider row should read configured (✓).

    Deliberately more permissive than ``any_provider_configured`` (the
    auto-offer gate, used as-is by ``should_offer_wizard``): a real inline
    ``api_key`` or resolved env var counts here exactly as it does there,
    but this row ALSO counts a bare endpoint (``api_url``/``api_base_url``,
    no key at all) for the provider named by ``chat_defaults.provider`` --
    something ``any_provider_configured`` intentionally ignores (see its
    own docstring).

    Why the extra case is needed. The wizard's own one-click "Use this
    server" path (``ProviderStep._on_use_detected`` ->
    ``build_provider_commit``) commits an ``api_url`` with NO ``api_key`` at
    all -- exactly the shape ``any_provider_configured`` was written to
    ignore. Reusing that helper verbatim for this row made the wizard's own
    one-click commit render "no credentials or endpoint" immediately after
    the user finished that exact flow on this exact screen.

    Why not just "any api_settings endpoint is present": the shipped
    config.toml template pre-populates roughly a dozen ``[api_settings.*]``
    blocks with default local-server endpoint URLs (llama.cpp, Ollama,
    vLLM, ...) on every fresh install, none of them touched by the user.
    Blanket-scanning every provider's endpoint would resurrect exactly the
    bug ``any_provider_configured``'s docstring describes, and would ALSO
    leak cross-provider: a user who selects Anthropic and enters no key
    would still see ✓ purely because some OTHER, untouched provider's
    default endpoint (e.g. llama_cpp) happens to sit in the same config.
    Scoping the endpoint check to ONLY the provider named by
    ``chat_defaults.provider`` (which the wizard always writes, in the raw
    provider_key form, whenever ``ProviderStep.commit()`` runs -- see
    ``invalidate_model_for_provider_change``) avoids that leak: the
    template's own default for that key is "OpenAI", a cloud provider whose
    ``[api_settings.openai]`` block carries no endpoint field at all, so an
    untouched template can never accidentally satisfy this check through
    its own baked-in provider value.

    Why also require ``first_run.setup_started``/``setup_completed``: belt
    and suspenders, and the literal "did the wizard actually do this"
    signal -- the wizard sets ``setup_started`` in the live app_config the
    moment it mounts (``FirstRunSetupWizard.on_mount`` ->
    ``_persist_started_flag``), before any step commits anything, and the
    shipped template never ships a ``[first_run]`` section at all. In
    practice this flag is already true for every real Summary render (the
    step cannot be reached before the wizard has mounted), so the
    chat_defaults-keyed scoping above is what actually prevents the
    cross-provider leak; this flag's job is to keep a synthetic/pristine
    ``app_config`` (e.g. a hand-built dict in a unit test, or any future
    caller that evaluates this outside of a live wizard run) from ever
    reading ✓ off endpoint state alone.

    Known limitation, accepted deliberately (same shape
    ``any_provider_configured`` already accepts for its own narrower case):
    a user who reruns the wizard on a config that already has
    ``setup_completed=True`` from a prior full run, then backs out of
    Provider without touching it this time, will still see this row read
    off whatever endpoint survives from that earlier run for whatever
    provider is currently named in ``chat_defaults.provider``.

    Review RR1-01 (TASK-34100.13): unlike the offer gate, a key counts here
    only where the provider's own ``credential_source`` allows it, as
    readiness and the Speech row resolve it. ``credential_source = "stored"``
    with nothing stored read "✓ Provider" off an environment key the send
    never uses, directly above the Speech row's "no OpenAI key is available".
    """
    api_settings = app_config.get("api_settings")
    if isinstance(api_settings, Mapping) and any(
        isinstance(settings, Mapping) and _summary_key_counts(settings, environ)
        for settings in api_settings.values()
    ):
        return True
    if not (
        _wizard_flag(app_config, SETUP_STARTED_KEY)
        or _wizard_flag(app_config, SETUP_COMPLETED_KEY)
    ):
        return False
    provider_value = str(_section(app_config, "chat_defaults").get("provider") or "")
    settings = _api_settings_entry_for_provider(app_config, provider_value)
    return _is_real_secret(settings.get("api_url")) or _is_real_secret(
        settings.get("api_base_url")
    )


def should_offer_wizard(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Auto-offer once: no wizard state keys AND nothing configured."""
    if _wizard_flag(app_config, SETUP_STARTED_KEY):
        return False
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return False
    return not any_provider_configured(app_config, environ)


#: TASK-21147 (UAT E-1): one-time acknowledgement flag for env-key installs.
ENV_KEY_NOTICE_KEY = "env_key_notice_shown"


def env_keys_that_silenced_first_run(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> tuple[str, ...]:
    """Env var names whose keys made a fresh install skip the wizard offer.

    TASK-21147 (UAT E-1): with a provider env var exported — the standard
    developer pattern — a fresh install boots straight to Console with no
    acknowledgement at all: no mention the key was found, no hint the
    setup wizard (voice, tools, key encryption) exists. This names the
    vars so the app can say so exactly once.

    Returns:
        The env var names (deduplicated, config order) to mention, or ()
        when no notice is due: setup was started/completed, the notice was
        already shown, an INLINE config key exists (that user actively
        configured the app), or no env credential is present.
    """
    if _wizard_flag(app_config, SETUP_STARTED_KEY):
        return ()
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return ()
    if _wizard_flag(app_config, ENV_KEY_NOTICE_KEY):
        return ()
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return ()
    names: list[str] = []
    for settings in api_settings.values():
        if not isinstance(settings, Mapping):
            continue
        if _is_real_provider_api_key(settings.get("api_key")):
            return ()
        env_var = settings.get("api_key_env_var")
        if (
            isinstance(env_var, str)
            and env_var.strip()
            and _is_real_provider_api_key(environ.get(env_var.strip()))
        ):
            names.append(env_var.strip())
    return tuple(dict.fromkeys(names))


def should_show_resume_toast(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> bool:
    """Started but never finished: point at Settings, never re-push."""
    return _wizard_flag(app_config, SETUP_STARTED_KEY) and not _wizard_flag(
        app_config, SETUP_COMPLETED_KEY
    )


TRACK_QUICK = "quick"
TRACK_FULL = "full"

STEP_WELCOME = "welcome"
STEP_PROVIDER = "provider"
STEP_MODEL = "model"
STEP_VOICE = "voice"
STEP_RAG = "rag"
STEP_SPEECH = "speech"
STEP_TOOLS = "tools"
#: Retired by TASK-34100.13 (fulltrack-05): the Notes step configured nothing.
#: Kept only so drafts saved at it still resume (see ``_RETIRED_DRAFT_STEPS``).
STEP_NOTES = "notes"
STEP_APPEARANCE = "appearance"
STEP_PROTECT = "protect-keys"
STEP_SUMMARY = "summary"

STEP_TITLES: Mapping[str, str] = {
    STEP_WELCOME: "Welcome",
    STEP_PROVIDER: "Provider",
    STEP_MODEL: "Model",
    STEP_VOICE: "Voice",
    STEP_RAG: "RAG",
    STEP_SPEECH: "Speech",
    STEP_TOOLS: "Tools",
    STEP_APPEARANCE: "Style",
    STEP_PROTECT: "Protect",
    STEP_SUMMARY: "Summary",
}


@dataclass(frozen=True, slots=True)
class SetupProgressItem:
    """One row in the progress tracker for the resolved setup path."""

    step_id: str
    title: str
    state: Literal["active", "complete", "upcoming", "attention", "not_needed", "skipped"]


#: A visited step that had nothing to do (TASK-34100.4: Protect with no key
#: in config.toml). It renders '–', never the ✓ users read as "done and OK".
PROGRESS_NOT_NEEDED = "not_needed"
#: The states of a visited step; their connector draws as travelled.
VISITED_PROGRESS_STATES = frozenset({"complete", "attention", PROGRESS_NOT_NEEDED, "skipped"})
PROGRESS_GLYPHS: Mapping[str, str] = {
    "complete": "✓",
    "attention": "!",
    PROGRESS_NOT_NEEDED: "–",
    "skipped": "–",
}


def progress_glyph(state: str, index: int) -> str:
    """The tracker's number-box text for one step.

    ✓ for a completed step, ! for one that needs attention (TASK-21143), –
    for one that had nothing to do (TASK-34100.4), else the 1-based number.

    Args:
        state: The item's progress state.
        index: The item's 0-based position on the track.

    Returns:
        The glyph or step number to render.
    """
    return PROGRESS_GLYPHS.get(state, str(index + 1))


# TASK-1301: Speech transcription joins the FULL track only, right after RAG
# (both are optional model-setup steps) -- QUICK_TRACK stays byte-identical
# on purpose, see AC#1.
_FULL_TRACK = (
    STEP_WELCOME,
    STEP_PROVIDER,
    STEP_MODEL,
    STEP_VOICE,
    STEP_RAG,
    STEP_SPEECH,
    STEP_TOOLS,
    STEP_APPEARANCE,
    STEP_PROTECT,
    STEP_SUMMARY,
)
_QUICK_TRACK = (
    STEP_WELCOME,
    STEP_PROVIDER,
    STEP_MODEL,
    STEP_VOICE,
    STEP_PROTECT,
    STEP_SUMMARY,
)

_SETUP_DRAFT_FIELD_TYPES: Mapping[str, Mapping[str, type]] = {
    STEP_WELCOME: {"track": str},
    STEP_PROVIDER: {"provider_key": str, "provider_value": str},
    STEP_MODEL: {"model_id": str},
    STEP_VOICE: {
        "endpoint": str,
        "authentication_mode": str,
        "model_id": str,
        "voice_id": str,
        "response_format": str,
        "speed": float,
        "sample_text": str,
        "use_as_default": bool,
        "preset": str,
    },
    STEP_RAG: {"auto_retrieve": bool},
    STEP_SPEECH: {},
    STEP_TOOLS: {},
    STEP_APPEARANCE: {
        "theme": str,
        "startup": str,
        "reduce_motion": bool,
        "ascii_glyphs": bool,
    },
    STEP_PROTECT: {"encryption_enabled": bool},
    STEP_SUMMARY: {},
}


#: TASK-34100.13: steps that left the tracks, mapped to the step a draft
#: saved at them resumes on. Their values are dropped, not rejected, so an
#: upgrade mid-setup keeps every other choice.
_RETIRED_DRAFT_STEPS: Mapping[str, str] = {STEP_NOTES: STEP_APPEARANCE}

#: TASK-34100.13: draft fields whose control left a step (the RAG step's
#: embedding-model picker, the Appearance step's splash-card gallery).
_RETIRED_DRAFT_FIELDS: Mapping[str, frozenset[str]] = {
    STEP_RAG: frozenset({"embedding_model"}),
    STEP_APPEARANCE: frozenset({"splash_card"}),
}


def _without_retired_draft_parts(
    active_step_id: object, values: object
) -> tuple[object, object]:
    """Map a retired active step forward and drop retired steps and fields."""
    if isinstance(active_step_id, str):
        active_step_id = _RETIRED_DRAFT_STEPS.get(active_step_id, active_step_id)
    if not isinstance(values, Mapping):
        return active_step_id, values
    cleaned: dict[object, object] = {}
    for step_id, step_values in values.items():
        if step_id in _RETIRED_DRAFT_STEPS:
            continue
        retired = _RETIRED_DRAFT_FIELDS.get(step_id) if isinstance(step_id, str) else None
        if retired and isinstance(step_values, Mapping):
            step_values = {
                name: value for name, value in step_values.items() if name not in retired
            }
        cleaned[step_id] = step_values
    return active_step_id, cleaned


@dataclass(frozen=True, slots=True)
class SetupDraft:
    """Bounded, non-secret checkpoint for resuming first-run setup."""

    version: int
    track: str
    active_step_id: str
    values: Mapping[str, Mapping[str, object]]
    resume_attempted: bool = False


def _normalized_field_name(name: object) -> str:
    if not isinstance(name, str):
        return ""
    with_word_boundaries = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"[^a-z0-9]+", "_", with_word_boundaries.casefold()).strip("_")


def _contains_secret_field_name(name: object) -> bool:
    normalized = _normalized_field_name(name)
    return any(token in normalized for token in _SECRET_FIELD_TOKENS)


def _canonical_setup_draft_size(payload: Mapping[str, object]) -> int | None:
    try:
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return len(serialized.encode("utf-8"))


def _mapping_contains_secret_key(value: object, seen: set[int] | None = None) -> bool:
    """Inspect nested mapping keys before applying the scalar allowlist."""

    if not isinstance(value, Mapping):
        return False
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return False
    seen.add(identity)
    for key, nested_value in value.items():
        if _contains_secret_field_name(key):
            return True
        if _mapping_contains_secret_key(nested_value, seen):
            return True
    return False


def _validated_setup_draft(
    *,
    version: object,
    track: object,
    active_step_id: object,
    values: object,
    resume_attempted: object,
) -> SetupDraft | None:
    if type(version) is not int or version != SETUP_DRAFT_VERSION:
        return None
    if track not in (TRACK_QUICK, TRACK_FULL):
        return None
    active_step_id, values = _without_retired_draft_parts(active_step_id, values)
    if not isinstance(active_step_id, str):
        return None
    allowed_steps = active_step_ids(str(track), key_entered=True)
    if active_step_id not in allowed_steps:
        return None
    if not isinstance(resume_attempted, bool) or not isinstance(values, Mapping):
        return None

    field_count = 0
    clean_values: dict[str, dict[str, object]] = {}
    for step_id, step_values in values.items():
        if not isinstance(step_id, str) or step_id not in _SETUP_DRAFT_FIELD_TYPES:
            return None
        if step_id not in allowed_steps or not isinstance(step_values, Mapping):
            return None
        allowed_fields = _SETUP_DRAFT_FIELD_TYPES[step_id]
        clean_step: dict[str, object] = {}
        for field_name, value in step_values.items():
            field_count += 1
            if field_count > _MAX_SETUP_DRAFT_FIELDS:
                return None
            if _contains_secret_field_name(field_name):
                return None
            if not isinstance(field_name, str) or field_name not in allowed_fields:
                return None
            if _mapping_contains_secret_key(value):
                return None
            expected_type = allowed_fields[field_name]
            if expected_type is bool:
                if not isinstance(value, bool):
                    return None
            elif not isinstance(value, expected_type) or isinstance(value, bool):
                return None
            if isinstance(value, float) and not math.isfinite(value):
                return None
            clean_step[field_name] = value
        clean_values[step_id] = clean_step

    payload = {
        DRAFT_VERSION_KEY: version,
        DRAFT_TRACK_KEY: track,
        DRAFT_ACTIVE_STEP_KEY: active_step_id,
        DRAFT_VALUES_KEY: clean_values,
        DRAFT_RESUME_ATTEMPTED_KEY: resume_attempted,
    }
    size = _canonical_setup_draft_size(payload)
    if size is None or size > _MAX_SETUP_DRAFT_BYTES:
        return None
    welcome_values = clean_values.get(STEP_WELCOME)
    if welcome_values is not None and welcome_values.get("track") != track:
        return None
    return SetupDraft(
        version=version,
        track=str(track),
        active_step_id=active_step_id,
        values=clean_values,
        resume_attempted=resume_attempted,
    )


def read_setup_draft(app_config: Mapping[str, object]) -> SetupDraft | None:
    """Parse a setup checkpoint defensively; malformed drafts fail closed."""

    try:
        first_run = app_config.get(WIZARD_STATE_SECTION)
        if not isinstance(first_run, Mapping):
            return None
        return _validated_setup_draft(
            version=first_run.get(DRAFT_VERSION_KEY),
            track=first_run.get(DRAFT_TRACK_KEY),
            active_step_id=first_run.get(DRAFT_ACTIVE_STEP_KEY),
            values=first_run.get(DRAFT_VALUES_KEY),
            resume_attempted=first_run.get(DRAFT_RESUME_ATTEMPTED_KEY, False),
        )
    except Exception:
        return None


def setup_draft_checkpoint(
    *,
    track: str,
    active_step_id: str,
    values: Mapping[str, Mapping[str, object]],
    resume_attempted: bool = False,
) -> SetupDraft:
    """Select allowlisted checkpoint fields from completed wizard-step data."""

    clean_values: dict[str, dict[str, object]] = {}
    allowed_steps = set(active_step_ids(track, key_entered=True))
    for step_id, allowed_fields in _SETUP_DRAFT_FIELD_TYPES.items():
        if step_id not in allowed_steps:
            continue
        raw_step = values.get(step_id)
        if not isinstance(raw_step, Mapping):
            continue
        clean_step: dict[str, object] = {}
        for field_name, expected_type in allowed_fields.items():
            value = raw_step.get(field_name)
            if expected_type is bool:
                valid = isinstance(value, bool)
            else:
                valid = isinstance(value, expected_type) and not isinstance(value, bool)
            if valid:
                clean_step[field_name] = value
        if clean_step:
            clean_values[step_id] = clean_step

    draft = _validated_setup_draft(
        version=SETUP_DRAFT_VERSION,
        track=track,
        active_step_id=active_step_id,
        values=clean_values,
        resume_attempted=resume_attempted,
    )
    if draft is None:
        raise ValueError("setup draft checkpoint is invalid")
    return draft


def build_setup_draft_mutation(
    draft: SetupDraft | None,
) -> tuple[dict[str, dict[str, object]], dict[str, tuple[str, ...]]]:
    """Build the isolated first-run set/delete mutation for a checkpoint."""

    if draft is None:
        return {}, {WIZARD_STATE_SECTION: SETUP_DRAFT_KEYS}
    if type(draft) is not SetupDraft:
        raise TypeError("setup draft mutation requires SetupDraft")
    validated = _validated_setup_draft(
        version=draft.version,
        track=draft.track,
        active_step_id=draft.active_step_id,
        values=draft.values,
        resume_attempted=draft.resume_attempted,
    )
    if validated is None:
        raise ValueError("setup draft is invalid")
    return {
        WIZARD_STATE_SECTION: {
            DRAFT_VERSION_KEY: validated.version,
            DRAFT_TRACK_KEY: validated.track,
            DRAFT_ACTIVE_STEP_KEY: validated.active_step_id,
            DRAFT_VALUES_KEY: {
                key: dict(value) for key, value in validated.values.items()
            },
            DRAFT_RESUME_ATTEMPTED_KEY: validated.resume_attempted,
        }
    }, {}


def setup_recovery_action(
    app_config: Mapping[str, object], environ: Mapping[str, str]
) -> Literal["offer", "prompt", "home", "none"]:
    """Choose the single startup action for setup or recovery."""

    if should_offer_wizard(app_config, environ):
        return "offer"
    if _wizard_flag(app_config, SETUP_COMPLETED_KEY):
        return "none"
    if not _wizard_flag(app_config, SETUP_STARTED_KEY):
        return "none"
    draft = read_setup_draft(app_config)
    if draft is None:
        return "none"
    return "home" if draft.resume_attempted else "prompt"


WIZARD_OWNED_SECTIONS = frozenset(
    {
        # TASK-34100.13: no "embedding_config" -- the Search step writes
        # [chat_defaults] rag_auto_retrieve_on_send, the key RAG and Console
        # actually read, and nothing writes the legacy embedding table.
        "chat_defaults",
        "tools",
        # TASK-34100.13: "appearance" for the Appearance step's comfort
        # settings (reduce_motion, ascii_glyphs); no "notes" -- nothing in
        # setup writes it since the Notes step left the Full track.
        "appearance",
        "general",
        # TASK-21146 (UAT H-1): the Summary step records the online
        # model-list consent answer through the exact [model_catalog]
        # contract the Console consent modal writes.
        "model_catalog",
        "splash_screen",
        "transcription",
        # TASK-34100.13 (voice-speech-15): the Speech step's cloud choice
        # points remote Whisper at OpenAI (the key stays the provider's).
        "transcription.remote_whisper",
        "provider_setup.confirmed",
        WIZARD_STATE_SECTION,
    }
)
_API_SETTINGS_PREFIX = "api_settings."


def active_step_ids(track: str, *, key_entered: bool) -> tuple[str, ...]:
    """Resolve the ordered active step ids for a track.

    TASK-21148 (UAT N-6): STEP_PROTECT is always on both tracks. It used
    to join only once a key was entered, which moved the goalposts
    mid-flight — "Step 2 of 5" became "Step 3 of 6" the moment a key was
    typed. A stable total beats a shorter one; the Protect step itself
    renders a nothing-to-do state while no key exists.

    Args:
        track: TRACK_QUICK or TRACK_FULL (anything else falls back to full).
        key_entered: Retained for call-site compatibility; no longer gates
            any step.
    """
    del key_entered
    return _QUICK_TRACK if track == TRACK_QUICK else _FULL_TRACK


def setup_attention_ids(
    wizard_data: Mapping[str, object] | None,
    *,
    probe_failed: bool = False,
    provider_warned: bool = False,
) -> frozenset[str]:
    """Which visited steps must not wear the completion tick.

    TASK-25818: the tracker only downgraded Provider/Model when a probe had
    demonstrably failed, so a step the user walked through WITHOUT
    configuring anything still showed the same ✓ as a finished one. The
    summary screen already told the truth ("✗ Provider — no credentials or
    saved endpoint") while the tracker above it showed five ticks, and the
    tracker is what users read.

    Scoped deliberately to Provider and Model. Skipping voice or key
    encryption is legitimate under the wizard's skip-safe design, so
    flagging those would cry wolf; these two decide whether the product can
    reach a model at all.

    Args:
        wizard_data: Collected per-step values, keyed by step id. A
            non-mapping (or missing step) counts as unconfigured.
        probe_failed: Whether the provider probe demonstrably failed, which
            flags both steps regardless of what was configured.
        provider_warned: Whether Provider's own check ended in a warning
            that never blocks -- an HTTP 403 to the listing (TASK-34100.6
            review v3r1, G6-BV3-03). Flags Provider only: Model's model ID
            is the user's and stays ✓ once set.

    Returns:
        frozenset[str]: Step ids that must render the attention marker
        instead of the completion tick. Empty when both steps are
        configured and no probe failure is known.
    """

    values = wizard_data if isinstance(wizard_data, Mapping) else {}

    def _configured(step_id: str, field: str) -> bool:
        step = values.get(step_id)
        if not isinstance(step, Mapping):
            return False
        return bool(str(step.get(field) or "").strip())

    flagged: set[str] = set()
    if probe_failed:
        flagged.update({STEP_PROVIDER, STEP_MODEL})
    if provider_warned:
        flagged.add(STEP_PROVIDER)
    if not _configured(STEP_PROVIDER, "provider_key"):
        flagged.add(STEP_PROVIDER)
    if not _configured(STEP_MODEL, "model_id"):
        flagged.add(STEP_MODEL)
    return frozenset(flagged)


def setup_not_needed_ids(
    wizard_data: Mapping[str, object] | None,
) -> frozenset[str]:
    """Visited steps that left nothing done, so they wear '–' not ✓.

    TASK-34100.4 (protect-summary-06): Protect with no key in config.toml
    (nothing saved, keys only in environment variables, or a typed key that
    was never saved) used to tick ✓ as if the keys were protected. Review
    round 1 (R1-F7): so did keys kept as plain text, and a session resumed
    past Protect, whose checkpoint keeps only ``encryption_enabled``.

    Args:
        wizard_data: Collected per-step values, keyed by step id.

    Returns:
        ``{STEP_PROTECT}`` unless its record says the keys are encrypted,
        else an empty set.
    """
    from tldw_chatbook.UI.Wizards.first_run_protect_state import PROTECT_UNTICKED

    values = wizard_data if isinstance(wizard_data, Mapping) else {}
    protect = values.get(STEP_PROTECT)
    if not isinstance(protect, Mapping):
        return frozenset()
    kind = protect.get("protect_state")
    if kind in PROTECT_UNTICKED or (
        kind is None and protect.get("encryption_enabled") is False
    ):
        return frozenset({STEP_PROTECT})
    return frozenset()


def setup_skipped_ids(wizard_data: Mapping[str, object] | None) -> frozenset[str]:
    """Steps the user deliberately skipped, shown as "–" rather than "!".

    TASK-34100.6 (review new-provider-01): skipping Provider -- Enter in the
    empty key field, Next with no key, or 'Skip — connect later' -- leaves
    nothing for Model to save either, so both read as skipped.

    Args:
        wizard_data: Collected per-step values, keyed by step id.

    Returns:
        frozenset[str]: Provider and Model when Provider recorded a skip.
    """
    values = wizard_data if isinstance(wizard_data, Mapping) else {}
    provider = values.get(STEP_PROVIDER)
    if isinstance(provider, Mapping) and provider.get("skipped") is True:
        return frozenset({STEP_PROVIDER, STEP_MODEL})
    return frozenset()


def setup_progress_items(
    active_ids: tuple[str, ...],
    current_index: int,
    wizard_data: Mapping[str, object] | None,
    *,
    probe_failed: bool = False,
    provider_warned: bool = False,
) -> tuple[SetupProgressItem, ...]:
    """The tracker rows the container renders, from what each step recorded.

    Args:
        active_ids: The resolved active step ids.
        current_index: The active step's position on that track.
        wizard_data: Collected per-step values, keyed by step id.
        probe_failed: Whether the provider probe demonstrably failed.
        provider_warned: Whether Provider has a nonblocking check warning.

    Returns:
        The rows, with attention ('!') and nothing-to-do ('–') applied.
    """
    return build_setup_progress(
        active_ids,
        current_index,
        attention_ids=setup_attention_ids(
            wizard_data, probe_failed=probe_failed, provider_warned=provider_warned
        ),
        not_needed_ids=setup_not_needed_ids(wizard_data),
        skipped_ids=setup_skipped_ids(wizard_data),
    )


def build_setup_progress(
    active_ids: tuple[str, ...],
    current_index: int,
    attention_ids: frozenset[str] | set[str] = frozenset(),
    not_needed_ids: frozenset[str] | set[str] = frozenset(),
    skipped_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[SetupProgressItem, ...]:
    """Project a resolved setup path into display-ready progress rows.

    TASK-21143 (UAT N-7): a visited step whose probe demonstrably failed
    must not wear the ✓ users read as "this part is OK" — ``attention_ids``
    downgrades those completed steps to the "attention" state (rendered as
    an amber "!"). TASK-34100.4: ``not_needed_ids`` marks completed steps
    that had nothing to do as "not_needed" (rendered '–'); attention wins.
    Only completed steps change: the active step keeps its position marker,
    upcoming steps have nothing to report on yet.
    """

    unknown_ids = tuple(step_id for step_id in active_ids if step_id not in STEP_TITLES)
    if unknown_ids:
        raise ValueError(f"unknown setup step: {unknown_ids[0]}")
    if not active_ids:
        return ()
    active_index = min(max(current_index, 0), len(active_ids) - 1)

    def state_for(index: int, step_id: str) -> str:
        if index < active_index:
            if step_id in skipped_ids:
                return "skipped"
            if step_id in attention_ids:
                return "attention"
            return PROGRESS_NOT_NEEDED if step_id in not_needed_ids else "complete"
        return "active" if index == active_index else "upcoming"

    return tuple(
        SetupProgressItem(
            step_id=step_id,
            title=STEP_TITLES[step_id],
            state=state_for(index, step_id),
        )
        for index, step_id in enumerate(active_ids)
    )


def stored_plaintext_key_present(app_config: Mapping[str, object]) -> bool:
    """Whether a real, unencrypted provider secret already sits on disk.

    Bug-4 fix: ``active_step_ids``'s ``key_entered`` gate previously only
    reflected secrets typed THIS run, so a rerun over a config that already
    has a plaintext key (e.g. hand-edited config.toml, or a completed prior
    run) could never reach Protect Keys without retyping a credential. This
    is the config-derived signal the spec actually wants: any configured
    key, regardless of when it was entered, as long as it is not already
    protected by encryption.

    Args:
        app_config: Loaded app configuration.

    Returns:
        True when at least one ``api_settings.<provider>.api_key`` holds a
        real (non-placeholder) secret AND config encryption is not enabled.
    """
    if coerce_wizard_flag(_section(app_config, "encryption").get("enabled")):
        return False
    api_settings = app_config.get("api_settings")
    if not isinstance(api_settings, Mapping):
        return False
    for settings in api_settings.values():
        if isinstance(settings, Mapping) and _is_real_provider_api_key(
            settings.get("api_key")
        ):
            return True
    return False


def build_provider_commit(
    *, provider_key: str, api_key: str | None, api_url: str | None
) -> dict[str, dict[str, Any]]:
    """Mutation for the provider step. Empty when the key lives in the env."""
    values: dict[str, Any] = {}
    if api_key:
        values["api_key"] = api_key
    if api_url:
        values["api_url"] = api_url
    if not values:
        return {}
    return {f"{_API_SETTINGS_PREFIX}{provider_key}": values}


def build_model_commit(
    *, provider_value: str, model_id: str
) -> dict[str, dict[str, Any]]:
    """Mutation for the model step.

    Args:
        provider_value: The ``chat_defaults.provider`` value the model is
            paired with (whatever form ProviderStep last committed).
        model_id: The chosen default model id.

    Returns:
        The section/value mapping to persist under ``chat_defaults``.
    """
    return {"chat_defaults": {"provider": provider_value, "model": model_id}}


def curated_models_for_provider(
    catalog: Mapping[str, Any], provider_value: str
) -> list[str]:
    """Look up curated fallback models for a provider, in ANY key form.

    ProviderStep persists ``chat_defaults.provider`` as the RAW provider_key
    (e.g. "llama_cpp", "openai") -- matching chat_screen's detected-server
    path -- while the curated ``[providers]`` table in config.toml (surfaced
    via ``config.get_cli_providers_and_models()``) is keyed by human display
    names (e.g. "OpenAI"). A plain ``catalog.get(provider_value)`` would
    silently return [] whenever the two forms disagree even though a
    matching entry exists, so normalize both sides via
    ``provider_readiness.provider_config_key`` before comparing.
    """
    if not provider_value:
        return []
    direct = catalog.get(provider_value)
    if direct:
        return _real_model_ids(direct)
    from tldw_chatbook.Chat.provider_readiness import provider_config_key

    target_key = provider_config_key(provider_value)
    if not target_key:
        return []
    for name, models in catalog.items():
        if provider_config_key(str(name)) == target_key:
            return _real_model_ids(models)
    return []


#: Template placeholders the ``[providers]`` table ships for engines whose
#: models the user names (``Llama_cpp = ["None"]``); never offered as models.
_PLACEHOLDER_MODEL_IDS = frozenset({"none", "null"})


def _real_model_ids(models: Any) -> list[str]:
    """Drop blank and placeholder entries from a curated model list.

    TASK-34100.6 folded defect (a): llama.cpp's shipped ``["None"]`` rendered
    as a pickable 'None (recommended)' model on the Model step.
    """
    return [
        str(model)
        for model in models
        if str(model).strip() and str(model).strip().casefold() not in _PLACEHOLDER_MODEL_IDS
    ]


def build_tools_commit(*, gate_values: Mapping[str, bool]) -> dict[str, dict[str, Any]]:
    """Mutation for the tools step.

    Args:
        gate_values: Mapping of tool gate key to the desired enabled state.
            Callers typically pass only the delta (see
            ``tools_commit_delta``), not every gate.

    Returns:
        The section/value mapping to persist under ``tools``.
    """
    return {"tools": {key: bool(value) for key, value in gate_values.items()}}


def tools_commit_delta(
    *, gate_values: Mapping[str, bool], current_gates: Mapping[str, bool]
) -> dict[str, bool]:
    """Keys whose desired value differs from the currently persisted gate.

    ``current_gates`` should hold the EFFECTIVE value for every key present
    in ``gate_values`` (False when the ``[tools]`` section has no entry for
    it -- the same default ``BuiltinToolProvider``'s own gate check uses).
    A fresh config where every switch starts and stays False therefore
    produces an empty delta (no write), while flipping a previously-True
    gate back to False is still reported -- unlike a naive "only ever
    persist True" filter, which silently drops OFF-transitions on re-run.
    """
    return {
        key: bool(value)
        for key, value in gate_values.items()
        if bool(value) != bool(current_gates.get(key, False))
    }


def build_wizard_state_commit(
    *, started: bool | None = None, completed: bool | None = None
) -> dict[str, dict[str, Any]]:
    """Mutation for the wizard's own progress flags.

    Args:
        started: Set ``first_run.setup_started`` to this value, or omit
            (leave as None) to leave that key out of the commit.
        completed: Set ``first_run.setup_completed`` to this value, or omit
            (leave as None) to leave that key out of the commit.

    Returns:
        The section/value mapping to persist under ``first_run``; empty
        when neither flag was passed.
    """
    values: dict[str, Any] = {}
    if started is not None:
        values[SETUP_STARTED_KEY] = started
    if completed is not None:
        values[SETUP_COMPLETED_KEY] = completed
    return {WIZARD_STATE_SECTION: values} if values else {}


def invalidate_model_for_provider_change(
    commit: dict[str, dict[str, Any]],
    *,
    previous_provider_value: str | None,
    new_provider_value: str,
) -> dict[str, dict[str, Any]]:
    """Supersede a stale model when the committed provider changes.

    Without this, Back-and-switch leaves chat_defaults pairing the new
    provider with the old provider's model.

    Bug-3 fix: ``previous_provider_value`` is compared with ``!=`` against
    an empty-string default rather than gated behind a truthiness check.
    The old ``if previous_provider_value and ...`` guard treated a falsy
    "no previous provider" (``None`` or ``""``) as "nothing to compare",
    which silently skipped the chat_defaults write on a genuinely first-ever
    provider selection (an empty/absent persisted ``chat_defaults.provider``
    is exactly as "different" from a real new provider as any other prior
    provider would be). Callers resolve ``previous_provider_value`` as the
    in-session previous commit if one exists this run, else the PERSISTED
    ``chat_defaults.provider`` (see ``read_wizard_prefill``), so this
    function no longer needs to special-case "no information at all".

    Args:
        commit: The commit built so far (e.g. from ``build_provider_commit``).
        previous_provider_value: The provider ``chat_defaults.provider`` was
            associated with before this commit -- the in-session value if
            this step has already committed once this run, else the
            persisted value (``""`` on a fresh/absent config). ``None`` is
            treated the same as ``""``.
        new_provider_value: The provider value this commit is selecting.

    Returns:
        ``commit`` unchanged when the provider is the same as before;
        otherwise a copy with ``chat_defaults`` set to the new provider and
        an emptied model.
    """
    effective_previous = previous_provider_value or ""
    if effective_previous != new_provider_value:
        merged = dict(commit)
        merged["chat_defaults"] = {"provider": new_provider_value, "model": ""}
        return merged
    return commit


def commit_sections_allowed(section_values: Mapping[str, Mapping[Any, Any]]) -> bool:
    """The invariant oracle: wizard commits touch only wizard-owned sections."""
    for section in section_values:
        if section in WIZARD_OWNED_SECTIONS:
            continue
        if section.startswith(_API_SETTINGS_PREFIX) and len(section) > len(
            _API_SETTINGS_PREFIX
        ):
            continue
        return False
    return True


@dataclass(frozen=True)
class SecretPresence:
    """Whether a provider secret exists — never the secret itself."""

    configured: bool
    inline_configured: bool = False
    env_var: str | None = None
    env_var_set: bool = False
    env_var_declared: bool = False


@dataclass(frozen=True)
class WizardPrefill:
    """Current config values for re-run prefill (no secrets)."""

    provider_value: str = ""
    model_id: str = ""
    default_theme: str = ""
    tool_gates: tuple[tuple[str, bool], ...] = ()
    card_selection: str = ""
    """Persisted ``splash_screen.card_selection`` -- "" when never set.

    Bug-2 fix: AppearanceStep needs this to tell "the user just explicitly
    re-picked Surprise-me over a persisted specific card" (a real reset)
    apart from "nothing was ever configured" (a no-op).
    """


ROW_CONFIGURED = "configured"
ROW_DEFAULT = "default"
ROW_ATTENTION = "attention"

_TEMPLATE_DEFAULT_THEME = "textual-dark"

#: Shipped template defaults that get merged into app_config at load time.
#: Like `_TEMPLATE_DEFAULT_THEME`, their mere presence is not a user choice
#: (task-2724: a Ctrl+N-only walk rendered "✓ Default model — gpt-5.6-terra"
#: beneath "✗ Provider").
_TEMPLATE_DEFAULT_MODEL = "gpt-5.6-terra"


@dataclass(frozen=True)
class SummaryRow:
    """One line of the final summary matrix.

    TASK-1504: three states instead of a boolean --
    ``configured`` (✓, the user set this up), ``default`` (–, untouched and
    fine), ``attention`` (✗, worth acting on). ``ok`` survives as a derived
    convenience so older callers/tests keep working.

    Args:
        label: Row heading shown in the matrix.
        state: One of ROW_CONFIGURED / ROW_DEFAULT / ROW_ATTENTION.
        detail: Optional human explanation rendered after the label.
    """

    label: str
    state: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        """True only for user-configured rows (legacy boolean view)."""
        return self.state == ROW_CONFIGURED

    @property
    def glyph(self) -> str:
        """Matrix glyph: ✓ configured, – default, ✗ attention."""
        return {ROW_CONFIGURED: "✓", ROW_DEFAULT: "–"}.get(self.state, "✗")


def _section(app_config: Mapping[str, object], name: str) -> Mapping[str, object]:
    section = app_config.get(name)
    return section if isinstance(section, Mapping) else {}


def read_provider_secret_presence(
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
    *,
    provider_key: str,
) -> SecretPresence:
    """Resolve whether a provider secret is configured, without ever reading it.

    Falls back to the conventional ``<PROVIDER>_API_KEY`` environment variable
    name (via ``provider_readiness.default_api_key_env_var``, the same
    resolution Chat's own readiness check uses) when ``api_key_env_var`` is
    not explicitly present in ``app_config``. Without this fallback, a wizard
    run before the packaged default config.toml's ``api_key_env_var`` entries
    have been persisted to disk (or any app_config that omits them) could
    never detect an already-exported key -- exactly the first-run scenario
    this step exists for.
    """
    from tldw_chatbook.Chat.provider_readiness import default_api_key_env_var

    settings = _first_run_provider_settings(app_config, provider_key)
    credential_source = settings.get("credential_source")
    explicit_source = (
        credential_source.strip().lower()
        if type(credential_source) is str
        and credential_source.strip().lower() in {"none", "stored", "environment"}
        else None
    )
    env_var_raw = settings.get("api_key_env_var")
    env_var_declared = isinstance(env_var_raw, str) and bool(env_var_raw.strip())
    env_var = (
        env_var_raw.strip()
        if env_var_declared
        else default_api_key_env_var(provider_key)
    )
    env_var_set = bool(env_var and _is_real_provider_api_key(environ.get(env_var)))
    inline = _is_real_provider_api_key(settings.get("api_key"))
    if explicit_source == "none":
        inline = False
        env_var_set = False
    elif explicit_source == "stored":
        env_var_set = False
    elif explicit_source == "environment":
        inline = False
    return SecretPresence(
        configured=inline or env_var_set,
        inline_configured=inline,
        env_var=env_var,
        env_var_set=env_var_set,
        env_var_declared=env_var_declared,
    )


def theme_is_custom(theme: str) -> bool:
    """Whether a saved theme is a choice rather than the template default (or unset)."""
    return bool(theme and theme != _TEMPLATE_DEFAULT_THEME)


def full_config_sections(
    app_config: Mapping[str, object], *names: str
) -> dict[str, dict[str, object]]:
    """Sections a step must read from the full TOML, with mirrored saves on top.

    TASK-34100.13: ``app.app_config`` is ``load_settings()``'s projection. It
    carries no ``[tools]`` or ``[splash_screen]`` table of its own (so a
    re-run after a restart showed every tool switch off and "Surprise me" as
    the card); the full TOML rides along as ``COMPREHENSIVE_CONFIG_RAW``.
    Values the wizard saved this run are mirrored into ``app_config`` and win.

    Args:
        app_config: The app's in-memory config.
        *names: Section names to read.

    Returns:
        ``{name: merged_section}`` for every requested name.
    """
    raw = app_config.get("COMPREHENSIVE_CONFIG_RAW") if isinstance(app_config, Mapping) else None
    raw = raw if isinstance(raw, Mapping) else {}
    view: dict[str, dict[str, object]] = {}
    for name in names:
        merged: dict[str, object] = {}
        for source in (raw.get(name), app_config.get(name)):
            if isinstance(source, Mapping):
                merged.update(source)
        view[name] = merged
    return view


def wizard_config_sections(
    wizard: object, *names: str
) -> dict[str, dict[str, object]]:
    """Sections a step reads: the config file as it is now, under the app's wizard.

    Review F8 (TASK-34100.13): ``COMPREHENSIVE_CONFIG_RAW`` is the TOML as it
    was at launch, and ``app_config``'s own tables are launch-time copies too
    (the MCP hub's gate switches write only the file). A same-session re-run
    after changing a gate in MCP ▸ Tool gates or a setting in Settings ▸
    Splash Screen showed the launch state. Under the app's own wizard
    (``reads_live_config``) a step reads ``load_cli_config_and_ensure_
    existence()``: a warm cache every in-app save refreshes and an external
    edit invalidates. This run's saves are already in it -- the wizard writes
    before it mirrors into ``app_config``. Any other host (a step mounted on
    its own, a test double) reads ``full_config_sections``.

    Args:
        wizard: The step's wizard.
        *names: Section names to read.

    Returns:
        ``{name: section}`` for every requested name.
    """
    app_config = getattr(getattr(wizard, "app_instance", None), "app_config", None)
    app_config = app_config if isinstance(app_config, Mapping) else {}
    if getattr(type(wizard), "reads_live_config", False) is not True:
        return full_config_sections(app_config, *names)
    from tldw_chatbook.config import load_cli_config_and_ensure_existence

    try:
        live = load_cli_config_and_ensure_existence()
    except Exception:  # noqa: BLE001 -- a step must still render
        return full_config_sections(app_config, *names)
    return {
        name: dict(live[name]) if isinstance(live.get(name), Mapping) else {}
        for name in names
    }


def read_wizard_prefill(app_config: Mapping[str, object]) -> WizardPrefill:
    chat_defaults = _section(app_config, "chat_defaults")
    general = _section(app_config, "general")
    tools = _section(app_config, "tools")
    splash_screen = _section(app_config, "splash_screen")
    return WizardPrefill(
        provider_value=str(chat_defaults.get("provider") or ""),
        model_id=str(chat_defaults.get("model") or ""),
        default_theme=str(general.get("default_theme") or ""),
        tool_gates=tuple(
            (str(key), coerce_wizard_flag(value)) for key, value in tools.items()
        ),
        card_selection=str(splash_screen.get("card_selection") or ""),
    )


def _voice_summary_row(app_config: Mapping[str, object]) -> "SummaryRow":
    """TASK-32959: read back what the Voice step saved.

    Only the raw ``[app_tts]`` table counts: the loaded settings back-fill
    ``default_provider = "openai"`` when nothing was saved, which must not
    read as the user's choice. TASK-34100.8 (voice-speech-06): the row names
    service, model and voice -- "OpenAI · tts-1-hd · shimmer". Review round 1:
    it names the voice replies use (an OpenAI-slot endpoint with no
    default_provider IS that voice), names an endpoint saved beside another
    provider's default as extra, and gives the old wizard's unspeakable
    PocketTTS write no tick.
    """
    from tldw_chatbook.UI.Wizards import first_run_voice_prefill as voice_prefill

    saved = voice_prefill.saved_voice_from_config(_section(app_config, "app_tts"))
    if saved is None:
        return SummaryRow("Voice", ROW_DEFAULT, "not set up (optional)")
    if saved.legacy:
        return SummaryRow(
            "Voice", ROW_ATTENTION, voice_prefill.legacy_summary_detail()
        )
    label = voice_prefill.voice_label(saved)
    if saved.other_provider:
        extra = (
            f"; {voice_prefill.service_name(saved.slot_preset, saved.draft.endpoint)}"
            " also saved"
            if saved.slot_preset
            else ""
        )
        return SummaryRow("Voice", ROW_CONFIGURED, f"{label} (default voice){extra}")
    return SummaryRow("Voice", ROW_CONFIGURED, label)


def build_summary_rows(
    app_config: Mapping[str, object],
    environ: Mapping[str, str],
    *,
    rag_deps_installed: bool,
    speech_installed: bool = False,
    speech_runtime_installed: bool = False,
    rag_model: Any = None,
    themes: Mapping[str, Any] | None = None,
    installed_stt: tuple[str, ...] = (),
) -> tuple[SummaryRow, ...]:
    """Build the summary matrix strictly from persisted config.

    TASK-1504 semantics: a row only earns ✓ when the USER configured the
    thing; untouched-but-fine defaults render as – so the matrix never
    claims credit for template values; ✗ marks what deserves action
    (no provider, provider-without-model, plaintext keys).

    Args:
        app_config: The persisted (re-loaded) config mapping.
        environ: Process environment, for env-var key detection.
        rag_deps_installed: Whether the embeddings extras are importable.
        speech_installed: TASK-1301 AC#6 -- whether the managed Parakeet v2
            artifact is currently installed and active. Resolved off-loop by
            the caller (SummaryStep), exactly like ``rag_deps_installed`` --
            this function stays pure/I/O-free. Defaults to False so every
            existing caller that doesn't yet resolve this stays correct
            (an unconfigured/uninstalled row either way).
        speech_runtime_installed: Review Important 4 residual -- whether the
            ``onnx-asr`` runtime extra is importable (same probe the step
            itself gates on: ``Utils.optional_deps.parakeet_onnx_deps_installed``).
            Without this, a config persisted while the extra WAS installed
            (a completed setup) could still read ✓ configured/ready in the
            same run after the extra is removed, even though the step
            itself now says "runtime not installed" -- the two must agree.
            Defaults to False (conservative: unknown runtime state reads as
            not-ready, matching ``speech_installed``'s own default bias).
        rag_model: TASK-34100.13 -- the ``EmbeddingModelFacts`` RAG resolves
            from its active profile (``first_run_rag_state``), resolved off
            the loop by the caller like ``speech_installed``; ``None`` when
            unknown, and the Search row then names only the flag.
        themes: TASK-34100.13 -- the app's registered themes, for the Theme
            row's tone tag ("Nord · dark"); Textual's built-ins otherwise.
        installed_stt: TASK-34100.13 -- the local speech engines whose
            runtime imports (``installed_local_providers()``, resolved by the
            caller), so the Speech row can name one already in use.

    Returns:
        Ordered tuple of SummaryRow for the Summary step to render.
    """
    prefill = read_wizard_prefill(app_config)
    # F2 fix: this row uses provider_summary_configured, NOT
    # any_provider_configured (the auto-offer gate) -- see that function's
    # docstring for why the two deliberately disagree on a bare, wizard-
    # committed endpoint (the one-click "Use this server" path).
    provider_ok = provider_summary_configured(app_config, environ)
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        summarize_tool_surface,
        tool_surface_detail,
    )

    # TASK-34100.5.3: the row names exactly the tools plain Console chat is
    # offered -- the light set, each tool switched on, or the full agent
    # surface -- read from the same config the send reads. TASK-34100.13's
    # fulltrack-02 derivation from all_tool_gates() was folded into this one
    # reading in the rebase onto it (one posture, never two).
    tool_surface = summarize_tool_surface(app_config)
    encryption_on = coerce_wizard_flag(
        _section(app_config, "encryption").get("enabled")
    )
    # TASK-34100.13 (fulltrack-01): built from what RAG and Console read --
    # the auto-retrieve flag and the active profile's embedding model --
    # never from the legacy [embedding_config] default_model_id.
    from tldw_chatbook.UI.Wizards import first_run_rag_state as rag_state

    auto_retrieve = rag_state.read_auto_retrieve(app_config)
    search_detail = rag_state.search_summary_detail(
        auto_retrieve=auto_retrieve,
        facts=rag_model,
        extras_installed=rag_deps_installed,
    )
    # TASK-34100.35: a saved "automatic" runs with or without the extras
    # (keyword search without them), so it is a tick either way.
    rag_row = SummaryRow(
        "Search", ROW_CONFIGURED if auto_retrieve else ROW_DEFAULT, search_detail
    )

    if prefill.model_id and provider_ok:
        model_row = SummaryRow("Default model", ROW_CONFIGURED, prefill.model_id)
    elif provider_ok:
        # A provider without a model is half-finished — worth flagging.
        model_row = SummaryRow("Default model", ROW_ATTENTION, "not selected")
    elif prefill.model_id and prefill.model_id != _TEMPLATE_DEFAULT_MODEL:
        # Typed/selected by the user, but with no provider it cannot take
        # effect — name it honestly without claiming a finished setup.
        model_row = SummaryRow(
            "Default model",
            ROW_DEFAULT,
            f"{prefill.model_id} — takes effect once a provider is connected",
        )
    else:
        # With no provider, whatever sits in chat_defaults.model is the
        # merged template default, not a choice (task-2724).
        model_row = SummaryRow("Default model", ROW_DEFAULT, "not selected")

    custom_theme = theme_is_custom(prefill.default_theme)
    from tldw_chatbook.UI.Wizards import first_run_appearance_state as look

    startup_changed, startup_detail = look.startup_summary(
        _section(app_config, "splash_screen"), _section(app_config, "appearance")
    )

    # TASK-34100.4 AC #5: a line about changing this later names the
    # Settings Encryption card, never a bare category.
    from tldw_chatbook.UI.Wizards.first_run_protect_state import (
        encryption_card_path,
        plaintext_secret_paths,
        stranded_fix_page,
        stranded_secret_paths,
    )

    stranded = () if encryption_on else stranded_secret_paths(app_config)
    if encryption_on:
        encryption_row = SummaryRow(
            "Key encryption",
            ROW_CONFIGURED,
            f"on — change the password or turn it off in {encryption_card_path()}",
        )
    elif stranded:
        # Review v5r1 (R1-4): "off" hid a key stuck under an earlier password;
        # encrypting is refused until it is re-entered or cleared.
        encryption_row = SummaryRow(
            "Key encryption",
            ROW_ATTENTION,
            "off — a saved key is still encrypted with an earlier password and "
            f"can't be read; re-enter or clear it in {stranded_fix_page(stranded)}",
        )
    elif plaintext_secret_paths(app_config):
        # Review round 1 (R1-F1): the same secrets Protect offers to encrypt
        # (a legacy `[API]` key or a custom endpoint's key included).
        encryption_row = SummaryRow(
            "Key encryption",
            ROW_ATTENTION,
            "API keys are stored as plain text — encrypt them in "
            f"{encryption_card_path()}",
        )
    else:
        encryption_row = SummaryRow("Key encryption", ROW_DEFAULT, "off")

    # TASK-1301 AC#6: read PERSISTED transcription config, never transient
    # widget state. "Configured by the wizard" is keyed off provider_id
    # matching the Parakeet ONNX provider specifically -- the shipped
    # [transcription] template always defaults to faster-whisper (or a
    # platform MLX provider) with model "distil-large-v3", which are never
    # blank, so a naive "model_id is set" check would resurrect the exact
    # template-poisoning bug any_provider_configured's own docstring warns
    # about.
    from tldw_chatbook.UI.Wizards.first_run_speech_step_state import (
        read_speech_prefill,
        routing_policy,
    )

    speech_prefill = read_speech_prefill(app_config)
    speech_configured = (
        speech_prefill.provider_id == routing_policy().parakeet_provider_id
    )
    from tldw_chatbook.UI.Wizards import first_run_speech_engine as engines

    remote = _section(_section(app_config, "transcription"), "remote_whisper")
    if (
        speech_prefill.provider_id == engines.REMOTE_WHISPER_PROVIDER
        and coerce_wizard_flag(remote.get("enabled"))
    ):
        # TASK-34100.13 (voice-speech-15): the Speech step's cloud choice,
        # or a Whisper server of the user's own (named by host, review R1).
        # Review LV1-F1: OpenAI's endpoint with no key to send is no tick.
        keyless = engines.saved_openai_whisper_lacks_key(
            _section(app_config, "transcription"), app_config, environ
        )
        speech_row = SummaryRow(
            "Speech transcription",
            ROW_ATTENTION if keyless else ROW_CONFIGURED,
            engines.CLOUD_NO_KEY_SUMMARY if keyless else engines.remote_whisper_summary(remote),
        )
    elif not speech_configured and speech_prefill.provider_id in installed_stt:
        # An engine already installed here (the template's platform pick, or
        # the step's "Already available" choice): name it, claim nothing.
        speech_row = SummaryRow(
            "Speech transcription",
            ROW_DEFAULT,
            f"{engines.engine_display_name(speech_prefill.provider_id)} on this computer",
        )
    elif not speech_configured:
        speech_row = SummaryRow(
            "Speech transcription", ROW_DEFAULT, "not set up (optional)"
        )
    elif not speech_runtime_installed:
        # Review Important 4 residual: readiness must agree with the same
        # runtime probe the step itself gates on -- "files on disk" is not
        # "can actually run". Checked BEFORE speech_installed so the more
        # fundamental problem is the one reported when both are true.
        speech_row = SummaryRow(
            "Speech transcription",
            ROW_ATTENTION,
            "configured but the onnx-asr runtime isn't installed — revisit Lab ▸ Models",
        )
    elif speech_installed:
        speech_row = SummaryRow(
            "Speech transcription",
            ROW_CONFIGURED,
            f"{speech_prefill.model_id} ({speech_prefill.language})",
        )
    else:
        speech_row = SummaryRow(
            "Speech transcription",
            ROW_ATTENTION,
            # Review Important 1: there is no Settings speech/model category
            # -- the real, reachable destination for installing/deleting
            # this managed model is the Lab nav destination's Models screen
            # (screen_registry TAB_LLM "Models", rail rows Curated/Installed).
            "configured but not installed — revisit Lab ▸ Models",
        )

    # TASK-21149 (UAT S-3): name the provider — "✓ Provider" confirmed
    # nothing; "✓ Provider — OpenAI" confirms the one fact the user chose.
    # TASK-47875: by its display name ('llama.cpp', never 'llama_cpp'); the
    # Summary hands the key check the key itself.
    chat_defaults = app_config.get("chat_defaults")
    provider_name = ""
    if isinstance(chat_defaults, Mapping):
        raw_name = chat_defaults.get("provider")
        if isinstance(raw_name, str) and raw_name.strip():
            from tldw_chatbook.Chat.provider_catalog import provider_display_name

            provider_name = provider_display_name(raw_name, app_config)
    return (
        SummaryRow(
            "Provider",
            ROW_CONFIGURED if provider_ok else ROW_ATTENTION,
            (provider_name if provider_ok else "no credentials or saved endpoint"),
        ),
        model_row,
        rag_row,
        speech_row,
        _voice_summary_row(app_config),
        # TASK-34100.13 (fulltrack-02): never a count of truthy [tools] keys
        # and never "all off" -- the same reading as the Tools step's posture
        # and the Quick note. task-32289/32284: the detail still names
        # TOOL_GATES_PANE_PATH, the one place every gate lives.
        SummaryRow(
            "Tools",
            ROW_CONFIGURED if tool_surface.user_turned_on else ROW_DEFAULT,
            tool_surface_detail(tool_surface),
        ),
        # TASK-34100.13 (fulltrack-05): text only -- Library has no deep
        # link to Add from files; "Write your first note" lands in Notes.
        # Review G13-R1-01: an action pointer, never "not set up" -- sync
        # roots live in the Library database, which this config never shows.
        SummaryRow(
            "Notes folder sync",
            ROW_DEFAULT,
            "set up in Library ▸ Notes ▸ Add from files…",
        ),
        # TASK-34100.13 (fulltrack-13): the display name with a tone tag,
        # the same label the Appearance step's theme rows carry.
        SummaryRow(
            "Theme",
            ROW_CONFIGURED if custom_theme else ROW_DEFAULT,
            look.theme_display_label(
                prefill.default_theme,
                dark=look.theme_tone(prefill.default_theme, themes),
            )
            if prefill.default_theme
            else "default",
        ),
        # TASK-34100.13 (coverage-15): what the Appearance step's startup and
        # comfort controls saved.
        SummaryRow(
            "Startup and motion",
            ROW_CONFIGURED if startup_changed else ROW_DEFAULT,
            startup_detail,
        ),
        encryption_row,
    )


def quick_track_defaults_note(app_config: Mapping[str, object]) -> str:
    """The Quick-track Summary's opening line, true to the tool surface.

    TASK-34100.5.3 (TASK-34100.5 owner question 2): it said "tools off" while
    plain chat offered the agent surface. The tools part now comes from the
    same reading as the Tools row.

    TASK-34100.13: the rest is derived too. Search names what Console does
    with the Library (``[chat_defaults] rag_auto_retrieve_on_send``, the
    Search row's flag) instead of "RAG off"; the theme is named only while it
    is the default one (review R6, ``theme_is_custom``); and nothing is said
    about notes folder sync, whose roots live in the Library's database where
    config cannot see them (the Summary's own row points there).

    Review G13-R2-01: R6's rule holds for every part. A setting is listed
    under "Left at recommended defaults" only while it is the default; a
    saved automatic search is stated on its own, with where to change it.
    """
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        summarize_tool_surface,
        tool_surface_phrase,
    )
    from tldw_chatbook.UI.Wizards.first_run_rag_state import (
        SEARCH_SETTINGS_PATH,
        read_auto_retrieve,
    )

    summary = summarize_tool_surface(app_config)
    stated: list[str] = []
    defaults: list[str] = []
    if summary.user_turned_on:
        stated.append(f"Tools as you set them ({tool_surface_phrase(summary)}).")
    else:
        defaults.append(tool_surface_phrase(summary))
    if read_auto_retrieve(app_config):
        stated.append(
            "Library searched on every message "
            f"(change it in {SEARCH_SETTINGS_PATH})."
        )
    else:
        defaults.append("Library searched only when you ask")
    if not theme_is_custom(read_wizard_prefill(app_config).default_theme):
        defaults.append("default theme")
    if defaults:
        stated.append(
            f"Left at recommended defaults: {', '.join(defaults)} — "
            "each lives in Settings when you want it."
        )
    return " ".join(stated)


def rerun_model_prefill(
    app_config: Mapping[str, object], *, provider_value: str
) -> str:
    """Persisted default model to prefill when re-entering the Model step.

    TASK-1374: the prefill fires from a genuinely reachable condition — the
    session's provider matches the persisted ``chat_defaults.provider`` — so
    a re-run that keeps the same provider surfaces the saved model instead
    of blanking it. Both sides are normalized with
    ``provider_readiness.provider_config_key`` because the template stores a
    display-cased value ("OpenAI") while wizard commits store the raw key.

    Args:
        app_config: The in-memory app config mapping.
        provider_value: The session's current provider (raw key or display
            form); empty means no provider context, so no prefill.

    Returns:
        The persisted model id when providers match, else "".
    """
    if not provider_value:
        return ""
    from tldw_chatbook.Chat.provider_readiness import provider_config_key

    prefill = read_wizard_prefill(app_config)
    if not (prefill.provider_value and prefill.model_id):
        return ""
    if provider_config_key(provider_value) != provider_config_key(
        prefill.provider_value
    ):
        return ""
    return prefill.model_id
