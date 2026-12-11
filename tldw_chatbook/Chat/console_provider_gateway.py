"""Console-native provider resolution and streaming gateway."""

from __future__ import annotations

from tldw_chatbook.LLM_Calls import recovery_review as _provider_recovery

import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import math
import os
import sys as _copy_source_sys
import threading
import uuid
import weakref
from collections.abc import Awaitable, Iterator, Mapping, Sequence
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from time import monotonic
from types import GeneratorType, MappingProxyType
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Literal, TypeVar, cast
from urllib.parse import urlparse, urlunparse

import httpx
from loguru import logger
from rich.markup import escape as escape_markup  # noqa: F401 -- live recovery-copy dependency

from tldw_chatbook.Metrics.metrics_logger import log_counter

from tldw_chatbook.Provider_Contract import (
    ChatAPIError,
    project_provider_error,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection
from tldw_chatbook.Chat.console_dispatch_checkpoint import ConsoleResolvedDestination
from tldw_chatbook.Chat.console_endpoint_provenance import (
    ConsoleEndpointProvenance,
)
from tldw_chatbook.Chat.console_exchange_capture import (
    CaptureBudget,
    CaptureDetail,
    ExchangeCapture,
    FrozenProvisionalCaptureEligibility,
    build_request_capture,
    compact_safe_history_rows,
    sanitize_capture_value_with_omission,
)
from tldw_chatbook.Chat.console_project_instructions import (
    EPHEMERAL_ORIGIN_KEY,
    canonical_provider_endpoint_identity,
)
from tldw_chatbook.Chat.console_library_destination import resolve_console_destination
from tldw_chatbook.Chat.console_provider_endpoints import (
    CONFIG_READING_LOCAL_EXECUTION_KEYS,
    URL_BASED_PROVIDER_KEYS,
    adapter_api_base_url,
    console_own_table_endpoint,
    invalid_llamacpp_base_url_copy,
    refuse_a_refused_endpoint,
    effective_provider_endpoint,
    generic_endpoint_differs,
    meaningful_adapter_base_url,
    provider_uses_endpoint,
    scoped_adapter_base_url,
    unsaved_endpoint_copy,
)
from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
    endpoint_refusal,
    normalize_provider_key_for_contract,
    read_schemeless_loopback,
)
from tldw_chatbook.Chat.console_prepared_request import (
    CONTINUATION_OWNER_KEY as CONTINUATION_OWNER_KEY,
    THINKING_OWNER_KEY as THINKING_OWNER_KEY,
    PreparedConsoleRequest,
    PreparedProviderRequest,
    WireStyle as WireStyle,
    attach_thinking_history as attach_thinking_history,
    build_console_request as build_console_request,
    prepare_provider_request as prepare_provider_request,
    estimated_window_reply_cap as estimated_window_reply_cap,
    positive_token_cap as positive_token_cap,
    resolve_request_capacity as resolve_request_capacity,
    thaw_json,
)
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    ConsoleTraceCaptureMode,
    ProviderRequestProvenance,
    RequestRouteTraceProvenance,
    TraceProvenanceAlignmentError,
    TraceProvenance,
    request_route_provenance,
    stream_fallback_route_provenance,
    validate_request_trace_binding as _validate_request_trace_binding,
)
from tldw_chatbook.Chat.console_trace_final_values import (
    ProviderOverlayProvenance,
    ProviderRequestShadowBundle,
    reconstruct_provider_gateway_kwargs,
    verify_provider_request_shadow,
)
from tldw_chatbook.Chat.console_trace_redaction import (
    BUILTIN_PII_RULESET_REVISION_ID,
    CredentialSanitizer,
    PII_DETECTOR_UNAVAILABLE,
)
from tldw_chatbook.Chat.console_trace_custom_pii import (
    redact_pii_value_for_ruleset_revision,
)
from tldw_chatbook.Chat.console_trace_models import TraceCallState
from tldw_chatbook.Chat.console_trace_errors import (  # ADR-097 boot ratchet
    TraceCallPersistenceError,
    TraceReservationRefused,
    TraceReservationUnconfirmed,
    TraceSurfaceChangeRefused,
    trimmed_history,
)

# ADR-097 boot ratchet: console_trace_settlement (which pulls the semantic-
# revision stack) is deferred; its two symbols load at their use sites.
from tldw_chatbook.Chat.local_reasoning import (
    ReasoningReplayPolicy,
    effective_replay_policy,
    reasoning_mode_setting,
    reasoning_override_key,
    resolve_reasoning_policy,
    supports_local_reasoning,
    reasoning_template_kwargs,
)
from tldw_chatbook.Chat.console_thinking_history import (
    ProviderThinkingSidecar,
    ThinkingReplayTarget as ThinkingReplayTarget,
    resolve_thinking_history as resolve_thinking_history,
)
from tldw_chatbook.Chat.console_history_budget import (
    DEFAULT_PER_IMAGE_TOKENS as DEFAULT_PER_IMAGE_TOKENS,
    ProviderContinuationSidecar,
    is_deleted_history_value as is_deleted_history_value,
    provider_continuation_owner_groups as provider_continuation_owner_groups,
)
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationConflictError,
    continuation_round_messages,
    project_provider_continuation,
    ContinuationRestoreTarget,
    NativeContinuationTarget,
    ProviderContinuationCheckpoint,
    validate_continuation_restore as validate_continuation_restore,
)
from tldw_chatbook.Chat.console_provider_support import (
    CUSTOM_OPENAI_EXECUTION_KEYS,
    ConsoleProviderIdentity,
    build_local_thinking_payload_fields,
    resolve_console_provider_identity,
)
from tldw_chatbook.Chat.console_session_settings import (
    CONSOLE_SEND_OUTCOMES,
    custom_endpoint_missing_key_readiness,
    configured_provider_model,
    console_provider_settings,
)
from tldw_chatbook.Chat.custom_endpoint_registry import (
    custom_endpoint_provider_settings,
    entry_for,
    family_execution_key,
    missing_custom_endpoint_copy,
    split_custom_endpoint_id,
    CustomEndpointEntry,
)
from tldw_chatbook.Chat.llamacpp_think_filter import StartAnchoredThinkSplitter
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    MAX_THINKING_PROVENANCE_CHARS,
    MAX_THINKING_TEXT_BYTES,
    THINKING_ENVELOPE_VERSION,
    SUPPORTED_THINKING_ENVELOPE_VERSIONS,
    ThinkingHistoryPolicy,
)
from tldw_chatbook.Chat.provider_catalog import provider_display_name
from tldw_chatbook.Chat.provider_readiness import (
    custom_endpoint_family_readiness,
    get_provider_readiness,
)
from tldw_chatbook.Chat.provider_readiness import provider_config_key
from tldw_chatbook.Chat.provider_usage import ProviderUsage
from tldw_chatbook.Chat.console_session_settings import reasoning_effort_hint_for_model
from tldw_chatbook.LLM_Calls.qwencloud import (
    normalize_qwencloud_api_mode,
    normalize_qwencloud_base_url,
)
from tldw_chatbook.LLM_Calls.hosted_chat import (
    HostedChatTurn,
    ReasoningDisposition,
)
from tldw_chatbook.LLM_Calls.moonshot import MoonshotFinishPolicy
from tldw_chatbook.LLM_Calls.zai import ZAIFinishPolicy
from tldw_chatbook.config import ProviderSettingsError
from tldw_chatbook.provider_registry import ENGINE_RECORDS, RECORDS_BY_KEY
from tldw_chatbook.Utils.egress import capture_rate_limits_for
from tldw_chatbook.Utils.sensitive_llm_logging import (
    is_sensitive_llm_request,
    native_rule_transport_timeout,
    sensitive_llm_request,
)
from tldw_chatbook.Utils.tls_trust import build_httpx_async_client
if TYPE_CHECKING:
    from .reasoning_prefill import PrefillCapability, PrefillSnapshot, PrefillTarget
    from tldw_chatbook.Chat.response_rules.resources import RuleHelperLease
    from tldw_chatbook.Chat.console_context_window import (
        ContextWindowCache,
        ContextWindowResolution,
        ContextWindowTarget,
    )
    # Imported lazily in resolve_finish_policy: keeping the engine off the
    # module scope keeps it out of the UI-ready census (ADR-097 ratchet).
    from tldw_chatbook.LLM_Calls.hosted_provider_engine import (  # noqa: F401 - name is referenced by the _FinishPolicy string alias
        HostedPresetFinishPolicy,
    )
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnConfigurationSnapshot
    from tldw_chatbook.Chat.console_voice_trace_gateway import (
        ProvisionalTraceAttempt,
        ProvisionalTraceEnvelope,
        ProvisionalTraceManifest,
        ProvisionalTraceRegistry,
        ProvisionalVoiceTraceCallBoundary,
    )
    from tldw_chatbook.Chat.console_voice_trace_promotion import PostDispatchTraceCall
from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy


DEFAULT_LLAMACPP_BASE_URL = "http://127.0.0.1:9099"
PROBE_TIMEOUT_SECONDS = 5.0
REASONING_METADATA_TTL_SECONDS = 60.0
REASONING_METADATA_RETRY_SECONDS = 15.0
REASONING_METADATA_CACHE_SIZE = 32
"""Per-request timeout for readiness probes (``/health``, ``/v1/models``)."""
GENERATION_CONNECT_TIMEOUT_SECONDS = 10.0
"""Connect timeout for the owned HTTP client used for generation calls."""
GENERATION_READ_TIMEOUT_SECONDS = 300.0
"""Read/write/pool timeout for generation calls.

Large local models routinely need 60-180s for a non-streamed completion, so
the owned client must not cap reads at the old 30s ceiling.
"""
UNSUPPORTED_PROVIDER_RESPONSE_COPY = "Provider returned an unsupported response shape."
NO_PROVIDER_CONTENT_COPY = "Provider returned no assistant content."
MAX_TRACE_RESPONSE_ITEMS = 1_024


def _capture_sanitizer_for(known_credentials: tuple[str, ...]) -> Any:
    """Build one credential sanitizer per exchange flight (TASK-34957).

    ``None`` on any construction failure: the per-chunk call site then
    falls back to constructing from ``known_credentials`` exactly as
    before, so capture never gains a new failure mode.
    """
    try:
        from tldw_chatbook.Chat.console_trace_redaction import CredentialSanitizer

        return CredentialSanitizer(known_credentials=known_credentials)
    except Exception:  # noqa: BLE001 - capture is diagnostic, fail open
        return None


def _max_trace_accumulated_bytes() -> int:
    """ADR-097 boot ratchet: settlement's cap constant, read on first use."""
    from tldw_chatbook.Chat.console_trace_settlement import MAX_TRACE_RESPONSE_BYTES

    return MAX_TRACE_RESPONSE_BYTES - 262_144


_UNSUPPORTED_RESPONSE = object()
_EMPTY_RESPONSE = object()
# ADR-179 Phase 2 Task 6: the whole custom execution family (including the
# swapped engine key) decides credentials at the gateway and passes
# ``api_key_resolved`` -- without membership here the swapped key's
# ``api_key_resolved`` is never sent.
_CUSTOM_CREDENTIAL_DECISION_PROVIDERS = CUSTOM_OPENAI_EXECUTION_KEYS
# ADR-179 (Qodo finding 2): every engine-driven execution key (derived from
# the registry, never a literal list) gets the resolution's effective base
# URL forwarded as ``api_base_url`` -- the engine resolves the endpoint from
# its record/settings only when the gateway resolved nothing, so without
# this forwarding a session-selected or alias-configured URL silently lost
# to the preset's shipped default.
_ENGINE_EXECUTION_KEYS = frozenset(record.key for record in ENGINE_RECORDS)
MAX_AUXILIARY_OUTPUT_TOKENS = 16_384
"""Application hard ceiling for one auxiliary completion's output allowance."""
PROVIDER_ERROR_MODEL_ID_MAX_CHARS = 256
"""Maximum model-ID context included in user-visible provider error copy."""
_CONTINUATION_PROTOCOLS = frozenset({"chat_completions", "responses"})
_DISPLAYABLE_THINKING_EXECUTION_KEYS = frozenset(
    {"llama_cpp", "local_llamacpp", "vllm", "local_vllm", "strata", "polystrata"}
)
_HOSTED_THINKING_FINISH_POLICIES = MappingProxyType(
    {
        "moonshot": MoonshotFinishPolicy,
        "zai": ZAIFinishPolicy,
    }
)
_FinishPolicy = (
    "type[MoonshotFinishPolicy] | type[ZAIFinishPolicy] | HostedPresetFinishPolicy"
)
_RESOLVED_FINISH_POLICIES: dict[str, _FinishPolicy] = {}


def resolve_finish_policy(key: str) -> _FinishPolicy | None:
    """Resolve one provider key's hosted thinking finish policy.

    Generic gateway entry (ADR-179): hand-written provider policies win via
    the static map; engine-driven registry presets resolve to a stateless
    ``HostedPresetFinishPolicy`` built from their record; every other key
    resolves to ``None`` (thinking disposition stays ``"ignored"``).
    Resolved policies are cached per key because they are stateless.

    Args:
        key: Normalized (stripped, lowercased) provider execution key.

    Returns:
        The finish policy for hosted thinking round-trips, or ``None`` when
        the key has no hosted thinking policy.
    """
    cached = _RESOLVED_FINISH_POLICIES.get(key)
    if cached is not None:
        return cached
    policy = _HOSTED_THINKING_FINISH_POLICIES.get(key)
    if policy is None:
        record = RECORDS_BY_KEY.get(key)
        if record is None or not record.engine_driven:
            return None
        from tldw_chatbook.LLM_Calls.hosted_provider_engine import (
            HostedPresetFinishPolicy,
        )

        policy = HostedPresetFinishPolicy(record)
    _RESOLVED_FINISH_POLICIES[key] = policy
    return policy


def _custom_endpoints_use_engine(app_config: Mapping[str, Any]) -> bool:
    """Read the custom-endpoint engine kill switch (ADR-179 Phase 2 Task 6).

    ``[console] custom_endpoints_use_engine`` (default ``True``) decides
    whether ``openai_compatible`` custom-ep entries execute through the
    strict hosted engine (``custom-hosted``). A missing value resolves to
    the documented default. A present-but-malformed value (e.g. the string
    ``"false"``) resolves to the legacy path with a warning: the switch is
    a rollback control, so an operator's evident attempt to set it must
    never leave the engine on. Both paths are known-good, so neither
    direction bricks custom-endpoint sends.
    """
    console = app_config.get("console", {})
    if not isinstance(console, Mapping):
        return True
    value = console.get("custom_endpoints_use_engine", True)
    if type(value) is bool:
        return value
    logger.warning(
        "[console] custom_endpoints_use_engine must be true or false; "
        "using the legacy custom-endpoint path."
    )
    return False


def apply_custom_endpoint_engine_swap(
    identity: ConsoleProviderIdentity,
    entry: CustomEndpointEntry,
    app_config: Mapping[str, Any],
) -> ConsoleProviderIdentity:
    """Swap an openai_compatible custom-ep identity onto the engine key.

    The swap is the single gateway seam of ADR-179 Phase 2 Task 6: with
    the kill switch on, an ``openai_compatible`` entry's execution key
    becomes ``custom-hosted`` (the strict engine preset) while
    ``readiness_key``/``display_key`` keep the legacy ``custom``
    spellings -- identity, readiness, saved sessions, and the persisted
    endpoint contract are byte-identical on both paths. Other families
    (llama_cpp/ollama/...) and a switched-off config keep
    ``family_execution_key``'s untouched result.
    """
    if entry.family == "openai_compatible" and _custom_endpoints_use_engine(
        app_config
    ):
        return replace(identity, execution_key="custom-hosted")
    return identity


_AdapterResult = TypeVar("_AdapterResult")


@dataclass(slots=True)
class _ProvisionalVoiceTraceRecord:
    """Exact gateway custody for one provisional voice call sequence."""

    attempt: ProvisionalTraceAttempt
    envelopes: list[ProvisionalTraceEnvelope] = field(default_factory=list)

class _ProviderAdapterEntryCancelled(Exception):
    """Internal signal that stream cancellation won the adapter-entry claim."""


class _StreamFallbackRequired(Exception):
    """A retried stream was refused, or ended, before anything arrived."""


#: The stream-to-complete retry's trace overlay and capture marker. llama.cpp
#: introduced them; since TASK-37421 every self-hosted server's one-time
#: retry without streaming shares them, and the ``LLAMA_FALLBACK`` route.
_STREAM_FALLBACK_OVERLAY = ProviderOverlayProvenance("llama_fallback_retry", "structural")
_STREAM_FALLBACK_RETRY_OF = "stream refused or produced no content; retried non-streaming"


class ConsoleProviderCallPurpose(str, Enum):
    """Explicit voice purpose without changing the adapter's authority token."""

    CONVERSATION = "conversation"
    VOICE_PROVISIONAL = "voice_provisional"


class _ProviderAdapterEntryGate:
    """Linearize cancellation against one adapter authority consumption."""

    __slots__ = ("_cancelled", "_claimed", "_lock")

    def __init__(self) -> None:
        self._cancelled = False
        self._claimed = False
        self._lock = threading.Lock()

    def cancel(self) -> None:
        """Cancel adapter entry unless the worker already owns the boundary."""

        with self._lock:
            if not self._claimed:
                self._cancelled = True

    def consume_or_cancel(
        self,
        admission: "_ProviderAdapterAdmission",
        issuer: object,
    ) -> None:
        """Consume the token and decide cancellation versus provider ownership."""

        with self._lock, admission._lock:
            if admission._issuer is not issuer or admission._consumed:
                raise TraceCallPersistenceError()
            admission._consumed = True
            if self._cancelled:
                raise _ProviderAdapterEntryCancelled()
            self._claimed = True


class TemporaryCaptureRequiresSave(RuntimeError):
    """A temporary conversation attempted durable Capture On."""


def require_durable_capture_admission(
    *,
    capture_mode: ConsoleTraceCaptureMode,
    ephemeral: bool,
) -> None:
    """Reject temporary Capture On before request serialization or adapter entry.

    Args:
        capture_mode: Frozen trace capture mode for the provider call.
        ephemeral: Whether the owning conversation lacks durable storage.

    Raises:
        TypeError: If either argument is not its exact boundary type.
        TemporaryCaptureRequiresSave: If Capture On is requested for a temporary
            conversation.
    """

    if type(capture_mode) is not ConsoleTraceCaptureMode:
        raise TypeError("capture_mode must be ConsoleTraceCaptureMode")
    if type(ephemeral) is not bool:
        raise TypeError("ephemeral must be a bool")
    if ephemeral and capture_mode is ConsoleTraceCaptureMode.CAPTURE_ON:
        raise TemporaryCaptureRequiresSave(
            "Temporary Capture On requires Save & Send or explicit Capture Off."
        )


@dataclass(slots=True)
class _TraceAcceptedPreparation:
    """One live accepted continuation's private recovery handoff."""

    issuer: object = field(repr=False)
    owner: object = field(repr=False)
    boundary: object | None = field(default=None, repr=False)
    claimed: bool = False
    reservation_attempted: bool = False
    construction_failure: TraceCallPersistenceError | None = field(
        default=None, repr=False
    )
    #: TASK-33621.5/.6: what the provider did with this run's calls so far.
    #: A rejection requires an observed HTTP error response, never a suggested
    #: status synthesized from a local/transport failure. Every
    #: call that passed its trace admission counts as dispatched, so a call
    #: whose outcome no adapter path recorded is never read as a refusal.
    provider_dispatches: int = 0
    provider_rejections: int = 0
    provider_answered: bool = False
    last_rejection: object | None = None


class _ProviderAdapterAdmission:
    """Single-use proof that this gateway admitted one adapter entry."""

    __slots__ = ("_consumed", "_issuer", "_lock", "capture_mode", "route")

    def __init__(
        self,
        issuer: object,
        capture_mode: ConsoleTraceCaptureMode,
        route: ConsoleRequestRoute | None,
    ) -> None:
        self.capture_mode = capture_mode
        self.route = route
        self._issuer = issuer
        self._consumed = False
        self._lock = threading.Lock()

    def consume(self, issuer: object) -> None:
        with self._lock:
            if self._issuer is not issuer or self._consumed:
                raise TraceCallPersistenceError()
            self._consumed = True


def _thinking_stream_capability(
    execution_key: str,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, ReasoningDisposition | int | None]:
    key = execution_key.strip().lower()
    if key in _DISPLAYABLE_THINKING_EXECUTION_KEYS:
        effort = str(reasoning_effort or "").strip().lower()
        disposition: ReasoningDisposition = (
            "displayable"
            if effort != "none"
            and (
                key in {"strata", "polystrata"}
                or bool(effort)
                or reasoning_effort_hint_for_model(model) is not None
            )
            else "ignored"
        )
        return {
            "thinking_stream_disposition": disposition,
            "thinking_round_trip_version": (
                THINKING_ENVELOPE_VERSION if disposition == "displayable" else None
            ),
        }
    policy = resolve_finish_policy(key)
    disposition: ReasoningDisposition = (
        policy.reasoning_disposition if policy is not None else "ignored"
    )
    return {
        "thinking_stream_disposition": disposition,
        "thinking_round_trip_version": (
            THINKING_ENVELOPE_VERSION if disposition != "ignored" else None
        ),
    }


class ProviderThinkingCaptureError(RuntimeError):
    """A provider-local thinking capture failed without exposing its content."""


def _is_strict_utf8_text(value: str) -> bool:
    """Return whether text contains no unencodable surrogate code points."""
    return all(not 0xD800 <= ord(character) <= 0xDFFF for character in value)


def _is_valid_provider_thinking_identity(value: object) -> bool:
    return (
        type(value) is str
        and bool(value.strip())
        and len(value) <= MAX_THINKING_PROVENANCE_CHARS
        and _is_strict_utf8_text(value)
    )


def _is_valid_provider_thinking_text(value: object) -> bool:
    return (
        type(value) is str
        and bool(value)
        and _is_strict_utf8_text(value)
        and len(value.encode("utf-8")) <= MAX_THINKING_TEXT_BYTES
    )


@dataclass(frozen=True, slots=True, init=False)
class ProviderThinkingDelta:
    """One bounded displayable thinking fragment from an approved adapter."""

    text: str = field(repr=False)
    provider: str
    model: str
    protocol: str
    source_format: str
    prefill_replay_eligible: bool = True

    def __init__(
        self,
        text: str,
        provider: str,
        model: str,
        protocol: str,
        source_format: str,
        prefill_replay_eligible: bool = True,
    ) -> None:
        # Initialize only content-free state before validation so a rejected
        # identity cannot survive through constructor traceback locals.
        object.__setattr__(self, "text", "")
        object.__setattr__(self, "provider", "")
        object.__setattr__(self, "model", "")
        object.__setattr__(self, "protocol", "")
        object.__setattr__(self, "source_format", "")
        valid = (
            type(prefill_replay_eligible) is bool
            and _is_valid_provider_thinking_text(text)
            and _is_valid_provider_thinking_identity(provider)
            and _is_valid_provider_thinking_identity(model)
            and _is_valid_provider_thinking_identity(protocol)
            and _is_valid_provider_thinking_identity(source_format)
        )
        if not valid:
            del text, provider, model, protocol, source_format
            raise ValueError("Invalid provider thinking event.")
        object.__setattr__(self, "prefill_replay_eligible", prefill_replay_eligible)
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "source_format", source_format)


@dataclass(frozen=True, slots=True, init=False)
class ProviderProprietaryThinkingEvidence:
    """Content-free proof that an approved adapter observed private reasoning."""

    provider: str
    model: str
    protocol: str
    source_format: str

    def __init__(
        self,
        provider: str,
        model: str,
        protocol: str,
        source_format: str,
    ) -> None:
        object.__setattr__(self, "provider", "")
        object.__setattr__(self, "model", "")
        object.__setattr__(self, "protocol", "")
        object.__setattr__(self, "source_format", "")
        valid = (
            _is_valid_provider_thinking_identity(provider)
            and _is_valid_provider_thinking_identity(model)
            and _is_valid_provider_thinking_identity(protocol)
            and _is_valid_provider_thinking_identity(source_format)
        )
        if not valid:
            del provider, model, protocol, source_format
            raise ValueError("Invalid provider thinking event.")
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "source_format", source_format)


def _normalize_deepseek_api_mode(provider_settings: Mapping[str, Any]) -> str:
    """Resolve ADR-064's pinned DeepSeek mode without changing legacy default."""
    candidate = provider_settings.get("api_mode", "chat_completions")
    if not isinstance(candidate, str):
        raise ChatConfigurationError("DeepSeek API mode must be a string.")
    normalized = candidate.strip().lower()
    if normalized != "chat_completions":
        raise ChatConfigurationError(
            "DeepSeek Responses is unsupported; select Chat Completions."
        )
    return normalized


def _custom_entry_credential(
    entry: CustomEndpointEntry,
    environ: Mapping[str, str] | None,
) -> tuple[str | None, str | None]:
    """Resolve an entry-declared credential per ADR-343 precedence.

    The ``api_key_env`` reference wins over the stored ``api_key``; both are
    validated so blank or placeholder values never authenticate a send. The
    returned provenance label names the entry's config location, never the
    secret; callers must not log the credential value itself.

    Args:
        entry: Registry entry whose declared credential should resolve.
        environ: Environment mapping; ``None`` reads ``os.environ``.

    Returns:
        ``(credential, provenance label)`` or ``(None, None)`` when nothing
        declared resolves.
    """
    from tldw_chatbook.Chat.custom_endpoint_registry import resolve_entry_credential

    return resolve_entry_credential(entry, environ)


@dataclass(slots=True)
class ConsoleProviderStreamSignals:
    """Expose thread-safe provenance signals for one provider stream.

    The gateway marks these signals while normalizing provider output so the
    controller can distinguish provider content from locally synthesized
    fallback copy.
    """

    _trace_preparation: object | None = field(default=None, init=False, repr=False)
    # Trusted controller context; never derived from provider/tool payload text.
    automatic_work_chain_id: str | None = field(default=None, repr=False, kw_only=True)

    _synthetic_fallback: threading.Event = field(
        default_factory=threading.Event,
        init=False,
        repr=False,
    )
    provider_work_callback: (
        Callable[[asyncio.Future[Any], Callable[[], Any]], bool] | None
    ) = field(default=None, repr=False, kw_only=True)
    model_retry_callback: Callable[[], None] | None = field(
        default=None,
        repr=False,
    )
    # Called on the entering thread each time a provider call goes out.
    provider_dispatch_callback: Callable[[], None] | None = field(
        default=None, repr=False, kw_only=True
    )
    # The agent bridge's primary calls pass it to the gateway until one runs
    # it: a Retry response's move to dispatch_started (TASK-33621.209).
    before_provider_dispatch: Callable[[], Awaitable[None]] | None = field(
        default=None, repr=False, kw_only=True
    )
    # Manual $skill usage observer invoked once dispatch actually starts (TASK-38931).
    skill_use_observer: Callable[[], None] | None = field(
        default=None, repr=False, kw_only=True
    )
    # Usage for the provider call currently in flight. Key-merged, because a
    # single Anthropic call splits its usage across two SSE chunks
    # (message_start carries the input/cache buckets, message_delta the
    # output tokens). NEVER merged across CALLS -- see close_usage_call.
    usage_payload: dict[str, Any] | None = field(default=None, repr=False)
    # One entry per provider call that has already finished. An agent turn
    # makes N calls through the SAME signals object; key-merging those
    # together silently corrupts the bill (call 2's prompt_tokens landing
    # next to call 1's stale prompt_tokens_details.cached_tokens yields
    # uncached_input=0 plus a phantom cache read). Consumers normalize each
    # entry on its own and SUM the disjoint buckets instead.
    completed_usage_payloads: list[dict[str, Any]] = field(
        default_factory=list,
        repr=False,
    )
    _active_usage_payloads: dict[object, dict[str, Any]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _usage_lock: threading.Lock = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
    )
    _trace_settlement_sink: Callable[[object], object] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _trace_settlement_lock: threading.Lock = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
    )

    @property
    def synthetic_fallback_emitted(self) -> bool:
        """Return whether the stream emitted locally synthesized fallback copy."""
        return self._synthetic_fallback.is_set()

    def accepts_events(self) -> bool:
        """Return whether this signal owner accepts callbacks.

        Ordinary Console streams are always current. Attempt-local signals
        override this hook with their coordinator and local epoch fence while
        preserving this class's audited, content-free slot inventory.
        """

        return True

    def register_provider_work(
        self,
        completion: asyncio.Future[Any],
        force_close: Callable[[], Any],
    ) -> bool:
        """Expose real provider work to an owner that needs cleanup custody.

        The callback retains actual gateway futures; cancellation of a stream
        consumer must not cancel those futures or imply their completion.
        Attempt-local signals may override this hook with their existing owner.
        """

        callback = self.provider_work_callback
        return callback(completion, force_close) if callback is not None else False

    def mark_synthetic_fallback(self) -> None:
        """Record that locally synthesized fallback copy was emitted."""
        if not self.accepts_events():
            return
        self._synthetic_fallback.set()

    def mark_model_retry(self) -> None:
        """Report an observed provider retry without coupling to its owner."""
        if not self.accepts_events():
            return
        callback = self.model_retry_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:
            logger.warning("model_retry_callback_failed")

    def record_usage_payload(self, payload: Mapping[str, Any]) -> None:
        """Merge a usage payload into the IN-FLIGHT provider call's payload."""
        if not self.accepts_events():
            return
        with self._usage_lock:
            if not self.accepts_events():
                return
            merged = dict(self.usage_payload or {})
            merged.update(payload)
            self.usage_payload = merged

    def close_usage_call(self) -> None:
        """Close the in-flight provider call out at its own call boundary.

        Called by the gateway when a ``stream_chat`` invocation ends -- the
        one place that knows where one provider call stops and the next
        begins. MOVES (never copies) the in-flight payload into
        ``completed_usage_payloads``, so a consumer that already billed the
        in-flight payload of an aborted stream can never bill it twice.
        """
        with self._usage_lock:
            if not self.accepts_events():
                self.usage_payload = None
                return
            if self.usage_payload is None:
                return
            self.completed_usage_payloads.append(self.usage_payload)
            self.usage_payload = None

    def usage_payloads(self) -> list[dict[str, Any]]:
        """Return every payload to bill: completed calls + any in flight.

        The in-flight tail is included for aborted streams, whose generator
        may never reach its own close-out before the controller persists.
        """
        with self._usage_lock:
            payloads = [dict(payload) for payload in self.completed_usage_payloads]
            if self.usage_payload is not None:
                payloads.append(dict(self.usage_payload))
            payloads.extend(
                dict(payload) for payload in self._active_usage_payloads.values()
            )
            return payloads

    def new_usage_call(self) -> "ConsoleProviderCallSignals":
        """Create an isolated usage recorder for one provider call.

        Returns:
            A call-scoped signal view publishing into this aggregate.
        """
        return ConsoleProviderCallSignals(self)

    def bind_trace_settlement_sink(self, sink: Callable[[object], object]) -> None:
        """Bind one run-owned explicit handoff sink before provider dispatch."""

        if not callable(sink):
            raise TypeError("sink")
        with self._trace_settlement_lock:
            self._trace_settlement_sink = sink

    async def _publish_trace_settlement(self, handoff: object) -> bool:
        with self._trace_settlement_lock:
            sink = self._trace_settlement_sink
        if sink is None:
            return False
        try:
            result = sink(handoff)
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            await self._settle_caller_owned_trace_handoff(handoff)
            raise
        except Exception as exc:
            logger.warning("trace_settlement_handoff_failed: {}", type(exc).__name__)
            await self._settle_caller_owned_trace_handoff(handoff)
            # A bound sink failure remains caller-owned here. Returning true
            # prevents the legacy no-sink path from repeating SQLite work on
            # the event-loop thread after the awaited off-thread attempt.
            return True
        return True

    @staticmethod
    async def _settle_caller_owned_trace_handoff(handoff: object) -> None:
        settle = getattr(handoff, "settle", None)
        if not callable(settle):
            return
        try:
            await asyncio.to_thread(settle, None)
        except Exception as exc:
            logger.warning(
                "trace_response_handoff_fallback_failed: {}",
                type(exc).__name__,
            )

    def _record_scoped_usage_call(
        self,
        token: object,
        payload: Mapping[str, Any],
    ) -> None:
        if not self.accepts_events():
            return
        with self._usage_lock:
            if not self.accepts_events():
                return
            self._active_usage_payloads[token] = dict(payload)

    def _complete_scoped_usage_call(
        self,
        token: object,
        payload: Mapping[str, Any],
    ) -> None:
        with self._usage_lock:
            self._active_usage_payloads.pop(token, None)
            if not self.accepts_events():
                return
            self.completed_usage_payloads.append(dict(payload))

    def _discard_scoped_usage_call(self, token: object) -> None:
        with self._usage_lock:
            self._active_usage_payloads.pop(token, None)

    def discard_usage_payloads(self) -> None:
        """Destroy all attempt-local usage snapshots after epoch invalidation."""

        with self._usage_lock:
            self.usage_payload = None
            self.completed_usage_payloads.clear()
            self._active_usage_payloads.clear()

    run_tag: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Fail-safe default: OFF. A bare `ConsoleProviderStreamSignals()` (every
    # construction site that does not explicitly opt in -- visual
    # evaluation, the agent-bridge fallback) must never capture. Only
    # `_new_run_stream_signals()` (console_chat_controller.py) opts in,
    # reading the actual `[console] exchange_capture` config gate (review
    # finding I1: the two bare-construction sites used to inherit `True`
    # and capture unconditionally, for output nobody ever reads).
    exchange_capture_enabled: bool = False
    capture_detail: CaptureDetail = field(default=CaptureDetail.SAFE, repr=False)
    pii_redaction_enabled: bool = field(default=False, repr=False)
    pii_ruleset_revision_id: str | None = field(default=None, repr=False)
    completed_exchanges: list["ExchangeCapture"] = field(
        default_factory=list, repr=False
    )
    _active_exchanges: dict[object, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False
    )
    _exchange_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def _begin_scoped_exchange(self, token: object, flight: dict[str, Any]) -> None:
        if not self.accepts_events():
            return
        with self._exchange_lock:
            if not self.accepts_events():
                return
            self._active_exchanges[token] = flight

    def _mutate_scoped_exchange(self, token: object, key: str, items: list) -> None:
        """Never raises (review finding M4): capture is diagnostic tooling
        layered over the real send path -- the gateway's own call sites
        (record_exchange_content/record_exchange_tool_calls) are NOT all
        wrapped in their own try/except, and three of them sit inside
        ``_stream_generic_chat``'s worker ``try``, whose ``except
        BaseException`` would otherwise convert a capture-bookkeeping bug
        into a fabricated provider error, turning a good turn into a failed
        one. No exception text/traceback logged -- ``items`` can hold raw
        captured request/response content."""
        try:
            if not self.accepts_events():
                return
            with self._exchange_lock:
                if not self.accepts_events():
                    return
                flight = self._active_exchanges.get(token)
                if flight is not None:
                    retained = flight[key]
                    sanitized, omitted = sanitize_capture_value_with_omission(
                        items,
                        known_credentials=flight["known_credentials"],
                        sanitizer=flight.get("credential_sanitizer"),
                    )
                    if omitted:
                        path = f"response.{key}"
                        if path not in flight["credential_omission_inventory"]:
                            flight["credential_omission_inventory"].append(path)
                    if not isinstance(sanitized, list):
                        return
                    for item in sanitized:
                        if flight["capture_budget"].retain(item):
                            retained.append(item)
                        elif key not in flight["response_truncation_inventory"]:
                            flight["response_truncation_inventory"].append(key)
        except Exception as exc:
            logger.warning(f"exchange_capture_mutate_failed: {type(exc).__name__}")

    def _mark_scoped_exchange_synthetic(self, token: object) -> None:
        """Stamp one call's in-flight record as carrying locally
        synthesized fallback UI copy, not provider output (review finding
        M3). Never raises -- same M4 contract as ``_mutate_scoped_
        exchange``."""
        try:
            if not self.accepts_events():
                return
            with self._exchange_lock:
                if not self.accepts_events():
                    return
                flight = self._active_exchanges.get(token)
                if flight is not None:
                    flight["synthetic_fallback"] = True
        except Exception as exc:
            logger.warning(
                f"exchange_capture_mark_synthetic_failed: {type(exc).__name__}"
            )

    def _complete_scoped_exchange(
        self,
        token: object,
        status: str,
        usage_payload: dict[str, Any] | None,
    ) -> None:
        """Never raises (review finding M4) -- same "never break send"
        contract as ``_mutate_scoped_exchange``: this is the ``close_
        exchange`` call site's own implementation, called at both a
        `finally` (stream_chat) and inside ``_stream_generic_chat``'s
        worker `try`/`except` (twice), where an uncaught raise here would
        either mask the real cleanup or itself be relabeled a provider
        error. No exception text/traceback logged -- ``flight`` holds raw
        captured request/response content."""
        try:
            with self._exchange_lock:
                flight = self._active_exchanges.pop(token, None)
                if flight is None:
                    return
                run_tag = flight.get("trace_run_tag")
                if not self.accepts_events():
                    return
                sequence = flight.get("trace_sequence")
                self.completed_exchanges.append(
                    _flight_capture(
                        run_tag if type(run_tag) is str and run_tag else self.run_tag,
                        sequence
                        if type(sequence) is int and sequence >= 0
                        else len(self.completed_exchanges),
                        flight,
                        status,
                        usage_payload,
                    )
                )
        except Exception as exc:
            logger.warning(f"exchange_capture_complete_failed: {type(exc).__name__}")

    def discard_exchange_captures(self) -> None:
        """Destroy every content-bearing capture owned by a fenced attempt."""

        with self._exchange_lock:
            self.completed_exchanges.clear()
            self._active_exchanges.clear()

    def exchange_captures(self) -> list["ExchangeCapture"]:
        """Completed calls + in-flight tails (as "stopped") — tails cover
        aborted streams whose generator never reached its own close-out,
        mirroring usage_payloads()."""
        with self._exchange_lock:
            captures = list(self.completed_exchanges)
            for flight in self._active_exchanges.values():
                run_tag = flight.get("trace_run_tag")
                sequence = flight.get("trace_sequence")
                captures.append(
                    _flight_capture(
                        run_tag if type(run_tag) is str and run_tag else self.run_tag,
                        sequence
                        if type(sequence) is int and sequence >= 0
                        else len(captures),
                        flight,
                        "stopped",
                        None,
                    )
                )
            return captures


@dataclass(slots=True)
class ConsoleProviderCallSignals:
    """Call-scoped signal view that publishes usage to one aggregate."""

    _aggregate: ConsoleProviderStreamSignals = field(repr=False)
    _token: object = field(default_factory=object, init=False, repr=False)
    _usage_payload: dict[str, Any] | None = field(default=None, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _trace_run_tag: str | None = field(default=None, init=False, repr=False)
    _trace_sequence: int | None = field(default=None, init=False, repr=False)
    _usage_lock: threading.Lock = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
    )
    # Review finding M3: set by mark_synthetic_fallback(), consumed by the
    # very next record_exchange_content() call in the generic stream loop --
    # NOT the aggregate's own sticky Event (that one never resets, and is
    # shared across every call this signals object ever makes; this one is
    # per-call and self-clearing, so only the ONE chunk actually generated
    # as fallback UI copy gets labeled, never a later real answer).
    _retry_call: ConsoleProviderCallSignals | None = field(default=None, init=False, repr=False)
    _synthetic_pending: bool = field(default=False, init=False, repr=False)
    _synthetic_emitted: bool = field(default=False, init=False, repr=False)
    # TASK-41636: the provider's whole reply arrived (the generic stream read
    # its terminal item), so a later stop cannot make its usage unknown.
    reply_received: bool = field(default=False, init=False, repr=False)
    provider_dispatch_callback: Callable[[], None] | None = field(
        default=None, repr=False, kw_only=True
    )

    @property
    def synthetic_fallback_emitted(self) -> bool:
        """Return whether the aggregate emitted synthetic fallback usage."""
        return self._aggregate.synthetic_fallback_emitted

    @property
    def synthetic_copy_emitted(self) -> bool:
        """Return whether this call emitted locally synthesized UI copy."""

        return self._synthetic_emitted

    def register_provider_work(
        self,
        completion: asyncio.Future[Any],
        force_close: Callable[[], Any],
    ) -> bool:
        """Delegate actual provider-work custody to the aggregate owner."""

        return self._aggregate.register_provider_work(completion, force_close)

    @property
    def exchange_capture_enabled(self) -> bool:
        """Return whether the aggregate has exchange capture enabled.

        Callers check this BEFORE doing any capture-building work (allowlist
        filtering, ``json.dumps``, ``stub_binary_strings``'s recursive
        walk) -- ``begin_exchange`` below also checks it, but only after
        that work is already done, so it cannot save the cost on its own
        (review finding I1).
        """
        return (
            self._aggregate.exchange_capture_enabled
            and self._aggregate.accepts_events()
        )

    @property
    def capture_detail(self) -> CaptureDetail:
        """Return the admission-frozen detail shared by this run."""
        return self._aggregate.capture_detail

    def bind_trace_capture_identity(self, run_tag: str, sequence: int) -> None:
        """Bind a legacy shadow capture to its normalized durable call.

        Args:
            run_tag: Normalized provider-run identity.
            sequence: Normalized call sequence within that run.

        Raises:
            TypeError: If either identity component has the wrong type.
            ValueError: If the identity is empty, negative, or conflicts with
                an identity already bound to this call-scoped signal.
        """

        if type(run_tag) is not str:
            raise TypeError("run_tag")
        if not run_tag:
            raise ValueError("run_tag")
        if type(sequence) is not int:
            raise TypeError("sequence")
        if sequence < 0:
            raise ValueError("sequence")
        identity = (run_tag, sequence)
        existing = (self._trace_run_tag, self._trace_sequence)
        if existing != (None, None) and existing != identity:
            raise ValueError("trace_capture_identity_conflict")
        self._trace_run_tag, self._trace_sequence = identity

    def mark_synthetic_fallback(self) -> None:
        """Mark synthetic fallback usage on the aggregate signal, and flag
        this call's NEXT recorded content chunk as synthetic (review
        finding M3 -- consumed once by ``take_synthetic_pending()``)."""
        if not self._aggregate.accepts_events():
            return
        self._synthetic_pending = True
        self._aggregate.mark_synthetic_fallback()

    def take_synthetic_pending(self) -> bool:
        """Consume (and clear) whether ``mark_synthetic_fallback()`` fired
        for the chunk about to be recorded. Self-clearing so only the one
        chunk actually generated as fallback UI copy is ever labeled."""
        pending = self._synthetic_pending
        self._synthetic_pending = False
        self._synthetic_emitted = self._synthetic_emitted or pending
        return pending

    def record_usage_payload(self, payload: Mapping[str, Any]) -> None:
        """Merge a provider usage payload into this call's snapshot.

        Args:
            payload: Provider usage fields observed for this call.
        """
        with self._usage_lock:
            if self._closed or not self._aggregate.accepts_events():
                return
            merged = dict(self._usage_payload or {})
            merged.update(payload)
            self._usage_payload = merged
            self._aggregate._record_scoped_usage_call(self._token, merged)

    def close_usage_call(self) -> None:
        """Publish this call's final usage snapshot exactly once."""
        with self._usage_lock:
            if self._closed:
                return
            self._closed = True
            payload = (
                dict(self._usage_payload) if self._usage_payload is not None else None
            )
        if payload is not None:
            if self._aggregate.accepts_events():
                self._aggregate._complete_scoped_usage_call(self._token, payload)
            else:
                self._aggregate._discard_scoped_usage_call(self._token)

    def begin_retry_usage_call(self) -> "ConsoleProviderCallSignals":
        """Finish this physical call and retain its single fallback's view.

        Tokens and capture identities stay attached to their physical calls.
        The bridge holds this original view; only its logical usage reader
        follows the fallback. Trace and automatic-budget readers stay physical.
        """
        self.close_usage_call()
        with self._usage_lock:
            if self._retry_call is not None:
                raise RuntimeError("a fallback call already exists")
            self._retry_call = self._aggregate.new_usage_call()
            return self._retry_call

    def logical_usage_snapshots(self) -> tuple[dict[str, Any] | None, ...]:
        """Return raw physical legs for strict normalization by the bridge."""
        with self._usage_lock:
            payload = dict(self._usage_payload) if self._usage_payload is not None else None
            retry = self._retry_call
        return (payload,) if retry is None else (payload, retry.usage_snapshot())

    def usage_snapshot(self) -> dict[str, Any] | None:
        """Return a defensive copy of this call's current usage.

        Returns:
            The merged usage payload, or ``None`` before usage is observed.
        """
        with self._usage_lock:
            return (
                dict(self._usage_payload) if self._usage_payload is not None else None
            )

    async def publish_trace_settlement(self, handoff: object) -> bool:
        """Publish one sanitized explicit-call handoff to terminal persistence."""

        return await self._aggregate._publish_trace_settlement(handoff)

    def begin_exchange(
        self,
        *,
        provider: str,
        model: str,
        endpoint: str | None,
        request: dict,
        omitted_keys: tuple[str, ...],
        capture_budget: CaptureBudget | None = None,
        known_credentials: tuple[str, ...] = (),
        request_credentials_filtered: bool = False,
    ) -> None:
        """Open this call's capture. ONE stream_chat invocation == one
        exchange; close_exchange in stream_chat's finally is the close site.

        ``request`` must be a freshly built, allowlisted dict -- i.e.
        ``build_request_capture``'s output -- never raw ``chat_api_call``
        kwargs, which would alias live state and re-admit credentials.
        """
        if not self.exchange_capture_enabled:
            return
        if endpoint is not None:
            try:
                endpoint = canonical_provider_endpoint_identity(endpoint)
            except ValueError:
                endpoint = "[invalid endpoint]"
        safe_provider, provider_omitted = sanitize_capture_value_with_omission(
            provider,
            known_credentials=known_credentials,
        )
        safe_model, model_omitted = sanitize_capture_value_with_omission(
            model,
            known_credentials=known_credentials,
        )
        safe_endpoint, endpoint_omitted = sanitize_capture_value_with_omission(
            endpoint,
            known_credentials=known_credentials,
        )
        safe_request, request_omitted = sanitize_capture_value_with_omission(
            request,
            # Request builders already applied the known-credential filter
            # before adding content-free structural capture markers. Avoid
            # interpreting a one-character test/local key inside those
            # markers while still applying the full recognized filter here.
            known_credentials=() if request_credentials_filtered else known_credentials,
        )
        omitted = set(omitted_keys)
        omitted.update(
            name
            for name, failed in (
                ("provider", provider_omitted),
                ("model", model_omitted),
                ("endpoint", endpoint_omitted),
                ("request", request_omitted),
            )
            if failed
        )
        self._aggregate._begin_scoped_exchange(
            self._token,
            {
                "provider": safe_provider if isinstance(safe_provider, str) else "",
                "model": safe_model if isinstance(safe_model, str) else "",
                "endpoint": safe_endpoint if isinstance(safe_endpoint, str) else None,
                "request": safe_request
                if isinstance(safe_request, dict)
                else {"omitted": True},
                "omitted_keys": tuple(sorted(omitted)),
                "content": [],
                "tool_calls": [],
                "synthetic_fallback": False,
                "response_truncation_inventory": [],
                "credential_omission_inventory": [],
                "known_credentials": known_credentials,
                # TASK-34957: one sanitizer per exchange flight; the
                # per-chunk mutation path reuses it instead of rebuilding.
                "credential_sanitizer": _capture_sanitizer_for(known_credentials),
                "capture_detail": self.capture_detail,
                "pii_redaction_enabled": self._aggregate.pii_redaction_enabled,
                "pii_ruleset_revision_id": (self._aggregate.pii_ruleset_revision_id),
                "capture_budget": capture_budget or CaptureBudget(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "trace_run_tag": self._trace_run_tag,
                "trace_sequence": self._trace_sequence,
            },
        )

    def record_exchange_content(self, text: str, *, synthetic: bool = False) -> None:
        """Append one content chunk to this call's in-flight capture.

        Args:
            synthetic: True when ``text`` is locally synthesized fallback
                UI copy (``NO_PROVIDER_CONTENT_COPY``/``UNSUPPORTED_
                PROVIDER_RESPONSE_COPY``), never actual provider output --
                stamped into the capture's response so the Exchange tab can
                label it instead of presenting UI copy as a model answer
                (review finding M3).
        """
        if text:
            self._aggregate._mutate_scoped_exchange(self._token, "content", [text])
            if synthetic:
                self._aggregate._mark_scoped_exchange_synthetic(self._token)

    def record_exchange_tool_calls(self, calls: "Sequence[Mapping[str, Any]]") -> None:
        # Review finding M9: `dict(c)` is a SHALLOW copy -- the nested
        # `function` dict (and any other nested mapping/list) stays aliased
        # to the live object the caller passed in until this flush reaches
        # `close_exchange`/`_flight_capture`, seconds later on a real turn.
        # `deepcopy` closes that window permanently.
        self._aggregate._mutate_scoped_exchange(
            self._token, "tool_calls", [deepcopy(dict(c)) for c in calls]
        )

    def close_exchange(self, status: str = "complete") -> None:
        """Publish this call's capture exactly once (token pop = move
        semantics; a second close finds nothing)."""
        self._aggregate._complete_scoped_exchange(
            self._token, status, self.usage_snapshot()
        )


_ProviderStreamSignals = ConsoleProviderStreamSignals | ConsoleProviderCallSignals

_PROVIDER_REQUEST_FAILED_COPY = "Provider request failed."


def _sanitized_provider_diagnostic(
    value: object,
    *,
    known_credentials: tuple[str, ...] = (),
) -> str:
    """Return diagnostic copy only when credential filtering changed nothing."""
    result = CredentialSanitizer(known_credentials=known_credentials).sanitize(value)
    if not result.available or result.redacted or type(result.value) is not str:
        return _PROVIDER_REQUEST_FAILED_COPY
    return result.value


def current_automatic_work():
    """Resolve automatic execution context only at the provider call boundary."""
    from tldw_chatbook.Agents.automatic_work_runtime import current_automatic_work as current

    return current()


def _check_automatic_dispatch() -> None:
    """Recheck live authority after waits, immediately before provider work."""
    automatic = current_automatic_work()
    if automatic is not None:
        automatic.check()


def _automatic_budget_tokens(
    payload: Mapping[str, Any] | None, *, provider: str, model: str
) -> int | None:
    """Require complete usage before applying the existing budget weights."""
    if not isinstance(payload, Mapping):
        return None
    fields = (
        ("prompt_tokens", "completion_tokens")
        if "prompt_tokens" in payload
        else ("input_tokens", "output_tokens")
        if "input_tokens" in payload
        else ("total_tokens",)
    )
    if any(type(payload.get(name)) is not int or payload[name] < 0 for name in fields):
        return None
    for name in ("cache_read_input_tokens", "cache_creation_input_tokens"):
        if name in payload and (type(payload[name]) is not int or payload[name] < 0):
            return None
    from tldw_chatbook.Agents.agent_service import budget_weighted_tokens

    return budget_weighted_tokens(
        {"usage": dict(payload)}, provider=provider, model=model
    )


@contextlib.contextmanager
def _automatic_generation(
    prepared: PreparedProviderRequest | None,
    signals: ConsoleProviderCallSignals | None,
) -> Iterator[None]:
    """Fence one physical generation and conservatively settle its outcome."""
    automatic = current_automatic_work()
    if automatic is None:
        yield
        return
    if prepared is None:
        from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused

        raise AutomaticWorkRefused("unprepared_call")
    reservation = automatic.begin_call(
        prepared.accounting.total_input_tokens,
        prepared.capacity.effective_response_tokens,
    )
    from tldw_chatbook.LLM_Calls.provider_outcomes import PRE_EFFECT_ERRORS

    completed = False
    pre_effect = False
    try:
        yield
        completed = True
    except PRE_EFFECT_ERRORS:
        pre_effect = True
        raise
    finally:
        actual = 0 if pre_effect else None
        if signals is not None and (completed or signals.reply_received):
            try:
                actual = _automatic_budget_tokens(
                    signals.usage_snapshot(),
                    provider=prepared.provider,
                    model=prepared.model,
                )
            except Exception:  # noqa: BLE001 - keep uncertain accounting conservative
                # A missing/malformed usage outcome keeps the full reservation.
                actual = None
        automatic.settle_call(reservation, actual)


def _cap_automatic_prepared(
    prepared: PreparedProviderRequest, output_cap: int
) -> PreparedProviderRequest:
    """Narrow output while retaining the exact validated and counted input."""
    return replace(
        prepared,
        capacity=replace(
            prepared.capacity,
            requested_response_tokens=min(
                prepared.capacity.requested_response_tokens, output_cap
            ),
            effective_response_tokens=min(
                prepared.capacity.effective_response_tokens, output_cap
            ),
        ),
    )


def safe_provider_error_copy(
    provider: str,
    exc: BaseException,
    *,
    known_credentials: tuple[str, ...] = (),
) -> str:
    """Return safe user-visible provider failure copy.

    Args:
        provider: Provider name associated with the failed request.
        exc: Exception raised by the provider adapter.
        known_credentials: The exact credentials the request carried; an
            echo of one in the provider's reason is hidden.

    Returns:
        Redacted user-facing error text that categorizes the failure without
        including raw exception content.
    """
    from tldw_chatbook.Chat.provider_error_reason import (
        CONTEXT_OVERFLOW_FIX,
        is_context_overflow_error,
        provider_error_category,
        provider_reason_for_exception,
    )

    category = provider_error_category(exc)
    overflow = is_context_overflow_error(exc)
    # The catalog name the user sees elsewhere ("NVIDIA NIM", not "nvidia");
    # an unmapped or custom-endpoint id stays as given (TASK-33002.14).
    provider_copy = _sanitized_provider_diagnostic(
        provider_display_name(provider) if provider else "unknown"
    )
    if provider_copy == _PROVIDER_REQUEST_FAILED_COPY:
        return provider_copy
    status_code = getattr(exc, "status_code", None)
    field = getattr(exc, "field", None)
    if (
        isinstance(exc, ChatConfigurationError)
        and status_code is None
        and isinstance(field, str)
        and field.isidentifier()
    ):
        # TASK-32369: a local check named the field it refused, so nothing
        # reached the provider. Only the field name is shown, never the
        # message. A status-less error without a field may be a reply that
        # could not be read (task-32342), so it keeps the copy below.
        return _sanitized_provider_diagnostic(
            f"Request to {provider_copy} not sent: it failed a local check on {field}."
        )
    status_copy = f" Status: {status_code}." if type(status_code) is int else ""
    # TASK-34100.5 AC#4: the provider's own allowlisted sentence, and the fix.
    reason = provider_reason_for_exception(exc, known_credentials=known_credentials)
    action_copy = (
        " Update the API key in Settings ▸ Providers & Models, or run "
        "Ctrl+P ▸ Setup: Run setup wizard."
        if category == "authentication failed"
        else CONTEXT_OVERFLOW_FIX if overflow else ""
    )
    head = f"Provider error from {provider_copy}: {category}.{status_copy}"
    if reason:
        # Review round 1 (F2): a reason the sanitizer rejects (a masked key
        # fragment, a hex id) drops alone -- never the category or the fix.
        # A reason with no final punctuation still ends its sentence before
        # the fix ("... try increasing it”. Start the server ...").
        quote_end = "”" if reason[-1:] in ".!?…" else "”."
        with_reason = _sanitized_provider_diagnostic(
            f"{head} {provider_copy} says: “{reason}{quote_end}{action_copy}",
            known_credentials=known_credentials,
        )
        if with_reason != _PROVIDER_REQUEST_FAILED_COPY:
            return with_reason
    return _sanitized_provider_diagnostic(f"{head}{action_copy}")


def _raise_if_context_overflow(
    exc: httpx.HTTPStatusError, *, provider: str, api_key: str | None
) -> None:
    """Report a request longer than a llama.cpp server's context, once.

    Review round 2 (V2-F3): the stream path's non-streaming fallback re-sent
    the identical, still-too-long request, and the failure read "provider
    returned HTTP 400 (...)" with no provider and no fix. An overflow is the
    same with or without streaming, so it is raised here, before the
    fallback, with the provider's sentence and the fix.

    Raises:
        ChatBadRequestError: When ``exc`` is a context-size refusal.
    """
    from tldw_chatbook.Chat.provider_error_reason import (
        attach_provider_reason,
        is_context_overflow_error,
    )

    if not is_context_overflow_error(exc):
        return
    credentials = (api_key or "",)
    status = exc.response.status_code
    error = ChatBadRequestError(provider=provider, status_code=status)
    error.context_overflow = True  # type: ignore[attr-defined]
    attach_provider_reason(error, exc.response, known_credentials=credentials)
    raise _gateway_sentence(ChatBadRequestError(
        safe_provider_error_copy(provider, error, known_credentials=credentials),
        provider=provider,
        status_code=status,
    ), console=True) from None


def _gateway_sentence(
    error: ChatAPIError, *, console: bool = False, image_rejected: bool = False
) -> ChatAPIError:
    """Mark ``error``: its message is this gateway's finished sentence.

    TASK-33621.11: describe_stream_failure then keeps it whole by type, not by
    finding "Status: N." in it; ``console`` also hands it to the Console row.
    """
    error.gateway_sentence = True
    error.image_input_rejected = image_rejected
    if console:
        error.console_copy = error.message
    return error


def _error_copy_for(copy_fn: Any, resolution: Any, exc: BaseException) -> str:
    """Run ``copy_fn``, handing the default the credential the call carried.

    Review round 1 (F3): an echo of the exact key is then hidden in place
    rather than collapsing the whole line. An injected formatter keeps its
    two-argument contract.
    """
    if copy_fn is safe_provider_error_copy:
        return safe_provider_error_copy(
            resolution.provider,
            exc,
            known_credentials=(getattr(resolution, "api_key", None) or "",),
        )
    return copy_fn(resolution.provider, exc)


def adapter_wire_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return adapter kwargs whose message rows a provider can serialize.

    The trace surface reissues recursively frozen rows (``freeze_json``) so
    the verifier can prove that what was recorded is identically what is
    dispatched -- and those exact objects must survive verification. Provider
    adapters then serialize with ``json``/``requests``, neither of which can
    encode a ``mappingproxy``: task-32342 died in request preparation on the
    first native tool-call continuation row (the nested ``tool_calls``
    mappings) and was reported to the user as a provider HTTP 400. Thawing
    happens here, after verification and immediately before adapter entry.

    Args:
        kwargs: Verified adapter kwargs carrying ``messages_payload``.

    Returns:
        A copy whose ``messages_payload`` rows are mutable JSON containers.
    """

    payload = kwargs.get("messages_payload")
    if not payload:
        return dict(kwargs)
    return {**kwargs, "messages_payload": [thaw_json(row) for row in payload]}


def _flight_capture(
    run_tag: str,
    seq: int,
    flight: dict[str, Any],
    status: str,
    usage_payload: dict[str, Any] | None,
) -> ExchangeCapture:
    """Build the immutable capture for one call's in-flight record.

    Normalizes THIS call's usage payload on its own (never a cross-call
    merge — the same disjoint-buckets rule the aggregate documents).
    """
    usage_json = None
    if usage_payload:
        try:
            usage = ProviderUsage.from_provider_payload(
                usage_payload, provider=flight["provider"], model=flight["model"]
            )
            usage_json = usage.to_json() if usage is not None else None
        except Exception:
            usage_json = None
    content, content_omitted = sanitize_capture_value_with_omission(
        "".join(flight["content"]),
        known_credentials=flight["known_credentials"],
    )
    tool_calls, tools_omitted = sanitize_capture_value_with_omission(
        deepcopy(flight["tool_calls"]),
        known_credentials=flight["known_credentials"],
    )
    credential_omissions = list(flight.get("credential_omission_inventory", ()))
    if content_omitted:
        credential_omissions.append("response.content")
    if tools_omitted:
        credential_omissions.append("response.tool_calls")
    request = flight["request"]
    if flight.get("pii_redaction_enabled") is True:
        redaction = redact_pii_value_for_ruleset_revision(
            {
                "request": request,
                "response_content": content,
                "response_tool_calls": tool_calls,
            },
            flight.get("pii_ruleset_revision_id") or BUILTIN_PII_RULESET_REVISION_ID,
        )
        projected = redaction.value
        if (
            redaction.available
            and isinstance(projected, Mapping)
            and set(projected) == {"request", "response_content", "response_tool_calls"}
        ):
            request = projected["request"]
            content = projected["response_content"]
            tool_calls = projected["response_tool_calls"]
        else:
            reason = redaction.omission_reason_code or PII_DETECTOR_UNAVAILABLE
            request = {"omitted": reason}
            content = f"[omitted: {reason}]"
            tool_calls = [{"omitted": reason}]
            credential_omissions.extend(
                path + ".pii_unavailable"
                for path in (
                    "request",
                    "response.content",
                    "response.tool_calls",
                )
            )
    return ExchangeCapture(
        run_tag=run_tag,
        seq=seq,
        created_at=flight["created_at"],
        provider=flight["provider"],
        model=flight["model"],
        endpoint=flight["endpoint"],
        request=request,
        response={
            # Sanitize once more after aggregation: individually harmless
            # sub-threshold chunks can form one data URI/base64 body.
            "content": content,
            "tool_calls": tool_calls,
            "synthetic_fallback": bool(flight.get("synthetic_fallback", False)),
            "truncation_inventory": tuple(
                flight.get("response_truncation_inventory", ())
            ),
            "credential_omission_inventory": tuple(sorted(set(credential_omissions))),
        },
        status=status,
        usage_json=usage_json,
        omitted_keys=tuple(
            sorted(set(flight["omitted_keys"]).union(credential_omissions))
        ),
        capture_detail=flight["capture_detail"],
    )


_PROVIDER_COPY_SOURCE = _copy_source_sys.modules[__name__]


def _tool_definition_rejection_copy(
    provider_message: str,
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    rejected_tool: str | None = None,
) -> str | None:
    """Delegate recovery copy while retaining the current defining dependencies."""
    from .refused_stream import _tool_definition_rejection_copy as render

    return render(
        _PROVIDER_COPY_SOURCE,
        provider_message,
        tools,
        rejected_tool=rejected_tool,
    )


_SETUP_PROBE_SCOPE = "tldw_chatbook.Chat.console_setup_probe_scope"  # TASK-34100.28: never imported here


def _record_send_failure(resolution: object, exc: BaseException) -> None:
    """Record a failed send's HTTP status for readiness (TASK-34100.2 AC#2).

    Only the status is read -- never the message -- and a status the ledger
    does not keep (anything but 401 or 404) records nothing. A 403 is never
    kept: only a 401 rejects a key (owner ruling, PR #2958).
    """
    status = getattr(exc, "status_code", None)
    if type(status) is not int:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    try:
        CONSOLE_SEND_OUTCOMES.record_status(
            getattr(resolution, "provider", ""),
            getattr(resolution, "model", None),
            getattr(resolution, "api_key", None),
            status,
        )
    except Exception:  # noqa: BLE001 - readiness bookkeeping never masks the failure
        logger.debug("console_send_outcome_record_failed")


def _provider_error_copy_with_model_recovery(
    copy: str,
    *,
    model: str | None,
    status_code: int | None,
    provider_message: str = "",
    tools: Sequence[Mapping[str, Any]] | None = None,
    refused_stream: bool = False,
    model_unavailable: bool = False,
    rejected_tool: str | None = None,
) -> str:
    """Delegate recovery copy while retaining the current defining dependencies."""
    from .refused_stream import _provider_error_copy_with_model_recovery as render

    return render(
        _PROVIDER_COPY_SOURCE,
        copy,
        model=model,
        status_code=status_code,
        provider_message=provider_message,
        tools=tools,
        refused_stream=refused_stream,
        model_unavailable=model_unavailable,
        rejected_tool=rejected_tool,
    )


def _safe_model_id(model: str | None) -> str:
    """Delegate recovery copy while retaining the current defining dependencies."""
    from .refused_stream import _safe_model_id as render

    return render(
        _PROVIDER_COPY_SOURCE,
        model,
    )


def normalize_llamacpp_base_url(api_url: str | None) -> str:
    """Return the llama.cpp origin root used before appending OpenAI paths.

    Args:
        api_url: User or config-provided llama.cpp endpoint.

    Returns:
        Normalized origin/base path for llama.cpp HTTP calls.
    """
    raw_url = str(api_url or "").strip()
    if not raw_url:
        return DEFAULT_LLAMACPP_BASE_URL

    # TASK-40300: a query or fragment is never dropped by rebuilding the URL;
    # the contract refuses the value, so every check after this one must too.
    if "?" in raw_url or "#" in raw_url:
        return raw_url
    # TASK-39151: only a loopback spelling typed without a scheme is read as
    # http://, the contract's rule; any other stays schemeless and invalid.
    candidate = read_schemeless_loopback(raw_url)
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return raw_url.rstrip("/")

    path = parsed.path.rstrip("/")
    normalized_endpoint_paths = {
        "/v1",
        "/v1/models",
        "/models",
        "/v1/chat/completions",
        "/chat/completions",
        "/completion",
        "/completions",
    }
    if path.lower() in normalized_endpoint_paths:
        path = ""
    normalized = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            path,
            "",
            "",
            "",
        )
    ).rstrip("/")
    return normalized or DEFAULT_LLAMACPP_BASE_URL


@dataclass(frozen=True)
class LlamaCppProviderConfig:
    """Configuration needed to resolve a llama.cpp-compatible provider.

    Attributes:
        base_url: llama.cpp server base URL.
        explicit_model: Session-selected model, when present.
        configured_model: Provider-configured fallback model.
        temperature: Optional sampling temperature.
        top_p: Optional nucleus sampling value.
        min_p: Optional min-p sampling value.
        top_k: Optional top-k sampling value.
        max_tokens: Optional response token limit.
        seed: Optional deterministic generation seed.
        presence_penalty: Optional presence penalty value.
        frequency_penalty: Optional frequency penalty value.
        reasoning_effort: Optional OpenAI-style reasoning effort.
        reasoning_summary: Optional OpenAI-style reasoning summary detail.
        verbosity: Optional OpenAI-style verbosity hint.
        thinking_effort: Optional Anthropic-style thinking effort.
        thinking_budget_tokens: Optional Anthropic-style thinking token budget.
        streaming: Whether streaming responses are requested.
    """

    base_url: str = DEFAULT_LLAMACPP_BASE_URL
    explicit_model: str | None = None
    configured_model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_key_source: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    min_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    verbosity: str | None = None
    thinking_effort: str | None = None
    thinking_budget_tokens: int | None = None
    streaming: bool = True


@dataclass(frozen=True)
class ConsoleProviderResolution:
    """Provider readiness result used by Console send and recovery UI.

    Attributes:
        provider: Display provider selected for the session.
        base_url: Session endpoint value, when applicable.
        model: Model selected for the request.
        ready: Whether the provider has enough configuration to send.
        visible_copy: User-visible blocker or recovery copy.
        readiness_key: Normalized key used for readiness checks.
        execution_key: Provider key passed to ``chat_api_call``.
        selected_provider: Raw selection id before any family flattening —
            ``custom-ep:<slug>`` when the selection named a registry
            endpoint, else ``""`` (plain and alias selections keep the
            execution/display keys as their only identity). Spawn routing
            and the streaming adapter's same-target decision read this so a
            child of ``custom-ep:<slug>`` is never conflated with the
            built-in family the endpoint executes through.
        api_key: Resolved API key, omitted from repr output.
        api_key_source: Human-readable source of the resolved API key.
        temperature: Optional sampling temperature.
        top_p: Optional nucleus sampling value.
        min_p: Optional min-p sampling value.
        top_k: Optional top-k sampling value.
        max_tokens: Optional response token limit.
        streaming: Whether streaming responses are requested.
        prompt_caching: Opt-in for the Anthropic per-turn ``cache_control``
            breakpoint. Set only for Anthropic resolutions (and only when
            ``[caching] anthropic_enabled`` is on); ``None`` everywhere else,
            which drops the kwarg entirely in ``_chat_api_kwargs``.
        api_mode: Pinned QwenCloud or DeepSeek wire mode; ``None`` elsewhere.
    """

    provider: str
    base_url: str
    model: str | None
    ready: bool
    visible_copy: str = ""
    readiness_key: str = ""
    execution_key: str = ""
    selected_provider: str = ""
    api_key: str | None = field(default=None, repr=False)
    api_key_source: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    min_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    verbosity: str | None = None
    thinking_effort: str | None = None
    thinking_budget_tokens: int | None = None
    streaming: bool = True
    prompt_caching: bool | None = None
    api_mode: str | None = None
    continuation_protocol: str | None = None
    request_timeout: float | None = None
    request_retries: int | None = None
    request_retry_delay: float | None = None
    resolved_destination: ConsoleResolvedDestination | None = None
    context_window: ContextWindowResolution | None = field(default=None, kw_only=True)
    endpoint_provenance: ConsoleEndpointProvenance = (
        ConsoleEndpointProvenance.DURABLE_CONFIGURATION
    )
    thinking_stream_disposition: ReasoningDisposition = "ignored"
    thinking_round_trip_version: int | None = None
    reasoning_replay: ReasoningReplayPolicy | None = field(default=None, kw_only=True)
    local_structured_thinking: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        valid_disposition = self.thinking_stream_disposition in {
            "displayable",
            "proprietary",
            "ignored",
        }
        valid_version = (
            self.thinking_round_trip_version is None
            if self.thinking_stream_disposition == "ignored"
            else type(self.thinking_round_trip_version) is int
            and self.thinking_round_trip_version in SUPPORTED_THINKING_ENVELOPE_VERSIONS
        )
        if not valid_disposition or not valid_version:
            raise ValueError("Invalid provider thinking capability.")

    @property
    def may_emit_thinking(self) -> bool:
        """Whether this frozen adapter target can emit typed thinking evidence."""
        return (
            self.thinking_stream_disposition != "ignored"
            or self.local_structured_thinking
        )


def _freeze_auxiliary_value(value: Any) -> Any:
    """Copy a JSON-safe request value into an immutable representation."""

    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Auxiliary mapping keys must be strings.")
        return MappingProxyType(
            {key: _freeze_auxiliary_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_auxiliary_value(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Auxiliary numeric values must be finite.")
        return value
    raise TypeError(
        "Auxiliary values must be JSON-safe scalars, mappings, or sequences."
    )


def _thaw_auxiliary_value(value: Any) -> Any:
    """Return provider-compatible mutable containers from frozen request data."""

    if isinstance(value, Mapping):
        return {str(key): _thaw_auxiliary_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_auxiliary_value(item) for item in value]
    return value


def _validate_auxiliary_content(role: str, content: Any) -> None:
    """Accept text or the exact provider-visible Console image-part shape."""

    if isinstance(content, str):
        return
    if not isinstance(content, (list, tuple)) or not content:
        raise TypeError("Auxiliary message content must be text or content parts.")
    if role != "user":
        raise ValueError("Auxiliary multimodal content must use the user role.")
    for part in content:
        if not isinstance(part, Mapping):
            raise TypeError("Auxiliary content parts must be mappings.")
        part_type = part.get("type")
        if part_type == "text":
            if set(part) != {"type", "text"} or not isinstance(part.get("text"), str):
                raise ValueError("Auxiliary text parts are invalid.")
            continue
        if part_type != "image_url" or set(part) != {"type", "image_url"}:
            raise ValueError("Auxiliary content part type is unsupported.")
        image_url = part.get("image_url")
        if not isinstance(image_url, Mapping) or set(image_url) != {"url"}:
            raise ValueError("Auxiliary image parts are invalid.")
        url = image_url.get("url")
        if not isinstance(url, str):
            raise ValueError("Auxiliary image parts are invalid.")
        header, separator, encoded = url.partition(",")
        if (
            not separator
            or not header.startswith("data:image/")
            or not header.endswith(";base64")
            or not encoded
        ):
            raise ValueError("Auxiliary image parts require inline image data.")


@dataclass(frozen=True)
class AuxiliaryCompletionRequest:
    """Immutable, content-sensitive input to one auxiliary provider call."""

    resolution: ConsoleProviderResolution = field(repr=False)
    messages: tuple[Mapping[str, Any], ...] = field(repr=False)
    response_format: Mapping[str, Any] | None = field(repr=False)
    max_output_tokens: int
    sensitive: Literal[True] = True

    def __post_init__(self) -> None:
        if not isinstance(self.resolution, ConsoleProviderResolution):
            raise TypeError("resolution must be a ConsoleProviderResolution")
        if not self.resolution.ready:
            raise ValueError("Pinned provider resolution is not ready.")
        if (
            not isinstance(self.resolution.model, str)
            or not self.resolution.model.strip()
        ):
            raise ValueError("Pinned provider model is required.")
        if not isinstance(self.messages, tuple) or not self.messages:
            raise TypeError("messages must be a non-empty tuple")

        frozen_messages: list[Mapping[str, Any]] = []
        for message in self.messages:
            if not isinstance(message, Mapping):
                raise TypeError("Each auxiliary message must be a mapping.")
            if set(message) != {"role", "content"}:
                raise ValueError("Auxiliary messages contain only role and content.")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not role.strip():
                raise ValueError("Auxiliary message role is required.")
            _validate_auxiliary_content(role, content)
            frozen_messages.append(
                cast(Mapping[str, Any], _freeze_auxiliary_value(message))
            )

        if self.response_format is not None and not isinstance(
            self.response_format, Mapping
        ):
            raise TypeError("response_format must be a mapping or None")
        if isinstance(self.max_output_tokens, bool) or not isinstance(
            self.max_output_tokens, int
        ):
            raise TypeError("max_output_tokens must be an integer")
        if not 0 < self.max_output_tokens <= MAX_AUXILIARY_OUTPUT_TOKENS:
            raise ValueError(
                f"max_output_tokens must be between 1 and {MAX_AUXILIARY_OUTPUT_TOKENS}"
            )
        if self.sensitive is not True:
            raise ValueError("Auxiliary completions must be sensitive.")

        object.__setattr__(self, "messages", tuple(frozen_messages))
        if self.response_format is not None:
            object.__setattr__(
                self,
                "response_format",
                cast(Mapping[str, Any], _freeze_auxiliary_value(self.response_format)),
            )


@dataclass(frozen=True)
class AuxiliaryCompletionResult:
    """Exact text and pinned provider identity returned by an auxiliary call."""

    provider: str
    model: str
    text: str = field(repr=False)
    usage: ProviderUsage | None = None


@dataclass(frozen=True)
class _QueueItem:
    kind: str
    text: str = ""
    payload: Any = None
    synthetic: bool = False
    # F5: the real HTTP status, carried alongside the (already-redacted)
    # text -- never re-derived by parsing that text back out. `None` means
    # "no real status available" (a bare RuntimeError, say), which the
    # consumer maps to ChatProviderError's own upstream-error default.
    status_code: int | None = None
    adapter_error: BaseException | None = None
    # TASK-32369: the failure never left the client (a status-less
    # ChatConfigurationError), so the consumer must not report a provider 502.
    local: bool = False
    # TASK-33621.11: the provider refused the image input (classified from
    # the original error's status and body, which the projection drops).
    image_rejected: bool = False

    @classmethod
    def content(cls, text: str, *, synthetic: bool = False) -> "_QueueItem":
        return cls("content", text, synthetic=synthetic)

    @classmethod
    def error(
        cls, text: str, status_code: int | None = None, *,
        typed_error: ChatAPIError | None = None,
        local: bool = False,
        image_rejected: bool = False,
    ) -> _QueueItem:
        return cls(
            "error", text, status_code=status_code, payload=typed_error,
            local=local, image_rejected=image_rejected,
        )

    @classmethod
    def trace_verification_error(cls) -> "_QueueItem":
        """Carry only a typed, content-free verification failure."""

        return cls("trace_verification_error")

    @classmethod
    def trace_persistence_error(cls, boundary: object | None = None) -> "_QueueItem":
        """Carry only a typed, content-free pre-dispatch write failure."""

        return cls("trace_persistence_error", payload=boundary)

    @classmethod
    def done(cls) -> "_QueueItem":
        return cls("done")

    @classmethod
    def native_tool_calls(
        cls,
        calls: tuple[dict, ...],
        metadata: ProviderTurnMetadata | None = None,
    ) -> "_QueueItem":
        return cls("tool_calls", payload=ProviderToolCalls(calls, metadata=metadata))

    @classmethod
    def thinking(cls, event: ProviderStreamItem) -> "_QueueItem":
        return cls("thinking", payload=event)


def iter_voice_visible_blocks(text: str) -> Iterator[str]:
    """Split a provider item into independently valid 4 KiB UTF-8 blocks."""
    raw = text.encode("utf-8")
    start = 0
    while start < len(raw):
        end = min(start + 4096, len(raw))
        while end < len(raw) and raw[end] & 0xC0 == 0x80:
            end -= 1
        yield raw[start:end].decode("utf-8")
        start = end


@dataclass(frozen=True)
class ProviderTurnMetadata:
    """Typed terminal state for one completed provider call."""

    finish_reason: str
    provider_continuation: ProviderContinuationCheckpoint | None = field(
        default=None, repr=False
    )
    usage: Mapping[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ProviderToolCalls:
    """Accumulated native tool-calls, yielded as ``stream_chat``'s FINAL
    item -- and only when the caller passed ``tools=``. Plain Console sends
    never receive one. ``tool_calls`` entries are OpenAI-shape dicts with
    streaming fragments already merged."""

    tool_calls: tuple[dict, ...]
    metadata: ProviderTurnMetadata | None = field(default=None, repr=False)


class _NativePrefillCallOutput:
    """One completed native call's generated display and protected tool record."""

    def __init__(
        self, prepared: PreparedProviderRequest, resolution: ConsoleProviderResolution
    ):
        from .reasoning_prefill_output import PrefillOutputProjector

        active = [
            group.checkpoint
            for group in prepared.continuation_groups
            if group.checkpoint.state == "active"
        ]
        if len(active) > 1:
            raise ContinuationConflictError("Multiple active continuation owners.")
        self.current = active[0] if active else None
        self.enabled = prepared.reasoning_prefill is not None or (
            self.current is not None
            and self.current.provider in {"llama_cpp", "deepseek"}
        )
        self.projector = None
        native_target = self.current.native_target if self.current else None
        if prepared.reasoning_prefill is not None:
            capability = prepared.reasoning_prefill_capability
            assert capability is not None
            self.projector = PrefillOutputProjector(
                prepared.reasoning_prefill.value.text,
                capability.echo,
                echo_prefix_rule=capability.echo_prefix_rule,
            )
            if capability.target.provider == "llama_cpp":
                native_target = NativeContinuationTarget(
                    **{
                        key: getattr(capability.target, key)
                        for key in (
                            "endpoint_key",
                            "server_version",
                            "template_sha256",
                            "served_model_sha256",
                        )
                    }
                )
        self.target = ContinuationRestoreTarget(
            provider=resolution.execution_key or resolution.provider,
            model=resolution.model or "",
            protocol=_thinking_protocol(resolution),
            api_base_url=resolution.base_url,
            native_target=native_target,
            selected_provider=resolution.selected_provider or resolution.provider,
        )
        self.reasoning = []
        self.answer = []
        self.terminal = False

    def feed(self, item: ProviderStreamItem) -> ProviderStreamItem | None:
        if not self.enabled:
            return item
        if isinstance(item, ProviderThinkingDelta):
            self.reasoning.append(item.text)
            if self.projector is not None:
                text = self.projector.feed(item.text)
                return (
                    replace(item, text=text, prefill_replay_eligible=False)
                    if text
                    else None
                )
        elif isinstance(item, str):
            self.answer.append(item)
        elif isinstance(item, ProviderToolCalls):
            self.terminal = True
            return replace(
                item, metadata=self._metadata(item.tool_calls, item.metadata)
            )
        return item

    def _metadata(
        self, calls: tuple[dict, ...], prior: ProviderTurnMetadata | None = None
    ) -> ProviderTurnMetadata:
        from .reasoning_prefill import PrefillUnsupportedError

        from tldw_chatbook.Chat.provider_continuation import (
            build_native_tool_continuation,
        )

        if not calls and not "".join(self.answer).strip():
            raise PrefillUnsupportedError(
                "Native reasoning response has no final answer."
            )
        if self.projector is not None:
            self.projector.finish()
        candidate = build_native_tool_continuation(
            current=self.current,
            target=self.target,
            assistant_content="".join(self.answer),
            reasoning_text=self.projector.continuation_text
            if self.projector
            else "".join(self.reasoning),
            tool_calls=list(calls),
        )
        if prior is not None and prior.provider_continuation is not None:
            # Hosted adapters also report their terminal usage and canonical
            # checkpoint. The native projection owns the authored boundary.
            if (
                self.target.provider != "deepseek"
                or prior.provider_continuation.provider != "deepseek"
                or prior.provider_continuation.protocol != self.target.protocol
            ):
                raise ValueError("Native continuation has conflicting ownership.")
        return ProviderTurnMetadata(
            finish_reason=prior.finish_reason
            if prior
            else ("tool_calls" if calls else "stop"),
            provider_continuation=candidate,
            usage=prior.usage if prior else None,
        )

    def finish(self) -> ProviderToolCalls | None:
        from .reasoning_prefill import PrefillUnsupportedError

        if not self.enabled:
            return None
        if self.projector is not None:
            self.projector.finish()
        if not self.terminal and not "".join(self.answer).strip():
            raise PrefillUnsupportedError(
                "Native reasoning response has no final answer."
            )
        if not self.terminal and self.current is not None:
            return ProviderToolCalls((), metadata=self._metadata(()))
        return None


ProviderStreamItem = (
    str
    | ProviderToolCalls
    | ProviderThinkingDelta
    | ProviderProprietaryThinkingEvidence
)


@dataclass(frozen=True, slots=True)
class _ProviderStreamEmission:
    """One internal stream item plus whether its UI copy is synthetic."""

    item: ProviderStreamItem = field(repr=False)
    synthetic: bool = False


@dataclass(slots=True)
class _TraceResponseAccumulator:
    """Retain only a bounded semantic prefix for trace settlement."""

    _items: list[ProviderStreamItem] = field(default_factory=list, repr=False)
    _retained_bytes: int = 0
    omission_reason: str | None = None
    semantic_observed: bool = False
    synthetic_observed: bool = False

    @property
    def items(self) -> tuple[ProviderStreamItem, ...]:
        return tuple(self._items)

    def observe(self, item: ProviderStreamItem, *, synthetic: bool) -> bool:
        """Return whether this is the first real provider semantic item."""

        if synthetic:
            self.synthetic_observed = True
            return False
        first_semantic = not self.semantic_observed
        self.semantic_observed = True
        if self.omission_reason is not None:
            return first_semantic
        if len(self._items) >= MAX_TRACE_RESPONSE_ITEMS:
            self._omit("response_item_limit")
            return first_semantic
        item_bytes = _trace_response_item_bytes(item)
        if (
            item_bytes is None
            or self._retained_bytes + item_bytes > _max_trace_accumulated_bytes()
        ):
            self._omit("response_accumulation_limit")
            return first_semantic
        self._items.append(_retained_trace_response_item(item))
        self._retained_bytes += item_bytes
        return first_semantic

    def _omit(self, reason: str) -> None:
        self._items.clear()
        self._retained_bytes = 0
        self.omission_reason = reason


def _mark_trace_response_started(boundary: object | None) -> None:
    marker = getattr(boundary, "mark_response_started", None)
    if not callable(marker):
        return
    try:
        marker()
    except Exception as exc:
        logger.warning("trace_response_checkpoint_failed: {}", type(exc).__name__)


def _bind_legacy_capture_to_trace_call(
    signals: ConsoleProviderCallSignals | None,
    boundary: object | None,
) -> None:
    """Best-effort bind one legacy shadow capture to a normalized call."""

    if signals is None or boundary is None:
        return
    identity = getattr(boundary, "identity", None)
    try:
        signals.bind_trace_capture_identity(
            getattr(identity, "run_id"),
            getattr(identity, "call_sequence"),
        )
    except Exception as exc:
        logger.warning("trace_capture_identity_bind_failed: {}", type(exc).__name__)


async def _settle_trace_response(
    boundary: object | None,
    items: Sequence[ProviderStreamItem],
    *,
    outcome: TraceCallState,
    usage: Mapping[str, object] | None,
    response_omission: str | None = None,
    signals: ConsoleProviderCallSignals | None = None,
) -> None:
    # ADR-097 boot ratchet: settlement loads on first trace settlement.
    from tldw_chatbook.Chat.console_voice_trace_gateway import (
        ProvisionalVoiceTraceCallBoundary,
    )
    from tldw_chatbook.Chat.console_trace_settlement import TraceResponseOmission

    envelope = (
        TraceResponseOmission(response_omission)
        if response_omission is not None
        else None
        if outcome in {TraceCallState.ERROR, TraceCallState.STOPPED} and not items
        else _provider_response_envelope(items)
    )
    preparer = getattr(boundary, "prepare_response_settlement", None)
    if callable(preparer):
        try:
            handoff = preparer(envelope, outcome, usage)
            if handoff is not None:
                if outcome is TraceCallState.ERROR and envelope is None:
                    # An intermediate failed attempt has no canonical response
                    # to link. Its assistant owner remains live across retries;
                    # waiting for that owner's final save deadlocks admission.
                    async def settle_failed_attempt() -> bool:
                        if await asyncio.to_thread(handoff.settle, None):
                            return True
                        # Retain failed writes in the run's settlement custody
                        # so terminal persistence and teardown can retry them.
                        return (
                            signals is not None
                            and await signals.publish_trace_settlement(handoff)
                        )

                    completion = asyncio.create_task(settle_failed_attempt())
                    owned = signals is not None and signals.register_provider_work(
                        completion, lambda: None
                    )
                    try:
                        settled_or_retained = await asyncio.shield(completion)
                    finally:
                        if not owned and not completion.done():
                            await asyncio.shield(completion)
                    if settled_or_retained:
                        return
                if signals is not None and await signals.publish_trace_settlement(
                    handoff
                ):
                    return
                settle = getattr(handoff, "settle", None)
                if callable(settle):
                    settle(None)
                    return
        except Exception as exc:
            logger.warning("trace_response_handoff_failed: {}", type(exc).__name__)
    settler = getattr(boundary, "settle_response", None)
    if not callable(settler):
        return
    try:
        if type(boundary) is ProvisionalVoiceTraceCallBoundary:
            completion = asyncio.create_task(asyncio.to_thread(settler, envelope, outcome, usage))
            owned = signals is not None and signals.register_provider_work(completion, lambda: None)
            try:
                await asyncio.shield(completion)
            finally:
                if not owned and not completion.done():
                    await asyncio.shield(completion)
        else:
            settler(envelope, outcome, usage)
    except Exception as exc:
        logger.warning("trace_response_settlement_failed: {}", type(exc).__name__)


def _provider_response_envelope(
    items: Sequence[ProviderStreamItem],
) -> dict[str, object] | None:
    """Assemble one normalized provider-facing response without UI copy."""

    if not items:
        return {"role": "assistant", "content": ""}
    envelope: dict[str, object] = {
        "role": "assistant",
        "content": "".join(item for item in items if isinstance(item, str)),
    }
    tool_calls = [
        deepcopy(call)
        for item in items
        if isinstance(item, ProviderToolCalls)
        for call in item.tool_calls
    ]
    if tool_calls:
        envelope["tool_calls"] = tool_calls
    thinking = [
        {
            "text": item.text,
            "provider": item.provider,
            "model": item.model,
            "protocol": item.protocol,
            "source_format": item.source_format,
        }
        for item in items
        if isinstance(item, ProviderThinkingDelta)
    ]
    if thinking:
        envelope["thinking"] = thinking
    proprietary = [
        {
            "provider": item.provider,
            "model": item.model,
            "protocol": item.protocol,
            "source_format": item.source_format,
        }
        for item in items
        if isinstance(item, ProviderProprietaryThinkingEvidence)
    ]
    if proprietary:
        envelope["proprietary_thinking_evidence"] = proprietary
    return envelope


def _json_escaped_string_bytes(text: str) -> int | None:
    """Length of ``text`` as a JSON string literal, without serializing.

    TASK-34962: the per-token hot path must not build an envelope and run a
    full ``json.dumps`` per chunk. With ``ensure_ascii=False`` only quotes,
    backslashes and C0 control characters gain escape bytes (newline/tab/
    carriage return -- the realistic ones in model text -- add exactly one
    each); everything else serializes to its own UTF-8 bytes. ``+2`` covers
    the surrounding quotes. Exotic control characters would undercount by
    at most five bytes each -- immaterial for the accumulation bound.
    Returns ``None`` for text JSON cannot encode.
    """
    try:
        encoded = text.encode("utf-8")
    except ValueError:
        return None
    escapes = (
        text.count('"')
        + text.count("\\")
        + text.count("\n")
        + text.count("\r")
        + text.count("\t")
    )
    return len(encoded) + escapes + 2


def _trace_response_item_bytes(item: ProviderStreamItem) -> int | None:
    """Measure one normalized semantic item without retaining its raw value.

    Text deltas (content and thinking -- the per-token cases) take the
    cheap length-plus-escape path with a fixed envelope-wrapper allowance
    (``{"content":...,"role":"assistant"}`` / the thinking evidence dict
    keys). Structured items are rare per response and keep the exact
    envelope serialization.
    """
    text_bytes: int | None
    wrapper = 0
    if isinstance(item, str):
        text_bytes = _json_escaped_string_bytes(item)
        wrapper = len('{"content":') + len(',"role":"assistant"}')  # 31
    elif isinstance(item, ProviderThinkingDelta):
        text_bytes = _json_escaped_string_bytes(item.text)
        # thinking-evidence dict: fixed keys + the item's own short metadata
        wrapper = (
            len('{"role":"assistant","content":"","thinking":[{"text":')
            + len(item.provider)
            + len(item.model)
            + len(item.protocol)
            + len(item.source_format)
            + len(',"provider":"","model":"","protocol":"","source_format":""}]}')
        )
    else:
        text_bytes = None
    if text_bytes is not None:
        return text_bytes + wrapper
    try:
        envelope = _provider_response_envelope((item,))
        return len(
            json.dumps(
                envelope,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        )
    except (TypeError, ValueError):
        return None


def _retained_trace_response_item(item: ProviderStreamItem) -> ProviderStreamItem:
    """Detach bounded semantic tool data from non-envelope metadata."""

    if isinstance(item, ProviderToolCalls):
        return ProviderToolCalls(
            tuple(deepcopy(call) for call in item.tool_calls),
            metadata=None,
        )
    return item


@dataclass(frozen=True, slots=True)
class _LocalCompletionResult:
    items: tuple[ProviderStreamItem, ...] = field(repr=False)
    capture_failed: bool = False


def _unpack_local_completion_result(
    result: str | _LocalCompletionResult | tuple[ProviderStreamItem, ...],
) -> tuple[tuple[ProviderStreamItem, ...], bool]:
    if isinstance(result, _LocalCompletionResult):
        return result.items, result.capture_failed
    if isinstance(result, str):
        return (result,), False
    return result, False


_local_reasoning_sink: ContextVar[Callable[[Mapping[str, Any]], bool] | None] = (
    ContextVar("console_local_reasoning_sink", default=None)
)


def _structured_local_thinking(
    item: Mapping[str, Any],
    *,
    provider: str,
    model: str,
    protocol: str,
    native_deepseek: bool = False,
) -> ProviderThinkingDelta | None:
    if not (native_deepseek and provider == "deepseek") and (
        not supports_local_reasoning(provider, model) or "kimi" in model.lower()
    ):
        return None
    choices = item.get("choices")
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
    ):
        return None
    row = choices[0].get("delta") or choices[0].get("message")
    if not isinstance(row, Mapping):
        return None
    key = (
        "reasoning"
        if provider.lower() in {"ollama", "local_ollama"}
        else "reasoning_content"
    )
    text = row.get(key)
    if isinstance(text, str) and text:
        return ProviderThinkingDelta(
            text=text,
            provider=provider,
            model=model,
            protocol=protocol,
            source_format=key,
        )
    return None


def _local_thinking_delta(
    text: str,
    *,
    provider: str,
    model: str,
    protocol: str,
) -> ProviderThinkingDelta:
    return ProviderThinkingDelta(
        text=text,
        provider=provider,
        model=model,
        protocol=protocol,
        source_format="start_anchored_think",
    )


def _split_local_completion_items(
    text: str,
    *,
    provider: str,
    model: str,
    protocol: str,
) -> _LocalCompletionResult:
    splitter = StartAnchoredThinkSplitter()
    update = splitter.feed(text)
    terminal = splitter.flush()
    items: list[ProviderStreamItem] = []
    thinking = update.thinking + terminal.thinking
    content = update.content + terminal.content
    if thinking:
        items.append(
            _local_thinking_delta(
                thinking,
                provider=provider,
                model=model,
                protocol=protocol,
            )
        )
    if content:
        items.append(content)
    return _LocalCompletionResult(
        items=tuple(items),
        capture_failed=terminal.status == "failed",
    )


def _thinking_protocol(resolution: ConsoleProviderResolution) -> str:
    return resolution.continuation_protocol or resolution.api_mode or "chat_completions"


def _proprietary_thinking_event(
    response: Any,
    resolution: ConsoleProviderResolution,
) -> ProviderProprietaryThinkingEvidence | None:
    if resolution.thinking_stream_disposition != "proprietary":
        return None
    try:
        turn = response.terminal_turn
    except AttributeError:
        return None
    if not isinstance(turn, HostedChatTurn):
        raise ChatProviderError("Provider terminal metadata is malformed.")
    if not turn.reasoning_content:
        return None
    return ProviderProprietaryThinkingEvidence(
        provider=resolution.execution_key or resolution.provider,
        model=cast(str, resolution.model),
        protocol=_thinking_protocol(resolution),
        source_format="reasoning_content",
    )


def _provider_turn_metadata(response: Any) -> ProviderTurnMetadata | None:
    """Read one provider-local terminal turn after clean exhaustion."""

    try:
        turn = response.terminal_turn
    except AttributeError:
        return None
    if not isinstance(turn, HostedChatTurn):
        raise ChatProviderError("Provider terminal metadata is malformed.")
    candidate = getattr(response, "provider_continuation", None)
    if candidate is not None and not isinstance(
        candidate, ProviderContinuationCheckpoint
    ):
        raise ChatProviderError("Provider continuation metadata is malformed.")
    usage = deepcopy(turn.usage) if isinstance(turn.usage, Mapping) else None
    return ProviderTurnMetadata(
        finish_reason=turn.finish_reason,
        provider_continuation=candidate,
        usage=usage,
    )


_PRESERVED_FRAGMENT_EXTRAS = frozenset(
    {
        # Gemini 3 thought signatures — must round-trip verbatim (task-266).
        "google_thought_signature",
        # Cohere v2 tool_plan text, echoed back on the request's assistant
        # tool_calls turn (task-267).
        "cohere_tool_plan",
    }
)


class _ToolCallAccumulator:
    """Merges OpenAI streaming ``delta.tool_calls`` fragments (and
    non-streaming ``message.tool_calls`` entries) into complete calls."""

    def __init__(self) -> None:
        self._by_index: dict[int, dict] = {}

    def feed_payload(self, payload: Any, *, native: bool = False) -> None:
        if not isinstance(payload, Mapping):
            return
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, Mapping):
            return
        if native:
            for key in ("message", "delta"):
                row = first.get(key)
                calls = row.get("tool_calls") if isinstance(row, Mapping) else None
                if calls is not None and (
                    not isinstance(calls, list)
                    or any(not isinstance(call, Mapping) for call in calls)
                ):
                    raise ChatProviderError(
                        "Native local tool response is invalid.", provider="llama_cpp"
                    )
        message = first.get("message")
        if isinstance(message, Mapping):
            for i, raw in enumerate(message.get("tool_calls") or []):
                if isinstance(raw, Mapping):
                    self._merge(i, raw)
        delta = first.get("delta")
        if isinstance(delta, Mapping):
            for raw in delta.get("tool_calls") or []:
                if isinstance(raw, Mapping):
                    try:
                        index = int(raw.get("index", 0))
                    except (TypeError, ValueError):
                        index = 0
                    self._merge(index, raw)

    def _merge(self, index: int, fragment: Mapping[str, Any]) -> None:
        if index not in self._by_index:
            self._by_index[index] = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
        entry = self._by_index[index]
        if fragment.get("id"):
            entry["id"] = str(fragment["id"])
        if fragment.get("type"):
            entry["type"] = str(fragment["type"])
        function = fragment.get("function")
        if isinstance(function, Mapping):
            if function.get("name"):
                entry["function"]["name"] = str(function["name"])
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                entry["function"]["arguments"] += arguments
            elif isinstance(arguments, Mapping):
                entry["function"]["arguments"] = json.dumps(arguments)
        # Preserve KNOWN provider-specific extra keys verbatim (last-wins;
        # falsy-but-present survives, None drops) — e.g. Gemini 3 thought
        # signatures, which the request converter must echo back (task-266
        # live gate). Allow-listed rather than open-ended so a quirky
        # provider can't inject arbitrary keys that get echoed into the
        # next request (PR #662 final-review minor).
        for key in _PRESERVED_FRAGMENT_EXTRAS:
            if key in fragment and fragment[key] is not None:
                entry[key] = fragment[key]

    def validated_native_calls(self) -> tuple[dict, ...]:
        """Refuse incomplete native output instead of treating it as empty."""
        calls = self.calls()
        valid = len(calls) == len(self._by_index)
        ids = set()
        for call in calls:
            valid = (
                valid
                and bool(call["id"])
                and call["id"] not in ids
                and call["type"] == "function"
            )
            ids.add(call["id"])
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (ValueError, TypeError):
                valid = False
            else:
                valid = valid and isinstance(arguments, dict)
        if not valid:
            raise ChatProviderError(
                "Native local tool response is invalid.", provider="llama_cpp"
            )
        return calls

    def calls(self) -> tuple[dict, ...]:
        # Numeric index order, not first-seen order: the provider's index
        # field defines the batch's array position, and fragments may arrive
        # interleaved/out of order (PR #648 review).
        return tuple(
            self._by_index[i]
            for i in sorted(self._by_index)
            if self._by_index[i]["function"]["name"]
        )


def _decode_stream_item(item: Any) -> Any:
    """Best-effort payload decode for accumulator teeing: mappings pass
    through; SSE ``data: {...}`` strings/bytes are JSON-decoded; anything
    else (comments, [DONE], junk) yields None."""
    if isinstance(item, Mapping):
        return item
    if isinstance(item, bytes):
        try:
            item = item.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(item, str):
        return None
    data = item.strip()
    if data.startswith("data:"):
        data = data.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


def _tee_tool_calls(response: Any, accumulator: _ToolCallAccumulator) -> Any:
    """Feed every provider item through ``accumulator``, unchanged, for the
    three shapes ``chat_api_call`` returns: a full mapping (non-streaming),
    an iterator of mappings, or an iterator of SSE strings."""
    if isinstance(response, Mapping):
        try:
            accumulator.feed_payload(response)
        except BaseException:
            close = getattr(response, "close", None)
            if callable(close):
                with contextlib.suppress(BaseException):
                    close()
            raise
        return response
    if not _is_iterable_response(response):
        return response

    class _ToolCallTee(Iterator[Any]):
        def __init__(self) -> None:
            self._close_lock = threading.Lock()
            self._closed = False

        def __next__(self) -> Any:
            if self._is_closed():
                raise StopIteration
            try:
                item = next(response)
            except BaseException:
                self.close()
                raise
            if self._is_closed():
                raise StopIteration
            try:
                payload = _decode_stream_item(item)
            except BaseException:
                self.close()
                raise
            if self._is_closed():
                raise StopIteration
            try:
                accumulator.feed_payload(payload)
            except BaseException:
                self.close()
                raise
            if self._is_closed():
                raise StopIteration
            return item

        def _is_closed(self) -> bool:
            with self._close_lock:
                return self._closed

        def close(self) -> None:
            with self._close_lock:
                if self._closed:
                    return
                self._closed = True
            close = getattr(response, "close", None)
            if callable(close):
                with contextlib.suppress(BaseException):
                    close()

    return _ToolCallTee()


def build_llamacpp_chat_payload(
    *,
    native_prefill_request: PreparedProviderRequest | None = None,
    model: str,
    messages: list[Mapping[str, Any]],
    stream: bool,
    temperature: float | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    top_k: int | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    reasoning_effort: str | None = None,
    thinking_budget_tokens: int | None = None,
    reasoning_replay: ReasoningReplayPolicy | None = None,
) -> dict[str, Any]:
    """Build the OpenAI-compatible llama.cpp chat completion payload.

    Args:
        native_prefill_request: Immutable native owner whose projected last row
            is verified and retained without the legacy answer-prefill toggle.
        model: Model identifier to send to llama.cpp.
        messages: OpenAI-compatible chat messages.
        stream: Whether llama.cpp should stream chunks.
        temperature: Optional sampling temperature.
        top_p: Optional nucleus sampling value.
        min_p: Optional min-p sampling value.
        top_k: Optional top-k sampling value.
        max_tokens: Optional response token limit.
        seed: Optional deterministic generation seed.
        presence_penalty: Optional presence penalty value.
        frequency_penalty: Optional frequency penalty value.
        reasoning_effort: Optional thinking level forwarded as llama.cpp
            ``chat_template_kwargs.reasoning_effort`` (``none`` additionally
            sets ``enable_thinking`` false).
        thinking_budget_tokens: Optional thinking token budget sent as the
            top-level ``reasoning_budget_tokens`` field.

    Returns:
        Request payload for the llama.cpp chat completions endpoint.

    A trailing ``assistant`` message in ``messages`` is a response prefill:
    the Console's response-prefill send path (a one-shot ``/prefill`` or a
    pinned prefill applied to submit/retry/regenerate) appends the pending
    prefill text as the last message so llama.cpp continues generating from
    it. This is distinct from "continue from here", which never sends a
    trailing-assistant message -- it instead appends a synthetic user
    instruction asking the model to continue its prior reply. llama.cpp
    rejects prefilled requests when the chat template's thinking mode is
    enabled (``Assistant response prefill is incompatible with
    enable_thinking``), and forcing the response's opening text is
    incoherent with a thinking-first template regardless. Prefilled
    requests therefore disable thinking mode via ``chat_template_kwargs``,
    which templates that lack the kwarg -- and older servers that drop
    unknown fields -- simply ignore. When both a prefill and explicit
    thinking controls are present the precedence is
    ``prefill > none > effort``: the prefill's ``enable_thinking: False``
    always wins over the requested effort level, and an effort of ``none``
    itself disables thinking.
    """
    from .reasoning_prefill import PrefillUnsupportedError
    from tldw_chatbook.LLM_Calls.reasoning_prefill import build_native_prefill_payload

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                key: value
                for key, value in message.items()
                if key != EPHEMERAL_ORIGIN_KEY
            }
            for message in messages
        ],
        "stream": stream,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
    if top_k is not None:
        payload["top_k"] = top_k
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    payload.update(
        build_local_thinking_payload_fields(
            "llama_cpp", reasoning_effort, thinking_budget_tokens
        )
    )
    if (
        native_prefill_request is None
        and messages
        and messages[-1].get("role") == "assistant"
    ):
        template_kwargs = dict(payload.get("chat_template_kwargs") or {})
        template_kwargs["enable_thinking"] = False
        payload["chat_template_kwargs"] = template_kwargs
    template_options = reasoning_template_kwargs("llama_cpp", reasoning_replay)
    if template_options:
        payload["chat_template_kwargs"] = {
            **payload.get("chat_template_kwargs", {}),
            **template_options,
        }
    if native_prefill_request is not None:
        owner = native_prefill_request
        if payload["messages"] != [thaw_json(row) for row in owner.messages] or (
            owner.reasoning_prefill is None
            and not any(
                group.checkpoint.schema_version == 4
                for group in owner.continuation_groups
            )
        ):
            raise PrefillUnsupportedError(
                "Native local prefill owner does not match messages."
            )
        if owner.tools:
            payload["tools"] = thaw_json(owner.tools)
        if owner.reasoning_prefill is not None:
            if owner.reasoning_prefill_capability is None:
                raise PrefillUnsupportedError("Native local capability is unavailable.")
            payload["messages"] = payload["messages"][:-1]
            payload = build_native_prefill_payload(
                payload,
                target=owner.reasoning_prefill_capability.target,
                capability=owner.reasoning_prefill_capability,
                seed=owner.reasoning_prefill,
                response_prefill=owner.response_prefill,
            )
    return payload


def _adapter_api_base_url(resolution: ConsoleProviderResolution) -> str | None:
    """The custom engine adds its route; legacy slots accept the full endpoint."""
    return adapter_api_base_url(resolution.execution_key, resolution.base_url)


def _meaningful_adapter_base_url(
    resolution: ConsoleProviderResolution,
) -> str | None:
    """TASK-2117 conditional endpoint pin; see ``meaningful_adapter_base_url``."""
    return meaningful_adapter_base_url(
        resolution.execution_key, _adapter_api_base_url(resolution)
    )


class ConsoleProviderGateway:
    supports_provisional_voice = True
    """Resolve Console providers and stream chat responses.

    Args:
        http_client: Optional HTTP client for llama.cpp probes and calls. When
            omitted, an owned client is created with a generous read timeout
            (``GENERATION_READ_TIMEOUT_SECONDS``) so slow local generations do
            not fail mid-request; probes always pass a short per-request
            timeout (``PROBE_TIMEOUT_SECONDS``).
        config_provider: Callable returning the current app configuration.
        environ: Optional environment mapping for provider readiness checks.
        chat_api_call_fn: Optional replacement for ``chat_api_call`` in tests.
        safe_error_copy: Optional error redaction callback.
        trace_shadow_sink: Optional in-memory consumer for verified, sanitized
            Capture-On provider values. Slice B does not persist this bundle.
        trace_call_boundary_factory: Optional hard-off normalized-writer seam.
            When supplied, each Capture-On call must reserve and commit
            ``dispatch_started`` before adapter entry.
        normalized_writes_enabled: Callable rollout gate for normalized trace
            reservations. Capture-On dispatch fails closed when disabled.
        trace_compatibility_metrics: Optional content-free compatibility metric
            recorder used while normalized and legacy paths overlap.
    """

    deferred_dispatch_boundary = True

    #: How long a projected ``ContextWindowTarget`` stays memoized for the
    #: hot ``cached_context_window`` path (task-33081).
    CONTEXT_WINDOW_TARGET_MEMO_TTL = 10.0

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        config_provider: Callable[[], Mapping[str, object]] | None = None,
        environ: Mapping[str, str] | None = None,
        chat_api_call_fn: Callable[..., Any] | None = None,
        safe_error_copy: Callable[[str, BaseException], str] | None = None,
        trace_shadow_sink: Callable[[ProviderRequestShadowBundle], None] | None = None,
        trace_call_boundary_factory: (
            Callable[
                [
                    PreparedProviderRequest,
                    ConsoleProviderResolution,
                    ConsoleRequestRoute | None,
                ],
                object,
            ]
            | None
        ) = None,
        normalized_writes_enabled: Callable[[], bool] | None = None,
        trace_compatibility_metrics: object | None = None,
        provisional_trace_registry: ProvisionalTraceRegistry | None = None,
    ) -> None:
        self._owns_http_client = http_client is None
        self.http_client = http_client or self._new_owned_http_client()
        # Mirrors whichever entry in `_loop_clients` was most recently
        # resolved by `_active_http_client` -- kept for the "unclaimed
        # client" escape hatch below and for callers/tests that read
        # `http_client`/`_client_loop` directly before any loop has touched
        # the gateway.
        self._client_loop: asyncio.AbstractEventLoop | None = None
        # Whether the client built above (or injected) has ever been
        # resolved through `_active_http_client`/`aclose`'s "unclaimed
        # client" escape hatches. `_client_loop is None` is NOT a safe proxy
        # for "never claimed": `aclose()` resets it to `None` on every
        # teardown, including after a real loop already claimed and
        # released a client, so re-deriving "unclaimed" from it would let a
        # SECOND loop adopt a client a FIRST loop already bound internally
        # (httpx/httpcore lazily bind connection-pool locks to whichever
        # loop first touches them) -- silently reintroducing the very
        # cross-loop binding failure this per-loop cache exists to
        # eliminate. This flag is set exactly once, on the first-ever
        # resolution, and `aclose()` never restores it.
        self._client_ever_claimed = False
        # Guards every read-check-create of `_loop_clients` (and the mirror
        # fields above) as a single atomic critical section (PR #629 Fix
        # 1(a), preserved across the move to a per-loop cache below):
        # concurrent callers on different loops/threads -- e.g. the app
        # loop's readiness probe racing the agent worker thread's per-turn
        # loop -- must never interleave a read with another caller's write,
        # which could otherwise desync `http_client`/`_client_loop` from
        # `_loop_clients`, or race two callers into each building their own
        # client for what should be the same cache slot.
        self._client_lock = threading.Lock()
        # Per-loop client cache (TASK-1064 item 1, same shape as the fix
        # applied to `GitHubAPIClient` under TASK-981 / PR #1009): every
        # event loop that is *currently alive* and has touched
        # `_active_http_client()` gets its own owned `httpx.AsyncClient`, so
        # two loops alive at the same time -- the app's own event loop
        # awaiting a readiness probe while an agent-runtime generation call
        # is bridged in from a worker thread's fresh per-turn
        # ``asyncio.run()`` -- never fight over, or close, each other's
        # client. A single-slot cache (the previous design) discarded and
        # scheduled `aclose()` of whatever the *other*, still-live loop was
        # using on every cross-loop touch -- closing a client mid-flight.
        # Keyed by the loop object itself via a `WeakKeyDictionary` so an
        # entry can be reclaimed as soon as nothing else references that
        # loop; pruned proactively in `_prune_closed_loops` so a long-running
        # process that bridges many short-lived per-turn loops over time
        # doesn't accumulate dead entries waiting on GC alone.
        self._loop_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()
        self._config_provider = config_provider or (lambda: {})
        self._context_windows: ContextWindowCache | None = None
        self._context_windows_lock = threading.Lock()
        # task-33081: keeps background metadata refreshes referenced so
        # asyncio cannot garbage-collect an in-flight task. The reasoning
        # map is keyed by metadata key so overlapping sends reuse one
        # refresh instead of racing an older probe against a newer one
        # (Qodo round).
        self._context_window_refreshes: set[asyncio.Task[None]] = set()
        self._reasoning_metadata_lock = threading.Lock()
        self._reasoning_metadata_refreshes: dict[str, asyncio.Task[None]] = {}
        self._context_window_target_memo: dict[
            tuple[str, str, str], tuple[float, "ContextWindowTarget"]
        ] = {}
        self._environ = environ
        self._chat_api_call_fn = chat_api_call_fn
        self._safe_error_copy = safe_error_copy or safe_provider_error_copy
        self._trace_shadow_sink = trace_shadow_sink
        self._trace_call_boundary_factory = trace_call_boundary_factory
        self._normalized_writes_enabled = normalized_writes_enabled or (lambda: True)
        self._trace_compatibility_metrics = trace_compatibility_metrics
        self._adapter_admission_issuer = object()
        # Separate expiry is intentional: historical replay retains stale facts,
        # but fresh native admission never inherits them or user overrides.
        # Tuple holds expiry, server build, template hash, model-path identity hash.
        self._native_metadata_cache: dict[str, tuple[float, str, str, str]] = {}
        self._reasoning_metadata_cache: dict[str, tuple[float, str | None, bool]] = {}
        self.reasoning_policies: dict[str, ReasoningReplayPolicy] = {}
        self._provisional_trace_registry = provisional_trace_registry
        self._provisional_voice_trace_lock = threading.RLock()
        self._provisional_voice_traces: dict[int, _ProvisionalVoiceTraceRecord] = {}

    @property
    def provisional_trace_registry(self) -> ProvisionalTraceRegistry:
        """Return the app-lifetime registry backing gateway-issued handles."""

        if self._provisional_trace_registry is None:
            from tldw_chatbook.Chat.console_voice_trace_gateway import ProvisionalTraceRegistry

            self._provisional_trace_registry = ProvisionalTraceRegistry()
        return self._provisional_trace_registry

    def begin_provisional_voice_trace(
        self,
        *,
        promotion_id: str,
        attempt_id: str,
        eligibility: FrozenProvisionalCaptureEligibility,
        policy: FrozenTracePolicy,
    ) -> ProvisionalTraceAttempt | None:
        """Freeze dispatch-time eligibility for one provisional voice attempt."""

        attempt = self.provisional_trace_registry.begin_attempt(
            promotion_id=promotion_id,
            attempt_id=attempt_id,
            eligibility=eligibility,
            policy=policy,
        )
        if attempt is None:
            return None
        with self._provisional_voice_trace_lock:
            self._provisional_voice_traces[id(attempt)] = _ProvisionalVoiceTraceRecord(
                attempt
            )
        return attempt

    def _retain_provisional_voice_trace_call(
        self,
        attempt: ProvisionalTraceAttempt,
        call: PostDispatchTraceCall,
    ) -> ProvisionalTraceEnvelope | None:
        """Retain one typed provider observation inside the gateway boundary."""
        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalTraceUnavailable,
        )

        with self._provisional_voice_trace_lock:
            record = self._provisional_voice_traces.get(id(attempt))
            if record is None or record.attempt is not attempt:
                raise ProvisionalTraceUnavailable()
            try:
                envelope = self._provisional_trace_registry._retain_gateway_call(
                    attempt,
                    call,
                )
            except BaseException:
                self._provisional_voice_traces.pop(id(attempt), None)
                raise
            if envelope is not None:
                record.envelopes.append(envelope)
            return envelope

    def _begin_provisional_voice_trace_call(
        self,
        attempt: ProvisionalTraceAttempt,
    ) -> ProvisionalVoiceTraceCallBoundary:
        """Create one post-dispatch boundary under exact gateway custody."""
        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalTraceUnavailable,
        )

        with self._provisional_voice_trace_lock:
            record = self._provisional_voice_traces.get(id(attempt))
            if record is None or record.attempt is not attempt:
                raise ProvisionalTraceUnavailable()
            try:
                return self._provisional_trace_registry._begin_gateway_call(
                    attempt,
                    self._retain_provisional_voice_trace_call,
                )
            except BaseException:
                self._provisional_voice_traces.pop(id(attempt), None)
                raise

    def seal_provisional_voice_trace(
        self,
        attempt: ProvisionalTraceAttempt,
    ) -> tuple[ProvisionalTraceManifest, tuple[ProvisionalTraceEnvelope, ...]]:
        """Seal and return the exact typed call set retained by this gateway."""
        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalTraceUnavailable,
        )

        with self._provisional_voice_trace_lock:
            record = self._provisional_voice_traces.get(id(attempt))
            if record is None or record.attempt is not attempt:
                raise ProvisionalTraceUnavailable()
            try:
                manifest = self._provisional_trace_registry.seal_attempt(
                    attempt,
                    expected_call_count=len(record.envelopes),
                )
            except BaseException:
                self._provisional_voice_traces.pop(id(attempt), None)
                raise
            self._provisional_voice_traces.pop(id(attempt), None)
            return manifest, tuple(record.envelopes)

    def abandon_provisional_voice_trace(
        self,
        attempt: ProvisionalTraceAttempt,
    ) -> None:
        """Destroy one losing, cancelled, or tool-barrier capability."""
        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalTraceUnavailable,
        )

        with self._provisional_voice_trace_lock:
            record = self._provisional_voice_traces.pop(id(attempt), None)
            if record is not None and record.attempt is not attempt:
                return
            try:
                self._provisional_trace_registry.abandon_attempt(attempt)
            except ProvisionalTraceUnavailable:
                pass

    @property
    def supports_durable_capture(self) -> bool:
        """Whether this gateway can actually reserve a durable trace call.

        TASK-25814: `trace_call_boundary_factory` is documented as optional
        ("Optional hard-off normalized-writer seam"). Production supplies the
        app-owned lazy boundary factory when durable storage is available, and
        the independent normalized-write rollout gate must also be enabled.
        Capture-On dispatch without either condition is refused before the
        adapter; callers that choose capture mode consult this property first.

        Returns:
            True when normalized capture can reserve durable provider calls.
        """

        return self._trace_call_boundary_factory is not None and bool(
            self._normalized_writes_enabled()
        )

    def _capture_off_admission(
        self, route: ConsoleRequestRoute | None
    ) -> _ProviderAdapterAdmission:
        """Explicitly admit one untraced adapter entry."""

        return _ProviderAdapterAdmission(
            self._adapter_admission_issuer,
            ConsoleTraceCaptureMode.CAPTURE_OFF,
            route,
        )

    def _enter_provider_adapter(
        self,
        admission: _ProviderAdapterAdmission,
        adapter: Callable[..., _AdapterResult],
        *args: Any,
        **kwargs: Any,
    ) -> _AdapterResult:
        """Consume one gateway-issued admission immediately before adapter entry."""

        from .console_send_diagnostics import record_send_stage

        if type(admission) is not _ProviderAdapterAdmission:
            raise TraceCallPersistenceError()
        _entry_gate = kwargs.pop("_console_adapter_entry_gate", None)
        trace_signals = kwargs.pop("_console_trace_signals", None)
        if _entry_gate is not None:
            if type(_entry_gate) is not _ProviderAdapterEntryGate:
                raise TraceCallPersistenceError()
            _entry_gate.consume_or_cancel(
                admission,
                self._adapter_admission_issuer,
            )
            record_send_stage("provider_entry")
            self._note_provider_dispatch(trace_signals)
            return adapter(*args, **kwargs)
        # Consumption is owned by the gateway, not dynamically dispatched to
        # the presented object's method.  Otherwise a subclass can override
        # ``consume`` and forge entry without possessing this issuer.
        with admission._lock:
            if (
                admission._issuer is not self._adapter_admission_issuer
                or admission._consumed
            ):
                raise TraceCallPersistenceError()
            admission._consumed = True
        record_send_stage("provider_entry")
        self._note_provider_dispatch(trace_signals)
        return adapter(*args, **kwargs)

    def _bind_trace_preparation(
        self,
        signals: ConsoleProviderStreamSignals,
        owner: object,
        *,
        boundary: object | None = None,
    ) -> None:
        """Bind recovery to the controller's exact frozen accepted continuation."""
        if (
            boundary is not None
            and getattr(boundary, "_accepted_preparation", None) is not owner
        ):
            raise TraceCallPersistenceError(boundary=boundary)
        signals._trace_preparation = _TraceAcceptedPreparation(
            self._adapter_admission_issuer,
            owner,
            boundary,
        )

    def _trace_preparation_scope(
        self, signals: object
    ) -> _TraceAcceptedPreparation | None:
        aggregate = getattr(signals, "_aggregate", signals)
        scope = getattr(aggregate, "_trace_preparation", None)
        if scope is None:
            return None
        if (
            type(scope) is not _TraceAcceptedPreparation
            or scope.issuer is not self._adapter_admission_issuer
        ):
            raise TraceCallPersistenceError()
        return scope

    def _note_provider_dispatch(self, signals: object) -> None:
        """Count one admitted provider call of a bound run (TASK-33621.6)."""
        with contextlib.suppress(Exception):
            if isinstance(signals, ConsoleProviderCallSignals) and (
                callback := signals.provider_dispatch_callback
            ) is not None:
                callback()
        with contextlib.suppress(Exception):
            run = getattr(signals, "_aggregate", signals)
            if (callback := getattr(run, "provider_dispatch_callback", None)) is not None:
                callback()
        with contextlib.suppress(Exception):
            scope = self._trace_preparation_scope(signals)
            if scope is not None:
                scope.provider_dispatches += 1
                scope.last_rejection = None

    def _note_provider_outcome(self, signals: object, rejection: object) -> None:
        """Record one call's outcome for trace recovery (TASK-33621.5/.6).

        ``rejection`` is its definitive HTTP refusal; ``None`` means it
        answered, or failed without proof of refusal, which also retires an
        earlier refusal as the run's last word. Bookkeeping only.
        """
        with contextlib.suppress(Exception):
            scope = self._trace_preparation_scope(signals)
            if scope is not None and rejection is None:
                scope.provider_answered = True
                scope.last_rejection = None
            elif scope is not None:
                scope.provider_rejections += 1
                scope.last_rejection = rejection

    def _note_provider_failure(
        self, signals: object, provider: str, exc: BaseException,
        *, api_key: str | None = None, direct_http: bool = False,
    ) -> None:
        from .console_trace_call_recovery import TraceProviderRejection
        from .provider_error_reason import PROVIDER_STATUS_CATEGORIES, provider_error_category

        # ChatAPIError.status_code is a suggested presentation status, including
        # synthetic 5xx for transport timeouts. Only response-owned evidence can
        # establish rejection. Do not cross a suppressed or non-API exception
        # boundary to accidentally borrow an earlier request's response.
        import requests
        from urllib3.util.retry import RequestHistory, Retry

        current: BaseException | None = exc
        seen: set[int] = set()
        status = None
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            response = getattr(current, "response", None)
            if isinstance(response, requests.Response):
                retries = getattr(getattr(response, "raw", None), "retries", None)
                if response.history or not isinstance(retries, Retry) or any(
                    not isinstance(attempt, RequestHistory)
                    or attempt.error is not None
                    or type(attempt.status) is not int
                    or not 400 <= attempt.status <= 599
                    or attempt.redirect_location is not None
                    for attempt in retries.history
                ):
                    break
                status = response.status_code
                break
            if direct_http and isinstance(response, httpx.Response):
                # This gateway's local HTTP leg has exactly one request.
                # SDK/manual retry loops cannot prove their earlier outcomes.
                if response.history:
                    break
                status = response.status_code
                break
            if not isinstance(current, ChatAPIError):
                break
            current = current.__cause__ or (
                current.__context__ if not current.__suppress_context__ else None
            )
        if status is None:
            # Leave this dispatch unmatched: unknown delivery is not permission
            # to replay, nor evidence for the card's "provider contacted: yes".
            with contextlib.suppress(Exception):
                scope = self._trace_preparation_scope(signals)
                if scope is not None:
                    scope.last_rejection = None
            return
        meaning = provider_error_category(exc)
        if meaning == "unexpected provider error":
            meaning = {
                401: "authentication failed", 404: "model or endpoint not found",
                429: "rate limit exceeded", **PROVIDER_STATUS_CATEGORIES,
            }.get(status, "bad request" if 400 <= status < 500 else "provider unavailable")
        self._note_provider_outcome(
            signals,
            None  # an observed non-error response, including an empty HTTP 200
            if not 400 <= status <= 599
            else TraceProviderRejection(
                _sanitized_provider_diagnostic(
                    provider_display_name(provider),
                    known_credentials=(api_key or "",),
                ),
                status,
                meaning,
            ),
        )

    def trace_provider_contact(self, signals: object) -> tuple[bool, object] | None:
        """Return ``(contacted, last_rejection)`` for a bound run, else ``None``."""
        try:
            scope = self._trace_preparation_scope(signals)
        except TraceCallPersistenceError:
            return None
        if scope is None:
            return None
        contacted = scope.provider_answered or scope.provider_rejections > 0
        return contacted, scope.last_rejection

    def _verify_trace_preparation_recovery(
        self,
        owner: object,
        boundary: object,
        signals: object = None,
        capture_mode: ConsoleTraceCaptureMode = ConsoleTraceCaptureMode.CAPTURE_ON,
    ) -> object | None:
        """Return an owned boundary, or consume proof of a first-call refusal."""
        if (
            capture_mode is ConsoleTraceCaptureMode.CAPTURE_OFF
            or (
                type(boundary) is TraceCallPersistenceError
                and boundary.reservation_status == "not_established"
            )
        ):
            scope = self._trace_preparation_scope(signals)
            if (
                scope is not None
                and scope.owner is owner
                and scope.construction_failure is not None
                and scope.construction_failure is boundary
            ):
                # The first factory invocation failed before returning a boundary.
                # Its reservation outcome may be unknown, but this live gateway
                # has not entered the adapter. Capture On additionally needs
                # proof no reservation exists; unknown outcomes only authorize
                # explicit Capture Off. Neither permits cold/foreign replay.
                scope.construction_failure = None
                return
        elif (
            type(boundary) is TraceCallPersistenceError
            and boundary.reservation_status == "unknown"
        ):
            scope = self._trace_preparation_scope(signals)
            if (
                scope is not None
                and scope.owner is owner
                and scope.construction_failure is boundary
            ):
                # TASK-33621.6: this call never entered the adapter, so its
                # delivery is not unknown; only its reservation is. Keep the
                # proof for an explicit Capture Off send or Cancel.
                raise TraceReservationUnconfirmed()
        if (
            boundary is None
            or getattr(boundary, "_accepted_preparation", None) is not owner
        ):
            raise TraceCallPersistenceError(boundary=boundary)
        verify = getattr(
            getattr(boundary, "_factory", None), "_verify_owned_recovery", None
        )
        if not callable(verify):
            raise TraceCallPersistenceError(boundary=boundary)
        verify(boundary, owner)
        return boundary

    def _trace_recovery_route_identity(self, signals: object) -> tuple[str, str] | None:
        """Restore an owned primary run before the bridge allocates new IDs."""
        scope = self._trace_preparation_scope(signals)
        if scope is None or scope.boundary is None or scope.claimed:
            return None
        boundary = scope.boundary
        request = getattr(boundary, "_request", None)
        if (
            getattr(boundary, "_accepted_preparation", None) is not scope.owner
            or not isinstance(request, PreparedProviderRequest)
            or request.provenance is None
        ):
            raise TraceCallPersistenceError(boundary=boundary)
        record = next(
            (
                item
                for item in request.provenance.metadata
                if type(item) is RequestRouteTraceProvenance
            ),
            None,
        )
        if (
            record is None
            or record.route is not ConsoleRequestRoute.AGENT_FIRST
            or record.actor_id is None
            or record.chain_id is None
        ):
            raise TraceCallPersistenceError(boundary=boundary)
        return record.actor_id, record.chain_id

    def _reserve_trace_call(
        self,
        request: PreparedProviderRequest,
        resolution: ConsoleProviderResolution,
        route: ConsoleRequestRoute | None,
        *,
        signals: object = None,
    ) -> object:
        """Create and reserve one distinct Capture-On call boundary."""

        from .console_send_diagnostics import record_send_stage

        record_send_stage("trace_reservation")
        scope = self._trace_preparation_scope(signals)
        first_call = (
            scope is not None
            and not scope.reservation_attempted
            and scope.boundary is None
            and route in {ConsoleRequestRoute.FRESH, ConsoleRequestRoute.AGENT_FIRST}
        )
        # TASK-33621.6: the agent's in-place retry after the provider refused
        # every call so far (HTTP 429/5xx) re-sends nothing the provider
        # accepted, so its failed reservation may be recovered like a first
        # call's. A run with any other outcome -- including a dispatched call
        # whose outcome went unrecorded -- keeps the unknown-delivery path.
        first_call = first_call or (
            scope is not None
            and scope.boundary is None
            and route is ConsoleRequestRoute.TOOL_LOOP
            and scope.provider_rejections > 0
            and scope.provider_rejections == scope.provider_dispatches
            and not scope.provider_answered
        )
        if scope is not None:
            scope.reservation_attempted = True
            scope.construction_failure = None
        boundary: object | None = None
        try:
            if not self.supports_durable_capture:
                raise TraceCallPersistenceError(reservation_status="not_established")
            assert self._trace_call_boundary_factory is not None
            if scope is not None and scope.boundary is not None and not scope.claimed:
                boundary = scope.boundary
                recover = getattr(
                    getattr(boundary, "_factory", None), "_recover_owned_boundary", None
                )
                if not callable(recover):
                    raise TraceCallPersistenceError(boundary=boundary)
                scope.claimed = True
                boundary = recover(boundary, scope.owner, request, resolution, route)
            else:
                boundary = self._trace_call_boundary_factory(request, resolution, route)
            if scope is not None and hasattr(boundary, "_accepted_preparation"):
                boundary._accepted_preparation = scope.owner
            reserve = getattr(boundary, "reserve", None)
            if not callable(reserve):
                raise TraceCallPersistenceError()
            reserve()
        except TraceCallPersistenceError as exc:
            record_send_stage("trace_reservation", "failed", error=exc)
            if exc.boundary is None and boundary is not None:
                raise TraceCallPersistenceError(boundary=boundary) from None
            if first_call and boundary is None and exc.boundary is None:
                scope.construction_failure = exc
            raise
        except Exception as exc:  # noqa: BLE001 - preserve content-free trace failure contract
            record_send_stage("trace_reservation", "failed", error=exc)
            failure = TraceCallPersistenceError(
                reservation_status=(
                    "not_established"
                    if type(exc) in (TraceSurfaceChangeRefused, TraceReservationRefused)
                    and boundary is None
                    else "unknown"
                ),
                history_trimmed=trimmed_history(exc, request),
            )
            if first_call and boundary is None:
                scope.construction_failure = failure
            raise failure from None
        metrics = self._trace_compatibility_metrics
        record = getattr(metrics, "record", None)
        if callable(record):
            try:
                record("normalized_write")
            except Exception as exc:  # noqa: BLE001 - compatibility metrics are best-effort
                logger.debug(
                    "trace compatibility metric skipped after {}",
                    type(exc).__name__,
                )
        record_send_stage("trace_reservation", "succeeded")
        return boundary

    async def aclose(self) -> None:
        """Close the HTTP client(s) owned by this instance.

        The client bound to the caller's current running loop (if any) is
        closed directly -- safe, since we are already running on that loop.
        Every other cached per-loop client whose loop is IDLE -- e.g. one
        built earlier by the app's long-lived loop, still alive while a
        shorter-lived per-turn loop is the one calling ``aclose()`` -- is
        closed best-effort via ``_schedule_stale_client_close`` on its own
        loop; this never awaits, and never closes, a client bound to a loop
        it is not currently running on.

        PR3a-1 Task 6b (audit F5): a cached loop that is still RUNNING is
        skipped and its entry RETAINED. Such a loop is somebody's live
        transport -- since PR3a-1 Task 1, typically a fleet child's
        ``_ModelCallLifeline``, which outlives the turn that spawned it --
        and scheduling ``client.aclose()`` onto it closes the connection
        pool that child is actively issuing requests through. Each is
        closed by its own owner's teardown instead; see the inline comment
        at the sweep for the full argument.

        Returns:
            ``None``. Injected HTTP clients are left open for their owner,
            and so are clients belonging to loops still running.
        """
        if not self._owns_http_client:
            return
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        with self._client_lock:
            self._prune_closed_loops()
            current_client: httpx.AsyncClient | None = None
            if loop is not None:
                current_client = self._loop_clients.pop(loop, None)
                if current_client is None and not self._client_ever_claimed:
                    # Never claimed by any loop yet -- e.g. `aclose()` is
                    # called right after construction, before
                    # `_active_http_client()` was ever touched. Treat the
                    # client built in `__init__` as belonging to the loop
                    # calling `aclose()` now (mirrors the escape hatch in
                    # `_active_http_client`). `_client_ever_claimed` -- not
                    # `_client_loop is None` -- is the correct test here: it
                    # is set exactly once, on first-ever resolution, and is
                    # never restored by a prior teardown, so a client a
                    # loop already bound and released can never be
                    # re-treated as "unclaimed" by this branch.
                    current_client = self.http_client
                    self._client_ever_claimed = True
            others: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
            still_live: list[tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = []
            for other_loop, other_client in self._loop_clients.items():
                if other_client is current_client:
                    continue
                # PR3a-1 Task 6b (audit F5): a RUNNING loop is somebody's
                # live transport, not a leftover. `_prune_closed_loops`
                # above already dropped the finished per-turn loops, and
                # the remaining ones that are still spinning `run_forever`
                # are fleet children's `_ModelCallLifeline`s -- which now
                # outlive the turn that spawned them (PR3a-1 Task 1), so
                # scheduling `client.aclose()` onto such a loop closes the
                # pool a child is actively issuing requests through.
                # Reproduced by execution in `Tests/Chat/test_console_
                # provider_gateway.py::test_aclose_does_not_close_a_still_
                # running_childs_client`.
                if other_loop.is_running():
                    still_live.append((other_loop, other_client))
                    continue
                others.append((other_loop, other_client))
            self._loop_clients.clear()
            # Retained, not merely spared: the child's next
            # `_active_http_client()` must find the SAME pool rather than
            # build a fresh one per call for the rest of its life.
            # Each lifeline calls aclose_current_loop before closing its
            # loop, including when the child outlives this app teardown.
            for live_loop, live_client in still_live:
                self._loop_clients[live_loop] = live_client
            self._client_loop = None

        for other_loop, other_client in others:
            self._schedule_stale_client_close(other_client, other_loop)

        if current_client is not None:
            await current_client.aclose()

    async def aclose_current_loop(self) -> None:
        """Release only the calling lifeline's owned HTTP client.

        Called after that lifeline has stopped model submissions and drained
        pending calls. Other loops and injected clients remain untouched.
        """
        if not self._owns_http_client:
            return
        loop = asyncio.get_running_loop()
        with self._client_lock:
            client = self._loop_clients.pop(loop, None)
            if self._client_loop is loop:
                self._client_loop = None
        if client is not None:
            await client.aclose()

    @staticmethod
    def expand_provider_continuation(
        checkpoint: ProviderContinuationCheckpoint,
    ) -> list[dict[str, Any]]:
        """Project validated recovery state after the host's explicit Resume gate."""
        if checkpoint.native_target is not None or checkpoint.provider == "deepseek":
            return continuation_round_messages(checkpoint.rounds, require_results=False)
        return project_provider_continuation(checkpoint)

    @staticmethod
    def resolve_reasoning_prefill(target: PrefillTarget) -> PrefillCapability:
        """Query exact qualification without probing or changing configuration."""
        from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

        return resolve_native_prefill(target)

    def reasoning_prefill_target(
        self,
        configuration: ConsoleTurnConfigurationSnapshot,
        *,
        resolution: ConsoleProviderResolution | None = None,
    ) -> PrefillTarget:
        """Project endpoint facts once; asynchronous readiness revalidates them."""
        from tldw_chatbook.LLM_Calls.reasoning_prefill import (
            prefill_target_from_endpoint,
        )

        selection = configuration.provider_selection
        app_config = self._config_provider() or {}
        entry = entry_for(app_config, selection.provider)
        provider = (
            family_execution_key(entry.family)
            if entry is not None
            else normalize_provider_key_for_contract(selection.provider.lower())
        )
        settings = (
            custom_endpoint_provider_settings(app_config, selection.provider) or {}
            if entry is not None
            else console_provider_settings(app_config, provider, strict=True)
        )
        endpoint = effective_provider_endpoint(
            provider,
            entry.base_url if entry is not None else selection.base_url,
            settings,
        )
        model = (
            configuration.effective_model
            or settings.get("model")
            or settings.get("api_model")
        )
        api_mode = settings.get("api_mode") or "chat_completions"
        if resolution is not None:
            provider = getattr(resolution, "execution_key", None) or resolution.provider
            endpoint = resolution.base_url
            model = resolution.model
            api_mode = getattr(resolution, "api_mode", None) or api_mode
        target = prefill_target_from_endpoint(
            configuration,
            provider=provider,
            endpoint=endpoint,
            model=model,
            api_mode=api_mode,
        )
        if normalize_provider_key_for_contract(provider) == "llama_cpp":
            local_resolution = resolution or ConsoleProviderResolution(
                provider=provider,
                execution_key=provider,
                base_url=endpoint or "",
                model=model,
                ready=True,
                reasoning_effort=selection.reasoning_effort,
            )
            return self._local_prefill_target(
                local_resolution,
                tools_enabled=target.tools_enabled,
                response_prefill=target.response_prefill,
            )
        return target

    def _local_prefill_target(
        self,
        resolution: ConsoleProviderResolution,
        *,
        tools_enabled: bool = False,
        response_prefill: bool = False,
    ) -> PrefillTarget:
        """Project only unexpired server observations, never user/history overrides."""
        from tldw_chatbook.LLM_Calls.reasoning_prefill import build_prefill_target

        provider = normalize_provider_key_for_contract(
            resolution.execution_key or resolution.provider
        )
        key = reasoning_override_key(
            provider, resolution.base_url, resolution.model or ""
        )
        cached = self._native_metadata_cache.get(key)
        facts = cached[1:] if cached and monotonic() < cached[0] else (None, None, None)
        options = build_local_thinking_payload_fields(
            provider, resolution.reasoning_effort, resolution.thinking_budget_tokens
        )
        return build_prefill_target(
            provider=provider,
            api_mode=resolution.api_mode or "chat_completions",
            request_url=f"{normalize_llamacpp_base_url(resolution.base_url).rstrip('/')}/v1/chat/completions",
            model=resolution.model or "",
            server_version=facts[0],
            template_sha256=facts[1],
            served_model_sha256=facts[2],
            thinking_enabled=options.get("chat_template_kwargs", {}).get(
                "enable_thinking"
            ),
            tools_enabled=tools_enabled,
            response_prefill=response_prefill,
        )

    async def refresh_native_continuation_identity(
        self, resolution: ConsoleProviderResolution
    ) -> None:
        """Renew an expired observation without changing frozen call settings."""
        from .local_reasoning import reasoning_override_key

        provider = normalize_provider_key_for_contract(
            resolution.execution_key or resolution.provider
        )
        if provider != "llama_cpp" or self._local_prefill_target(resolution).server_version:
            return
        key = reasoning_override_key(provider, resolution.base_url, resolution.model or "")
        task = self._schedule_reasoning_metadata_refresh(resolution, key)
        if task.get_loop() is asyncio.get_running_loop():
            await asyncio.shield(task)
        elif task.get_loop().is_running():
            # A provider call can live on a different loop from readiness.
            # Await the same bounded probe without moving its HTTP client.
            async def wait_for_observation() -> None:
                await asyncio.shield(task)

            waiter = wait_for_observation()
            try:
                result = asyncio.run_coroutine_threadsafe(waiter, task.get_loop())
            except RuntimeError:
                waiter.close()
                return
            try:
                await asyncio.wait_for(asyncio.wrap_future(result), timeout=2)
            except (TimeoutError, RuntimeError):
                return

    def continuation_restore_target(
        self, resolution: ConsoleProviderResolution
    ) -> ContinuationRestoreTarget:
        """Resolve current continuation identity through the normal metadata owner."""
        provider = resolution.execution_key or resolution.provider
        native = None
        if normalize_provider_key_for_contract(provider) == "llama_cpp":
            current = self._local_prefill_target(resolution)
            native = NativeContinuationTarget(
                **{
                    key: getattr(current, key)
                    for key in (
                        "endpoint_key",
                        "server_version",
                        "template_sha256",
                        "served_model_sha256",
                    )
                }
            )
        return ContinuationRestoreTarget(
            provider=provider,
            model=resolution.model or "",
            protocol=_thinking_protocol(resolution),
            api_base_url=resolution.base_url,
            selected_provider=resolution.selected_provider or resolution.provider,
            native_target=native,
        )

    def _validate_local_native_owner(
        self,
        owner: PreparedProviderRequest | None,
        *,
        provider: str,
        base_url: str,
        model: str,
        protocol: str,
        reasoning_effort: str | None,
    ) -> None:
        """Recheck current metadata at the final local adapter admission boundary."""
        from .reasoning_prefill import PrefillUnsupportedError

        if owner is None:
            return
        current = self._local_prefill_target(
            ConsoleProviderResolution(
                provider=provider,
                base_url=base_url,
                model=model,
                ready=True,
                api_mode=protocol,
                reasoning_effort=reasoning_effort,
            ),
            tools_enabled=bool(owner.tools),
            response_prefill=bool(owner.response_prefill),
        )
        if owner.reasoning_prefill is not None and (
            owner.reasoning_prefill_capability is None
            or current != owner.reasoning_prefill_capability.target
        ):
            raise PrefillUnsupportedError("Native local prefill destination changed.")
        self._validate_local_continuations(owner.continuation_groups, current, base_url)

    @staticmethod
    def _validate_local_continuations(
        groups, current: PrefillTarget, base_url: str
    ) -> None:
        for group in groups:
            if group.checkpoint.native_target is None:
                continue
            native_target = NativeContinuationTarget(
                **{
                    key: getattr(current, key)
                    for key in (
                        "endpoint_key",
                        "server_version",
                        "template_sha256",
                        "served_model_sha256",
                    )
                }
            )
            validate_continuation_restore(
                group.checkpoint,
                ContinuationRestoreTarget(
                    provider=current.provider,
                    model=current.model,
                    protocol=current.api_mode,
                    api_base_url=base_url,
                    native_target=native_target,
                ),
            )

    def _native_prefill_target(
        self,
        resolution: ConsoleProviderResolution,
        *,
        tools_enabled: bool = False,
        response_prefill: bool = False,
    ) -> PrefillTarget:
        """Resolve exact candidate facts through the existing adapter route."""
        from .reasoning_prefill import PrefillUnsupportedError
        from tldw_chatbook.LLM_Calls.reasoning_prefill import deepseek_prefill_target

        provider = normalize_provider_key_for_contract(
            resolution.execution_key or resolution.provider
        )
        if provider == "llama_cpp":
            return self._local_prefill_target(
                resolution,
                tools_enabled=tools_enabled,
                response_prefill=response_prefill,
            )
        if provider != "deepseek":
            raise PrefillUnsupportedError(
                "Native reasoning prefill transport is not qualified."
            )
        return deepseek_prefill_target(
            request_url=resolution.base_url.rstrip("/") + "/chat/completions",
            model=resolution.model or "",
            api_mode=resolution.api_mode,
            effort=resolution.thinking_effort
            if resolution.thinking_effort is not None
            else resolution.reasoning_effort,
            tools_enabled=tools_enabled,
            response_prefill=response_prefill,
        )

    def prepare_chat_request(
        self,
        resolution: ConsoleProviderResolution,
        messages: list[Mapping[str, Any]] | PreparedConsoleRequest,
        *,
        reasoning_prefill: PrefillSnapshot | None = None,
        response_prefill: str | None = None,
        tools: list[Mapping[str, Any]] | None = None,
        context_window_override_tokens: int | None = None,
        apply_safety_window: bool = True,
        response_format: Mapping[str, Any] | None = None,
        continuation_target: ContinuationRestoreTarget | None = None,
        continuation_sidecar: tuple[ProviderContinuationSidecar, ...] = (),
        continuation_owner_key: str | None = None,
        thinking_sidecar: tuple[ProviderThinkingSidecar, ...] = (),
        thinking_policy: ThinkingHistoryPolicy | None = None,
        thinking_owner_key: str | None = None,
        route: ConsoleRequestRoute | None = None,
        route_actor_id: str | None = None,
        route_chain_id: str | None = None,
        capture_mode: ConsoleTraceCaptureMode = ConsoleTraceCaptureMode.CAPTURE_OFF,
        ephemeral: bool = False,
    ) -> PreparedProviderRequest:
        from . import console_provider_request_preparation

        return console_provider_request_preparation.prepare_chat_request(
            self,
            resolution,
            messages,
            reasoning_prefill=reasoning_prefill,
            response_prefill=response_prefill,
            tools=tools,
            context_window_override_tokens=context_window_override_tokens,
            apply_safety_window=apply_safety_window,
            response_format=response_format,
            continuation_target=continuation_target,
            continuation_sidecar=continuation_sidecar,
            continuation_owner_key=continuation_owner_key,
            thinking_sidecar=thinking_sidecar,
            thinking_policy=thinking_policy,
            thinking_owner_key=thinking_owner_key,
            route=route,
            route_actor_id=route_actor_id,
            route_chain_id=route_chain_id,
            capture_mode=capture_mode,
            ephemeral=ephemeral,
        )

    @staticmethod
    def _new_owned_http_client() -> httpx.AsyncClient:
        return build_httpx_async_client(
            timeout=httpx.Timeout(
                connect=GENERATION_CONNECT_TIMEOUT_SECONDS,
                read=GENERATION_READ_TIMEOUT_SECONDS,
                write=GENERATION_READ_TIMEOUT_SECONDS,
                pool=GENERATION_READ_TIMEOUT_SECONDS,
            )
        )

    def _prune_closed_loops(self) -> None:
        """Drop ``_loop_clients`` entries whose owning loop has closed.

        Must be called with ``_client_lock`` held. A ``WeakKeyDictionary``
        alone would eventually reclaim these once the loop object itself is
        garbage collected, but asyncio loops can take a while to be
        collected (reference cycles via internal callbacks), and there is
        nothing left to gracefully close on an already-closed loop -- its
        client's own finalizer releases the underlying sockets. Pruning
        proactively on every cache access bounds ``_loop_clients``'s size
        even under many short-lived per-turn loops (see
        ``console_agent_bridge``, which builds a fresh ``asyncio.run()``
        loop per agent turn).
        """
        for stale_loop in [lp for lp in self._loop_clients if lp.is_closed()]:
            del self._loop_clients[stale_loop]

    def _active_http_client(self) -> httpx.AsyncClient:
        """Return an HTTP client bound to the CURRENTLY running event loop.

        The Console reuses one gateway instance for both readiness probes
        (awaited on the app's own event loop) and agent-runtime generation
        calls (bridged from a worker thread via a fresh ``asyncio.run()``
        per turn -- see ``console_agent_bridge._StreamingModelAdapter``).
        httpx/httpcore lazily bind their internal connection-pool
        ``asyncio.Lock``/``Event`` objects to whichever loop first touches
        them; reusing that same client from a second, different loop raises
        ``RuntimeError: ... is bound to a different event loop`` (or, once
        the first loop has since closed, ``RuntimeError: Event loop is
        closed``) on every request -- observed live as every agent send
        failing with "Agent run failed: ... is bound to a different event
        loop." Give each running loop its own owned client via a per-loop
        cache (``_loop_clients``) so no live loop ever has its client
        replaced -- let alone closed -- by another loop's touch; injected
        clients (tests) are trusted to manage their own loop lifecycle and
        are left untouched.

        The whole check-and-maybe-create below is guarded by
        ``_client_lock`` (PR #629 Fix 1(a), preserved from the single-slot
        design): without it, two concurrent callers on different
        loops/threads (the app loop's readiness probe racing the agent
        worker thread's per-turn loop) could race each other while building
        a client for the SAME not-yet-cached loop, or interleave with
        ``aclose()``'s cache teardown. Holding the lock across the prune,
        lookup, and any creation makes the whole operation a single atomic
        step; unlike the old single-slot swap, nothing here ever discards or
        schedules a close of another loop's still-cached client.
        """
        if not self._owns_http_client:
            return self.http_client
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self.http_client
        with self._client_lock:
            self._prune_closed_loops()
            cached = self._loop_clients.get(loop)
            if cached is not None:
                self.http_client, self._client_loop = cached, loop
                return cached
            if (
                not self._client_ever_claimed
                and self.http_client is not None
                and not self.http_client.is_closed
            ):
                # Unclaimed-client escape hatch: the client built in
                # `__init__` hasn't been adopted by ANY loop yet -- claim it
                # for the loop touching it now instead of discarding +
                # scheduling a close of a client nothing has even used,
                # exactly mirroring `GitHubAPIClient.client`'s unknown-loop
                # escape hatch. Gated on `_client_ever_claimed`, not
                # `self._client_loop is None`: `aclose()` resets
                # `_client_loop` to `None` on every teardown, including
                # after a real loop already claimed and released a client,
                # so re-deriving "unclaimed" from it would let a later loop
                # adopt a client a prior loop already bound -- httpx/httpcore
                # lazily bind connection-pool locks to whichever loop first
                # touches them, so reusing that client from a second loop
                # reintroduces the cross-loop binding failure this per-loop
                # cache exists to eliminate. `_client_ever_claimed` is set
                # exactly once, on the first-ever resolution, and is never
                # restored by a subsequent `aclose()`.
                self._loop_clients[loop] = self.http_client
                self._client_loop = loop
                self._client_ever_claimed = True
                return self.http_client
            new_client = self._new_owned_http_client()
            self._loop_clients[loop] = new_client
            self.http_client, self._client_loop = new_client, loop
            self._client_ever_claimed = True
            return new_client

    @staticmethod
    def _schedule_stale_client_close(
        client: httpx.AsyncClient, loop: asyncio.AbstractEventLoop
    ) -> None:
        """Best-effort close of a client left behind on another loop.

        Used by ``aclose()`` to hand off a still-cached OTHER loop's client
        for closing on its own loop, never on the caller's. That loop may
        already be closed (a completed per-turn ``asyncio.run()``) or may
        still be running elsewhere (the app's main loop) -- either way this
        must never raise into the caller. The returned ``Future`` is
        retained with a done-callback so a failed close on another loop is
        logged rather than silently swallowed.
        """
        if loop.is_closed():
            return
        try:
            future = asyncio.run_coroutine_threadsafe(client.aclose(), loop)
        except RuntimeError:
            return

        def _log_close_failure(fut: "asyncio.Future") -> None:
            try:
                exc = fut.exception()
            except Exception:
                # Cancelled, or otherwise unable to retrieve the exception --
                # nothing more we can do here.
                return
            if exc is not None:
                logger.bind(error_type=type(exc).__name__).warning(
                    "console_provider_stale_client_close_failed"
                )

        future.add_done_callback(_log_close_failure)

    @_provider_recovery.unqualified
    async def resolve_llamacpp(
        self, config: LlamaCppProviderConfig
    ) -> ConsoleProviderResolution:
        """Resolve llama.cpp readiness and the effective model.

        Args:
            config: llama.cpp provider configuration and sampling settings.

        Returns:
            Provider resolution indicating whether llama.cpp can be used.
        """
        model = config.explicit_model or config.configured_model
        base_url = normalize_llamacpp_base_url(config.base_url)
        if refusal := endpoint_refusal("llama_cpp", base_url):  # TASK-40300
            return ConsoleProviderResolution(
                provider="llama_cpp",
                base_url=config.base_url,
                model=model,
                ready=False,
                visible_copy=invalid_llamacpp_base_url_copy(refusal),
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
                **self._resolution_settings(config),
            )

        if model is not None:
            if await self._is_reachable(base_url, api_key=config.api_key):
                return ConsoleProviderResolution(
                    provider="llama_cpp",
                    base_url=base_url,
                    model=model,
                    ready=True,
                    readiness_key="llama_cpp",
                    execution_key="llama_cpp",
                    **self._resolution_settings(config),
                )
            return ConsoleProviderResolution(
                provider="llama_cpp",
                base_url=base_url,
                model=model,
                ready=False,
                visible_copy=self._unreachable_copy(base_url),
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
                **self._resolution_settings(config),
            )

        try:
            response = await self._active_http_client().get(
                f"{base_url.rstrip('/')}/v1/models",
                headers=self._authorization_headers(config.api_key),
                timeout=PROBE_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError:
            return ConsoleProviderResolution(
                provider="llama_cpp",
                base_url=base_url,
                model=None,
                ready=False,
                visible_copy=self._unreachable_copy(base_url),
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
                **self._resolution_settings(config),
            )

        model = self._first_model_id(response)
        if model is None:
            return ConsoleProviderResolution(
                provider="llama_cpp",
                base_url=base_url,
                model=None,
                ready=False,
                visible_copy="Provider blocked: select or configure a llama.cpp model.",
                readiness_key="llama_cpp",
                execution_key="llama_cpp",
                **self._resolution_settings(config),
            )
        return ConsoleProviderResolution(
            provider="llama_cpp",
            base_url=base_url,
            model=model,
            ready=True,
            readiness_key="llama_cpp",
            execution_key="llama_cpp",
            **self._resolution_settings(config, model=model),
        )

    def _context_window_target(self, settings: Any) -> ContextWindowTarget:
        """Project only the selected metadata endpoint and its own credential.

        task-33081: ``cached_context_window`` runs on hot UI paths (debounced
        keystrokes, the 0.2s Console tick) and this projection resolves
        provider identity, endpoints and -- for URL-based families --
        credentials via ``get_provider_readiness``. Memoize it briefly instead
        of re-resolving readiness per call; the key covers every settings
        field that feeds the projection, and config-level edits go stale for
        at most the TTL below.
        """

        # Qodo round: registry edits can change the projected endpoint and
        # credential WITHOUT touching the selected settings, so fold the
        # custom-endpoint identity (family, base URL, credential digest)
        # into the memo key. Keyless families resolve from env/config
        # tables whose edits are bounded by the TTL below.
        config = self._config_provider() or {}
        entry = entry_for(config, str(getattr(settings, "provider", "")))
        if entry is not None:
            entry_api_key, _ = _custom_entry_credential(entry, self._environ)
            entry_identity = (
                entry.family,
                entry.base_url,
                hashlib.sha256((entry_api_key or "").encode()).hexdigest(),
            )
        else:
            entry_identity = None
        memo_key = (
            str(getattr(settings, "provider", "")),
            str(getattr(settings, "model", "")),
            str(getattr(settings, "base_url", "") or ""),
            entry_identity,
        )
        now = monotonic()
        memoized = self._context_window_target_memo.get(memo_key)
        if memoized and memoized[0] > now:
            return memoized[1]
        target = self._project_context_window_target(settings)
        if len(self._context_window_target_memo) > 32:
            self._context_window_target_memo.clear()
        self._context_window_target_memo[memo_key] = (
            now + self.CONTEXT_WINDOW_TARGET_MEMO_TTL,
            target,
        )
        return target

    def _project_context_window_target(
        self, settings: Any, *, _display_config: Mapping[str, Any] | None = None,
    ) -> ContextWindowTarget:
        from tldw_chatbook.Chat.console_context_window import ContextWindowTarget

        config = (
            self._config_provider() or {}
            if _display_config is None else _display_config
        )
        entry = entry_for(config, settings.provider)
        family = family_execution_key(entry.family) if entry else settings.provider
        identity = resolve_console_provider_identity(family)
        family = identity.readiness_key or family
        provider_settings = console_provider_settings(
            config, identity.readiness_key, strict=True
        )
        endpoint = (
            entry.base_url
            if entry
            else effective_provider_endpoint(
                identity.readiness_key, settings.base_url, provider_settings
            )
        )
        if entry is None and family in {"llama_cpp", "local_llamacpp"}:
            env = self._environ if self._environ is not None else os.environ
            console = _mapping_value(config, "console")
            endpoint = (
                settings.base_url
                or env.get("TLDW_CONSOLE_LLAMA_CPP_BASE_URL")
                or console.get("llama_cpp_base_url_override")
                or endpoint
                or DEFAULT_LLAMACPP_BASE_URL
            )
        from tldw_chatbook.Chat.provider_readiness import STILL_ENCRYPTED_REASON
        from tldw_chatbook.config import is_encrypted_config_value

        api_key = None
        stranded = False
        if entry:
            api_key, _ = _custom_entry_credential(entry, self._environ)
            stranded = api_key is None and is_encrypted_config_value(entry.api_key)
        elif family in URL_BASED_PROVIDER_KEYS or family == "openrouter":
            readiness = get_provider_readiness(
                identity.readiness_key, config, environ=self._environ
            )
            api_key = readiness.api_key
            stranded = readiness.reason == STILL_ENCRYPTED_REASON
        if stranded:
            # TASK-34100.4 review (F4): the server wants the key that is still
            # `enc:`; a keyless metadata probe only earns a 401 for a target
            # readiness already blocks. No endpoint, no probe.
            endpoint = ""
        return ContextWindowTarget(
            settings.provider, family, endpoint or "", settings.model or "", api_key
        )

    def _get_context_windows(self) -> ContextWindowCache:
        """Create the shared metadata cache on first use, outside startup."""
        from tldw_chatbook.Chat.console_context_window import ContextWindowCache

        with self._context_windows_lock:
            if self._context_windows is None:
                self._context_windows = ContextWindowCache()
            return self._context_windows

    def cached_context_window(self, settings: Any) -> ContextWindowResolution:
        """Return metadata already discovered for this exact settings target."""
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        # First paint needs the pure fallback, not the network metadata module.
        with self._context_windows_lock:
            cache = self._context_windows
        if cache is None:
            entry = entry_for(self._config_provider() or {}, settings.provider)
            family = family_execution_key(entry.family) if entry else settings.provider
            identity = resolve_console_provider_identity(family)
            return resolve_context_window(
                identity.readiness_key or family, settings.model or ""
            )
        return cache.cached(self._context_window_target(settings))

    def _cached_context_window_from_display(
        self,
        settings: Any,
        config: Mapping[str, Any],
        *,
        cache: Any,
        project_target: Callable,
        read_cached: Callable | None,
    ) -> ContextWindowResolution:
        """Consume one checked display copy without retaining a live target."""
        from tldw_chatbook.Utils.token_counter import resolve_context_window

        if cache is None:
            # Preserve first paint's original family/model fallback. Creating
            # the serving cache or projecting credentials here would change it.
            entry = entry_for(config, settings.provider)
            family = family_execution_key(entry.family) if entry else settings.provider
            identity = resolve_console_provider_identity(family)
            return resolve_context_window(
                identity.readiness_key or family, settings.model or ""
            )
        # This projection deliberately bypasses the live target memo. A detached
        # display value cannot become an input to a later network/Send route.
        return read_cached(project_target(settings, _display_config=config))

    async def resolve_context_window(self, settings: Any) -> ContextWindowResolution:
        from .console_context_window import resolve_gateway_context_window

        return await resolve_gateway_context_window(self, settings)

    async def _resolve_reasoning_history(
        self, resolution: ConsoleProviderResolution, app_config: Mapping[str, object]
    ) -> ConsoleProviderResolution:
        """Read bounded optional template metadata; failure never blocks chat."""
        if not supports_local_reasoning(resolution.provider, resolution.model or ""):
            return resolution
        console = app_config.get("console", {})
        console = console if isinstance(console, Mapping) else {}
        mode = reasoning_mode_setting(
            console,
            provider=resolution.provider,
            endpoint=resolution.base_url,
            model=resolution.model or "",
        )
        key = reasoning_override_key(
            resolution.provider, resolution.base_url, resolution.model or ""
        )
        cached = self._reasoning_metadata_cache.get(key)
        now = monotonic()
        template, native_tools = cached[1:] if cached else (None, False)
        if resolution.ready and (cached is None or now >= cached[0]):
            # task-33081: template metadata is best-effort input to the
            # reasoning policy -- a slow /props or /tokenizer_info must never
            # block the send. Serve the last known facts (defaults on a cold
            # cache, exactly what a failed fetch already produced) and
            # refresh in the background; the next send picks up the facts.
            self._schedule_reasoning_metadata_refresh(resolution, key)
        overrides = console.get("reasoning_native_tool_overrides", {})
        if isinstance(overrides, Mapping) and overrides.get(key) is True:
            native_tools = True
        policy = resolve_reasoning_policy(
            mode, template=template, native_tools=native_tools
        )
        self.reasoning_policies[key] = policy
        while len(self.reasoning_policies) > REASONING_METADATA_CACHE_SIZE:
            self.reasoning_policies.pop(next(iter(self.reasoning_policies)))
        return replace(
            resolution,
            reasoning_replay=policy,
            local_structured_thinking="kimi" not in (resolution.model or "").lower(),
            **(
                {
                    "thinking_stream_disposition": "displayable",
                    "thinking_round_trip_version": THINKING_ENVELOPE_VERSION,
                }
                if policy.verified
                and resolution.reasoning_effort != "none"
                and "kimi" not in (resolution.model or "").lower()
                else {}
            ),
        )

    def _schedule_reasoning_metadata_refresh(
        self, resolution: ConsoleProviderResolution, key: str
    ) -> asyncio.Task[None]:
        """Share one bounded metadata read per exact target across sends."""
        with self._reasoning_metadata_lock:
            in_flight = self._reasoning_metadata_refreshes.get(key)
            if in_flight is not None and not in_flight.done():
                return in_flight
            task = asyncio.create_task(self._refresh_reasoning_metadata(resolution, key))
            self._reasoning_metadata_refreshes[key] = task

        def release(finished: asyncio.Task[None]) -> None:
            with self._reasoning_metadata_lock:
                if self._reasoning_metadata_refreshes.get(key) is finished:
                    self._reasoning_metadata_refreshes.pop(key, None)

        task.add_done_callback(release)
        return task

    async def _refresh_reasoning_metadata(
        self, resolution: ConsoleProviderResolution, key: str
    ) -> None:
        from .local_reasoning import _LOCAL_FAMILIES
        from .local_reasoning_metadata import read_local_reasoning_metadata

        family = _LOCAL_FAMILIES.get(resolution.provider.lower())
        # Ollama exposes Go templates; until reviewed, use its server default.
        route = {
            "llama_cpp": "/props",
            "vllm": "/tokenizer_info",
            "strata": "/props",
            "polystrata": "/props",
        }.get(family)
        if not route:
            return
        base = resolution.base_url.rstrip("/").removesuffix("/chat/completions")
        base = base.removesuffix("/v1")
        cached = self._reasoning_metadata_cache.get(key)
        template, native_tools = cached[1:] if cached else (None, False)

        def observe_identity(build, template, model_path):
            self._native_metadata_cache.pop(key, None)
            if all(isinstance(value, str) and value.strip() for value in (build, template, model_path)):
                self._native_metadata_cache[key] = (
                    monotonic() + REASONING_METADATA_TTL_SECONDS,
                    build,
                    hashlib.sha256(template.encode()).hexdigest(),
                    hashlib.sha256(model_path.encode()).hexdigest(),
                )
                while len(self._native_metadata_cache) > REASONING_METADATA_CACHE_SIZE:
                    self._native_metadata_cache.pop(next(iter(self._native_metadata_cache)))

        try:
            template, tools_supported = await read_local_reasoning_metadata(
                self._active_http_client(),
                base + route,
                headers=self._authorization_headers(resolution.api_key),
                model=resolution.model if family in {"strata", "polystrata"} else None,
                **({"observe_identity": observe_identity} if family == "llama_cpp" else {}),
            )
            native_tools = (
                family in {"llama_cpp", "strata", "polystrata"} and tools_supported
            )
            ttl = REASONING_METADATA_TTL_SECONDS
        except Exception:  # noqa: BLE001 -- background metadata must never raise
            self._native_metadata_cache.pop(key, None)
            # Back off missing routes and keep the last successful facts.
            # Preferences are reapplied per send, never cached with metadata.
            ttl = REASONING_METADATA_RETRY_SECONDS
        self._reasoning_metadata_cache[key] = (
            monotonic() + ttl,
            template,
            native_tools,
        )
        while len(self._reasoning_metadata_cache) > REASONING_METADATA_CACHE_SIZE:
            self._reasoning_metadata_cache.pop(
                next(iter(self._reasoning_metadata_cache))
            )

    async def resolve_for_send(
        self, selection: ConsoleProviderSelection, *,
        _run_native: Callable[[Callable[[], Any]], Awaitable[Any]] | None = None,
    ) -> ConsoleProviderResolution:
        """Resolve readiness and attach the credential-free destination."""
        from tldw_chatbook.Chat.console_context_window import ContextWindowTarget

        resolver = self._resolve_for_send_unclassified
        original, code = _CONSOLE_PROVIDER_RESOLUTION_NATIVE_METHODS[1][1:]
        if (
            getattr(resolver, "__self__", None) is not self
            or getattr(resolver, "__func__", None) is not original
            or original.__code__ is not code
        ):
            _run_native = None
        resolution = (
            await resolver(selection)
            if _run_native is None
            else await resolver(selection, _run_native=_run_native)
        )
        if resolution.ready:
            target = ContextWindowTarget(
                selection.provider,
                resolution.readiness_key or resolution.provider,
                resolution.base_url,
                resolution.model or "",
                resolution.api_key,
            )
            # task-33081: sends must never wait on optional serving metadata
            # -- a slow or unreachable metadata endpoint could add the full
            # probe timeout to EVERY send. Attach the best cached window and
            # refresh the cache in the background so the NEXT send picks up
            # the verified value.
            window = self._get_context_windows().cached(target)
            self._schedule_context_window_refresh(target)
            if window.source == "server metadata":
                # TASK-34100.2 review round 2 (R2-3): every send path resolves
                # here; the Agents path reaches prepare_chat_request only with
                # trace capture on, so readiness never saw the server's window.
                CONSOLE_SEND_OUTCOMES.record_window(
                    target.family,
                    target.model,
                    window.tokens,
                    window.verified,
                    endpoint=target.endpoint,
                )
            resolution = replace(
                resolution,
                context_window=window,
                # TASK-34100.2 review F1: capped once, here, so the Agents
                # fit check, history bounding and the wire max_tokens all
                # reserve the reply the send preflight and readiness use.
                max_tokens=(
                    min(resolution.max_tokens, estimated_window_reply_cap(window.tokens))
                    if resolution.max_tokens is not None and not window.verified
                    else resolution.max_tokens
                ),
            )
        resolution = replace(
            resolution,
            endpoint_provenance=selection.endpoint_provenance,
        )
        return replace(
            resolution,
            resolved_destination=resolve_console_destination(resolution),
        )

    def _schedule_context_window_refresh(self, target: "ContextWindowTarget") -> None:
        """Warm serving metadata off the send path; never blocks the caller."""
        cache = self._get_context_windows()
        if not cache.needs_refresh(target):
            return
        try:
            task = asyncio.create_task(self._refresh_context_window(target))
        except RuntimeError:  # no running loop -- the next call reschedules
            return
        self._context_window_refreshes.add(task)
        task.add_done_callback(self._context_window_refreshes.discard)

    async def _refresh_context_window(self, target: "ContextWindowTarget") -> None:
        try:
            await self._get_context_windows().resolve(
                target, self._active_http_client()
            )
        except Exception:  # noqa: BLE001 -- background metadata must never raise
            logger.debug("Context-window metadata refresh failed", exc_info=True)

    async def _resolve_for_send_unclassified(
        self, selection: ConsoleProviderSelection, *,
        _run_native: Callable[[Callable[[], Any]], Awaitable[Any]] | None = None,
    ) -> ConsoleProviderResolution:
        """Resolve the provider selected by Console before sending.

        Args:
            selection: Current Console provider, model, endpoint, and sampling
                settings.

        Returns:
            Provider resolution used to either send or render recovery copy.
        """
        if not selection.provider.strip():
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                visible_copy="Select a provider and model before sending.",
            )
        if (
            not selection.configured_endpoint_fallback_allowed
            and not str(selection.base_url or "").strip()
        ):
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                visible_copy=(
                    "Provider blocked: this session's endpoint could not be "
                    "restored safely. Reopen the chat or choose provider settings "
                    "again before sending."
                ),
            )

        app_config = self._config_provider() or {}
        # ADR-343 custom endpoint registry: a resolvable ``custom-ep:<slug>``
        # id executes through its entry's family -- llama_cpp entry -> direct
        # llama path, openai_compatible -> generic custom path, ollama ->
        # ollama -- with the entry, not ``api_settings``, as the
        # provider-settings and endpoint source. A frozen execution family
        # never substitutes for the raw registry entry's current authority.
        custom_entry = entry_for(app_config, selection.provider)
        if split_custom_endpoint_id(selection.provider) and custom_entry is None:
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                visible_copy=missing_custom_endpoint_copy(app_config, selection.provider),
            )
        if selection.execution_provider:
            # ADR-200: a routed child freezes execution as well as its URL.
            # The raw registry entry still resolves credentials and readiness.
            frozen_execution = selection.execution_provider
            identity = resolve_console_provider_identity(
                "custom" if frozen_execution == "custom-hosted" else frozen_execution
            )
            identity = replace(identity, execution_key=frozen_execution)
        elif custom_entry is not None:
            identity = apply_custom_endpoint_engine_swap(
                resolve_console_provider_identity(
                    family_execution_key(custom_entry.family)
                ),
                custom_entry,
                app_config,
            )
        else:
            identity = resolve_console_provider_identity(selection.provider)
        entry_api_key: str | None = None
        entry_api_key_source: str | None = None
        if custom_entry is not None:
            # ADR-343: an entry that declares a credential resolves it from
            # the entry, not the family readiness -- ``custom`` and
            # ``llama_cpp`` are keyless families, so without this override a
            # keyed entry sends unauthenticated (server 401) while the Task 3
            # UI gate says Ready. The missing-key gate reuses Task 3's
            # session-settings semantics so the UI and the gateway block
            # identically. Entry presence owns the credential decision, including
            # None: a keyless entry never borrows the ordinary family's key.
            missing_entry_key = custom_endpoint_missing_key_readiness(
                custom_entry, identity.readiness_key, self._environ
            )
            if missing_entry_key is not None:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    visible_copy=missing_entry_key.user_message,
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )
            entry_api_key, entry_api_key_source = _custom_entry_credential(
                custom_entry, self._environ
            )
        if identity.uses_direct_llama_path:
            # TASK-34100.4 review (F3): an entry never blocks on the family
            # slot's own stranded key; its credential was resolved above.
            readiness = (
                custom_endpoint_family_readiness
                if custom_entry is not None
                else get_provider_readiness
            )(
                identity.readiness_key,
                app_config,
                environ=self._environ,
            )
            if not readiness.ready:
                return self._blocked_resolution(
                    selection,
                    provider=identity.execution_key,
                    visible_copy=readiness.user_message,
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                    api_key_source=readiness.api_key_source,
                )
            if custom_entry is not None and not selection.base_url_is_pinned:
                # ADR-343: the entry's base_url is the endpoint authority
                # for a custom-ep provider -- an edited entry re-resolves
                # on the next send, so a stale session-pinned URL never
                # outranks it. No UI path overrides a custom-ep URL (the
                # settings modal disables the field for custom-ep ids), and
                # detach converts the provider to the plain family key, so
                # its URL preservation is unaffected.
                llama_base_url = custom_entry.base_url
            else:
                llama_base_url = selection.base_url
            resolved = await self.resolve_llamacpp(
                LlamaCppProviderConfig(
                    base_url=llama_base_url or DEFAULT_LLAMACPP_BASE_URL,
                    explicit_model=selection.explicit_model,
                    configured_model=selection.configured_model,
                    api_key=(
                        entry_api_key
                        if custom_entry is not None
                        else readiness.api_key
                    ),
                    api_key_source=(
                        entry_api_key_source
                        if custom_entry is not None
                        else readiness.api_key_source
                    ),
                    temperature=selection.temperature,
                    top_p=selection.top_p,
                    min_p=selection.min_p,
                    top_k=selection.top_k,
                    max_tokens=selection.max_tokens,
                    seed=selection.seed,
                    presence_penalty=selection.presence_penalty,
                    frequency_penalty=selection.frequency_penalty,
                    reasoning_effort=selection.reasoning_effort,
                    reasoning_summary=selection.reasoning_summary,
                    verbosity=selection.verbosity,
                    thinking_effort=selection.thinking_effort,
                    thinking_budget_tokens=selection.thinking_budget_tokens,
                    streaming=selection.streaming,
                )
            )
            return await self._resolve_reasoning_history(
                replace(
                    resolved,
                    provider=identity.execution_key,
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                    continuation_protocol="chat_completions",
                    selected_provider=(
                        selection.provider
                        if split_custom_endpoint_id(selection.provider)
                        else ""
                    ),
                ),
                app_config,
            )

        if not identity.is_supported:
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                visible_copy=(
                    f"Provider blocked: '{selection.provider}' is not available in Console yet. "
                    "Choose a supported provider."
                ),
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
            )

        provider_settings: Mapping[str, object]
        if custom_entry is not None:
            # Registry entries flatten to the provider-settings aliases; the
            # family's own ``api_settings`` table is never consulted. The
            # entry resolved above guarantees a non-None view here.
            provider_settings = (
                custom_endpoint_provider_settings(app_config, selection.provider) or {}
            )
        else:
            try:
                provider_settings = console_provider_settings(
                    app_config, identity.readiness_key, strict=True
                )
            except ProviderSettingsError:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    visible_copy=(
                        "QwenCloud blocked: provider settings must be a configuration "
                        "table under api_settings.qwencloud."
                    ),
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )
        model = _first_string(
            selection.explicit_model,
            selection.configured_model,
            configured_provider_model(provider_settings),
        )
        if model is None:
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                visible_copy="Select a model before sending.",
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
            )

        api_mode: str | None = None
        qwencloud_configured_base_url: str | None = None
        effective_base_url: str | None
        if identity.execution_key == "qwencloud":
            try:
                api_mode = normalize_qwencloud_api_mode(
                    None,
                    provider_settings=provider_settings,
                )
            except ChatConfigurationError:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    model=model,
                    visible_copy=(
                        "QwenCloud blocked: invalid API mode setting. Choose "
                        "'responses' or 'chat_completions' in Settings."
                    ),
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )

            configured_base_url: str | None = None
            if "api_base_url" in provider_settings:
                raw_configured_base_url = provider_settings["api_base_url"]
                if not isinstance(raw_configured_base_url, str) or not (
                    raw_configured_base_url.strip()
                ):
                    return self._blocked_resolution(
                        selection,
                        provider=selection.provider,
                        model=model,
                        visible_copy=(
                            "QwenCloud blocked: invalid API base URL setting. Enter "
                            "an absolute HTTP(S) compatible-mode base URL in Settings."
                        ),
                        readiness_key=identity.readiness_key,
                        execution_key=identity.execution_key,
                    )
                configured_base_url = raw_configured_base_url

            try:
                qwencloud_configured_base_url = normalize_qwencloud_base_url(
                    configured_base_url
                )
                selected_base_url = selection.base_url
                if selected_base_url is None or (
                    isinstance(selected_base_url, str) and not selected_base_url.strip()
                ):
                    effective_base_url = qwencloud_configured_base_url
                else:
                    effective_base_url = normalize_qwencloud_base_url(
                        read_schemeless_loopback(selected_base_url)  # TASK-39042
                    )
            except ChatConfigurationError:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    model=model,
                    visible_copy=(
                        "QwenCloud blocked: invalid API base URL setting. Enter an "
                        "absolute HTTP(S) compatible-mode base URL in Settings."
                    ),
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )

        elif identity.execution_key == "deepseek":
            try:
                api_mode = _normalize_deepseek_api_mode(provider_settings)
            except ChatConfigurationError:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    model=model,
                    visible_copy=(
                        "DeepSeek blocked: API mode 'chat_completions' is supported; "
                        "Responses is unsupported."
                    ),
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )

            effective_base_url = effective_provider_endpoint(
                identity.readiness_key,
                selection.base_url,
                provider_settings,
            )
        else:
            # ADR-343: for a custom-ep provider the entry's base_url is the
            # endpoint authority (an edited entry re-resolves on the next
            # send), so a stale session-pinned URL never outranks the entry;
            # every other provider keeps session-selection precedence.
            effective_base_url = console_own_table_endpoint(
                identity.execution_key,
                app_config,
                effective_provider_endpoint(
                    identity.readiness_key,
                    custom_entry.base_url
                    if custom_entry is not None and not selection.base_url_is_pinned
                    else selection.base_url,
                    provider_settings,
                    custom_endpoint=custom_entry is not None,
                ),
                provider_settings,
                selection.base_url,
            )

        # TASK-40300: the endpoint contract decides, before the unsaved guard,
        # as readiness does; a refused custom entry never falls back to its
        # raw value.
        endpoint_error = effective_base_url and endpoint_refusal(
            identity.readiness_key, effective_base_url, custom_endpoint=bool(custom_entry)
        )
        if endpoint_error:
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                model=model,
                visible_copy=f"Provider blocked: {endpoint_error}",
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
            )

        if identity.execution_key == "qwencloud":
            endpoint_differs = (
                qwencloud_configured_base_url is None
                or effective_base_url != qwencloud_configured_base_url
            )
        else:
            endpoint_differs = generic_endpoint_differs(
                selection.base_url, provider_settings
            )

        # Resolvable custom-ep providers never reach the endpoint-not-saved
        # guard: their endpoint is config-backed by construction (the entry).
        if (
            selection.configured_endpoint_fallback_allowed
            and not selection.base_url_is_pinned
            and custom_entry is None
            and provider_uses_endpoint(identity.readiness_key, provider_settings)
            and endpoint_differs
        ):
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                model=model,
                visible_copy=unsaved_endpoint_copy(
                    selection.base_url, provider_settings
                ),
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
            )

        readiness_call = functools.partial(
            custom_endpoint_family_readiness
            if custom_entry is not None
            else get_provider_readiness,
            identity.readiness_key,
            app_config,
            environ=self._environ,
        )
        readiness = (
            await asyncio.to_thread(readiness_call)
            if _run_native is None
            else await _run_native(readiness_call)
        )
        if not readiness.ready:
            return self._blocked_resolution(
                selection,
                provider=selection.provider,
                model=model,
                visible_copy=readiness.user_message,
                readiness_key=identity.readiness_key,
                execution_key=identity.execution_key,
                api_key_source=readiness.api_key_source,
            )

        # Console sends are multi-turn by construction, so they -- and ONLY
        # they -- opt into the Anthropic per-turn cache_control breakpoint.
        # A one-shot caller of `chat_with_anthropic` (summarization, evals,
        # websearch) would pay the 1.25x cache-write premium on its whole
        # prefix and never read it back, so the flag is stamped here rather
        # than defaulted on inside the provider.
        #
        # NOTE: this flag does not gate the kill-switch end-to-end by
        # itself -- `chat_with_anthropic` ANDs it with
        # `_anthropic_caching_enabled()`, which reads `[caching]
        # anthropic_enabled` directly via `get_cli_setting()` and already
        # disables every cache_control breakpoint (system, tool, AND this
        # per-turn one) when the switch is off, regardless of what this
        # resolution carries. This value only needs to be *truthful* for
        # whatever inspects `ConsoleProviderResolution.prompt_caching`
        # (introspection/tests/telemetry), which is why the config-shape
        # bug below mattered even though sends were never at risk.
        prompt_caching: bool | None = None
        if identity.execution_key == "anthropic":
            prompt_caching = bool(
                _caching_config_value(app_config).get("anthropic_enabled", True)
            )
        engine_record = RECORDS_BY_KEY.get(identity.execution_key)
        # Engine-driven presets derive the protocol from their record
        # (Qodo finding 3, ADR-179): without it the prepare-time restore
        # check was skipped and checkpoints never round-tripped.
        continuation_protocol = (
            "chat_completions"
            if identity.execution_key in {"moonshot", "zai", "llama_cpp"}
            else api_mode
            if identity.execution_key == "deepseek"
            else engine_record.continuation_protocol
            if engine_record is not None
            and engine_record.engine_driven
            and engine_record.continuation_protocol is not None
            else None
        )
        request_timeout: float | None = None
        request_retries: int | None = None
        request_retry_delay: float | None = None
        if identity.execution_key in {"moonshot", "zai"}:
            try:
                (
                    request_timeout,
                    request_retries,
                    request_retry_delay,
                ) = _hosted_transport_policy(
                    provider_settings,
                    provider=identity.execution_key,
                )
            except ChatConfigurationError:
                return self._blocked_resolution(
                    selection,
                    provider=selection.provider,
                    model=model,
                    visible_copy=(
                        f"{selection.provider} blocked: invalid timeout or retry "
                        "settings. Correct the provider transport policy in Settings."
                    ),
                    readiness_key=identity.readiness_key,
                    execution_key=identity.execution_key,
                )

        resolved = ConsoleProviderResolution(
            provider=selection.provider,
            base_url=effective_base_url or "",
            model=model,
            ready=True,
            readiness_key=identity.readiness_key,
            execution_key=identity.execution_key,
            selected_provider=(
                selection.provider
                if split_custom_endpoint_id(selection.provider)
                else ""
            ),
            api_key=(
                entry_api_key if custom_entry is not None else readiness.api_key
            ),
            api_key_source=(
                entry_api_key_source
                if custom_entry is not None
                else readiness.api_key_source
            ),
            prompt_caching=prompt_caching,
            api_mode=api_mode,
            continuation_protocol=continuation_protocol,
            request_timeout=request_timeout,
            request_retries=request_retries,
            request_retry_delay=request_retry_delay,
            temperature=selection.temperature,
            top_p=selection.top_p,
            min_p=selection.min_p,
            top_k=selection.top_k,
            max_tokens=selection.max_tokens,
            seed=selection.seed,
            presence_penalty=selection.presence_penalty,
            frequency_penalty=selection.frequency_penalty,
            reasoning_effort=(
                provider_settings.get("reasoning_effort")
                if identity.execution_key == "deepseek"
                and selection.reasoning_effort is None
                else selection.reasoning_effort
            ),
            reasoning_summary=selection.reasoning_summary,
            verbosity=selection.verbosity,
            thinking_effort=selection.thinking_effort,
            thinking_budget_tokens=selection.thinking_budget_tokens,
            streaming=selection.streaming,
            **_thinking_stream_capability(
                identity.execution_key,
                model=model,
                reasoning_effort=selection.reasoning_effort,
            ),
        )

        return await self._resolve_reasoning_history(resolved, app_config)
    def _automatic_local_request(
        self,
        *,
        model: str,
        base_url: str,
        messages: list[Mapping[str, Any]],
        max_tokens: int | None,
        prepared: PreparedProviderRequest | None,
    ) -> PreparedProviderRequest | None:
        """Prepare a direct local helper, or keep a caller's exact artifact."""
        automatic = current_automatic_work()
        if automatic is None:
            return None
        cap = automatic.output_cap(max_tokens)
        if prepared is None:
            prepared = self.prepare_chat_request(
                ConsoleProviderResolution(
                    provider="llama_cpp",
                    model=model,
                    base_url=base_url,
                    ready=True,
                    max_tokens=cap,
                ),
                messages,
                apply_safety_window=False,
            )
        if prepared.known_overflow:
            raise ChatBadRequestError(
                "Local request exceeds input capacity.", provider="llama_cpp"
            )
        return _cap_automatic_prepared(prepared, cap)

    @_provider_recovery.unqualified
    async def stream_llamacpp_chat(
        self,
        *,
        reasoning_prefill: PrefillSnapshot | None = None,
        native_prefill_request: PreparedProviderRequest | None = None,
        base_url: str,
        model: str,
        reasoning_replay: ReasoningReplayPolicy | None = None,
        local_structured_thinking: bool = False,
        messages: list[Mapping[str, Any]],
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        api_key: str | None = None,
        provider: str = "llama_cpp",
        protocol: str = "chat_completions",
        thinking_stream_disposition: ReasoningDisposition = "ignored",
        on_fallback_retry_started: "Callable[[], None] | None" = None,
        on_fallback_transition: "Callable[[bool], Awaitable[None]] | None" = None,
        on_fallback_request: "Callable[[str, Mapping[str, Any]], None] | None" = None,
        on_fallback_retry: "Callable[[dict[str, Any], str, bool], None] | None" = None,
        on_synthetic_output: "Callable[[], None] | None" = None,
        before_adapter: Callable[[], Awaitable[_ProviderAdapterAdmission]]
        | None = None,
        before_fallback_adapter: (
            Callable[[str, Mapping[str, Any]], Awaitable[_ProviderAdapterAdmission]]
            | None
        ) = None,
        _automatic_prepared: PreparedProviderRequest | None = None,
        _automatic_signals: ConsoleProviderCallSignals | None = None,
        _trace_signals: object = None,
    ) -> AsyncIterator[ProviderStreamItem]:
        """Stream OpenAI-compatible chat completion chunks from llama.cpp.

        Args:
            base_url: llama.cpp server endpoint.
            model: Model identifier to send.
            messages: OpenAI-compatible chat messages.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling value.
            min_p: Optional min-p sampling value.
            top_k: Optional top-k sampling value.
            max_tokens: Optional response token limit.
            seed: Optional deterministic generation seed.
            presence_penalty: Optional presence penalty value.
            frequency_penalty: Optional frequency penalty value.
            reasoning_effort: Optional thinking level forwarded as
                ``chat_template_kwargs.reasoning_effort``.
            thinking_budget_tokens: Optional thinking token budget sent as
                the top-level ``reasoning_budget_tokens`` field.
            thinking_stream_disposition: Frozen adapter decision controlling
                whether start-anchored thinking is split into typed events.
            before_adapter: Required callback issuing authority for the initial
                adapter entry.
            before_fallback_adapter: Required callback issuing distinct authority
                for a stream-to-completion retry.

        Yields:
            Assistant-visible content chunks.
        """
        from .reasoning_prefill import PrefillUnsupportedError

        if reasoning_prefill is not None:
            raise PrefillUnsupportedError(
                "Native reasoning prefill transport is not qualified."
            )

        self._validate_local_native_owner(
            native_prefill_request,
            provider=provider,
            base_url=base_url,
            model=model,
            protocol=protocol,
            reasoning_effort=reasoning_effort,
        )
        normalized_base_url = normalize_llamacpp_base_url(base_url)
        if endpoint_refusal("llama_cpp", normalized_base_url):
            raise ValueError("invalid llama.cpp base URL")

        prepared = self._automatic_local_request(
            model=model,
            base_url=base_url,
            messages=messages,
            max_tokens=max_tokens,
            prepared=_automatic_prepared,
        )
        call_signals = _automatic_signals
        if prepared is not None:
            messages = [thaw_json(row) for row in prepared.messages]
            max_tokens = prepared.capacity.effective_response_tokens
            call_signals = (
                call_signals or ConsoleProviderStreamSignals().new_usage_call()
            )
        payload = build_llamacpp_chat_payload(
            native_prefill_request=native_prefill_request,
            reasoning_replay=reasoning_replay,
            model=model,
            messages=messages,
            stream=True,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        think_splitter = (
            StartAnchoredThinkSplitter()
            if thinking_stream_disposition == "displayable"
            else None
        )
        tool_accumulator = _ToolCallAccumulator() if payload.get("tools") else None
        emitted_content = False
        received_content = False
        stream_error: Exception | None = None
        client = self._active_http_client()
        request_url = f"{normalized_base_url.rstrip('/')}/v1/chat/completions"
        from tldw_chatbook.Utils.sensitive_llm_logging import check_scoped_provider_url

        scoped = check_scoped_provider_url(request_url)
        transport_options = {"follow_redirects": False} if scoped or native_prefill_request is not None else {}
        headers = self._authorization_headers(api_key)
        if before_adapter is None:
            raise TraceCallPersistenceError()
        admission = await before_adapter()
        self._validate_local_native_owner(
            native_prefill_request,
            provider=provider,
            base_url=base_url,
            model=model,
            protocol=protocol,
            reasoning_effort=reasoning_effort,
        )
        try:
            with _automatic_generation(prepared, call_signals):
                _check_automatic_dispatch()
                stream_context = self._enter_provider_adapter(
                    admission,
                    client.stream,
                    "POST",
                    request_url,
                    json=payload,
                    headers=headers,
                    _console_trace_signals=_trace_signals,
                    **transport_options,
                )
                async with stream_context as response:
                    if getattr(response, "is_error", False) is True:
                        await response.aread()  # the body says why (V2-F3)
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        self._note_provider_failure(
                            _trace_signals, provider, exc, api_key=api_key, direct_http=True
                        )
                        raise
                    self._note_provider_outcome(_trace_signals, None)
                    async for line in response.aiter_lines():
                        decoded = _decode_stream_item(line)
                        if (
                            native_prefill_request is not None
                            and isinstance(decoded, Mapping)
                            and decoded.get("error") is not None
                        ):
                            raise ChatProviderError(
                                "Native local provider request failed.",
                                provider=provider,
                            )
                        if (
                            native_prefill_request is not None
                            and line.startswith("data:")
                            and line[5:].strip() not in {"", "[DONE]"}
                            and not isinstance(decoded, Mapping)
                        ):
                            raise ChatProviderError(
                                "Native local response is invalid.", provider=provider
                            )
                        if tool_accumulator is not None:
                            tool_accumulator.feed_payload(
                                decoded, native=native_prefill_request is not None
                            )
                        _check_automatic_dispatch()
                        if line.startswith("data:"):
                            # Parse independent of call_signals: the console
                            # signal is UI bookkeeping, but the session
                            # ledger must record even when signals are
                            # absent (the native tap's precondition).
                            try:
                                usage_payload = json.loads(line[5:].strip())
                            except (ValueError, TypeError):
                                pass
                            else:
                                if isinstance(usage_payload, Mapping):
                                    _maybe_record_usage(usage_payload, call_signals)
                                    # Gateway-native stream: record the bare
                                    # usage dict, exactly once.
                                    _record_gateway_native_usage(usage_payload)
                        if (
                            thinking_stream_disposition == "displayable"
                            or local_structured_thinking
                        ) and line.startswith("data:"):
                            try:
                                structured_payload = json.loads(line[5:].strip())
                            except (ValueError, TypeError):
                                structured_payload = None
                            if isinstance(structured_payload, Mapping):
                                event = _structured_local_thinking(
                                    structured_payload,
                                    provider=provider,
                                    model=model,
                                    protocol=protocol,
                                )
                                if event is not None:
                                    received_content = True
                                    think_splitter = None
                                    yield event
                        chunk = self._content_from_sse_line(line)
                        if chunk:
                            received_content = True
                            split = think_splitter.feed(chunk) if think_splitter else None
                            if split is None:
                                emitted_content = True
                                yield chunk
                                continue
                            if split.thinking:
                                yield _local_thinking_delta(
                                    split.thinking,
                                    provider=provider,
                                    model=model,
                                    protocol=protocol,
                                )
                            if split.content:
                                emitted_content = True
                                yield split.content
        except httpx.HTTPError as exc:
            if native_prefill_request is not None:
                stream_error = ChatProviderError(
                    "Native local provider request failed.", provider=provider
                )
            else:
                if emitted_content:
                    raise
                if isinstance(exc, httpx.HTTPStatusError):
                    _raise_if_context_overflow(exc, provider=provider, api_key=api_key)
                stream_error = exc
        finally:
            if call_signals is not None:
                call_signals.close_usage_call()

        if stream_error is None and think_splitter is not None:
            terminal = think_splitter.flush()
            if terminal.thinking:
                yield _local_thinking_delta(
                    terminal.thinking,
                    provider=provider,
                    model=model,
                    protocol=protocol,
                )
            if terminal.content:
                emitted_content = True
                yield terminal.content
            if terminal.status == "failed":
                raise ProviderThinkingCaptureError("Provider thinking capture failed.")
        # No response bytes does not establish no delivery. A seeded request
        # with a failed transport must not automatically inject the seed again.
        if native_prefill_request is not None and stream_error is not None:
            raise stream_error
        if (
            stream_error is None
            and tool_accumulator is not None
            and native_prefill_request is not None
        ):
            tool_accumulator.validated_native_calls()
        if (
            stream_error is None
            and tool_accumulator is not None
            and tool_accumulator.calls()
        ):
            yield ProviderToolCalls(tool_accumulator.calls())
            return
        if emitted_content:
            return
        if received_content:
            # Think-only reply: the filter removed every chunk, so a
            # non-streaming retry would return the same text — skip it and
            # surface any stream error that followed the content instead.
            if stream_error is not None:
                raise stream_error
            return

        if on_fallback_retry_started is not None:
            try:
                on_fallback_retry_started()
            except Exception:
                logger.warning("model_retry_capture_failed")
        if on_fallback_transition is not None:
            await on_fallback_transition(stream_error is not None)
        fallback_payload = build_llamacpp_chat_payload(
            native_prefill_request=native_prefill_request,
            reasoning_replay=reasoning_replay,
            model=model,
            messages=messages,
            stream=False,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        fallback_endpoint = f"{normalized_base_url.rstrip('/')}/v1/chat/completions"
        if on_fallback_request is not None:
            on_fallback_request(fallback_endpoint, fallback_payload)
        if before_fallback_adapter is None:
            raise TraceCallPersistenceError()
        fallback_admission = await before_fallback_adapter(
            fallback_endpoint, fallback_payload
        )
        fallback_result = await self.complete_llamacpp_chat(
            native_prefill_request=native_prefill_request,
            local_structured_thinking=local_structured_thinking,
            reasoning_replay=reasoning_replay,
            base_url=normalized_base_url,
            model=model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
            api_key=api_key,
            provider=provider,
            protocol=protocol,
            thinking_stream_disposition=thinking_stream_disposition,
            include_thinking_events=True,
            adapter_admission=fallback_admission,
            _trace_signals=_trace_signals,
            **(
                {
                    "_automatic_prepared": prepared,
                    "_automatic_signals": call_signals._aggregate.new_usage_call(),
                }
                if prepared is not None and call_signals is not None
                else {}
            ),
        )
        fallback_items, fallback_capture_failed = _unpack_local_completion_result(
            fallback_result
        )
        fallback = "".join(item for item in fallback_items if isinstance(item, str))
        # task-19324: this retry is a SECOND HTTP request to the server. It
        # is made below the Console capture seam (which wraps stream_chat's
        # one call), so without this hook a turn that really made two calls
        # showed only one in the Inspector -- understating what was sent, on
        # exactly the degraded turn a user opens the Inspector to inspect.
        if on_fallback_retry is not None:
            try:
                on_fallback_retry(
                    fallback_payload,
                    fallback or "",
                    fallback_capture_failed,
                )
            except Exception as exc:
                # Capture must never break a send (task-18300 contract) -- but
                # a constant message made the degraded path this exists to
                # EXPLAIN undiagnosable (Qodo #6). The type name is enough to
                # act on and, unlike a traceback, cannot carry payload from
                # the frame's locals.
                logger.warning(
                    f"exchange_capture_fallback_failed: {type(exc).__name__}"
                )
        if fallback_items:
            for item in fallback_items:
                yield item
        if fallback_capture_failed:
            raise ProviderThinkingCaptureError("Provider thinking capture failed.")
        if fallback_items:
            return
        if stream_error is not None:
            raise stream_error

    @_provider_recovery.unqualified
    async def complete_llamacpp_chat(
        self,
        *,
        reasoning_prefill: PrefillSnapshot | None = None,
        native_prefill_request: PreparedProviderRequest | None = None,
        base_url: str,
        model: str,
        reasoning_replay: ReasoningReplayPolicy | None = None,
        local_structured_thinking: bool = False,
        messages: list[Mapping[str, Any]],
        temperature: float | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        reasoning_effort: str | None = None,
        thinking_budget_tokens: int | None = None,
        strict_response: bool = False,
        api_key: str | None = None,
        request_timeout: float | None = None,
        provider: str = "llama_cpp",
        protocol: str = "chat_completions",
        thinking_stream_disposition: ReasoningDisposition = "ignored",
        include_thinking_events: bool = False,
        before_dispatch: "Callable[[str, Mapping[str, Any]], None] | None" = None,
        before_adapter: Callable[[], Awaitable[_ProviderAdapterAdmission]]
        | None = None,
        adapter_admission: _ProviderAdapterAdmission | None = None,
        _automatic_prepared: PreparedProviderRequest | None = None,
        _automatic_signals: ConsoleProviderCallSignals | None = None,
        _trace_signals: object = None,
    ) -> str | _LocalCompletionResult:
        """Request a non-streaming OpenAI-compatible chat completion.

        Args:
            base_url: llama.cpp server endpoint.
            model: Model identifier to send.
            messages: OpenAI-compatible chat messages.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling value.
            min_p: Optional min-p sampling value.
            top_k: Optional top-k sampling value.
            max_tokens: Optional response token limit.
            seed: Optional deterministic generation seed.
            presence_penalty: Optional presence penalty value.
            frequency_penalty: Optional frequency penalty value.
            reasoning_effort: Optional thinking level forwarded as
                ``chat_template_kwargs.reasoning_effort``.
            thinking_budget_tokens: Optional thinking token budget sent as
                the top-level ``reasoning_budget_tokens`` field.
            strict_response: Raise when the provider response has no supported
                assistant-content shape instead of treating it as empty.
            request_timeout: Optional per-request HTTP timeout override.
            thinking_stream_disposition: Frozen adapter decision controlling
                whether start-anchored thinking is split into typed events.
            before_adapter: Callback issuing adapter-entry authority when
                ``adapter_admission`` is not supplied.
            adapter_admission: Explicit issuer-bound authority for this adapter
                entry.

        Returns:
            Assistant-visible completion text.
        """
        from .reasoning_prefill import PrefillUnsupportedError

        if reasoning_prefill is not None:
            raise PrefillUnsupportedError(
                "Native reasoning prefill transport is not qualified."
            )

        self._validate_local_native_owner(
            native_prefill_request,
            provider=provider,
            base_url=base_url,
            model=model,
            protocol=protocol,
            reasoning_effort=reasoning_effort,
        )
        normalized_base_url = normalize_llamacpp_base_url(base_url)
        if endpoint_refusal("llama_cpp", normalized_base_url):
            raise ValueError("invalid llama.cpp base URL")

        prepared = self._automatic_local_request(
            model=model,
            base_url=base_url,
            messages=messages,
            max_tokens=max_tokens,
            prepared=_automatic_prepared,
        )
        call_signals = _automatic_signals
        if prepared is not None:
            messages = [thaw_json(row) for row in prepared.messages]
            max_tokens = prepared.capacity.effective_response_tokens
            call_signals = (
                call_signals or ConsoleProviderStreamSignals().new_usage_call()
            )
        request_url = f"{normalized_base_url.rstrip('/')}/v1/chat/completions"
        payload = build_llamacpp_chat_payload(
            native_prefill_request=native_prefill_request,
            reasoning_replay=reasoning_replay,
            model=model,
            messages=messages,
            stream=False,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        client = self._active_http_client()
        try:
            with _automatic_generation(prepared, call_signals):
                _check_automatic_dispatch()
                headers = self._authorization_headers(api_key)
                sensitive_request = is_sensitive_llm_request()
                if before_dispatch is not None:
                    before_dispatch(request_url, payload)
                admission = adapter_admission
                if admission is None and before_adapter is not None:
                    admission = await before_adapter()
                if admission is None:
                    raise TraceCallPersistenceError()
                self._validate_local_native_owner(
                    native_prefill_request,
                    provider=provider,
                    base_url=base_url,
                    model=model,
                    protocol=protocol,
                    reasoning_effort=reasoning_effort,
                )
                request_call = (
                    self._post_without_high_level_http_log if sensitive_request else client.post
                )
                request_kwargs = (
                    {"json_payload": payload, "headers": headers}
                    if sensitive_request
                    else {"json": payload, "headers": headers}
                )
                if native_prefill_request is not None and not sensitive_request:
                    request_kwargs["follow_redirects"] = False
                if request_timeout is not None:
                    request_kwargs["timeout"] = request_timeout
                if sensitive_request:
                    response = await self._enter_provider_adapter(
                        admission,
                        request_call,
                        client,
                        request_url,
                        _console_trace_signals=_trace_signals,
                        **request_kwargs,
                    )
                else:
                    response = await self._enter_provider_adapter(
                        admission,
                        request_call,
                        request_url,
                        _console_trace_signals=_trace_signals,
                        **request_kwargs,
                    )
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    self._note_provider_failure(
                        _trace_signals, provider, exc, api_key=api_key, direct_http=True
                    )
                    raise
                self._note_provider_outcome(_trace_signals, None)
                response.raise_for_status()
                if native_prefill_request is not None:
                    decoded = response.json()
                    if (
                        isinstance(decoded, Mapping)
                        and decoded.get("error") is not None
                    ):
                        raise ChatProviderError(
                            "Native local provider request failed.", provider=provider
                        )
                if call_signals is not None:
                    payload_response = response.json()
                    if isinstance(payload_response, Mapping):
                        _maybe_record_usage(payload_response, call_signals)
                        # Gateway-native one-shot response: record the bare
                        # usage dict, exactly once.
                        _record_gateway_native_usage(payload_response)
                structured_event = (
                    _structured_local_thinking(
                        response.json(), provider=provider, model=model, protocol=protocol
                    )
                    if thinking_stream_disposition == "displayable" or local_structured_thinking
                    else None
                )
                content = self._content_from_completion_response(response)
                if content is None and strict_response and structured_event is None:
                    raise ChatProviderError(
                        "Provider returned an unsupported auxiliary response.",
                        provider="llama_cpp",
                    )
                result = (
                    _LocalCompletionResult(
                        items=(structured_event, *((content,) if content else ()))
                    )
                    if structured_event is not None
                    else _split_local_completion_items(
                        content or "",
                        provider=provider,
                        model=model,
                        protocol=protocol,
                    )
                    if thinking_stream_disposition == "displayable"
                    else _LocalCompletionResult(items=(content,) if content else ())
                )
                if payload.get("tools"):
                    accumulator = _ToolCallAccumulator()
                    accumulator.feed_payload(
                        response.json(), native=native_prefill_request is not None
                    )
                    if native_prefill_request is not None:
                        accumulator.validated_native_calls()
                    if accumulator.calls():
                        result = _LocalCompletionResult(
                            items=(
                                *result.items,
                                ProviderToolCalls(accumulator.calls()),
                            )
                        )
                if include_thinking_events:
                    return result
                if result.capture_failed:
                    return ""
                return "".join(item for item in result.items if isinstance(item, str))
        except (httpx.HTTPError, json.JSONDecodeError):
            if native_prefill_request is None:
                raise
        finally:
            if call_signals is not None:
                call_signals.close_usage_call()
        raise ChatProviderError(
            "Native local provider request failed.", provider=provider
        )

    @staticmethod
    @_provider_recovery.unqualified
    async def _post_without_high_level_http_log(
        client: httpx.AsyncClient,
        url: str,
        *,
        json_payload: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """POST through this client's transport without HTTPX's URL-bearing INFO log."""

        from tldw_chatbook.Utils.sensitive_llm_logging import check_scoped_provider_url

        check_scoped_provider_url(url)
        timeout_kwargs = {"timeout": timeout} if timeout is not None else {}
        request = client.build_request(
            "POST", url, json=json_payload, headers=headers, **timeout_kwargs
        )
        transport = client._transport_for_url(request.url)
        _check_automatic_dispatch()
        response = await transport.handle_async_request(request)
        response.request = request
        try:
            await response.aread()
        finally:
            await response.aclose()
        return response

    async def complete_auxiliary(
        self,
        request: AuxiliaryCompletionRequest,
        *,
        route: ConsoleRequestRoute | None = None,
        rule_lease: RuleHelperLease | None = None,
    ) -> AuxiliaryCompletionResult:
        """Run a sensitive completion, optionally under native-rule custody."""
        if rule_lease is None:
            return await self._complete_auxiliary(request, route=route)
        from .response_rules.models import MAX_HELPER_OUTPUT_TOKENS
        from .response_rules.resources import RuleHelperLease

        if not isinstance(rule_lease, RuleHelperLease):
            raise TypeError("rule_lease")
        try:
            if not isinstance(request, AuxiliaryCompletionRequest):
                raise TypeError("request must be an AuxiliaryCompletionRequest")
            if route is not None:
                raise TraceProvenanceAlignmentError(
                    "native rule helper route must be capture-off"
                )
            if not rule_lease.acceptance_current:
                raise asyncio.CancelledError
            remaining = rule_lease.remaining_seconds
            timeout = request.resolution.request_timeout
            resolution = replace(
                request.resolution,
                request_timeout=min(
                    remaining,
                    timeout if timeout is not None and timeout > 0 else remaining,
                ),
                request_retries=0,
            )
            request = replace(
                request,
                resolution=resolution,
                max_output_tokens=min(
                    request.max_output_tokens,
                    MAX_HELPER_OUTPUT_TOKENS,
                    (
                        resolution.max_tokens
                        if resolution.max_tokens is not None
                        else MAX_HELPER_OUTPUT_TOKENS
                    ),
                ),
            )
            async with asyncio.timeout(remaining):
                result = await self._complete_auxiliary(request, rule_lease=rule_lease)
            if not rule_lease.acceptance_current:
                raise asyncio.CancelledError
            return result
        except BaseException:
            rule_lease.cancel_acceptance("retired")
            raise
        finally:
            rule_lease.release_unused()

    async def _complete_auxiliary(
        self,
        request: AuxiliaryCompletionRequest,
        *,
        route: ConsoleRequestRoute | None = None,
        rule_lease: RuleHelperLease | None = None,
        native_accounting: bool = False,
    ) -> AuxiliaryCompletionResult:
        """Run exactly one sensitive, non-streaming completion.

        The captured resolution is the sole provider authority. This path
        deliberately bypasses normal Console history, tools, streaming
        normalization, fallback copy, and persistence.
        """

        from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkRefused

        if not isinstance(request, AuxiliaryCompletionRequest):
            raise TypeError("request must be an AuxiliaryCompletionRequest")
        refuse_a_refused_endpoint(request.resolution)
        if route not in {None, ConsoleRequestRoute.AUTO_COMPACTION}:
            raise TraceProvenanceAlignmentError(
                "auxiliary completion route is not capture-off"
            )
        if route is not None:
            request_route_provenance(route)
        admission = self._capture_off_admission(route)
        automatic = current_automatic_work()
        if automatic is not None:
            request = replace(
                request,
                max_output_tokens=automatic.output_cap(
                    min(request.max_output_tokens, request.resolution.max_tokens)
                    if request.resolution.max_tokens is not None
                    else request.max_output_tokens
                ),
            )
        resolution = replace(
            request.resolution,
            streaming=False,
            max_tokens=request.max_output_tokens,
        )
        provider = resolution.provider
        model = cast(str, resolution.model)
        messages = cast(
            list[Mapping[str, Any]], _thaw_auxiliary_value(request.messages)
        )
        prepared = None
        call_signals = (
            ConsoleProviderStreamSignals().new_usage_call()
            if native_accounting
            else None
        )
        if automatic is not None or rule_lease is not None or native_accounting:
            prepare = functools.partial(
                self.prepare_chat_request,
                resolution,
                messages,
                apply_safety_window=False,
                response_format=request.response_format,
            )
            prepared = (
                await rule_lease.run_preparation(prepare)
                if rule_lease is not None
                else prepare()
            )
            if prepared.known_overflow:
                raise ChatBadRequestError(
                    "Auxiliary request exceeds input capacity.", provider=provider
                )
            prepared = _cap_automatic_prepared(prepared, request.max_output_tokens)
            resolution = replace(
                resolution,
                max_tokens=prepared.capacity.effective_response_tokens,
                request_retries=0,
            )
            request = replace(request, max_output_tokens=resolution.max_tokens)
            call_signals = ConsoleProviderStreamSignals().new_usage_call()
        if rule_lease is not None:
            if not rule_lease.acceptance_current:
                raise asyncio.CancelledError
            resolution = replace(
                resolution,
                request_timeout=min(resolution.request_timeout, rule_lease.remaining_seconds),
            )
        response: Any = _UNSUPPORTED_RESPONSE
        try:
            with sensitive_llm_request():
                if resolution.provider in {"llama_cpp", "local_llamacpp"}:
                    # Thinking controls follow ADR-311: level via
                    # chat_template_kwargs, budget via top-level
                    # reasoning_budget_tokens. Auxiliary requests inherit session
                    # thinking settings (documented parity with cloud
                    # providers).
                    async def complete_local():
                        try:
                            return await self.complete_llamacpp_chat(
                                local_structured_thinking=resolution.local_structured_thinking,
                                reasoning_replay=resolution.reasoning_replay,
                                base_url=resolution.base_url,
                                model=model,
                                messages=messages,
                                temperature=resolution.temperature,
                                top_p=resolution.top_p,
                                min_p=resolution.min_p,
                                top_k=resolution.top_k,
                                max_tokens=request.max_output_tokens,
                                seed=resolution.seed,
                                presence_penalty=resolution.presence_penalty,
                                frequency_penalty=resolution.frequency_penalty,
                                reasoning_effort=resolution.reasoning_effort,
                                thinking_budget_tokens=resolution.thinking_budget_tokens,
                                strict_response=True,
                                api_key=resolution.api_key,
                                **(
                                    {
                                        "_automatic_prepared": prepared,
                                        "_automatic_signals": call_signals,
                                    }
                                    if call_signals is not None
                                    else {}
                                ),
                                request_timeout=resolution.request_timeout,
                                thinking_stream_disposition=(
                                    resolution.thinking_stream_disposition
                                ),
                                include_thinking_events=True,
                                adapter_admission=admission,
                            )
                        finally:
                            if rule_lease is not None and call_signals is not None:
                                call_signals.close_usage_call()
                    text = (
                        await rule_lease.run_async(
                            complete_local,
                            lambda _: ProviderUsage.from_provider_payload(
                                call_signals.usage_snapshot(), provider=provider, model=model
                            ) if call_signals is not None else None,
                        )
                        if rule_lease is not None else await complete_local()
                    )
                else:
                    kwargs = (
                        self._chat_api_kwargs_from_prepared(resolution, prepared)
                        if prepared is not None
                        else self._auxiliary_chat_api_kwargs(request, resolution)
                    )
                    if rule_lease is not None:
                        # Preparation must retain this helper's transport limits.
                        kwargs.update(
                            api_base_url=kwargs.get("api_base_url") or _adapter_api_base_url(resolution),
                            request_timeout=resolution.request_timeout,
                            request_retries=0,
                            request_retry_delay=resolution.request_retry_delay,
                        )
                    with _automatic_generation(prepared, call_signals):
                        context = copy_context()
                        if rule_lease is None:
                            response = await asyncio.to_thread(
                                context.run,
                                self._complete_sensitive_sync,
                                kwargs,
                                admission,
                                resolution.provider,
                            )
                            if call_signals is not None and isinstance(
                                response, Mapping
                            ):
                                _maybe_record_usage(response, call_signals)
                        else:

                            def native_worker():
                                try:
                                    raw = context.run(
                                        self._complete_sensitive_sync,
                                        kwargs,
                                        admission,
                                        resolution.provider,
                                        min(resolution.request_timeout, rule_lease.remaining_seconds),
                                    )
                                    if call_signals is not None and isinstance(
                                        raw, Mapping
                                    ):
                                        _maybe_record_usage(raw, call_signals)
                                    return raw
                                finally:
                                    if call_signals is not None:
                                        call_signals.close_usage_call()

                            response = await rule_lease.run_sync(
                                native_worker,
                                lambda raw: (
                                    ProviderUsage.from_provider_payload(
                                        raw.get("usage"), provider=provider, model=model
                                    )
                                    if isinstance(raw, Mapping)
                                    else None
                                ),
                            )
        except AutomaticWorkRefused:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            from tldw_chatbook.LLM_Calls.provider_outcomes import PRE_EFFECT_ERRORS

            if isinstance(exc, PRE_EFFECT_ERRORS):
                raise
            typed_error = project_provider_error(exc, provider)
            if typed_error is not None:
                raise typed_error from None
            if isinstance(exc, ChatConfigurationError) and exc.status_code is None:
                # task-32342: a status-less configuration error never reached
                # the provider -- the request could not be built or its reply
                # could not be read, locally. The wrapping below has no status
                # to carry, so it substituted 502 and renamed the failure a
                # provider outage; the Console provider test then reported
                # "provider_error" for what is a bad_request (Qodo #2). Its
                # message is already redacted at the raise site, so re-raise
                # it untouched. A configuration error that DOES carry a
                # provider status keeps the normal wrapping.
                raise
            if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                status_code = 408
            elif isinstance(exc, (ConnectionError, OSError, httpx.ConnectError)):
                status_code = 503
            elif isinstance(exc, httpx.HTTPStatusError):
                status_code = exc.response.status_code
            else:
                status_code = getattr(exc, "status_code", 502)
            raise _gateway_sentence(ChatProviderError(
                _error_copy_for(safe_provider_error_copy, resolution, exc),
                provider=provider,
                status_code=status_code if isinstance(status_code, int) else 502,
            )) from None
        finally:
            if call_signals is not None and rule_lease is None:
                call_signals.close_usage_call()

        usage: ProviderUsage | None = None
        if (native_accounting or rule_lease is not None) and call_signals is not None:
            usage = ProviderUsage.from_provider_payload(
                call_signals.usage_snapshot(), provider=provider, model=model
            )
        if response is not _UNSUPPORTED_RESPONSE:
            text = self._auxiliary_response_text(response)
            if isinstance(response, Mapping):
                usage = ProviderUsage.from_provider_payload(
                    response.get("usage"),
                    provider=provider,
                    model=model,
                )

        if not isinstance(text, (str, _LocalCompletionResult)):
            raise ChatProviderError(
                "Provider returned an unsupported auxiliary response.",
                provider=provider,
            )
        try:
            text = self._normalize_auxiliary_thinking(text, resolution)
        except ProviderThinkingCaptureError as exc:
            raise _gateway_sentence(ChatProviderError(
                safe_provider_error_copy(provider, exc),
                provider=provider,
                status_code=502,
            )) from None
        return AuxiliaryCompletionResult(
            provider=provider,
            model=model,
            text=text,
            usage=usage,
        )

    @staticmethod
    def _normalize_auxiliary_thinking(
        text: str | _LocalCompletionResult,
        resolution: ConsoleProviderResolution,
    ) -> str:
        """Return assistant-visible text under the frozen adapter disposition."""

        if isinstance(text, _LocalCompletionResult):
            result = text
        elif resolution.thinking_stream_disposition == "displayable":
            result = _split_local_completion_items(
                text,
                provider=resolution.provider,
                model=cast(str, resolution.model),
                protocol=_thinking_protocol(resolution),
            )
        else:
            return text
        if result.capture_failed:
            raise ProviderThinkingCaptureError("Provider thinking capture failed.")
        return "".join(item for item in result.items if isinstance(item, str))

    def _complete_sensitive_sync(
        self,
        kwargs: Mapping[str, Any],
        admission: _ProviderAdapterAdmission,
        provider: str = "",
        native_timeout: float | None = None,
    ) -> Any:
        """Invoke the final synchronous adapter under the sensitive policy.

        ``provider`` is the session-facing cost identity, not its handler (TASK-28229).
        """
        provider_key = provider_config_key(provider)
        with (
            sensitive_llm_request(),
            capture_rate_limits_for(provider_key),
            native_rule_transport_timeout(native_timeout),
        ):
            _check_automatic_dispatch()
            return self._enter_provider_adapter(admission, self._chat_api_call, **dict(kwargs))

    @staticmethod
    def _auxiliary_response_text(response: Any) -> str:
        """Extract exact assistant text from supported non-streaming shapes."""

        if isinstance(response, str):
            return response
        if not isinstance(response, Mapping):
            raise ChatProviderError(
                "Provider returned an unsupported auxiliary response."
            )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ChatProviderError(
                "Provider returned an unsupported auxiliary response."
            )
        first = choices[0]
        if not isinstance(first, Mapping):
            raise ChatProviderError(
                "Provider returned an unsupported auxiliary response."
            )
        message = first.get("message")
        if not isinstance(message, Mapping) or not isinstance(
            message.get("content"), str
        ):
            raise ChatProviderError(
                "Provider returned an unsupported auxiliary response."
            )
        return cast(str, message["content"])

    @staticmethod
    def _auxiliary_chat_api_kwargs(
        request: AuxiliaryCompletionRequest,
        resolution: ConsoleProviderResolution,
    ) -> dict[str, Any]:
        """Build the isolated, tool-free kwargs for one auxiliary adapter."""

        payload = cast(list[dict[str, Any]], _thaw_auxiliary_value(request.messages))
        system_parts: list[str] = []
        while payload and payload[0].get("role") == "system":
            content = cast(str, payload.pop(0).get("content"))
            if content:
                system_parts.append(content)
        kwargs: dict[str, Any] = {
            "api_endpoint": resolution.execution_key,
            "api_base_url": _adapter_api_base_url(resolution),
            "system_message": "\n\n".join(system_parts) or None,
            "messages_payload": payload,
            "api_key": resolution.api_key,
            "model": resolution.model,
            "streaming": False,
            "temp": resolution.temperature,
            "topp": resolution.top_p,
            "maxp": resolution.top_p,
            "topk": resolution.top_k,
            "minp": resolution.min_p,
            "max_tokens": request.max_output_tokens,
            "seed": resolution.seed,
            "presence_penalty": resolution.presence_penalty,
            "frequency_penalty": resolution.frequency_penalty,
            "reasoning_effort": resolution.reasoning_effort,
            "reasoning_summary": resolution.reasoning_summary,
            "verbosity": resolution.verbosity,
            "thinking_effort": resolution.thinking_effort,
            "thinking_budget_tokens": resolution.thinking_budget_tokens,
            "response_format": (
                _thaw_auxiliary_value(request.response_format)
                if request.response_format is not None
                else None
            ),
            "request_timeout": resolution.request_timeout,
            "request_retries": resolution.request_retries,
            "request_retry_delay": resolution.request_retry_delay,
        }
        if resolution.execution_key in {"qwencloud", "deepseek"}:
            kwargs["api_mode"] = resolution.api_mode
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif resolution.execution_key in (
            _CUSTOM_CREDENTIAL_DECISION_PROVIDERS | {"strata", "polystrata"}
        ):
            kwargs["api_key_resolved"] = True
        return {key: value for key, value in kwargs.items() if value is not None}

    async def stream_chat(
        self,
        resolution: ConsoleProviderResolution,
        messages: list[Mapping[str, Any]]
        | PreparedConsoleRequest
        | PreparedProviderRequest,
        tools: Sequence[Mapping[str, Any]] | None = None,
        signals: _ProviderStreamSignals | None = None,
        *,
        reasoning_prefill: PrefillSnapshot | None = None,
        response_prefill: str | None = None,
        route: ConsoleRequestRoute | None = None,
        route_actor_id: str | None = None,
        route_chain_id: str | None = None,
        capture_mode: ConsoleTraceCaptureMode = ConsoleTraceCaptureMode.CAPTURE_OFF,
        ephemeral: bool = False,
        dispatch_purpose: ConsoleProviderCallPurpose = ConsoleProviderCallPurpose.CONVERSATION,
        provisional_trace_attempt: ProvisionalTraceAttempt | None = None,
        before_provider_dispatch: Callable[[], Awaitable[None]] | None = None,
        before_fallback_dispatch: Callable[[], Awaitable[None]] | None = None,
        emission_observer: Callable[[bool], None] | None = None,
        prepared_observer: Callable[[PreparedProviderRequest], None] | None = None,
    ) -> AsyncIterator[ProviderStreamItem]:
        """Dispatch streaming for a resolved Console provider.

        Args:
            resolution: Provider resolution produced by ``resolve_for_send``.
            messages: Raw OpenAI-compatible messages, a semantic request, or
                the already serialized provider request. Raw/semantic inputs
                are prepared exactly once before accounting and dispatch.
            tools: Optional OpenAI-shape tool definitions. When omitted,
                behavior is byte-identical to a plain Console send. When
                provided, yields str chunks as before; if the provider
                returned native tool-calls, the final item is a
                ``ProviderToolCalls`` instead of a str.
            signals: Optional out-of-band stream provenance signals.
            before_provider_dispatch: Optional callback for the initial call.
            before_fallback_dispatch: Optional callback to recheck ownership
                before a non-streaming fallback enters its adapter.

        Yields:
            Assistant-visible content chunks, and -- only when ``tools`` was
            passed and the provider returned native tool-calls -- a final
            ``ProviderToolCalls``.
        """

        from .reasoning_prefill import PrefillUnsupportedError

        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalTraceAttempt,
        )

        emission_observer_failed = False

        def observe_emission(synthetic: bool) -> None:
            nonlocal emission_observer_failed
            if emission_observer is None or emission_observer_failed:
                return
            try:
                emission_observer(synthetic)
            except BaseException:  # noqa: BLE001 - observational callback is isolated
                emission_observer_failed = True
                logger.warning("provider stream emission observer failed")
        require_durable_capture_admission(
            capture_mode=capture_mode,
            ephemeral=ephemeral,
        )
        refuse_a_refused_endpoint(resolution)
        if type(dispatch_purpose) is not ConsoleProviderCallPurpose:
            raise TraceProvenanceAlignmentError("provider purpose is invalid")
        if provisional_trace_attempt is not None and (
            type(provisional_trace_attempt) is not ProvisionalTraceAttempt
            or dispatch_purpose is not ConsoleProviderCallPurpose.VOICE_PROVISIONAL
            or capture_mode is not ConsoleTraceCaptureMode.CAPTURE_ON
            or route is not ConsoleRequestRoute.FRESH
        ):
            raise TraceProvenanceAlignmentError("provisional trace admission failed")
        # Each physical call owns a signal view; a local fallback gets a
        # second view. Turns may share the SAME aggregate signals object,
        # so the in-flight usage payload is closed out here, at the only
        # seam that knows where a call ends -- never in the consumer, which
        # cannot see the boundary at all.
        automatic = current_automatic_work()
        if automatic is not None:
            resolution = replace(
                resolution,
                max_tokens=automatic.output_cap(resolution.max_tokens),
                request_retries=0,
            )
            if signals is None:
                signals = ConsoleProviderStreamSignals()
        call_signals = (
            signals
            if isinstance(signals, ConsoleProviderCallSignals)
            else signals.new_usage_call()
            if signals is not None
            else ConsoleProviderStreamSignals().new_usage_call()
            if capture_mode is ConsoleTraceCaptureMode.CAPTURE_ON
            else None
        )
        # Tracks whether the generator drained a provider call normally, vs.
        # being torn down early (consumer Stop/cancel -> GeneratorExit /
        # CancelledError thrown into a suspended `yield`). Read only in the
        # `finally` below to pick the exchange's terminal status -- an
        # in-flight worker error already closed its own exchange as "error"
        # before enqueueing (token-pop move semantics make the second close
        # here a no-op), so this flag only decides "complete" vs "stopped".
        completed = False
        provider_failed = False
        answer_noted = False
        probe_noted = False  # TASK-34100.28 r1: a setup probe's first answer
        trace_call_boundary: object | None = None
        response_accumulator = _TraceResponseAccumulator()

        def observe_response(
            item: ProviderStreamItem, *, synthetic: bool = False
        ) -> None:
            nonlocal answer_noted, probe_noted
            if not answer_noted:  # every adapter path, llama.cpp direct included
                answer_noted = True
                self._note_provider_outcome(call_signals, None)
            if not probe_noted:
                probe = _copy_source_sys.modules.get(_SETUP_PROBE_SCOPE)
                probe_noted = probe is None or probe.observe_answer(item, synthetic)
            aggregate = getattr(call_signals, "_aggregate", call_signals)
            provisional_observer = getattr(aggregate, "observe_trace_response", None)
            first = (
                provisional_observer(response_accumulator, item, synthetic=synthetic)
                if dispatch_purpose is ConsoleProviderCallPurpose.VOICE_PROVISIONAL
                and callable(provisional_observer)
                else response_accumulator.observe(item, synthetic=synthetic)
            )
            if first:
                _mark_trace_response_started(trace_call_boundary)

        try:
            if not resolution.ready or not resolution.model:
                return
            prepared = (
                messages
                if isinstance(messages, PreparedProviderRequest)
                else self.prepare_chat_request(
                    resolution,
                    messages,
                    tools=tools,
                    reasoning_prefill=reasoning_prefill,
                    response_prefill=response_prefill,
                    route=route,
                    route_actor_id=route_actor_id,
                    route_chain_id=route_chain_id,
                    capture_mode=capture_mode,
                )
            )
            if (
                reasoning_prefill is not None
                and prepared.reasoning_prefill != reasoning_prefill
            ):
                raise PrefillUnsupportedError(
                    "Native prefill does not match the prepared request."
                )
            native_output = _NativePrefillCallOutput(prepared, resolution)
            local_protected_owner = (
                prepared
                if (
                    prepared.reasoning_prefill is not None
                    or any(
                        group.checkpoint.schema_version == 4
                        for group in prepared.continuation_groups
                    )
                )
                else None
            )
            if native_output.enabled:
                resolution = replace(resolution, local_structured_thinking=True)
            if prepared.reasoning_prefill is not None:
                self._chat_api_kwargs_from_prepared(resolution, prepared)
            if automatic is not None:
                prepared = _cap_automatic_prepared(prepared, resolution.max_tokens)
            if probe := _copy_source_sys.modules.get(_SETUP_PROBE_SCOPE):  # TASK-34100.28 AC#5
                before_provider_dispatch = probe.observe_dispatch(resolution, prepared, before_provider_dispatch, signals)
            if isinstance(messages, PreparedProviderRequest) and tools is not None:
                if thaw_json(messages.tools) != thaw_json(tuple(tools)):
                    raise ValueError(
                        "tools do not match the frozen PreparedProviderRequest"
                    )
            _validate_request_trace_binding(
                prepared,
                route=route,
                route_actor_id=route_actor_id,
                route_chain_id=route_chain_id,
                capture_mode=capture_mode,
            )
            if (
                provisional_trace_attempt is not None
                and prepared.semantic.capture_durability != "durable"
            ):
                # Capture On requires a proven durable owner for the call.
                # Refuse before reservation, legacy capture, checkpointing,
                # or adapter entry; the preparation/UI owns Save & Send or
                # the explicit one-shot Capture Off alternative.
                raise TraceCallPersistenceError()
            if prepared.provider and prepared.provider != resolution.provider:
                raise ValueError("Prepared request provider does not match resolution.")
            if prepared.model and prepared.model != resolution.model:
                raise ValueError("Prepared request model does not match resolution.")
            if prepared.known_overflow:
                ceiling = prepared.capacity.effective_input_ceiling_tokens
                raise ChatBadRequestError(
                    "Mandatory Console request material exceeds the effective "
                    f"input ceiling ({prepared.accounting.total_input_tokens} > "
                    f"{ceiling}). Compaction cannot remove this material.",
                    provider=resolution.provider,
                )
            resolution = replace(
                resolution,
                reasoning_replay=effective_replay_policy(
                    resolution.reasoning_replay, prepared.semantic.thinking_policy
                ),
            )
            effective_resolution = replace(
                resolution,
                max_tokens=(
                    prepared.capacity.effective_response_tokens
                    if resolution.max_tokens is not None
                    else None
                ),
            )
            if prepared_observer is not None:
                try:
                    prepared_observer(prepared)
                except Exception:  # noqa: BLE001 - observation must not affect dispatch
                    pass
            capture_off_admission: _ProviderAdapterAdmission | None = None
            resuming_stream_fallback = False
            if capture_mode is ConsoleTraceCaptureMode.CAPTURE_ON:
                scope = self._trace_preparation_scope(call_signals)
                pending = scope.boundary if scope is not None else None
                if (
                    pending is not None
                    and not scope.claimed
                    and provisional_trace_attempt is None
                    and route in {ConsoleRequestRoute.FRESH, ConsoleRequestRoute.AGENT_FIRST}
                    and resolution.execution_key
                    and not (
                        resolution.provider in {"llama_cpp", "local_llamacpp"}
                        and not prepared.tools
                    )
                    and getattr(getattr(pending, "admission", None), "route_identity", None)
                    in {ConsoleRequestRoute.LLAMA_FALLBACK.value, ConsoleRequestRoute.TOOL_LOOP.value}
                ):
                    # The original AGENT_FIRST request binding was validated
                    # above. Resume only its reserved nonstreaming leg; the
                    # factory still verifies the exact owner, request, incoming
                    # resolution and route before granting adapter authority.
                    effective_resolution = replace(effective_resolution, streaming=False)
                    route = ConsoleRequestRoute.LLAMA_FALLBACK
                    resuming_stream_fallback = True
                if provisional_trace_attempt is not None:
                    trace_call_boundary = self._begin_provisional_voice_trace_call(
                        provisional_trace_attempt
                    )
                    if trace_call_boundary._policy != prepared.semantic.provenance.capture_policy:
                        self.abandon_provisional_voice_trace(provisional_trace_attempt)
                        raise TraceProvenanceAlignmentError("provisional policy mismatch")
                    trace_call_boundary.reserve()
                else:
                    trace_call_boundary = self._reserve_trace_call(
                        prepared, effective_resolution, route, signals=call_signals,
                    )
                    _bind_legacy_capture_to_trace_call(call_signals, trace_call_boundary)
            else:
                capture_off_admission = self._capture_off_admission(route)

            # The stream-to-complete retry's two trace steps, shared by the
            # llama.cpp path and every self-hosted server's retry (TASK-37421):
            # the refused/empty streamed call settles as an error, then the
            # retry reserves its own call on the LLAMA_FALLBACK route.
            async def settle_failed_stream_call(_stream_failed: bool = True) -> None:
                nonlocal trace_call_boundary
                initial_boundary = trace_call_boundary
                trace_call_boundary = None
                await _settle_trace_response(
                    initial_boundary,
                    (),
                    outcome=TraceCallState.ERROR,
                    usage=call_signals.usage_snapshot() if call_signals is not None else None,
                    signals=call_signals,
                )

            def reserve_stream_fallback_call() -> (
                tuple[object, ProviderRequestProvenance] | None
            ):
                nonlocal trace_call_boundary
                if capture_mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
                    return None
                fallback_resolution = replace(effective_resolution, streaming=False)
                fallback_provenance = self._provenance_for_route(
                    prepared.provenance,
                    ConsoleRequestRoute.LLAMA_FALLBACK,
                )
                if provisional_trace_attempt is None:
                    fallback_boundary = self._reserve_trace_call(
                        prepared,
                        fallback_resolution,
                        ConsoleRequestRoute.LLAMA_FALLBACK,
                        signals=call_signals,
                    )
                else:
                    fallback_boundary = self._begin_provisional_voice_trace_call(
                        provisional_trace_attempt
                    )
                    fallback_boundary.reserve()
                trace_call_boundary = fallback_boundary
                return fallback_boundary, fallback_provenance

            if (
                resolution.provider in {"llama_cpp", "local_llamacpp"}
                and (not prepared.tools or local_protected_owner is not None)
            ):
                wire_messages = [thaw_json(item) for item in prepared.messages]

                def capture_wire_payload(
                    raw_wire: Mapping[str, Any], detail: CaptureDetail
                ) -> tuple[Any, tuple[str, ...]]:
                    """Returns the sanitized wire capture plus the Safe
                    history-elision inventory (task-23026) — the same
                    O(n²)-copy bound the generic path gets from
                    ``build_request_capture``, applied to this branch's
                    literal ``messages`` list."""
                    captured = deepcopy(raw_wire)
                    if detail is not CaptureDetail.SAFE:
                        sanitized, omitted = sanitize_capture_value_with_omission(
                            captured,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                        )
                        return sanitized, (("wire_payload",) if omitted else ())
                    captured_messages = captured.get("messages")
                    if not isinstance(captured_messages, list):
                        sanitized, omitted = sanitize_capture_value_with_omission(
                            captured,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                        )
                        return sanitized, (("wire_payload",) if omitted else ())
                    semantic_messages = [
                        thaw_json(item)
                        for item in prepared.semantic.flattened_messages()
                    ]
                    if prepared.wire_style == "single_preamble":
                        system_parts: list[str] = []
                        for row in semantic_messages:
                            if row.get("role") != "system":
                                break
                            content = str(row.get("content") or "").strip()
                            if row.get(EPHEMERAL_ORIGIN_KEY) == "project_instructions":
                                content = (
                                    "[project instruction body omitted by "
                                    f"capture policy -- {len(content)} chars]"
                                )
                            if content:
                                system_parts.append(content)
                        if captured_messages and system_parts:
                            captured_messages[0]["content"] = "\n\n".join(system_parts)
                    else:
                        for index, source in enumerate(semantic_messages):
                            if (
                                index < len(captured_messages)
                                and source.get(EPHEMERAL_ORIGIN_KEY)
                                == "project_instructions"
                            ):
                                content = str(source.get("content") or "")
                                captured_messages[index]["content"] = (
                                    "[project instruction body omitted by "
                                    f"capture policy -- {len(content)} chars]"
                                )
                    sanitized, credential_omitted = (
                        sanitize_capture_value_with_omission(
                            captured,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                        )
                    )
                    if credential_omitted:
                        return sanitized, ("wire_payload",)
                    if isinstance(sanitized, dict):
                        compacted_rows, elided_paths = compact_safe_history_rows(
                            sanitized.get("messages"),
                            detail,
                            path="wire_payload.messages",
                        )
                        if elided_paths:
                            sanitized["messages"] = compacted_rows
                        return sanitized, elided_paths
                    return sanitized, ()

                verified_wire: dict[str, Any] | None = None
                verified_bundle: ProviderRequestShadowBundle | None = None
                if capture_mode is ConsoleTraceCaptureMode.CAPTURE_ON:
                    verified_wire = build_llamacpp_chat_payload(
                        native_prefill_request=(local_protected_owner),
                        reasoning_replay=resolution.reasoning_replay,
                        model=resolution.model,
                        messages=wire_messages,
                        stream=resolution.streaming,
                        temperature=resolution.temperature,
                        top_p=resolution.top_p,
                        min_p=resolution.min_p,
                        top_k=resolution.top_k,
                        max_tokens=effective_resolution.max_tokens,
                        seed=resolution.seed,
                        presence_penalty=resolution.presence_penalty,
                        frequency_penalty=resolution.frequency_penalty,
                        reasoning_effort=resolution.reasoning_effort,
                        thinking_budget_tokens=resolution.thinking_budget_tokens,
                    )
                    trace_kwargs = self._trace_surface_kwargs(
                        trace_call_boundary,
                        self._chat_api_kwargs_from_prepared(
                            effective_resolution, prepared
                        ),
                    )
                    verified_bundle = self._verify_trace_shadow(
                        effective_resolution,
                        prepared,
                        trace_kwargs,
                        capture_mode=capture_mode,
                        literal_payload=verified_wire,
                        endpoint_identity=(
                            f"{normalize_llamacpp_base_url(resolution.base_url).rstrip('/')}"
                            "/v1/chat/completions"
                        ),
                        trace_call_boundary=trace_call_boundary,
                    )

                async def commit_llama_dispatch() -> _ProviderAdapterAdmission:
                    admission = self._trace_dispatch_admission(
                        trace_call_boundary,
                        verified_bundle,
                        prepared.provenance,
                        route=route,
                        capture_off_admission=capture_off_admission,
                    )
                    if before_provider_dispatch is not None:
                        try:
                            await before_provider_dispatch()
                        except BaseException:
                            self._commit_trace_dispatch_unknown(trace_call_boundary)
                            raise
                    return admission

                # This branch builds its own HTTP body -- the one place
                # capture IS the literal wire payload (spec Non-goals).
                # `api_key` never enters `build_llamacpp_chat_payload`'s
                # signature, so it structurally cannot leak into the
                # captured request even though it rides `stream_llamacpp_
                # chat`/`complete_llamacpp_chat`'s kwargs as auth headers.
                if call_signals is not None and call_signals.exchange_capture_enabled:
                    try:
                        budget = CaptureBudget()
                        wire = verified_wire or build_llamacpp_chat_payload(
                            native_prefill_request=(local_protected_owner),
                            reasoning_replay=resolution.reasoning_replay,
                            model=resolution.model,
                            messages=wire_messages,
                            stream=resolution.streaming,
                            temperature=resolution.temperature,
                            top_p=resolution.top_p,
                            min_p=resolution.min_p,
                            top_k=resolution.top_k,
                            max_tokens=effective_resolution.max_tokens,
                            seed=resolution.seed,
                            presence_penalty=resolution.presence_penalty,
                            frequency_penalty=resolution.frequency_penalty,
                            reasoning_effort=resolution.reasoning_effort,
                            thinking_budget_tokens=resolution.thinking_budget_tokens,
                        )
                        capture_request, omitted = build_request_capture(
                            {"model": resolution.model},
                            capture_detail=call_signals.capture_detail,
                            budget=budget,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                        )
                        sanitized_wire, wire_elided = capture_wire_payload(
                            wire, call_signals.capture_detail
                        )
                        capture_request["wire_payload"] = (
                            sanitized_wire
                            if budget.retain(sanitized_wire)
                            else {"truncated": True}
                        )
                        omitted = tuple(sorted(set(omitted).union(wire_elided)))
                        call_signals.begin_exchange(
                            provider=str(resolution.provider or ""),
                            model=str(resolution.model or ""),
                            endpoint=normalize_llamacpp_base_url(resolution.base_url),
                            request=capture_request,
                            omitted_keys=omitted,
                            capture_budget=budget,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                            request_credentials_filtered=True,
                        )
                    except Exception as exc:
                        logger.warning(
                            "exchange_capture_begin_failed: {}", type(exc).__name__
                        )
                if not resolution.streaming:
                    # M1: an HTTP failure here must close the exchange as
                    # "error" -- left to the outer `finally` below, it would
                    # see `completed` still False and close as "stopped"
                    # (a real send failure misreported as a user-initiated
                    # stop), unlike the generic path's own explicit
                    # close_exchange(status="error") before it re-raises.
                    try:
                        completion_result = await self.complete_llamacpp_chat(
                            native_prefill_request=(local_protected_owner),
                            local_structured_thinking=resolution.local_structured_thinking,
                            reasoning_replay=resolution.reasoning_replay,
                            base_url=resolution.base_url,
                            model=resolution.model,
                            messages=wire_messages,
                            temperature=resolution.temperature,
                            top_p=resolution.top_p,
                            min_p=resolution.min_p,
                            top_k=resolution.top_k,
                            max_tokens=effective_resolution.max_tokens,
                            seed=resolution.seed,
                            presence_penalty=resolution.presence_penalty,
                            frequency_penalty=resolution.frequency_penalty,
                            reasoning_effort=resolution.reasoning_effort,
                            thinking_budget_tokens=resolution.thinking_budget_tokens,
                            api_key=resolution.api_key,
                            provider=resolution.execution_key or resolution.provider,
                            protocol=_thinking_protocol(resolution),
                            thinking_stream_disposition=(
                                resolution.thinking_stream_disposition
                            ),
                            include_thinking_events=True,
                            _automatic_prepared=prepared
                            if automatic is not None
                            else None,
                            _automatic_signals=call_signals
                            if automatic is not None
                            or local_protected_owner is not None
                            else None,
                            before_adapter=commit_llama_dispatch,
                            _trace_signals=call_signals,
                        )
                    except Exception:
                        if call_signals is not None:
                            call_signals.close_exchange(status="error")
                        raise
                    completion_items, completion_capture_failed = (
                        _unpack_local_completion_result(completion_result)
                    )
                    for item in completion_items:
                        item = native_output.feed(item)
                        if item is None:
                            continue
                        if call_signals is not None and isinstance(item, str):
                            call_signals.record_exchange_content(item)
                        observe_response(item)
                        yield item
                    if completion_capture_failed:
                        if call_signals is not None:
                            call_signals.close_exchange(status="error")
                        raise ProviderThinkingCaptureError(
                            "Provider thinking capture failed."
                        )
                    final_native = native_output.finish()
                    if final_native is not None:
                        yield final_native
                    completed = True
                    return

                def _capture_llamacpp_fallback(
                    wire_payload: dict[str, Any], text: str, capture_failed: bool
                ) -> None:
                    """Record the llama.cpp completion retry in its own call scope.

                    The second HTTP request needs a fresh view of the aggregate
                    signals. An already scoped call has no second row (TASK-19324).
                    """
                    fallback_provenance = request_route_provenance(
                        ConsoleRequestRoute.LLAMA_FALLBACK
                    )
                    logger.bind(
                        route=fallback_provenance.route.value,
                        predicate=fallback_provenance.predicate,
                    ).debug("console_llama_fallback_request")
                    if signals is None or isinstance(
                        signals, ConsoleProviderCallSignals
                    ):
                        return
                    retry_signals = signals.new_usage_call()
                    _bind_legacy_capture_to_trace_call(
                        retry_signals,
                        trace_call_boundary,
                    )
                    budget = CaptureBudget()
                    capture_request, omitted = build_request_capture(
                        {"model": resolution.model},
                        capture_detail=retry_signals.capture_detail,
                        budget=budget,
                        known_credentials=(resolution.api_key,)
                        if resolution.api_key
                        else (),
                    )
                    sanitized_wire, wire_elided = capture_wire_payload(
                        wire_payload, retry_signals.capture_detail
                    )
                    capture_request["wire_payload"] = (
                        sanitized_wire
                        if budget.retain(sanitized_wire)
                        else {"truncated": True}
                    )
                    omitted = tuple(sorted(set(omitted).union(wire_elided)))
                    capture_request["retry_of"] = (
                        "llama.cpp stream produced no content; retried non-streaming"
                    )
                    retry_signals.begin_exchange(
                        provider=str(resolution.provider or ""),
                        model=str(resolution.model or ""),
                        endpoint=normalize_llamacpp_base_url(resolution.base_url),
                        request=capture_request,
                        omitted_keys=omitted,
                        capture_budget=budget,
                        known_credentials=(resolution.api_key,)
                        if resolution.api_key
                        else (),
                        request_credentials_filtered=True,
                    )
                    if text:
                        retry_signals.record_exchange_content(text)
                    retry_signals.close_exchange(
                        status="error" if capture_failed else "complete"
                    )
                    # Qodo #4: `new_usage_call()` registers this call in the
                    # aggregate's `_active_usage_payloads`; without the
                    # matching close it stays there forever. Harmless while
                    # the retry records no usage, but the moment one is added
                    # the stuck entry is billed by `usage_payloads()`'s
                    # in-flight tail. Closing here keeps the pairing local and
                    # obvious instead of load-bearing on a future reader.
                    retry_signals.close_usage_call()

                async def _authorize_llamacpp_fallback(
                    endpoint: str,
                    wire_payload: Mapping[str, Any],
                ) -> _ProviderAdapterAdmission:
                    if before_fallback_dispatch is not None:
                        await before_fallback_dispatch()
                    reserved = reserve_stream_fallback_call()
                    if reserved is None:
                        return self._capture_off_admission(
                            ConsoleRequestRoute.LLAMA_FALLBACK
                        )
                    fallback_boundary, fallback_provenance = reserved
                    fallback_resolution = replace(
                        effective_resolution,
                        streaming=False,
                    )
                    fallback_kwargs = self._trace_surface_kwargs(
                        fallback_boundary,
                        self._chat_api_kwargs_from_prepared(
                            fallback_resolution, prepared
                        ),
                    )
                    fallback_bundle = self._verify_trace_shadow(
                        fallback_resolution,
                        prepared,
                        fallback_kwargs,
                        capture_mode=capture_mode,
                        literal_payload=wire_payload,
                        endpoint_identity=endpoint,
                        route=ConsoleRequestRoute.LLAMA_FALLBACK,
                        extra_overlays=(_STREAM_FALLBACK_OVERLAY,),
                        trace_call_boundary=fallback_boundary,
                        provenance_override=fallback_provenance,
                    )
                    return self._trace_dispatch_admission(
                        fallback_boundary,
                        fallback_bundle,
                        fallback_provenance,
                        route=ConsoleRequestRoute.LLAMA_FALLBACK,
                    )

                try:
                    async for chunk in self.stream_llamacpp_chat(
                        native_prefill_request=(local_protected_owner),
                        local_structured_thinking=resolution.local_structured_thinking,
                        reasoning_replay=resolution.reasoning_replay,
                        base_url=resolution.base_url,
                        model=resolution.model,
                        messages=wire_messages,
                        temperature=resolution.temperature,
                        top_p=resolution.top_p,
                        min_p=resolution.min_p,
                        top_k=resolution.top_k,
                        max_tokens=effective_resolution.max_tokens,
                        seed=resolution.seed,
                        presence_penalty=resolution.presence_penalty,
                        frequency_penalty=resolution.frequency_penalty,
                        reasoning_effort=resolution.reasoning_effort,
                        thinking_budget_tokens=resolution.thinking_budget_tokens,
                        api_key=resolution.api_key,
                        _automatic_prepared=prepared if automatic is not None else None,
                        _automatic_signals=call_signals
                        if automatic is not None or local_protected_owner is not None
                        else None,
                        provider=resolution.execution_key or resolution.provider,
                        protocol=_thinking_protocol(resolution),
                        thinking_stream_disposition=(
                            resolution.thinking_stream_disposition
                        ),
                        on_fallback_retry_started=(
                            signals.mark_model_retry
                            if isinstance(signals, ConsoleProviderStreamSignals)
                            else None
                        ),
                        on_fallback_transition=settle_failed_stream_call,
                        on_fallback_request=None,
                        before_fallback_adapter=_authorize_llamacpp_fallback,
                        on_fallback_retry=_capture_llamacpp_fallback,
                        on_synthetic_output=(
                            call_signals.mark_synthetic_fallback
                            if call_signals is not None
                            else None
                        ),
                        before_adapter=commit_llama_dispatch,
                        _trace_signals=call_signals,
                    ):
                        chunk = native_output.feed(chunk)
                        if chunk is None:
                            continue
                        synthetic = (
                            call_signals.take_synthetic_pending()
                            if call_signals is not None
                            else False
                        )
                        if call_signals is not None and isinstance(chunk, str):
                            call_signals.record_exchange_content(
                                chunk, synthetic=synthetic
                            )
                        observe_response(
                            chunk,
                            synthetic=synthetic,
                        )
                        observe_emission(synthetic)
                        yield chunk
                except Exception:
                    # Only real provider/HTTP failures land here -- a
                    # consumer abort throws GeneratorExit/CancelledError
                    # (BaseException, not Exception) into this suspended
                    # `yield`, so it still falls through to the outer
                    # `finally`'s "stopped" close, unchanged.
                    if call_signals is not None:
                        call_signals.close_exchange(status="error")
                    raise
                final_native = native_output.finish()
                if final_native is not None:
                    yield final_native
                completed = True
                return
            if resolution.execution_key:
                from tldw_chatbook.Chat.refused_stream import retries_refused_stream

                with _automatic_generation(prepared, call_signals):
                    stream_refused = False
                    try:
                        async for emission in self._stream_generic_chat(
                            effective_resolution,
                            prepared,
                            signals=call_signals,
                            capture_mode=capture_mode,
                            trace_call_boundary=trace_call_boundary,
                            capture_off_admission=capture_off_admission,
                            route=route,
                            before_provider_dispatch=before_provider_dispatch,
                            dispatch_purpose=dispatch_purpose,
                            stream_fallback=retries_refused_stream(effective_resolution),
                            fallback_retry=resuming_stream_fallback,
                        ):
                            item = native_output.feed(emission.item)
                            if item is None:
                                continue
                            observe_response(item, synthetic=emission.synthetic)
                            observe_emission(emission.synthetic)
                            yield item
                    except _StreamFallbackRequired:
                        # Keep retry failures separate from the stream-refusal signal.
                        stream_refused = True
                if stream_refused:
                    # Each physical request owns its admission, usage, trace and exchange.
                    if call_signals is not None:
                        call_signals._aggregate.mark_model_retry()
                        call_signals.close_exchange(status="error")
                    await settle_failed_stream_call()
                    reserved = reserve_stream_fallback_call()
                    fallback_boundary = reserved[0] if reserved else None
                    if call_signals is not None:
                        call_signals = call_signals.begin_retry_usage_call()
                    _bind_legacy_capture_to_trace_call(call_signals, fallback_boundary)
                    with _automatic_generation(prepared, call_signals):
                        async for emission in self._stream_generic_chat(
                            replace(effective_resolution, streaming=False),
                            prepared,
                            signals=call_signals,
                            capture_mode=capture_mode,
                            trace_call_boundary=fallback_boundary,
                            capture_off_admission=None
                            if reserved
                            else self._capture_off_admission(ConsoleRequestRoute.LLAMA_FALLBACK),
                            route=ConsoleRequestRoute.LLAMA_FALLBACK,
                            before_provider_dispatch=before_fallback_dispatch,
                            dispatch_purpose=dispatch_purpose,
                            fallback_retry=True,
                        ):
                            item = native_output.feed(emission.item)
                            if item is None:
                                continue
                            observe_response(item, synthetic=emission.synthetic)
                            observe_emission(emission.synthetic)
                            yield item
                final_native = native_output.finish()
                if final_native is not None:
                    yield final_native

                completed = True
                return
        except Exception as exc:
            provider_failed = True
            # TASK-34100.2 AC#2: a 401 or 404 takes this key or model out of
            # Ready on every surface until something changes (never a 403).
            # TASK-34100.28 AC#7: a setup probe's 400 naming a probe-only
            # parameter says nothing about the setup, so it records nothing.
            probe = _copy_source_sys.modules.get(_SETUP_PROBE_SCOPE)
            if probe is None or not probe.observe_probe_failure(resolution, exc):
                _record_send_failure(resolution, exc)
            await _settle_trace_response(
                trace_call_boundary,
                response_accumulator.items,
                outcome=TraceCallState.ERROR,
                usage=(
                    call_signals.usage_snapshot()
                    if isinstance(call_signals, ConsoleProviderCallSignals)
                    else None
                ),
                response_omission=response_accumulator.omission_reason,
                signals=call_signals,
            )
            raise
        finally:
            if completed:
                CONSOLE_SEND_OUTCOMES.record_success(
                    resolution.provider, resolution.model, resolution.api_key
                )
            if not provider_failed:
                await _settle_trace_response(
                    trace_call_boundary,
                    response_accumulator.items,
                    outcome=(
                        TraceCallState.ERROR
                        if completed and not response_accumulator.semantic_observed
                        else TraceCallState.COMPLETE
                        if completed
                        else TraceCallState.STOPPED
                    ),
                    usage=(
                        call_signals.usage_snapshot()
                        if isinstance(call_signals, ConsoleProviderCallSignals)
                        else None
                    ),
                    response_omission=response_accumulator.omission_reason,
                    signals=call_signals,
                )
            if call_signals is not None:
                call_signals.close_exchange(
                    status="complete" if completed else "stopped"
                )
                call_signals.close_usage_call()
                release = getattr(call_signals._aggregate, "release_trace_observation", None)
                if callable(release):
                    release()

    async def _stream_generic_chat(
        self,
        resolution: ConsoleProviderResolution,
        request: PreparedProviderRequest,
        signals: ConsoleProviderCallSignals | None = None,
        capture_mode: ConsoleTraceCaptureMode = ConsoleTraceCaptureMode.CAPTURE_OFF,
        trace_call_boundary: object | None = None,
        capture_off_admission: _ProviderAdapterAdmission | None = None,
        route: ConsoleRequestRoute | None = None,
        before_provider_dispatch: Callable[[], Awaitable[None]] | None = None,
        dispatch_purpose: ConsoleProviderCallPurpose = ConsoleProviderCallPurpose.CONVERSATION,
        stream_fallback: bool = False,
        fallback_retry: bool = False,
    ) -> AsyncIterator[_ProviderStreamEmission]:
        """Bridge synchronous chat_api_call responses into async Console chunks.

        ``stream_fallback`` (TASK-37421): the caller retries a refused or empty
        stream without streaming, so one that delivers nothing ends in
        ``_StreamFallbackRequired`` instead of failure or synthetic copy.
        ``fallback_retry``: this call IS that retry, traced on the
        stream-to-complete route the llama.cpp fallback uses.
        """
        from .console_preparation_reads import current_planning_preparation

        planning = current_planning_preparation()
        if planning is not None:
            planning._admit_planning_primary(planning.planning_service)
            if planning._planning_gateway is not self:
                raise PermissionError("original planning gateway required")
        loop = asyncio.get_running_loop()
        stop_event = threading.Event()
        adapter_entry_gate = _ProviderAdapterEntryGate()
        voice_bounded = dispatch_purpose is ConsoleProviderCallPurpose.VOICE_PROVISIONAL
        # Include callbacks waiting to enter the event loop in the delivery bound.
        # Voice releases one item only after its downstream sink resumes.
        delivery_limit = 1 if voice_bounded else 16
        queue: asyncio.Queue[_QueueItem] = asyncio.Queue(maxsize=delivery_limit)
        delivery_condition = threading.Condition()
        delivery_pending = 0
        response_lock = threading.Lock()
        retained_response: Any = None
        close_requested = False
        response_close_attempted = False
        response_close_task: asyncio.Task[None] | None = None

        def call_response_close(close: Callable[[], Any]) -> None:
            if planning is not None:
                from tldw_chatbook.Agents.activation import worker_guard
                from tldw_chatbook.Agents.goal_storage_lifetime import (
                    owned_goal_storage,
                )

                @worker_guard(planning.phase._ledger)
                def close_owned():
                    with (
                        owned_goal_storage(planning.service),
                        planning.activate_source(),
                    ):
                        close()

                try:
                    with planning._planning_storage_return():
                        close_owned()
                except BaseException:
                    planning._planning_provider_failure = True
                    raise
            else:
                with contextlib.suppress(Exception):
                    close()

        def claim_response_close() -> Callable[[], Any] | None:
            nonlocal close_requested, response_close_attempted
            with response_lock:
                close_requested = True
                if response_close_attempted or retained_response is None:
                    return None
                response_close_attempted = True
                close = getattr(retained_response, "close", None)
            return close if callable(close) else None

        def retain_response(response: Any) -> bool:
            nonlocal retained_response, response_close_attempted
            close = None
            with response_lock:
                retained_response = response
                iteration_permitted = not close_requested
                if close_requested and not response_close_attempted:
                    response_close_attempted = True
                    close = getattr(retained_response, "close", None)
            if callable(close):
                call_response_close(close)
            return iteration_permitted

        def close_response_from_worker() -> None:
            close = claim_response_close()
            if close is not None:
                call_response_close(close)

        def close_response_off_loop() -> asyncio.Task[None] | None:
            nonlocal response_close_task
            stop_event.set()
            with delivery_condition:
                delivery_condition.notify_all()
            if response_close_task is not None:
                return response_close_task
            close = claim_response_close()
            if close is None:
                return None
            response_close_task = asyncio.create_task(
                asyncio.to_thread(call_response_close, close)
            )
            if signals is not None:
                signals.register_provider_work(
                    response_close_task,
                    close_response_off_loop,
                )
            return response_close_task

        def await_delivery() -> bool:
            with delivery_condition:
                delivery_condition.wait_for(
                    lambda: delivery_pending < delivery_limit or stop_event.is_set()
                )
                return not stop_event.is_set()

        def acknowledge_delivery() -> None:
            nonlocal delivery_pending
            with delivery_condition:
                delivery_pending -= 1
                delivery_condition.notify()

        delivered = False

        def enqueue(item: _QueueItem) -> None:
            nonlocal delivery_pending, delivered
            delivered = delivered or item.kind in {"content", "thinking", "tool_calls"}
            if not await_delivery():
                return
            with delivery_condition:
                delivery_pending += 1
            if stop_event.is_set():
                return
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(queue.put_nowait, item)

        def enqueue_visible(text: str, *, synthetic: bool = False) -> None:
            if voice_bounded:
                for block in iter_voice_visible_blocks(text):
                    if stop_event.is_set():
                        return
                    enqueue(_QueueItem.content(block, synthetic=synthetic))
            else:
                enqueue(_QueueItem.content(text, synthetic=synthetic))

        structured_seen = False

        def capture_structured(item: Mapping[str, Any]) -> bool:
            nonlocal structured_seen
            if not (
                resolution.local_structured_thinking
                or resolution.thinking_stream_disposition == "displayable"
            ):
                return False
            event = _structured_local_thinking(
                item,
                provider=resolution.execution_key or resolution.provider,
                model=resolution.model or "",
                protocol=_thinking_protocol(resolution),
                native_deepseek=request.reasoning_prefill is not None
                or any(
                    group.checkpoint.provider == "deepseek"
                    and group.checkpoint.state == "active"
                    for group in request.continuation_groups
                ),
            )
            if event is None:
                return False
            structured_seen = True
            enqueue(_QueueItem.thinking(event))
            return True

        def consume_provider() -> None:
            try:
                kwargs = self._chat_api_kwargs_from_prepared(resolution, request)
                native_owner = kwargs.pop("native_prefill_request", None)
                kwargs = self._trace_surface_kwargs(trace_call_boundary, kwargs)
                provenance = request.provenance
                fallback_shadow: dict[str, Any] = {}
                if fallback_retry and capture_mode is ConsoleTraceCaptureMode.CAPTURE_ON:
                    provenance = self._provenance_for_route(
                        request.provenance, ConsoleRequestRoute.LLAMA_FALLBACK,
                        resolution=resolution, has_tools=bool(request.tools),
                    )
                    fallback_shadow = {
                        "route": ConsoleRequestRoute.LLAMA_FALLBACK,
                        "extra_overlays": (_STREAM_FALLBACK_OVERLAY,),
                        "provenance_override": provenance,
                    }
                bundle = self._verify_trace_shadow(
                    resolution,
                    request,
                    kwargs,
                    capture_mode=capture_mode,
                    trace_call_boundary=trace_call_boundary,
                    **fallback_shadow,
                )
                if signals is not None and signals.exchange_capture_enabled:
                    try:
                        budget = CaptureBudget()
                        capture_kwargs = dict(kwargs)
                        endpoint_is_ephemeral = (
                            resolution.endpoint_provenance
                            == ConsoleEndpointProvenance.EPHEMERAL_SESSION
                        )
                        if endpoint_is_ephemeral:
                            capture_kwargs.pop("api_base_url", None)
                        semantic_messages = [
                            thaw_json(item)
                            for item in request.semantic.flattened_messages()
                        ]
                        has_project_instructions = any(
                            row.get(EPHEMERAL_ORIGIN_KEY) == "project_instructions"
                            for row in semantic_messages
                        )
                        if (
                            has_project_instructions
                            and signals.capture_detail is CaptureDetail.SAFE
                        ):
                            capture_kwargs["messages_payload"] = semantic_messages
                        if (
                            has_project_instructions
                            and signals.capture_detail is CaptureDetail.SAFE
                        ):
                            system_parts: list[str] = []
                            for row in semantic_messages:
                                if row.get("role") != "system":
                                    break
                                content = str(row.get("content") or "").strip()
                                if (
                                    row.get(EPHEMERAL_ORIGIN_KEY)
                                    == "project_instructions"
                                ):
                                    content = (
                                        "[project instruction body omitted by "
                                        f"capture policy -- {len(content)} chars]"
                                    )
                                if content:
                                    system_parts.append(content)
                            capture_kwargs["system_message"] = (
                                "\n\n".join(system_parts) or None
                            )
                        capture_request, omitted = build_request_capture(
                            capture_kwargs,
                            capture_detail=signals.capture_detail,
                            budget=budget,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                        )
                        if endpoint_is_ephemeral:
                            omitted = tuple(
                                sorted(set(omitted).union({"api_base_url", "endpoint"}))
                            )
                        if fallback_retry:
                            capture_request["retry_of"] = _STREAM_FALLBACK_RETRY_OF
                        signals.begin_exchange(
                            provider=str(resolution.provider or ""),
                            model=str(resolution.model or ""),
                            endpoint=(
                                None
                                if endpoint_is_ephemeral
                                else getattr(resolution, "base_url", None)
                            ),
                            request=capture_request,
                            omitted_keys=omitted,
                            capture_budget=budget,
                            known_credentials=(resolution.api_key,)
                            if resolution.api_key
                            else (),
                            request_credentials_filtered=True,
                        )
                    except Exception as exc:
                        logger.warning(
                            "exchange_capture_begin_failed: {}", type(exc).__name__
                        )
                admission = self._trace_dispatch_admission(
                    trace_call_boundary,
                    bundle,
                    provenance,
                    route=route,
                    capture_off_admission=capture_off_admission,
                )
                if before_provider_dispatch is not None:

                    async def await_provider_dispatch() -> None:
                        await before_provider_dispatch()

                    dispatch_future = asyncio.run_coroutine_threadsafe(
                        await_provider_dispatch(), loop
                    )
                    try:
                        dispatch_future.result()
                    except BaseException:
                        self._commit_trace_dispatch_unknown(trace_call_boundary)
                        raise
                if stop_event.is_set():
                    # Normalized dispatch is already durable before the
                    # caller-owned checkpoint.  Cancellation after that wait
                    # prevents adapter entry, but the committed boundary can
                    # only be closed as dispatch-unknown without rewriting
                    # history or widening the persisted lifecycle schema.
                    self._commit_trace_dispatch_unknown(trace_call_boundary)
                    return
                try:
                    _check_automatic_dispatch()
                    if native_owner is not None:
                        kwargs["native_prefill_request"] = native_owner
                    response = self._enter_provider_adapter(
                        admission,
                        self._chat_api_call,
                        _console_adapter_entry_gate=adapter_entry_gate,
                        _console_trace_signals=signals,
                        **adapter_wire_kwargs(kwargs),
                    )
                except _ProviderAdapterEntryCancelled:
                    self._commit_trace_dispatch_unknown(trace_call_boundary)
                    return
                provider_response = response
                accumulator = _ToolCallAccumulator() if request.tools else None
                if accumulator is not None:
                    response = _tee_tool_calls(response, accumulator)
                if not retain_response(response) or stop_event.is_set():
                    return
                emitted_content = False
                think_splitter = (
                    StartAnchoredThinkSplitter()
                    if resolution.thinking_stream_disposition == "displayable"
                    else None
                )
                # tools= runs: fallback UI copy must never leak into agent
                # history, so it is suppressed at GENERATION (not filtered
                # by string equality — review minor m4: a real answer that
                # happens to equal the copy text now flows through). A stream
                # the caller retries (TASK-37421) has no copy either: an
                # empty one is retried, not answered with "no content".
                normalization_signals = (
                    signals or ConsoleProviderStreamSignals().new_usage_call()
                )
                normalized_response = self.normalize_provider_response(
                    response,
                    suppress_fallback_copy=accumulator is not None or stream_fallback,
                    signals=normalization_signals,
                )
                while not stop_event.is_set():
                    # Admission precedes provider iteration and scheduling. The
                    # async consumer releases only after resuming from its yield,
                    # including its awaited downstream seven-block IPC sink.
                    if not await_delivery():
                        return
                    try:
                        _check_automatic_dispatch()
                        text = next(normalized_response)
                    except StopIteration:
                        break
                    if structured_seen:
                        think_splitter = None
                    if voice_bounded and len(text.encode("utf-8")) > 262144:
                        raise ChatProviderError("voice_provider_item_too_large")
                    split = think_splitter.feed(text) if think_splitter else None
                    thinking = split.thinking if split is not None else ""
                    visible = split.content if split is not None else text
                    if thinking:
                        enqueue(
                            _QueueItem.thinking(
                                _local_thinking_delta(
                                    thinking,
                                    provider=resolution.execution_key
                                    or resolution.provider,
                                    model=cast(str, resolution.model),
                                    protocol=_thinking_protocol(resolution),
                                )
                            )
                        )
                    if visible:
                        emitted_content = True
                    synthetic = (
                        normalization_signals.take_synthetic_pending()
                        if visible
                        else False
                    )
                    if structured_seen and synthetic:
                        continue
                    if signals is not None and visible:
                        # M3: the fallback UI copy this loop can receive
                        # from `normalize_provider_response` (NO_PROVIDER_
                        # CONTENT_COPY / UNSUPPORTED_PROVIDER_RESPONSE_COPY)
                        # is locally synthesized, never provider output --
                        # take_synthetic_pending() reports whether THIS
                        # specific chunk was one (set by mark_synthetic_
                        # fallback() just before that generator's yield),
                        # so the capture records it as such instead of
                        # presenting UI copy as a model answer.
                        signals.record_exchange_content(visible, synthetic=synthetic)
                    if visible:
                        enqueue_visible(visible, synthetic=synthetic)
                if stop_event.is_set():
                    return
                if think_splitter is not None:
                    terminal = think_splitter.flush()
                    if terminal.thinking:
                        enqueue(
                            _QueueItem.thinking(
                                _local_thinking_delta(
                                    terminal.thinking,
                                    provider=resolution.execution_key
                                    or resolution.provider,
                                    model=cast(str, resolution.model),
                                    protocol=_thinking_protocol(resolution),
                                )
                            )
                        )
                    if terminal.content:
                        emitted_content = True
                        if signals is not None:
                            signals.record_exchange_content(terminal.content)
                        enqueue_visible(terminal.content)
                    if terminal.status == "failed":
                        raise ProviderThinkingCaptureError(
                            "Provider thinking capture failed."
                        )
                proprietary_evidence = _proprietary_thinking_event(
                    provider_response, resolution
                )
                if proprietary_evidence is not None:
                    enqueue(_QueueItem.thinking(proprietary_evidence))
                if accumulator is not None:
                    calls = accumulator.calls()
                    if signals is not None and calls:
                        signals.record_exchange_tool_calls(calls)
                    metadata = _provider_turn_metadata(provider_response)
                    if not calls and not delivered and stream_fallback:
                        # A clean terminal turn (finish reason, usage) with
                        # nothing in it is still an empty stream: the hosted
                        # engine reports one for a named custom endpoint.
                        self._note_provider_outcome(signals, None)
                        enqueue(_QueueItem("stream_fallback"))
                    elif calls or metadata is not None:
                        enqueue(_QueueItem.native_tool_calls(calls, metadata))
                    elif not emitted_content:
                        # PR #648 review Minor 1: the turn produced NEITHER
                        # visible content NOR tool-calls. On the fence path
                        # junk surfaces as diagnostic copy; silently
                        # completing here would make a misbehaving provider's
                        # junk 200-body indistinguishable from a legitimate
                        # empty answer. Surface it as a provider error,
                        # feeding the run's existing honest RUN_ERROR path.
                        no_content_exc = ChatProviderError(
                            "Provider returned no content and no tool calls.",
                            provider=resolution.provider,
                        )
                        self._note_provider_outcome(signals, None)  # it answered
                        if signals is not None:
                            signals.close_exchange(status="error")
                        try:
                            raw_error_copy = self._safe_error_copy(
                                resolution.provider, no_content_exc
                            )
                        except BaseException:  # failure context can contain credentials
                            raw_error_copy = _PROVIDER_REQUEST_FAILED_COPY
                        enqueue(
                            _QueueItem.error(
                                _sanitized_provider_diagnostic(
                                    raw_error_copy,
                                    known_credentials=(resolution.api_key or "",),
                                ),
                                status_code=no_content_exc.status_code,
                            )
                        )
                elif not delivered and stream_fallback:
                    self._note_provider_outcome(signals, None)
                    enqueue(_QueueItem("stream_fallback"))
            except TraceCallPersistenceError as exc:
                enqueue(_QueueItem.trace_persistence_error(exc.boundary))
            except TraceProvenanceAlignmentError:
                if signals is not None:
                    signals.close_exchange(status="error")
                enqueue(_QueueItem.trace_verification_error())
            except BaseException as exc:
                from tldw_chatbook.LLM_Calls.provider_outcomes import PRE_EFFECT_ERRORS

                if isinstance(exc, PRE_EFFECT_ERRORS):
                    enqueue(_QueueItem("error", adapter_error=exc))
                    return
                from tldw_chatbook.Chat.refused_stream import (
                    is_refused_stream,
                    is_unreadable_stream,
                )

                refused_stream = (
                    resolution.streaming and not delivered and is_refused_stream(exc)
                )
                if stream_fallback and (
                    refused_stream or (not delivered and is_unreadable_stream(exc))
                ):
                    self._note_provider_failure(
                        signals, resolution.provider, exc,
                        api_key=resolution.api_key,
                    )
                    if signals is not None:
                        signals.close_exchange(status="error")
                    enqueue(_QueueItem("stream_fallback"))
                    return
                raw_status = getattr(exc, "status_code", None)
                status_code = raw_status if type(raw_status) is int else None
                try:
                    raw_error_copy = _error_copy_for(
                        self._safe_error_copy, resolution, exc
                    )
                except BaseException:  # failure context can contain credentials
                    raw_error_copy = _PROVIDER_REQUEST_FAILED_COPY
                try:
                    provider_message = str(exc)
                except BaseException:  # noqa: BLE001 - classification is optional
                    provider_message = ""
                from tldw_chatbook.Provider_Contract import ChatModelUnavailableError
                from tldw_chatbook.Chat.provider_error_reason import (
                    is_image_input_rejection,
                    rejected_sent_tool,
                )

                try:
                    # TASK-33621.26: a background run's text is gone from
                    # provider_message; its sent name is all that is kept.
                    rejected_tool = rejected_sent_tool(exc, request.tools)
                except Exception:  # noqa: BLE001 - classification is optional
                    rejected_tool = None
                error_copy = _provider_error_copy_with_model_recovery(
                    raw_error_copy,
                    model=resolution.model,
                    status_code=status_code,
                    provider_message=provider_message,
                    tools=request.tools,
                    refused_stream=refused_stream,
                    model_unavailable=isinstance(exc, ChatModelUnavailableError),
                    rejected_tool=rejected_tool,
                )
                error_copy = _sanitized_provider_diagnostic(
                    error_copy,
                    known_credentials=(resolution.api_key or "",),
                )
                if signals is not None:
                    signals.close_exchange(status="error")
                local = isinstance(exc, ChatConfigurationError) and status_code is None
                if not local:
                    self._note_provider_failure(
                        signals, resolution.provider, exc, api_key=resolution.api_key
                    )
                enqueue(
                    _QueueItem.error(
                        error_copy,
                        status_code=status_code,
                        typed_error=project_provider_error(exc, resolution.provider),
                        local=local,
                        image_rejected=is_image_input_rejection(exc),
                    )
                )
            finally:
                close_response_from_worker()
                enqueue(_QueueItem.done())

        def worker() -> None:
            token = _local_reasoning_sink.set(capture_structured)
            try:
                # TASK-28229: record the provider's rate-limit headers for the
                # whole consume -- a stream may send its request lazily.
                with (
                    sensitive_llm_request()
                    if current_automatic_work()
                    else contextlib.nullcontext()
                ), capture_rate_limits_for(provider_config_key(resolution.provider)):
                    if planning is None:
                        consume_provider()
                    else:
                        from tldw_chatbook.Agents.goal_storage_lifetime import (
                            owned_goal_storage,
                        )

                        with (
                            owned_goal_storage(planning.service),
                            planning.activate_source(),
                        ):
                            consume_provider()
            finally:
                _local_reasoning_sink.reset(token)

        automatic = current_automatic_work()
        if automatic is not None and automatic.workflow is not None:
            from tldw_chatbook.Agents.activation import worker_guard

            guarded_worker = worker_guard(automatic.ledger)(worker)

            def worker() -> None:
                try:
                    if planning is None:
                        guarded_worker()
                    else:
                        with planning._planning_storage_return():
                            guarded_worker()
                except BaseException as exc:
                    # Admission can refuse before consume_provider owns the queue.
                    enqueue(_QueueItem("error", adapter_error=exc))
                    enqueue(_QueueItem.done())
                    if planning is not None:
                        planning._planning_provider_failure = True
                        raise

        worker_task = asyncio.create_task(asyncio.to_thread(worker))
        provider_work_owned = bool(
            signals is not None
            and signals.register_provider_work(worker_task, close_response_off_loop)
        )
        answer_noted = False
        received = False
        try:
            while True:
                if received:
                    acknowledge_delivery()
                item = await queue.get()
                received = True
                if item.kind == "done":
                    if signals is not None:
                        signals.reply_received = True
                    break
                if item.kind == "stream_fallback":
                    raise _StreamFallbackRequired()
                if item.kind == "error":
                    if item.adapter_error is not None:
                        raise item.adapter_error
                    if isinstance(item.payload, ChatAPIError):
                        item.payload.console_copy = item.text
                        item.payload.image_input_rejected = item.image_rejected
                        raise item.payload
                    if item.local:
                        # TASK-32369: as the non-stream path does (task-32342), a
                        # failure that never left the client stays status-less;
                        # wrapping it as ChatProviderError(502) blamed the provider.
                        raise ChatConfigurationError(
                            item.text, provider=resolution.provider, status_code=None
                        )
                    # F5: carry the real status the worker captured -- never
                    # re-derive it by parsing item.text back out (that text
                    # is redacted prose, not a machine-readable status).
                    raise _gateway_sentence(ChatProviderError(
                        item.text
                        or safe_provider_error_copy(
                            resolution.provider, ChatProviderError()
                        ),
                        provider=resolution.provider,
                        status_code=item.status_code
                        if isinstance(item.status_code, int)
                        else 502,
                    ), console=True, image_rejected=item.image_rejected)
                if item.kind == "trace_verification_error":
                    raise TraceProvenanceAlignmentError(
                        "provider request trace verification failed"
                    )
                if item.kind == "trace_persistence_error":
                    raise TraceCallPersistenceError(boundary=item.payload)
                if not answer_noted:  # the provider answered this call
                    answer_noted = True
                    self._note_provider_outcome(signals, None)
                if item.kind == "tool_calls":
                    yield _ProviderStreamEmission(cast(ProviderToolCalls, item.payload))
                    continue
                if item.kind == "thinking":
                    yield _ProviderStreamEmission(
                        cast(
                            ProviderThinkingDelta | ProviderProprietaryThinkingEvidence,
                            item.payload,
                        )
                    )
                    continue
                if item.text:
                    yield _ProviderStreamEmission(item.text, synthetic=item.synthetic)
        finally:
            adapter_entry_gate.cancel()
            close_completion = close_response_off_loop()
            if planning is not None:
                cancellation = failure = None
                for completion in (worker_task, close_completion):
                    if completion is None:
                        continue
                    while not completion.done():
                        try:
                            await asyncio.shield(completion)
                        except asyncio.CancelledError as error:
                            cancellation = error
                        except BaseException:  # noqa: BLE001 - retain original uncertainty or inspect exact native failure.
                            break  # Consume the actual original future below.
                    try:
                        completion.result()
                    except BaseException as error:  # noqa: BLE001 - retain original uncertainty or inspect exact native failure.
                        planning._planning_provider_failure = True
                        failure = error
                if failure is not None:
                    raise failure
                if cancellation is not None:
                    raise cancellation
            else:
                if not provider_work_owned and not worker_task.done():
                    worker_task.cancel()
                if close_completion is not None:
                    with contextlib.suppress(
                        asyncio.CancelledError,
                        asyncio.TimeoutError,
                    ):
                        await asyncio.wait_for(
                            asyncio.shield(close_completion), timeout=0
                        )
                with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                    await asyncio.wait_for(asyncio.shield(worker_task), timeout=0)

    @staticmethod
    def normalize_provider_response(
        response: Any,
        suppress_fallback_copy: bool = False,
        signals: _ProviderStreamSignals | None = None,
    ) -> Iterator[str]:
        """Yield safe assistant-visible chunks from generic provider output.

        Args:
            response: Raw return value from ``chat_api_call``.
            suppress_fallback_copy: When True (tools= agent runs), the
                NO_PROVIDER_CONTENT / UNSUPPORTED fallback UI copy is never
                GENERATED instead of being string-filtered downstream — so a
                real model answer that happens to equal the copy text flows
                through untouched (review minor m4, PR #648 line).
            signals: Optional out-of-band stream provenance signals.

        Yields:
            Assistant-visible text chunks (and, unless suppressed,
            normalized fallback copy).
        """
        content = _content_from_provider_item(response, signals=signals)
        if isinstance(content, str):
            if content:
                yield content
            elif not suppress_fallback_copy:
                if signals is not None:
                    signals.mark_synthetic_fallback()
                yield NO_PROVIDER_CONTENT_COPY
            return
        if content is _UNSUPPORTED_RESPONSE:
            if _is_iterable_response(response):
                emitted = False
                for item in response:
                    item_content = _content_from_provider_item(item, signals=signals)
                    if isinstance(item_content, str):
                        if item_content:
                            emitted = True
                            yield item_content
                        continue
                    if item_content is _EMPTY_RESPONSE:
                        continue
                    emitted = True
                    if not suppress_fallback_copy:
                        if signals is not None:
                            signals.mark_synthetic_fallback()
                        yield UNSUPPORTED_PROVIDER_RESPONSE_COPY
                if not emitted and not suppress_fallback_copy:
                    if signals is not None:
                        signals.mark_synthetic_fallback()
                    yield NO_PROVIDER_CONTENT_COPY
                return
            if not suppress_fallback_copy:
                if signals is not None:
                    signals.mark_synthetic_fallback()
                yield UNSUPPORTED_PROVIDER_RESPONSE_COPY
            return
        if not suppress_fallback_copy:
            if signals is not None:
                signals.mark_synthetic_fallback()
            yield NO_PROVIDER_CONTENT_COPY

    def _chat_api_call(self, **kwargs: Any) -> Any:
        if self._chat_api_call_fn is None:
            from tldw_chatbook.Chat.Chat_Functions import chat_api_call

            return chat_api_call(**kwargs)
        return self._chat_api_call_fn(**kwargs)

    def _verify_trace_shadow(
        self,
        resolution: ConsoleProviderResolution,
        request: PreparedProviderRequest,
        actual_kwargs: Mapping[str, object],
        *,
        capture_mode: ConsoleTraceCaptureMode,
        literal_payload: object | None = None,
        endpoint_identity: str | None = None,
        route: ConsoleRequestRoute | None = None,
        extra_overlays: tuple[ProviderOverlayProvenance, ...] = (),
        trace_call_boundary: object | None = None,
        provenance_override: ProviderRequestProvenance | None = None,
    ) -> ProviderRequestShadowBundle | None:
        """Fail Capture On closed before any content-bearing shadow sink."""
        from tldw_chatbook.Chat.console_voice_trace_gateway import (
            ProvisionalVoiceTraceCallBoundary,
        )

        if capture_mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
            return None
        if route is not None:
            request_route_provenance(route)
        provenance = provenance_override or request.provenance
        if provenance is None:
            raise TraceProvenanceAlignmentError(
                "provider request trace verification failed"
            )
        surface_boundary = getattr(trace_call_boundary, "surface_boundary", None)
        projected = getattr(surface_boundary, "provenance", None)
        if projected is not None:
            if not isinstance(projected, ProviderRequestProvenance):
                raise TraceProvenanceAlignmentError(
                    "provider request trace verification failed"
                )
            provenance = projected

        from tldw_chatbook.Chat.Chat_Functions import PROVIDER_PARAM_MAP

        handler_source_names = {
            provider_name: generic_name
            for generic_name, provider_name in PROVIDER_PARAM_MAP.get(
                resolution.execution_key or "", {}
            ).items()
        }
        handler_source_names.update(
            api_base_url="api_base_url",
            provider_name="api_endpoint",
        )

        def project(values: dict[str, object]) -> Mapping[str, object]:
            from tldw_chatbook.Chat.Chat_Functions import (
                project_chat_handler_kwargs,
            )

            endpoint = values.pop("api_endpoint", None)
            if not isinstance(endpoint, str):
                raise ValueError("missing endpoint")
            return project_chat_handler_kwargs(endpoint, values)

        expected = self._trace_surface_kwargs(
            trace_call_boundary,
            reconstruct_provider_gateway_kwargs(resolution, request),
        )
        known_credentials = (
            (resolution.api_key,)
            if isinstance(resolution.api_key, str) and resolution.api_key
            else ()
        )
        bundle = verify_provider_request_shadow(
            actual_kwargs=actual_kwargs,
            expected_kwargs=expected,
            provenance=provenance,
            project_handler_kwargs=project,
            handler_source_names=handler_source_names,
            known_credentials=known_credentials,
            literal_payload=literal_payload,
            endpoint_identity=endpoint_identity or resolution.base_url or None,
            extra_overlays=extra_overlays,
            preparation_identity=(
                getattr(trace_call_boundary, "preparation_identity", None)
                if trace_call_boundary is not None
                else None
            ),
            surface_boundary=surface_boundary,
            omit_ephemeral_endpoint=(
                resolution.endpoint_provenance
                == ConsoleEndpointProvenance.EPHEMERAL_SESSION
            ),
            provisional_verified_callback=(
                trace_call_boundary._bind_verified_bundle
                if type(trace_call_boundary) is ProvisionalVoiceTraceCallBoundary
                else None
            ),
        )
        if not bundle.available and trace_call_boundary is None:
            raise TraceProvenanceAlignmentError(
                "provider request trace verification failed"
            )
        if self._trace_shadow_sink is not None:
            try:
                self._trace_shadow_sink(bundle)
            except Exception:  # noqa: BLE001 - shadow sink context may be sensitive
                raise TraceProvenanceAlignmentError(
                    "provider request trace verification failed"
                ) from None
        return bundle

    @staticmethod
    def _trace_surface_kwargs(
        trace_call_boundary: object | None,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Use the service-issued surface objects at the final verifier seam."""

        kwargs.pop("native_prefill_request", None)
        surface_boundary = getattr(trace_call_boundary, "surface_boundary", None)
        issued_values = getattr(
            surface_boundary,
            "_provider_request_surface_values",
            None,
        )
        if not callable(issued_values):
            return kwargs
        values = issued_values()
        if not isinstance(values, Mapping):
            raise TraceCallPersistenceError()
        for name in ("messages_payload", "provider_continuations"):
            value = values.get(name)
            if not isinstance(value, tuple):
                raise TraceCallPersistenceError()
            kwargs[name] = value
        return kwargs

    @staticmethod
    def _provenance_for_route(
        provenance: ProviderRequestProvenance | None,
        route: ConsoleRequestRoute,
        *, resolution: ConsoleProviderResolution | None = None, has_tools: bool = False,
    ) -> ProviderRequestProvenance:
        """Replace the single route descriptor for an internal provider call."""

        if provenance is None:
            raise TraceProvenanceAlignmentError(
                "provider request trace verification failed"
            )
        descriptor = request_route_provenance(route)
        route_replaced = False
        metadata: list[TraceProvenance] = []
        for item in provenance.metadata:
            if type(item) is RequestRouteTraceProvenance:
                if route_replaced:
                    raise TraceProvenanceAlignmentError(
                        "provider request trace verification failed"
                    )
                if route is ConsoleRequestRoute.LLAMA_FALLBACK and resolution is not None:
                    descriptor = stream_fallback_route_provenance(
                        item, provider=resolution.provider,
                        execution_key=resolution.execution_key or "", has_tools=has_tools,
                    )
                metadata.append(descriptor)
                route_replaced = True
            else:
                metadata.append(item)
        if not route_replaced:
            raise TraceProvenanceAlignmentError(
                "provider request trace verification failed"
            )
        return replace(provenance, metadata=tuple(metadata))

    @staticmethod
    def _commit_trace_dispatch_started(
        trace_call_boundary: object | None,
        bundle: ProviderRequestShadowBundle | None,
        provenance: object,
    ) -> None:
        """Commit the normalized dispatch token as the adapter-adjacent step."""

        from .console_send_diagnostics import record_send_stage

        record_send_stage("trace_dispatch_commit")
        if trace_call_boundary is None:
            return
        if bundle is None:
            raise TraceCallPersistenceError()
        try:
            mark_dispatch_started = getattr(
                trace_call_boundary,
                "mark_dispatch_started",
                None,
            )
            if not callable(mark_dispatch_started):
                raise TraceCallPersistenceError()
            mark_dispatch_started(bundle, provenance)
        except TraceCallPersistenceError as exc:
            record_send_stage("trace_dispatch_commit", "failed", error=exc)
            if exc.boundary is None:
                raise TraceCallPersistenceError(boundary=trace_call_boundary) from None
            raise
        except Exception as exc:  # noqa: BLE001 - preserve content-free trace failure contract
            record_send_stage("trace_dispatch_commit", "failed", error=exc)
            raise TraceCallPersistenceError() from None

    def _trace_dispatch_admission(
        self,
        trace_call_boundary: object | None,
        bundle: ProviderRequestShadowBundle | None,
        provenance: object,
        *,
        route: ConsoleRequestRoute | None,
        capture_off_admission: _ProviderAdapterAdmission | None = None,
    ) -> _ProviderAdapterAdmission:
        """Return a token only after Capture On commits or Capture Off admits."""

        if trace_call_boundary is None:
            if capture_off_admission is None:
                raise TraceCallPersistenceError()
            return capture_off_admission
        self._commit_trace_dispatch_started(
            trace_call_boundary,
            bundle,
            provenance,
        )
        return _ProviderAdapterAdmission(
            self._adapter_admission_issuer,
            ConsoleTraceCaptureMode.CAPTURE_ON,
            route,
        )

    @staticmethod
    def _commit_trace_dispatch_unknown(trace_call_boundary: object | None) -> None:
        """Make a post-normalized, pre-adapter caller-checkpoint failure honest."""

        if trace_call_boundary is None:
            return
        try:
            mark_dispatch_unknown = getattr(
                trace_call_boundary,
                "mark_dispatch_unknown",
                None,
            )
            if not callable(mark_dispatch_unknown):
                raise TraceCallPersistenceError()
            mark_dispatch_unknown()
        except TraceCallPersistenceError:
            raise
        except Exception:
            raise TraceCallPersistenceError() from None

    def _chat_api_kwargs_from_prepared(
        self,
        resolution: ConsoleProviderResolution,
        request: PreparedProviderRequest,
    ) -> dict[str, Any]:
        """Build adapter kwargs without re-serializing the prepared payload."""

        from .reasoning_prefill import PrefillUnsupportedError

        kwargs = {
            "api_endpoint": resolution.execution_key,
            "system_message": request.system_message,
            "messages_payload": [thaw_json(item) for item in request.messages_payload],
            "api_key": resolution.api_key,
            "model": resolution.model,
            "streaming": resolution.streaming,
            "temp": resolution.temperature,
            "topp": resolution.top_p,
            "maxp": resolution.top_p,
            "topk": resolution.top_k,
            "minp": resolution.min_p,
            "max_tokens": resolution.max_tokens,
            "seed": resolution.seed,
            "presence_penalty": resolution.presence_penalty,
            "frequency_penalty": resolution.frequency_penalty,
            "reasoning_effort": resolution.reasoning_effort,
            "reasoning_summary": resolution.reasoning_summary,
            "verbosity": resolution.verbosity,
            "thinking_effort": resolution.thinking_effort,
            "thinking_budget_tokens": resolution.thinking_budget_tokens,
            "tools": thaw_json(request.tools) if request.tools else None,
            "response_format": (
                thaw_json(request.response_format)
                if request.response_format is not None
                else None
            ),
            "prompt_caching": resolution.prompt_caching,
        }
        if request.semantic.clean_history_message_index is not None:
            if (
                resolution.execution_key == "anthropic"
                and request.cache_boundary is not None
            ):
                kwargs["console_cache_boundary"] = request.cache_boundary
            else:
                log_counter(
                    "console_clean_history_cache_unavailable",
                    labels={"reason": "adapter_capability_or_mapping"},
                )
        if request.reasoning_prefill is not None:
            capability = request.reasoning_prefill_capability
            current_target = self._native_prefill_target(
                resolution,
                tools_enabled=bool(request.tools),
                response_prefill=bool(request.response_prefill),
            )
            if capability is None or capability.target != current_target:
                raise PrefillUnsupportedError("Native prefill destination changed.")
            kwargs["native_prefill_request"] = request
            kwargs["api_base_url"] = resolution.base_url
            kwargs["api_mode"] = resolution.api_mode or "chat_completions"
        elif resolution.provider == "deepseek" and request.continuation_groups:
            target = ContinuationRestoreTarget(
                provider=resolution.provider,
                model=resolution.model,
                protocol=resolution.api_mode or "chat_completions",
                api_base_url=resolution.base_url,
                selected_provider=resolution.selected_provider or resolution.provider,
            )
            for group in request.continuation_groups:
                validate_continuation_restore(group.checkpoint, target)
            kwargs["native_prefill_request"] = request
            kwargs["api_base_url"] = resolution.base_url
            kwargs["api_mode"] = resolution.api_mode or "chat_completions"
        local = supports_local_reasoning(
            resolution.execution_key or resolution.provider, resolution.model or ""
        )
        template_options = reasoning_template_kwargs(
            resolution.execution_key or resolution.provider, resolution.reasoning_replay
        )
        if template_options:
            kwargs["chat_template_kwargs"] = template_options
        if local:
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
            kwargs["api_key_resolved"] = True
        elif resolution.execution_key in {"qwencloud", "deepseek"}:
            kwargs["api_mode"] = resolution.api_mode
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif resolution.execution_key in (
            _ENGINE_EXECUTION_KEYS - CUSTOM_OPENAI_EXECUTION_KEYS
        ):
            # Engine-driven presets outside the custom family (ADR-179, Qodo
            # finding 2): pin the resolved endpoint so the engine's
            # record/settings defaults never shadow a session-selected or
            # alias-configured URL. The custom family keeps its own branch
            # below (it also pins the gateway credential decision).
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif resolution.execution_key in {"moonshot", "zai"}:
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
            kwargs["request_timeout"] = resolution.request_timeout
            kwargs["request_retries"] = resolution.request_retries
            kwargs["request_retry_delay"] = resolution.request_retry_delay
            if request.continuation_groups:
                kwargs["provider_continuations"] = [
                    group.checkpoint for group in request.continuation_groups
                ]
        elif resolution.execution_key in {
            "anthropic",
            "mistral",
            "mistralai",
            "vllm",
            "local_vllm",
        } | CUSTOM_OPENAI_EXECUTION_KEYS | CONFIG_READING_LOCAL_EXECUTION_KEYS:
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
            if resolution.execution_key in _CUSTOM_CREDENTIAL_DECISION_PROVIDERS:
                kwargs["api_key_resolved"] = True
        elif (
            resolution.execution_key == "openai" and request.response_format is not None
        ):
            # Evaluator-only structured-output requests pin the endpoint that
            # was resolved and capability-checked. Ordinary Console sends have
            # no response_format and retain their existing adapter behavior.
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif _meaningful_adapter_base_url(resolution) is not None:
            # TASK-2117: the remaining first-party cloud adapters get the
            # resolved endpoint pinned whenever it carries a configured or
            # session-selected URL (unconditional forwarding would shadow the
            # adapters' own fallbacks in the default case -- see helper).
            kwargs["api_base_url"] = _meaningful_adapter_base_url(resolution)
        if scoped_base := scoped_adapter_base_url(
            resolution.execution_key, resolution.base_url
        ):
            kwargs["api_base_url"] = scoped_base
        if (
            resolution.execution_key in _ENGINE_EXECUTION_KEYS
            and request.continuation_groups
        ):
            # Engine-driven presets (ADR-179, Qodo finding 3): continuation
            # checkpoints ride to the handler for every engine key (the
            # custom-hosted branch above cannot carry them on its own), so a
            # restored round-trip reaches the engine's continuation seam.
            kwargs["provider_continuations"] = [
                group.checkpoint for group in request.continuation_groups
            ]
        return {key: value for key, value in kwargs.items() if value is not None}

    @staticmethod
    def _chat_api_kwargs(
        resolution: ConsoleProviderResolution,
        messages: list[Mapping[str, Any]],
        tools: list | None = None,
    ) -> dict[str, Any]:
        # Extract the contiguous LEADING system rows into chat_api_call's
        # `system_message` parameter (PR #1112 Qodo finding 3): Anthropic and
        # Gemini adapters accept system content only via their dedicated
        # parameter and do not honor `role="system"` rows in the message
        # array, so a payload-only system prompt (and the task-1531 folded
        # greeting riding it) would never reach those providers. The
        # OpenAI-compatible adapters prepend `system_message` as a system row
        # themselves when the payload has none, so the extraction is
        # provider-neutral. Mid-array system rows never occur on this path
        # (`_provider_message_payloads` emits user/assistant only).
        #
        # The join deliberately normalizes: each row is `.strip()`ed and the
        # rows are joined with "\n\n". The result is therefore NOT byte-verbatim
        # with respect to the source rows -- but it IS a pure function of them,
        # so the same rows always produce the same bytes. That determinism is
        # what Anthropic prefix caching needs (a stable system block across
        # consecutive turns); see the cache-stability test in
        # Tests/Chat/test_console_provider_gateway.py.
        payload = list(messages)
        system_parts: list[str] = []
        while payload and payload[0].get("role") == "system":
            content = str(payload[0].get("content") or "").strip()
            if content:
                system_parts.append(content)
            payload = payload[1:]
        kwargs = {
            "api_endpoint": resolution.execution_key,
            "system_message": "\n\n".join(system_parts) or None,
            "messages_payload": payload,
            "api_key": resolution.api_key,
            "model": resolution.model,
            "streaming": resolution.streaming,
            "temp": resolution.temperature,
            "topp": resolution.top_p,
            "maxp": resolution.top_p,
            "topk": resolution.top_k,
            "minp": resolution.min_p,
            "max_tokens": resolution.max_tokens,
            "seed": resolution.seed,
            "presence_penalty": resolution.presence_penalty,
            "frequency_penalty": resolution.frequency_penalty,
            "reasoning_effort": resolution.reasoning_effort,
            "reasoning_summary": resolution.reasoning_summary,
            "verbosity": resolution.verbosity,
            "thinking_effort": resolution.thinking_effort,
            "thinking_budget_tokens": resolution.thinking_budget_tokens,
            "tools": tools,
            # None for every non-Anthropic resolution, so the strip below
            # removes the key entirely and other providers' kwargs are byte
            # for byte what they were before prompt caching existed.
            "prompt_caching": resolution.prompt_caching,
        }
        if resolution.execution_key in {"qwencloud", "deepseek"}:
            kwargs["api_mode"] = resolution.api_mode
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif resolution.execution_key in (
            _ENGINE_EXECUTION_KEYS - CUSTOM_OPENAI_EXECUTION_KEYS
        ):
            # Engine-driven presets outside the custom family (ADR-179,
            # Qodo finding 2): pin the resolved endpoint on the plain-message
            # path too; the custom family keeps its branch below.
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
        elif resolution.execution_key in {
            "anthropic",
            "mistral",
            "mistralai",
        } | CUSTOM_OPENAI_EXECUTION_KEYS | CONFIG_READING_LOCAL_EXECUTION_KEYS:
            # These adapters otherwise consult process-global config after
            # Console has resolved a provider-scoped endpoint and credential.
            # Pinning the resolved base keeps that pair intact, including the
            # custom aliases and distinct mistral config owners.
            kwargs["api_base_url"] = _adapter_api_base_url(resolution)
            if resolution.execution_key in _CUSTOM_CREDENTIAL_DECISION_PROVIDERS:
                kwargs["api_key_resolved"] = True
        elif _meaningful_adapter_base_url(resolution) is not None:
            # TASK-2117: mirror the prepared-path conditional pin here so the
            # three kwargs builders agree for these providers (the auxiliary
            # path already pins unconditionally).
            kwargs["api_base_url"] = _meaningful_adapter_base_url(resolution)
        return {key: value for key, value in kwargs.items() if value is not None}

    @staticmethod
    def _raise_for_sse_error(line: str) -> None:
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return
        if isinstance(payload, Mapping) and "error" in payload:
            raise RuntimeError("Provider stream error.")

    @staticmethod
    def _resolution_settings(
        config: LlamaCppProviderConfig,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        return {
            "api_key": config.api_key,
            "api_key_source": config.api_key_source,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "min_p": config.min_p,
            "top_k": config.top_k,
            "max_tokens": config.max_tokens,
            "seed": config.seed,
            "presence_penalty": config.presence_penalty,
            "frequency_penalty": config.frequency_penalty,
            "reasoning_effort": config.reasoning_effort,
            "reasoning_summary": config.reasoning_summary,
            "verbosity": config.verbosity,
            "thinking_effort": config.thinking_effort,
            "thinking_budget_tokens": config.thinking_budget_tokens,
            "streaming": config.streaming,
            **_thinking_stream_capability(
                "llama_cpp",
                model=model or config.explicit_model or config.configured_model,
                reasoning_effort=config.reasoning_effort,
            ),
        }

    @staticmethod
    def _authorization_headers(api_key: str | None) -> dict[str, str] | None:
        return {"Authorization": f"Bearer {api_key}"} if api_key else None

    async def is_reachable(self, base_url: str, *, api_key: str | None = None) -> bool:
        """Whether ``base_url`` answers its health check (public; the setup probe)."""
        return await self._is_reachable(base_url, api_key=api_key)

    @_provider_recovery.unqualified
    async def _is_reachable(self, base_url: str, *, api_key: str | None = None) -> bool:
        try:
            await self._active_http_client().get(
                f"{base_url.rstrip('/')}/health",
                headers=self._authorization_headers(api_key),
                timeout=PROBE_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError:
            return False
        return True

    @staticmethod
    def _first_model_id(response: httpx.Response) -> str | None:
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        data = payload.get("data")
        if not isinstance(data, list):
            return None
        for item in data:
            if (
                isinstance(item, dict)
                and isinstance(item.get("id"), str)
                and item["id"]
            ):
                return item["id"]
        return None

    @staticmethod
    def _content_from_sse_line(line: str) -> str | None:
        if not line.startswith("data:"):
            return None
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            return None
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict):
            return None
        delta = first.get("delta")
        if not isinstance(delta, dict):
            return None
        content = delta.get("content")
        return content if isinstance(content, str) else None

    @staticmethod
    def _content_from_completion_response(response: httpx.Response) -> str | None:
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        first = choices[0]
        if not isinstance(first, dict):
            return None
        message = first.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        text = first.get("text")
        return text if isinstance(text, str) else None

    @staticmethod
    def _unreachable_copy(base_url: str) -> str:
        return (
            f"Provider blocked: llama.cpp server is not reachable at {base_url}. "
            "Start llama.cpp or update Console provider settings."
        )

    @staticmethod
    def _blocked_resolution(
        selection: ConsoleProviderSelection,
        *,
        provider: str,
        visible_copy: str,
        model: str | None = None,
        readiness_key: str = "",
        execution_key: str = "",
        api_key_source: str | None = None,
    ) -> ConsoleProviderResolution:
        return ConsoleProviderResolution(
            provider=provider,
            base_url=selection.base_url or "",
            model=model
            if model is not None
            else selection.explicit_model or selection.configured_model,
            ready=False,
            visible_copy=visible_copy,
            readiness_key=readiness_key,
            execution_key=execution_key,
            api_key_source=api_key_source,
            temperature=selection.temperature,
            top_p=selection.top_p,
            min_p=selection.min_p,
            top_k=selection.top_k,
            max_tokens=selection.max_tokens,
            seed=selection.seed,
            presence_penalty=selection.presence_penalty,
            frequency_penalty=selection.frequency_penalty,
            reasoning_effort=selection.reasoning_effort,
            reasoning_summary=selection.reasoning_summary,
            verbosity=selection.verbosity,
            thinking_effort=selection.thinking_effort,
            thinking_budget_tokens=selection.thinking_budget_tokens,
            streaming=selection.streaming,
        )


def _mapping_value(source: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = source.get(key, {})
    return value if isinstance(value, Mapping) else {}


def _caching_config_value(app_config: Mapping[str, object]) -> Mapping[str, object]:
    """Return the ``[caching]`` section from either config shape.

    Boot-time/live Console config (``load_settings()``) never projects
    ``[caching]`` to the top level the way it does ``api_settings`` or
    ``chat_defaults`` -- it only survives nested under
    ``COMPREHENSIVE_CONFIG_RAW`` (see ``config.py``'s ``load_settings``).
    A plain ``app_config.get("caching")`` therefore always misses on the
    live Console config and silently reads the kill-switch as always-on
    (Qodo finding, PR #1239). Prefer a top-level ``caching`` key when a
    caller supplies one directly (e.g. tests), and fall back to the
    nested raw-TOML shape otherwise.
    """
    top_level = _mapping_value(app_config, "caching")
    if top_level:
        return top_level
    raw = _mapping_value(app_config, "COMPREHENSIVE_CONFIG_RAW")
    return _mapping_value(raw, "caching")


def _is_iterable_response(response: Any) -> bool:
    return isinstance(response, (Iterator, GeneratorType)) and not isinstance(
        response, (str, bytes, Mapping, list, tuple)
    )


def _maybe_record_usage(
    payload: Mapping[str, Any],
    signals: "_ProviderStreamSignals | None",
) -> None:
    if signals is None:
        return
    usage = payload.get("usage")
    if "usage" not in payload:
        choices = payload.get("choices")
        if (
            isinstance(choices, list)
            and len(choices) == 1
            and isinstance(choices[0], Mapping)
            and isinstance(choices[0].get("finish_reason"), str)
            and choices[0]["finish_reason"]
        ):
            usage = choices[0].get("usage")
    if isinstance(usage, Mapping) and usage:
        signals.record_usage_payload(usage)


def _record_gateway_native_usage(payload: Mapping[str, Any]) -> None:
    """Session ledger boundary tap for gateway-NATIVE HTTP responses
    (issue #365).

    The ledger takes the BARE usage dict -- ``from_provider_payload`` does
    not unwrap a nested "usage" key -- so this mirrors
    ``_maybe_record_usage``'s extraction. Call ONLY where the gateway
    parsed its OWN httpx response; generators relayed from
    ``chat_api_call`` are recorded inside their providers and must not be
    recorded again. Never raises. The import is deferred off the boot path
    (UI-ready module census ratchets down, never up); usage lines are a
    handful per response, so the sys.modules hit is noise.
    """
    from tldw_chatbook.Chat.session_usage import session_usage

    usage = payload.get("usage")
    if usage is None:
        # Anthropic's message_start nests usage under "message" while
        # message_delta carries output at the top level; the ledger sums
        # both records, so input tokens no longer undercount on
        # gateway-native Anthropic streams.
        message = payload.get("message")
        if isinstance(message, Mapping):
            usage = message.get("usage")
    elif isinstance(payload.get("delta"), Mapping) and isinstance(usage, Mapping):
        # Anthropic message_delta: output-only usage. The normalizer needs
        # an input anchor to recognize the shape, so provide a zero one --
        # input arrived with message_start and was recorded there; only the
        # output side of THIS record is real.
        usage = {**usage, "input_tokens": usage.get("input_tokens", 0)}
    session_usage().record_provider_payload(usage)


def _content_from_provider_item(
    item: Any,
    *,
    signals: "_ProviderStreamSignals | None" = None,
) -> str | object:
    if isinstance(item, str):
        if item.startswith("data:"):
            return _content_from_sse_data(item, signals=signals)
        return item
    if isinstance(item, bytes):
        decoded = item.decode("utf-8", errors="replace")
        if decoded.startswith("data:"):
            return _content_from_sse_data(decoded, signals=signals)
        return decoded
    if isinstance(item, Mapping):
        _maybe_record_usage(item, signals)
        return _content_from_provider_mapping(item)
    return _UNSUPPORTED_RESPONSE


def _content_from_sse_data(
    line: str,
    *,
    signals: "_ProviderStreamSignals | None" = None,
) -> str | object:
    ConsoleProviderGateway._raise_for_sse_error(line)
    data = line.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return _EMPTY_RESPONSE
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return _EMPTY_RESPONSE
    if not isinstance(payload, Mapping):
        return _EMPTY_RESPONSE
    _maybe_record_usage(payload, signals)
    content = _content_from_provider_mapping(payload)
    return _EMPTY_RESPONSE if content is _UNSUPPORTED_RESPONSE else content


def _content_from_provider_mapping(item: Mapping[str, Any]) -> str | object:
    sink = _local_reasoning_sink.get()
    captured_reasoning = sink(item) if sink is not None else False
    choices = item.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            delta = first.get("delta")
            if isinstance(delta, Mapping) and isinstance(delta.get("content"), str):
                return delta["content"]
            message = first.get("message")
            if isinstance(message, Mapping) and isinstance(message.get("content"), str):
                return message["content"]
            if captured_reasoning:
                return _EMPTY_RESPONSE
            text = first.get("text")
            if isinstance(text, str):
                return text
    elif choices == [] and isinstance(item.get("usage"), Mapping):
        return _EMPTY_RESPONSE

    candidates = item.get("candidates")
    if isinstance(candidates, list) and candidates:
        first_candidate = candidates[0]
        if isinstance(first_candidate, Mapping):
            content = first_candidate.get("content")
            if isinstance(content, Mapping):
                parts = content.get("parts")
                if isinstance(parts, list):
                    text_parts = [
                        part["text"]
                        for part in parts
                        if isinstance(part, Mapping)
                        and isinstance(part.get("text"), str)
                    ]
                    if text_parts:
                        return "".join(text_parts)
            text = first_candidate.get("text")
            if isinstance(text, str):
                return text

    message = item.get("message")
    if isinstance(message, Mapping) and isinstance(message.get("content"), str):
        return message["content"]

    for key in ("content", "text", "response", "generated_text"):
        value = item.get(key)
        if isinstance(value, str):
            return value

    return _UNSUPPORTED_RESPONSE


def _hosted_transport_policy(
    settings: Mapping[str, object],
    *,
    provider: str,
) -> tuple[float, int, float]:
    delay_default = 1.0 if provider == "moonshot" else 5.0
    timeout = settings.get("timeout", 90.0)
    retries = settings.get("retries", 3)
    retry_delay = settings.get("retry_delay", delay_default)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or timeout <= 0
        or type(retries) is not int  # noqa: E721 - booleans and coercible values are not retry counts
        or retries < 0
        or isinstance(retry_delay, bool)
        or not isinstance(retry_delay, (int, float))
        or not math.isfinite(float(retry_delay))
        or retry_delay < 0
    ):
        raise ChatConfigurationError("Hosted provider transport policy is invalid.")
    return float(timeout), retries, float(retry_delay)


def _first_string(*values: object) -> str | None:
    for value in values:
        if not isinstance(value, str):
            continue
        stripped = value.strip()
        if stripped:
            return stripped
    return None


# Defining callbacks for the existing finite native-read owner.
_CONSOLE_PROVIDER_RESOLUTION_NATIVE_METHODS = tuple(
    (name, method, method.__code__)
    for name, method in (
        ("resolve_for_send", ConsoleProviderGateway.resolve_for_send),
        ("_resolve_for_send_unclassified", ConsoleProviderGateway._resolve_for_send_unclassified),
    )
)


# Defining callbacks for the checked display-only metadata consumer.
_CONTEXT_CAPACITY_DISPLAY_ORIGINALS = (
    globals(),
    ConsoleProviderGateway,
    tuple(
        (name, method, method.__code__)
        for name, method in (
            ("cached_context_window", ConsoleProviderGateway.cached_context_window),
            (
                "_project_context_window_target",
                ConsoleProviderGateway._project_context_window_target,
            ),
            (
                "_cached_context_window_from_display",
                ConsoleProviderGateway._cached_context_window_from_display,
            ),
        )
    ),
)
