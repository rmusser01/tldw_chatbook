"""Content-free capture provenance for provider-neutral Console requests.

These values travel beside semantic request values.  They are never provider
payload, authority, permission, or a durable copy/fingerprint of message text.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from tldw_chatbook.Chat.console_trace_models import (
    FrozenTracePolicy,
    SemanticRevisionRef,
)
from tldw_chatbook.Provider_Contract.provider_continuation import (
    EPHEMERAL_ORIGIN_KEY,
    RUN_HOOK_CONTEXT_ORIGIN,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_prepared_request import (
        PreparedConsoleRequest,
        PreparedProviderRequest,
    )
    from tldw_chatbook.Chat.console_semantic_revision import (
        SemanticRevisionCoordinator,
    )
else:
    SemanticRevisionCoordinator = Any


MAX_PROVENANCE_TRANSFORM_INPUTS = 256


class TraceProvenanceAlignmentError(ValueError):
    """Semantic values and their capture-only descriptors are not aligned."""


class TraceProvenancePersistenceError(RuntimeError):
    """Content-free failure raised when saved-revision admission cannot commit."""

    def __init__(self) -> None:
        super().__init__("trace_provenance_persistence_failed")


class TraceProvenanceSource(str, Enum):
    """Closed source kinds for semantic request components."""

    RENDERED_SYSTEM = "rendered_system"
    CONVERSATION_MEMORY = "conversation_memory"
    MANDATORY_CONTEXT = "mandatory_context"
    COMPACTABLE_HISTORY = "compactable_history"
    ACTIVE_REQUEST = "active_request"
    PROJECT_INSTRUCTION = "project_instruction"
    # A UserPromptSubmit run hook's injected context: its own row after the
    # user's turn (TASK-33620.1.18.1.9, ADR-337 amendment 2026-11-30).
    HOOK_CONTEXT = "hook_context"
    RAG_CONTEXT = "rag_context"
    TOOL_DEFINITION = "tool_definition"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    PROVIDER_OVERLAY = "provider_overlay"
    CONTINUATION = "continuation"
    THINKING = "thinking"
    VISUAL_TRANSCRIPT = "visual_transcript"
    CONTEXT_SUMMARY = "context_summary"
    SKILL_RENDER = "skill_render"
    WORLD_INFO = "world_info"
    DICTIONARY_TRANSFORM = "dictionary_transform"
    PROMPT_MIXINS = "prompt_mixins"
    CITATION_EVIDENCE = "citation_evidence"
    PREFILL = "prefill"


#: A turn's own context rows: provider-only rows after the user row of the
#: turn that asked for them, renewed every turn, never replayed in history.
#: Keyed by their ``_chatbook_ephemeral_origin`` marker: automatic project
#: context (ADR-337 clarification 2026-09-07) and a UserPromptSubmit run
#: hook's context (ADR-337 amendment 2026-11-30, TASK-33620.1.18.1.9).
TURN_CONTEXT_SOURCE_BY_ORIGIN: dict[str, TraceProvenanceSource] = {
    "project_instructions": TraceProvenanceSource.PROJECT_INSTRUCTION,
    RUN_HOOK_CONTEXT_ORIGIN: TraceProvenanceSource.HOOK_CONTEXT,
}
TURN_CONTEXT_SOURCES = frozenset(TURN_CONTEXT_SOURCE_BY_ORIGIN.values())
#: The surface component kinds those rows are recorded under.
TURN_CONTEXT_COMPONENTS = frozenset(source.value for source in TURN_CONTEXT_SOURCES)


def turn_context_source(row: object) -> TraceProvenanceSource | None:
    """Return the turn-context source that a provider row's marker names.

    Only a string marker names one. A malformed row (any other marker) names
    none, so its caller refuses it with its own code instead of raising a
    ``TypeError`` on an unhashable key.

    Args:
        row: One provider row value.

    Returns:
        The source, or None for no marker, another marker or a malformed one.
    """
    marker = row.get(EPHEMERAL_ORIGIN_KEY) if isinstance(row, Mapping) else None
    return TURN_CONTEXT_SOURCE_BY_ORIGIN.get(marker) if isinstance(marker, str) else None


def is_turn_context_descriptor(descriptor: object) -> bool:
    """Whether ``descriptor`` is a turn-context artifact (project or hook).

    Args:
        descriptor: One provider-row trace descriptor.

    Returns:
        True for a provider artifact whose source is a turn-context source.
    """
    return (
        type(descriptor) is ProviderArtifactTraceProvenance
        and descriptor.source in TURN_CONTEXT_SOURCES
    )


class TraceOmissionReason(str, Enum):
    """Closed content-free reasons a semantic component is unavailable."""

    FRESH_RAG_NOT_SELECTED = "fresh_rag_not_selected"
    RETRY_RAG_NOT_REPLAYED = "retry_rag_not_replayed"
    AGENT_WAKE_RAG_SKIPPED = "agent_wake_rag_skipped"
    WINDOWED = "windowed"
    SOURCE_UNAVAILABLE = "source_unavailable"
    SANITIZER_FAILED = "sanitizer_failed"
    PERSISTENCE_FAILED = "persistence_failed"
    ALIGNMENT_MISMATCH = "alignment_mismatch"
    UNSUPPORTED_REPLACEMENT_SPAN = "unsupported_replacement_span"
    # A placeholder that one link of a chained replacement leaves in place of
    # its group; the chain's final link replaces it (ADR-337, 2026-11-06).
    REPLACEMENT_CHAIN_LINK = "replacement_chain_link"
    # The marker a fallback rewrite leaves for the leading slot it removes;
    # projections drop it (ADR-337, 2026-11-24, TASK-42525).
    SURFACE_SLOT_REMOVED = "surface_slot_removed"


class TraceTransformKind(str, Enum):
    """Closed structural transforms that may merge or split semantic values."""

    SINGLE_PREAMBLE = "single_preamble"
    DISTINCT_ROLES = "distinct_roles"
    REPLACEMENT = "replacement"
    THINKING_ATTACHMENT = "thinking_attachment"
    CONTINUATION_ATTACHMENT = "continuation_attachment"
    CONTINUATION_REPLAY = "continuation_replay"
    VISUAL_COMPACTION = "visual_compaction"
    TEXT_COMPACTION = "text_compaction"
    HYBRID_COMPACTION = "hybrid_compaction"
    SYSTEM_FRAMING = "system_framing"
    PROVIDER_OVERLAY = "provider_overlay"
    MESSAGE_REWRITE = "message_rewrite"
    RUNTIME_GUIDANCE = "runtime_guidance"
    CURRENT_TURN_TEXT = "current_turn_text"
    PROMPT_MIXINS = "prompt_mixins"
    WINDOWING = "windowing"


class ConsoleTraceCaptureMode(str, Enum):
    """Explicit capture admission selected for one preparation attempt."""

    CAPTURE_ON = "capture_on"
    CAPTURE_OFF = "capture_off"


class ConsoleRequestRoute(str, Enum):
    """Closed logical routes that can prepare a Console-owned provider call."""

    FRESH = "fresh"
    RETRY = "retry"
    CONTINUE = "continue"
    REGENERATE = "regenerate"
    EDIT = "edit"
    DIRECT_PREFILL = "direct_prefill"
    AGENT_FIRST = "agent_first"
    TOOL_LOOP = "tool_loop"
    CITATION_REPAIR = "citation_repair"
    MANUAL_SUMMARY = "manual_summary"
    IMPERSONATE = "impersonate"
    AUTO_COMPACTION = "auto_compaction"
    LLAMA_FALLBACK = "llama_fallback"


class RouteRagDisposition(str, Enum):
    """Required RAG provenance state for one logical route."""

    SOURCE_OR_FRESH_OMISSION = "source_or_fresh_omission"
    RETRY_OMISSION = "retry_omission"
    AGENT_WAKE_OMISSION = "agent_wake_omission"
    NOT_APPLICABLE = "not_applicable"


class ConsoleRouteCaptureDisposition(str, Enum):
    """Whether one request route belongs to the conversation trace ledger."""

    CONVERSATION_TRACE = "console_conversation"
    CAPTURE_OFF = "capture_off"
    EXCLUDED = "excluded"


@dataclass(frozen=True, slots=True)
class ConsoleRequestRouteRecord:
    """Capture ownership requirements for one logical request route.

    ``source_marker`` is a stripped source line inside ``source_function``;
    the census is keyed by function, not line number (TASK-42552).
    """

    route: ConsoleRequestRoute
    gateway: Literal["stream_chat", "complete_auxiliary"]
    rag: RouteRagDisposition
    source_module: str
    source_function: str
    source_marker: str
    predicate: str
    capture: ConsoleRouteCaptureDisposition
    actor_chain_required: bool = False


#: ``capture`` is what a Capture-On chat's call on the route does today
#: (``Tests/Chat/test_console_route_census_capture.py`` drives each action).
#: Edit & resend, Regenerate and Continue are traced as calls of their turn
#: (ADR-337 amendment 2026-11-26, TASK-42560), and Retry as a new run of it
#: (amendment 2026-11-29, TASK-42555). Impersonate and citation repair carry no
#: turn preparation or capture mode, so they dispatch Capture Off (TASK-42552).
#:
#: The AGENT_FIRST, TOOL_LOOP, DIRECT_PREFILL and LLAMA_FALLBACK rows describe
#: a fresh send; those routes take the capture mode of the action they serve.
#: An agent-path Edit & resend, Regenerate or Continue dispatches a traced
#: AGENT_FIRST call that names the action; an agent-path Retry dispatches
#: AGENT_FIRST with capture off. An action with a pinned prefill, or in a chat
#: whose provider replays its own continuation checkpoints, still sends with
#: capture off (DIRECT_PREFILL for a prefill).
CONSOLE_REQUEST_ROUTE_CENSUS = (
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.FRESH,
        "stream_chat",
        RouteRagDisposition.SOURCE_OR_FRESH_OMISSION,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_submit_draft_body",
        "route=ConsoleRequestRoute.FRESH,",
        "fresh_submit",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.RETRY,
        "stream_chat",
        RouteRagDisposition.RETRY_OMISSION,
        "tldw_chatbook/Chat/console_reasoning_prefill_controller.py",
        "retry_message_body",
        "route=ConsoleRequestRoute.RETRY,",
        "retry_requested",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.CONTINUE,
        "stream_chat",
        RouteRagDisposition.RETRY_OMISSION,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_continue_from_message_body",
        "route=ConsoleRequestRoute.CONTINUE,",
        "continue_requested",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.REGENERATE,
        "stream_chat",
        RouteRagDisposition.RETRY_OMISSION,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "regenerate_message",
        "route=ConsoleRequestRoute.REGENERATE,",
        "regenerate_requested",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.EDIT,
        "stream_chat",
        RouteRagDisposition.RETRY_OMISSION,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "edit_and_resend_message",
        "route=ConsoleRequestRoute.EDIT,",
        "edit_and_resend_requested",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.DIRECT_PREFILL,
        "stream_chat",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_stream_assistant_response_inner",
        "route=(ConsoleRequestRoute.DIRECT_PREFILL if prefill else route),",
        "direct_prefill_present",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.AGENT_FIRST,
        "stream_chat",
        RouteRagDisposition.AGENT_WAKE_OMISSION,
        "tldw_chatbook/Chat/console_streaming_request.py",
        "chat_call_impl",
        "bridge.ConsoleRequestRoute.AGENT_FIRST",
        "agent_first_wake",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
        actor_chain_required=True,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.TOOL_LOOP,
        "stream_chat",
        RouteRagDisposition.AGENT_WAKE_OMISSION,
        "tldw_chatbook/Chat/console_streaming_request.py",
        "chat_call_impl",
        "else bridge.ConsoleRequestRoute.TOOL_LOOP",
        "agent_tool_loop_iteration",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
        actor_chain_required=True,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.CITATION_REPAIR,
        "stream_chat",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_select_post_generation_body",
        "route=ConsoleRequestRoute.CITATION_REPAIR,",
        "citation_repair_required",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.MANUAL_SUMMARY,
        "complete_auxiliary",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_context_compaction.py",
        "summarize_manual",
        "completion, summary_engine = await self._summary_completion(",
        "manual_summary_requested",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.IMPERSONATE,
        "stream_chat",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_chat_controller.py",
        "impersonate_user_reply",
        "route=ConsoleRequestRoute.IMPERSONATE,",
        "impersonate_requested",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.AUTO_COMPACTION,
        "complete_auxiliary",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_context_compaction.py",
        "_compact_once",
        "route=ConsoleRequestRoute.AUTO_COMPACTION,",
        "automatic_conversation_compaction",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
    ),
    ConsoleRequestRouteRecord(
        ConsoleRequestRoute.LLAMA_FALLBACK,
        "stream_chat",
        RouteRagDisposition.NOT_APPLICABLE,
        "tldw_chatbook/Chat/console_provider_gateway.py",
        "stream_chat",
        "ConsoleRequestRoute.LLAMA_FALLBACK",
        "llama_fallback_selected",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
    ),
)


@dataclass(frozen=True, slots=True)
class GatewayCallsiteRecord:
    """One AST-discoverable gateway callsite and its preparation ownership.

    ``route_binding`` is the call's ``route=`` expression, ``**name`` when the
    route travels in a keyword splat, or ``""`` when the call binds none.
    """

    module: str
    function: str
    gateway: Literal["stream_chat", "complete_auxiliary"]
    owner: ConsoleRouteCaptureDisposition
    routes: tuple[ConsoleRequestRoute, ...]
    route_binding: str = ""


CONSOLE_GATEWAY_CALLSITE_CENSUS = (
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_collect_summary_completion",
        "stream_chat",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (ConsoleRequestRoute.IMPERSONATE,),
        "route",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_run_direct_provider_reply",
        "stream_chat",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
        (
            ConsoleRequestRoute.FRESH,
            ConsoleRequestRoute.RETRY,
            ConsoleRequestRoute.CONTINUE,
            ConsoleRequestRoute.REGENERATE,
            ConsoleRequestRoute.EDIT,
            ConsoleRequestRoute.DIRECT_PREFILL,
            ConsoleRequestRoute.LLAMA_FALLBACK,
        ),
        "route",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_chat_controller.py",
        "_select_post_generation_body",
        "stream_chat",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (ConsoleRequestRoute.CITATION_REPAIR,),
        "ConsoleRequestRoute.CITATION_REPAIR",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_streaming_request.py",
        "_consume_body",
        "stream_chat",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
        (ConsoleRequestRoute.AGENT_FIRST, ConsoleRequestRoute.TOOL_LOOP),
        "route",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_voice_attempts.py",
        "_run",
        "stream_chat",
        ConsoleRouteCaptureDisposition.CONVERSATION_TRACE,
        (ConsoleRequestRoute.FRESH,),
        "**stream_kwargs",
    ),
    # The one auxiliary summary call: automatic compaction (route bound),
    # manual summary and the controller's summarize_span_as_note (via
    # summarize_span_to_text), both with no route. All Capture Off, because
    # complete_auxiliary always admits capture off and refuses a traced route.
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_context_compaction.py",
        "_summary_completion",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (ConsoleRequestRoute.AUTO_COMPACTION, ConsoleRequestRoute.MANUAL_SUMMARY),
        "**kwargs",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/response_rules/builder.py",
        "learn",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/response_rules/builder.py",
        "validate_edit",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/response_rules/evaluator.py",
        "_batch",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.CAPTURE_OFF,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_side_chat.py",
        "run",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Chat/console_visual_evaluation.py",
        "_evaluate_representation",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Prompt_Management/prompt_improvement_service.py",
        "improve",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Research_Workspace/local_chat.py",
        "_provider_stream",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/UI/Persona_Modules/personas_preview_controller.py",
        "_consume",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py",
        "_consume_gateway_stream",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/UI/Writing_Modules/writing_assistant_controller.py",
        "_collect_isolated_stream",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/Character_Chat/character_generation_controller.py",
        "_run",
        "stream_chat",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "None",
    ),
    GatewayCallsiteRecord(
        "tldw_chatbook/UI/Screens/chat_screen.py",
        "_test_console_generation",
        "complete_auxiliary",
        ConsoleRouteCaptureDisposition.EXCLUDED,
        (),
        "",
    ),
)


def rag_provenance_for_route(
    route: ConsoleRequestRoute,
    selected: ProviderArtifactTraceProvenance | None,
) -> TraceProvenance:
    """Resolve a RAG source or an explicit route-specific absence descriptor."""

    if selected is not None:
        if selected.source is not TraceProvenanceSource.RAG_CONTEXT:
            raise TraceProvenanceAlignmentError(
                "selected RAG provenance has the wrong source kind"
            )
        return selected
    record = next(item for item in CONSOLE_REQUEST_ROUTE_CENSUS if item.route is route)
    reason = (
        TraceOmissionReason.FRESH_RAG_NOT_SELECTED
        if record.rag is RouteRagDisposition.SOURCE_OR_FRESH_OMISSION
        else TraceOmissionReason.RETRY_RAG_NOT_REPLAYED
        if record.rag is RouteRagDisposition.RETRY_OMISSION
        else TraceOmissionReason.AGENT_WAKE_RAG_SKIPPED
        if record.rag is RouteRagDisposition.AGENT_WAKE_OMISSION
        else TraceOmissionReason.SOURCE_UNAVAILABLE
    )
    return OmittedTraceProvenance(TraceProvenanceSource.RAG_CONTEXT, reason)


@dataclass(frozen=True, slots=True)
class SavedRevisionTraceProvenance:
    """Reference to ordinary saved semantics; never a copy or text digest."""

    revision_id: str

    def __post_init__(self) -> None:
        SemanticRevisionRef(self.revision_id)


#: Actions traced as their own calls (ADR-337 amendment 2026-11-26; Retry since
#: the amendment of 2026-11-29).
TRACED_ACTION_ROUTES = frozenset(
    {
        ConsoleRequestRoute.RETRY,
        ConsoleRequestRoute.EDIT,
        ConsoleRequestRoute.REGENERATE,
        ConsoleRequestRoute.CONTINUE,
    }
)
#: Routes whose descriptor may name the action they belong to.
_ACTION_CARRIER_ROUTES = frozenset(
    {
        ConsoleRequestRoute.AGENT_FIRST,
        ConsoleRequestRoute.TOOL_LOOP,
        ConsoleRequestRoute.LLAMA_FALLBACK,
    }
)


#: First calls that may dispatch a turn again (TASK-33621.181).
_REDISPATCH_ROUTES = frozenset(
    {
        ConsoleRequestRoute.FRESH,
        ConsoleRequestRoute.AGENT_FIRST,
        ConsoleRequestRoute.CONTINUE,
    }
)


@dataclass(frozen=True, slots=True)
class ForkSkillTurn:
    """The app's own statement that a turn leaves the history out on purpose.

    ADR-337 fork amendment (TASK-49610). Only the step that runs a
    ``context: fork`` skill makes one, for the user message and the attempt it
    is running for; nothing infers a fork from the rows of a request.

    Args:
        attempt_id: The attempt whose request the skill rendered.
        user_message_id: The user message that named the skill; on a request's
            route, that message's saved id.
    """

    attempt_id: str = field(repr=False)
    user_message_id: str

    def __post_init__(self) -> None:
        if any(
            type(value) is not str or not value
            for value in (self.attempt_id, self.user_message_id)
        ):
            raise ValueError("a fork skill's turn needs its attempt and message")


@dataclass(frozen=True, slots=True)
class RequestRouteTraceProvenance:
    """Content-free logical route annotation outside value-parallel slots."""

    route: ConsoleRequestRoute
    predicate: str = ""
    actor_id: str | None = field(default=None, repr=False)
    chain_id: str | None = field(default=None, repr=False)
    # A spawned child's call: the saved user revision of the spawning turn.
    # The child's own rows carry no saved revision (TASK-41310).
    parent_revision_id: str | None = field(default=None, repr=False)
    # The action whose agent run, or llama.cpp resend, this call belongs to
    # (ADR-337 amendment 2026-11-26, TASK-42560). A direct call's own route
    # names its action instead.
    action: ConsoleRequestRoute | None = field(default=None, repr=False)
    # A first call that dispatches its turn again when the turn already holds
    # a call (ADR-337 amendment 2026-11-29, TASK-33621.181): an accepted
    # send's (the trace card's Retry), or a Resend's. Not part of the route's
    # identity: a recovered reservation is compared with the request that made
    # it, marked or not.
    redispatch: bool = field(default=False, repr=False, compare=False)
    # A held Retry response: the user's press sends the accepted request again
    # (ADR-337 amendment 2026-11-30, owner decision 11). Not identity either.
    held: bool = field(default=False, repr=False, compare=False)
    # A send whose fork skill left the history out (TASK-49610). Not identity
    # either: it only says which proof the call's surface change must pass.
    fork: ForkSkillTurn | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.route) is not ConsoleRequestRoute:
            raise ValueError("route must be a ConsoleRequestRoute")
        if self.fork is not None and (
            type(self.fork) is not ForkSkillTurn
            or self.route
            not in {ConsoleRequestRoute.FRESH, ConsoleRequestRoute.AGENT_FIRST}
            or self.action is not None
            or self.parent_revision_id is not None
        ):
            raise TraceProvenanceAlignmentError("fork does not match route")
        if type(self.redispatch) is not bool or (
            self.redispatch and self.route not in _REDISPATCH_ROUTES
        ):
            raise TraceProvenanceAlignmentError("redispatch does not match route")
        if type(self.held) is not bool or self.held and not self.redispatch:
            raise TraceProvenanceAlignmentError("held does not match redispatch")
        if self.action is not None and (
            self.action not in TRACED_ACTION_ROUTES
            or self.route not in _ACTION_CARRIER_ROUTES
            or self.parent_revision_id is not None
        ):
            raise TraceProvenanceAlignmentError("action does not match route")
        record = next(
            item for item in CONSOLE_REQUEST_ROUTE_CENSUS if item.route is self.route
        )
        if not self.predicate:
            object.__setattr__(self, "predicate", record.predicate)
        if self.predicate != record.predicate:
            raise TraceProvenanceAlignmentError("route predicate does not match route")
        actor_values = (self.actor_id, self.chain_id)
        if record.actor_chain_required:
            try:
                for value in actor_values:
                    SemanticRevisionRef(cast(str, value))
            except (TypeError, ValueError) as exc:
                raise TraceProvenanceAlignmentError(
                    "opaque actor and chain identity are required for this route"
                ) from exc
        if not record.actor_chain_required and any(
            value is not None for value in actor_values
        ):
            raise TraceProvenanceAlignmentError(
                "actor and chain identity are not valid for this route"
            )
        if self.parent_revision_id is not None:
            if not record.actor_chain_required:
                raise TraceProvenanceAlignmentError(
                    "a child call needs an actor and chain route"
                )
            SemanticRevisionRef(self.parent_revision_id)


def request_route_provenance(
    route: ConsoleRequestRoute,
    *,
    actor_id: str | None = None,
    chain_id: str | None = None,
    parent_revision_id: str | None = None,
    action: ConsoleRequestRoute | None = None,
    redispatch: bool = False,
    held: bool = False,
    fork: ForkSkillTurn | None = None,
) -> RequestRouteTraceProvenance:
    """Build the structural route descriptor from the closed route census."""

    if type(route) is not ConsoleRequestRoute:
        raise TypeError("route must be ConsoleRequestRoute")
    record = next(item for item in CONSOLE_REQUEST_ROUTE_CENSUS if item.route is route)
    return RequestRouteTraceProvenance(
        route,
        record.predicate,
        actor_id=actor_id,
        chain_id=chain_id,
        parent_revision_id=parent_revision_id,
        action=action,
        redispatch=redispatch,
        held=held,
        fork=fork,
    )


def route_action(record: RequestRouteTraceProvenance) -> ConsoleRequestRoute | None:
    """Return the traced action a call belongs to, if any (TASK-42560)."""
    if record.route in TRACED_ACTION_ROUTES:
        return record.route
    return record.action


def mark_redispatch(request: Any, *, held: bool = False) -> Any:
    """Mark a frozen Capture-On request as dispatching its turn again.

    Every send's accepted request passes here on the UI loop: a trace card's
    Retry, or a Retry response that still holds its request, dispatches it
    again, and the reservation records that only when the turn already holds
    a call. A route that cannot re-dispatch a turn (a direct prefill) keeps
    its descriptor.

    Args:
        request: The frozen ``PreparedConsoleRequest``, or None.
        held: The user pressed Retry response on the held request.

    Returns:
        The same request with the mark on its route descriptor (None stays).
    """
    if request is None or request.provenance is None:
        return request
    return replace(
        request,
        provenance=replace(
            request.provenance,
            metadata=tuple(
                replace(item, redispatch=True, held=held)
                if type(item) is RequestRouteTraceProvenance
                and item.route in _REDISPATCH_ROUTES
                else item
                for item in request.provenance.metadata
            ),
        ),
    )


def declare_fork_turn(controller: Any, turn_context: Any, row: Mapping) -> None:
    """Record that the turn being prepared leaves the history out on purpose.

    Only the step that has just rendered a ``context: fork`` skill may call
    this (ADR-337 fork amendment, TASK-49610).

    Args:
        controller: The Console controller, which keeps each session's latest.
        turn_context: The turn's frozen context; None (a preview) records none.
        row: The rendered row, which names the user message it stands for.
    """
    message_id = row.get("_native_message_id")
    if turn_context is not None and message_id:
        turns = controller._fork_skill_turns
        for closed in turns.keys() - {item.id for item in controller.store.sessions()}:
            del turns[closed]
        turns[turn_context.session_id] = ForkSkillTurn(
            turn_context.library_authority.attempt_id, message_id
        )


def mark_fork_turn(
    controller: Any,
    preparation: Any,
    user_message_id: str,
    saved_message_id: str,
    request: Any,
) -> Any:
    """Mark a frozen send whose own fork skill left the history out.

    A declaration of another message or an earlier attempt marks nothing, and
    neither does an action's request: only an ordinary send's is ``FRESH``.

    Args:
        controller: The Console controller holding the declarations.
        preparation: The preparation the request was frozen for.
        user_message_id: The Console's id of the request's user message.
        saved_message_id: That message's saved id.
        request: The frozen ``PreparedConsoleRequest``.

    Returns:
        The request, with the declaration on its route when it is this turn's.
    """
    attempt_id = preparation.attempt_id
    if controller._fork_skill_turns.get(preparation.session_id) != ForkSkillTurn(
        attempt_id, user_message_id
    ):
        return request
    return replace(
        request,
        provenance=replace(
            request.provenance,
            metadata=tuple(
                replace(item, fork=ForkSkillTurn(attempt_id, saved_message_id))
                if type(item) is RequestRouteTraceProvenance
                and item.route is ConsoleRequestRoute.FRESH
                else item
                for item in request.provenance.metadata
            ),
        ),
    )


def route_redispatches(record: RequestRouteTraceProvenance) -> bool:
    """Whether a call dispatches its turn again in a new run (TASK-33621.181).

    A marked first call does, and so does a Retry's own first call.
    """
    return record.redispatch or (
        route_action(record) is ConsoleRequestRoute.RETRY
        and record.route
        in {ConsoleRequestRoute.RETRY, ConsoleRequestRoute.AGENT_FIRST}
    )


def carried_marks(
    metadata: Iterable[object], route: ConsoleRequestRoute
) -> dict[str, Any]:
    """Return the marks a run's call on ``route`` carries from its request.

    Only the run's first call carries any: ``redispatch``; ``held``, a held
    Retry response's, whose agent-path start now runs at provider entry, so a
    press that did not send can leave its call unresolved for the next press
    (TASK-33621.223); and ``fork``, a fork skill's turn (TASK-49610).
    """
    return next(
        (
            {"redispatch": item.redispatch, "held": item.held, "fork": item.fork}
            for item in metadata
            if type(item) is RequestRouteTraceProvenance
            and route is ConsoleRequestRoute.AGENT_FIRST
        ),
        {},
    )


def validate_request_trace_binding(
    request: PreparedConsoleRequest | PreparedProviderRequest,
    *,
    route: ConsoleRequestRoute | None,
    route_actor_id: str | None,
    route_chain_id: str | None,
    capture_mode: ConsoleTraceCaptureMode,
) -> None:
    """Fail closed unless preparation provenance matches this dispatch."""

    if type(capture_mode) is not ConsoleTraceCaptureMode:
        raise TypeError("capture_mode must be ConsoleTraceCaptureMode")
    provenance = request.provenance
    if capture_mode is ConsoleTraceCaptureMode.CAPTURE_OFF:
        if provenance is not None:
            raise TraceProvenanceAlignmentError(
                "Capture Off cannot dispatch a capture-on prepared request"
            )
        return
    if provenance is None:
        raise TraceProvenanceAlignmentError(
            "Capture On requires prepared request provenance"
        )
    route_descriptor = (
        request_route_provenance(
            route,
            actor_id=route_actor_id,
            chain_id=route_chain_id,
        )
        if route is not None
        else None
    )
    route_descriptors = tuple(
        item
        for item in provenance.metadata
        if type(item) is RequestRouteTraceProvenance
    )
    if (
        route_descriptor is None
        or len(route_descriptors) != 1
        # A child's turn is checked by the adapter; an action is checked by
        # the trace runtime that plans it (TASK-42560).
        or replace(route_descriptors[0], parent_revision_id=None, action=None)
        != route_descriptor
    ):
        raise TraceProvenanceAlignmentError(
            "capture-on request route provenance is missing or mismatched"
        )


def stream_fallback_route_provenance(
    original: RequestRouteTraceProvenance,
    *,
    provider: str,
    execution_key: str,
    has_tools: bool,
) -> RequestRouteTraceProvenance:
    """Keep generic agent retries on the existing failed-call continuation.

    Direct llama and plain requests retain their established fallback route.
    The TOOL_LOOP admission still proves the settled prior call and unchanged
    request surface; this projection grants no adapter authority by itself.
    """
    generic = bool(execution_key) and not (
        provider in {"llama_cpp", "local_llamacpp"} and not has_tools
    )
    if generic and original.route in {
        ConsoleRequestRoute.AGENT_FIRST,
        ConsoleRequestRoute.TOOL_LOOP,
    }:
        return request_route_provenance(
            ConsoleRequestRoute.TOOL_LOOP,
            actor_id=original.actor_id,
            chain_id=original.chain_id,
            parent_revision_id=original.parent_revision_id,
            action=original.action,
        )
    return request_route_provenance(
        ConsoleRequestRoute.LLAMA_FALLBACK, action=route_action(original)
    )


@dataclass(frozen=True, slots=True)
class ProviderArtifactTraceProvenance:
    """Intent to store one provider-only value under a frozen trace policy."""

    source: TraceProvenanceSource
    policy: FrozenTracePolicy = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.source) is not TraceProvenanceSource:
            raise ValueError("source must be a TraceProvenanceSource")
        if type(self.policy) is not FrozenTracePolicy:
            raise TypeError("policy must be a FrozenTracePolicy")


@dataclass(frozen=True, slots=True)
class OmittedTraceProvenance:
    """Content-free disclosure that a source was deliberately unavailable."""

    source: TraceProvenanceSource
    reason: TraceOmissionReason
    omitted_count: int = 0

    def __post_init__(self) -> None:
        if type(self.source) is not TraceProvenanceSource:
            raise ValueError("source must be a TraceProvenanceSource")
        if type(self.reason) is not TraceOmissionReason:
            raise ValueError("reason must be a TraceOmissionReason")
        if type(self.omitted_count) is not int or self.omitted_count < 0:
            raise ValueError("omitted_count must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class DerivedTraceProvenance:
    """Bounded structural transform over one or more content-free descriptors."""

    transform: TraceTransformKind
    inputs: tuple["TraceProvenance", ...] = field(repr=False)
    artifact: ProviderArtifactTraceProvenance | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        if type(self.transform) is not TraceTransformKind:
            raise ValueError("transform must be a TraceTransformKind")
        values = tuple(self.inputs)
        if not values:
            raise TraceProvenanceAlignmentError(
                "a derived provenance transform requires at least one input"
            )
        if len(values) > MAX_PROVENANCE_TRANSFORM_INPUTS:
            raise TraceProvenanceAlignmentError(
                "a provenance transform may contain at most 256 inputs"
            )
        if any(not _is_descriptor(value) for value in values):
            raise TypeError("transform inputs must be trace provenance descriptors")
        if (
            self.artifact is not None
            and type(self.artifact) is not ProviderArtifactTraceProvenance
        ):
            raise TypeError("artifact must be provider-only trace provenance")
        object.__setattr__(self, "inputs", values)
        _validate_derived_shape(self)


TraceProvenance: TypeAlias = (
    SavedRevisionTraceProvenance
    | RequestRouteTraceProvenance
    | ProviderArtifactTraceProvenance
    | OmittedTraceProvenance
    | DerivedTraceProvenance
)


def _is_descriptor(value: object) -> bool:
    return type(value) in {
        SavedRevisionTraceProvenance,
        RequestRouteTraceProvenance,
        ProviderArtifactTraceProvenance,
        OmittedTraceProvenance,
        DerivedTraceProvenance,
    }


def _validate_derived_shape(descriptor: DerivedTraceProvenance) -> None:
    """Reject contradictory transform, input, and artifact combinations."""

    transform = descriptor.transform
    artifact = descriptor.artifact
    if transform is TraceTransformKind.RUNTIME_GUIDANCE:
        # This encoding preserves a tool-result role while attaching runtime
        # guidance, or wraps one guidance/result row for a reviewed template.
        controls = frozenset(
            {
                TraceProvenanceSource.ACTIVE_REQUEST,
                TraceProvenanceSource.PROJECT_INSTRUCTION,
            }
        )
        first_sources = controls | {TraceProvenanceSource.TOOL_RESULT}
        if (
            artifact is not None
            or not descriptor.inputs
            or not _descriptor_matches_category(
                descriptor.inputs[0], allow_saved=True, artifact_sources=first_sources
            )
            or any(
                not _descriptor_matches_category(
                    item, allow_saved=True, artifact_sources=controls
                )
                for item in descriptor.inputs[1:]
            )
        ):
            raise TraceProvenanceAlignmentError(
                "runtime guidance requires its result/control source and exact guidance inputs"
            )
        return
    if transform in {
        TraceTransformKind.CURRENT_TURN_TEXT,
        TraceTransformKind.PROMPT_MIXINS,
    }:
        if (
            len(descriptor.inputs) != 1
            or type(descriptor.inputs[0]) is not SavedRevisionTraceProvenance
            or artifact is None
            or artifact.source
            is not (
                TraceProvenanceSource.PROMPT_MIXINS
                if transform is TraceTransformKind.PROMPT_MIXINS
                else TraceProvenanceSource.ACTIVE_REQUEST
            )
        ):
            raise TraceProvenanceAlignmentError(
                "current-turn text requires one saved source and its active artifact"
            )
        return
    if transform in {
        TraceTransformKind.THINKING_ATTACHMENT,
        TraceTransformKind.CONTINUATION_ATTACHMENT,
    }:
        if len(descriptor.inputs) != 1:
            raise TraceProvenanceAlignmentError(
                "sidecar attachment requires exactly one owner"
            )
        source = (
            TraceProvenanceSource.THINKING
            if transform is TraceTransformKind.THINKING_ATTACHMENT
            else TraceProvenanceSource.CONTINUATION
        )
        owner_is_saved = type(descriptor.inputs[0]) is SavedRevisionTraceProvenance
        artifact_required = (
            transform is TraceTransformKind.CONTINUATION_ATTACHMENT
            or not owner_is_saved
        )
        if artifact_required == (artifact is None) or (
            artifact is not None and artifact.source is not source
        ):
            raise TraceProvenanceAlignmentError(
                "sidecar attachment artifact contradicts its owner"
            )
        return
    if (
        transform is TraceTransformKind.MESSAGE_REWRITE
        and artifact is not None
        and artifact.source is TraceProvenanceSource.PROVIDER_OVERLAY
    ):
        if (
            len(descriptor.inputs) != 2
            or type(descriptor.inputs[0]) is not SavedRevisionTraceProvenance
            or type(descriptor.inputs[1]) is not DerivedTraceProvenance
            or descriptor.inputs[1].transform
            is not TraceTransformKind.CONTINUATION_ATTACHMENT
            or descriptor.inputs[1].inputs != (descriptor.inputs[0],)
        ):
            raise TraceProvenanceAlignmentError(
                "completed replay transform requires its exact saved continuation owner"
            )
        return
    if transform is TraceTransformKind.CONTINUATION_REPLAY:
        sources, attachment = descriptor.inputs[:-1], descriptor.inputs[-1]

        def excluded_source(item: TraceProvenance) -> bool:
            if type(item) is OmittedTraceProvenance:
                return True
            if type(item) is ProviderArtifactTraceProvenance:
                return item.source is TraceProvenanceSource.PROJECT_INSTRUCTION
            return type(item) is DerivedTraceProvenance and (
                any(excluded_source(source) for source in item.inputs)
                or (item.artifact is not None and excluded_source(item.artifact))
            )

        if (
            len(sources) not in {1, 2}
            or any(excluded_source(item) for item in sources)
            or any(
                type(item) is DerivedTraceProvenance
                and item.transform
                in {
                    TraceTransformKind.THINKING_ATTACHMENT,
                    TraceTransformKind.CONTINUATION_ATTACHMENT,
                }
                for item in sources
            )
            or type(attachment) is not DerivedTraceProvenance
            or attachment.transform is not TraceTransformKind.CONTINUATION_ATTACHMENT
            or attachment.inputs[0] not in sources
            or artifact is None
            or artifact.source is not TraceProvenanceSource.CONTINUATION
        ):
            raise TraceProvenanceAlignmentError(
                "continuation replay requires exact owner sources and attachment"
            )
        return
    required_artifacts = {
        TraceTransformKind.MESSAGE_REWRITE: frozenset({TraceProvenanceSource.THINKING}),
        TraceTransformKind.PROVIDER_OVERLAY: frozenset(
            {TraceProvenanceSource.PROVIDER_OVERLAY}
        ),
        TraceTransformKind.TEXT_COMPACTION: frozenset(
            {TraceProvenanceSource.CONTEXT_SUMMARY}
        ),
        TraceTransformKind.VISUAL_COMPACTION: frozenset(
            {TraceProvenanceSource.VISUAL_TRANSCRIPT}
        ),
        TraceTransformKind.HYBRID_COMPACTION: frozenset(
            {
                TraceProvenanceSource.CONTEXT_SUMMARY,
                TraceProvenanceSource.VISUAL_TRANSCRIPT,
            }
        ),
    }
    allowed_sources = required_artifacts.get(transform)
    if transform is TraceTransformKind.MESSAGE_REWRITE and artifact is None:
        pass
    elif allowed_sources is not None:
        if artifact is None or artifact.source not in allowed_sources:
            raise TraceProvenanceAlignmentError(
                "derived transform requires its exact provider artifact"
            )
    elif artifact is not None:
        raise TraceProvenanceAlignmentError(
            "derived transform does not permit a provider artifact"
        )
    if transform is TraceTransformKind.MESSAGE_REWRITE and any(
        type(item) is not DerivedTraceProvenance
        or item.transform
        not in {
            TraceTransformKind.THINKING_ATTACHMENT,
            TraceTransformKind.CONTINUATION_ATTACHMENT,
        }
        for item in descriptor.inputs[1:]
    ):
        raise TraceProvenanceAlignmentError(
            "message rewrite accepts only exact sidecar attachments"
        )
    if transform is TraceTransformKind.MESSAGE_REWRITE and any(
        item.inputs[0] != descriptor.inputs[0]
        for item in descriptor.inputs[1:]
        if type(item) is DerivedTraceProvenance
    ):
        raise TraceProvenanceAlignmentError(
            "message rewrite sidecar does not match its exact owner"
        )
    if (
        transform is TraceTransformKind.MESSAGE_REWRITE
        and artifact is not None
        and not any(
            type(item) is DerivedTraceProvenance
            and item.transform is TraceTransformKind.THINKING_ATTACHMENT
            for item in descriptor.inputs[1:]
        )
    ):
        raise TraceProvenanceAlignmentError(
            "message rewrite artifact requires its typed thinking attachment"
        )


def current_turn_source_revision_id(descriptor: TraceProvenance) -> str | None:
    """Return the exact source of a saved or admitted current-user row.

    Args:
        descriptor: Validated saved-revision or derived trace provenance.

    Returns:
        The saved revision identifier for a saved row or admitted current-turn
        text transform, or None for other provenance shapes.
    """
    if type(descriptor) is SavedRevisionTraceProvenance:
        return descriptor.revision_id
    if type(descriptor) is DerivedTraceProvenance and descriptor.transform in {
        TraceTransformKind.CURRENT_TURN_TEXT,
        TraceTransformKind.PROMPT_MIXINS,
    }:
        return descriptor.inputs[0].revision_id
    return None


def completed_replay_source_revision_id(descriptor: TraceProvenance) -> str | None:
    """Identify only the closed saved-owner/continuation replay derivation."""
    if (
        type(descriptor) is DerivedTraceProvenance
        and descriptor.transform is TraceTransformKind.MESSAGE_REWRITE
        and descriptor.artifact is not None
        and descriptor.artifact.source is TraceProvenanceSource.PROVIDER_OVERLAY
    ):
        return descriptor.inputs[0].revision_id
    return None


def saved_response_source_revision_id(descriptor: TraceProvenance) -> str | None:
    """Return the exact saved owner of a response or its typed thinking replay.

    Args:
        descriptor: Validated saved-revision or derived trace provenance.

    Returns:
        The saved revision identifier for a saved response or its typed thinking
        rewrite, or None when the descriptor has no supported saved owner.
    """
    if type(descriptor) is SavedRevisionTraceProvenance:
        return descriptor.revision_id
    if (
        type(descriptor) is DerivedTraceProvenance
        and descriptor.transform is TraceTransformKind.MESSAGE_REWRITE
        and descriptor.artifact is not None
        and descriptor.artifact.source is TraceProvenanceSource.THINKING
        and type(descriptor.inputs[0]) is SavedRevisionTraceProvenance
    ):
        return descriptor.inputs[0].revision_id
    return None


def _descriptor_matches_category(
    descriptor: TraceProvenance,
    *,
    allow_saved: bool,
    artifact_sources: frozenset[TraceProvenanceSource],
) -> bool:
    if (
        type(descriptor) is DerivedTraceProvenance
        and descriptor.transform is TraceTransformKind.CONTINUATION_REPLAY
    ):
        # The final source is the row rewritten; preceding causes still undergo
        # the normal recursive admission walk, including private policy gates.
        return _descriptor_matches_category(
            descriptor.inputs[-2],
            allow_saved=allow_saved,
            artifact_sources=artifact_sources,
        )
    if (
        type(descriptor) is DerivedTraceProvenance
        and descriptor.transform is TraceTransformKind.RUNTIME_GUIDANCE
    ):
        # The wire role is that of the first source; every causal input remains
        # traversed and admitted by the normal provenance admission walker.
        return _descriptor_matches_category(
            descriptor.inputs[0],
            allow_saved=allow_saved,
            artifact_sources=artifact_sources,
        )
    if (
        type(descriptor) is DerivedTraceProvenance
        and descriptor.transform is TraceTransformKind.MESSAGE_REWRITE
    ):
        if not descriptor.inputs or not _descriptor_matches_category(
            descriptor.inputs[0],
            allow_saved=allow_saved,
            artifact_sources=artifact_sources,
        ):
            return False
        return all(
            type(item) is DerivedTraceProvenance
            and item.transform
            in {
                TraceTransformKind.THINKING_ATTACHMENT,
                TraceTransformKind.CONTINUATION_ATTACHMENT,
            }
            and _descriptor_matches_category(
                item,
                allow_saved=True,
                artifact_sources=frozenset(
                    {
                        TraceProvenanceSource.THINKING
                        if item.transform is TraceTransformKind.THINKING_ATTACHMENT
                        else TraceProvenanceSource.CONTINUATION,
                    }
                ),
            )
            for item in descriptor.inputs[1:]
        )
    if type(descriptor) is DerivedTraceProvenance and descriptor.artifact is not None:
        if descriptor.transform is TraceTransformKind.PROMPT_MIXINS:
            return TraceProvenanceSource.ACTIVE_REQUEST in artifact_sources
        return descriptor.artifact.source in artifact_sources
    if type(descriptor) is SavedRevisionTraceProvenance:
        return allow_saved
    if type(descriptor) is ProviderArtifactTraceProvenance:
        return (
            cast(ProviderArtifactTraceProvenance, descriptor).source in artifact_sources
        )
    if type(descriptor) is OmittedTraceProvenance:
        return cast(OmittedTraceProvenance, descriptor).source in artifact_sources
    if type(descriptor) is not DerivedTraceProvenance:
        return False
    return all(
        _descriptor_matches_category(
            item,
            allow_saved=allow_saved,
            artifact_sources=artifact_sources,
        )
        for item in descriptor.inputs
    )


def _validate_category(
    field_name: str,
    descriptors: tuple[TraceProvenance, ...],
    *,
    allow_saved: bool,
    artifact_sources: frozenset[TraceProvenanceSource],
) -> None:
    for descriptor in descriptors:
        if _descriptor_matches_category(
            descriptor,
            allow_saved=allow_saved,
            artifact_sources=artifact_sources,
        ):
            continue
        raise TraceProvenanceAlignmentError(
            f"trace provenance category mismatch: {field_name}"
        )


def _bounded_transform_inputs(
    values: tuple[TraceProvenance, ...],
    *,
    source: TraceProvenanceSource,
    reason: TraceOmissionReason,
) -> tuple[TraceProvenance, ...]:
    if len(values) <= MAX_PROVENANCE_TRANSFORM_INPUTS:
        return values
    retained = values[: MAX_PROVENANCE_TRANSFORM_INPUTS - 1]
    return retained + (
        OmittedTraceProvenance(
            source,
            reason,
            omitted_count=len(values) - len(retained),
        ),
    )


def frozen_policy_from_provenance(
    provenance: ConsoleRequestProvenance,
) -> FrozenTracePolicy:
    """Return the unique frozen policy carried by provider-only descriptors."""

    return provenance.capture_policy


def compaction_transform_provenance(
    provenance: ConsoleRequestProvenance,
    *,
    selected_units: int,
    transform: TraceTransformKind,
    source: TraceProvenanceSource,
    include_memory: bool = True,
) -> DerivedTraceProvenance:
    """Describe one bounded replacement without retaining its semantic values."""

    if (
        type(selected_units) is not int
        or selected_units < 0
        or selected_units > len(provenance.compactable)
    ):
        raise TraceProvenanceAlignmentError("selected_units is out of range")
    replaced = (provenance.memory if include_memory else ()) + tuple(
        item
        for unit in provenance.compactable[:selected_units]
        for item in unit.messages
    )
    return DerivedTraceProvenance(
        transform,
        _bounded_transform_inputs(
            replaced,
            source=source,
            reason=TraceOmissionReason.UNSUPPORTED_REPLACEMENT_SPAN,
        ),
        artifact=ProviderArtifactTraceProvenance(
            source,
            frozen_policy_from_provenance(provenance),
        ),
    )


def _freeze_descriptors(
    values: tuple[TraceProvenance, ...], field_name: str
) -> tuple[TraceProvenance, ...]:
    frozen = tuple(values)
    if any(not _is_descriptor(value) for value in frozen):
        raise TypeError(
            f"{field_name} must contain exact closed trace provenance descriptors"
        )
    return frozen


@dataclass(frozen=True, slots=True)
class ConsoleUnitProvenance:
    """Descriptors parallel to one complete compactable conversation unit."""

    messages: tuple[TraceProvenance, ...] = field(repr=False)
    tool_loop: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    thinking: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    continuations: tuple[TraceProvenance, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        for name in ("messages", "tool_loop", "thinking", "continuations"):
            object.__setattr__(
                self,
                name,
                _freeze_descriptors(tuple(getattr(self, name)), name),
            )


@dataclass(frozen=True, slots=True)
class ConsoleRequestProvenance:
    """Capture-only aggregate parallel to every provider-neutral category."""

    system: tuple[TraceProvenance, ...] = field(repr=False)
    memory: tuple[TraceProvenance, ...] = field(repr=False)
    mandatory: tuple[TraceProvenance, ...] = field(repr=False)
    compactable: tuple[ConsoleUnitProvenance, ...] = field(repr=False)
    active_request: tuple[TraceProvenance, ...] = field(repr=False)
    active_thinking: tuple[TraceProvenance, ...] = field(repr=False)
    active_continuations: tuple[TraceProvenance, ...] = field(repr=False)
    tools: tuple[TraceProvenance, ...] = field(repr=False)
    capture_policy: FrozenTracePolicy = field(repr=False)
    tool_loop: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    metadata: tuple[TraceProvenance, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if type(self.capture_policy) is not FrozenTracePolicy:
            raise TypeError("capture_policy must be FrozenTracePolicy")
        for name in (
            "system",
            "memory",
            "mandatory",
            "active_request",
            "tool_loop",
            "active_thinking",
            "active_continuations",
            "tools",
            "metadata",
        ):
            object.__setattr__(
                self,
                name,
                _freeze_descriptors(tuple(getattr(self, name)), name),
            )
        units = tuple(self.compactable)
        if any(type(unit) is not ConsoleUnitProvenance for unit in units):
            raise TypeError("compactable must contain ConsoleUnitProvenance values")
        object.__setattr__(self, "compactable", units)
        _validate_category(
            "system",
            self.system,
            allow_saved=True,
            artifact_sources=frozenset({TraceProvenanceSource.RENDERED_SYSTEM}),
        )
        _validate_category(
            "memory",
            self.memory,
            allow_saved=False,
            artifact_sources=frozenset(
                {
                    TraceProvenanceSource.CONVERSATION_MEMORY,
                    TraceProvenanceSource.CONTEXT_SUMMARY,
                    TraceProvenanceSource.VISUAL_TRANSCRIPT,
                }
            ),
        )
        _validate_category(
            "mandatory",
            self.mandatory,
            allow_saved=False,
            artifact_sources=frozenset(
                {
                    TraceProvenanceSource.MANDATORY_CONTEXT,
                    TraceProvenanceSource.PROJECT_INSTRUCTION,
                    TraceProvenanceSource.RAG_CONTEXT,
                    TraceProvenanceSource.SKILL_RENDER,
                    TraceProvenanceSource.WORLD_INFO,
                    TraceProvenanceSource.DICTIONARY_TRANSFORM,
                    TraceProvenanceSource.CITATION_EVIDENCE,
                }
            ),
        )
        for unit in self.compactable:
            _validate_category(
                "compactable.messages",
                unit.messages,
                allow_saved=True,
                artifact_sources=frozenset(
                    {
                        TraceProvenanceSource.ACTIVE_REQUEST,
                        TraceProvenanceSource.PROJECT_INSTRUCTION,
                        TraceProvenanceSource.HOOK_CONTEXT,
                        TraceProvenanceSource.PREFILL,
                        TraceProvenanceSource.TOOL_CALL,
                        TraceProvenanceSource.TOOL_RESULT,
                    }
                ),
            )
            _validate_category(
                "compactable.tool_loop",
                unit.tool_loop,
                allow_saved=True,
                artifact_sources=frozenset(
                    {
                        TraceProvenanceSource.TOOL_CALL,
                        TraceProvenanceSource.TOOL_RESULT,
                    }
                ),
            )
            _validate_category(
                "compactable.thinking",
                unit.thinking,
                allow_saved=True,
                artifact_sources=frozenset({TraceProvenanceSource.THINKING}),
            )
            _validate_category(
                "compactable.continuations",
                unit.continuations,
                allow_saved=True,
                artifact_sources=frozenset({TraceProvenanceSource.CONTINUATION}),
            )
        _validate_category(
            "active_request",
            self.active_request,
            allow_saved=True,
            artifact_sources=frozenset(
                {
                    TraceProvenanceSource.ACTIVE_REQUEST,
                    TraceProvenanceSource.PROJECT_INSTRUCTION,
                    TraceProvenanceSource.HOOK_CONTEXT,
                    TraceProvenanceSource.PREFILL,
                    TraceProvenanceSource.TOOL_CALL,
                    TraceProvenanceSource.TOOL_RESULT,
                }
            ),
        )
        _validate_category(
            "tool_loop",
            self.tool_loop,
            allow_saved=True,
            artifact_sources=frozenset(
                {
                    TraceProvenanceSource.TOOL_CALL,
                    TraceProvenanceSource.TOOL_RESULT,
                }
            ),
        )
        _validate_category(
            "active_thinking",
            self.active_thinking,
            allow_saved=True,
            artifact_sources=frozenset({TraceProvenanceSource.THINKING}),
        )
        _validate_category(
            "active_continuations",
            self.active_continuations,
            allow_saved=True,
            artifact_sources=frozenset({TraceProvenanceSource.CONTINUATION}),
        )
        _validate_category(
            "tools",
            self.tools,
            allow_saved=False,
            artifact_sources=frozenset({TraceProvenanceSource.TOOL_DEFINITION}),
        )
        if any(
            type(item)
            not in {
                RequestRouteTraceProvenance,
                OmittedTraceProvenance,
                DerivedTraceProvenance,
                ProviderArtifactTraceProvenance,
            }
            for item in self.metadata
        ):
            raise TraceProvenanceAlignmentError(
                "trace provenance category mismatch: metadata"
            )
        def has_saved(descriptor: TraceProvenance) -> bool:
            return type(descriptor) is SavedRevisionTraceProvenance or (
                type(descriptor) is DerivedTraceProvenance
                and any(has_saved(item) for item in descriptor.inputs)
            )

        if any(
            type(item) is RequestRouteTraceProvenance
            and item.parent_revision_id is not None
            for item in self.metadata
        ) and any(has_saved(item) for item in self.flattened_messages()):
            # TASK-41310: a child's rows are its own; it names the spawning
            # turn only through its route, never by borrowing saved rows.
            raise TraceProvenanceAlignmentError(
                "a child call route cannot carry saved message rows"
            )
        policies: set[FrozenTracePolicy] = set()

        def collect(descriptor: TraceProvenance) -> None:
            if type(descriptor) is ProviderArtifactTraceProvenance:
                policies.add(descriptor.policy)
            elif type(descriptor) is DerivedTraceProvenance:
                if descriptor.artifact is not None:
                    policies.add(descriptor.artifact.policy)
                for item in descriptor.inputs:
                    collect(item)

        for descriptor in (
            self.flattened_messages()
            + tuple(
                item
                for unit in self.compactable
                for item in (*unit.thinking, *unit.continuations)
            )
            + self.active_thinking
            + self.active_continuations
            + self.tools
            + self.metadata
        ):
            collect(descriptor)
        if any(policy != self.capture_policy for policy in policies):
            raise TraceProvenanceAlignmentError(
                "provider artifact policy does not match the frozen run policy"
            )

    def flattened_messages(self) -> tuple[TraceProvenance, ...]:
        """Return message descriptors in the semantic request's exact order."""

        return (
            self.system
            + self.memory
            + self.mandatory
            + tuple(item for unit in self.compactable for item in unit.messages)
            + self.active_request
        )

    def without_oldest_units(self, count: int) -> "ConsoleRequestProvenance":
        """Return the aggregate aligned after deterministic unit windowing."""

        if type(count) is not int or count < 0 or count > len(self.compactable):
            raise TraceProvenanceAlignmentError("window unit count is out of range")
        dropped = tuple(
            item
            for unit in self.compactable[:count]
            for item in (
                *unit.messages,
                *unit.thinking,
                *unit.continuations,
            )
        )
        metadata = self.metadata
        if dropped:
            metadata += (
                DerivedTraceProvenance(
                    TraceTransformKind.WINDOWING,
                    _bounded_transform_inputs(
                        dropped,
                        source=TraceProvenanceSource.COMPACTABLE_HISTORY,
                        reason=TraceOmissionReason.WINDOWED,
                    ),
                ),
            )
            window_metadata = tuple(
                item
                for item in metadata
                if (
                    type(item) is DerivedTraceProvenance
                    and item.transform is TraceTransformKind.WINDOWING
                )
                or (
                    type(item) is OmittedTraceProvenance
                    and item.source is TraceProvenanceSource.COMPACTABLE_HISTORY
                    and item.reason is TraceOmissionReason.WINDOWED
                )
            )
            if len(window_metadata) > MAX_PROVENANCE_TRANSFORM_INPUTS:
                removed = window_metadata[: -MAX_PROVENANCE_TRANSFORM_INPUTS + 1]
                retained = window_metadata[-MAX_PROVENANCE_TRANSFORM_INPUTS + 1 :]
                omitted_count = 0
                for item in removed:
                    if type(item) is OmittedTraceProvenance:
                        omitted_count += cast(
                            OmittedTraceProvenance, item
                        ).omitted_count
                        continue
                    derived = cast(DerivedTraceProvenance, item)
                    omitted_count += sum(
                        cast(OmittedTraceProvenance, nested).omitted_count
                        if type(nested) is OmittedTraceProvenance
                        else 1
                        for nested in derived.inputs
                    )
                metadata = tuple(
                    item for item in metadata if item not in window_metadata
                ) + (
                    OmittedTraceProvenance(
                        TraceProvenanceSource.COMPACTABLE_HISTORY,
                        TraceOmissionReason.WINDOWED,
                        omitted_count=omitted_count,
                    ),
                    *retained,
                )

        return ConsoleRequestProvenance(
            system=self.system,
            memory=self.memory,
            mandatory=self.mandatory,
            compactable=self.compactable[count:],
            active_request=self.active_request,
            tool_loop=self.tool_loop,
            active_thinking=self.active_thinking,
            active_continuations=self.active_continuations,
            tools=self.tools,
            capture_policy=self.capture_policy,
            metadata=metadata,
        )

    def validate_alignment(
        self,
        *,
        system: int,
        memory: int,
        mandatory: int,
        compactable: tuple[tuple[int, int, int, int], ...],
        active_request: int,
        tool_loop: int = 0,
        active_thinking: int,
        active_continuations: int,
        tools: int,
    ) -> None:
        """Fail with a typed, content-free error on any one-for-one mismatch."""

        expected = {
            "system": system,
            "memory": memory,
            "mandatory": mandatory,
            "active_request": active_request,
            "tool_loop": tool_loop,
            "active_thinking": active_thinking,
            "active_continuations": active_continuations,
            "tools": tools,
        }
        for name, count in expected.items():
            if len(getattr(self, name)) != count:
                raise TraceProvenanceAlignmentError(
                    f"trace provenance alignment mismatch: {name}"
                )
        actual_units = tuple(
            (
                len(unit.messages),
                len(unit.tool_loop),
                len(unit.thinking),
                len(unit.continuations),
            )
            for unit in self.compactable
        )
        if actual_units != compactable:
            raise TraceProvenanceAlignmentError(
                "trace provenance alignment mismatch: compactable"
            )


@dataclass(frozen=True, slots=True)
class ProviderRequestProvenance:
    """Descriptors aligned to the final provider-prepared semantic shapes."""

    system_message: TraceProvenance | None = field(default=None, repr=False)
    messages: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    messages_payload: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    tools: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    tool_loop: tuple[int, ...] = field(default=(), repr=False)
    thinking: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    continuations: tuple[TraceProvenance, ...] = field(default=(), repr=False)
    metadata: tuple[TraceProvenance, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.system_message is not None and not _is_descriptor(self.system_message):
            raise TypeError("system_message must be a trace provenance descriptor")
        for name in (
            "messages",
            "messages_payload",
            "tools",
            "thinking",
            "continuations",
            "metadata",
        ):
            object.__setattr__(
                self,
                name,
                _freeze_descriptors(tuple(getattr(self, name)), name),
            )
        tool_loop = tuple(self.tool_loop)
        if (
            len(tool_loop) > MAX_PROVENANCE_TRANSFORM_INPUTS
            or any(type(index) is not int for index in tool_loop)
            or any(
                index < 0 or index >= len(self.messages_payload) for index in tool_loop
            )
            or any(left >= right for left, right in zip(tool_loop, tool_loop[1:]))
        ):
            raise TraceProvenanceAlignmentError(
                "tool_loop must be a bounded ordered provider-message overlay"
            )
        object.__setattr__(self, "tool_loop", tool_loop)
        message_sources = frozenset(
            source
            for source in TraceProvenanceSource
            if source
            not in {
                TraceProvenanceSource.TOOL_DEFINITION,
                TraceProvenanceSource.THINKING,
                TraceProvenanceSource.CONTINUATION,
            }
        )
        if self.system_message is not None:
            _validate_category(
                "system_message",
                (self.system_message,),
                allow_saved=True,
                artifact_sources=message_sources,
            )
        for name in ("messages", "messages_payload"):
            _validate_category(
                name,
                getattr(self, name),
                allow_saved=True,
                artifact_sources=message_sources,
            )
        _validate_category(
            "tools",
            self.tools,
            allow_saved=False,
            artifact_sources=frozenset({TraceProvenanceSource.TOOL_DEFINITION}),
        )
        _validate_category(
            "thinking",
            self.thinking,
            allow_saved=True,
            artifact_sources=frozenset({TraceProvenanceSource.THINKING}),
        )
        _validate_category(
            "continuations",
            self.continuations,
            allow_saved=True,
            artifact_sources=frozenset({TraceProvenanceSource.CONTINUATION}),
        )
        if any(
            type(item)
            not in {
                RequestRouteTraceProvenance,
                OmittedTraceProvenance,
                DerivedTraceProvenance,
                ProviderArtifactTraceProvenance,
            }
            for item in self.metadata
        ):
            raise TraceProvenanceAlignmentError(
                "trace provenance category mismatch: metadata"
            )


def _project_verified_provider_request_provenance(
    template: ProviderRequestProvenance,
    *,
    messages: Sequence[TraceProvenance],
    messages_payload: Sequence[TraceProvenance],
    continuations: Sequence[TraceProvenance],
    tool_loop: tuple[int, ...],
) -> ProviderRequestProvenance:
    """Build the private lazy projection after its delta passed normal validation."""

    if (
        type(template) is not ProviderRequestProvenance
        or not getattr(messages_payload, "_console_trace_projection", False)
        or not getattr(continuations, "_console_trace_projection", False)
        or len(tool_loop) > MAX_PROVENANCE_TRANSFORM_INPUTS
        or any(type(index) is not int for index in tool_loop)
        or any(index < 0 or index >= len(messages_payload) for index in tool_loop)
        or any(left >= right for left, right in zip(tool_loop, tool_loop[1:]))
    ):
        raise TraceProvenanceAlignmentError("invalid verified provider projection")
    projected = object.__new__(ProviderRequestProvenance)
    object.__setattr__(projected, "system_message", template.system_message)
    object.__setattr__(projected, "messages", messages)
    object.__setattr__(projected, "messages_payload", messages_payload)
    object.__setattr__(projected, "tools", template.tools)
    object.__setattr__(projected, "tool_loop", tool_loop)
    object.__setattr__(projected, "thinking", template.thinking)
    object.__setattr__(projected, "continuations", continuations)
    object.__setattr__(projected, "metadata", template.metadata)
    return projected


def admit_message_provenance(
    cursor: sqlite3.Cursor,
    *,
    coordinator: SemanticRevisionCoordinator,
    message_ids: tuple[str, ...],
) -> tuple[SavedRevisionTraceProvenance, ...]:
    """Ensure/reuse revisions for selected saved rows in the caller transaction.

    Any failure is converted to one typed content-free error.  The exception is
    intentionally raised inside the caller transaction so its context manager
    rolls back every revision created earlier in the batch.
    """

    admitted: list[SavedRevisionTraceProvenance] = []
    failure: TraceProvenancePersistenceError | None = None
    try:
        for message_id in message_ids:
            revision = coordinator.ensure_current_revision(
                cursor,
                message_id=message_id,
                creation_reason="request_capture",
            )
            admitted.append(
                SavedRevisionTraceProvenance(revision_id=revision.revision_id)
            )
    except Exception:
        failure = TraceProvenancePersistenceError()
    if failure is not None:
        raise failure
    return tuple(admitted)


@contextmanager
def trace_provenance_admission_transaction(
    database: object,
) -> Iterator[sqlite3.Cursor]:
    """Own the full revision-admission commit boundary and sanitize failures."""

    transaction = getattr(database, "transaction", None)
    if not callable(transaction):
        raise TypeError("database must provide a transaction context")
    local = getattr(database, "_local", None)
    if local is not None:
        depth_of = getattr(database, "managed_transaction_depth", None)
        active = callable(depth_of) and depth_of() > 0
        connection = getattr(local, "conn", None)
        active = active or bool(
            connection is not None and getattr(connection, "in_transaction", False)
        )
        if active:
            raise TraceProvenancePersistenceError()
    failure: TraceProvenancePersistenceError | None = None
    cursor: sqlite3.Cursor | None = None
    try:
        with transaction(immediate=True) as active_cursor:
            cursor = active_cursor
            yield active_cursor
    except Exception as error:
        failure = (
            error
            if type(error) is TraceProvenancePersistenceError
            else TraceProvenancePersistenceError()
        )
        failure.__cause__ = None
        failure.__context__ = None
        failure.__traceback__ = None
        failure.__dict__.clear()
        TraceProvenancePersistenceError.__init__(failure)
    if failure is not None:
        raise failure
    if cursor is None:  # pragma: no cover - context managers must yield once
        raise TraceProvenancePersistenceError()
