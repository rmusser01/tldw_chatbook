"""Pure data models for the agent runtime.

No Textual, app, DB, or I/O imports — see the vertical-slice spec
(Docs/superpowers/specs/2026-07-12-agent-runtime-vertical-slice-design.md).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from functools import cache
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, Iterator, Literal, Protocol, Self, TypeAlias, overload,
    runtime_checkable,
)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy

    from .code_review_models import ReviewRunBinding
    from .fallback_chain import FallbackCandidate

from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationResult,
    ProviderContinuationCheckpoint,
)
from tldw_chatbook.Provider_Contract.sampling_params import (
    params_to_dict,
    params_to_tuple,
    validate_sampling_params,
)


class WorkOrigin(Enum):
    """Trusted admission origin shared by runtime owners."""

    MANUAL = "manual"
    AUTOMATIC = "automatic"


class ConsoleSubmissionOrigin(str, Enum):
    """Origin of a Console turn entering the accepted-send boundary.

    ``AGENT_WAKE`` (PR3a-2 Task 5) is a machine-injected auto-wake turn:
    it requires a coordinator-issued ``AgentWakeAuthorization`` (the
    queue-token precedent), writes NO USER transcript row (a SYSTEM-class
    machine-origin notice instead), never clears the composer, and its
    notice reaches the model as a payload-only trailing user-role entry.

    ``SETUP_PROBE`` (TASK-34100.28) is setup's test message: a real Console
    turn that is not automatic and must carry the turn-scoped probe profile
    (``Chat/console_setup_probe_profile.py``). It never clears a composer,
    never enters prompt history, runs no hooks-v2 preparation and raises no
    hidden-turn notice. It needs no Library preparation, so it is accepted on
    the path that writes no dispatch checkpoint and never stores this value.
    """

    MANUAL = "manual"
    QUEUED = "queued"
    AGENT_WAKE = "agent_wake"
    AGENT_CHAT_START = "agent_chat_start"
    GOAL_ITERATION = "goal_iteration"
    WORKFLOW_PHASE = "workflow_phase"
    SETUP_PROBE = "setup_probe"

    @property
    def automatic(self) -> bool:
        return self in {
            self.AGENT_WAKE,
            self.AGENT_CHAT_START,
            self.GOAL_ITERATION,
            self.WORKFLOW_PHASE,
        }


@dataclass(frozen=True, slots=True)
class ToolPathTarget:
    """One provider-validated path relevant to instruction discovery."""

    path: Path | None
    kind: Literal["exact", "directory", "repository", "outside"]


@runtime_checkable
class PathAwareToolProvider(Protocol):
    """Optional structural path mapping implemented by local file providers."""

    def path_targets(
        self, tool_id: str, args: Mapping[str, Any]
    ) -> tuple[ToolPathTarget, ...]: ...


RUN_RUNNING = "running"
RUN_DONE = "done"
RUN_ERROR = "error"
RUN_STUCK = "stuck"
RUN_CANCELLED = "cancelled"
RUN_SUPERSEDED = "superseded"
TERMINAL_RUN_STATUSES = frozenset(
    {RUN_DONE, RUN_ERROR, RUN_STUCK, RUN_CANCELLED, RUN_SUPERSEDED}
)

AGENT_KIND_PRIMARY = "primary"
AGENT_KIND_SUBAGENT = "subagent"

STEP_MODEL = "model"
STEP_TOOL_CALL = "tool_call"
STEP_TOOL_RESULT = "tool_result"
STEP_SPAWN = "spawn"
STEP_ERROR = "error"
STEP_MODEL_REQUEST_STARTED = "model_request_started"
STEP_MODEL_RESPONSE_COMPLETED = "model_response_completed"
STEP_MODEL_RETRY = "model_retry"
STEP_MODEL_ERROR = "model_error"
STEP_MODEL_CANCELLED = "model_cancelled"
STEP_TOOL_PROPOSED = "tool_proposed"
STEP_APPROVAL_REQUESTED = "approval_requested"
STEP_APPROVAL_APPROVED = "approval_approved"
STEP_APPROVAL_DENIED = "approval_denied"
STEP_APPROVAL_REVOKED = "approval_revoked"
STEP_TOOL_EXECUTION_STARTED = "tool_execution_started"
STEP_TOOL_SUCCEEDED = "tool_succeeded"
STEP_TOOL_FAILED = "tool_failed"
STEP_TOOL_TIMED_OUT = "tool_timed_out"
STEP_TOOL_CANCELLED = "tool_cancelled"
# Fleet PR3b Task 1 (spec SS6): a steering entry delivered to a child at the
# protocol-coherent drain boundary records a step of this kind, so the step
# log shows WHEN each entry actually reached the model.
STEP_STEERING = "steering"

# Append-only agent-run lifecycle observations use dedicated storage-index
# bands. Control rows must remain below TRACE_STEP_INDEX_BASE; runtime trace
# rows and capture diagnostics use the following named bands.
TRACE_STEP_INDEX_BASE = 1_000_000
TRACE_CAPTURE_INDEX_BASE = 2_000_000
CONTROL_CAPTURE_INDEX_BASE = 3_000_000
# One control step can emit at most five trace observations (proposed,
# approval requested, approved/denied, execution started, terminal outcome),
# plus two one-time context observations per run. Keep the derived final trace
# index strictly below the capture band; owner_seq, not these indices, carries
# observation order.
MAX_RUN_CONTROL_STEPS = (TRACE_CAPTURE_INDEX_BASE - TRACE_STEP_INDEX_BASE - 3) // 5
# Lifecycle stays above every runtime/capture band.
# keeping lifecycle at 10_000_000+ prevents collisions while owner_seq carries
# the real observation order independently of this storage identity.
AGENT_LIFECYCLE_INDEX_BASE = 10_000_000
STEP_AGENT_RUN_RESERVED = "agent_run_reserved"
STEP_AGENT_RUN_CREATED = "agent_run_created"
STEP_AGENT_RUN_RESUMED = "agent_run_resumed"
STEP_AGENT_RUN_STARTED = "agent_run_started"
STEP_AGENT_RUN_COMPLETED = "agent_run_completed"
STEP_AGENT_RUN_FAILED = "agent_run_failed"
STEP_AGENT_RUN_CANCELLED = "agent_run_cancelled"
STEP_AGENT_RUN_SUPERSEDED = "agent_run_superseded"

TOOL_OUTCOME_SUCCESS = "success"
TOOL_OUTCOME_FAILED = "failed"
TOOL_OUTCOME_BLOCKED = "blocked"
TOOL_OUTCOME_TIMEOUT = "timeout"
TOOL_OUTCOME_CANCELLED = "cancelled"
ToolOutcome: TypeAlias = Literal["success", "failed", "blocked", "timeout", "cancelled"]

ToolProjectionAudience: TypeAlias = Literal["display", "log", "cycle", "continuation"]

# The two steering sources (spec SS6: "two paths, one mechanism"). The label
# the child sees is derived from the source by `format_steering_message`
# below -- prepended by the mechanism, never trusted from input.
STEERING_SOURCE_SUPERVISOR = "supervisor"
STEERING_SOURCE_USER = "user"
# TASK-28227: an active-turn redirect. Unlike the two steering sources it is
# rendered PLAIN (a real user reply, no "[Steering from ...]" wrapper) -- the
# loop branches on it before format_steering_message is ever called.
STEERING_SOURCE_REDIRECT = "redirect"
#: Cap on one steering entry's text, enforced by the producers at their own
#: boundaries (send_to_agent -- Task 2; the panel input -- Task 3). The
#: ``max_subagent_result_chars`` shape: a plain int ceiling, 4000.
MAX_STEERING_CHARS = 4000


def format_steering_message(source: str, text: str) -> str:
    """Render one steering entry exactly as the child's model will see it.

    Source labels are generated by the mechanism. A prefix forged inside
    ``text`` remains payload and cannot impersonate a sender. Peer source
    metadata carries exact child identity; peer bodies are untrusted provider
    context and the runtime omits them from step and run-log projections.

    Args:
        source: Supervisor, user, or generated ``peer:`` identity metadata.
        text: The steering message body.

    Returns:
        Labeled provider context, explicitly untrusted for peer messages.
    """
    if source.startswith("peer:"):
        # Source is coordinator-generated metadata; body remains untrusted data.
        return f"[Untrusted peer message; source {source[5:]}] {text}"
    return f"[Steering from {source}] {text}"


SPAWN_TOOL_NAME = "spawn_subagent"
FIND_TOOLS_NAME = "find_tools"
LOAD_TOOLS_NAME = "load_tools"
SKILL_FILE_TOOL_NAME = "skill_file"
INSTALL_SKILL_TOOL_NAME = "install_skill"
PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME = "prepare_managed_skill_promotion"
RUN_SKILL_SCRIPT_TOOL_NAME = "run_skill_script"
SEARCH_RUN_LOG_TOOL_NAME = "search_run_log"
# Phase 2 (run-log spec §10): the two aggregation/slicing runtime tools,
# registered exactly like SEARCH_RUN_LOG_TOOL_NAME above -- same name-
# constant + RUNTIME_TOOL_NAMES + tool_catalog schema + LoopDeps field +
# dispatch-branch + primary-agent-only-service-gate pattern. See
# agent_service.py's `log_active` gate and run_log_search.py's
# `compute_stats`/`slice_records` for the implementations these dispatch to.
RUN_LOG_STATS_TOOL_NAME = "run_log_stats"
RUN_LOG_SLICE_TOOL_NAME = "run_log_slice"
# Fleet (PR2a Task 6): the two tools a supervisor uses to manage children
# that now run CONCURRENTLY on their own threads instead of inline. Both
# are primary-only (pinned like install_skill) and both are dispatched
# IN-LOOP like spawn_subagent -- never through invoke_tool's per-call
# timeout wrapper, whose daemon thread would abandon a wait that is
# supposed to be bounded by the parent's own wall-clock instead.
WAIT_AGENTS_TOOL_NAME = "wait_agents"
CHECK_AGENTS_TOOL_NAME = "check_agents"
# Fleet steering (PR3b Task 2, spec SS6): the supervisor's producer for the
# per-child mailbox Task 1 added. Primary-only and fleet-gated like the two
# tools above, dispatched IN-LOOP like them (posting to a locked in-memory
# mailbox is instant, but the id-resolution copy lives in the service
# closure, not behind invoke_tool's daemon-thread timeout wrapper).
SEND_TO_AGENT_TOOL_NAME = "send_to_agent"
# TASK-28238 phase 2 Task 5: the headless merge/discard tools for a worktree-
# isolated child (Task 4's `isolation="worktree"` spawn). Primary-only and
# fleet-gated exactly like wait_agents/check_agents above (a worktree only
# ever exists for a fleet-launched child), and dispatched IN-LOOP beside
# them for the same reason -- both mutate the shared tree and gate on a
# user confirm callable, which does not belong behind invoke_tool's
# per-call daemon-thread timeout wrapper.
MERGE_AGENT_WORKTREE_TOOL_NAME = "merge_agent_worktree"
DISCARD_AGENT_WORKTREE_TOOL_NAME = "discard_agent_worktree"
REPORT_TO_SUPERVISOR_TOOL_NAME = "report_to_supervisor"
READ_AGENT_MESSAGES_TOOL_NAME = "read_agent_messages"
LIST_PEER_AGENTS_TOOL_NAME = "list_peer_agents"
SEND_TO_PEER_TOOL_NAME = "send_to_peer"
SCOPED_FOLDER_READ_TOOL_NAMES = frozenset({"search_external_files", "read_external_match"})
SCOPED_FOLDER_TOOL_NAMES = SCOPED_FOLDER_READ_TOOL_NAMES | {"propose_workspace_folder"}
MESSAGE_TOOL_NAMES = frozenset(
    {
        REPORT_TO_SUPERVISOR_TOOL_NAME,
        READ_AGENT_MESSAGES_TOOL_NAME,
        LIST_PEER_AGENTS_TOOL_NAME,
        SEND_TO_PEER_TOOL_NAME,
    }
)
# Chat fork/spawn (2026-09-11 spec, ADR-348): the two primary-agent tools
# for handing a parallel workstream to the user -- fork_chat copies this
# chat's active history into a new chat, new_chat starts an empty one. Each
# call lands on a user-confirmation card and the new chat opens in the
# background; schemas live in tool_catalog.py beside the other runtime tools.
FORK_CHAT_TOOL_NAME = "fork_chat"
NEW_CHAT_TOOL_NAME = "new_chat"

#: Agent-supplied title cap (chars) for a fork_chat/new_chat conversation
#: (ADR-348). Shared by the bridge closures and the controller executor so
#: confirmation and execution can never drift apart.
CHAT_CREATE_TITLE_MAX = 120
#: Per-field cap (chars) for opening_prompt / instructions payloads.
CHAT_CREATE_PAYLOAD_MAX = 20_000
RUNTIME_TOOL_NAMES = frozenset(
    {
        SPAWN_TOOL_NAME,
        FIND_TOOLS_NAME,
        LOAD_TOOLS_NAME,
        SKILL_FILE_TOOL_NAME,
        INSTALL_SKILL_TOOL_NAME,
        PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
        RUN_SKILL_SCRIPT_TOOL_NAME,
        SEARCH_RUN_LOG_TOOL_NAME,
        RUN_LOG_STATS_TOOL_NAME,
        RUN_LOG_SLICE_TOOL_NAME,
        WAIT_AGENTS_TOOL_NAME,
        CHECK_AGENTS_TOOL_NAME,
        SEND_TO_AGENT_TOOL_NAME,
        MERGE_AGENT_WORKTREE_TOOL_NAME,
        DISCARD_AGENT_WORKTREE_TOOL_NAME,
        REPORT_TO_SUPERVISOR_TOOL_NAME,
        READ_AGENT_MESSAGES_TOOL_NAME,
        LIST_PEER_AGENTS_TOOL_NAME,
        SEND_TO_PEER_TOOL_NAME,
        FORK_CHAT_TOOL_NAME,
        NEW_CHAT_TOOL_NAME,
    }
)

#: Complete-catalog schemas may use this fraction of the selected model's
#: context before the run switches to progressive discovery. This is an
#: automatic-disclosure threshold, not a ceiling on a deferred working set.
DIRECT_DISCLOSURE_CONTEXT_FRACTION = 0.10
#: One search response stays small and relevant; callers can refine and search
#: again without limiting how many catalog entries remain reachable.
FIND_TOOLS_RESULT_LIMIT = 8
LOOP_DETECTION_N = 3
#: Fence-protocol tool-result convention (`agent_runtime._append_tool_result`'s
#: fence branch: `{"role": "user", "content": f"{FENCE_TOOL_RESULT_PREFIX}
#: {call.name}: {content}"}`). Promoted to a shared constant (TASK-1272,
#: Phase 3) so `run_log_eviction`'s protocol-aware turn grouping can match
#: the exact same string rather than a re-typed copy that could silently
#: drift from the one `_append_tool_result` actually writes.
FENCE_TOOL_RESULT_PREFIX = "Tool result for "
#: Default ceiling on provider turns (STEP_MODEL steps) in one run. Stays
#: >= the default max_steps so it is provably unreachable at engine
#: defaults; it only becomes the operative limiter for a caller that raises
#: max_steps to match (see console_agent_bridge.CONSOLE_MAX_MODEL_TURNS).
DEFAULT_MAX_MODEL_TURNS = 30
# Longest tool-call cycle period the runtime detects (A->B->A->B is period 2).
MAX_LOOP_PERIOD = 4


@dataclass
class SkillFileBindings:
    """Per-run authorization + reader for the skill_file runtime tool.

    Mutable by design: seeded with the turn's admitted skill definitions;
    SkillRunner adds each spawned definition before spawn so a skill can read
    only that exact bundle. Authorization lives here, never in
    config.allowed_tools.
    """

    authorized: set[str]
    reader: Callable[[str, str], dict] | None = field(default=None, repr=False)
    definition_digests: dict[str, str] = field(default_factory=dict, repr=False)
    current_definition_digest: Callable[[str], str | None] | None = field(
        default=None, repr=False
    )

    def authorize(self, skill_name: str, definition_digest: str | None) -> None:
        """Grant one exact admitted skill definition, or fail closed."""
        digest = str(definition_digest or "")
        if not digest:
            self.revoke(skill_name)
            return
        self.definition_digests[skill_name] = digest
        self.authorized.add(skill_name)

    def revoke(self, skill_name: str) -> None:
        """Remove both the name and its exact admitted definition."""
        self.authorized.discard(skill_name)
        self.definition_digests.pop(skill_name, None)

    def read(self, skill_name: str, path: str) -> dict:
        """Revalidate the exact admitted definition before reading bytes."""
        expected = self.definition_digests.get(skill_name)
        resolver = self.current_definition_digest
        if skill_name not in self.authorized or not expected or resolver is None:
            self.revoke(skill_name)
            raise PermissionError("skill_definition_changed")
        try:
            current = resolver(skill_name)
        except Exception:  # noqa: BLE001 -- uncertainty revokes old authority
            self.revoke(skill_name)
            raise PermissionError("skill_definition_changed") from None
        if current != expected:
            self.revoke(skill_name)
            raise PermissionError("skill_definition_changed")
        if self.reader is None:
            raise RuntimeError("no reader configured")
        return self.reader(skill_name, path)


@dataclass(frozen=True)
class ToolCatalogEntry:
    """One cheap-to-list catalog row: names and one-liners only."""

    id: str
    name: str
    one_line_description: str
    source: str


@dataclass(frozen=True)
class ToolSchema:
    """A tool's full definition, loaded on demand."""

    id: str
    name: str
    description: str
    parameters: dict


#: ADR-332: cap for rationale text captured at parse time (tail-biased).
RATIONALE_CAPTURE_CAP = 500

_RATIONALE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RATIONALE_WHITESPACE = re.compile(r"\s+")


def normalize_rationale(text: object, cap: int = RATIONALE_CAPTURE_CAP) -> str:
    """Normalize model-authored advisory text for display-surface transit.

    Untrusted-content hygiene (ADR-332 §Security): strip control characters,
    collapse all whitespace to single spaces, and cap length keeping the
    TAIL (the end of a preamble is the part adjacent to the tool call; the
    head is often an unrelated answer to the user), prefixing an ellipsis
    when truncated.

    Args:
        text: Raw model-authored text of any type; non-strings degrade to "".
        cap: Maximum length of the returned string, including the ellipsis.

    Returns:
        The normalized string, at most ``cap`` characters, or "".
    """
    if not isinstance(text, str):
        return ""
    cleaned = _RATIONALE_WHITESPACE.sub(
        " ", _RATIONALE_CONTROL_CHARS.sub(" ", text)
    ).strip()
    if not cleaned:
        return ""
    if len(cleaned) > cap:
        return "\N{HORIZONTAL ELLIPSIS}" + cleaned[-(cap - 1) :]
    return cleaned


def with_preamble_rationale(
    calls: Sequence[ToolCall], preamble: str
) -> tuple[ToolCall, ...]:
    """Attach a turn's preamble text as the rationale of calls lacking one.

    The hybrid rule (ADR-332): an explicit fence ``rationale`` key wins, so
    calls that already carry a rationale pass through untouched; everything
    else (native turn text, fence preamble) fills in from ``preamble``.

    Args:
        calls: The turn's parsed tool calls.
        preamble: The model's visible text for the turn (native text or the
            fence's preceding text).

    Returns:
        Tuple of calls with preamble-derived rationale applied.
    """
    normalized = normalize_rationale(preamble)
    if not normalized:
        return tuple(calls)
    return tuple(
        call if call.rationale else replace(call, rationale=normalized)
        for call in calls
    )


@dataclass(frozen=True)
class ToolLoadSelection:
    """Side-effect-free outcome of resolving one catalog working-set request."""

    accepted: tuple[ToolSchema, ...] = ()
    omitted_for_budget: tuple[str, ...] = ()
    invalid_inputs: tuple[str, ...] = ()
    details_omitted_for_budget: bool = False


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict
    call_id: str = ""
    raw_arguments: str = ""
    #: ADR-332: the model's own stated reason for this call (explicit fence
    #: ``rationale`` key, else the turn's preamble text). Advisory display
    #: data for the approval card ONLY -- never persisted, never serialized
    #: into durable captures, never an input to any security verdict.
    rationale: str = ""


ApprovalDecision: TypeAlias = Literal["approved", "denied"]  # noqa: UP040


@dataclass(frozen=True)
class ToolReviewDecision:
    """A review verdict with optional authoritative approval provenance."""

    verdict: str
    approval_decision: ApprovalDecision | None = None


ToolReviewValue: TypeAlias = str | ToolReviewDecision  # noqa: UP040


def normalize_tool_review(value: ToolReviewValue) -> ToolReviewDecision:
    """Normalize one selected review value without inferring provenance."""
    if isinstance(value, ToolReviewDecision):
        fact = value.approval_decision
        return ToolReviewDecision(
            value.verdict, fact if fact in ("approved", "denied") else None
        )
    return ToolReviewDecision(value)


@dataclass(frozen=True)
class PluginContextOrigin:
    """Content-free host attribution for one whole plugin instruction block."""

    installation_id: str
    component_id: str
    revision: str
    byte_count: int
    allowed_tools: tuple[str, ...] | None = None


def plugin_tool_ceiling(
    messages: list[dict], eligible: tuple[str, ...]
) -> tuple[str, ...]:
    """Live package constraints only narrow the actual host catalog."""
    allowed = set(eligible)
    for row in messages:
        content = row.get("content")
        parts = (
            [content]
            if not isinstance(content, list)
            else [part.get("text") for part in content if isinstance(part, dict)]
        )
        for text in parts:
            if not isinstance(text, PluginContextText):
                continue
            for origin in text.checked_origins():
                if origin.allowed_tools is not None:
                    allowed.intersection_update(origin.allowed_tools)
    return tuple(name for name in eligible if name in allowed)


@dataclass(frozen=True)
class HookContextOrigin:
    """Host attribution for one whole hook contribution, independent of Plugins."""

    event_id: str
    handler_id: str
    byte_count: int
    package_origins: tuple[PluginContextOrigin, ...] = ()


class PluginContextText(str):
    """Live-only host attribution; JSON and transcript text contain no sidecar.

    Ordinary strings, including text resembling plugin delimiters, never acquire
    this type through parsing. Formatting must explicitly carry the origins.
    """

    def __new__(
        cls,
        text: str,
        origins: tuple[PluginContextOrigin, ...],
        hook_origins: tuple[HookContextOrigin, ...] = (),
    ) -> Self:
        instance = super().__new__(cls, text)
        instance.origins = tuple(origins)
        instance.hook_origins = tuple(hook_origins)
        instance.text_digest = hashlib.sha256(text.encode("utf-8")).digest()
        return instance

    def __getnewargs__(self) -> tuple:
        return str(self), self.origins, self.hook_origins

    def checked_hook_origins(self) -> tuple[HookContextOrigin, ...]:
        self.checked_origins()
        if any(
            not isinstance(origin, HookContextOrigin) for origin in self.hook_origins
        ):
            raise ValueError("hook_context_origin_invalid")
        return self.hook_origins

    def checked_origins(self) -> tuple[PluginContextOrigin, ...]:
        if hashlib.sha256(self.encode("utf-8")).digest() != self.text_digest:
            raise ValueError("plugin_context_text_changed")
        if any(not isinstance(origin, PluginContextOrigin) for origin in self.origins):
            raise ValueError("plugin_context_origin_invalid")
        return self.origins


def carry_plugin_context(text: str, *sources: str) -> str:
    """Carry host attribution across one explicit, whole-block assembly."""
    origins = tuple(
        origin
        for source in sources
        if isinstance(source, PluginContextText)
        for origin in source.checked_origins()
    )
    hook_origins = tuple(
        origin
        for source in sources
        if isinstance(source, PluginContextText)
        for origin in source.checked_hook_origins()
    )
    return (
        PluginContextText(text, origins, hook_origins)
        if origins or hook_origins
        else text
    )


def check_host_context(messages: list[dict], *, strip: bool = True) -> list[dict]:
    """Validate whole attributed blocks on the exact text/multimodal send."""
    from collections import Counter

    total = 0
    event_bytes: Counter[str] = Counter()

    def checked(content):
        nonlocal total
        if not isinstance(content, PluginContextText):
            return content
        packages = Counter(content.checked_origins())
        for origin in content.checked_hook_origins():
            if (
                not origin.event_id
                or not origin.handler_id
                or not 0 <= origin.byte_count <= 4096
            ):
                raise ValueError("hook_context_block_too_large")
            total += origin.byte_count
            event_bytes[origin.event_id] += origin.byte_count
            for package in origin.package_origins:
                if (
                    not isinstance(package, PluginContextOrigin)
                    or packages[package] <= 0
                ):
                    raise ValueError("hook_context_package_origin_invalid")
                packages[package] -= 1
        for origin, count in packages.items():
            if not 0 <= origin.byte_count <= 8192:
                raise ValueError("plugin_context_block_too_large")
            total += origin.byte_count * count
        return str(content) if strip else content

    result = []
    for row in messages:
        content = row.get("content")
        if isinstance(content, PluginContextText):
            row = {**row, "content": checked(content)}
        elif isinstance(content, list):
            row = {
                **row,
                "content": [
                    (
                        {**part, "text": checked(part["text"])}
                        if isinstance(part, dict)
                        and part.get("type") == "text"
                        and "text" in part
                        else part
                    )
                    for part in content
                ],
            }
        result.append(row)
    if any(size > 16384 for size in event_bytes.values()):
        raise ValueError("hook_context_event_too_large")
    if total > 32768:
        raise ValueError("plugin_context_send_too_large")
    return result


class RunTerminationReason(str, Enum):
    DONE = "done"
    CANCELLED = "cancelled"
    STUCK = "stuck"
    STEP_LIMIT = "step_limit"
    MODEL_TURN_LIMIT = "model_turn_limit"
    WALL_LIMIT = "wall_limit"
    TOKEN_LIMIT = "token_limit"
    AUTOMATIC_LIMIT = "automatic_limit"
    PERMISSION_REFUSED = "permission_refused"
    AUTHORITY_CHANGED = "authority_changed"
    UNKNOWN_EFFECT = "unknown_effect"
    PRE_EFFECT_RATE_LIMIT = "pre_effect_rate_limit"
    PRE_EFFECT_PERMANENT = "pre_effect_permanent"
    PREFLIGHT_REFUSED = "preflight_refused"
    CLEANUP_UNPROVEN = "cleanup_unproven"
    #: TASK-33620.1.12: the global emergency stop held the run's tool calls.
    EMERGENCY_STOP = "emergency_stop"
    #: TASK-48402 review round 13: a reply ended inside a call it never finished.
    REPLY_CUT_OFF = "reply_cut_off"



CHILD_EXECUTION_STARTED: ContextVar[Callable[[], None] | None] = ContextVar(
    "agent_child_execution_started", default=None
)


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str = ""
    error: str = ""
    # Optional refusal provenance lets the runtime distinguish a permission
    # block from an ordinary failed dispatch without interpreting payload text.
    outcome: ToolOutcome | None = None
    # Fields added after ``outcome`` are keyword-only, so a new one never shifts
    # a subclass's own positional fields (test_denial_provenance.py).
    # Host dispatch ownership, never inferred from a remote result body.
    dispatch_state: Literal["not_started", "settled", "uncertain"] | None = field(
        default=None, kw_only=True
    )
    approval_decision: ApprovalDecision | None = field(default=None, kw_only=True)
    termination_reason: RunTerminationReason | None = field(default=None, kw_only=True)

    @classmethod
    def blocked(
        cls, error: str, *, approval_decision: ApprovalDecision | None = None
    ) -> ToolResult:
        """Return a permission/policy refusal with structured provenance.

        Args:
            error: User-visible refusal reason.
            approval_decision: Optional authoritative approval fact supplied by
                the review owner. This metadata never grants permission.

        Returns:
            A failed tool result explicitly classified as blocked.
        """
        return cls(
            ok=False,
            error=error,
            outcome=TOOL_OUTCOME_BLOCKED,
            approval_decision=approval_decision,
            dispatch_state="not_started",
        )


@dataclass(frozen=True)
class ToolRecordProjection:
    """One content boundary's immutable view of a tool call and result.

    ``arguments`` is a detached, read-only mapping.  Providers may replace it
    with content-free metadata for sensitive tools; ordinary providers receive
    the compatibility projection from :func:`default_tool_record_projection`.
    """

    arguments: Mapping[str, object] = field(default_factory=dict)
    content: str = ""
    error: str = ""
    ok: bool | None = None
    error_category: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", MappingProxyType(dict(self.arguments)))


def default_tool_record_projection(
    call: ToolCall, result: ToolResult | None
) -> ToolRecordProjection:
    """Return the byte-compatible projection for providers without a hook."""
    return ToolRecordProjection(
        arguments=call.args,
        content=result.content if result is not None else "",
        error=result.error if result is not None else "",
        ok=result.ok if result is not None else None,
    )


def failed_tool_record_projection(
    call: ToolCall, result: ToolResult | None, error_category: str
) -> ToolRecordProjection:
    """Return bounded metadata when an audience projection cannot run."""
    category = error_category[:64] or "ProjectionError"
    message = f"Tool record projection failed ({category})."
    return ToolRecordProjection(
        arguments={
            "tool_name": call.name[:128],
            "call_id": call.call_id[:128],
            "success": bool(result.ok) if result is not None else False,
            "error_category": category,
        },
        content=message,
        error=message,
        ok=result.ok if result is not None else False,
        error_category=category,
    )


class SpawnAdmissionReplay(ToolResult):
    """An existing accepted launch receipt; no new child was dispatched."""


class SpawnAdmissionRefusal(ToolResult):
    """A spawn refused before child execution; it consumes no spawn allowance."""


@dataclass(frozen=True)
class ContinuationEventContext:
    """Durable owner and run identity for one continuation lineage."""

    owner_message_id: str | None
    run_id: str
    agent_kind: Literal["primary", "subagent", "fleet"]
    durability: Literal["persistent", "ephemeral"]


@dataclass(frozen=True)
class ToolBatchReady:
    """A complete canonical call batch is ready for durable creation/update."""

    context: ContinuationEventContext
    checkpoint: ProviderContinuationCheckpoint
    expected_checkpoint_revision: int | None


@dataclass(frozen=True)
class ToolCallExecuting:
    """One call is about to cross its dispatch boundary."""

    context: ContinuationEventContext
    call_id: str
    expected_checkpoint_revision: int


@dataclass(frozen=True)
class ToolCallFinished:
    """One exact provider-bound result is ready for durable storage."""

    context: ContinuationEventContext
    call_id: str
    expected_checkpoint_revision: int
    target_state: Literal["completed", "failed"]
    result: ContinuationResult


@dataclass(frozen=True)
class FinalContinuation:
    """A tool-free final answer and complete checkpoint are ready together."""

    context: ContinuationEventContext
    checkpoint: ProviderContinuationCheckpoint
    expected_checkpoint_revision: int | None
    assistant_content: str


ProviderContinuationEvent: TypeAlias = (
    ToolBatchReady | ToolCallExecuting | ToolCallFinished | FinalContinuation
)


@dataclass(frozen=True)
class ModelTurn:
    """One provider response: raw text plus any native tool calls.

    ``assistant_message`` carries the provider-shaped assistant message for
    native tool-call turns (content plus the raw ``tool_calls`` array,
    echoed verbatim into history so the follow-up ``role="tool"`` results
    pair with their calls by id). Either protocol may attach an ephemeral
    canonical thinking envelope; final assistant echoes retain that ownership
    for in-memory child continuation. ``offered_tool_names`` names every tool
    the request offered (``None`` when unknown, as for a restored batch); the
    loop answers a call on a request that offered none (TASK-47849).
    ``synthetic_text`` marks text that is only the gateway's fallback copy.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    assistant_message: dict | None = None
    tokens: int = 0
    provider_continuation: ProviderContinuationCheckpoint | None = None
    offered_tool_names: frozenset[str] | None = None
    synthetic_text: bool = False


DEFAULT_DENIAL_CIRCUIT_BREAKER_LIMIT = 3


def coerce_denial_circuit_breaker_limit(value: object) -> int:
    """Resolve the per-run denial limit without accepting bools or numerics."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isascii() and stripped.isdigit():
            try:
                return int(stripped)
            except ValueError:
                pass
    return DEFAULT_DENIAL_CIRCUIT_BREAKER_LIMIT


@dataclass(frozen=True)
class RunBudget:
    """Caps bounding one agent run: steps, wall-clock, sub-agents, and
    (task-244) model-turn count.

    ``max_model_turns`` counts ``STEP_MODEL`` steps and is checked in
    ``agent_runtime.run_agent_loop`` immediately after the step-budget
    check. At the defaults below it EXCEEDS ``max_steps``, which makes it
    provably unreachable *at engine defaults*: every model turn appends at
    least one step (the ``STEP_MODEL`` step itself), so with
    ``max_model_turns >= max_steps`` the step-budget check always fires
    first — engine-default behavior stays byte-identical to the
    pre-task-244 loop. The cap only becomes the operative limiter for a
    caller that also raises ``max_steps`` (the Console bridge does; see
    ``console_agent_bridge.CONSOLE_RUN_BUDGET``).
    """

    max_steps: int = 8
    max_wall_seconds: float = 240.0
    max_subagents: int = 2
    max_subagent_result_chars: int = 4000
    # Ceiling on how much of ONE tool result enters conversation history.
    # Enforced at the history-append seam (agent_runtime), NOT per tool, so
    # built-in, MCP, and skill results are all bounded by the same rule.
    # Derived from max_subagent_result_chars (4000): four times a whole
    # sub-agent result is generous for a single call while keeping a
    # 30-turn run tractable. 0 = unlimited, restoring pre-cap behaviour.
    max_tool_result_chars: int = 16000
    # Primary provider-call limiter (task-244): counts STEP_MODEL turns.
    # Raised 8 -> 20, then 20 -> 30, so an agent gets ~30 tool-calling
    # rounds per user message. It stays >= max_steps at engine defaults, so
    # it remains provably unreachable here (every model turn appends >=1
    # step, so the step check fires first) — engine-default behavior is
    # unchanged. It bites only where max_steps is raised to match; the
    # Console bridge sizes both together (CONSOLE_RUN_BUDGET).
    max_model_turns: int = DEFAULT_MAX_MODEL_TURNS
    # task-326: cumulative prompt+completion token spend ceiling for one run.
    # 0 = unlimited (default), keeping existing runs byte-identical. This is a
    # SPEND ceiling (the growing prompt is re-sent each call), not a window size.
    max_total_tokens: int = 0
    # task-327: per-tool-call EXECUTION-time ceiling. A single
    # custom/blocking tool provider must not be able to wedge a
    # cooperative-cancel run forever. 0 = unlimited (opt-out). Enforced in
    # agent_service's impure seam (the pure runtime stays timeout-free).
    # MCP tools DO flow through this same wrapper (MCPToolProvider is
    # registered into the same per-run ToolCatalogRegistry as builtins),
    # so the default sits above MCP's own execution worst case: up to 65s
    # to execute (`_tool_call_timeout() = 60.0` in
    # `MCP/unified_control_plane_service.py` plus
    # `_RESULT_WAIT_SLACK_SECONDS = 5.0` in `Agents/mcp_tool_provider.py`).
    # ADR-314: time spent waiting on a HUMAN decision no longer counts --
    # the wrapper's deadline pauses while `Agents.human_input_wait` marks
    # the run (approval card / skill confirms; their default is no
    # auto-deny at all), superseding the old requirement that the approval
    # timeout stay strictly below this ceiling. `[mcp]
    # tool_call_timeout_seconds` is still user-tunable: raising it past
    # this default can still reopen the double-execution window (the
    # wrapper reporting "timed out" for a call that later really executes
    # on its abandoned thread -- see `_call_with_timeout`'s docstring).
    max_tool_call_seconds: float = 300.0
    #: TASK-25901: how many times a TRANSIENT model failure may be retried
    #: inside the loop before the run gives up. 0 reproduces the pre-retry
    #: behaviour exactly (raise on the first failure). Terminal errors ignore
    #: this entirely -- they are never retried at any setting.
    max_model_retries: int = 2
    #: TASK-26001: fraction of any budget dimension at which the model is told
    #: once to start wrapping up. The notice rides the newest tool result --
    #: never a synthetic user turn -- so the prompt-cache prefix stays intact.
    budget_warning_fraction: float = 0.8
    denial_circuit_breaker_limit: int = DEFAULT_DENIAL_CIRCUIT_BREAKER_LIMIT

    def __post_init__(self) -> None:
        if self.max_steps > MAX_RUN_CONTROL_STEPS:
            raise ValueError(
                f"max_steps must be <= {MAX_RUN_CONTROL_STEPS} to preserve "
                "agent trace storage bands"
            )
        object.__setattr__(
            self,
            "denial_circuit_breaker_limit",
            coerce_denial_circuit_breaker_limit(self.denial_circuit_breaker_limit),
        )


#: Fleet spec §4: validation caps for user-authored agent definitions.
#: description rides the spawn tool's schema (re-sent every fence-model
#: turn); instructions ride every child model turn — both caps are cost
#: controls, not polish.
AGENT_DEFINITION_NAME_PATTERN = r"^[a-z][a-z0-9-]{0,63}$"
AGENT_DEFINITION_RESERVED_NAMES = frozenset({"general", "subagent"})
AGENT_DEFINITION_DESCRIPTION_MAX_CHARS = 200
AGENT_DEFINITION_INSTRUCTIONS_MAX_CHARS = 16_000


@dataclass(frozen=True)
class AgentDefinition:
    """A named, user-authored sub-agent template (fleet spec §4).

    ``instructions`` are APPENDED to the internal ``agents.subagent_system``
    prompt at spawn time — never a replacement (the base prompt is an
    identity contract: console_agent_bridge detects sub-agent turns by
    prefix-matching it). ``tool_allowlist`` only ever narrows the child's
    inherited allow-list (intersection, never union); empty means inherit.
    ``model`` overrides the parent's model on the preset's ``provider``
    endpoint (ADR-344): ``provider`` is "" (inherit the parent's endpoint —
    the legacy behavior), a bare provider id, or a ``custom-ep:<slug>``
    registry id; ``model`` without ``provider`` keeps the legacy
    same-endpoint behavior, and empty ``model`` means inherit the model.
    ``params`` are the role-owned top layer of the child's sampling stack —
    sorted ``(name, value)`` pairs; empty means the preset adds nothing.
    """

    name: str
    description: str = ""
    instructions: str = ""
    tool_allowlist: tuple[str, ...] = ()
    model: str = ""
    enabled: bool = True
    max_wall_seconds: float | None = None
    provider: str = ""
    params: tuple[tuple[str, object], ...] = ()
    fallback_models: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class FirstRequestSchemaPlan:
    """Pure disclosure/runtime-schema plan for a primary first request."""

    active_schemas: tuple[ToolSchema, ...]
    runtime_schemas: tuple[ToolSchema, ...]
    offer_find_load: bool
    log_active: bool
    system_prompt: str
    agent_definitions: tuple[AgentDefinition, ...] | None = None
    fleet_max_live: int | None = None
    request_fits: bool = True
    # Compact disclosure keeps this ceiling through all request additions.
    schema_input_budget_tokens: int | None = None
    # TASK-34100.5.3.1 (ADR-104, 2026-12-11): full mode's last rung -- plain
    # chat's light set, runtime-free, before the tool-less request. Dispatch
    # and the meter read it to narrow the run exactly as light mode's.
    light_fallback: bool = False


def validate_agent_definition(defn: AgentDefinition) -> list[str]:
    """Return validation errors for ``defn``; empty list means valid."""
    errors: list[str] = []
    if not re.fullmatch(AGENT_DEFINITION_NAME_PATTERN, defn.name or ""):
        errors.append(
            "name must be a lowercase slug (a-z, 0-9, hyphens; starts with "
            "a letter; max 64 chars)"
        )
    if defn.name in AGENT_DEFINITION_RESERVED_NAMES:
        errors.append(f"name '{defn.name}' is reserved")
    if len(defn.description) > AGENT_DEFINITION_DESCRIPTION_MAX_CHARS:
        errors.append(
            f"description exceeds {AGENT_DEFINITION_DESCRIPTION_MAX_CHARS} chars"
        )
    if "\n" in defn.description:
        # build_spawn_schema renders description into a "- name — desc"
        # roster line (Agents/tool_catalog.py); an embedded newline could
        # forge extra roster lines the supervisor reads as real entries.
        errors.append("description must be a single line")
    if not defn.instructions.strip():
        errors.append("instructions must not be empty")
    if len(defn.instructions) > AGENT_DEFINITION_INSTRUCTIONS_MAX_CHARS:
        errors.append(
            f"instructions exceed {AGENT_DEFINITION_INSTRUCTIONS_MAX_CHARS} chars"
        )
    cap = defn.max_wall_seconds
    if cap is not None:
        valid_cap = isinstance(cap, (int, float)) and not isinstance(cap, bool)
        if valid_cap:
            try:
                valid_cap = math.isfinite(cap) and cap > 0
            except (OverflowError, TypeError, ValueError):
                valid_cap = False
        if not valid_cap:
            errors.append("max_wall_seconds must be a finite positive number")
    errors.extend(_validate_agent_provider(defn.provider))
    errors.extend(validate_fallback_models(defn.fallback_models))
    errors.extend(validate_sampling_params(params_to_dict(defn.params)))
    return errors


MAX_PRESET_FALLBACK_MODELS = 8


def _validate_agent_provider(provider: str) -> list[str]:
    errors: list[str] = []
    if provider:
        if provider.startswith("custom-ep:"):
            # Lazy: keeps Agents/ -> Chat/ edges out of module import time.
            from tldw_chatbook.Chat.custom_endpoint_registry import (
                SLUG_PATTERN,
                split_custom_endpoint_id,
            )

            slug = split_custom_endpoint_id(provider)
            if slug is None or not SLUG_PATTERN.fullmatch(slug):
                errors.append("provider custom-ep id has an invalid slug")
        else:
            from tldw_chatbook.Chat.console_provider_support import (
                supported_console_provider_readiness_keys,
            )
            from tldw_chatbook.Chat.provider_readiness import provider_config_key

            if provider_config_key(provider) not in set(
                supported_console_provider_readiness_keys()
            ):
                errors.append(f"provider '{provider}' is not a known provider id")
    return errors


def validate_fallback_models(pairs: object) -> list[str]:
    """Validate a finite ordered list of explicit provider/model pairs."""
    if not isinstance(pairs, (tuple, list)) or len(pairs) > MAX_PRESET_FALLBACK_MODELS:
        return [
            f"fallback_models must be a list of at most {MAX_PRESET_FALLBACK_MODELS} pairs"
        ]
    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for pair in pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
                or any(ord(c) < 32 for c in value)
                or len(value) > 256
                for value in pair
            )
        ):
            errors.append(
                "fallback_models entries must be explicit provider/model pairs"
            )
            continue
        provider, model = pair
        errors.extend(_validate_agent_provider(provider))
        key = (provider.lower(), model)
        if key in seen:
            errors.append("fallback_models must not contain duplicate targets")
        seen.add(key)
    return errors


def compose_agent_instructions(
    definition: AgentDefinition,
    system_prompt: str,
    allowed_tools: tuple[str, ...],
) -> tuple[str, tuple[str, ...], tuple[dict, ...]]:
    """Keep managed material in its attributed user lane; narrow tools only."""
    owned = isinstance(definition.instructions, PluginContextText)
    if definition.tool_allowlist or owned:
        wanted = frozenset(definition.tool_allowlist)
        allowed_tools = tuple(name for name in allowed_tools if name in wanted)
    if owned:
        rows = ({"role": "user", "content": definition.instructions},)
        check_host_context(list(rows), strip=False)
        return system_prompt, allowed_tools, rows
    return system_prompt + "\n\n" + definition.instructions, allowed_tools, ()


def definition_fingerprint(defn: AgentDefinition) -> str:
    """16-hex-char content hash of the fields that shape a child run.

    Covers instructions, tool allow-list, model, an optional wall cap, plus
    provider/params WHEN SET (spec §4, ADR-344) — the audit identity of what
    actually ran. Description/enabled are presentation. The conditional
    inclusion keeps a legacy provider-less/params-less preset's payload
    byte-identical to its pre-ADR-344 shape, so fingerprints persisted on
    existing run rows stay comparable.
    """
    payload_dict = {
        "instructions": defn.instructions,
        "tool_allowlist": sorted(defn.tool_allowlist),
        "model": defn.model,
    }
    if defn.max_wall_seconds is not None:
        payload_dict["max_wall_seconds"] = float(defn.max_wall_seconds)
    if defn.provider:
        payload_dict["provider"] = defn.provider
    if defn.params:
        payload_dict["params"] = [list(pair) for pair in defn.params]
    if defn.fallback_models:
        payload_dict["fallback_models"] = [list(pair) for pair in defn.fallback_models]
    payload = json.dumps(payload_dict, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def definition_from_row(row: dict) -> AgentDefinition:
    """Build an ``AgentDefinition`` from an ``agent_definitions`` DB row
    (``tool_allowlist`` already JSON-decoded to a list and ``params`` to a
    dict by the DB layer)."""
    return AgentDefinition(
        name=row["name"],
        description=row["description"],
        instructions=row["instructions"],
        tool_allowlist=tuple(row["tool_allowlist"]),
        model=row["model"],
        enabled=bool(row["enabled"]),
        max_wall_seconds=row.get("max_wall_seconds"),
        provider=row.get("provider", ""),
        params=params_to_tuple(row.get("params", {})),
        fallback_models=tuple(tuple(pair) for pair in row.get("fallback_models", ())),
    )


@dataclass(frozen=True)
class ConsoleActivityReceiptPage:
    """One bounded keyset page of current unseen activity receipts."""

    rows: tuple[dict[str, Any], ...]
    next_cursor: tuple[str, str] | None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[dict[str, Any], ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> dict[str, Any] | tuple[dict[str, Any], ...]:
        return self.rows[index]


def _canonical_step_payload(index: int, payload: dict) -> str:
    """Validate and serialize one explicit-index step before locking SQLite."""
    if type(index) is not int:
        raise TypeError("step index must be an int")
    if index < 0:
        raise ValueError("step index must be non-negative")
    if not isinstance(payload, dict):
        raise TypeError("step payload must be a dict")
    if "index" not in payload:
        raise ValueError("step payload must include index")
    payload_index = payload["index"]
    if type(payload_index) is not int:
        raise TypeError("step payload index must be an int")
    if payload_index != index:
        raise ValueError("step payload index must match sequence index")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@dataclass
class AgentStep:
    index: int
    kind: str
    summary: str = ""
    tool_name: str = ""
    args: dict | None = None
    result: str = ""
    created_at: str = ""
    # Optional for backward compatibility with persisted steps written before
    # tool outcomes were structured. Only meaningful on STEP_TOOL_RESULT.
    tool_outcome: ToolOutcome | None = None
    status: str = ""
    parent_event_id: str | None = None
    source_event_id: str | None = None
    replacement_event_id: str | None = None
    field_states: dict[str, str] = field(default_factory=dict)
    sensitivity: str = ""
    # Trace-v2 envelope fields. ``index`` remains the legacy control-step
    # identity; owner_seq is the observation order across control + lifecycle.
    owner_seq: int | None = None
    call_id: str = ""
    parent_step_index: int | None = None
    source_step_index: int | None = None


@dataclass(frozen=True)
class AgentConfig:
    """One run's model, prompt, tool allow-list and budget.

    Attributes:
        model: The model id handed to ``chat_api_call``.
        system_prompt: The run's system prompt, before any protocol or
            run-log section the service appends.
        allowed_tools: **The CATALOG allow-list — it does not govern the
            runtime tools.** TASK-16788 recorded this deliberately rather
            than "fixing" it; the contract is:

            *What it governs.* Every name reached through the tool
            CATALOG (``ToolCatalogRegistry``: builtins, local tools,
            Library tools, MCP tools, skill tools). ``AgentService.
            _run_one`` filters the initial disclosure by it (Q7(a)), the
            ``find_tools`` and ``load_schemas`` closures re-filter by it
            (Q7(b)/(c)), and ``_make_invoke_tool``'s ``invoke_tool``
            refuses a call whose name is outside it. An empty tuple
            therefore means "no catalog tool at all", disclosed or
            callable.

            *What it does NOT govern.* The runtime tools --
            ``RUNTIME_TOOL_NAMES`` above: ``spawn_subagent``,
            ``wait_agents``/``check_agents``/``send_to_agent``,
            ``find_tools``/
            ``load_tools``, ``skill_file``, ``install_skill``,
            ``run_skill_script``, and ``search_run_log``/
            ``run_log_stats``/``run_log_slice``. These are not catalog
            entries; ``_run_one`` appends their schemas to
            ``runtime_schemas`` AFTER the allow-list filter, each under
            its OWN gate (``max_subagents > 0``; a live fleet; the
            progressive-disclosure ``offer_find_load``; authorized skill
            bindings; the primary-only ``install_skill`` wiring; the
            run-script wiring; ``log_active`` = primary + an active run-log
            writer + something else already disclosed). So a run with an
            EMPTY allow-list is still offered whichever runtime tools its
            own gates admit -- pinned by ``Tests/Agents/
            test_run_log_service_wiring.py::
            test_run_log_tools_are_offered_under_an_empty_allow_list``.

            *Why calls are not caught later.* ``run_agent_loop`` dispatches
            each runtime name in its own dedicated ``elif`` branch BEFORE
            the generic ``deps.invoke_tool`` fallback, so ``invoke_tool``'s
            allow-list check never sees a runtime call the loop is WIRED for
            (8 of the 11 branches are guarded by their dep being
            non-None: an unwired runtime name -- e.g. a sub-agent's
            search_run_log -- falls through to the catalog fallback
            and is refused there). The
            one exception is ``spawn_subagent``, whose branch re-checks
            ``config.allowed_tools`` itself and refuses before dispatch
            (Q6) -- the rest are governed only by their gates and by the
            permission layer.

            *Consequence for callers.* An embedder that narrows
            ``allowed_tools`` to isolate an experiment's tool set does NOT
            get an exhaustive restriction: the run-log tools in particular
            can still consume agent steps. That confound is recorded in
            ``Docs/superpowers/qa/2026-08-15-rag-agentic-expansion/
            report.md`` (TASK-16174's oracle run, whose tool-OFF arm ended
            question q3 ``stuck`` on run-log calls). To hold a runtime tool
            out of a run, close its own gate (e.g. ``max_subagents=0``,
            or leave the run-log writer inactive) rather than the
            allow-list.
        budget: This run's caps (see ``RunBudget``).
        native_tools: Whether to use provider-native tool-calling when the
            endpoint supports it; ``False`` forces the fence protocol.
        workspace_context_note: Optional environment note appended to the
            system prompt each turn when the run is bound to a NON-default
            workspace (built by ``workspace_file_roots.workspace_context_note``
            with launch-relative, never absolute, paths). Empty for the default
            workspace, so the common case adds nothing. Carried on the config
            so it propagates verbatim onto spawned sub-agents' configs.
        personal_context_block: Immutable, already-authorized user-owned data
            block appended to every model request in this run tree. Empty by
            default so existing request bytes are unchanged.
        response_reserve_tokens: Non-negative output-token capacity excluded
            from project-instruction input admission.
        base_url: The resolved request-pinned endpoint override handed to
            ``chat_api_call`` (ADR-344 spawn routing); ``None`` for a
            primary and for children inheriting a built-in provider.
        sampling_params: The resolved target's own sampling/API params as
            ``(key, value)`` pairs (keys from
            ``Provider_Contract.sampling_params.KNOWN_SAMPLING_PARAM_KEYS``), applied to
            this run's model calls; empty for a primary. A child NEVER
            inherits its parent's params — these come from the resolver's
            six-layer stack for the child's own provider.
    """

    model: str
    system_prompt: str
    allowed_tools: tuple[str, ...] = ()
    budget: RunBudget = field(default_factory=RunBudget)
    native_tools: bool = True
    reasoning_replay: ReasoningReplayPolicy | None = None
    review_binding: ReviewRunBinding | None = field(default=None, kw_only=True)
    workspace_context_note: str = ""
    personal_context_block: str = ""
    response_reserve_tokens: int = 2048
    # ADR-344 (TASK-32477 Task 6): the spawn resolver's target for THIS run.
    # Both stay empty for a primary; ``AgentRunTools.spawn`` fills
    # them on a child's config from the resolved SpawnTarget.
    base_url: str | None = field(default=None, kw_only=True)
    sampling_params: tuple[tuple[str, object], ...] = field(default=(), kw_only=True)
    execution_provider: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if self.response_reserve_tokens < 0:
            raise ValueError("response_reserve_tokens must be non-negative")
        if isinstance(self.disabled_runtime_tools, (str, bytes)):
            raise TypeError(
                "disabled_runtime_tools must be a collection of runtime tool names, not str or bytes"
            )
        if type(self.disabled_runtime_tools) is not frozenset:
            object.__setattr__(
                self,
                "disabled_runtime_tools",
                frozenset(str(name) for name in self.disabled_runtime_tools),
            )

    #: TASK-26002: the provider this run is talking to, so the loop can name
    #: it when reporting a provider-level fault. Defaults empty: the loop is
    #: pure and must not require it, and an unset value simply reads as
    #: "unknown provider" in the message.
    provider: str = ""
    #: ADR-110: ordered provider fallback chain, consulted only after retry
    #: is exhausted or on a credit/quota-terminal class. Empty means no
    #: fallback and no projection code runs at all.
    fallback_providers: tuple[str, ...] = ()
    preset_fallback_targets: tuple[FallbackCandidate, ...] = field(
        default=(), kw_only=True
    )
    #: Per-session narrow-only disabled runtime tool names (excluding
    #: ``find_tools`` / ``load_tools``). Gated in schema construction and
    #: at ``SPECIAL_TOOL_HANDLERS`` pre-dispatch.
    disabled_runtime_tools: frozenset[str] = field(
        default_factory=frozenset, kw_only=True
    )


@dataclass(frozen=True, slots=True)
class ContextOverflowFacts:
    """What a ``ContextBudgetExceeded`` refusal compared (TASK-47846).

    PR #4319 review: the outcome kept the exception itself, whose traceback
    pinned the request payload's frames; the Console needs only these.
    """

    cause: str
    used: int | None
    available: int | None
    window_tokens: int | None


@dataclass
class RunOutcome:
    status: str
    steps: list[AgentStep]
    final_text: str = ""
    subagents_spawned: int = 0
    total_tokens: int = 0
    # PR3b Task 4 (finished-agent continuation, spec SS6): the run's
    # message history sliced at the last protocol-coherent drain boundary
    # (``run_agent_loop``'s ``coherent_len``), plus -- on RUN_DONE only --
    # the final assistant text the done-return excludes. By construction
    # this can never end inside a split native ``tool_calls`` <->
    # ``role:"tool"`` batch (the mid-batch cancel/cycle-stuck returns
    # slice the whole in-flight batch away), so it is safe to seed a
    # resumed child's first provider call with. IN-MEMORY ONLY: the
    # coordinator's retention store reads it off the outcome;
    # ``AgentService._persist`` never writes it to the database.
    final_messages: list[dict] | None = None
    termination_reason: RunTerminationReason | None = None
    denial_count: int = 0
    # ADR-211: current gateway-sanitized UI copy, never diagnostic persistence.
    console_copy: str | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    # TASK-33621.11: the failure was the provider refusing the image input
    # (``is_image_input_rejection``); transient UI data like console_copy.
    console_image_rejection: bool = field(
        default=False, repr=False, compare=False, kw_only=True
    )
    # TASK-47846: what the ``ContextBudgetExceeded`` that refused a request
    # compared; the Console words it from that, as for console_copy.
    console_context_overflow: ContextOverflowFacts | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    # TASK-47849 review round 2: final_text is an answer kept from an earlier
    # turn, not the fallback copy the last turn streamed.
    console_replace_stream: bool = field(
        default=False, repr=False, compare=False, kw_only=True
    )

    @property
    def stuck_reason(self) -> str:
        """Why a stuck child stopped, for its parent model, or '' (TASK-48402
        review rounds 12-13): its last error summary without the Console's
        lead-in or advice for the user, and with what to do for a cut-off."""
        if self.status != RUN_STUCK:
            return ""
        errors = (s.summary for s in reversed(self.steps) if s.kind == STEP_ERROR)
        reason = next((summary for summary in errors if summary), "")
        reason = reason.removeprefix("Agent stopped: ")
        for tail in _USER_ONLY_TAILS:
            reason = reason.removesuffix(tail)
        if self.termination_reason is RunTerminationReason.REPLY_CUT_OFF:
            reason += "; split the task into smaller sub-tasks"
        return reason


#: Closing advice in agent_runtime's stop summaries that only the user can act
#: on, so a parent model is not sent it. The runtime builds its emergency-stop
#: and denial-breaker summaries from these, so the two cannot drift apart.
EMERGENCY_STOP_USER_TAIL = " Send again once the stop is cleared."
DENIAL_USER_TAIL = " Review the denial reasons or rephrase, then retry."
_USER_ONLY_TAILS = (EMERGENCY_STOP_USER_TAIL, DENIAL_USER_TAIL)


class ContextBudgetExceeded(RuntimeError):
    """A run's next request was refused by its context budget check.

    TASK-47846 review: ``cause`` says which check refused it, so the Console
    blames the window only when the comparison itself failed.

    Attributes:
        cause: ``"over_budget"`` (``used`` > ``available``),
            ``"count_failed"`` (the request's tokens could not be counted) or
            ``"invalid_limit"`` (no usable window, reserve or input ceiling).
        used: The request's tokens, for ``"over_budget"``.
        available: The input tokens it was compared with.
        window_tokens: The model limit behind ``available``, or None when
            the first-request plan's input ceiling was the smaller one.
    """

    def __init__(
        self,
        message: str,
        *,
        cause: str = "over_budget",
        used: int | None = None,
        available: int | None = None,
        window_tokens: int | None = None,
    ) -> None:
        super().__init__(message)
        self.cause = cause
        self.used = used
        self.available = available
        self.window_tokens = window_tokens


def clamp_child_budget(child: RunBudget, parent_remaining_seconds: float) -> RunBudget:
    """Clamp a TURN-SCOPED/INLINE sub-agent's budget so it cannot outlive its parent.

    Scope, stated explicitly (PR3a-1 Task 5 review, Defect 1): this is
    NOT a system-wide "a child can never outlive its parent" invariant --
    that claim is false of this system since PR3a-1 Task 2 let a threaded
    child survive past `_settle_fleet`. This function's real, current
    scope is production's call site for exactly ONE spawn path: a
    turn-scoped or explicitly ``inline=True`` child, which blocks the
    parent inside ``AgentService.spawn`` and has no `_settle_fleet` to
    bound it externally (``spawn``'s own branch on
    ``fleet is None or inline`` -- the identical predicate its dispatch
    below tests). A THREADED, non-inline child -- the one kind that can
    actually survive past `_settle_fleet` -- never reaches this function;
    it goes through ``contain_child_budget`` below instead, which has its
    own independent ceiling and makes no parent-outlive-proof claim at
    all.

    (An earlier draft of this docstring said this function was "no
    longer production's call site" -- that was true only briefly, for a
    version of Task 5 that applied `contain_child_budget` unconditionally
    and broke the turn-scoped/inline path's own byte-identical-behaviour
    guarantee. Corrected: this function IS still production's call site,
    for the turn-scoped/inline half of `spawn`'s branch.)

    Sub-agents deliberately INHERIT ``max_model_turns`` and ``max_steps``
    rather than being clamped down (operator decision, 2026-07-25, first
    taken when the Console cap was raised 8 -> 20 and re-confirmed when it
    went 20 -> 30). A child therefore gets the same round budget as its
    parent, so one Console message can reach
    ``max_model_turns * (1 + max_subagents)`` provider turns in the worst
    case — 90 at the Console's current 30/2. For a child THIS FUNCTION
    bounds (turn-scoped/inline only), that worst case is bounded in TIME
    by the wall-clock clamp below (such a child can never outlive its
    parent's remaining budget) -- but that TIME bound does NOT hold for a
    threaded survivor candidate, which is bounded by
    ``contain_child_budget``'s own independent ceiling instead (see that
    function's docstring for the resulting worst-case aggregate).
    ``max_total_tokens`` is passed through UNCHANGED below, not divided
    among children, so it bounds each run's OWN spend independently, not
    the aggregate: the parent and each of up to ``max_subagents`` children
    can each spend up to that ceiling, for a real worst-case aggregate of
    roughly ``(1 + max_subagents)x`` it — not a value it bounds directly
    (the Console sets it non-zero for exactly this containment reason
    regardless — see ``console_agent_bridge.CONSOLE_MAX_TOTAL_TOKENS`` for
    its concrete numbers). Do not "fix" this by clamping turns without
    checking the inherit-turns decision above.

    Wall-clock is clamped to the parent's remainder (floored at 1s);
    ``max_subagents`` is zeroed — depth-1 sub-agents never spawn.
    Steps are per-run and stay at the child's own default.
    """
    return replace(
        child,
        max_wall_seconds=min(
            child.max_wall_seconds, max(parent_remaining_seconds, 1.0)
        ),
        max_subagents=0,
    )


def contain_child_budget(child: RunBudget, max_wall_seconds: float) -> RunBudget:
    """Bound a THREADED SURVIVOR CANDIDATE's own budget -- independent of its parent.

    Scope, stated explicitly (PR3a-1 Task 5 review, Defect 1): this does
    NOT replace ``clamp_child_budget``'s "child can never outlive its
    parent" clamp everywhere -- ``AgentService.spawn`` BRANCHES on
    ``fleet is None or inline``, and a turn-scoped or explicitly
    ``inline=True`` child still goes through ``clamp_child_budget``,
    unmodified, exactly as before this task (that child blocks the
    parent and has no `_settle_fleet` to bound it externally, so it must
    keep byte-identical turn-scoped behaviour -- an earlier draft of this
    task applied THIS function unconditionally and broke that; see
    ``clamp_child_budget``'s own docstring for the correction). This
    function is production's call site for the OTHER half of that
    branch only: a THREADED, non-inline child -- the one kind that can
    actually survive past `_settle_fleet` (PR3a-1 Task 2, spec Sec 5
    "Containment") -- for which a still-``running`` child is expected
    background work, not a dead attempt. Tying THAT child's wall-clock
    ceiling to how much of the PARENT's own budget happened to be left
    at spawn time made its effective bound an accident of WHEN in the
    turn it was spawned -- a child spawned in the run's last second would
    have gotten almost no time of its own, and a child spawned early
    would have inherited most of the parent's, neither of which
    describes a bound on the CHILD's own work.

    ``run_agent_loop``'s own wall-clock check (``agent_runtime.py``) is
    already measured from the RUN'S OWN ``started``, not the parent's, so
    handing a child a plain, caller-resolved ceiling here needs no
    engine-side change -- only the caller (``AgentService.spawn``, for
    its threaded/non-inline branch only) stops deriving it from the
    parent's remainder and instead resolves it from
    ``[agents] child_max_wall_seconds`` (default
    ``agent_service.DEFAULT_CHILD_MAX_WALL_SECONDS``; see that constant's
    own comment for the sizing rationale and the resulting worst-case
    aggregate).

    Containment is bounded in three dimensions, none of them the
    parent's lifetime: TIME (this function's own ``max_wall_seconds``
    argument -- genuinely independent of the parent, this task's actual
    fix; caveat easy to miss: a child blocked INSIDE one provider call is
    not stopped by its own wall clock at all -- ``run_agent_loop``'s
    check only runs BETWEEN loop iterations, before each
    ``deps.call_model``, so a hung provider call can hold a child open
    past this ceiling until that call itself returns), SPEND
    (``max_total_tokens``, passed through UNCHANGED below
    exactly as ``clamp_child_budget`` already did -- see that function's
    own docstring for why the real worst-case aggregate spend is
    ``(1 + max_subagents)x`` that ceiling, not a value it bounds
    directly; this task does not change that math), and COUNT --
    ``[agents] max_live_subagents``, enforced by ``FleetCoordinator.
    reserve``. Read its scope precisely, because it changed twice and
    the first version of this docstring got it wrong: it bounds live
    children per COORDINATOR, and a coordinator's lifetime belongs to
    whoever owns it. For a bare ``AgentService`` with no injected
    coordinator that is still ONE ``run_turn`` call -- which was ALSO
    Console's situation until PR3a-1 Task 6a, and is why two consecutive
    turns each spawning 2 blocking children ran 4 at once against a cap
    of 2 (Task 5 review, Defect 2, disproved by execution, not
    argument). Task 6a gave Console a coordinator per CONVERSATION,
    owned by ``ConsoleAgentBridge`` and injected into every service it
    builds, so there the cap now holds across turns; nothing caps the
    aggregate across conversations or across processes. This function
    does not participate in any of that -- it is stated here only so the
    third dimension is not read as bounded by something it is not.

    Sub-agents still deliberately INHERIT ``max_model_turns`` and
    ``max_steps`` unchanged (the same 2026-07-25 operator decision
    ``clamp_child_budget`` documents) -- only ``max_wall_seconds`` and
    ``max_subagents`` are ever touched here.

    ``clamp_child_budget`` above is UNCHANGED and remains a live
    production call site (for the OTHER, turn-scoped/inline branch of
    ``AgentService.spawn`` -- see its own docstring). Keeping the two
    functions separate, rather than branching inside one, avoids forcing
    a single function to serve both the parent-remainder-clamp shape and
    this independent-ceiling shape through a conditional -- and it is
    ``AgentService.spawn`` itself that branches between them, so each
    function's contract stays a flat, unconditional description of ONE
    path.

    Args:
        child: The would-be child's budget (today: the parent's own
            ``config.budget``, since sub-agents inherit steps/turns/tokens
            from the parent -- see ``AgentService.spawn``).
        max_wall_seconds: The child's own wall-clock ceiling, resolved by
            the caller -- counted from the CHILD's own start, never from
            the parent's, and never shrunk by how much of the parent's own
            budget remains.

    Returns:
        A new ``RunBudget`` with ``max_wall_seconds`` set to the given
        ceiling (floored at 1s, same floor ``clamp_child_budget`` uses)
        and ``max_subagents`` zeroed -- depth-1 sub-agents never spawn,
        an invariant this function preserves exactly, not just by
        omission. Every other field passes through unchanged.

        NaN and infinite input are both treated as invalid and floored to
        1s exactly like any other non-positive value, not passed through:
        ``max(float("nan"), 1.0)`` evaluates to ``nan`` in Python (``1.0 >
        nan`` is ``False``, so ``max`` keeps its first argument), and
        ``deps.clock() - started > nan`` -- ``run_agent_loop``'s own
        wall-clock check -- is then always ``False``, silently disabling
        the ceiling entirely rather than flooring it. A plain
        ``max(..., 1.0)`` alone does not defend against that; it only
        looks like it does. This function's only production call site
        (the threaded/non-inline branch of ``AgentService.spawn``)
        already can't reach this, since ``_coerce_child_max_wall_seconds``
        falls back to the config default before a non-finite value ever
        gets here -- but this function's own floor must hold for ANY
        caller regardless of argument provenance, not rely on a single
        upstream guard staying in place forever.
    """
    if not math.isfinite(max_wall_seconds):
        max_wall_seconds = 1.0
    return replace(
        child,
        max_wall_seconds=max(max_wall_seconds, 1.0),
        max_subagents=0,
    )


@cache
def _console_new_chat_input_model() -> type[BaseModel]:
    """Build the creation-only schema lazily, outside application startup."""
    from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
    from pydantic_core import PydanticCustomError

    class ConsoleNewChatInput(BaseModel):
        """Strict public fields; authority remains outside this projection."""

        model_config = ConfigDict(
            extra="ignore", frozen=True, strict=True, hide_input_in_errors=True
        )

        title: str = Field(default="", max_length=CHAT_CREATE_TITLE_MAX)
        opening_prompt: str = Field(
            default="", max_length=CHAT_CREATE_PAYLOAD_MAX, repr=False
        )
        instructions: str = Field(
            default="", max_length=CHAT_CREATE_PAYLOAD_MAX, repr=False
        )
        destination: Literal["same_workspace", "casual"] = "same_workspace"
        mode: Literal["draft", "start"] = "draft"
        provider: str = ""
        model: str = ""
        preset: str = ""

        @field_validator("destination", "mode", mode="before")
        @classmethod
        def _strict_choice_string(cls, value: object) -> str:
            if not isinstance(value, str):
                raise PydanticCustomError(
                    "string_type", "Input should be a valid string"
                )
            return value

        @field_validator("title")
        @classmethod
        def _trim_title(cls, value: str) -> str:
            # Field length validation has already checked the untrimmed input.
            return value.strip()

        @model_validator(mode="after")
        def _require_start_prompt(self) -> "ConsoleNewChatInput":
            if self.mode == "start" and not self.opening_prompt.strip():
                raise ValueError("start requires a nonblank opening_prompt")
            return self

    return ConsoleNewChatInput


def validate_console_new_chat_arguments(arguments: Mapping[str, Any]) -> dict[str, str]:
    """Validate public chat creation fields without retaining supplied authority.

    Args:
        arguments: Candidate title, opening_prompt, instructions, destination,
            mode, provider, model, and preset. Strings are required without
            coercion. Omitted fields default to empty strings, same_workspace,
            and draft; unknown fields are discarded.

    Returns:
        The eight validated fields. Title is trimmed after its length check;
        prompts, instructions, and routing strings retain their literal bytes.

    Raises:
        ValueError: With an input-free invalid_args or payload_too_large category
            for invalid types, limits, choices, or a blank start prompt.
    """
    from pydantic import ValidationError as PydanticValidationError

    try:
        return _console_new_chat_input_model().model_validate(arguments).model_dump()
    except PydanticValidationError as exc:
        errors = exc.errors(
            include_input=False, include_context=False, include_url=False
        )
        # Preserve the original type-first contract even when an earlier field
        # also exceeds a limit. Only known schema locations and error types
        # participate; raw inputs, messages, and exception context never do.
        for error in errors:
            if error["type"] == "string_type":
                raise ValueError(
                    f"invalid_args: {error['loc'][0]} must be a string"
                ) from None
        for error in errors:
            if error["type"] == "string_too_long":
                if error["loc"] == ("title",):
                    raise ValueError(
                        f"payload_too_large: title exceeds {CHAT_CREATE_TITLE_MAX} characters"
                    ) from None
                raise ValueError(
                    "payload_too_large: prompt/instructions exceed "
                    f"{CHAT_CREATE_PAYLOAD_MAX} characters"
                ) from None
        for field in ("destination", "mode"):
            if any(error["loc"] == (field,) for error in errors):
                raise ValueError(f"invalid_args: {field}") from None
        raise ValueError(
            "invalid_args: start requires a nonblank opening_prompt"
        ) from None


def special_tool_session_refusal(
    call_name: str, config: AgentConfig
) -> ToolResult | None:
    """Return a blocked ToolResult when session overrides or allow-list forbid a special tool."""
    if (
        call_name in config.disabled_runtime_tools
        and (
            call_name in RUNTIME_TOOL_NAMES
            or call_name
            in {"search_archived_conversations", "request_conversation_restore"}
        )
        and call_name not in {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
    ):
        return ToolResult(
            ok=False,
            error=f"Tool disabled for this chat session: {call_name}",
            outcome=TOOL_OUTCOME_BLOCKED,
            dispatch_state="not_started",
        )
    if call_name in {
        "search_archived_conversations",
        "request_conversation_restore",
    } and call_name not in config.allowed_tools:
        return ToolResult(
            ok=False,
            error=f"Tool not permitted: {call_name}",
            outcome=TOOL_OUTCOME_BLOCKED,
            dispatch_state="not_started",
        )
    return None
