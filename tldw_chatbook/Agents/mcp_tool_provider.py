"""``MCPToolProvider`` — the task-201 bridge from the agent worker thread to
main-loop-bound MCP execution.

This is the concurrency-critical seam of the Phase 5 chat bridge: the agent
runtime (``Agents/agent_runtime.py``/``agent_service.py``) drives tool calls
from a *worker thread* (``asyncio.to_thread``), but MCP client sessions and
the rest of the control-plane's I/O are bound to Textual's *main* event
loop. ``invoke()`` — the only method the runtime calls per tool call — must
never touch Textual, never raise, and never hang unbounded.

Threading decision (binding, documented here since Task 2/4's seams leave it
to this module to decide): only the async execute path
(:meth:`UnifiedMCPControlPlaneService.execute_hub_tool`, which ultimately
touches an ``MCPClient`` session) is submitted to the main loop via
``asyncio.run_coroutine_threadsafe``. The sync, store-backed methods
(``gate_tool_test``, ``record_tool_decision``, ``is_session_approved``,
``approve_for_session``, ``set_tool_state``, ``get_kill_switch``,
``effective_tool_states``) do small, atomic file I/O with no event-loop
affinity, so this provider calls them *directly* from whichever thread it is
currently running on (worker thread for ``invoke()``/``pending_gate_for()``,
main loop for ``compose_catalog()``) rather than paying a second
cross-thread round trip for each one.

``compose_catalog()`` is the one method that itself performs async I/O
(:meth:`UnifiedMCPControlPlaneService.local_external_catalog`) — it is
documented to run ON the main loop at registration time (T6 awaits it
directly, before spawning the worker thread), so it is declared ``async def``
and does not need any cross-thread submission of its own.

PR2a Task 8: with the fleet, this ONE provider instance's ``invoke()`` can
now be called from several worker threads at once (a parent run and its
live children). ``invoke()`` serializes every call to this provider
instance behind ``self._invoke_lock`` -- see its docstring (and
``_invoke_locked``'s) for exactly what that protects and what would let a
future task remove it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import json
import sys
import threading
import time
import weakref
from collections.abc import Callable, Collection, Mapping
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field as dataclass_field, replace
from types import FunctionType, MethodType
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Agents.approval_provenance import (
    ApprovalStamp,
    approval_key_unanswered,
    approval_stamp,
)
from tldw_chatbook.Agents.builtin_tool_gate import DENIAL_POLICY
from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS
from tldw_chatbook.MCP.builtin_tool_policy import (
    BUILTIN_MCP_SERVER_KEY,
    CHARACTER_WRITE_TOOLS,
)
from tldw_chatbook.MCP.execution_log import (
    APPROVED_SESSION_DECISION,
    KILL_SWITCH_DENIED_DECISION,
    POLICY_DENIED_DECISION,
    UNRESOLVED_DENIED_DECISION,
)
from tldw_chatbook.MCP.hub_tool_catalog import (
    DIRECT_RUNTIME_UNAVAILABLE_TOOLS,
    HubTool,
    builtin_tools_from_inventory,
    local_tools_from_record,
    schema_argument_names,
)
from tldw_chatbook.MCP.permission_store import (
    HIGH_RISK_TAGS,
    EffectiveToolState,
)
from tldw_chatbook.MCP.redaction import redact_mapping
from tldw_chatbook.MCP.tool_naming import dedupe_names, llm_tool_name
from tldw_chatbook.MCP.tool_results import (
    RESULT_WAIT_SLACK_SECONDS as _RESULT_WAIT_SLACK_SECONDS,
    MCPDispatchObservation,
    MCPToolResult,
    observe_dispatch,
    project_tool_result,
)
from tldw_chatbook.Chat.approval_constants import TOOL_DESCRIPTION_CAPTURE_CAP

from .agent_models import ToolCatalogEntry, ToolResult, ToolSchema
from .run_context import current_run_id, current_tool_call_id
from .tool_catalog import ToolExecutionPolicy
from .tool_refusals import TOOL_KILL_SWITCH_REFUSAL

# NOTE (boot budget, ADR-097): `persona_policy` is imported lazily -- the
# `PersonaToolPolicy` reference is annotation-only (future annotations
# above) and `persona_floor_state` is used at the invoke-time gate below --
# so the module stays off the UI-ready census path.
if TYPE_CHECKING:
    from tldw_chatbook.Agents.persona_policy import PersonaToolPolicy
    from tldw_chatbook.Chat.approval_presentation import ApprovalAuthority
    from tldw_chatbook.MCP.console_tool_preparation import ConsoleToolPreparation

@dataclass(frozen=True)
class MCPBridgeObservation:
    """Existing invocation observations, not a resource owner.

    `completed` records the ACTUAL service coroutine's finally block, never
    concurrent Future cancellation. Owned nested requests additionally require
    their exact PluginRunOwnership.completed terminal evidence.
    """

    future: concurrent.futures.Future
    dispatch: MCPDispatchObservation
    completed: threading.Event


@dataclass(frozen=True)
class MCPInvocationPolicy:
    """Request-local narrowing supplied by an existing hook delivery owner.

    No field authorizes a tool or grants a connection. Deadlines are absolute;
    callbacks suspend existing tickets and observe existing lower custody only.
    """

    current: Callable[[], bool]
    deadline: float
    cancel_event: Any
    allow_approval: bool
    wait_scope: Callable
    approval_deadline: Callable[[], float] | None = None
    on_bridge: Callable | None = None
    on_owned_request: Callable | None = None

    def check(self) -> None:
        try:
            accepted = (
                not self.cancel_event.is_set()
                and time.monotonic() < self.deadline
                and self.current()
            )
        except Exception:  # noqa: BLE001 -- unavailable authority is refusal
            accepted = False
        if not accepted:
            raise PermissionError("hook_mcp_authority_refused")


_invocation_policies: ContextVar[tuple[MCPInvocationPolicy, ...]] = ContextVar(
    "mcp_invocation_policies", default=()
)


def current_mcp_invocation_policies() -> tuple[MCPInvocationPolicy, ...]:
    """Return host constraints inherited by the current normal MCP invocation."""
    return _invocation_policies.get()


def check_mcp_invocation_policies() -> None:
    for policy in current_mcp_invocation_policies():
        policy.check()


@contextlib.contextmanager
def restrict_mcp_invocation(policy: MCPInvocationPolicy):
    """Add narrowing constraints; nested work cannot replace parent constraints."""
    policy.check()
    token = _invocation_policies.set((*current_mcp_invocation_policies(), policy))
    try:
        yield
    finally:
        _invocation_policies.reset(token)


class MCPResultCapture:
    """One normal invocation's pre-display evidence; grants no authority.

    Only the exact final ToolResult may claim its corresponding payload. A
    replaced late-revocation/refusal result cannot inherit earlier wire evidence.
    Closing a capture prevents a late worker from repopulating it.
    """

    def __init__(self, provider: MCPToolProvider):
        self._provider = provider
        self._lock = threading.Lock()
        self._value = None
        self._closed = False
        self._permission = None

    def _record(self, provider, raw, projected, current=None):
        with self._lock:
            if not self._closed and provider is self._provider:
                if self._value is not None:
                    self._closed = True
                    self._value = None
                else:
                    self._value = (raw, projected, current)

    def _reproject(self, provider, previous: ToolResult, projected: ToolResult):
        # Only the normal owner's approval-only projection can transfer evidence.
        with self._lock:
            if (
                not self._closed
                and provider is self._provider
                and self._value is not None
                and self._value[1] is previous
            ):
                raw, _previous, current = self._value
                self._value = (raw, projected, current)

    def _take(self, result: ToolResult):
        with self._lock:
            value, self._value = self._value, None
            accepted = not self._closed and value is not None and value[1] is result
            self._closed = True
            return value if accepted else None

    def consume(self, result: ToolResult) -> MCPToolResult | None:
        """Consume once, only after the enclosing normal invoker has returned."""
        value = self._take(result)
        return value[0] if value is not None else None

    def consume_authorized(
        self, result: ToolResult
    ) -> tuple[MCPToolResult, Callable[[], None], MCPResultPermission | None] | None:
        """Transfer exact result evidence and its original owner's read-only check."""
        value = self._take(result)
        return (
            (value[0], value[2], self._permission)
            if value is not None and value[2] is not None
            else None
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._value = None
            self._permission = None


@dataclass(frozen=True)
class MCPResultPermission:
    """The actual provider call's grant, without its spent execution context."""

    provider: object
    tool: object
    arguments: str
    decision: str
    profile: tuple

    def check(self):
        self.provider._check_passive_result_permission(
            self.tool, json.loads(self.arguments), self.decision, dict(self.profile)
        )


_result_capture: ContextVar[MCPResultCapture | None] = ContextVar(
    "mcp_result_capture", default=None
)


@contextlib.contextmanager
def capture_mcp_result(provider: MCPToolProvider):
    """Capture typed evidence through the SAME normal provider invocation."""
    capture = MCPResultCapture(provider)
    token = _result_capture.set(capture)
    try:
        yield capture
    finally:
        capture.close()
        _result_capture.reset(token)


SOURCE = "mcp"

# Model-facing refusal copy -- exact strings per the Phase 5 plan (spec §11 /
# Global Constraints); T5's approval-card timeout path and T7/T8's audit
# canvas both key off these exact decision/error shapes, so they must not
# drift from what is logged via `record_tool_decision`.
DENY_REFUSAL = "blocked by MCP permissions (set to Off)"

#: TASK-294: an EXPLICIT user "Deny" on the approval card. Distinct from
#: `DENY_REFUSAL`, which correctly describes the permanent permissions-Off
#: state -- blaming a user's per-call "no" on configuration is misleading
#: provenance (a model reading it retries never; a user reading the
#: transcript goes hunting for a setting they never flipped). Wording
#: matches the builtin gate's and the review hook's user-denial copy.
USER_DENY_REFUSAL = f"tool call denied by the user. {DENIAL_POLICY}"

#: TASK-294: a verdict that is MISSING or unrecognized after the approval
#: round trip. Fails closed like a deny, but blames nobody: the user never
#: decided, and the permissions were not Off.
UNRESOLVED_REFUSAL = "tool call not approved (no decision recorded)"
TIMEOUT_REFUSAL = "user did not approve within the time limit; do not retry"
#: task-32285: ONE definition of the sentence, in `Agents.tool_refusals`
#: -- see `TOOL_KILL_SWITCH_REFUSAL`. The NAME stays (importers depend on
#: it); only the value's source moved.
KILL_SWITCH_REFUSAL = TOOL_KILL_SWITCH_REFUSAL
NON_TEXT_PLACEHOLDER = "[image result — not yet supported]"

_MAX_RESULT_CHARS = 4000
_MAX_ERROR_CHARS = 300
_NON_TEXT_CONTENT_TYPES = frozenset({"image", "blob"})

_FAIL_CLOSED_STATE = EffectiveToolState(state="ask", origin="global_default")


#: Qodo #1 (task-32278): names of ``builtin:tldw_chatbook`` tools that WRITE.
#:
#: Most legacy built-ins have no risk tags. Their effect wording comes from
#: Library descriptors and the legacy note writer below. ADR-183 character
#: writers have code-owned mutates tags, so approval_effects_for_tool derives
#: their effects directly from those tags and the permission layer floors them.
_MUTATING_BUILTIN_TOOL_NAMES: frozenset[str] = frozenset(
    {name for name, d in LIBRARY_TOOL_DESCRIPTORS.items() if d.mutates}
    | {"create_note"}
)


def _gated_off_builtin_twins() -> frozenset[str]:
    """Built-in tools hidden because their native twin is gated off.

    If the config cannot be read, each gate takes its shipped default (the
    value an absent key means everywhere else): ``create_note`` stays hidden,
    and the character writes follow their default-on gate.
    """
    from tldw_chatbook.Agents import builtin_tool_gate

    try:
        return builtin_tool_gate.gated_off_mcp_builtin_twins()
    except Exception as exc:  # noqa: BLE001 -- never abort composition
        logger.warning(
            "MCPToolProvider: tool gates unreadable ({}); using their defaults",
            type(exc).__name__,
        )
        return builtin_tool_gate.gated_off_mcp_builtin_twins(
            builtin_tool_gate.all_tool_gates(config={})
        )


def approval_effects_for_tool(tool: Any) -> tuple[str, ...]:
    """Return the card-facing effects implied by a tool's risk tags.

    task-32278: the approval card's read-vs-mutation wording keys off
    ``MCPPendingCall.effects``, and only the local-tool descriptors ever
    populated it -- so a built-in ``write_file`` (``risk_tags ==
    ("mutates",)``) rendered "this tool reads local data". Deriving the
    effect from the SAME tag vocabulary the risk floor already uses
    (``permission_store.HIGH_RISK_TAGS``) keeps the card's sentence and the
    reason the row is asking from disagreeing, without adding a second
    signal.

    Qodo #1: a ``source == "builtin"`` ``HubTool`` has no tags to read (see
    ``_MUTATING_BUILTIN_TOOL_NAMES``), so a mutating built-in reaching this
    provider's path -- ``create_note``, ``library_save_note`` -- fell
    through to ``()`` and its row rendered no "Effects:" line at all. Those
    are recovered by name, and only for the built-in source: a local or
    server tool that happens to share a name is unaffected.

    Args:
        tool: A built-in ``Tool`` (``risk_tags``) or a ``HubTool`` (``tags``).
            Anything else, ``None`` included, yields ``()``.

    Returns:
        ``("mutates_local",)`` for a mutating tool, else ``()`` -- a read
        needs no effect, since the card's default sentence already says
        "reads".
    """
    tags = getattr(tool, "risk_tags", None)
    if tags is None:
        tags = getattr(tool, "tags", ())
    if any(str(tag).lower() == "mutates" for tag in tags or ()):
        return ("mutates_local",)
    if (
        getattr(tool, "source", "") == "builtin"
        and str(getattr(tool, "name", "")) in _MUTATING_BUILTIN_TOOL_NAMES
    ):
        return ("mutates_local",)
    return ()


@dataclass(frozen=True)
class MCPPendingCall:
    """One tool call awaiting human approval, surfaced to the batch-approval UI."""

    llm_name: str
    server_key: str
    tool_name: str
    server_label: str
    arguments: dict
    reason: str  # ask|config_changed|risk_floored
    options: tuple[str, ...] = ()
    #: Per-call verdict key. The provider's tool-call id when the model gave
    #: one (native tool-calling), else "" -- the fence path builds ToolCalls
    #: with no id. The runtime looks up `call_id` FIRST and falls back to
    #: `llm_name`, so an empty value here simply keeps the old shared-verdict
    #: behavior for that call rather than breaking it.
    call_id: str = ""
    #: TASK-1231/F3 AC2: True when this is a builtin file tool
    #: (read_file/list_directory/write_file) whose path argument will be
    #: rejected by `allowed_file_roots`/`validate_path_multi` regardless of
    #: the user's decision -- computed at card-build time by
    #: `console_chat_controller.build_tool_review_hook` via
    #: `Tools.file_operation_tools.path_precheck_failed`. This is a WARNING
    #: only: the user can still approve (and the call will then fail with
    #: the same recovery-route error `validate_path_multi` raises at
    #: dispatch) -- it must never be used to auto-deny. Always `False` for
    #: MCP rows and every non-file builtin tool.
    path_precheck_failed: bool = False
    #: Optional complete command for approval surfaces that must not use the
    #: generic compact argument summary. Raw shell is currently the only
    #: producer; ordinary rows leave this empty.
    full_command: str = ""
    #: Optional plain-text danger copy rendered beside the complete command.
    warning: str = ""
    #: Optional plain-text explanation of a broader approval scope.
    scope_notice: str = ""
    read_request: Any = dataclass_field(default=None, repr=False, compare=False, kw_only=True)
    #: Code-owned action effects supplied by local descriptors. Existing
    #: MCP and builtin callers intentionally retain the empty default.
    effects: tuple[str, ...] = ()
    #: Runtime ownership after approved execution starts.  Unknown/external
    #: rows retain the bounded default; only an exact code-owned enum opts in.
    execution_policy: ToolExecutionPolicy = ToolExecutionPolicy.BOUNDED_ABANDONABLE
    #: ADR-332: the model's advisory rationale for this call (advisory
    #: display only -- never gates, never persists).
    rationale: str = ""
    #: ADR-332: the tool definition's description, for the external
    #: summarizer prompt; "" when the owner had none at hand.
    description: str = ""
    #: Ephemeral display facts only; never consumed by a gate or writer.
    presentation_authority: ApprovalAuthority | None = None
    requires_individual_review: bool = False
    #: Original owner inputs, separate from safe display summaries.
    #: Display-only: excluded from repr/equality and all wire/persistence projections.
    captured_arguments: Mapping[str, object] | None = dataclass_field(default=None, repr=False, compare=False)
    # Producer records an absent original invocation ID; never stamp authority.
    legacy_observation_key: bool = dataclass_field(default=False, compare=False, repr=False)


def _has_non_text_content(value: Any) -> bool:
    """Defensively sniff a result payload for image/blob content entries.

    Walks nested Mappings/sequences looking for any dict whose ``type`` key
    is ``"image"`` or ``"blob"`` (the MCP content-item shape) — the model
    cannot consume binary payloads, so results containing them are replaced
    with :data:`NON_TEXT_PLACEHOLDER` instead of being JSON-dumped.
    """
    if isinstance(value, Mapping):
        if value.get("type") in _NON_TEXT_CONTENT_TYPES:
            return True
        return any(_has_non_text_content(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_text_content(v) for v in value)
    return False


def _pending_reason(state: EffectiveToolState) -> str:
    if state.config_changed:
        return "config_changed"
    if state.risk_floored:
        return "risk_floored"
    return "ask"


#: task-32281 fix round (R22): every card option EXCEPT "always allow this
#: exact input". `permission_store.arg_rule_allows` refuses outright for a
#: tool whose tags intersect `HIGH_RISK_TAGS`, so a rule stored for one
#: would never quiet a single call -- the card was advertising a decision
#: that does nothing. `always_allow` STAYS: it persists a tool-level
#: `allow` whose `origin` is `"tool_override"`, and
#: `resolve_effective_state`'s floor explicitly spares that origin, so
#: unlike the arg rule it really does take effect.
_HIGH_RISK_OPTIONS: tuple[str, ...] = (
    "approve_once",
    "approve_session",
    "always_allow",
    "deny",
)


def _options_for_tool(tool: HubTool) -> tuple[str, ...]:
    """The card options this tool may be decided with.

    Args:
        tool: The tool the row is for.

    Returns:
        `_HIGH_RISK_OPTIONS` for a `mutates`/`process` tool, else `()` --
        the empty default the card reads as "offer everything".
    """
    return _HIGH_RISK_OPTIONS if set(tool.tags) & HIGH_RISK_TAGS else ()


class MCPToolProvider:
    """``ToolProvider``: local + builtin MCP tools, gated per call.

    Server-source tools are out of scope (Phase 6) — this provider is built
    entirely from :meth:`UnifiedMCPControlPlaneService.local_external_catalog`
    (local external profiles) and the built-in server's inventory, mirroring
    the data path ``mcp_workbench.MCPWorkbench._collect_hub_tools`` uses for
    its ``source == "local"`` branch, but driven through the service from
    this non-UI module.

    All Protocol methods (``list_catalog``/``load_schema``/``invoke``) are
    SYNC, matching ``Agents/tool_catalog.ToolProvider``. ``invoke()`` runs on
    the agent worker thread; see the module docstring for the threading
    decision it and ``pending_gate_for()`` rely on.
    """

    def __init__(
        self,
        *,
        service: Any,
        main_loop: asyncio.AbstractEventLoop,
        approval_callback: Callable[[list[MCPPendingCall]], dict[str, str]]
        | None = None,
        builtin_raw_name_exclusions: Any = None,
        profile_id_provider: Callable[[], str] | None = None,
        persona_policy_provider: Callable[[], "PersonaToolPolicy | None"] | None = None,
        runtime_source_provider: Callable[[], str] | None = None,
        maximum_tool_ids: frozenset[str] | None = None,
        maximum_definition_hashes: Mapping[str, str] | None = None,
        owned_profile_ids: frozenset[str] = frozenset(),
        disabled_tool_ids: Collection[str] | None = None,
        _freeze_definition_maximum_on_compose: bool = False,
    ) -> None:
        """Build an uncomposed provider; call `compose_catalog()` before use.

        Args:
            service: The `UnifiedMCPControlPlaneService`-shaped object
                this provider drives (see the module docstring for which
                of its methods run cross-thread vs. directly).
            main_loop: The running Textual main event loop `invoke()`'s
                `_execute` submits `execute_hub_tool` coroutines onto.
            approval_callback: `invoke()`'s single-call fallback gate for
                an `"ask"`-state tool with no batch-review stamp (e.g. no
                `review_tool_calls` hook was wired for this run). `None`
                fails closed to deny.
            builtin_raw_name_exclusions: task-1337 (plan Task 8): optional
                iterable of raw tool names dropped during `compose_catalog()`
                when (and only when) they arrive from the
                `builtin:tldw_chatbook` source -- the Console uses this to
                keep its own Library provider from being bypassed by the
                built-in MCP copies. Same-named tools on local/server
                sources are unaffected. Stored as an immutable frozenset;
                `None` (default) preserves current behavior for every
                non-Console caller.
            profile_id_provider: Workspace assistant defaults (Task 6):
                callable returning the permission profile id this
                provider's catalog resolution and always-allow persist
                path run under (see `_profile_kwargs`). Read at CALL time,
                not construction time, so a Console session can switch
                the active workspace binding without rebuilding the
                provider. `None` (default) resolves the `"default"`
                profile -- byte-identical to the pre-profiles behavior.
            persona_policy_provider: Workspace assistant defaults
                (final review): callable returning the run's parsed
                persona tool policy (or `None`). When present, the
                invoke-time fresh gates (`pending_gate_for` and
                `invoke`'s own gate) pass the resolved state through
                `persona_floor_state`, so a persona
                `require_confirmation` rule floors the tool to "ask"
                even under a profile/persisted allow grant. `None`
                (default) is byte-identical to the pre-feature behavior.
            runtime_source_provider: TASK-33106: callable returning THIS
                run's session runtime source (``"server"`` or
                ``"local"``), read at execution time. When it reports
                ``"server"``, ADR-183's built-in character writes are
                refused like the Console's own character tools. `None`
                (default) applies no check.
        """
        self._service = service
        self._owned_profile_ids = owned_profile_ids
        self._main_loop = main_loop
        self._approval_callback = approval_callback
        self._builtin_raw_name_exclusions = frozenset(builtin_raw_name_exclusions or ())
        # TASK-34100.13: built-in twins of gated-off native tools ("Create
        # note" left off). Read once per provider -- one per Console run -- so
        # both install paths and the run-reuse key see the same gate state.
        self._gated_off_twins = _gated_off_builtin_twins()
        # Read fresh on every catalog compose / persist -- never cached, so
        # the active workspace profile can change over this provider's
        # lifetime (Task 7's Console closure supplies the callable).
        self._profile_id = profile_id_provider or (lambda: "default")
        # Persona require_confirmation floor (final review): read fresh per
        # gate resolution; None keeps every pre-feature call identical.
        self._persona_policy_provider = persona_policy_provider
        self._runtime_source_provider = runtime_source_provider
        if not isinstance(_freeze_definition_maximum_on_compose, bool):
            raise TypeError("MCP composition ceiling flag must be bool")
        if _freeze_definition_maximum_on_compose and (
            maximum_tool_ids is not None
            or maximum_definition_hashes is not None
            or not controller_factory_current(type(self))
        ):
            raise PermissionError("mcp_catalog_source_changed")
        self._composition_definition_ceiling = _freeze_definition_maximum_on_compose
        self._freeze_definition_maximum_on_compose = (
            _freeze_definition_maximum_on_compose
        )
        self._maximum_tool_ids = (
            frozenset(str(value) for value in maximum_tool_ids)
            if maximum_tool_ids is not None
            else None
        )
        # Decide from the normalized ceiling: the catalog filter and the shared
        # preparation read that same value, so an equal custom or non-frozen
        # input behaves like the plain frozenset (owner, 2026-12-11; TASK-45830
        # AC #9). Deciding from the raw input made a frozenset subclass need
        # the external read its preparation omitted, so adoption refused.
        self._maximum_needs_external_catalog = True
        if self._maximum_tool_ids is not None and controller_factory_current(
            type(self)
        ):
            from tldw_chatbook.MCP import console_tool_preparation as preparation_source

            if console_preparation_pipeline_current(preparation_source):
                self._maximum_needs_external_catalog = (
                    preparation_source.hub_catalog.maximum_needs_external_catalog(
                        self._maximum_tool_ids
                    )
                )
        self._maximum_definition_hashes = (
            {str(key): str(value) for key, value in maximum_definition_hashes.items()}
            if maximum_definition_hashes is not None
            else None
        )
        if isinstance(disabled_tool_ids, (str, bytes)):
            raise TypeError(
                "disabled_tool_ids must be a collection of canonical MCP hub tool ids, not str or bytes"
            )
        self._disabled_tool_ids: frozenset[str] = frozenset(
            str(value) for value in (disabled_tool_ids or ())
        )
        self._catalog: list[ToolCatalogEntry] = []
        # llm_name -> (HubTool, EffectiveToolState as resolved at composition
        # time). Built ONCE by compose_catalog() so list_catalog()/
        # load_schema()/invoke() never re-derive or re-list the catalog per
        # lookup (task-201's don't-re-list-per-lookup note).
        self._entry_by_llm_name: dict[str, tuple[HubTool, EffectiveToolState]] = {}
        self._not_connected_count = 0
        # TASK-33620.15.1: ``((profile_id, plugin_owned, is_connected), ...)``
        # as ``compose_catalog`` last saw them; None for an incomplete composition.
        self.composed_servers: tuple[tuple[Any, bool, bool], ...] | None = None
        self._init_decision_state()

    def _init_decision_state(self) -> None:
        """Initialize the per-turn verdict stamps, their lock, and the
        provider-wide execution lock.

        Called from ``__init__``. Factored out so a test can build a bare
        instance (``MCPToolProvider.__new__``) and exercise the stamp
        contract without a service or a running event loop -- see
        ``Tests/Agents/test_gate_run_scoping.py``.

        Stamps are set by the batch-review closure via
        ``apply_batch_decisions()`` and PEEKED (not popped) by ``invoke()``
        via ``stamped_decision()``, so every call sharing an llm_name
        within the SAME turn of the SAME run sees the same verdict
        (Finding F1) -- ``apply_batch_decisions()`` itself is what clears
        that run's previous turn (REPLACE-within-the-run semantics, called
        every turn including with ``{}`` by ``build_mcp_review_hook``),
        not a per-read pop.

        PR2a Task 5: the dict is keyed ``(run_id, llm_name)``, not
        ``llm_name``. It is shared by every run in a tree (parent and all
        sub-agents use ONE provider), and the old whole-dict REPLACE meant
        any run's turn destroyed every other run's verdicts.
        """
        self._stamped_decisions: dict[tuple[str, str], ApprovalStamp] = {}
        self._one_way_door_stamps: Any = None
        # Lock, not RLock: every critical section below is a short,
        # self-contained mutation of this one dict, and no locked method
        # calls another locked method (`stamp_scope` explicitly does NOT
        # hold the lock across its `yield` -- a nested run must never
        # block on it). A plain Lock makes an accidental future nesting
        # deadlock loudly instead of silently permitting a non-atomic
        # critical section.
        self._decisions_lock = threading.Lock()
        # PR2a Task 8 (provider thread-safety audit): a SEPARATE lock,
        # entirely unrelated to `_decisions_lock` above -- see `invoke()`'s
        # own docstring for what it protects and why. Defined here (not
        # only in `__init__`) for the same bare-instance-test reason
        # `_decisions_lock` is: a double it constructs via
        # `MCPToolProvider.__new__` + `_init_decision_state()` must not
        # `AttributeError` if it goes on to call `invoke()`.
        self._invoke_lock = threading.Lock()

    # -- composition (main loop, once per registration) -------------------

    async def compose_catalog(self, *, kill_switch_engaged: bool | None = None) -> None:
        """Keep exact stock source custody until composition physically retires."""
        from tldw_chatbook.MCP.console_snapshot import (
            _CapturedSources,
            standard_console_catalog_sources,
        )

        service = self._service
        if self._composition_definition_ceiling and (
            not standard_console_catalog_sources(service)
            or not controller_factory_current(type(self))
        ):
            raise PermissionError("mcp_catalog_source_changed")
        if not standard_console_catalog_sources(service):
            await self._compose_catalog(kill_switch_engaged=kill_switch_engaged)
            return
        if asyncio.get_running_loop() is not self._main_loop:
            raise PermissionError("mcp_catalog_owner_loop_changed")
        captured = _CapturedSources(service, capture_catalog=True)
        with service._producer_lifetime.operation():
            await self._compose_catalog(
                kill_switch_engaged=kill_switch_engaged,
                _captured_sources=captured,
            )

    async def _compose_catalog(
        self, *, kill_switch_engaged: bool | None = None, _captured_sources=None
    ) -> None:
        """Build the eligible tool catalog. MAIN LOOP, called once at registration.

        Kill switch on -> empty catalog (the provider is effectively inert;
        T6 is expected not to even register it in that case, but this stays
        safe either way). Otherwise: derive `HubTool`s from local external
        profiles (`service.local_external_catalog()`) plus the built-in
        server's inventory, drop any whose resolved state is `"deny"` (one
        batched `effective_tool_states()` call, never a per-tool resolve),
        assign LLM-facing names via T1 (`llm_tool_name` computed for every
        tool FIRST, then ONE `dedupe_names` pass over the whole list -- the
        binding T1 handoff note: incremental dedupe breaks global
        uniqueness), and cache both the `ToolCatalogEntry` list and the
        `{llm_name: (HubTool, EffectiveToolState)}` lookup table.

        Each service read below is its own storage-admission scope. Without
        captured sources they run on the UI loop, which gets a turn after
        each (TASK-33620.15.5), so a key press waits for one read, not the
        whole composition.

        Args:
            kill_switch_engaged: The kill switch as the caller read it at this
                same point (TASK-33620.15.1: Console run start reads it once
                for MCP and local tools). ``None`` reads it here.
        """
        # Clear stale stamped decisions from prior catalogs to prevent
        # auto-approval of tools not in the new catalog (Finding 3). Every
        # run's slice, deliberately: this runs at registration time, before
        # any run of the new catalog exists, so there is nothing to keep.
        with self._decisions_lock:
            self._stamped_decisions.clear()
            if getattr(self, "_one_way_door_stamps", None) is not None:
                self._one_way_door_stamps.clear_all()

        captured = _captured_sources
        service = self._service

        def require_current():
            if self._service is not service:
                raise PermissionError("mcp_catalog_owner_changed")
            if self._composition_definition_ceiling and not controller_factory_current(type(self)):
                raise PermissionError("mcp_catalog_source_changed")
            if captured is not None:
                captured.require_current()
                if asyncio.get_running_loop() is not self._main_loop:
                    raise PermissionError("mcp_catalog_owner_loop_changed")

        if kill_switch_engaged is None and captured is not None:
            from tldw_chatbook.MCP.console_snapshot import read_console_kill_switch

            engaged = await read_console_kill_switch(service, _captured_sources=captured)
        elif kill_switch_engaged is None:
            engaged = service.get_kill_switch()
            await asyncio.sleep(0)  # a store read on the loop (TASK-33620.15.5)
        else:
            engaged = kill_switch_engaged
        require_current()
        if engaged:
            if self._composition_definition_ceiling:
                self._install_console_catalog([], {}, require_current)
            self._catalog = []
            self._entry_by_llm_name = {}
            self._not_connected_count = 0
            self.composed_servers = ()
            return

        hub_tools: list[HubTool] = []
        servers = []
        from tldw_chatbook.MCP import console_tool_preparation as preparation_source
        include_external = not (captured is not None
            and not self._maximum_needs_external_catalog
            and controller_factory_current(type(self))
            and console_preparation_pipeline_current(preparation_source))
        records = await (
            captured.catalog_callback() if captured is not None else service.local_external_catalog()
        ) if include_external else []
        if captured is None:
            await asyncio.sleep(0)  # the read may have run on the loop (TASK-33620.15.5)
        require_current()
        for record in records:
            if (
                record.get("plugin_owner") is not None
                and record.get("profile_id") not in self._owned_profile_ids
            ):
                continue
            hub_tools.extend(local_tools_from_record(record))
            servers.append(
                (
                    record.get("profile_id"),
                    record.get("plugin_owner") is not None,
                    bool(record.get("is_connected")),
                )
            )
        # TASK-33620.15.1: the servers this catalog used, with the connection
        # state it saw (a cached catalog is reused only while those still hold).
        self.composed_servers = tuple(servers)

        local_service = getattr(service, "local_service", None)
        get_inventory = captured.inventory_reader if captured is not None else getattr(local_service, "get_inventory", None)
        if callable(get_inventory):
            try:
                inventory = get_inventory()
            except Exception as exc:  # noqa: BLE001 -- never abort composition
                logger.warning(
                    f"MCPToolProvider: built-in inventory read failed: {exc}"
                )
                inventory = None
            require_current()
            if isinstance(inventory, Mapping):
                # TASK-34100.5: the built-in source runs in the direct runtime,
                # which always refuses these -- never offer them to the agent.
                builtin_tools = [
                    tool
                    for tool in builtin_tools_from_inventory(inventory)
                    if tool.name not in DIRECT_RUNTIME_UNAVAILABLE_TOOLS
                ]
                if self._builtin_raw_name_exclusions:
                    # task-1337 (plan Task 8): drop the Console-shadowed raw
                    # names from the built-in source ONLY -- same-named tools
                    # on local/server sources are unaffected (the raw-name
                    # match alone must never reach them).
                    builtin_tools = [
                        tool
                        for tool in builtin_tools
                        if not (
                            tool.server_key == "builtin:tldw_chatbook"
                            and tool.name in self._builtin_raw_name_exclusions
                        )
                    ]
                hub_tools.extend(builtin_tools)
            else:
                # Keep this run usable, but retry an incomplete inventory next run.
                self.composed_servers = None
            if captured is None:
                await asyncio.sleep(0)  # a store read on the loop (TASK-33620.15.5)

        profile_kwargs = self._profile_kwargs()
        if captured is not None:
            from tldw_chatbook.MCP.console_snapshot import (
                capture_console_effective_states,
            )

            effective = await capture_console_effective_states(
                service, hub_tools, _captured_sources=captured, **profile_kwargs
            )
        else:
            effective = service.effective_tool_states(hub_tools, **profile_kwargs)
        require_current()
        self._install_console_catalog(hub_tools, effective, require_current)

    def adopt_console_preparation(
        self,
        preparation: ConsoleToolPreparation,
        *,
        _controller_composition: _ControllerCatalogComposition,
    ) -> None:
        """Install source-owned composition data on this provider's owning loop.

        The shared observation supplies catalog data only. Invocation retains
        its existing fresh policy checks.
        """
        from tldw_chatbook.MCP import console_tool_preparation as preparation_source

        composition = _controller_composition
        if (
            type(preparation) is not preparation_source.ConsoleToolPreparation
            or type(composition) is not _ControllerCatalogComposition
            or composition not in _CONTROLLER_COMPOSITIONS
            or asyncio.get_running_loop() is not self._main_loop
        ):
            raise PermissionError("mcp_catalog_source_changed")
        composition.require_current(type(self), self)
        if not console_preparation_pipeline_current(preparation_source):
            raise PermissionError("mcp_catalog_source_changed")
        preparation.require_current(self._service)
        if preparation.profile_id != self._profile_id():
            raise PermissionError("mcp_catalog_profile_changed")
        if (
            self._maximum_needs_external_catalog
            and not preparation._includes_external_catalog
        ):
            raise PermissionError("mcp_catalog_maximum_changed")
        if (
            preparation._builtin_raw_name_exclusions
            != self._builtin_raw_name_exclusions
            or preparation._owned_profile_ids != self._owned_profile_ids
        ):
            raise PermissionError("mcp_catalog_consumer_changed")
        previous = _PREPARATION_COMPOSITIONS.get(preparation)
        if previous is not None and previous != (composition, self):
            raise PermissionError("mcp_catalog_operation_changed")
        _PREPARATION_COMPOSITIONS[preparation] = (composition, self)

        def require_current():
            composition.require_current(type(self), self)
            preparation.require_current(self._service)
            if preparation.profile_id != self._profile_id():
                raise PermissionError("mcp_catalog_profile_changed")

        with self._decisions_lock:
            self._stamped_decisions.clear()
            if getattr(self, "_one_way_door_stamps", None) is not None:
                self._one_way_door_stamps.clear_all()
        if preparation.kill_switch:
            if self._composition_definition_ceiling:
                self._install_console_catalog([], {}, require_current)
            self._catalog = []
            self._entry_by_llm_name = {}
            self._not_connected_count = 0
            self.composed_servers = ()
            return
        # These are the same catalog's observed servers, including an explicit
        # incomplete-inventory None. The existing run cache still verifies the
        # fingerprint, stamps, settlement, epoch, key and live connections.
        self.composed_servers = preparation.composed_servers
        tools = [tool.to_hub_tool() for tool in preparation.tools]
        effective = {
            (tool.server_key, tool.name): tool.effective
            for tool in preparation.tools
        }
        self._install_console_catalog(tools, effective, require_current)

    def _install_console_catalog(self, hub_tools, effective, require_current):
        """Apply this provider's existing narrowing and run-owned naming."""
        from tldw_chatbook.MCP.permission_store import definition_hash

        # TASK-34100.13: both install paths (compose_catalog and the adopted
        # shared preparation) drop a built-in twin of a gated-off native tool.
        gated_off = getattr(self, "_gated_off_twins", frozenset())
        disabled_tool_ids = getattr(self, "_disabled_tool_ids", frozenset())
        eligible = [
            tool
            for tool in hub_tools
            if not (
                tool.server_key == "builtin:tldw_chatbook" and tool.name in gated_off
            )
            and tool.tool_id not in disabled_tool_ids
            and effective.get((tool.server_key, tool.name), _FAIL_CLOSED_STATE).state
            != "deny"
            and (
                self._maximum_tool_ids is None or tool.tool_id in self._maximum_tool_ids
            )
            and (
                self._maximum_definition_hashes is None
                or self._maximum_definition_hashes.get(tool.tool_id)
                == definition_hash(tool.description, tool.input_schema)
            )
        ]

        # Distinct servers (not tools) among the eligible, non-denied set
        # that are currently disconnected -- matches T6's "N servers
        # enabled, not connected" inspector affordance. Built-in tools are
        # never stale, so they never contribute here.
        self._not_connected_count = len(
            {tool.server_key for tool in eligible if tool.stale}
        )

        names = [llm_tool_name(tool.server_key, tool.name) for tool in eligible]
        deduped_names = dedupe_names(names)

        catalog: list[ToolCatalogEntry] = []
        entry_by_llm_name: dict[str, tuple[HubTool, EffectiveToolState]] = {}
        for tool, llm_name in zip(eligible, deduped_names):
            state = effective.get((tool.server_key, tool.name), _FAIL_CLOSED_STATE)
            catalog.append(
                ToolCatalogEntry(
                    id=llm_name,
                    name=llm_name,
                    one_line_description=tool.description,
                    source=SOURCE,
                )
            )
            entry_by_llm_name[llm_name] = (tool, state)

        if self._freeze_definition_maximum_on_compose:
            from tldw_chatbook.MCP.hub_tool_catalog import (
                maximum_needs_external_catalog,
            )

            maximum_hashes = {
                tool.tool_id: definition_hash(tool.description, tool.input_schema)
                for tool in eligible
            }
            maximum_ids = frozenset(maximum_hashes)
            needs_external = maximum_needs_external_catalog(maximum_ids)
        require_current()
        if self._freeze_definition_maximum_on_compose:
            self._maximum_tool_ids = maximum_ids
            self._maximum_definition_hashes = maximum_hashes
            self._maximum_needs_external_catalog = needs_external
            self._freeze_definition_maximum_on_compose = False
        self._catalog = catalog
        self._entry_by_llm_name = entry_by_llm_name

    def composition_key(self) -> tuple:
        """This provider's own inputs to ``compose_catalog`` (TASK-33620.15.1).

        The permission profile, plugin ownership, built-in exclusions, the
        gated-off built-in twins (TASK-34100.13) and the run's tool and
        definition maxima; with an unchanged store fingerprint, equal keys
        compose equal catalogs.
        """
        return (
            self._profile_kwargs(),
            frozenset(self._owned_profile_ids or ()),
            self._builtin_raw_name_exclusions,
            self._gated_off_twins,
            self._maximum_tool_ids,
            None
            if self._maximum_definition_hashes is None
            else frozenset(self._maximum_definition_hashes.items()),
            getattr(self, "_disabled_tool_ids", frozenset()),
        )

    def composition(self) -> tuple:
        """The composed catalog, to install into a later run's provider."""
        return (
            tuple(self._catalog),
            dict(self._entry_by_llm_name),
            self._not_connected_count,
        )

    def install_composition(self, composition: tuple) -> None:
        """Take an earlier provider's composition with an equal input key.

        Does what ``compose_catalog`` does besides reading: clears stamped
        decisions and installs the catalog (entries are frozen dataclasses).
        """
        catalog, entries, not_connected = composition
        with self._decisions_lock:
            self._stamped_decisions.clear()
            if getattr(self, "_one_way_door_stamps", None) is not None:
                self._one_way_door_stamps.clear_all()
        self._catalog = list(catalog)
        self._entry_by_llm_name = dict(entries)
        self._not_connected_count = not_connected

    def server_key_for(self, tool_name: str) -> str | None:
        """The MCP server a composed catalog tool comes from, or ``None``.

        TASK-34100.5.3: plain chat's light surface offers tools from servers
        the user added, but not chatbook's own built-in source.
        """
        entry = self._entry_by_llm_name.get(tool_name)
        return entry[0].server_key if entry is not None else None

    @property
    def not_connected_count(self) -> int:
        """Distinct eligible local servers currently disconnected (T6 affordance)."""
        return self._not_connected_count

    # -- ToolProvider protocol (sync; cache reads only) --------------------

    def list_catalog(self) -> list[ToolCatalogEntry]:
        """Return this run's composed tool catalog.

        Returns:
            The `ToolCatalogEntry` list built by the most recent
            `compose_catalog()` call -- empty before composition has run,
            or when the kill switch was on at that time.
        """
        return list(self._catalog)

    def hook_operation(self, tool_id: str) -> str | None:
        return "mcp.call" if tool_id in self._entry_by_llm_name else None

    def load_schema(self, tool_id: str) -> ToolSchema:
        """Resolve one catalog entry's invocation schema.

        Args:
            tool_id: An LLM-facing tool id from `list_catalog()` (a
                `ToolCatalogEntry.id`/`.name`), as produced by
                `MCP.tool_naming.llm_tool_name`/`dedupe_names` at
                composition time.

        Returns:
            The tool's `ToolSchema`, with `parameters` defaulted to an
            empty JSON-object schema (`{"type": "object", "properties":
            {}}`) when the underlying `HubTool` declared none.

        Raises:
            KeyError: `tool_id` is not present in the catalog built by
                the most recent `compose_catalog()` call.
        """
        entry = self._entry_by_llm_name.get(tool_id)
        if entry is None:
            raise KeyError(f"Unknown MCP tool id: {tool_id}")
        tool, _state = entry
        parameters = (
            tool.input_schema
            if tool.input_schema is not None
            else {
                "type": "object",
                "properties": {},
            }
        )
        return ToolSchema(
            id=tool_id,
            name=tool_id,
            description=tool.description,
            parameters=parameters,
        )

    # -- per-turn verdict stamps, keyed (run_id, llm_name) -----------------
    #
    # No longer same-thread: PR2a Task 6 runs sub-agents on their own
    # threads against this one shared provider, so every access below goes
    # through `_decisions_lock` and every entry is scoped to the run that
    # wrote it.

    def _owd_stamps(self) -> Any:
        stamps = getattr(self, "_one_way_door_stamps", None)
        if stamps is None:
            from tldw_chatbook.MCP.one_way_door import OneWayDoorStampStore

            stamps = OneWayDoorStampStore()
            self._one_way_door_stamps = stamps
        return stamps

    def stamp_one_way_door_call(
        self,
        run_id: str,
        call_id: str,
        tool_name: str,
        args: Mapping[str, Any] | None,
        verdict: str,
        *,
        unanswered: bool = False,
    ) -> None:
        """Record a single-use, call-id + args-bound stamp for one one-way-door call."""
        entry = getattr(self, "_entry_by_llm_name", {}).get(tool_name)
        canonical_name = entry[0].name if entry is not None else tool_name
        with self._decisions_lock:
            self._owd_stamps().record(
                run_id,
                call_id,
                verdict,
                canonical_name,
                args,
                unanswered=unanswered,
            )

    def hub_tool_for(self, llm_name: str) -> HubTool | None:
        """Return the composed ``HubTool`` for ``llm_name``, if owned."""
        entry = self._entry_by_llm_name.get(llm_name)
        return entry[0] if entry is not None else None

    def _discard_owd_stamp(self) -> None:
        stamps = getattr(self, "_one_way_door_stamps", None)
        if stamps is not None:
            stamps.discard_call(current_run_id(), current_tool_call_id())

    def clear_run_stamps(self, run_id: str) -> None:
        """Clear both ordinary and one-way-door stamps for ``run_id``."""
        with self._decisions_lock:
            self._stamped_decisions = {
                key: value
                for key, value in self._stamped_decisions.items()
                if key[0] != run_id
            }
            if getattr(self, "_one_way_door_stamps", None) is not None:
                self._one_way_door_stamps.clear_run(run_id)

    def apply_batch_decisions(self, run_id: str, decisions: dict[str, str]) -> None:
        """Replace `run_id`'s turn verdict stamps with `decisions`.

        REPLACE **within that run's slice**, not merge: any stamp `run_id`
        left over from a PRIOR turn is always cleared first (Finding F1) --
        `build_mcp_review_hook` calls this exactly once per turn that has
        any tool calls at all, including with `{}` when none of them needed
        gating, specifically so a stale stamp can never survive into a
        later turn and be misread by `invoke()`'s `stamped_decision()` peek
        as this turn's verdict. Passing `{}` therefore still CLEARS; that
        is what makes the clear-at-entry (I3) discipline work.

        What it no longer does is clear OTHER runs' slices (PR2a Task 5).
        The whole dict is shared by a parent and every sub-agent it spawns,
        so the old whole-dict replace meant any run's routine clear
        destroyed verdicts a concurrent sibling -- or the parent -- had
        already been granted and not yet consumed. Also cleared wholesale
        by `compose_catalog()` at registration time (a different,
        coarser-grained clear for stale catalogs, not a substitute for this
        per-turn one).

        Args:
            run_id: The run whose turn these decisions belong to. Only
                that run's own `invoke()` can consume them.
            decisions: This turn's `{llm_name: verdict}` map, as returned
                by the batch-approval round trip
                (`ConsoleChatController.request_mcp_approvals`). Falsy
                clears this run's slice without setting anything new.
        """
        from .approval_observation import remember_approval_contexts

        remember_approval_contexts(self, run_id, decisions)
        with self._decisions_lock:
            self._stamped_decisions = {
                key: value
                for key, value in self._stamped_decisions.items()
                if key[0] != run_id
            }
            if getattr(self, "_one_way_door_stamps", None) is not None:
                self._one_way_door_stamps.clear_run(run_id)
            for llm_name, verdict in (decisions or {}).items():
                self._stamped_decisions[(run_id, llm_name)] = approval_stamp(
                    verdict,
                    unanswered=approval_key_unanswered(decisions, llm_name),
                    allowing=(
                        "approve_once",
                        "approve_session",
                        "always_allow",
                        "allow_matching",
                    ),
                )

    def stamped_decision(self, run_id: str, llm_name: str) -> str | None:
        """Peek at `run_id`'s stamped verdict for `llm_name`, if any.

        Non-destructive on purpose (Finding F1): multiple calls to the
        same tool within one turn must ALL observe the identical stamped
        verdict, so reading here never removes it -- only
        `apply_batch_decisions` (called once per turn) ever clears a
        stamp.

        Args:
            run_id: The run consuming the verdict. A verdict stamped by a
                different run in the same tree is invisible here -- that
                isolation is the point of the per-run key.
            llm_name: The LLM-facing tool id to look up.

        Returns:
            The stamped verdict string for `llm_name` this turn, or
            `None` if it has no stamp.
        """
        stamp = self._stamped_decision_detail(run_id, llm_name)
        return stamp.decision if stamp is not None else None

    def _stamped_decision_detail(
        self, run_id: str, llm_name: str
    ) -> ApprovalStamp | None:
        with self._decisions_lock:
            return self._stamped_decisions.get((run_id, llm_name))

    def record_user_denial(self, llm_name: str) -> None:
        """Audit a card "Deny" the review hook resolved BEFORE dispatch.

        `invoke()` records every refusal it reaches, but a hook-level deny
        never reaches it: `run_agent_loop` turns any non-"proceed" verdict
        straight into the call's result and skips the dispatch chain
        entirely (`agent_runtime.py`, "a non-'proceed' verdict ... skips
        dispatch entirely"). Live on dev 3315241674 that left three
        approvals of one tool in `mcp_execution_log.jsonl` and no row at
        all for the Deny pressed on the same tool (task-32280). So the
        denial is recorded here, where it becomes final, through the same
        `record_tool_decision` seam and the same `"denied"` decision
        `_apply_verdict`'s own deny branch writes.

        No double-recording: the runtime never dispatches the call this
        denial belongs to, so `invoke()` never runs for it. A same-name
        SIBLING call the user approved is dispatched and recorded on its
        own, once, by `_execute`.

        Args:
            llm_name: The LLM-facing tool id the card refused. A name this
                provider does not own (a built-in or skill tool -- the
                review hook reviews those too) is silently ignored.
        """
        entry = self._entry_by_llm_name.get(llm_name)
        if entry is None:
            return
        self._record_decision_safe(entry[0], decision="denied")

    def record_hook_refusal(self, llm_name: str, *, timed_out: bool) -> None:
        """Audit a call the review hook refused for lacking its own approval.

        TASK-33082: when a same-name sibling was approved, the review hook
        refuses a row whose own answer timed out, is unknown or is missing,
        so `invoke()` -- which records those outcomes -- never runs for it.
        Records the decision `_apply_verdict` would have written for that
        answer.

        Args:
            llm_name: The LLM-facing tool id. A name this provider does not
                own is ignored, as in `record_user_denial`.
            timed_out: Whether the row's own answer was ``"timeout"``
                (``"denied-timeout"``); otherwise ``"denied-unresolved"``.
        """
        entry = self._entry_by_llm_name.get(llm_name)
        if entry is None:
            return
        self._record_decision_safe(
            entry[0],
            decision="denied-timeout" if timed_out else UNRESOLVED_DENIED_DECISION,
        )

    @contextlib.contextmanager
    def stamp_scope(self, run_id: str):
        """Snapshot `run_id`'s stamps on enter; RESTORE (not merge) on exit.

        C1 (probe-verified security regression), re-scoped by PR2a Task 5:
        wired as `AgentService`'s `review_state_scope` (see that class's
        own docstring comment) by
        `console_agent_bridge.ConsoleAgentBridge.run_reply`, wrapping every
        NESTED sub-agent run this provider's turn spawns. `spawn_subagent`
        runs the child's entire loop INLINE, synchronously, before the
        parent's own remaining same-batch tool calls are dispatched
        (`agent_run_tools.AgentRunTools.spawn`, called
        from `agent_runtime.run_agent_loop`'s per-call dispatch loop).
        `apply_batch_decisions` used to REPLACE the WHOLE dict every turn
        (Finding F1 -- never merged), so the child's OWN turn(s) silently
        clobbered whatever the PARENT's turn had already stamped for a
        same-named tool before the parent got to consume it -- letting a
        call the user just denied execute anyway (the child happens to
        approve the same tool name), or wiping a genuine parent approval
        (the child's own routine `apply_batch_decisions({})` clear for an
        unrelated, non-MCP tool call).

        **Per-run keying is now the real mechanism**: a child's own turn
        only ever rewrites its own `(child_run_id, ...)` keys, which is
        also the only thing that works once children run CONCURRENTLY --
        snapshot/restore is sound only for a strictly nested (LIFO) inline
        child. This is kept as belt-and-braces for that inline path, and
        because the seam is public (`_combine_state_scopes` composes this
        with the built-in gate's and the local provider's).

        Args:
            run_id: The run whose slice is snapshotted and restored --
                normally the PARENT's, whose verdicts a nested run must
                not disturb.
        """
        from .approval_observation import provider_observation_scope

        with provider_observation_scope(self, run_id, clear=False):
            with self._decisions_lock:
                snapshot = {
                    key: value
                    for key, value in self._stamped_decisions.items()
                    if key[0] == run_id
                }
                owd_snapshot = (
                    self._one_way_door_stamps.snapshot_run(run_id, clear=False)
                    if getattr(self, "_one_way_door_stamps", None) is not None
                    else None
                )
            try:
                yield
            finally:
                with self._decisions_lock:
                    self._stamped_decisions = {
                        key: value
                        for key, value in self._stamped_decisions.items()
                        if key[0] != run_id
                    }
                    self._stamped_decisions.update(snapshot)
                    if getattr(self, "_one_way_door_stamps", None) is not None:
                        if owd_snapshot is not None:
                            self._one_way_door_stamps.restore_run(run_id, owd_snapshot)
                        else:
                            self._one_way_door_stamps.clear_run(run_id)

    # -- gate resolution for the batch-review hook (worker thread) --------

    def pending_gate_for(
        self,
        llm_name: str,
        args: dict,
        call_id: str = "",
        rationale: str = "",
    ) -> MCPPendingCall | None:
        """Resolve one call's gate; return a pending descriptor iff it needs asking.

        Direct (not main-loop-submitted) call to `gate_tool_test` -- see the
        module docstring's threading decision. `None` for allow/deny: the
        caller (T6's closure) lets those flow through to `invoke()`'s own
        gate rather than duplicating that logic here. Also `None` when an
        "ask" tool already has a live session approval (Finding I1):
        `gate_tool_test` resolves from the permission store only and never
        consults session approvals, so without this check every ask-state
        tool would re-prompt on every turn even after "Approve for
        session" -- `invoke()`'s own fresh gate resolves the same tool via
        its `is_session_approved` short-circuit, so skipping the prompt
        here is exactly as correct as asking and having the user approve
        it again.

        Args:
            llm_name: The LLM-facing tool id to resolve, as reported on
                the incoming `ToolCall.name`.
            args: The tool call's raw arguments, copied verbatim into the
                returned `MCPPendingCall.arguments` (never mutated).
            call_id: The provider's per-call id, carried onto the row so the
                approval card can offer one decision per TARGET rather than
                one per tool name. Empty when the model's payload had no id
                (`ensure_tool_call_ids` fills those in for the native path);
                an empty id makes the row collapse by name, which shares one
                verdict across every same-name call in the batch.
            rationale: The call's advisory rationale (ADR-332), copied
                verbatim onto the row.

        Returns:
            An `MCPPendingCall` describing what needs asking, or `None`
            when `llm_name` is unknown to this provider, its resolved
            state doesn't need asking (`"allow"`/`"deny"`), or it already
            has a live session approval.
        """
        entry = self._entry_by_llm_name.get(llm_name)
        if entry is None:
            return None
        tool, _cached_state = entry
        if tool.tool_id in getattr(self, "_disabled_tool_ids", frozenset()):
            return None
        if self._server_session_character_write_refusal(tool) is not None:
            # TASK-33106: never ask about a call `invoke()` refuses outright --
            # an approval here could persist a grant for a call that cannot run.
            return None
        try:
            # Task 7 (controller ruling from Task 6's review): the FRESH gate
            # resolves under the ACTIVE workspace profile, never the default
            # one -- a tool set to "ask" in the named profile but "allow" in
            # default must surface its ask here, not fall through to a silent
            # default-profile execution at invoke.
            captured_profile_kwargs = self._profile_kwargs()
            state = self._persona_floor(
                self._service.gate_tool_test(tool, **captured_profile_kwargs), tool
            )
        except Exception as exc:  # noqa: BLE001 -- fail closed to "let invoke handle it"
            logger.warning(
                f"MCPToolProvider: gate_tool_test failed for {tool.server_key}/{tool.name}: {exc}"
            )
            return None
        if state.state == "deny":
            return None
        from tldw_chatbook.MCP.one_way_door import (
            ONE_WAY_DOOR_OPTIONS,
            ONE_WAY_DOOR_REASON,
            classify_invocation_one_way_door,
            format_one_way_door_warning,
        )

        owd_match = classify_invocation_one_way_door(
            tool.server_key,
            tool.name,
            args,
            tags=tool.tags,
            source=tool.source,
        )
        if owd_match is None:
            if state.state != "ask":
                return None
            if self._is_session_approved_safe(tool):
                return None
            if self._arg_rule_allows_safe(tool, args):
                # TASK-26012: a stored argument-scoped allow quiets exactly this
                # call; non-matching arguments for the same tool still ask.
                return None
        return MCPPendingCall(
            llm_name=llm_name,
            presentation_authority=self._review_authority(
                tool, captured_profile_kwargs.get("profile_id", "default")
            ),
            server_key=tool.server_key,
            tool_name=tool.name,
            server_label=tool.server_label,
            arguments=dict(args or {}),
            # TASK-1861: carry the per-call key through, or the card collapses
            # every same-name MCP call into one `xN` row with one verdict --
            # the defect the per-call re-key fixed for built-in tools.
            call_id=call_id,
            rationale=rationale,
            description=str(getattr(tool, "description", "") or "")[
                :TOOL_DESCRIPTION_CAPTURE_CAP
            ],
            reason=ONE_WAY_DOOR_REASON if owd_match is not None else _pending_reason(state),
            options=ONE_WAY_DOOR_OPTIONS if owd_match is not None else _options_for_tool(tool),
            effects=approval_effects_for_tool(tool),
            requires_individual_review=owd_match is not None,
            warning=format_one_way_door_warning(owd_match) if owd_match is not None else "",
        )

    # -- invocation (WORKER THREAD) ----------------------------------------

    def hook_target(self, server_key: str, tool_name: str) -> str | None:
        """Resolve an exact existing catalog identity; never discover or connect."""
        matches = [
            name
            for name, (tool, _state) in self._entry_by_llm_name.items()
            if tool.server_key == server_key and tool.name == tool_name
        ]
        return matches[0] if len(matches) == 1 else None

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        """Execute one tool call. WORKER THREAD. Never raises, never hangs unbounded.

        Order: the kill switch is checked FIRST (Minor 5) and wins over
        everything else, including an already-stamped verdict from this
        turn's batch review. Absent a kill-switch refusal, a stamped
        verdict from `stamped_decision()` (set by T6's batch-review
        closure earlier this turn, PEEKED not popped -- Finding F1, so
        every call sharing this turn's `tool_id` sees the same verdict)
        wins outright; absent a stamp, this resolves a fresh gate itself
        (direct `gate_tool_test` call -- see module docstring), a live
        session approval short-circuits an `"ask"` state to execute
        (decision="approved-session"), and otherwise an `"ask"` verdict
        falls back to `self._approval_callback` as a single-call list (no
        callback -> fail closed to deny).

        PR2a Task 8 (provider thread-safety audit): this whole call runs
        under `self._invoke_lock`, so at most ONE call into this provider
        instance executes at a time, fleet-wide -- see `_invoke_locked`
        (just below) for why.

        Args:
            tool_id: The LLM-facing tool id to invoke (a
                `ToolCatalogEntry.id`/`.name`).
            args: The tool call's raw arguments.

        Returns:
            A `ToolResult`: `ok=True` with the formatted, redacted,
            length-capped result content on success; `ok=False` with a
            length-capped, always-non-empty `error` on refusal or
            failure. Never raises.
        """
        from .automatic_work_runtime import current_automatic_work

        with self._serialized_invocation() as admitted:
            if not admitted:
                self._discard_owd_stamp()
                return ToolResult.blocked("hook_mcp_authority_refused")
            try:
                check_mcp_invocation_policies()
            except PermissionError:
                self._discard_owd_stamp()
                return ToolResult.blocked("hook_mcp_authority_refused")
            automatic_work = current_automatic_work()
            if automatic_work is not None:
                try:
                    automatic_work.check()
                except Exception as exc:  # noqa: BLE001 -- no authority, no approval or tool work
                    self._discard_owd_stamp()
                    return ToolResult(
                        ok=False,
                        error=str(exc)[:_MAX_ERROR_CHARS],
                        dispatch_state="not_started",
                    )
            return self._invoke_locked(tool_id, args)

    @contextlib.contextmanager
    def _serialized_invocation(self):
        """Retain hook lifetime custody while waiting for this normal owner."""
        policies = current_mcp_invocation_policies()
        if not policies:
            with self._invoke_lock:
                yield True
            return
        acquired = False
        try:
            try:
                with contextlib.ExitStack() as waits:
                    for policy in policies:
                        waits.enter_context(policy.wait_scope("provider"))
                    while not acquired:
                        check_mcp_invocation_policies()
                        acquired = self._invoke_lock.acquire(timeout=0.05)
                check_mcp_invocation_policies()
            except PermissionError:
                yield False
                return
            yield True
        finally:
            if acquired:
                self._invoke_lock.release()

    def _invoke_locked(self, tool_id: str, args: dict) -> ToolResult:
        """``invoke()``'s actual body -- entered ONLY while holding
        `self._invoke_lock`. Do not call this directly; call `invoke()`.

        Per spec (Docs/superpowers/specs/2026-08-08-supervisor-agent-fleet-
        design.md) §5's corrections table: "Tool providers were written
        under one-run-at-a-time dispatch ... Phase-2 thread-safety audit
        (MCP control-plane client, local tools, gated builtins). Unaudited
        provider => per-provider execution lock on invoke (throttle, not
        break). MCP starts locked until proven otherwise." PR2a Task 8's
        audit (see that task's report) found `BuiltinToolProvider` and
        `LocalToolProvider` safe under concurrent `invoke()` by inspection
        (read-only/immutable per-instance state, or state already guarded
        by its own lock) and left them unlocked; THIS provider is the one
        the spec calls out by name, for a reason the audit could not rule
        out by reading Python alone: `_execute()` below hands off to
        `self._service.execute_hub_tool(...)`, which for a LOCAL external
        MCP server ultimately reads/writes that server's own stdio pipe
        through an `MCPClient` session -- a request/response protocol this
        codebase has never exercised with two requests in flight on the
        same session at once (server-source tools are explicitly out of
        scope per this module's own docstring, i.e. genuinely unaudited,
        not merely unlikely to be a problem). Two concurrent fleet agents
        both calling an MCP tool is exactly the scenario the fleet makes
        routine.

        This lock SERIALIZES every call into this ONE provider instance
        across the whole fleet -- a throughput throttle on MCP tool calls
        specifically (a call blocks for up to the provider's own timeout
        plus its result-wait slack while holding the lock), not a break in
        concurrency: builtin, local, and Library tool calls from the same
        fleet turn have their own provider instances and are unaffected,
        and a queued MCP call still eventually runs rather than failing.

        What would let a future task remove this: proving (not assuming)
        that `MCPClient`'s local-server transport safely multiplexes
        concurrent request/response pairs on one session -- e.g. a
        request-id-keyed reader loop in `MCPClient` itself -- or giving
        each concurrently-live run its own subprocess/session instead of
        sharing this provider's one `self._service`. Absent either, this
        lock is the correctness boundary, not merely a performance choice.
        """
        entry = self._entry_by_llm_name.get(tool_id)
        if entry is None:
            self._discard_owd_stamp()
            return ToolResult(
                ok=False,
                error=f"Unknown MCP tool: {tool_id}"[:_MAX_ERROR_CHARS],
                dispatch_state="not_started",
            )
        tool, _cached_state = entry
        if tool.tool_id in getattr(self, "_disabled_tool_ids", frozenset()):
            self._discard_owd_stamp()
            return ToolResult.blocked(
                f"Tool disabled for this chat session: {tool.tool_id}"[:_MAX_ERROR_CHARS]
            )
        call_args = dict(args or {})

        if current_mcp_invocation_policies():
            try:
                self._check_current_definition(tool)
            except Exception:  # noqa: BLE001 -- hook authority fails closed
                self._discard_owd_stamp()
                self._safe_side_effect(
                    lambda: self._service.record_tool_decision(
                        tool.server_key, tool.name,
                        decision=UNRESOLVED_DENIED_DECISION,
                        initiator="agent", error_category="definition_changed",
                    ),
                    tool, what="record hook definition refusal",
                )
                return ToolResult.blocked("hook_mcp_definition_changed")

        # Cheap hardening (Minor 5): a kill switch flipped after
        # compose_catalog() (or between a T6 batch-review stamp and this
        # dispatch) must still block execution -- checked before the
        # stamped-verdict short-circuit below so even an earlier-this-turn
        # approval cannot bypass it.
        if self._kill_switch_engaged():
            # task-32280 fix round: the SWITCH refused, not the user and not
            # this tool's Allow/Ask/Off setting -- a reader who wants the
            # call to work must go to the switch, so the row says so.
            self._discard_owd_stamp()
            self._record_decision_safe(tool, decision=KILL_SWITCH_DENIED_DECISION)
            return ToolResult.blocked(KILL_SWITCH_REFUSAL)

        # TASK-33106: refuse a server session's character write before any
        # stamped verdict or fresh approval can persist a grant for it.
        # Nobody was asked (`pending_gate_for` shows no card for it), so the
        # audit row is a policy refusal, with the reason as its error.
        refusal = self._server_session_character_write_refusal(tool)
        if refusal is not None:
            self._discard_owd_stamp()
            self._record_decision_safe(
                tool, decision=POLICY_DENIED_DECISION, error=refusal
            )
            return ToolResult.blocked(refusal)

        from tldw_chatbook.MCP.one_way_door import (
            ONE_WAY_DOOR_OPTIONS,
            ONE_WAY_DOOR_REASON,
            classify_invocation_one_way_door,
            format_one_way_door_warning,
        )

        owd_match = classify_invocation_one_way_door(
            tool.server_key,
            tool.name,
            call_args,
            tags=tool.tags,
            source=tool.source,
        )
        if owd_match is None:
            # PR2a Task 5: only THIS run's own stamp may resolve this call. The
            # `ToolProvider.invoke` Protocol has no run parameter, so the
            # dispatching run id rides `run_context` (bound by `AgentService`
            # around each invocation -- see that module's docstring). Outside
            # any run this is `""`, which matches no stamp a review hook ever
            # writes, so such a call falls through to the fresh gate below --
            # the same path it took before batch review existed.
            stamped = (
                None
                if current_mcp_invocation_policies()
                else self._stamped_decision_detail(current_run_id(), tool_id)
            )
            # A raw None remains absent, even when its metadata wrapper exists.
            if stamped is not None and stamped.decision is not None:
                return self._apply_verdict(
                    stamped.decision,
                    tool,
                    call_args,
                    unanswered=stamped.approval_decision is None,
                )

        try:
            # Task 7 (controller ruling from Task 6's review): same fix as
            # `pending_gate_for` above -- the fresh gate resolves under the
            # ACTIVE workspace profile, so a named-profile "ask" beats a
            # default-profile "allow" here too (an approval round, never a
            # silent execution).
            captured_profile_kwargs = self._profile_kwargs()
            state = self._persona_floor(
                self._service.gate_tool_test(tool, **captured_profile_kwargs), tool
            )
        except Exception as exc:  # noqa: BLE001 -- invoke() must never raise
            self._discard_owd_stamp()
            return ToolResult(
                ok=False,
                error=str(exc)[:_MAX_ERROR_CHARS],
                dispatch_state="not_started",
            )

        if state.state == "deny":
            # task-32280: `DENY_REFUSAL` tells the model this was the
            # permissions being Off, so the audit row says the same. Plain
            # "denied" is now reserved for a person's card Deny ("Denied by
            # you" in Audit) -- one bucket for both made "what did I
            # refuse?" unanswerable.
            self._discard_owd_stamp()
            self._record_decision_safe(tool, decision=POLICY_DENIED_DECISION)
            return ToolResult.blocked(DENY_REFUSAL, approval_decision="denied")

        call_id = current_tool_call_id()
        if owd_match is not None:
            owd_detail = (
                None
                if current_mcp_invocation_policies()
                or getattr(self, "_one_way_door_stamps", None) is None
                else self._one_way_door_stamps.pop_verified_detail(
                    current_run_id(), call_id, tool.name, call_args
                )
            )
            if owd_detail is not None:
                owd_verdict, owd_unanswered = owd_detail
                return self._apply_verdict(
                    owd_verdict,
                    tool,
                    call_args,
                    unanswered=owd_unanswered,
                    one_way_door=True,
                )
        else:
            if state.state == "allow":
                return self._execute(tool, call_args, decision="allowed")

            if self._is_session_approved_safe(tool):
                # Finding I1: a live session approval is a DIFFERENT decision
                # than a permanent "allow" state -- keep the audit vocabulary
                # (and the model-facing execution record) distinct so Findings
                # mode can tell "server default was allow" apart from "the
                # user approved this session".
                return self._reviewed_result(
                    self._execute(tool, call_args, decision=APPROVED_SESSION_DECISION),
                    approval_decision="approved",
                )

            # state == "ask"
            if self._arg_rule_allows_safe(tool, call_args):
                return self._execute(tool, call_args, decision="allowed")
        if self._approval_callback is None or any(
            not policy.allow_approval for policy in current_mcp_invocation_policies()
        ):
            # Same `DENY_REFUSAL` copy, same audit token (task-32280): there
            # was no surface to ask on, so nobody was shown a card and
            # nobody said no.
            self._record_decision_safe(tool, decision=POLICY_DENIED_DECISION)
            return ToolResult.blocked(DENY_REFUSAL)

        pending = MCPPendingCall(
            llm_name=tool_id,
            presentation_authority=self._review_authority(
                tool, captured_profile_kwargs.get("profile_id", "default")
            ),
            server_key=tool.server_key,
            tool_name=tool.name,
            server_label=tool.server_label,
            arguments=call_args,
            call_id=call_id if owd_match is not None else "",
            reason=ONE_WAY_DOOR_REASON if owd_match is not None else _pending_reason(state),
            options=ONE_WAY_DOOR_OPTIONS if owd_match is not None else _options_for_tool(tool),
            effects=approval_effects_for_tool(tool),
            requires_individual_review=owd_match is not None,
            warning=format_one_way_door_warning(owd_match) if owd_match is not None else "",
        )
        try:
            with contextlib.ExitStack() as waits:
                for policy in current_mcp_invocation_policies():
                    policy.check()
                    waits.enter_context(policy.wait_scope("approval"))
                decisions = self._approval_callback([pending])
            check_mcp_invocation_policies()
        except Exception as exc:  # noqa: BLE001 -- invoke() must never raise
            return ToolResult(
                ok=False,
                error=str(exc)[:_MAX_ERROR_CHARS],
                dispatch_state="not_started",
            )
        # TASK-294: default to a DISTINCT sentinel, not "deny" -- a missing
        # verdict means nobody decided, and collapsing it into "deny" here
        # is what used to blame the user (or the permissions) for a refusal
        # no one made. `_apply_verdict`'s fall-through maps it to
        # `UNRESOLVED_REFUSAL`; the fail-closed posture is unchanged.
        from .approval_observation import remember_approval_contexts

        remember_approval_contexts(self, current_run_id(), decisions or {})
        decision_key = (
            call_id
            if (owd_match is not None and call_id and call_id in (decisions or {}))
            else tool_id
        )
        verdict = (decisions or {}).get(decision_key, "unresolved")
        result = self._apply_verdict(
            verdict,
            tool,
            call_args,
            unanswered=approval_key_unanswered(decisions or {}, decision_key),
            one_way_door=owd_match is not None,
        )
        from .approval_provenance import append_denial_reason

        error = append_denial_reason(result.error, decisions or {}, decision_key)
        return result if error == result.error else replace(result, error=error)

    # -- internals ----------------------------------------------------------

    def _persona_floor(
        self, state: EffectiveToolState, tool: HubTool
    ) -> EffectiveToolState:
        """Apply the persona `require_confirmation` floor to a fresh gate
        state; identity when no persona policy provider is wired.

        Narrowing-only (`allow` -> `ask`); a `None` policy or a raise from
        the provider leaves the state untouched rather than blocking the
        call -- the persona floor never widens or invents refusals.
        """
        if self._persona_policy_provider is None:
            return state
        try:
            policy = self._persona_policy_provider()
        except Exception as exc:  # noqa: BLE001 -- a broken provider never blocks invoke
            # TASK-39060: constant message; the forwarder appends the class.
            logger.bind(exception_type=type(exc).__name__).warning(
                "MCPToolProvider: persona_policy_provider failed"
            )
            return state
        if policy is None:
            return state
        # Lazy import (boot budget, ADR-097): invoke-time gate only.
        from tldw_chatbook.Agents.persona_policy import persona_floor_state

        return persona_floor_state(state, policy, tool.name)

    def _profile_kwargs(self) -> dict[str, str]:
        """Keyword args threading the active permission profile into the
        service's profile-aware permission seams.

        Workspace assistant defaults (Task 6). Returns ``{}`` when the
        active profile is ``"default"``: the production service treats a
        bare call and ``profile_id="default"`` as byte-identical, but this
        provider's contract is also exercised against signature-exact
        service doubles that predate profiles and reject the keyword
        outright (see ``Tests/Agents/test_mcp_tool_provider.py``'s own
        "no ``**kwargs`` masking" rule), so the default-profile path keeps
        calling exactly as it did before profiles existed. Only a genuinely
        NAMED profile changes the call shape.

        Returns:
            ``{"profile_id": <id>}`` for a named active profile, else
            ``{}`` (omit the keyword entirely).
        """
        profile_id = self._profile_id()
        return {} if profile_id == "default" else {"profile_id": profile_id}

    def _kill_switch_engaged(self) -> bool:
        """Best-effort, never-raise read of the service's kill switch.

        Guarded (``getattr``/``try``) rather than a direct call: unlike
        ``compose_catalog`` (main-loop, once at registration -- a raise
        there is acceptable to surface), ``invoke()`` must never raise, and
        a fake/test double may not define this method at all.
        """
        getter = getattr(self._service, "get_kill_switch", None)
        if not callable(getter):
            return False
        try:
            return bool(getter())
        except Exception as exc:  # noqa: BLE001 -- a read failure must not block execution
            logger.warning(
                f"MCPToolProvider: get_kill_switch failed during invoke: {exc}"
            )
            return False

    def _review_authority(self, tool: HubTool, profile_id: str) -> ApprovalAuthority:
        """Explain an unresolved ask without carrying rule bodies into the UI."""
        from tldw_chatbook.Chat.approval_presentation import profile_authority

        owner = profile_authority("mcp", profile_id, tool.server_label, "tool_name")
        try:
            lookup = getattr(self._service, "list_tool_arg_rules", None)
            if callable(lookup):
                rules = lookup(tool.server_key, tool.name, profile_id=profile_id)
                if isinstance(rules, list) and rules:
                    return replace(owner, has_saved_inputs=True)
        except Exception:
            logger.debug("Saved-input hint unavailable during MCP review")
        return owner

    def _arg_rule_allows_safe(
        self, tool: HubTool, args: Mapping[str, Any] | dict
    ) -> bool:
        """TASK-26012: whether a stored argument-scoped rule quiets this call.

        Duck-typed and fail-closed: a service without the capability (or a
        raising one) means no rule matched. The store enforces the rug-pull
        hash and the high-risk floor internally.
        """
        checker = getattr(self._service, "arg_rule_allows_call", None)
        if not callable(checker):
            return False
        try:
            return bool(checker(tool, dict(args or {}), **self._profile_kwargs()))
        except Exception as exc:  # noqa: BLE001 -- a broken rule read never allows
            logger.warning(
                f"MCPToolProvider: arg_rule_allows_call failed for {tool.server_key}/{tool.name}: {exc}"
            )
            return False

    def _is_session_approved_safe(self, tool: HubTool) -> bool:
        try:
            return bool(
                self._service.is_session_approved(
                    tool.server_key, tool.name, **self._profile_kwargs()
                )
            )
        except Exception as exc:  # noqa: BLE001 -- a read failure must not deny silently-wrongly
            logger.warning(
                f"MCPToolProvider: is_session_approved failed for {tool.server_key}/{tool.name}: {exc}"
            )
            return False

    def _reviewed_result(self, result: ToolResult, *, approval_decision) -> ToolResult:
        projected = replace(result, approval_decision=approval_decision)
        capture = _result_capture.get()
        if capture is not None:
            capture._reproject(self, result, projected)
        return projected

    def _apply_verdict(
        self,
        verdict: str,
        tool: HubTool,
        args: dict,
        *,
        unanswered: bool = False,
        one_way_door: bool = False,
    ) -> ToolResult:
        """Apply one verdict's side effects (if any), then execute or refuse.

        `"approve_once"` has no side effect; `"approve_session"` writes the
        in-memory session cache (T2's `approve_for_session`); `"always_allow"`
        persists a tool-level allow keyed to this call's live `HubTool` (the
        rug-pull guard's definition hash); `"timeout"`/`"deny"`/anything
        unrecognized fail closed to the exact model-facing refusal copy.

        Minor 4: a stamped verdict is PEEKED, not popped (Finding F1), so
        TWO calls to the same tool id in one turn both run through here with
        the identical `"approve_session"`/`"always_allow"` verdict -- each
        re-triggers `approve_for_session`/`set_tool_state`. This is
        harmless today, not an apply-once bug: `approve_for_session` just
        re-adds the same key to an in-memory set, and `set_tool_state`
        persists the same last-write-wins `"allow"` state keyed by the same
        live `HubTool` hash -- both idempotent, so a redundant second call
        wastes a little I/O but changes nothing observable. Left as a
        documented redundancy rather than an apply-once guard, which would
        need its own per-turn "already applied" state to track and would
        only ever save that one redundant write.
        """
        if not one_way_door:
            from tldw_chatbook.MCP.one_way_door import classify_invocation_one_way_door

            one_way_door = (
                classify_invocation_one_way_door(
                    tool.server_key,
                    tool.name,
                    args,
                    tags=tool.tags,
                    source=tool.source,
                )
                is not None
            )
        if one_way_door and verdict not in {"timeout", "unresolved"}:
            from tldw_chatbook.MCP.one_way_door import coerce_one_way_door_verdict

            verdict = coerce_one_way_door_verdict(verdict)
        if verdict == "approve_once":
            return self._reviewed_result(
                self._execute(tool, args, decision="approved"),
                approval_decision=None if unanswered else "approved",
            )
        if verdict == "approve_session":
            already_approved = self._is_session_approved_safe(tool)
            self._safe_side_effect(
                lambda: self._service.approve_for_session(
                    tool.server_key, tool.name, **self._profile_kwargs()
                ),
                tool,
                what="approve_for_session",
            )
            decision = APPROVED_SESSION_DECISION if already_approved else "approved"
            return self._reviewed_result(
                self._execute(tool, args, decision=decision),
                approval_decision=None if unanswered else "approved",
            )
        if verdict == "allow_matching":
            if set(tool.tags) & HIGH_RISK_TAGS:
                # R22: `arg_rule_allows` refuses for these tools, so the
                # rule would be stored and never consulted. Degrade to a
                # one-time approval rather than persist dead state.
                logger.debug(
                    "MCPToolProvider: allow_matching not persisted for "
                    f"{tool.server_key}/{tool.name} -- high-risk tags are "
                    "never quieted by an argument rule; approving once"
                )
                return self._reviewed_result(
                    self._execute(tool, args, decision="approved"),
                    approval_decision=None if unanswered else "approved",
                )
            # TASK-26012: persist an allow scoped to EXACTLY the displayed
            # arguments (AC#3) -- never a whole-tool allow. Rug-pull hashing
            # happens service-side against this live HubTool.
            self._safe_side_effect(
                lambda: self._service.add_tool_arg_rule(
                    tool.server_key,
                    tool.name,
                    args=dict(args),
                    tool=tool,
                    **self._profile_kwargs(),
                ),
                tool,
                what="add_tool_arg_rule",
            )
            return self._reviewed_result(
                self._execute(tool, args, decision="approved"),
                approval_decision=None if unanswered else "approved",
            )
        if verdict == "always_allow":
            self._safe_side_effect(
                lambda: self._service.set_tool_state(
                    tool.server_key,
                    tool.name,
                    "allow",
                    tool=tool,
                    # Task 6: persist into the ACTIVE workspace profile so
                    # the grant resolves where this provider's catalog
                    # resolves -- not silently into the default profile.
                    **self._profile_kwargs(),
                ),
                tool,
                what="set_tool_state",
            )
            return self._reviewed_result(
                self._execute(tool, args, decision="approved"),
                approval_decision=None if unanswered else "approved",
            )
        if verdict == "timeout":
            self._record_decision_safe(tool, decision="denied-timeout")
            return ToolResult.blocked(TIMEOUT_REFUSAL)
        if verdict == "deny":
            # TASK-294: an explicit card "Deny" gets USER provenance -- a
            # person said no to this call; the permissions were not Off.
            self._record_decision_safe(tool, decision="denied")
            return ToolResult.blocked(
                USER_DENY_REFUSAL, approval_decision=None if unanswered else "denied"
            )
        # An unrecognized or MISSING verdict fails closed -- but blaming the
        # user here would be the same provenance lie in the other direction:
        # nobody decided anything. Neutral copy, still a refusal -- and the
        # AUDIT record agrees with the transcript (review finding: the first
        # version recorded plain "denied" here, so Decision-filtered audit
        # views reported an explicit denial nobody made). Mirrors the
        # existing "denied-timeout" vocabulary.
        self._record_decision_safe(tool, decision=UNRESOLVED_DENIED_DECISION)
        return ToolResult.blocked(UNRESOLVED_REFUSAL)

    def _safe_side_effect(
        self, fn: Callable[[], None], tool: HubTool, *, what: str
    ) -> None:
        from .approval_observation import (
            approval_contexts_scope,
            provider_approval_contexts,
            publish_grant_application,
        )

        grant_writer = what in {
            "approve_for_session", "set_tool_state", "add_tool_arg_rule"
        }
        contexts = provider_approval_contexts(self, tool.name) if grant_writer else ()
        try:
            with approval_contexts_scope(contexts):
                if grant_writer and not callable(getattr(self._service, what, None)):
                    publish_grant_application(
                        "not_applied", error_code="writer_unavailable"
                    )
                else:
                    fn()
        except Exception as exc:  # noqa: BLE001 -- preserve best-effort side effects
            if grant_writer:
                with approval_contexts_scope(contexts):
                    publish_grant_application("failed", error_code="writer_failed")
            logger.warning(
                f"MCPToolProvider: {what} failed for {tool.server_key}/{tool.name}: {exc}"
            )

    def _record_decision_safe(
        self, tool: HubTool, *, decision: str, error: str | None = None
    ) -> None:
        try:
            self._service.record_tool_decision(
                tool.server_key,
                tool.name,
                decision=decision,
                initiator="agent",
                error=error,
            )
        except Exception as exc:  # noqa: BLE001 -- best-effort audit trail only
            logger.warning(
                f"MCPToolProvider: record_tool_decision failed for {tool.server_key}/{tool.name}: {exc}"
            )

    def _check_current_definition(self, tool: HubTool) -> None:
        """Use the actual service's live definition owner when available."""
        check = getattr(self._service, "tool_definition_current", None)
        if callable(check) and not check(tool):
            raise PermissionError("hook_mcp_definition_changed")

    def _check_result_permission(self, tool, args, decision):
        """Read normal current gates without consuming a grant or prompting."""
        from .persona_policy import PersonaToolPolicy, persona_floor_state

        # Result acceptance requires a positive read; the ordinary display
        # path's best-effort fallback cannot mint native effects on failure.
        if self._service.get_kill_switch():
            raise PermissionError("hook_mcp_permission_changed")
        state = self._service.gate_tool_test(tool, **self._profile_kwargs())
        if self._persona_policy_provider is not None:
            policy = self._persona_policy_provider()
            if policy is not None:
                if not isinstance(policy, PersonaToolPolicy):
                    raise PermissionError("hook_mcp_persona_unavailable")
                state = persona_floor_state(state, policy, tool.name)
        if state.state not in {"allow", "ask"}:
            raise PermissionError("hook_mcp_permission_changed")
        if (
            decision == "allowed"
            and state.state != "allow"
            and not self._arg_rule_allows_safe(tool, args)
        ):
            raise PermissionError("hook_mcp_permission_changed")
        if (
            decision == APPROVED_SESSION_DECISION
            and not self._is_session_approved_safe(tool)
        ):
            raise PermissionError("hook_mcp_permission_changed")
        if decision not in {"allowed", "approved", APPROVED_SESSION_DECISION}:
            raise PermissionError("hook_mcp_grant_unavailable")

    def _result_currentness(self, tool, args, decision) -> Callable[[], None]:
        """Bind the original call's identity; this check cannot execute a tool."""
        from .automatic_work_runtime import current_automatic_work

        original_context = copy_context()
        profile = self._profile_kwargs()
        arguments = json.dumps(args, sort_keys=True, allow_nan=False)
        automatic_work = current_automatic_work()

        def check():
            if self._profile_kwargs() != profile:
                raise PermissionError("hook_mcp_profile_changed")
            if not any(
                current_tool == tool
                for current_tool, _state in self._entry_by_llm_name.values()
            ):
                raise PermissionError("hook_mcp_definition_changed")
            self._check_current_definition(tool)
            if automatic_work is not None:
                automatic_work.check()
            self._check_result_permission(tool, json.loads(arguments), decision)

        return lambda: original_context.copy().run(check)

    def _check_passive_result_permission(self, tool, args, decision, profile):
        """Read original grant policy only; never reactivate or invoke a call."""
        if self._profile_kwargs() != profile:
            raise PermissionError("hook_mcp_result_profile_changed")
        self._check_current_definition(tool)
        self._check_result_permission(tool, args, decision)

    def _execute(self, tool: HubTool, args: dict, *, decision: str) -> ToolResult:
        """Run the tool via the main loop. NEVER raises, NEVER hangs unbounded.

        Submits `service.execute_hub_tool(...)` to `self._main_loop` via
        `asyncio.run_coroutine_threadsafe` (the only I/O this provider
        cross-thread-submits -- see the module docstring) and bounds the
        wait at the configured per-call timeout plus a fixed slack. Every
        exception along this path (the submit itself on a dead/closed loop,
        `concurrent.futures.TimeoutError`, or any exception the coroutine
        raised) is caught here and converted to a truncated error
        `ToolResult` -- this method must never propagate. For goals, a timed-out
        call retains its worker until the actual client coroutine settles;
        transport cleanup does not establish the outcome of remote effects.
        Ordinary Console and fleet calls keep their bounded cancellation path.

        Args:
            tool: The resolved `HubTool` to execute.
            args: The call's arguments, passed through unchanged.
            decision: The audit decision string this call was authorized
                under (e.g. `"allowed"`/`"approved"`/`"approved-session"`),
                forwarded to `execute_hub_tool` and the same service owner's
                coordinated best-effort bridge audit on submission/wait failure.

        Returns:
            A `ToolResult`: `ok=True` with the formatted result on
            success; `ok=False` with a non-empty, length-capped `error`
            on any failure. Never raises.
        """
        # TASK-33106: re-checked here in case the session's backend changed
        # between `invoke()`'s own check and execution.
        refusal = self._server_session_character_write_refusal(tool)
        if refusal is not None:
            self._record_decision_safe(tool, decision=decision, error=refusal)
            return ToolResult.blocked(refusal)
        future: concurrent.futures.Future | None = None
        execution_coroutine = None
        automatic_work = None
        task_authorization = None
        task_effect_started = False
        observation = MCPDispatchObservation()
        execution_completed = threading.Event()
        result_currentness = None
        started = time.monotonic()
        typed_entry = getattr(self._service, "execute_hub_tool_result", None)
        execute = (
            typed_entry if callable(typed_entry) else self._service.execute_hub_tool
        )
        try:
            from .automatic_work_runtime import current_automatic_work
            from .execution_capacity import current_execution_owner
            from .run_context import current_run_actor, use_run_actor
            from .workflow_task_scope import (
                check_mcp_task_provider,
                check_task_provider,
                current_task_authorization,
            )

            task_authorization = current_task_authorization()
            task_owner = current_execution_owner()
            task_actor = current_run_actor()
            task_tool_id = next(
                (
                    name
                    for name, entry in self._entry_by_llm_name.items()
                    if entry[0] is tool
                ),
                "",
            )
            check_task_provider(self, task_tool_id, args)

            automatic_work = current_automatic_work()
            if _result_capture.get() is not None:
                result_currentness = self._result_currentness(tool, args, decision)
                _result_capture.get()._permission = MCPResultPermission(
                    self,
                    tool,
                    json.dumps(args, sort_keys=True, allow_nan=False),
                    decision,
                    tuple(self._profile_kwargs().items()),
                )
            if automatic_work is not None:
                # An approval may have arrived after this chain stopped.
                automatic_work.check()
            timeout = self._service._tool_call_timeout() + _RESULT_WAIT_SLACK_SECONDS

            # Task 4 (PR-T3): the same schema `tool.input_schema` the Hub
            # workbench's Test Tool form renders from -- named argument
            # NAMES only, never values, so an agent-initiated run is
            # audited with real provenance instead of the pre-Task-4
            # always-empty `argument_names: []`.
            def create_execution():
                # Legacy adapters remain executable but cannot produce qualified
                # history until they accept the optional reviewed fingerprint.
                approval_metadata = {}
                if decision == "approved":
                    try:
                        parameters = inspect.signature(execute).parameters
                    except (TypeError, ValueError):
                        parameters = {}
                    if "approval_definition_hash" in parameters:
                        from tldw_chatbook.MCP.permission_store import definition_hash

                        approval_metadata["approval_definition_hash"] = definition_hash(
                            tool.description, tool.input_schema
                        )
                return execute(
                    tool.server_key,
                    tool.name,
                    args,
                    initiator="agent",
                    decision=decision,
                    registered_argument_names=schema_argument_names(tool.input_schema),
                    **approval_metadata,
                )

            async def execute_observed():
                check_mcp_invocation_policies()
                return await create_execution()

            policies = current_mcp_invocation_policies()
            # Ordinary submissions retain their exact original coroutine and
            # transfer/close contract. Only hooks need this completion observer.
            if policies:
                from tldw_chatbook.MCP.activation import tool_io_scope

                from .activation import (
                    _guard as agent_guard,
                    execution as agent_execution,
                )

                sources = agent_guard.captured_sources(None)

                @contextlib.contextmanager
                def agent_scope():
                    with (
                        agent_guard.worker_isolation(),
                        agent_execution(sources=sources),
                    ):
                        yield

                async def execute_hook():
                    # The agent worker supplied observations. Its native state
                    # cannot be borrowed by either the client task or the I/O worker.
                    with agent_guard.worker_isolation():
                        async with tool_io_scope(
                            agent_scope, bindings=(agent_guard.context,)
                        ):
                            return await execute_observed()

                execution_factory = execute_hook
            else:
                execution_factory = create_execution

            if task_authorization is not None:
                from tldw_chatbook.MCP.tool_dispatch import tool_dispatch_check

                prior_factory = execution_factory

                async def execute_task_authorized():
                    nonlocal task_effect_started
                    with (
                        task_authorization.scope(),
                        task_owner.activate(),
                        use_run_actor(task_actor),
                    ):

                        async def check_task():
                            return await check_mcp_task_provider(
                                self, task_tool_id, args
                            )

                        await check_task()
                        task_effect_started = True
                        with tool_dispatch_check(native=check_task):
                            return await prior_factory()

                execution_factory = execute_task_authorized

            if automatic_work is not None:
                from tldw_chatbook.MCP.tool_dispatch import tool_dispatch_check

                from .automatic_work_runtime import check_automatic_work_for_mcp

                async def execute_authorized():
                    # Scheduling on the main loop can itself wait. Bind the
                    # captured authority and check again at actual dispatch.
                    with automatic_work.scope():
                        await check_automatic_work_for_mcp(automatic_work)
                        if automatic_work.goal is not None:
                            from tldw_chatbook.MCP.permission_store import (
                                definition_hash,
                            )

                            from .automatic_work_budget import AutomaticWorkRefused

                            binding = next(
                                (
                                    item
                                    for item in automatic_work.goal.goal.request.tool_scope.mcp_bindings
                                    if item.server_key == tool.server_key
                                    and item.tool_name == tool.name
                                ),
                                None,
                            )
                            if (
                                binding is None
                                or binding.definition_sha256
                                != definition_hash(tool.description, tool.input_schema)
                            ):
                                raise AutomaticWorkRefused("mcp_binding_changed")
                        with tool_dispatch_check(
                            native=lambda: check_automatic_work_for_mcp(automatic_work)
                        ):
                            return await execution_factory()

                invocation_factory = execute_authorized
            else:
                invocation_factory = execution_factory
            if policies or automatic_work is not None:

                async def execute_completed():
                    # Publish actual return only after all receiving guards and
                    # scopes unwind, including admission-before-callback refusal.
                    try:
                        return await invocation_factory()
                    finally:
                        execution_completed.set()

                execution_coroutine = execute_completed()
            else:
                execution_coroutine = invocation_factory()
            with observe_dispatch(observation):
                future = asyncio.run_coroutine_threadsafe(
                    execution_coroutine,
                    self._main_loop,
                )
            if policies and policies[-1].on_bridge is not None:
                policies[-1].on_bridge(
                    MCPBridgeObservation(future, observation, execution_completed)
                )
            raw_result = future.result(timeout=timeout)
            check_mcp_invocation_policies()
        except Exception as exc:  # noqa: BLE001 -- the never-raise/never-hang contract
            if future is None and execution_coroutine is not None:
                try:
                    execution_coroutine.close()
                except Exception:
                    pass
            # Finding F3: `future` may still be unbound here if
            # `run_coroutine_threadsafe` itself raised (e.g. a dead/closed
            # loop) -- guard before cancelling rather than assuming the
            # submit succeeded.
            if future is not None:
                # Finding 2: best-effort cancel lingering future on timeout/cancellation.
                if automatic_work is not None and automatic_work.goal is not None:
                    # Keep the native worker until the actual coroutine finally settles.
                    try:
                        future.result()
                    except BaseException:  # noqa: BLE001,S110 - original failure is reported after actual cleanup
                        pass
                    execution_completed.wait()
                else:
                    try:
                        future.cancel()
                    except Exception:
                        pass
            # Fixed diagnostics cannot disclose arbitrary remote exception text.
            error = "mcp_execution_failed"
            if future is None or (
                task_authorization is not None and not task_effect_started
            ):
                dispatch_state = "not_started"
            elif isinstance(
                exc,
                (concurrent.futures.TimeoutError, concurrent.futures.CancelledError),
            ):
                # cancel() acknowledges the Future, not termination of its coroutine.
                dispatch_state = "uncertain"
            elif callable(typed_entry):
                dispatch_state = observation.state
            else:
                dispatch_state = "settled"
            # Future completion and service audit publication race independently.
            # The unified owner coordinates a single best-effort append attempt.
            if future is None or isinstance(
                exc,
                (concurrent.futures.TimeoutError, concurrent.futures.CancelledError),
            ):
                bridge_audit = getattr(self._service, "_record_bridge_failure", None)
                if callable(bridge_audit):
                    try:
                        bridge_audit(
                            tool.server_key,
                            tool.name,
                            observation=observation,
                            dispatch_state=dispatch_state,
                            duration_ms=int((time.monotonic() - started) * 1000),
                            argument_names=set(args),
                            registered_argument_names=schema_argument_names(
                                tool.input_schema
                            ),
                            decision=decision,
                        )
                    # Best-effort audit cannot mask the execution failure.
                    except Exception as audit_exc:  # noqa: BLE001
                        logger.warning(
                            "MCP bridge audit unavailable (exception_type={})",
                            type(audit_exc).__name__,
                        )
                else:
                    # Unqualified duck-typed adapters retain their legacy contract.
                    self._record_decision_safe(
                        tool,
                        decision=decision,
                        error="bridge execution failed: mcp_execution_failed",
                    )
            from .agent_models import RunTerminationReason
            from .automatic_work_budget import AutomaticWorkRefused

            reason = None
            if automatic_work is not None and automatic_work.goal is not None:
                reason = (
                    exc.termination_reason
                    if isinstance(exc, AutomaticWorkRefused)
                    else RunTerminationReason.PREFLIGHT_REFUSED
                    if future is None
                    else RunTerminationReason.UNKNOWN_EFFECT
                )
            return ToolResult(
                ok=False,
                error=error,
                dispatch_state=dispatch_state,
                termination_reason=reason,
            )
        return self._format_result(raw_result, current=result_currentness)

    def _format_result(self, raw_result: Any, *, current=None) -> ToolResult:
        projected = self._format_display_result(raw_result)
        capture = _result_capture.get()
        if capture is not None and isinstance(raw_result, MCPToolResult):
            capture._record(self, raw_result, projected, current)
        return projected

    def _server_session_character_write_refusal(self, tool: HubTool) -> str | None:
        """Refuse ADR-183's character writes from a server-backed session.

        TASK-33106: the standalone MCP server refuses these writes in server
        mode (TASK-32955), but the in-process runtime a Console agent reaches
        cannot know the calling session. This provider is composed per run,
        so it checks that run's own session, and refuses with the Console
        character tools' own message.

        Args:
            tool: The tool about to execute.

        Returns:
            The refusal message, or ``None`` when the call may run.
        """
        if (
            self._runtime_source_provider is None
            or tool.server_key != BUILTIN_MCP_SERVER_KEY
            or tool.name not in CHARACTER_WRITE_TOOLS
        ):
            return None
        try:
            source = self._runtime_source_provider()
        except Exception:  # noqa: BLE001 -- _execute never raises; fail closed
            source = "server"
        if source != "server":
            return None
        # Lazy: the character tool module is not otherwise loaded at boot.
        from tldw_chatbook.Tools.character_tool_service import SERVER_REFUSAL

        return SERVER_REFUSAL

    def _format_display_result(self, raw_result: Any) -> ToolResult:
        dispatch_state = "settled"
        try:
            if isinstance(raw_result, MCPToolResult):
                dispatch_state = raw_result.dispatch_state
                if raw_result.transport_error or raw_result.is_error:
                    return ToolResult(
                        ok=False,
                        error=raw_result.transport_error or "mcp_tool_error",
                        dispatch_state=dispatch_state,
                    )
                raw_result = project_tool_result(raw_result)
            if isinstance(raw_result, Mapping):
                if _has_non_text_content(raw_result):
                    return ToolResult(
                        ok=True,
                        content=NON_TEXT_PLACEHOLDER,
                        dispatch_state=dispatch_state,
                    )
                content = json.dumps(redact_mapping(raw_result), default=str)
            else:
                # Legacy injected services retain display-only compatibility.
                content = str(raw_result)
            return ToolResult(
                ok=True,
                content=content[:_MAX_RESULT_CHARS],
                dispatch_state=dispatch_state,
            )
        except Exception:  # noqa: BLE001
            # Fixed diagnostics never include remote exception text.
            return ToolResult(
                ok=False,
                error="mcp_result_format_failed",
                dispatch_state=dispatch_state,
            )


def _capture_controller_inputs(function):
    keyword_defaults = function.__kwdefaults__
    closure = function.__closure__
    return (
        function.__defaults__,
        keyword_defaults,
        tuple(dict.items(keyword_defaults)) if keyword_defaults is not None else (),
        closure,
        tuple((cell, cell.cell_contents) for cell in closure or ()),
    )


def _controller_inputs_current(function, inputs):
    defaults, keyword_defaults, keyword_items, closure, cells = inputs
    if (
        function.__defaults__ is not defaults
        or function.__kwdefaults__ is not keyword_defaults
        or function.__closure__ is not closure
    ):
        return False
    if keyword_defaults is not None:
        if type(keyword_defaults) is not dict:  # exact built-in inputs
            return False
        current_items = tuple(dict.items(keyword_defaults))
        if len(current_items) != len(keyword_items) or not all(
            current_key is key and current_value is value
            for (current_key, current_value), (key, value) in zip(
                current_items, keyword_items
            )
        ):
            return False
    if len(closure or ()) != len(cells):
        return False
    try:
        return all(
            current_cell is cell and current_cell.cell_contents is contents
            for current_cell, (cell, contents) in zip(closure or (), cells)
        )
    except ValueError:
        return False


_CONTROLLER_INPUTS_CHECK = (
    _controller_inputs_current,
    _controller_inputs_current.__code__,
    _controller_inputs_current.__globals__,
)


def _controller_inputs_checker_current():
    original, code, namespace = _CONTROLLER_INPUTS_CHECK
    return (
        type(_controller_inputs_current) is FunctionType
        and _controller_inputs_current is original
        and original.__code__ is code
        and original.__globals__ is namespace
        and namespace is globals()
        and original.__defaults__ is None
        and original.__kwdefaults__ is None
        and original.__closure__ is None
    )


# TASK-34561: captured at defining-module completion, before consumer imports.
_CONTROLLER_COMPOSE_MODULE = sys.modules[__name__]
_CONTROLLER_COMPOSE_FACTORY = MCPToolProvider
_CONTROLLER_COMPOSITIONS = weakref.WeakSet()
_PREPARATION_COMPOSITIONS = weakref.WeakKeyDictionary()
_CONTROLLER_COMPOSE_METHODS = tuple(
    (
        name,
        function,
        function.__code__,
        function.__globals__,
        _capture_controller_inputs(function),
    )
    for name in (
        "__init__",
        "_init_decision_state",
        "compose_catalog",
        "_compose_catalog",
        "adopt_console_preparation",
        "_install_console_catalog",
        "list_catalog",
    )
    for function in (vars(MCPToolProvider)[name],)
)
_CONTROLLER_COMPOSE_COUNT_PROPERTY = vars(MCPToolProvider)["not_connected_count"]
_CONTROLLER_COMPOSE_COUNT_GETTER = (
    _CONTROLLER_COMPOSE_COUNT_PROPERTY.fget,
    _CONTROLLER_COMPOSE_COUNT_PROPERTY.fget.__code__,
    _CONTROLLER_COMPOSE_COUNT_PROPERTY.fget.__globals__,
    _capture_controller_inputs(_CONTROLLER_COMPOSE_COUNT_PROPERTY.fget),
)


def observe_controller_catalog_entry(
    underlying: object, tool_id: str,
) -> tuple[object, tuple[HubTool, EffectiveToolState] | None]:
    """Read a stock table and its current entry without invoking the provider."""
    table = inspect.getattr_static(underlying, "_entry_by_llm_name", None)
    entry = (
        table.get(tool_id)
        if type(underlying) is _CONTROLLER_COMPOSE_FACTORY
        and type(table) is dict
        else None
    )
    return table, entry


def controller_factory_current(factory) -> bool:
    if (
        sys.modules.get(__name__) is not _CONTROLLER_COMPOSE_MODULE
        or MCPToolProvider is not _CONTROLLER_COMPOSE_FACTORY
        or factory is not _CONTROLLER_COMPOSE_FACTORY
        or not all(
            vars(owner).get(name) is function
            and type(function) is FunctionType
            and function.__code__ is code
            and function.__globals__ is namespace
            and namespace is vars(_CONTROLLER_COMPOSE_MODULE)
            for owner, name, function, code, namespace, _inputs in _CONTROLLER_COMPOSE_HELPERS
        )
        or not _controller_inputs_checker_current()
        or not all(
            _controller_inputs_current(function, inputs)
            for _owner, _name, function, _code, _namespace, inputs in _CONTROLLER_COMPOSE_HELPERS
        )
    ):
        return False
    for name, original, code, namespace, inputs in _CONTROLLER_COMPOSE_METHODS:
        current = vars(factory).get(name)
        if not (
            type(current) is FunctionType
            and current is original
            and current.__code__ is code
            and current.__globals__ is namespace
            and namespace is vars(_CONTROLLER_COMPOSE_MODULE)
            and _controller_inputs_current(current, inputs)
        ):
            return False
    descriptor = vars(factory).get("not_connected_count")
    getter, code, namespace, inputs = _CONTROLLER_COMPOSE_COUNT_GETTER
    return (
        descriptor is _CONTROLLER_COMPOSE_COUNT_PROPERTY
        and type(descriptor) is property
        and descriptor.fget is getter
        and getter.__code__ is code
        and getter.__globals__ is namespace
        and namespace is vars(_CONTROLLER_COMPOSE_MODULE)
        and _controller_inputs_current(getter, inputs)
    )


def console_preparation_pipeline_current(preparation_source, binding=None):
    """Qualify detached-data methods before executing a supplied result callback."""
    binding = binding or preparation_source._CONSOLE_PREPARATION_CHECK
    checker, code, namespace, inputs = binding
    return (
        sys.modules.get(preparation_source.__name__) is preparation_source
        and preparation_source._CONSOLE_PREPARATION_CHECK is binding
        and preparation_source.preparation_pipeline_current is checker
        and type(checker) is FunctionType
        and checker.__code__ is code
        and checker.__globals__ is namespace
        and namespace is vars(preparation_source)
        and _controller_inputs_checker_current()
        and _controller_inputs_current(checker, inputs)
        and checker()
    )


class _ControllerCatalogComposition:
    """Strong provenance for one composition; never stores a kill decision."""

    def __init__(self, factory, service, snapshot, captured):
        self.factory = factory
        self.service = service
        self.snapshot = snapshot
        self.captured = captured
        self.pipeline_checker = snapshot._CONTROLLER_PIPELINE_CHECK

    def require_current(self, factory, provider=None):
        checker, code, namespace, inputs = self.pipeline_checker
        if not (
            controller_factory_current(factory)
            and factory is self.factory
            and sys.modules.get(self.snapshot.__name__) is self.snapshot
            and self.snapshot.controller_precheck_pipeline_current is checker
            and checker.__code__ is code
            and checker.__globals__ is namespace
            and namespace is vars(self.snapshot)
            and checker()
            and self.snapshot._controller_inputs_current(checker, inputs)
            and self.snapshot.standard_console_catalog_sources(self.service)
        ):
            raise PermissionError("mcp_catalog_source_changed")
        self.captured.require_current()
        for field, slot in (
            ("catalog_reader", "store.bundle"),
            ("store_loader", "store.load"),
            ("inventory_reader", "local.inventory"),
            ("effective_reader", "service.effective"),
            ("audit_writer", "service.audit"),
            ("permission_reader", "permission.load"),
        ):
            if not self.snapshot._same_callback(
                getattr(self.captured, field), self.captured.method_bindings[slot]
            ):
                raise PermissionError("mcp_catalog_source_changed")
        if provider is not None:
            if (
                type(provider) is not self.factory
                or provider._service is not self.service
            ):
                raise PermissionError("mcp_catalog_owner_changed")
            for (
                name,
                original,
                _code,
                _namespace,
                _inputs,
            ) in _CONTROLLER_COMPOSE_METHODS:
                if name.startswith("__"):
                    continue
                callback = getattr(provider, name, None)
                if not (
                    isinstance(callback, MethodType)
                    and callback.__self__ is provider
                    and callback.__func__ is original
                ):
                    raise PermissionError("mcp_catalog_source_changed")


def capture_standard_controller_composition(factory, service):
    """Qualify the one stock route whose own compose performs a fresh switch read."""
    if not controller_factory_current(factory):
        return None
    from tldw_chatbook.MCP import console_snapshot as snapshot

    checker, code, namespace, inputs = snapshot._CONTROLLER_PIPELINE_CHECK
    if not (
        snapshot.controller_precheck_pipeline_current is checker
        and type(checker) is FunctionType
        and checker.__code__ is code
        and checker.__globals__ is namespace
        and namespace is vars(snapshot)
        and checker()
        and snapshot._controller_inputs_current(checker, inputs)
        and snapshot.standard_console_catalog_sources(service)
    ):
        return None
    captured = snapshot._CapturedSources(service, capture_catalog=True)
    owner = _ControllerCatalogComposition(factory, service, snapshot, captured)
    owner.require_current(factory)
    _CONTROLLER_COMPOSITIONS.add(owner)
    return owner


_CONTROLLER_CAPTURE_ORIGINAL = (
    capture_standard_controller_composition,
    capture_standard_controller_composition.__code__,
    capture_standard_controller_composition.__globals__,
    _capture_controller_inputs(capture_standard_controller_composition),
)
_CONTROLLER_COMPOSITION_CLASS = _ControllerCatalogComposition
_CONTROLLER_COMPOSE_HELPERS = tuple(
    (
        owner,
        name,
        function,
        function.__code__,
        function.__globals__,
        _capture_controller_inputs(function),
    )
    for owner, name in (
        (_CONTROLLER_COMPOSE_MODULE, "_controller_inputs_current"),
        (_CONTROLLER_COMPOSE_MODULE, "_controller_inputs_checker_current"),
        (_CONTROLLER_COMPOSE_MODULE, "controller_factory_current"),
        (_CONTROLLER_COMPOSE_MODULE, "console_preparation_pipeline_current"),
        (_CONTROLLER_COMPOSE_MODULE, "capture_standard_controller_composition"),
        (_ControllerCatalogComposition, "__init__"),
        (_ControllerCatalogComposition, "require_current"),
    )
    for function in (vars(owner)[name],)
)


class CollisionFilteredMCPProvider:
    """View over a composed MCP provider that hides collision-excluded entries.

    Registered into the run's registry INSTEAD OF the raw provider, so
    ``ToolCatalogRegistry.list_catalog()`` (a raw sweep across every
    registered provider) never surfaces a shadowed MCP entry either --
    mirrors ``_non_colliding_skill_entries``'s own raw-catalog exclusion
    invariant (a colliding skill is filtered out before ``SkillToolProvider``
    is even constructed, so its catalog never contains it). MCP tools are
    already fully composed by the time this run sees them (T3: composed
    once, by the caller, on the main loop), so this wraps rather than
    reconstructs -- a read-time filter only. The underlying provider's own
    state (its composed catalog, per-turn decision stamps) is never
    touched, and ``invoke``/``load_schema`` are simple pass-throughs: a
    filtered-out tool id can never reach them anyway, since the registry's
    own owner/name caches are built exclusively from this wrapper's
    (already-filtered) ``list_catalog()``.
    """

    def __init__(self, provider: Any, allowed_names: frozenset[str]) -> None:
        self._provider = provider
        self._allowed_names = allowed_names

    def list_catalog(self) -> list[ToolCatalogEntry]:
        return [
            entry
            for entry in self._provider.list_catalog()
            if entry.name in self._allowed_names
        ]

    def hook_operation(self, tool_id: str) -> str | None:
        if not any(entry.id == tool_id for entry in self.list_catalog()):
            return None
        classify = getattr(self._provider, "hook_operation", None)
        return classify(tool_id) if callable(classify) else None

    def load_schema(self, tool_id: str) -> ToolSchema:
        return self._provider.load_schema(tool_id)

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        return self._provider.invoke(tool_id, args)


NATIVE_COLLISION_FILTERED_MCP_PROVIDER = CollisionFilteredMCPProvider
