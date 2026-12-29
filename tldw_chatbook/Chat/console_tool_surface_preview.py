"""What the Console context meter counts for the next send's tools.

TASK-34100.5.3 AC#5. The send preflight, its capacity check and the context
meter ask the agent bridge for ``preview_tool_surface(resolution)``. The
answer has to agree with what the send will disclose, so it is never a list
remembered from an earlier send: it is the send's own first-request schema
planner (``build_first_request_schema_plan``) re-run against the resolution
and the request the caller is assessing (``preflight_tool_surface``). A tool set
that fits a 1M-token window directly can need progressive discovery, or no
tools at all, on an 8,192-token one (review round 1, F2: the remembered 1M
rows made the preflight refuse sends on a small model as unable to fit); and
one that fits beside a short conversation can be dropped beside a long one
(review round 2, V2-1/R2-1: sized against a one-row stand-in, the meter held
a chat for compaction over 3,351 tokens of tools the send never carried).

What the planner is re-run over (``ToolSurfacePlanInputs``):

* **Light surface** -- the config-derived light set
  (``plain_chat_tool_surface.light_surface_tool_schemas``, narrowed by the
  same ``light_surface_allowed_tools`` the send applies), plus the tools from
  the user's own sources (MCP servers they added, Library tools, an armed
  shell) that this session's last send carried.
* **Full surface** -- the catalog and planner inputs of this session's last
  full-surface send, else of the most recent one in any session, else the
  bridge's shared registry. The first full-surface send after the switch is
  composed after the preflight runs (``ConsoleChatController._run_agent_
  reply``), so until one has gone out the meter cannot see the composed
  local, MCP and skill tools; the planner still sizes that send itself.

Every remembered catalog is a frozen copy of schemas (``SchemaCatalog``),
never a provider, so remembering one keeps no MCP connection, Library
handle or shell alive.
"""

from __future__ import annotations

import dataclasses
import threading
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from tldw_chatbook.Agents.agent_models import (
    AgentConfig,
    RunBudget,
    ToolCatalogEntry,
    ToolSchema,
)
from tldw_chatbook.Agents.plain_chat_tool_surface import tool_kill_switch_engaged

#: Sessions whose last send the meter remembers (oldest dropped first).
MAX_REMEMBERED_SESSIONS = 32

#: The one-row request the planner is re-run with when the caller has no
#: request to size against. It needs an active user request to count a
#: request at all: with a local reasoning-replay policy (every llama.cpp
#: resolution carries one) the count projects history around it, and with no
#: messages it raised "A Console provider request requires an active request"
#: -- which the planner swallows into a tool-less plan, so the meter counted
#: no tools for requests that carried the light set (live, review round 1).
_PREVIEW_REQUEST: tuple[dict[str, str], ...] = ({"role": "user", "content": "."},)


def split_session_prompt(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Split a provider request the way a send does before it plans.

    ``ConsoleChatController._run_agent_reply`` takes a leading system row as
    the session's prompt and hands the rest to the planner as the
    conversation; the meter's re-plan does the same so both size one request.

    Returns:
        ``(session_system_prompt, conversation_rows)``.
    """
    rows = [dict(row) for row in messages]
    if rows and rows[0].get("role") == "system":
        return str(rows[0].get("content", "")), rows[1:]
    return "", rows


@dataclasses.dataclass(frozen=True, slots=True)
class ToolSurfacePreview:
    """Selected provider representation; remembered composition is an estimate."""

    system_prompt: str | None = None
    tools: tuple[Mapping[str, Any], ...] = ()

    def request_messages(self, messages: Sequence[Mapping[str, Any]]) -> list[dict]:
        """Replace only the session prompt for request accounting."""
        rows = [dict(row) for row in messages]
        if self.system_prompt is None:
            return rows
        system = rows.pop(0) if rows and rows[0].get("role") == "system" else {}
        return [{**system, "role": "system", "content": self.system_prompt}, *rows]

    def restore_session_prompt(
        self, rows: list[dict], original: Sequence[Mapping[str, Any]]
    ) -> list[dict]:
        """Return session inputs to dispatch, which composes its own run prompt."""
        if self.system_prompt is None:
            return rows
        session_system = (
            [dict(original[0])]
            if original and original[0].get("role") == "system"
            else []
        )
        return [*session_system, *rows[1:]]


def tool_surface_preview_prefix(bridge, messages, turn_skill_bindings, session_id):
    """Keep the preview's branch and callback order on its original loop."""
    native = (
        True
        if bridge._native_tools_enabled is None
        else bool(bridge._native_tools_enabled())
    )
    prompt, conversation = split_session_prompt(messages)
    memory = bridge._surface_memory()
    light = bridge.light_surface_for(turn_skill_bindings, session_id=session_id)
    return native, prompt, conversation, memory, light


def session_disabled_tools_for_bridge(
    bridge: Any | None, session_id: str | None
) -> frozenset[str]:
    """Read live per-session disabled canonical tool IDs from a bridge's store."""
    if bridge is None or session_id is None:
        return frozenset()
    store = getattr(bridge, "_store", None)
    if store is None:
        return frozenset()
    try:
        session = next(
            (item for item in store.sessions() if item.id == session_id),
            None,
        )
    except Exception:  # noqa: BLE001 -- preview never fails a send on store errors
        return frozenset()
    overrides = getattr(session, "tool_overrides", None)
    if overrides is None:
        return frozenset()
    disabled = getattr(overrides, "disabled_tools", ())
    return frozenset(disabled or ())


def preview_tool_surface(
    bridge,
    resolution,
    *,
    session_id,
    messages,
    turn_skill_bindings,
    disabled_tools: Collection[str] | None = None,
    _prepared=None,
):
    """Run the original planner over this synchronous or owned observation."""
    from . import console_agent_bridge as owner

    if isinstance(disabled_tools, (str, bytes)):
        raise TypeError(
            "disabled_tools must be a collection of canonical tool ids, not str or bytes"
        )
    effective_disabled = (
        session_disabled_tools_for_bridge(bridge, session_id)
        if disabled_tools is None
        else frozenset(disabled_tools)
    )
    prefix, available = (
        _prepared
        if _prepared is not None
        else (
            tool_surface_preview_prefix(
                bridge, messages, turn_skill_bindings, session_id
            ),
            None,
        )
    )
    native, session_prompt, conversation, memory, light = prefix
    if light:
        inputs = light_surface_plan_inputs(
            memory.light_sources(session_id),
            local_tools_available=(
                bridge.light_surface_local_tools_available()
                if available is None
                else available
            ),
            session_system_prompt=session_prompt,
            previous_config=memory.light_config(session_id),
            disabled_tools=effective_disabled,
            user_source_mcp_ids=memory.light_source_mcp_ids(session_id),
        )
    else:
        workspace_id = None
        if session_id and bridge._store is not None:
            try:
                workspace_id = bridge._store.session_workspace_id(session_id)
            except KeyError:
                pass
        budget = owner.workspace_run_budget(workspace_id)
        inputs = memory.full_inputs(session_id)
        if inputs is None:
            inputs = shared_registry_plan_inputs(
                bridge._registry, bridge._allowed_tools, budget
            )
        else:
            # The remembered catalog can come from another chat. Resolve
            # launch eligibility for the next send without mutating it.
            inputs = dataclasses.replace(
                inputs, config=dataclasses.replace(inputs.config, budget=budget)
            )
    return inputs.preview(
        resolution,
        native_tools=native,
        messages=conversation,
        session_system_prompt=session_prompt,
        turn_skill_bindings=turn_skill_bindings,
        disabled_tools=effective_disabled,
    )


_UNSET = object()


async def owned_preflight_tool_surface(
    controller,
    resolution,
    *,
    session_id,
    messages,
    agent_tools_enabled,
    turn_skill_bindings=(),
    _capacity_assessor=None,
    _gateway=None,
    _prepare=None,
    app=_UNSET,
):
    """Retain only the stock switch read; all planning stays on the caller loop."""
    from functools import partial
    import inspect

    from tldw_chatbook.Agents import plain_chat_tool_surface
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.MCP import console_snapshot
    from .console_agent_bridge import (
        _CONSOLE_TOOL_PREVIEW_METHODS,
        _CONSOLE_PREVIEW_KILL_SOURCE,
        _CONSOLE_PREVIEW_APP_KILL_SOURCE,
        _PREVIEW_KILL_SERVICE_VIEW,
        _PreviewAppToolKillSwitch,
        _preview_stock_app_kill_switch,
    )
    from .console_change_review_read import _function_current
    from .console_received_dispatch import (
        preparation_native_runner,
        stock_native_methods,
    )

    if _capacity_assessor is not None and not stock_capacity_assessor(
        controller, _capacity_assessor
    ):
        return None
    bridge = controller._agent_bridge if agent_tools_enabled else None
    kwargs = dict(
        session_id=session_id,
        messages=messages,
        turn_skill_bindings=turn_skill_bindings,
    )
    if bridge is None:
        return preflight_tool_surface(bridge, resolution, **kwargs)
    callback = getattr(bridge, "_tool_kill_switch", None)
    runtime = getattr(controller, "_hooks_v2_runtime", None)
    app = runtime._app if runtime is not None else (None if app is _UNSET else app)
    try:
        app_sources = vars(app)
    except TypeError:
        return preflight_tool_surface(bridge, resolution, **kwargs)
    service = app_sources.get("unified_mcp_service")

    def stock_switch():
        if not _function_current(_CONSOLE_PREVIEW_KILL_SOURCE):
            return False
        if type(callback) is partial:
            return (
                callback.func is tool_kill_switch_engaged
                and callback.func is _CONSOLE_PREVIEW_KILL_SOURCE[0]
                and len(callback.args) == 1
                and callback.args[0] is app
                and not callback.keywords
            )
        return (
            type(callback) is _PreviewAppToolKillSwitch
            and plain_chat_tool_surface.AppToolKillSwitch is _PreviewAppToolKillSwitch
            and plain_chat_tool_surface._KillSwitchServiceView
            is _PREVIEW_KILL_SERVICE_VIEW
            and _preview_stock_app_kill_switch(callback, app)
            and inspect.getattr_static(callback, "__call__", None)
            is _CONSOLE_PREVIEW_APP_KILL_SOURCE[0]
            and _function_current(_CONSOLE_PREVIEW_APP_KILL_SOURCE)
            and plain_chat_tool_surface.tool_kill_switch_engaged
            is _CONSOLE_PREVIEW_KILL_SOURCE[0]
        )

    if not (
        bridge is not None
        and stock_native_methods(bridge, _CONSOLE_TOOL_PREVIEW_METHODS)
        and stock_switch()
        and console_snapshot.controller_precheck_pipeline_current()
        and console_snapshot.standard_console_sources(service)
    ):
        return preflight_tool_surface(bridge, resolution, **kwargs)
    try:
        prefix = tool_surface_preview_prefix(
            bridge, messages, turn_skill_bindings, session_id
        )
    except Exception:  # noqa: BLE001 - preserve the optional estimate's failure policy.
        return ToolSurfacePreview()
    available = None
    if prefix[-1]:
        captured = console_snapshot._CapturedSources(service)
        revision = controller.store.session_settings_revision(session_id)
        gateway = controller.provider_gateway if _gateway is None else _gateway
        prepare = (
            getattr(gateway, "prepare_chat_request", None)
            if _prepare is None
            else _prepare
        )
        prepare_slot = inspect.getattr_static(gateway, "prepare_chat_request", None)

        def current():
            if (
                controller._agent_bridge is not bridge
                or getattr(controller, "_hooks_v2_runtime", None) is not runtime
                or (runtime is not None and runtime._app is not app)
                or bridge._tool_kill_switch is not callback
                or not stock_switch()
                or vars(app).get("unified_mcp_service") is not service
                or controller.provider_gateway is not gateway
                or inspect.getattr_static(gateway, "prepare_chat_request", None)
                is not prepare_slot
                or (
                    _capacity_assessor is not None
                    and not stock_capacity_assessor(controller, _capacity_assessor)
                )
                or controller.store.session_settings_revision(session_id) != revision
                or not stock_native_methods(bridge, _CONSOLE_TOOL_PREVIEW_METHODS)
                or not console_snapshot.controller_precheck_pipeline_current()
            ):
                raise RecoveryRequired("console_snapshot_owner_changed")
            captured.require_current()

        if not console_snapshot._same_callback(
            getattr(gateway, "prepare_chat_request", None), prepare
        ):
            raise RecoveryRequired("console_snapshot_owner_changed")
        from .console_run_start_tools import (
            keep_preview_switch,
            preview_switch_anchor,
            proven_preview_switch,
        )

        # TASK-33620.15.52 (owner, 2026-11-06): a read the permission file's
        # stamp proves current answers here, on the loop, without the hop --
        # only while the service's producers are admitted: paused, the hop's
        # read meets the same refusal it always met.
        try:
            with service._producer_lifetime.operation():
                engaged = proven_preview_switch(captured.permission)
        except RecoveryRequired:
            engaged = None
        if engaged is not None:
            current()
            available = not engaged
        else:

            def read():
                try:
                    with service._producer_lifetime.operation():
                        anchor = preview_switch_anchor(
                            service, captured.permission_owner()
                        )
                        engaged = bool(service.get_kill_switch())
                        keep_preview_switch(anchor, engaged)
                        return not engaged
                except Exception:  # noqa: BLE001 - the original switch reader treats failure as engaged.
                    return False

            available = await preparation_native_runner(
                controller,
                session_id,
                require_current=current,
                app=app,
            )(read)
    try:
        return bridge.preview_tool_surface(
            resolution, **kwargs, _prepared=(prefix, available)
        )
    except Exception:  # noqa: BLE001 - an unavailable estimate never breaks a send.
        return ToolSurfacePreview()


def stock_capacity_assessor(controller, callback):
    """Only the original synchronous assessor accepts the private surface."""
    from .console_chat_controller import _CONTEXT_CAPACITY_CALLBACKS
    from .console_received_dispatch import stock_native_methods

    methods = tuple(
        (name, function, code)
        for name, function, code, *_ in _CONTEXT_CAPACITY_CALLBACKS
    )
    return bool(
        methods
        and getattr(callback, "__self__", None) is controller
        and getattr(callback, "__func__", None) is methods[0][1]
        and stock_native_methods(controller, methods)
    )


def context_overflow_cause(decision, resolved, capacity, *, non_compactable):
    """Name why compacting cannot make an over-limit send fit (TASK-34350).

    Args:
        decision: The preflight's compaction decision.
        resolved: The request's ``ResolvedConsoleContextPolicy``.
        capacity: The prepared request's ``ConsoleRequestCapacity``.
        non_compactable: The calling owner's live decision token.

    Returns:
        The cause, or ``None`` when the window itself is unknown.
    """
    from .console_context_budget_copy import ContextOverflowCause

    window = capacity.context_window_tokens
    if (
        window is not None
        and window - capacity.effective_response_tokens - capacity.safety_margin_tokens
        <= 0
    ):
        return ContextOverflowCause.NO_INPUT_CAPACITY
    if resolved.available_conversation_capacity_tokens == 0:
        return ContextOverflowCause.MANDATORY_EXCEEDS
    if decision is non_compactable:
        return ContextOverflowCause.NOTHING_TO_COMPACT
    return None


def context_overflow_alert(
    self, decision, resolved, capacity, prepared_before, resolution
):
    """Share stream/precommit overflow copy through the delegate's live readers."""
    if decision not in {
        self.read_global_CompactionDecision().UNKNOWN_WINDOW,
        self.read_global_CompactionDecision().NON_COMPACTABLE,
    }:
        return None
    if not prepared_before.known_overflow:
        return None
    if (
        resolved.policy.failure_behavior
        is self.read_global_CompactionFailureBehavior().OMIT_OLDER_CONTEXT
    ):
        return None
    from .console_context_budget_copy import (
        MODEL_WINDOW_SETTING,
        context_overflow_alert_copy,
    )

    cause = self.read_global__context_overflow_cause()(decision, resolved, capacity)
    if cause is not None:
        return context_overflow_alert_copy(
            cause,
            model=resolution.model or "the selected model",
            window_tokens=capacity.context_window_tokens,
            window_estimated=capacity.limit_source == "estimated",
            response_tokens=capacity.effective_response_tokens,
            input_ceiling_tokens=capacity.effective_input_ceiling_tokens,
        )
    limiting_reason = (
        resolved.validation_errors[0]
        if resolved.validation_errors
        else "The effective model input ceiling is unavailable."
    )
    return (
        "This request cannot fit the selected model. "
        f"{limiting_reason} Summarizing older turns cannot make "
        "enough room. Set the model's context window in "
        f"{MODEL_WINDOW_SETTING}, or reduce mandatory context or "
        "the response maximum."
    )


def assess_request_capacity_only(
    self,
    *,
    session_id,
    owner,
    resolution,
    provider_messages,
    prepare,
    agent_tools_enabled,
    assessment_sink,
    turn_skill_bindings=(),
    surface=None,
):
    """Original capacity calculation with the delegate's live collaborators."""
    if surface is None:
        surface = preflight_tool_surface(
            self.read_controller__agent_bridge() if agent_tools_enabled else None,
            resolution,
            session_id=session_id,
            messages=provider_messages,
            turn_skill_bindings=turn_skill_bindings,
        )
    prepared = prepare(
        resolution,
        surface.request_messages(provider_messages),
        tools=list(surface.tools),
        apply_safety_window=owner.ephemeral,
    )
    capacity = prepared.capacity
    try:
        global_overrides = self.read_controller__global_context_policy_overrides()()
    except Exception:
        global_overrides = None
    resolved = self.read_global_resolve_context_policy()(
        capacity=self.read_global_ConsoleContextCapacity()(
            model_context_window_tokens=capacity.context_window_tokens,
            model_window_verified=capacity.safety_verified,
            provider_input_cap_tokens=capacity.provider_input_cap_tokens,
            response_reservation_tokens=capacity.effective_response_tokens,
            safety_margin_tokens=capacity.safety_margin_tokens,
            mandatory_input_tokens=(
                prepared.accounting.non_compactable_tokens
                - prepared.accounting.memory_tokens
            ),
        ),
        global_overrides=global_overrides,
        conversation_overrides=owner.context_policy_overrides,
    )
    decision = self.read_global_decide_compaction()(
        resolved,
        conversation_tokens=(
            prepared.accounting.memory_tokens + prepared.accounting.compactable_tokens
        ),
        compactable_units=0,
    )
    budget = resolved.effective_conversation_budget_tokens or 0
    assessment_sink(
        self.read_global_ContextCompactionHold()(
            session_id=session_id,
            used_tokens=(
                prepared.accounting.memory_tokens
                + prepared.accounting.compactable_tokens
            ),
            trigger_tokens=int(budget * resolved.policy.trigger_ratio),
            budget_tokens=budget,
            estimated=False,
        ),
        decision,
        self.read_controller__context_overflow_alert()(
            decision, resolved, capacity, prepared, resolution
        ),
    )


def preflight_tool_surface(
    bridge: Any | None,
    resolution: Any,
    *,
    session_id: str | None,
    messages: Sequence[Mapping[str, Any]],
    turn_skill_bindings: tuple[str, ...] = (),
) -> ToolSurfacePreview:
    """Project this request with the bridge's planner, without owning sources."""
    preview = getattr(bridge, "preview_tool_surface", None)
    try:
        if callable(preview):
            return preview(
                resolution,
                session_id=session_id,
                messages=messages,
                turn_skill_bindings=turn_skill_bindings,
            )
        legacy = getattr(bridge, "preview_tool_schemas", None)
        if callable(legacy):
            return ToolSurfacePreview(
                tools=tuple(
                    legacy(resolution, session_id=session_id, messages=messages)
                )
            )
    except Exception:  # noqa: BLE001 -- an unavailable estimate never breaks a send
        pass
    return ToolSurfacePreview()


def preflight_tool_rows(
    bridge: Any | None,
    resolution: Any,
    *,
    session_id: str | None,
    messages: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Compatibility projection of native rows; fenced schemas live in the prompt."""
    return list(
        preflight_tool_surface(
            bridge, resolution, session_id=session_id, messages=messages
        ).tools
    )


class SchemaCatalog:
    """A frozen copy of the tool schemas one send could disclose.

    It answers ``list_catalog``/``load_schema`` like a registry, which is all
    the schema planner reads.
    """

    def __init__(
        self,
        pairs: Sequence[tuple[ToolCatalogEntry, ToolSchema]],
        *,
        review_owner_present: bool = False,
    ) -> None:
        self._review_owner_present = review_owner_present
        self._entries = tuple(entry for entry, _schema in pairs)
        self._schemas = {entry.id: schema for entry, schema in pairs}

    @classmethod
    def from_schemas(
        cls, schemas: Sequence[ToolSchema], *, source: str
    ) -> SchemaCatalog:
        """Wrap bare schemas, cataloguing each under its own id."""
        return cls(
            [
                (
                    ToolCatalogEntry(
                        id=schema.id,
                        name=schema.name,
                        one_line_description=(schema.description or "").split("\n")[0],
                        source=source,
                    ),
                    schema,
                )
                for schema in schemas
            ]
        )

    @classmethod
    def from_registry(cls, registry: Any, names: Collection[str]) -> SchemaCatalog:
        """Copy the schemas of ``names`` out of a composed registry.

        An entry whose schema cannot be loaded is left out (a preview counts
        what it can).
        """
        wanted = frozenset(names)
        pairs: list[tuple[ToolCatalogEntry, ToolSchema]] = []
        try:
            entries = registry.list_catalog()
        except Exception:  # noqa: BLE001 -- an unreadable registry copies nothing
            return cls(())
        for entry in entries:
            if entry.name not in wanted:
                continue
            try:
                pairs.append((entry, registry.load_schema(entry.id)))
            except Exception:  # noqa: BLE001 -- skip what cannot be loaded
                continue
        owner_query = getattr(registry, "resolve_owner_for_name", None)
        review_owner_present = bool(
            callable(owner_query) and owner_query("code_review_prepare") is not None
        )
        return cls(pairs, review_owner_present=review_owner_present)

    def resolve_owner_for_name(self, name: str) -> str | None:
        """Project only captured review-owner presence for schema planning.

        This is metadata, never an executable provider or an ownership grant.
        Same-name schemas alone do not establish registration.
        """
        return (
            name
            if name == "code_review_prepare" and self._review_owner_present
            else None
        )

    @property
    def schemas(self) -> tuple[ToolSchema, ...]:
        """Every schema, in catalog order."""
        return tuple(self._schemas[entry.id] for entry in self._entries)

    @property
    def names(self) -> tuple[str, ...]:
        """Every tool name, in catalog order."""
        return tuple(entry.name for entry in self._entries)

    def list_catalog(self) -> list[ToolCatalogEntry]:
        """The copied catalog entries, in their original order."""
        return list(self._entries)

    def load_schema(self, tool_id: str) -> ToolSchema:
        """The copied schema for ``tool_id``."""
        return self._schemas[tool_id]

    def filter_entries(self, predicate) -> SchemaCatalog:
        """Return a shallow-copied SchemaCatalog containing entries matching ``predicate``."""
        kept = [
            (entry, self._schemas[entry.id])
            for entry in self._entries
            if predicate(entry)
        ]
        if len(kept) == len(self._entries):
            return self
        review_present = self._review_owner_present and any(
            entry.name == "code_review_prepare" for entry, _schema in kept
        )
        return SchemaCatalog(kept, review_owner_present=review_present)

    def merge_entries(
        self, extra_pairs: Sequence[tuple[ToolCatalogEntry, ToolSchema]]
    ) -> SchemaCatalog:
        """Return a SchemaCatalog adding any ``extra_pairs`` whose names are absent."""
        if not extra_pairs:
            return self
        existing_names = {entry.name for entry in self._entries}
        existing_ids = {entry.id for entry in self._entries}
        pairs = [(entry, self._schemas[entry.id]) for entry in self._entries]
        for entry, schema in extra_pairs:
            if entry.name in existing_names or entry.id in existing_ids:
                continue
            existing_names.add(entry.name)
            existing_ids.add(entry.id)
            pairs.append((entry, schema))
        if len(pairs) == len(self._entries):
            return self
        return SchemaCatalog(pairs, review_owner_present=self._review_owner_present)


@dataclasses.dataclass(frozen=True, slots=True)
class ToolSurfacePlanInputs:
    """Everything the first-request schema planner needs but the resolution.

    Attributes:
        catalog: The tools the send could disclose.
        allowed_tools: The send's allow-list over ``catalog``.
        config: The send's agent config (model, budget, prompt, reserve).
        schema_flags: The keyword flags the send passed the planner, minus
            ``context_window``.
        mcp_tool_ids: Optional ``llm_name -> "mcp:<hub_id>"`` map so dynamic
            preview filtering matches canonical ``mcp:*`` session overrides.
        rung_only_tools: Names in ``allowed_tools`` that size only full
            mode's light rung (TASK-34100.5.3.1): the shared registry's
            config-composed ``ask_user``, which a send composes only while
            the kill switch is off. The ordinary plan leaves them out.
    """

    catalog: SchemaCatalog
    allowed_tools: tuple[str, ...]
    config: AgentConfig
    schema_flags: Mapping[str, Any]
    mcp_tool_ids: Mapping[str, str] = dataclasses.field(default_factory=dict)
    rung_only_tools: tuple[str, ...] = ()

    def preview(
        self,
        resolution: Any,
        *,
        native_tools: bool,
        messages: Sequence[Mapping[str, Any]] = (),
        session_system_prompt: str | None = None,
        turn_skill_bindings: tuple[str, ...] = (),
        disabled_tools: Collection[str] = (),
    ) -> ToolSurfacePreview:
        """The selected provider representation for ``resolution``.

        The planner sizes the tools against ``messages`` -- the request the
        caller is assessing -- exactly as the send does: a conversation that
        leaves no room for the direct set gets discovery or no tools, and the
        meter must count that, not the set that fits an empty conversation
        (review round 2, V2-1/R2-1). With no messages a one-row stand-in is
        used.

        Args:
            resolution: The provider resolution to size against, or ``None``
                to keep the remembered send's own model and window.
            native_tools: Whether the bridge prefers provider-native tools.
            messages: The conversation rows the send would carry (no leading
                system row; ``split_session_prompt`` removes it).
            disabled_tools: Live session-disabled canonical tool ids filtered
                dynamically without mutating the remembered pre-override catalog.

        Returns:
            Selected system prompt and native rows; fenced schemas stay in the prompt.
        """
        from tldw_chatbook.Agents.agent_service import (
            build_first_request_schema_plan,
            compose_model_request_surface,
        )
        from tldw_chatbook.Agents.native_tools import provider_supports_native_tools
        from tldw_chatbook.Chat.console_history_budget import (
            DEFAULT_RESPONSE_RESERVATION,
        )
        if isinstance(disabled_tools, (str, bytes)):
            raise TypeError(
                "disabled_tools must be a collection of canonical tool ids, not str or bytes"
            )
        effective_catalog = self.catalog
        effective_allowed = self.allowed_tools
        flags = dict(self.schema_flags)
        valid_disabled: frozenset[str] = frozenset()
        disabled_mcp_ids: frozenset[str] = frozenset()
        disabled_runtime: frozenset[str] = frozenset()
        if disabled_tools:
            from tldw_chatbook.Chat.console_tool_override_enforcement import (
                catalog_entry_is_disabled,
                split_disabled_tool_categories,
            )

            valid_disabled, disabled_mcp_ids, disabled_runtime = (
                split_disabled_tool_categories(disabled_tools)
            )
        if valid_disabled or disabled_runtime:
            def _kept_entry(entry: ToolCatalogEntry) -> bool:
                return not catalog_entry_is_disabled(
                    entry.id,
                    entry.name,
                    entry.source,
                    valid_disabled=valid_disabled,
                    disabled_mcp_ids=disabled_mcp_ids,
                    disabled_runtime=disabled_runtime,
                    mcp_tool_ids=self.mcp_tool_ids,
                )

            effective_catalog = self.catalog.filter_entries(_kept_entry)
            by_name: dict[str, ToolCatalogEntry] = {}
            for entry in self.catalog.list_catalog():
                by_name.setdefault(entry.name, entry)
            effective_allowed = tuple(
                name
                for name in self.allowed_tools
                if not catalog_entry_is_disabled(
                    by_name[name].id if name in by_name else "",
                    name,
                    by_name[name].source if name in by_name else "",
                    valid_disabled=valid_disabled,
                    disabled_mcp_ids=disabled_mcp_ids,
                    disabled_runtime=disabled_runtime,
                    mcp_tool_ids=self.mcp_tool_ids,
                )
            )
            if isinstance(flags.get("catalog_entries"), (tuple, list)):
                flags["catalog_entries"] = tuple(
                    entry for entry in flags["catalog_entries"] if _kept_entry(entry)
                )
            if flags.get("skill_file_enabled"):
                flags["skill_file_enabled"] = any(
                    entry.source == "skill" for entry in effective_catalog.list_catalog()
                )

        # Review round r1 (G22-CR1-1): rung-only tools stay out of the
        # ordinary plan; they join only a re-plan that reached the rung.
        rung_only = frozenset(self.rung_only_tools)
        ordinary_allowed = tuple(
            name for name in effective_allowed if name not in rung_only
        )
        config = dataclasses.replace(
            self.config,
            native_tools=native_tools,
            allowed_tools=ordinary_allowed,
            disabled_runtime_tools=self.config.disabled_runtime_tools | disabled_runtime,
        )
        endpoint = config.provider
        context_window = None
        if resolution is not None:
            endpoint = str(
                getattr(resolution, "execution_key", "")
                or getattr(resolution, "provider", "")
                or endpoint
            )
            config = dataclasses.replace(
                config,
                model=str(getattr(resolution, "model", "") or config.model),
                provider=endpoint,
                reasoning_replay=getattr(resolution, "reasoning_replay", None),
                response_reserve_tokens=(
                    getattr(resolution, "max_tokens", None)
                    or DEFAULT_RESPONSE_RESERVATION
                ),
            )
            context_window = getattr(resolution, "context_window", None)
        if session_system_prompt is not None and flags.get("allow_discovery", True):
            from tldw_chatbook.Chat.console_agent_bridge import (
                compose_agent_system_prompt,
                _append_canvas_discovery_hint,
            )
            from tldw_chatbook.Agents.first_request_window import (
                PLAIN_CHAT_SYSTEM_PROMPT,
            )

            flags.update(
                direct_system_prompt=compose_agent_system_prompt(session_system_prompt),
                discovery_system_prompt=_append_canvas_discovery_hint(
                    compose_agent_system_prompt(
                        session_system_prompt, offer_find_load=True
                    ),
                    ordinary_allowed,
                ),
                plain_system_prompt=session_system_prompt.strip()
                or PLAIN_CHAT_SYSTEM_PROMPT,
                skill_file_enabled=bool(
                    turn_skill_bindings
                    and any(
                        entry.source == "skill"
                        for entry in effective_catalog.list_catalog()
                    )
                ),
            )
            config = dataclasses.replace(
                config, system_prompt=flags["direct_system_prompt"]
            )
        if flags.get("allow_discovery", True):
            # TASK-34100.5.3.1 (ADR-104 2026-12-11): the next interactive
            # send's last rung, the light set, before no tools -- also before
            # any full send (shared-registry inputs). A ``$skill`` turn keeps
            # the plain fallback, as the send does.
            from tldw_chatbook.Agents.plain_chat_tool_surface import (
                light_fallback_flags,
            )

            rung = light_fallback_flags(
                session_system_prompt,
                flags.get("light_fallback_note", ""),
                eligible=not turn_skill_bindings,
            )
            if session_system_prompt is None and "light_fallback_prompt" in flags:
                del rung["light_fallback_prompt"]  # keep the remembered one
            flags.update(rung)
        plan_rows = [dict(row) for row in (messages or _PREVIEW_REQUEST)]
        plan = build_first_request_schema_plan(
            effective_catalog,
            ordinary_allowed,
            config,
            endpoint,
            plan_rows,
            context_window=context_window,
            **flags,
        )
        if plan.light_fallback and ordinary_allowed != effective_allowed:
            # The rung is all or nothing: size it with the light tools the
            # send composes (no larger tier fits with more tools either).
            config = dataclasses.replace(config, allowed_tools=effective_allowed)
            plan = build_first_request_schema_plan(
                effective_catalog,
                effective_allowed,
                config,
                endpoint,
                plan_rows,
                context_window=context_window,
                **flags,
            )
        runtime = list(plan.runtime_schemas)
        schemas = [*runtime, *plan.active_schemas]
        native = config.native_tools and provider_supports_native_tools(
            config.execution_provider or endpoint,
            reasoning_replay=config.reasoning_replay,
        )
        from tldw_chatbook.Agents.plain_chat_tool_surface import (
            light_fallback_run_config,
        )

        prompt, tools = compose_model_request_surface(
            # A light rung's request carries the note built for its own tools.
            dataclasses.replace(
                light_fallback_run_config(config, plan, flags),
                system_prompt=plan.system_prompt,
            ),
            schemas,
            [dict(row) for row in messages],
            native=native,
            log_active=plan.log_active,
        )
        return ToolSurfacePreview(prompt, tuple(tools))

    def tool_rows(
        self,
        resolution: Any,
        *,
        native_tools: bool,
        messages: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        """Compatibility access to selected native provider rows."""
        return list(
            self.preview(resolution, native_tools=native_tools, messages=messages).tools
        )


def light_surface_plan_inputs(
    user_source_schemas: Sequence[ToolSchema] = (),
    *,
    local_tools_available: bool = True,
    session_system_prompt: str = "",
    previous_config: AgentConfig | None = None,
    disabled_tools: Collection[str] = (),
    user_source_mcp_ids: Mapping[str, str] | None = None,
) -> ToolSurfacePlanInputs:
    """Planner inputs for plain chat's light surface, read fresh from config.

    The schema flags and prompts are the light plan's: no runtime tools, no
    run-log tools, no discovery fallback, and the session's prompt with the
    "answer directly" line (``build_console_first_request_plan`` with
    ``light_surface=True``; both take the prompts from
    ``light_surface_prompts``).

    Args:
        user_source_schemas: Tools from the user's own sources that this
            session's last send carried.
        local_tools_available: ``False`` while the MCP hub's kill switch
            keeps the send from composing local tools.
        session_system_prompt: The session's own system prompt, as the
            request being assessed carries it.
        disabled_tools: Live session-disabled canonical tool ids.
        user_source_mcp_ids: Optional ``llm_name -> "mcp:<hub_id>"`` map for
            remembered MCP user-source schemas.
    """
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        LIGHT_SURFACE_TOOL_NAMES,
        light_surface_budget,
        light_surface_prompts,
        light_surface_tool_schemas,
    )

    schemas = light_surface_tool_schemas(
        user_source_schemas,
        local_tools_available=local_tools_available,
        disabled_tools=disabled_tools,
        user_source_mcp_ids=user_source_mcp_ids,
    )
    catalog = SchemaCatalog.from_schemas(schemas, source="light_surface")
    names = catalog.names
    plain_prompt, direct_prompt = light_surface_prompts(session_system_prompt)
    return ToolSurfacePlanInputs(
        catalog=catalog,
        allowed_tools=names,
        config=AgentConfig(
            model="",
            system_prompt=direct_prompt,
            allowed_tools=names,
            budget=light_surface_budget(RunBudget()),
            workspace_context_note=previous_config.workspace_context_note
            if previous_config
            else "",
            personal_context_block=previous_config.personal_context_block
            if previous_config
            else "",
        ),
        schema_flags={
            "skill_file_enabled": False,
            "install_skill_enabled": False,
            "run_skill_script_enabled": False,
            "run_log_active": False,
            "direct_system_prompt": direct_prompt,
            "discovery_system_prompt": plain_prompt,
            "plain_system_prompt": plain_prompt,
            "allow_discovery": False,
            "fallback_tools": LIGHT_SURFACE_TOOL_NAMES,
        },
        mcp_tool_ids=dict(user_source_mcp_ids or {}),
    )


_MCP_CATALOG_SOURCES = frozenset({"mcp", "plugin_mcp"})


def capture_tool_surface_inputs(
    registry: Any,
    allowed_tools: tuple[str, ...],
    config: AgentConfig,
    schema_flags: Mapping[str, Any],
    *,
    mcp_provider: Any | None = None,
    suppressed_mcp_names: tuple[str, ...] = (),
    user_source_names: tuple[str, ...] = (),
    user_mcp_names: tuple[str, ...] = (),
    light_surface: bool = False,
) -> ToolSurfacePlanInputs:
    """Capture a plan's pre-override catalog inputs for dynamic preview."""
    if light_surface:
        user_set = frozenset(user_source_names)
        user_mcp_set = frozenset(user_mcp_names)
        pairs: list[tuple[ToolCatalogEntry, ToolSchema]] = []
        seen_names: set[str] = set()
        try:
            for entry in registry.list_catalog():
                if entry.name in user_set and entry.name not in seen_names:
                    try:
                        pairs.append((entry, registry.load_schema(entry.id)))
                        seen_names.add(entry.name)
                    except Exception:  # noqa: BLE001 -- skip unloadable schemas
                        continue
        except Exception:  # noqa: BLE001 -- best-effort preview capture
            pass
        if mcp_provider is not None and user_mcp_set:
            try:
                for entry in mcp_provider.list_catalog():
                    if entry.name in user_mcp_set and entry.name not in seen_names:
                        try:
                            pairs.append((entry, mcp_provider.load_schema(entry.id)))
                            seen_names.add(entry.name)
                        except Exception:  # noqa: BLE001
                            continue
            except Exception:  # noqa: BLE001
                pass
        mcp_ids: dict[str, str] = {}
        if user_mcp_names:
            from tldw_chatbook.Chat.console_tool_override_enforcement import (
                collect_mcp_hub_tool_ids,
            )

            mcp_ids = collect_mcp_hub_tool_ids(mcp_provider or registry, user_mcp_names)
        return ToolSurfacePlanInputs(
            catalog=SchemaCatalog(pairs),
            allowed_tools=tuple(user_source_names),
            config=config,
            schema_flags={},
            mcp_tool_ids=mcp_ids,
        )

    catalog = SchemaCatalog.from_registry(registry, allowed_tools)
    missing_mcp = frozenset(suppressed_mcp_names)
    if mcp_provider is not None and missing_mcp:
        extra_pairs: list[tuple[ToolCatalogEntry, ToolSchema]] = []
        try:
            for entry in mcp_provider.list_catalog():
                if entry.name in missing_mcp:
                    try:
                        extra_pairs.append((entry, mcp_provider.load_schema(entry.id)))
                    except Exception:  # noqa: BLE001
                        continue
        except Exception:  # noqa: BLE001
            extra_pairs = []
        if extra_pairs:
            catalog = catalog.merge_entries(extra_pairs)
    mcp_ids = {}
    if allowed_tools and (
        mcp_provider is not None
        or any(entry.source in _MCP_CATALOG_SOURCES for entry in catalog.list_catalog())
    ):
        from tldw_chatbook.Chat.console_tool_override_enforcement import (
            collect_mcp_hub_tool_ids,
        )

        mcp_ids = collect_mcp_hub_tool_ids(mcp_provider or registry, allowed_tools)
    return ToolSurfacePlanInputs(
        catalog=catalog,
        allowed_tools=allowed_tools,
        config=config,
        schema_flags=dict(schema_flags),
        mcp_tool_ids=mcp_ids,
    )


def _with_config_light_set(
    catalog: SchemaCatalog, names: tuple[str, ...]
) -> tuple[SchemaCatalog, tuple[str, ...], tuple[str, ...]]:
    """Add the light-set tools a send composes but the shared registry lacks.

    TASK-34100.5.3.1: full mode's light rung carries the whole light set or
    none of it. ``ask_user`` is a local tool a send composes (while its gate
    is on and the kill switch off) that the shared registry does not list;
    without it the estimate's rung fit where the send's did not (live,
    evidence g22v6-live 35: "tool schemas 134" for a tool-less request).

    Returns:
        ``(catalog, names, rung_only)``: the added names size only the rung
        (review round r1, G22-CR1-1: the full path reads no kill switch, so
        the ordinary estimate keeps the shared registry's own tools).
    """
    from tldw_chatbook.Agents.plain_chat_tool_surface import (
        LIGHT_SURFACE_TOOL_NAMES,
        light_surface_tool_schemas,
    )

    try:
        light = light_surface_tool_schemas(local_tools_available=True)
    except Exception:  # noqa: BLE001 -- an unreadable config adds nothing
        return catalog, names, ()
    present = set(catalog.names)
    extra = [
        (
            ToolCatalogEntry(
                id=schema.id,
                name=schema.name,
                one_line_description=(schema.description or "").split("\n")[0],
                source=str(schema.id).split(":", 1)[0] or "local",
            ),
            schema,
        )
        for schema in light
        if schema.name in LIGHT_SURFACE_TOOL_NAMES and schema.name not in present
    ]
    if not extra:
        return catalog, names, ()
    added = tuple(entry.name for entry, _ in extra)
    return catalog.merge_entries(extra), (*names, *added), added


def shared_registry_plan_inputs(
    registry: Any,
    allowed_tools: Sequence[str],
    budget: RunBudget,
) -> ToolSurfacePlanInputs:
    """Planner inputs over the bridge's shared registry (no full send yet).

    The light set is composed from config as a send composes it, so full
    mode's light rung is sized with the same tools (TASK-34100.5.3.1); the
    tools only config adds size the rung alone (``rung_only_tools``). The
    rung is sized with the workspace note a default-workspace send carries
    for it, the one built for its own tools (review round 2, G22-CR2-1:
    without it the estimate's rung fit about one note longer than the
    send's, and counted the light set for a send that carried no tools).
    """
    from tldw_chatbook.Tools.workspace_file_roots import workspace_context_note

    names = tuple(allowed_tools) or tuple(
        entry.name for entry in registry.list_catalog()
    )
    catalog, names, rung_only = _with_config_light_set(
        SchemaCatalog.from_registry(registry, names), names
    )
    mcp_ids: dict[str, str] = {}
    if names and any(
        entry.source in _MCP_CATALOG_SOURCES for entry in catalog.list_catalog()
    ):
        from tldw_chatbook.Chat.console_tool_override_enforcement import (
            collect_mcp_hub_tool_ids,
        )

        mcp_ids = collect_mcp_hub_tool_ids(registry, names)
    return ToolSurfacePlanInputs(
        catalog=catalog,
        allowed_tools=names,
        config=AgentConfig(
            model="", system_prompt="", allowed_tools=names, budget=budget
        ),
        schema_flags={
            "skill_file_enabled": False,
            "install_skill_enabled": False,
            "run_skill_script_enabled": False,
            "run_log_active": False,
            # The bridge's ``note_for(path_tool_aliases=())``, default workspace.
            "light_fallback_note": workspace_context_note(None, path_tool_aliases=()),
        },
        mcp_tool_ids=mcp_ids,
        rung_only_tools=rung_only,
    )


class ToolSurfaceMemory:
    """Per-session memory of the last send's tool surface, for the meter.

    Thread-safe: sends record from their worker threads, the meter reads on
    the UI loop.
    """

    def __init__(self, max_sessions: int = MAX_REMEMBERED_SESSIONS) -> None:
        self._lock = threading.Lock()
        self._max = max_sessions
        self._full: OrderedDict[str, ToolSurfacePlanInputs] = OrderedDict()
        self._light_config: OrderedDict[str, AgentConfig] = OrderedDict()
        self._light_sources: OrderedDict[str, tuple[ToolSchema, ...]] = OrderedDict()
        self._light_mcp_ids: OrderedDict[str, dict[str, str]] = OrderedDict()

    def _put(self, table: OrderedDict, session_id: str, value: Any) -> None:
        with self._lock:
            table.pop(session_id, None)
            table[session_id] = value
            while len(table) > self._max:
                table.popitem(last=False)

    def remember_full(
        self,
        session_id: str,
        inputs: ToolSurfacePlanInputs,
        *,
        preserve_disabled: Collection[str] = (),
    ) -> None:
        """Record a full-surface send's planner inputs, preserving disabled MCP entries."""
        if preserve_disabled:
            with self._lock:
                prev = self._full.get(session_id)
            if prev is not None:
                from tldw_chatbook.Chat.console_tool_override_enforcement import (
                    catalog_entry_is_disabled,
                    split_disabled_tool_categories,
                )

                valid_disabled, disabled_mcp_ids, disabled_runtime = (
                    split_disabled_tool_categories(preserve_disabled)
                )
                current_names = {e.name for e in inputs.catalog.list_catalog()}
                carried_pairs: list[tuple[ToolCatalogEntry, ToolSchema]] = []
                carried_ids: dict[str, str] = {}
                for entry in prev.catalog.list_catalog():
                    if entry.name in current_names:
                        continue
                    if (
                        entry.source == "mcp"
                        or entry.name in prev.mcp_tool_ids
                    ) and catalog_entry_is_disabled(
                        entry.id,
                        entry.name,
                        entry.source,
                        valid_disabled=valid_disabled,
                        disabled_mcp_ids=disabled_mcp_ids,
                        disabled_runtime=disabled_runtime,
                        mcp_tool_ids=prev.mcp_tool_ids,
                    ):
                        try:
                            carried_pairs.append((entry, prev.catalog.load_schema(entry.id)))
                        except KeyError:
                            continue
                        if entry.name in prev.mcp_tool_ids:
                            carried_ids[entry.name] = prev.mcp_tool_ids[entry.name]
                if carried_pairs:
                    extra_names = tuple(
                        e.name for e, _s in carried_pairs if e.name not in inputs.allowed_tools
                    )
                    merged_catalog = inputs.catalog.merge_entries(carried_pairs)
                    merged_allowed = inputs.allowed_tools + extra_names
                    inputs = dataclasses.replace(
                        inputs,
                        catalog=merged_catalog,
                        allowed_tools=merged_allowed,
                        config=dataclasses.replace(
                            inputs.config, allowed_tools=merged_allowed
                        ),
                        mcp_tool_ids={**carried_ids, **inputs.mcp_tool_ids},
                    )
        self._put(self._full, session_id, inputs)
        self._put(self._light_config, session_id, inputs.config)

    def remember_light_sources(
        self,
        session_id: str,
        schemas: Sequence[ToolSchema],
        config: AgentConfig | None = None,
        *,
        mcp_tool_ids: Mapping[str, str] | None = None,
        preserve_disabled: Collection[str] = (),
    ) -> None:
        """Record the user-source tools a light-surface send carried."""
        merged_schemas = list(schemas)
        merged_ids = dict(mcp_tool_ids or {})
        if preserve_disabled:
            with self._lock:
                prev_schemas = self._light_sources.get(session_id, ())
                prev_ids = self._light_mcp_ids.get(session_id, {})
            if prev_schemas:
                from tldw_chatbook.Chat.console_tool_override_enforcement import (
                    split_disabled_tool_categories,
                )

                valid_disabled, disabled_mcp_ids, _ = split_disabled_tool_categories(
                    preserve_disabled
                )
                present_names = {schema.name for schema in merged_schemas}
                for prev_schema in prev_schemas:
                    if prev_schema.name in present_names:
                        continue
                    mapped = prev_ids.get(prev_schema.name)
                    if mapped and (
                        mapped in valid_disabled
                        or (
                            mapped.startswith("mcp:")
                            and mapped[4:] in disabled_mcp_ids
                        )
                    ):
                        merged_schemas.append(prev_schema)
                        merged_ids[prev_schema.name] = mapped
                        present_names.add(prev_schema.name)
        self._put(self._light_sources, session_id, tuple(merged_schemas))
        self._put(self._light_mcp_ids, session_id, merged_ids)
        if config is not None:
            self._put(self._light_config, session_id, config)

    def light_config(self, session_id: str | None) -> AgentConfig | None:
        """Last composed workspace/profile context; never provider ownership."""
        with self._lock:
            return self._light_config.get(session_id)

    def full_inputs(self, session_id: str | None) -> ToolSurfacePlanInputs | None:
        """This session's last full-surface inputs, else the most recent."""
        with self._lock:
            if session_id is not None and session_id in self._full:
                return self._full[session_id]
            return next(reversed(self._full.values()), None)

    def light_sources(self, session_id: str | None) -> tuple[ToolSchema, ...]:
        """The user-source tools this session's last light send carried."""
        if session_id is None:
            return ()
        with self._lock:
            return self._light_sources.get(session_id, ())

    def light_source_mcp_ids(self, session_id: str | None) -> dict[str, str]:
        """Canonical ``llm_name -> "mcp:<hub_id>"`` map remembered for light sends."""
        if session_id is None:
            return {}
        with self._lock:
            return dict(self._light_mcp_ids.get(session_id, {}))


def build_surface_capture_callback(
    *,
    registry: Any,
    config: AgentConfig,
    schema_flags: Mapping[str, Any],
    pre_allowed_for_memory: tuple[str, ...],
    pre_suppressed_mcp: tuple[str, ...],
    pre_user_source_names: tuple[str, ...],
    pre_user_mcp_names: tuple[str, ...],
    mcp_provider: Any | None,
    disabled_runtime_tools: frozenset[str],
    light_surface: bool,
):
    """Build the zero-arg capture callback for ``ConsoleFirstRequestPlan``."""
    import functools

    if light_surface:
        pre_allowed_set = frozenset(pre_allowed_for_memory)
        pre_user_sources = tuple(
            n for n in pre_user_source_names if n in pre_allowed_set
        )
        return functools.partial(
            capture_tool_surface_inputs,
            registry,
            (),
            config,
            {},
            mcp_provider=mcp_provider,
            user_source_names=pre_user_sources,
            user_mcp_names=tuple(n for n in pre_user_mcp_names if n in pre_allowed_set),
            light_surface=True,
        )
    pre_config = dataclasses.replace(
        config,
        allowed_tools=pre_allowed_for_memory,
        disabled_runtime_tools=config.disabled_runtime_tools - disabled_runtime_tools,
    )
    return functools.partial(
        capture_tool_surface_inputs,
        registry,
        pre_allowed_for_memory,
        pre_config,
        schema_flags,
        mcp_provider=mcp_provider,
        suppressed_mcp_names=pre_suppressed_mcp,
    )


def remember_tool_surface_from_plan(
    memory: ToolSurfaceMemory,
    session_id: str,
    plan: Any,
    *,
    light_surface: bool,
    disabled_tools: Collection[str] = (),
) -> None:
    """Record a plan's pre-override surface inputs into ``ToolSurfaceMemory``."""
    inputs = plan.tool_surface_inputs()
    if light_surface:
        memory.remember_light_sources(
            session_id,
            inputs.catalog.schemas,
            config=inputs.config,
            mcp_tool_ids=inputs.mcp_tool_ids,
            preserve_disabled=disabled_tools,
        )
    else:
        memory.remember_full(
            session_id,
            inputs,
            preserve_disabled=disabled_tools,
        )


def apply_first_request_light_surface(
    *,
    registry: Any,
    allowed_tools: tuple[str, ...],
    builtin_names: tuple[str, ...],
    local_names: tuple[str, ...],
    library_provider: Any | None,
    raw_shell_provider: Any | None,
    mcp_provider: Any | None,
    local_provider: Any | None,
    ephemeral: bool,
    session_disabled_tools: Collection[str],
    has_cached_catalog: bool,
    run_budget: RunBudget | None,
    default_budget: RunBudget,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    RunBudget,
]:
    """Narrow a first-request tool plan to plain chat's light surface."""
    from tldw_chatbook.Agents import plain_chat_tool_surface as surface

    pre_user_mcp_names = (
        () if ephemeral else tuple(sorted(surface.user_mcp_tool_names(mcp_provider)))
    )
    user_source_names = pre_user_source_names = (
        surface.provider_names(library_provider)
        + surface.provider_names(raw_shell_provider)
        + pre_user_mcp_names
    )
    light_tools = surface.light_surface_allowed_tools(
        allowed_tools,
        builtin_names=builtin_names,
        local_names=surface.provider_names(local_provider),
        user_source_names=user_source_names,
        disabled_tools=session_disabled_tools,
    )
    if has_cached_catalog:
        from tldw_chatbook.Agents.workflow_task_scope import (
            current_planning_authorization,
        )

        planning = current_planning_authorization()
        if (
            planning is not None
            and planning.registry is registry
            and planning.allowed == frozenset(allowed_tools)
        ):
            # The live planning catalog already bounds these reads.
            workflow_local_tools = planning.allowed.intersection(
                local_names, {"fs_list", "fs_read"}
            )
        elif planning is None and local_provider is not None:
            from .console_workflow_preparation import (
                current_workflow_execution_local_tools,
            )

            workflow_local_tools = current_workflow_execution_local_tools(
                registry, allowed_tools, local_provider
            )
        else:
            workflow_local_tools = ()
        light_tools = tuple(
            name
            for name in allowed_tools
            if name in light_tools or name in workflow_local_tools
        )
    allowed_tools = light_tools
    user_source_names = tuple(
        name for name in user_source_names if name in allowed_tools
    )
    budget = surface.light_surface_budget(run_budget or default_budget)
    return (
        allowed_tools,
        user_source_names,
        pre_user_source_names,
        pre_user_mcp_names,
        budget,
    )
