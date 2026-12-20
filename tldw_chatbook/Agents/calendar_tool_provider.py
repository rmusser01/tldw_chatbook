"""Standalone ToolProvider exposing the 9 bounded ``calendar_*`` Console tools.

Registers on the shared ``local:__local__`` permission hub with ``tags=()`` for
read tools and ``tags=("mutates",)`` for write tools so
``MCP/permission_store.py::resolve_effective_state`` floors inherited ``allow``
on mutations to ``ask``. Implements the exact ``build_local_review_hook`` batch
approval protocol with clear-first per-run stamps, ``stamp_scope()`` isolation,
fail-closed ``invoke()``, lazy ``scope_service_provider()`` resolution (zero
startup/catalog DB creation), and ``main_loop`` coroutine bridging.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Agents.approval_provenance import (
    ApprovalStamp,
    approval_key_unanswered,
    approval_stamp,
    selected_approval_key,
)
from tldw_chatbook.Calendar_Interop.calendar_tool_service import (
    CALENDAR_TOOL_DESCRIPTIONS,
    CALENDAR_TOOL_NAMES,
    CALENDAR_TOOL_SCHEMAS,
    CALENDAR_WRITE_TOOL_NAMES,
    CalendarToolExecutionResult,
    CalendarToolService,
)
from tldw_chatbook.Chat.approval_constants import TOOL_DESCRIPTION_CAPTURE_CAP
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.local_runtime_delegate import PERMISSION_STATE_UNRESOLVED_CLAUSE
from tldw_chatbook.MCP.permission_store import STORE_STATES, EffectiveToolState

from .agent_models import (
    TOOL_OUTCOME_CANCELLED,
    TOOL_OUTCOME_TIMEOUT,
    ToolCatalogEntry,
    ToolResult,
    ToolSchema,
)
from .builtin_tool_gate import DENIAL_POLICY
from .mcp_tool_provider import MCPPendingCall, approval_effects_for_tool
from .run_context import current_run_id
from .tool_refusals import TOOL_KILL_SWITCH_REFUSAL

if TYPE_CHECKING:
    from tldw_chatbook.Chat.approval_presentation import ApprovalAuthority

SOURCE = "calendar"
CALENDAR_TOOL_SERVER_KEY = "local:__local__"
CALENDAR_TOOL_SERVER_LABEL = "Calendar"

_CATALOG_PREFIX = f"{SOURCE}:"
_APPROVING_DECISIONS = frozenset({"approve_once", "approve_session", "always_allow"})
_CALENDAR_CARD_OPTIONS: tuple[str, ...] = (
    "approve_once",
    "approve_session",
    "always_allow",
    "deny",
)

CALENDAR_DENY_REFUSAL = "blocked by local tool permissions (set to Off)"
CALENDAR_USER_DENY_REFUSAL = (
    f"calendar tool call denied by the user. {DENIAL_POLICY}"
)
CALENDAR_TIMEOUT_REFUSAL = "user did not approve within the time limit; do not retry"
CALENDAR_GATE_ERROR_REFUSAL = (
    f"blocked — {PERMISSION_STATE_UNRESOLVED_CLAUSE}; retrying may succeed"
)
CALENDAR_KILL_SWITCH_REFUSAL = TOOL_KILL_SWITCH_REFUSAL


def _json_error_result(
    code: str,
    message: str,
    *,
    outcome: str | None = None,
) -> ToolResult:
    error_json = json.dumps({"code": code, "message": message}, ensure_ascii=False)
    if outcome is None:
        return ToolResult(ok=False, error=error_json)
    return ToolResult(ok=False, error=error_json, outcome=outcome)  # type: ignore[arg-type]


def _pending_reason(state: EffectiveToolState) -> str:
    if state.config_changed:
        return "config_changed"
    if state.risk_floored:
        return "risk_floored"
    return "ask"


def _build_hub_tools() -> dict[str, HubTool]:
    tools: dict[str, HubTool] = {}
    for name in CALENDAR_TOOL_NAMES:
        tags: tuple[str, ...] = (
            ("mutates",) if name in CALENDAR_WRITE_TOOL_NAMES else ()
        )
        tools[name] = HubTool(
            server_key=CALENDAR_TOOL_SERVER_KEY,
            server_label=CALENDAR_TOOL_SERVER_LABEL,
            source="local",
            name=name,
            description=CALENDAR_TOOL_DESCRIPTIONS[name],
            input_schema=copy.deepcopy(CALENDAR_TOOL_SCHEMAS[name]),
            tags=tags,
            stale=False,
            executable=True,
        )
    return tools


class CalendarToolProvider:
    """Expose the 9 bounded ``calendar_*`` tools behind the ``ToolProvider`` seam.

    Args:
        scope_service_provider: Zero-arg callable returning ``CalendarScopeService``.
            Invoked lazily inside ``invoke()`` only after all permission and
            approval checks pass — never during ``__init__`` or ``list_catalog()``.
        resolve_state: Permission resolver mapping ``HubTool`` to
            :class:`EffectiveToolState`.
        main_loop: Running asyncio event loop that owns async Calendar services.
            When provided, coroutines run via
            ``asyncio.run_coroutine_threadsafe(..., main_loop)``. When ``None``,
            falls back to ``asyncio.run(...)`` for isolated sync unit tests.
        approval_callback: Optional single-call fallback approval hook for an
            unstamped ``"ask"``-state call. ``None`` fails closed.
        kill_switch: Optional zero-arg callable returning ``True`` when tool
            execution is disabled globally.
        runtime_source_provider: Optional zero-arg callable returning ``"local"``
            or ``"server"`` (defaults to ``"local"`` when omitted).
        tool_service: Optional :class:`CalendarToolService` instance.
        presentation_authority: Optional display-only approval provenance object.
        invoke_timeout_seconds: Positive finite timeout in seconds for each
            invoked Calendar coroutine.

    Raises:
        ValueError: If ``invoke_timeout_seconds`` is not finite and positive.
    """

    def __init__(
        self,
        *,
        scope_service_provider: Callable[[], Any],
        resolve_state: Callable[[HubTool], EffectiveToolState],
        main_loop: asyncio.AbstractEventLoop | None = None,
        approval_callback: Callable[[list[MCPPendingCall]], dict[str, str]]
        | None = None,
        kill_switch: Callable[[], bool] | None = None,
        runtime_source_provider: Callable[[], Any] | None = None,
        tool_service: CalendarToolService | None = None,
        presentation_authority: ApprovalAuthority | None = None,
        invoke_timeout_seconds: float = 30.0,
    ) -> None:
        timeout = float(invoke_timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("invoke_timeout_seconds must be a positive finite number.")

        self._scope_service_provider = scope_service_provider
        self._resolve_state = resolve_state
        self._main_loop = main_loop
        self._approval_callback = approval_callback
        self._kill_switch = kill_switch if kill_switch is not None else (lambda: False)
        self._runtime_source_provider = runtime_source_provider
        self._tool_service = (
            tool_service if tool_service is not None else CalendarToolService()
        )
        self._presentation_authority = presentation_authority
        self._invoke_timeout_seconds = timeout

        self._hub_tools: dict[str, HubTool] = _build_hub_tools()
        self._stamps_lock = threading.RLock()
        self._stamps: dict[tuple[str, str], ApprovalStamp] = {}

    @staticmethod
    def _bare_name(tool_id: str) -> str:
        if not isinstance(tool_id, str):
            return ""
        return tool_id.removeprefix(_CATALOG_PREFIX)

    @staticmethod
    def _catalog_id(name: str) -> str:
        return f"{_CATALOG_PREFIX}{name}"

    def _resolve_run_id(self, run_id: str | None) -> str:
        if run_id is not None:
            return str(run_id)
        return current_run_id() or ""

    def _kill_switch_engaged(self) -> bool:
        try:
            return bool(self._kill_switch())
        except Exception:  # noqa: BLE001 — fail closed when kill switch cannot be read
            logger.warning("CalendarToolProvider: kill_switch raised; failing closed")
            return True

    def _effective_state(self, hub: HubTool) -> EffectiveToolState:
        state = self._resolve_state(hub)
        if state.state not in STORE_STATES:
            raise ValueError("Invalid effective tool state returned by resolver.")
        return state

    def hub_tool_for(self, name: str) -> HubTool:
        """Return the ``HubTool`` descriptor used for permission resolution."""
        return self._hub_tools[self._bare_name(name)]

    def list_catalog(self) -> list[ToolCatalogEntry]:
        """List currently permitted ``calendar_*`` tools without lazy DB access."""
        if self._kill_switch_engaged():
            return []
        entries: list[ToolCatalogEntry] = []
        for name, hub in self._hub_tools.items():
            try:
                state = self._effective_state(hub)
            except Exception:  # noqa: BLE001 — omit tools whose policy cannot be resolved
                logger.warning(
                    "CalendarToolProvider: resolve_state failed during list_catalog for {}",
                    name,
                )
                continue
            if state.state == "deny":
                continue
            entries.append(
                ToolCatalogEntry(
                    id=self._catalog_id(name),
                    name=name,
                    one_line_description=hub.description.splitlines()[0],
                    source=SOURCE,
                )
            )
        return entries

    def load_schema(self, tool_id: str) -> ToolSchema:
        """Load one calendar tool's full schema by catalog id or bare name."""
        name = self._bare_name(tool_id)
        hub = self._hub_tools[name]
        return ToolSchema(
            id=tool_id,
            name=name,
            description=hub.description,
            parameters=copy.deepcopy(hub.input_schema or {}),
        )

    # -- build_local_review_hook protocol -----------------------------------

    def apply_batch_decisions(self, run_id: str, stamps: Mapping[str, str]) -> None:
        """Replace ``run_id``'s stamps atomically (clear-first per-turn discipline)."""
        key_run = str(run_id or "")
        with self._stamps_lock:
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != key_run
            }
            for name, verdict in (stamps or {}).items():
                self._stamps[(key_run, name)] = approval_stamp(
                    verdict,
                    unanswered=approval_key_unanswered(stamps, name),
                )

    def apply_index_read_decisions(
        self, run_id: str, pending: Any, decisions: Any
    ) -> None:
        """No-op for ``build_local_review_hook`` protocol parity."""

    def apply_promotion_decisions(
        self, run_id: str, calls: Any, decisions: Any
    ) -> None:
        """No-op for ``build_local_review_hook`` protocol parity."""

    def record_user_denial(self, name: str) -> None:
        """No-op for ``build_local_review_hook`` protocol parity."""

    def record_hook_refusal(self, name: str, *, timed_out: bool) -> None:
        """No-op for ``build_local_review_hook`` protocol parity."""

    @contextmanager
    def stamp_scope(self, run_id: str | None = None) -> Iterator[None]:
        """Clear and restore ``run_id``'s stamps around a nested sub-agent run."""
        scoped_run_id = self._resolve_run_id(run_id)
        with self._stamps_lock:
            saved = {
                key: value
                for key, value in self._stamps.items()
                if key[0] == scoped_run_id
            }
            self._stamps = {
                key: value
                for key, value in self._stamps.items()
                if key[0] != scoped_run_id
            }
        try:
            yield
        finally:
            with self._stamps_lock:
                self._stamps = {
                    key: value
                    for key, value in self._stamps.items()
                    if key[0] != scoped_run_id
                }
                self._stamps.update(saved)

    def _stamp_detail(self, run_id: str, name: str) -> ApprovalStamp | None:
        with self._stamps_lock:
            return self._stamps.get((run_id, name))

    def _build_pending_call(
        self,
        name: str,
        args: Mapping[str, Any],
        hub: HubTool,
        state: EffectiveToolState,
        *,
        call_id: str,
        rationale: str,
    ) -> MCPPendingCall:
        safe_args = copy.deepcopy(dict(args)) if isinstance(args, Mapping) else {}
        return MCPPendingCall(
            llm_name=name,
            server_key=CALENDAR_TOOL_SERVER_KEY,
            tool_name=name,
            server_label=CALENDAR_TOOL_SERVER_LABEL,
            arguments=safe_args,
            reason=_pending_reason(state),
            options=_CALENDAR_CARD_OPTIONS,
            call_id=str(call_id or ""),
            effects=approval_effects_for_tool(hub),
            rationale=rationale,
            description=hub.description[:TOOL_DESCRIPTION_CAPTURE_CAP],
            presentation_authority=self._presentation_authority,
            captured_arguments=copy.deepcopy(safe_args),
        )

    def pending_gate_for(
        self,
        name: str,
        args: Mapping[str, Any],
        call_id: str = "",
        *,
        rationale: str = "",
        run_id: str | None = None,
    ) -> MCPPendingCall | None:
        """Return an :class:`MCPPendingCall` when ``name`` requires approval."""
        _ = run_id
        bare_name = self._bare_name(name)
        hub = self._hub_tools.get(bare_name)
        if hub is None:
            return None
        if self._kill_switch_engaged():
            return None
        try:
            state = self._effective_state(hub)
        except Exception:  # noqa: BLE001 — fail closed in invoke()
            logger.warning(
                "CalendarToolProvider: resolve_state failed in pending_gate_for for {}",
                bare_name,
            )
            return None
        if state.state != "ask":
            return None
        return self._build_pending_call(
            bare_name,
            args,
            hub,
            state,
            call_id=call_id,
            rationale=rationale,
        )

    # -- execution ----------------------------------------------------------

    def _check_ask_gate(
        self,
        bare_name: str,
        args: Mapping[str, Any],
        hub: HubTool,
        state: EffectiveToolState,
        *,
        call_id: str,
    ) -> ToolResult | None:
        run_id = current_run_id() or ""
        detail = self._stamp_detail(run_id, bare_name)
        if detail is not None:
            if detail.decision in _APPROVING_DECISIONS:
                return None
            if detail.decision == "deny":
                return ToolResult.blocked(
                    CALENDAR_USER_DENY_REFUSAL,
                    approval_decision=detail.approval_decision,
                )
            if detail.decision == "timeout":
                return ToolResult.blocked(CALENDAR_TIMEOUT_REFUSAL)
            return ToolResult.blocked(CALENDAR_GATE_ERROR_REFUSAL)

        if self._approval_callback is None:
            return ToolResult.blocked(CALENDAR_TIMEOUT_REFUSAL)

        gate = self._build_pending_call(
            bare_name, args, hub, state, call_id=call_id, rationale=""
        )
        try:
            decisions = self._approval_callback([gate]) or {}
        except Exception:  # noqa: BLE001 — fail closed when callback raises
            logger.warning(
                "CalendarToolProvider: approval_callback raised for {}", bare_name
            )
            return ToolResult.blocked(CALENDAR_TIMEOUT_REFUSAL)

        key = selected_approval_key(decisions, str(call_id or ""), bare_name)
        decision = decisions.get(key, "timeout")
        if decision in _APPROVING_DECISIONS:
            return None
        if decision == "deny":
            stamp = approval_stamp(
                decision,
                unanswered=approval_key_unanswered(decisions, key),
            )
            return ToolResult.blocked(
                CALENDAR_USER_DENY_REFUSAL,
                approval_decision=stamp.approval_decision,
            )
        return ToolResult.blocked(CALENDAR_TIMEOUT_REFUSAL)

    def _resolve_mode(self) -> str | None:
        if self._runtime_source_provider is None:
            return "local"
        try:
            raw = self._runtime_source_provider()
        except Exception:  # noqa: BLE001 — fail closed without leaking internals
            logger.warning("CalendarToolProvider: runtime_source_provider raised")
            return None
        mode = getattr(raw, "value", raw)
        if mode not in ("local", "server"):
            return None
        return str(mode)

    def _run_execution(
        self,
        bare_name: str,
        args: Mapping[str, Any],
        *,
        scope_service: Any,
        mode: str,
    ) -> CalendarToolExecutionResult | ToolResult:
        loop = self._main_loop
        if loop is not None:
            if loop.is_closed() or not loop.is_running():
                return _json_error_result(
                    "backend_unavailable",
                    "Calendar event loop is not running.",
                )
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                return _json_error_result(
                    "backend_unavailable",
                    "Calendar tool cannot block the active event loop.",
                )
            coro = self._tool_service.execute(
                bare_name,
                args,
                scope_service=scope_service,
                mode=mode,
            )
            try:
                future = asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:
                coro.close()
                return _json_error_result(
                    "backend_unavailable",
                    "Calendar event loop is unavailable.",
                )
            try:
                return future.result(timeout=self._invoke_timeout_seconds)
            except concurrent.futures.TimeoutError:
                future.cancel()
                return _json_error_result(
                    "timeout",
                    "Calendar tool invocation timed out.",
                    outcome=TOOL_OUTCOME_TIMEOUT,
                )
            except concurrent.futures.CancelledError:
                return _json_error_result(
                    "cancelled",
                    "Calendar tool invocation was cancelled.",
                    outcome=TOOL_OUTCOME_CANCELLED,
                )
            except Exception:  # noqa: BLE001 — never leak raw exceptions or secrets
                logger.warning(
                    "CalendarToolProvider: bridged execution failed for {}", bare_name
                )
                return _json_error_result(
                    "calendar_error",
                    "Calendar operation failed unexpectedly.",
                )

        async def _execute_with_timeout() -> CalendarToolExecutionResult:
            return await asyncio.wait_for(
                self._tool_service.execute(
                    bare_name,
                    args,
                    scope_service=scope_service,
                    mode=mode,
                ),
                timeout=self._invoke_timeout_seconds,
            )

        try:
            return asyncio.run(_execute_with_timeout())
        except TimeoutError:
            return _json_error_result(
                "timeout",
                "Calendar tool invocation timed out.",
                outcome=TOOL_OUTCOME_TIMEOUT,
            )
        except RuntimeError:
            return _json_error_result(
                "backend_unavailable",
                "Calendar tool requires main_loop when called inside a running loop.",
            )
        except Exception:  # noqa: BLE001 — never leak raw exceptions or secrets
            logger.warning(
                "CalendarToolProvider: sync execution failed for {}", bare_name
            )
            return _json_error_result(
                "calendar_error",
                "Calendar operation failed unexpectedly.",
            )

    def invoke(
        self,
        name: str,
        args: Mapping[str, Any],
        call_id: str = "",
    ) -> ToolResult:
        """Gate and execute one ``calendar_*`` tool call, failing closed on error."""
        bare_name = self._bare_name(name)
        hub = self._hub_tools.get(bare_name)
        if hub is None:
            return _json_error_result(
                "validation_error",
                f"Unknown calendar tool: {str(name)[:80]}",
            )
        if self._kill_switch_engaged():
            return ToolResult.blocked(CALENDAR_KILL_SWITCH_REFUSAL)
        try:
            state = self._effective_state(hub)
        except Exception:  # noqa: BLE001 — fail closed on resolver failure
            logger.warning(
                "CalendarToolProvider: resolve_state failed in invoke for {}", bare_name
            )
            return ToolResult.blocked(CALENDAR_GATE_ERROR_REFUSAL)
        if state.state == "deny":
            return ToolResult.blocked(
                CALENDAR_DENY_REFUSAL, approval_decision="denied"
            )
        if state.state == "ask":
            blocked = self._check_ask_gate(
                bare_name, args, hub, state, call_id=call_id
            )
            if blocked is not None:
                return blocked

        mode = self._resolve_mode()
        if mode is None:
            return _json_error_result(
                "backend_unavailable",
                "Calendar backend source is unavailable.",
            )
        try:
            scope_service = self._scope_service_provider()
        except Exception:  # noqa: BLE001 — fail closed without leaking internals
            logger.warning("CalendarToolProvider: scope_service_provider raised")
            return _json_error_result(
                "backend_unavailable",
                "Calendar backend service is unavailable.",
            )

        exec_result = self._run_execution(
            bare_name,
            args,
            scope_service=scope_service,
            mode=mode,
        )
        if isinstance(exec_result, ToolResult):
            return exec_result
        if exec_result.ok:
            return ToolResult(ok=True, content=exec_result.payload_json or "{}")
        return ToolResult(
            ok=False,
            error=exec_result.error_json
            or json.dumps(
                {
                    "code": "calendar_error",
                    "message": "Calendar operation failed.",
                }
            ),
        )
