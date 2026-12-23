"""One model tool backed by independently gated read-only virtual commands."""

from __future__ import annotations

import copy
import re
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Iterator,
    Mapping,
    Sequence,
)

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError

from tldw_chatbook.MCP.execution_log import (
    KILL_SWITCH_DENIED_DECISION,
    POLICY_DENIED_DECISION,
    UNRESOLVED_DENIED_DECISION,
)
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Tools.remote_root_types import (
    RemoteRoot,
    is_remote,
    local_root_path,
)
from tldw_chatbook.Tools.virtual_cli_impls import (
    MAX_ARGV_ITEMS,
    VIRTUAL_CLI_COMMANDS,
    VIRTUAL_CLI_USAGE as _USAGE,
    VirtualCliArgumentError,
    VirtualCliCommand,
    VirtualCliRegistry,
    parse_request,
)
from tldw_chatbook.Tools.workspace_tool_executor import (
    WorkspaceToolExecutionError,
    WorkspaceToolExecutor,
)

from .agent_models import ToolCall, ToolCatalogEntry, ToolResult, ToolSchema
from .approval_provenance import ApprovalStamp, approval_key_unanswered, approval_stamp
from .local_tool_provider import (
    LOCAL_AUTHORITY_UNAVAILABLE_REFUSAL,
    LOCAL_DENY_REFUSAL,
    LOCAL_GATE_ERROR_REFUSAL,
    LOCAL_KILL_SWITCH_REFUSAL,
    LOCAL_ROOT_CHANGED_REFUSAL,
    LOCAL_TIMEOUT_REFUSAL,
    LOCAL_USER_DENY_REFUSAL,
    LOCAL_WORKER_FAILED_REFUSAL,
    RunAdmittedWorkspaceRoot,
)
from .mcp_tool_provider import MCPPendingCall, approval_effects_for_tool
from .run_context import current_run_id, current_tool_call_id
from .tool_catalog import redact_root_locator

VIRTUAL_CLI_TOOL_NAME = "virtual_cli"
VIRTUAL_CLI_SERVER_KEY = "local:__virtual_cli__"
VIRTUAL_CLI_SERVER_LABEL = "Virtual CLI (read-only)"
SOURCE = "virtual_cli"

_MAX_RESULT_BYTES = 32 * 1024
_MAX_ERROR_CHARS = 300
_ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")


_MODEL_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "enum": list(VIRTUAL_CLI_COMMANDS),
            "description": "One fixed read-only virtual command.",
        },
        "argv": {
            "type": "array",
            "items": {"type": "string", "maxLength": 4096},
            "maxItems": MAX_ARGV_ITEMS,
            "description": (
                "Arguments for the selected command; no shell syntax. "
                "Usage: " + "; ".join(_USAGE.values()) + ". "
                "ls always includes hidden entries; -l adds type/permissions and byte size."
            ),
        },
    },
    "required": ["command", "argv"],
    "additionalProperties": False,
}


class _VirtualCliInput(BaseModel):
    """Validated model-facing Virtual CLI arguments."""

    model_config = ConfigDict(extra="forbid")

    command: VirtualCliCommand
    argv: list[str] = Field(max_length=MAX_ARGV_ITEMS)


class _AdmittedVirtualCliInput(_VirtualCliInput):
    """Validated Virtual CLI arguments with run-root selection."""

    root_alias: str | None = None


def _sanitize_result(text: str) -> str:
    text = _ANSI_ESCAPE.sub("", text)
    text = "".join(
        char
        for char in text
        if char in "\n\t" or (ord(char) >= 32 and not 127 <= ord(char) <= 159)
    )
    raw = text.encode("utf-8")
    if len(raw) <= _MAX_RESULT_BYTES:
        return text
    return raw[:_MAX_RESULT_BYTES].decode("utf-8", errors="ignore") + "\n… [truncated]"


if TYPE_CHECKING:
    from tldw_chatbook.Chat.approval_presentation import ApprovalAuthority


class VirtualCliProvider:
    """Expose one schema while resolving command and admitted-root authority."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        resolve_state: Callable[[HubTool], EffectiveToolState] | None = None,
        local_tools_enabled: Callable[[], bool] = lambda: True,
        kill_switch: Callable[[], bool] = lambda: False,
        approval_callback: Callable[[list[MCPPendingCall]], dict[str, str]]
        | None = None,
        is_session_approved: Callable[[HubTool], bool] | None = None,
        persist_approval: Callable[[HubTool, str], None] | None = None,
        persist_arg_rule: Callable[[HubTool, Mapping[str, Any]], None] | None = None,
        arg_rule_allows: Callable[[HubTool, Mapping[str, Any]], bool] | None = None,
        record_decision: Callable[[HubTool, str], None] | None = None,
        root_guard: Callable[[], bool] | None = None,
        authority_scope: Callable[[], ContextManager[Path]] | None = None,
        result_redaction_root: Path | None = None,
        workspace_executor: WorkspaceToolExecutor | None = None,
        admitted_roots: Sequence[RunAdmittedWorkspaceRoot] | None = None,
        presentation_authority: ApprovalAuthority | None = None,
    ) -> None:
        self._presentation_authority = presentation_authority
        selected_executor = (
            WorkspaceToolExecutor(workspace_root)
            if workspace_executor is None
            else workspace_executor
        )
        self._registry = VirtualCliRegistry(
            workspace_root,
            workspace_executor=selected_executor,
        )
        ordered_roots = (
            None
            if admitted_roots is None
            else tuple(sorted(admitted_roots, key=lambda authority: authority.alias))
        )
        self._admitted_roots = (
            None
            if ordered_roots is None
            else {authority.alias: authority for authority in ordered_roots}
        )
        if admitted_roots is not None and len(self._admitted_roots) != len(
            admitted_roots
        ):
            raise ValueError("admitted root aliases must be unique")
        self._registries_by_alias: dict[str, VirtualCliRegistry] = {}
        self._model_schema = copy.deepcopy(_MODEL_SCHEMA)
        if self._admitted_roots:
            usable_roots: dict[str, RunAdmittedWorkspaceRoot] = {}
            for alias, authority in self._admitted_roots.items():
                if is_remote(authority.root) and authority.workspace_executor is None:
                    # Phase 3a type boundary (task 15 review fix): without
                    # an executor in the slot, the fallback below would
                    # construct a local WorkspaceToolExecutor against the
                    # root -- laptop-disk work. Checked BEFORE the try
                    # (whose broad except would otherwise swallow the
                    # failure into a silently revoked alias: the alias
                    # vanishes from the schema with no log). Task 18's
                    # composition always supplies the remote transport
                    # executor for RemoteRoots; WITH one the registry is
                    # executor-routed and stores the descriptor unresolved.
                    raise TypeError(
                        "remote root reached laptop-disk path: virtual-CLI "
                        "per-alias executor construction"
                    )
                try:
                    executor = authority.workspace_executor or WorkspaceToolExecutor(
                        authority.root,
                        user_exclusion_paths=authority.exclusions_provider,
                    )
                    registry = VirtualCliRegistry(
                        authority.root,
                        workspace_executor=executor,
                    )
                except Exception:  # noqa: BLE001 - a raced root is revoked
                    continue
                self._registries_by_alias[alias] = registry
                usable_roots[alias] = authority
            self._admitted_roots = usable_roots
            if usable_roots:
                aliases = list(usable_roots)
                self._model_schema["properties"]["root_alias"] = {
                    "type": "string",
                    "enum": aliases,
                    "description": (
                        "Stable workspace-folder binding alias for this run."
                    ),
                }
                if len(aliases) > 1:
                    self._model_schema["required"].append("root_alias")
        self._resolve_state = resolve_state or (
            lambda _hub: EffectiveToolState(state="ask", origin="global_default")
        )
        self._local_tools_enabled = local_tools_enabled
        self._kill_switch = kill_switch
        self._approval_callback = approval_callback
        self._is_session_approved = is_session_approved
        self._persist_approval = persist_approval
        self._persist_arg_rule = persist_arg_rule
        self._arg_rule_allows = arg_rule_allows
        self._record_decision = record_decision
        self._root_guard = root_guard
        self._authority_scope = authority_scope
        self._result_redaction_root = (
            Path(result_redaction_root).resolve()
            if result_redaction_root is not None
            else None
        )
        self._stamps: dict[tuple[str, str], ApprovalStamp] = {}
        self._stamps_lock = threading.Lock()

    def path_root_aliases(self) -> tuple[str, ...] | None:
        """Return the ``root_alias`` values ``virtual_cli`` accepts this run.

        Mirrors ``LocalToolProvider.path_root_aliases`` (TASK-33940.1): the
        workspace-context note offers exactly these aliases.

        Returns:
            The sorted aliases of the usable admitted roots (``()`` when none
            survived construction), or ``None`` for a legacy provider rooted at
            ``workspace_root`` with no alias routing.
        """
        if self._admitted_roots is None:
            return None
        return tuple(sorted(self._admitted_roots))

    def list_catalog(self) -> list[ToolCatalogEntry]:
        return [
            ToolCatalogEntry(
                id=f"{SOURCE}:{VIRTUAL_CLI_TOOL_NAME}",
                name=VIRTUAL_CLI_TOOL_NAME,
                one_line_description="Run a fixed read-only virtual command without a host shell.",
                source=SOURCE,
            )
        ]

    def load_schema(self, tool_id: str) -> ToolSchema:
        name = tool_id.split(":", 1)[-1]
        if name != VIRTUAL_CLI_TOOL_NAME:
            raise KeyError(f"Unknown virtual CLI tool: {tool_id}")
        return ToolSchema(
            id=tool_id,
            name=VIRTUAL_CLI_TOOL_NAME,
            description=(
                "Run one allowlisted read-only workspace or Git command. "
                "argv is structured and is never parsed by a host shell."
            ),
            parameters=self._model_schema,
        )

    def hub_tool_for(self, command: str) -> HubTool:
        if command not in VIRTUAL_CLI_COMMANDS:
            raise KeyError(command)
        usage = _USAGE[command]
        properties = {
            "argv": {
                "type": "array",
                "items": {"type": "string"},
                "description": usage,
            }
        }
        required = ["argv"]
        root_alias_schema = self._model_schema["properties"].get("root_alias")
        if root_alias_schema is not None:
            properties["root_alias"] = copy.deepcopy(root_alias_schema)
            if "root_alias" in self._model_schema["required"]:
                required.append("root_alias")
        return HubTool(
            server_key=VIRTUAL_CLI_SERVER_KEY,
            server_label=VIRTUAL_CLI_SERVER_LABEL,
            source="local",
            name=command,
            description=(
                f"Read-only virtual command: {usage}. No host shell is invoked. "
                "Permission is independent from equivalent filesystem and Git tools."
            ),
            input_schema={
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            tags=(),
            stale=False,
            executable=True,
        )

    def hub_tools(self) -> list[HubTool]:
        return [self.hub_tool_for(command) for command in VIRTUAL_CLI_COMMANDS]

    def _validated_args(
        self, args: Mapping[str, object]
    ) -> tuple[str, Sequence[str], RunAdmittedWorkspaceRoot | None]:
        if not isinstance(args, Mapping):
            raise VirtualCliArgumentError("virtual_cli arguments must be an object")
        model = _AdmittedVirtualCliInput if self._admitted_roots else _VirtualCliInput
        try:
            validated = model.model_validate(dict(args))
        except PydanticValidationError as exc:
            message = "virtual_cli arguments do not match the tool schema"
            command = args.get("command")
            if isinstance(command, str) and command in _USAGE:
                message += f"\nUsage: {_USAGE[command]}"
            raise VirtualCliArgumentError(message) from exc
        alias = (
            validated.root_alias
            if isinstance(validated, _AdmittedVirtualCliInput)
            else None
        )
        authority = self._select_admitted_root(alias)
        request, _parsed = parse_request(validated.command, validated.argv)
        return request.command, request.argv, authority

    def _select_admitted_root(self, alias: object) -> RunAdmittedWorkspaceRoot | None:
        if self._admitted_roots is None:
            return None
        if not self._admitted_roots:
            raise VirtualCliArgumentError("no workspace root was admitted for this run")
        if alias is None:
            if len(self._admitted_roots) != 1:
                raise VirtualCliArgumentError(
                    "root_alias is required when multiple roots are admitted"
                )
            return next(iter(self._admitted_roots.values()))
        if not isinstance(alias, str) or alias not in self._admitted_roots:
            raise VirtualCliArgumentError(
                "root_alias does not name a root admitted for this run"
            )
        return self._admitted_roots[alias]

    def _authority_is_valid(self, authority: RunAdmittedWorkspaceRoot | None) -> bool:
        if authority is None:
            return self._root_is_valid()
        try:
            return bool(authority.guard(False))
        except Exception:  # noqa: BLE001 - invocation must fail closed
            return False

    def _error_redaction_root(
        self, authority: RunAdmittedWorkspaceRoot | None
    ) -> "Path | RemoteRoot | None":
        """Error-path redaction root: same as success, but never re-raises.

        Local roots get exactly the root the success path redacts against
        (unchanged behavior). A REMOTE root is returned AS the descriptor:
        Task 17 made redaction lexical, so the error path strips the
        descriptor's locator spellings the same way (the pre-Task-17
        ``None`` return was safe but inconsistent, and the success path
        no longer refuses remote dispatch).
        """
        try:
            if authority is None:
                return self._result_redaction_root
            if is_remote(authority.root):
                return authority.root
            return local_root_path(
                authority.root, site="virtual-CLI result redaction"
            )
        except TypeError:
            # The loud laptop-disk unwrap (a local path that cannot be
            # resolved) must not mask the original failure from inside
            # an ``except`` block.
            return None

    def pending_gate_for(self, call: ToolCall) -> MCPPendingCall | None:
        if call.name != VIRTUAL_CLI_TOOL_NAME:
            return None
        try:
            command, _argv, authority = self._validated_args(call.args)
            if not self._authority_is_valid(authority):
                return None
            state = self._resolve_state(self.hub_tool_for(command))
        except Exception:
            return None
        hub = self.hub_tool_for(command)
        if state.state != "ask" or self._session_approved(hub):
            return None
        if self._arg_rule_allows_safe(hub, call.args):
            # task-32281: a stored exact-input rule quiets exactly this
            # call (mirrors `MCPToolProvider.pending_gate_for()`'s own
            # `_arg_rule_allows_safe` short-circuit) -- non-matching
            # arguments for the same command still ask.
            return None
        gate = MCPPendingCall(
            presentation_authority=self._presentation_authority,
            llm_name=VIRTUAL_CLI_TOOL_NAME,
            server_key=VIRTUAL_CLI_SERVER_KEY,
            tool_name=command,
            server_label=VIRTUAL_CLI_SERVER_LABEL,
            arguments=dict(call.args),
            reason=(
                "config_changed"
                if state.config_changed
                else "risk_floored"
                if state.risk_floored
                else "ask"
            ),
            call_id=call.call_id or command,
            legacy_observation_key=not bool(call.call_id),
            effects=approval_effects_for_tool(hub),
        )
        if authority is None:
            return gate
        from .local_approval_state import locate_gate  # TASK-47886

        siblings = tuple(admitted.root for admitted in (self._admitted_roots or {}).values())
        return locate_gate(gate, authority.root, siblings)

    def apply_batch_decisions(
        self,
        run_id: str,
        decisions: dict[str, str],
        pending: Sequence[MCPPendingCall] = (),
    ) -> None:
        from .approval_observation import remember_approval_contexts

        remember_approval_contexts(self, run_id, decisions)
        with self._stamps_lock:
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            for row in pending:
                key = row.call_id or row.tool_name
                decision = decisions.get(key)
                if decision is not None:
                    self._stamps[(run_id, key)] = approval_stamp(
                        decision,
                        unanswered=approval_key_unanswered(decisions, key),
                        allowing=(
                            "approve_once",
                            "approve_session",
                            "always_allow",
                            "allow_matching",
                        ),
                    )

    def record_user_denial(self, command: str) -> None:
        """Record an explicit card denial settled before provider dispatch."""
        self._record(self.hub_tool_for(command), "denied")

    def _pop_stamp(self, run_id: str, command: str) -> str | None:
        stamp = self._pop_stamp_detail(run_id, command)
        return stamp.decision if stamp is not None else None

    def _pop_stamp_detail(self, run_id: str, command: str) -> ApprovalStamp | None:
        key = current_tool_call_id() or command
        with self._stamps_lock:
            return self._stamps.pop((run_id, key), None)

    @contextmanager
    def stamp_scope(self, run_id: str) -> Iterator[None]:
        """Hide and restore this run's pending verdicts around a child run."""
        from .approval_observation import provider_observation_scope

        with provider_observation_scope(self, run_id, clear=True):
            with self._stamps_lock:
                saved = {
                    key: value
                    for key, value in self._stamps.items()
                    if key[0] == run_id
                }
                self._stamps = {
                    key: value for key, value in self._stamps.items() if key[0] != run_id
                }
            try:
                yield
            finally:
                with self._stamps_lock:
                    self._stamps = {
                        key: value
                        for key, value in self._stamps.items()
                        if key[0] != run_id
                    }
                    self._stamps.update(saved)

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        name = tool_id.split(":", 1)[-1]
        if name != VIRTUAL_CLI_TOOL_NAME:
            return ToolResult(ok=False, error=f"Unknown virtual CLI tool: {name}")
        from .execution_capacity import current_ordinary_tree

        ordinary = current_ordinary_tree()
        if ordinary is not None:
            ordinary.check_virtual_call(self, args)
        try:
            command, argv, authority = self._validated_args(args)
        except VirtualCliArgumentError as exc:
            return ToolResult(ok=False, error=f"invalid virtual_cli request: {exc}")
        hub = self.hub_tool_for(command)
        # task-32280 fix round: six refusers used to share one "denied"
        # token, which Audit now renders as "Denied by you" -- true of
        # exactly one of them (the card Deny below). Each token names WHO
        # refused; the refusal copy the model sees is unchanged.
        if not self._authority_is_valid(authority):
            self._record(hub, UNRESOLVED_DENIED_DECISION)
            return ToolResult.blocked(LOCAL_ROOT_CHANGED_REFUSAL)
        if not self._local_tools_are_enabled():
            self._record(hub, KILL_SWITCH_DENIED_DECISION)
            return ToolResult.blocked(LOCAL_KILL_SWITCH_REFUSAL)
        if self._kill_switch_engaged():
            self._record(hub, KILL_SWITCH_DENIED_DECISION)
            return ToolResult.blocked(LOCAL_KILL_SWITCH_REFUSAL)
        try:
            state = self._resolve_state(hub)
        except Exception:
            self._record(hub, UNRESOLVED_DENIED_DECISION)
            return ToolResult.blocked(LOCAL_GATE_ERROR_REFUSAL)
        if state.state == "deny":
            self._record(hub, POLICY_DENIED_DECISION)
            return ToolResult.blocked(LOCAL_DENY_REFUSAL, approval_decision="denied")
        fact = None
        denial_refusal = ""
        if state.state == "allow":
            verdict = "allow"
        elif self._arg_rule_allows_safe(hub, args):
            # task-32281: a rule persisted by an earlier "allow_matching"
            # decision quiets exactly this call -- the identical call
            # resolves allow without re-asking.
            verdict = "allow"
        else:
            detail = self._ask_verdict_detail(hub, command, args)
            verdict = detail.decision
            fact = detail.approval_decision
            denial_refusal = detail.denial_refusal
        if verdict != "allow":
            self._record(hub, "denied-timeout" if verdict == "timeout" else "denied")
            # Qodo #7: same split as `LocalToolProvider._invoke_detailed` --
            # this branch is reached only AFTER the resolver returned
            # something other than "deny" (the configured-Off case returned
            # `LOCAL_DENY_REFUSAL` above), so a non-timeout verdict here is
            # the user's own decision and must not claim "set to Off".
            refusal = (
                LOCAL_TIMEOUT_REFUSAL
                if verdict == "timeout"
                else (denial_refusal or LOCAL_USER_DENY_REFUSAL)
            )
            return ToolResult.blocked(refusal, approval_decision=fact)

        def execute() -> ToolResult:
            from .workflow_task_scope import check_task_provider

            if ordinary is not None:
                ordinary.check_virtual_call(self, args)

            try:
                check_task_provider(self, tool_id, dict(args))
            except Exception:  # noqa: BLE001 - authority failures must refuse
                return ToolResult.blocked("workflow task scope refused")
            if not self._authority_is_valid(authority):
                return ToolResult.blocked(LOCAL_ROOT_CHANGED_REFUSAL)
            if not self._local_tools_are_enabled() or self._kill_switch_engaged():
                return ToolResult.blocked(LOCAL_KILL_SWITCH_REFUSAL)
            try:
                registry = (
                    self._registry
                    if authority is None
                    else self._registries_by_alias[authority.alias]
                )
                from ..Tools.workspace_tool_executor import bind_model_ssh

                bind_model_ssh(self, authority, registry)
                content = registry.execute(command, argv)
                # Phase 3c (Task 17), recording Task 15's conclusion: the
                # virtual CLI is executor-routed for remote roots (the
                # per-alias registry stores the descriptor unresolved and
                # projects onto the executor's closed protocol), so result
                # redaction is LEXICAL -- a RemoteRoot strips its locator
                # spellings (canonical locator / remote path / display
                # URI) through redact_root_locator without any laptop
                # disk; the pre-Task-17 loud refusal is retired.
                if authority is None:
                    redaction_root: "Path | RemoteRoot | None" = (
                        self._result_redaction_root
                    )
                elif is_remote(authority.root):
                    redaction_root = authority.root
                else:
                    redaction_root = local_root_path(
                        authority.root, site="virtual-CLI result redaction"
                    )
                content = redact_root_locator(content, redaction_root)
                return ToolResult(ok=True, content=_sanitize_result(content))
            except WorkspaceToolExecutionError as exc:
                if exc.code == "root_pin_failed":
                    return ToolResult.blocked(LOCAL_ROOT_CHANGED_REFUSAL)
                if exc.code not in {"invalid_request", "tool_failure"}:
                    return ToolResult(
                        ok=False,
                        error=LOCAL_WORKER_FAILED_REFUSAL,
                        dispatch_state="uncertain",
                    )
                error = redact_root_locator(
                    str(exc),
                    self._error_redaction_root(authority),
                )
                return ToolResult(ok=False, error=error[:_MAX_ERROR_CHARS])
            except Exception as exc:  # noqa: BLE001 - provider boundary
                error = redact_root_locator(
                    str(exc) or repr(exc),
                    self._error_redaction_root(authority),
                )
                return ToolResult(ok=False, error=error[:_MAX_ERROR_CHARS])

        scope_factory = (
            self._authority_scope if authority is None else authority.authority_scope
        )
        scope = scope_factory() if scope_factory else nullcontext()
        try:
            with scope:
                result = execute()
                return (
                    replace(result, approval_decision=fact)
                    if result.outcome != "blocked"
                    else result
                )
        except Exception:
            return ToolResult.blocked(LOCAL_AUTHORITY_UNAVAILABLE_REFUSAL)

    def _ask_verdict(self, hub: HubTool, command: str, args: dict) -> str:
        """Keep the existing raw verdict accessor over the detailed decision."""
        return self._ask_verdict_detail(hub, command, args).decision

    def _ask_verdict_detail(
        self, hub: HubTool, command: str, args: dict
    ) -> ApprovalStamp:
        detail = self._pop_stamp_detail(current_run_id(), command)
        stamp = detail.decision if detail is not None else None
        if stamp in ("approve_once", "approve_session", "always_allow"):
            if stamp != "approve_once":
                self._persist(hub, stamp)
            return ApprovalStamp("allow", detail.approval_decision)
        # task-32281: a pre-decided "allow_matching" stamp used to match
        # neither this branch nor the deny/timeout one below and fall
        # through to a re-ask (or "timeout" with no callback) -- the
        # user's own decision was silently dropped. Persist the rule for
        # THIS call's exact arguments and allow it, mirroring
        # `MCPToolProvider._apply_verdict()`'s `"allow_matching"` handling.
        if stamp == "allow_matching":
            self._persist_arg_rule_call(hub, args)
            return ApprovalStamp("allow", detail.approval_decision)
        if stamp in ("deny", "timeout"):
            return detail
        if self._session_approved(hub):
            return ApprovalStamp("allow", "approved")
        if self._approval_callback is None:
            return ApprovalStamp("timeout")
        pending = self.pending_gate_for(ToolCall(VIRTUAL_CLI_TOOL_NAME, args))
        if pending is None:
            return ApprovalStamp("timeout")
        try:
            decisions = self._approval_callback([pending]) or {}
        except Exception:
            return ApprovalStamp("timeout")
        from .approval_observation import remember_approval_contexts

        remember_approval_contexts(self, current_run_id(), decisions)
        decision = decisions.get(pending.call_id or pending.llm_name, "timeout")
        if decision in ("approve_session", "always_allow"):
            self._persist(hub, decision)
        # task-32281: the live-callback counterpart of the stamp branch
        # above -- "allow_matching" used to fall through to the final
        # `else decision` and come back as the literal string
        # "allow_matching", which `invoke()`'s `verdict != "allow"` check
        # then DENIED outright. Persisting here mirrors the stamp path.
        elif decision == "allow_matching":
            self._persist_arg_rule_call(hub, args)
        fact = approval_stamp(
            decision,
            unanswered=approval_key_unanswered(
                decisions, pending.call_id or pending.llm_name
            ),
            allowing=(
                "approve_once",
                "approve_session",
                "always_allow",
                "allow_matching",
            ),
        ).approval_decision
        from .approval_provenance import append_denial_reason

        return ApprovalStamp(
            "allow"
            if decision
            in ("approve_once", "approve_session", "always_allow", "allow_matching")
            else decision,
            fact,
            append_denial_reason(
                LOCAL_USER_DENY_REFUSAL, decisions, pending.call_id or pending.llm_name
            )
            if decision == "deny"
            else "",
        )

    def _root_is_valid(self) -> bool:
        if self._root_guard is None:
            return True
        try:
            return bool(self._root_guard())
        except Exception:
            return False

    def _local_tools_are_enabled(self) -> bool:
        try:
            return bool(self._local_tools_enabled())
        except Exception:
            return False

    def _kill_switch_engaged(self) -> bool:
        try:
            return bool(self._kill_switch())
        except Exception:
            return True

    def _session_approved(self, hub: HubTool) -> bool:
        if self._is_session_approved is None:
            return False
        try:
            return bool(self._is_session_approved(hub))
        except Exception:
            return False

    def _arg_rule_allows_safe(self, hub: HubTool, args: Mapping[str, Any]) -> bool:
        """Whether a previously-persisted exact-input rule allows THIS
        call's exact arguments (task-32281) -- mirrors `MCPToolProvider.
        _arg_rule_allows_safe()`'s never-raise, fail-closed contract, so
        the "allow_matching" decision `_ask_verdict()` persists actually
        quiets the identical call on its NEXT run instead of re-asking."""
        if self._arg_rule_allows is None:
            return False
        try:
            return bool(self._arg_rule_allows(hub, args))
        except Exception as exc:
            logger.warning(
                "Virtual CLI arg-rule check failed (exception_type={})",
                type(exc).__name__,
            )
            return False

    def _persist(self, hub: HubTool, decision: str) -> None:
        from .approval_observation import (
            approval_contexts_scope,
            provider_approval_contexts,
            publish_grant_application,
        )

        with approval_contexts_scope(provider_approval_contexts(self, hub.name)):
            if self._persist_approval is None:
                publish_grant_application("not_applied", error_code="writer_unavailable")
                return
            try:
                self._persist_approval(hub, decision)
            except Exception as exc:
                publish_grant_application("failed", error_code="writer_failed")
                logger.warning(
                    "Virtual CLI approval persistence failed (exception_type={})",
                    type(exc).__name__,
                )

    def _persist_arg_rule_call(self, hub: HubTool, args: Mapping[str, Any]) -> None:
        """Persist an exact-input allow rule for THIS call's exact
        arguments (task-32281 -- Virtual CLI's argument shape, a fixed
        command enum plus a bounded `argv` array, is stable enough to
        honor the option the approval card already offers; see
        `_ask_verdict()`'s `"allow_matching"` handling below)."""
        from .approval_observation import (
            approval_contexts_scope,
            provider_approval_contexts,
            publish_grant_application,
        )

        with approval_contexts_scope(provider_approval_contexts(self, hub.name)):
            if self._persist_arg_rule is None:
                publish_grant_application("not_applied", error_code="writer_unavailable")
                return
            try:
                self._persist_arg_rule(hub, args)
            except Exception as exc:
                publish_grant_application("failed", error_code="writer_failed")
                logger.warning(
                    "Virtual CLI arg-rule persistence failed (exception_type={})",
                    type(exc).__name__,
                )

    def _record(self, hub: HubTool, decision: str) -> None:
        if self._record_decision is None:
            return
        try:
            self._record_decision(hub, decision)
        except Exception as exc:
            logger.warning(
                "Virtual CLI decision audit failed (exception_type={})",
                type(exc).__name__,
            )


# Original provider/parser bindings, read without invoking replacement descriptors.
NATIVE_VIRTUAL_CLASS = VirtualCliProvider
_NATIVE_VIRTUAL_METHODS = tuple(
    (name, value)
    for name, value in vars(VirtualCliProvider).items()
    if callable(value) or isinstance(value, (staticmethod, classmethod, property))
)
_NATIVE_VIRTUAL_IMPORTS = tuple(
    (name, globals()[name])
    for name in ("VirtualCliRegistry", "parse_request", "WorkspaceToolExecutor")
)
_NATIVE_VIRTUAL_FUNCTIONS = tuple(
    (
        fn,
        fn.__code__,
        fn.__defaults__,
        fn.__kwdefaults__,
        tuple((fn.__kwdefaults__ or {}).items()),
        fn.__closure__,
        tuple((cell, cell.cell_contents) for cell in fn.__closure__ or ()),
    )
    for fn in dict.fromkeys(
        (
            *(
                value
                for _name, value in _NATIVE_VIRTUAL_METHODS
                if type(value).__name__ == "function"
            ),
            *(
                value
                for value in tuple(globals().values())
                if type(value).__name__ == "function" and value.__module__ == __name__
            ),
        )
    )
)

_NATIVE_VIRTUAL_CALLBACK_FIELDS = (
    "_resolve_state",
    "_local_tools_enabled",
    "_kill_switch",
    "_approval_callback",
    "_is_session_approved",
    "_persist_approval",
    "_persist_arg_rule",
    "_arg_rule_allows",
    "_record_decision",
    "_root_guard",
    "_authority_scope",
)


def observe_virtual_callbacks(provider: VirtualCliProvider) -> tuple[tuple[str, object], ...]:
    """Read the original callback slots without invoking their descriptors."""
    from inspect import getattr_static

    return tuple(
        (name, getattr_static(provider, name, None))
        for name in _NATIVE_VIRTUAL_CALLBACK_FIELDS
    )
