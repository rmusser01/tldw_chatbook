"""Ask-only model adapter for Chatbook's explicitly armed raw shell runtime."""

from __future__ import annotations

import copy
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from pydantic import ValidationError as PydanticValidationError

from tldw_chatbook.Agents.approval_provenance import (
    ApprovalStamp,
    approval_key_unanswered,
    approval_stamp,
)
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.Tools.raw_cli_executor import (
    MAX_RAW_COMMAND_BYTES,
    MAX_RAW_TIMEOUT_SECONDS,
    RawCliHardlineViolation,
    RawCliRequest,
    RawCliResult,
    RawCliStreamEvent,
    bind_model_raw_cli,
    build_scrubbed_environment,
    failure_hint,
    resolve_checked_workspace_shell_argv,
    resolve_shell_argv,
    validate_raw_cli_request,
)
from tldw_chatbook.Tools.raw_shell_host_ergonomics import (
    BackgroundShellManager,
    RawShellHostConfig,
    command_matches_prefix_allowlist,
    normalize_prefix_allowlist,
    parse_allowlisted_argv,
)
from tldw_chatbook.Utils.input_validation import (
    RawShellExecInput,
    RawShellProcessIdInput,
    RawShellStartInput,
)

from .agent_models import ToolCall, ToolCatalogEntry, ToolResult, ToolSchema
from .mcp_tool_provider import MCPPendingCall
from .run_context import current_run_id, current_tool_call_id

RAW_SHELL_TOOL_NAME = "shell_exec"
RAW_SHELL_START_TOOL_NAME = "shell_start"
RAW_SHELL_POLL_TOOL_NAME = "shell_poll"
RAW_SHELL_STOP_TOOL_NAME = "shell_stop"
_BACKGROUND_TOOL_NAMES = frozenset(
    {RAW_SHELL_START_TOOL_NAME, RAW_SHELL_POLL_TOOL_NAME, RAW_SHELL_STOP_TOOL_NAME}
)
RAW_SHELL_ALL_TOOL_NAMES = frozenset(
    {
        RAW_SHELL_TOOL_NAME,
        RAW_SHELL_START_TOOL_NAME,
        RAW_SHELL_POLL_TOOL_NAME,
        RAW_SHELL_STOP_TOOL_NAME,
    }
)
RAW_SHELL_SERVER_KEY = "local:__local__"
RAW_SHELL_SERVER_LABEL = "Raw CLI (unsafe host shell)"
SOURCE = "raw_shell"

RAW_SHELL_DENY_REFUSAL = "blocked by raw shell permissions (set to Off)"
RAW_SHELL_APPROVAL_REFUSAL = (
    "raw shell execution requires command-visible user approval; do not retry"
)
RAW_SHELL_APPROVAL_WARNING = (
    "This command runs with the full authority of the OS user and is not "
    "workspace confined. The command and output may persist in a local log."
)
#: task-32278: quotes the card's decision label, which was shortened to fit
#: the closed Select -- keep the two in step (`_RAW_SHELL_DECISION_OPTIONS`
#: in `Widgets/Chat_Widgets/chat_approval_card.py`).
RAW_SHELL_SESSION_SCOPE_NOTICE = (
    '"Until Chatbook exits" covers future raw '
    "shell commands in this Console chat, not only this displayed command. It clears on Disarm or "
    "when Chatbook exits."
)
RAW_SHELL_APPROVAL_OPTIONS = ("approve_once", "approve_session", "deny")
RawShellProgressSink = Callable[[str, str, RawCliStreamEvent | RawCliResult], None]

_SHELLS = ("auto", "bash", "powershell", "cmd")

_MODEL_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_RAW_COMMAND_BYTES,
            "description": (
                "Exact command for the selected host shell. This is not workspace "
                "confined and runs with the full authority of the OS user."
            ),
        },
        "shell": {
            "type": "string",
            "enum": list(_SHELLS),
            "default": "auto",
            "description": "Host shell selector.",
        },
        "initial_directory": {
            "type": "string",
            "description": "Optional absolute existing host directory.",
        },
        "timeout_seconds": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": MAX_RAW_TIMEOUT_SECONDS,
            "default": MAX_RAW_TIMEOUT_SECONDS,
        },
        "pty": {
            "type": "boolean",
            "default": False,
            "description": "Optional interactive PTY/ConPTY attachment when enabled by [tools.raw_shell].",
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}

_START_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "minLength": 1,
            "maxLength": MAX_RAW_COMMAND_BYTES,
            "description": "Command to launch as a bounded session-owned background shell process.",
        },
        "shell": {
            "type": "string",
            "enum": list(_SHELLS),
            "default": "auto",
            "description": "Host shell selector.",
        },
        "initial_directory": {
            "type": "string",
            "description": "Optional absolute existing host directory.",
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}

_PROC_ID_SCHEMA = {
    "type": "object",
    "properties": {
        "proc_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": 64,
            "description": "Background shell process identifier returned by shell_start.",
        },
    },
    "required": ["proc_id"],
    "additionalProperties": False,
}


class _RawCliRuntime(Protocol):
    @property
    def permitted(self) -> bool: ...

    @property
    def armed(self) -> bool: ...

    def execute(
        self,
        request: RawCliRequest,
        on_event: Callable[[RawCliStreamEvent], None],
        **kwargs: Any,
    ) -> RawCliResult: ...

    def grant_model_session(self, console_session_id: str) -> None: ...

    def model_session_granted(self, console_session_id: str) -> bool: ...

    def set_model_authority_revoker(
        self, callback: Callable[[], None] | None
    ) -> None: ...


def resolve_raw_shell_state(
    effective: EffectiveToolState,
) -> Literal["ask", "deny"]:
    """Project every non-Off stored state to Ask.

    The permission store uses ``deny`` internally; canonical UI renderers label
    that state ``Off``. In particular, a stored or hand-edited ``allow`` never
    becomes silent model authority for a host shell.

    Args:
        effective: Resolved permission-store state for the raw-shell tool.

    Returns:
        ``"deny"`` only for Off; otherwise ``"ask"``.
    """

    return "deny" if effective.state == "deny" else "ask"


def _is_posix_shell(shell: str) -> bool:
    return (os.name != "nt" and shell not in {"cmd", "powershell"}) or shell == "bash"


def raw_shell_schema(
    tool_id: str,
    *,
    max_timeout_seconds: float | None = None,
) -> ToolSchema:
    """Return the one native descriptor; callers retain all eligibility gates."""
    params: dict[str, Any] = _MODEL_SCHEMA
    if (
        max_timeout_seconds is not None
        and max_timeout_seconds != MAX_RAW_TIMEOUT_SECONDS
    ):
        params = copy.deepcopy(_MODEL_SCHEMA)
        params["properties"]["timeout_seconds"]["maximum"] = max_timeout_seconds
        params["properties"]["timeout_seconds"]["default"] = min(
            MAX_RAW_TIMEOUT_SECONDS, max_timeout_seconds
        )
    return ToolSchema(
        id=tool_id,
        name=RAW_SHELL_TOOL_NAME,
        description=(
            "Run a non-interactive command in a real host shell with the full "
            "authority of the OS user. Every command requires visible approval "
            "unless the user grants this Console session temporary authority."
        ),
        parameters=params,
    )


def _hardline_refusal(error: RawCliHardlineViolation) -> ToolResult:
    return ToolResult.blocked(
        f"{error} — this is the built-in safety floor, "
        "not a user denial; it cannot be approved or overridden"
    )


class RawShellToolProvider:
    """Expose one conditional model schema and one always-projectable policy row."""

    def __init__(
        self,
        *,
        runtime: _RawCliRuntime,
        console_session_id: str,
        initial_directory: Callable[[], Path],
        protected_roots: Callable[[], tuple[Path, ...]] = tuple,
        resolve_state: Callable[[HubTool], EffectiveToolState] | None = None,
        local_tools_enabled: Callable[[], bool] = lambda: True,
        kill_switch: Callable[[], bool] = lambda: False,
        progress_sink: RawShellProgressSink | None = None,
        prefix_allowlist: Sequence[str | Sequence[str]] = (),
        host_config: RawShellHostConfig | None = None,
        background_manager: BackgroundShellManager | None = None,
    ) -> None:
        """Initialize one Console-session raw-shell provider.

        Args:
            runtime: Existing app-owned raw CLI runtime.
            console_session_id: Nonblank Console session identity.
            initial_directory: Resolver for the default execution directory.
            protected_roots: Live local folder bindings of this chat's workspace.
            resolve_state: Resolver for the effective Ask/Off policy.
            local_tools_enabled: Live local-tools gate probe.
            kill_switch: Live global tool kill-switch probe.
            progress_sink: Optional bounded progress observer.

        Raises:
            ValueError: If ``console_session_id`` is blank.
            TypeError: If ``initial_directory`` is not callable.
        """
        if not isinstance(console_session_id, str) or not console_session_id.strip():
            raise ValueError("console_session_id must be a nonblank string")
        if not callable(initial_directory):
            raise TypeError("initial_directory must be callable")
        self._runtime = runtime
        self.console_session_id = console_session_id
        self._initial_directory = initial_directory
        self._protected_roots = protected_roots
        self._resolve_state = resolve_state or (
            lambda _hub: EffectiveToolState(state="ask", origin="global_default")
        )
        self._local_tools_enabled = local_tools_enabled
        self._kill_switch = kill_switch
        self._progress_sink = progress_sink
        self._host_config = host_config
        effective_prefixes = (
            prefix_allowlist
            if prefix_allowlist
            else (host_config.prefix_allowlist if host_config is not None else ())
        )
        self._prefix_allowlist = normalize_prefix_allowlist(effective_prefixes)
        self._background_enabled = bool(
            host_config is not None and host_config.background_processes_enabled
        )
        if background_manager is not None:
            self._background_manager = background_manager
        else:
            mgr_factory = getattr(runtime, "background_shell_manager_for", None)
            self._background_manager = (
                mgr_factory(console_session_id)
                if callable(mgr_factory)
                else BackgroundShellManager()
            )
        self._stamps: dict[tuple[str, str], ApprovalStamp] = {}
        self._one_way_door_stamps: Any = None
        self._stamps_lock = threading.Lock()
        self._authority_generation = 0

    def _owd_stamps(self) -> Any:
        stamps = getattr(self, "_one_way_door_stamps", None)
        if stamps is None:
            from tldw_chatbook.MCP.one_way_door import OneWayDoorStampStore

            stamps = OneWayDoorStampStore()
            self._one_way_door_stamps = stamps
        return stamps

    def _owd_fingerprint_args(
        self,
        command: str,
        shell: str | None = None,
        initial_directory: str | Path | None = None,
    ) -> dict[str, str]:
        from tldw_chatbook.Tools.raw_cli_executor import (
            validate_existing_absolute_directory,
        )

        resolved_shell = str(shell or "auto")
        raw_dir = (
            Path(initial_directory)
            if initial_directory is not None and str(initial_directory)
            else Path(self._initial_directory())
        )
        try:
            canonical_dir = str(validate_existing_absolute_directory(raw_dir))
        except (TypeError, ValueError, OSError):
            canonical_dir = str(raw_dir)
        return {
            "command": str(command),
            "shell": resolved_shell,
            "initial_directory": canonical_dir,
        }

    def _discard_owd_stamp(self, run_id: str) -> None:
        if self._one_way_door_stamps is not None:
            self._one_way_door_stamps.discard_call(run_id, current_tool_call_id())

    def stamp_one_way_door_call(
        self,
        run_id: str,
        call_id: str,
        command: str,
        verdict: str,
        *,
        tool_name: str = RAW_SHELL_TOOL_NAME,
        shell: str | None = None,
        initial_directory: str | Path | None = None,
        unanswered: bool = False,
    ) -> None:
        """Record a single-use, command+shell+cwd-bound one-way-door stamp."""
        fp_args = self._owd_fingerprint_args(command, shell, initial_directory)
        with self._stamps_lock:
            self._owd_stamps().record(
                run_id,
                call_id,
                verdict,
                tool_name,
                fp_args,
                unanswered=unanswered,
            )

    def catalog_enabled(self) -> bool:
        """Return whether all live gates currently permit schema discovery.

        Returns:
            ``True`` only while every raw-shell catalog gate is open.
        """

        try:
            return bool(
                self._runtime.permitted is True
                and self._runtime.armed is True
                and self._local_tools_enabled()
                and not self._kill_switch()
            )
        except Exception:
            return False

    def list_catalog(self) -> list[ToolCatalogEntry]:
        """List the raw-shell catalog row when every live gate is open.

        Returns:
            A one-entry catalog while available, otherwise an empty list.
        """
        if not self.catalog_enabled():
            return []
        rows = [
            ToolCatalogEntry(
                id=f"{SOURCE}:{RAW_SHELL_TOOL_NAME}",
                name=RAW_SHELL_TOOL_NAME,
                one_line_description=(
                    "Run one explicitly approved command in a real host shell."
                ),
                source=SOURCE,
            )
        ]
        if self._background_enabled:
            rows.extend(
                [
                    ToolCatalogEntry(
                        id=f"{SOURCE}:{RAW_SHELL_START_TOOL_NAME}",
                        name=RAW_SHELL_START_TOOL_NAME,
                        one_line_description=(
                            "Start a bounded background process in a real host shell."
                        ),
                        source=SOURCE,
                    ),
                    ToolCatalogEntry(
                        id=f"{SOURCE}:{RAW_SHELL_POLL_TOOL_NAME}",
                        name=RAW_SHELL_POLL_TOOL_NAME,
                        one_line_description=(
                            "Poll bounded stdout/stderr output and status of a background shell process."
                        ),
                        source=SOURCE,
                    ),
                    ToolCatalogEntry(
                        id=f"{SOURCE}:{RAW_SHELL_STOP_TOOL_NAME}",
                        name=RAW_SHELL_STOP_TOOL_NAME,
                        one_line_description=(
                            "Terminate a session-owned background shell process tree."
                        ),
                        source=SOURCE,
                    ),
                ]
            )
        return rows

    def load_schema(self, tool_id: str) -> ToolSchema:
        """Load the conditional raw-shell tool schema.

        Args:
            tool_id: Catalog id or tool name to load.

        Returns:
            The structured raw-shell schema.

        Raises:
            KeyError: If the id is unknown or a live gate has closed.
        """
        name = tool_id.split(":", 1)[-1]
        if not self.catalog_enabled():
            raise KeyError(f"Raw shell tool is unavailable: {tool_id}")
        if name == RAW_SHELL_TOOL_NAME:
            return raw_shell_schema(
                tool_id,
                max_timeout_seconds=(
                    self._host_config.max_timeout_seconds
                    if self._host_config is not None
                    else None
                ),
            )
        if self._background_enabled and name == RAW_SHELL_START_TOOL_NAME:
            return ToolSchema(
                id=tool_id,
                name=RAW_SHELL_START_TOOL_NAME,
                description="Start one bounded session-owned background host-shell process.",
                parameters=_START_SCHEMA,
            )
        if self._background_enabled and name == RAW_SHELL_POLL_TOOL_NAME:
            return ToolSchema(
                id=tool_id,
                name=RAW_SHELL_POLL_TOOL_NAME,
                description="Poll status and buffered output of a background shell process.",
                parameters=_PROC_ID_SCHEMA,
            )
        if self._background_enabled and name == RAW_SHELL_STOP_TOOL_NAME:
            return ToolSchema(
                id=tool_id,
                name=RAW_SHELL_STOP_TOOL_NAME,
                description="Stop and clean up a background shell process tree.",
                parameters=_PROC_ID_SCHEMA,
            )
        raise KeyError(f"Raw shell tool is unavailable: {tool_id}")

    @staticmethod
    def hub_tool() -> HubTool:
        """Return the stable Ask/Off policy identity shown in Tools.

        Returns:
            The always-projectable raw-shell Hub tool row.
        """

        return HubTool(
            server_key=RAW_SHELL_SERVER_KEY,
            server_label=RAW_SHELL_SERVER_LABEL,
            source="local",
            name=RAW_SHELL_TOOL_NAME,
            description=(
                "Unsafe real host-shell execution with full OS-user authority. "
                "Only Ask or Off is honored; Allow is always coerced to Ask."
            ),
            input_schema=_MODEL_SCHEMA,
            tags=("process",),
            stale=False,
            executable=True,
        )

    def _validated_request(
        self,
        args: Mapping[str, object],
        *,
        invocation_id: str = "validation",
    ) -> RawCliRequest:
        if not isinstance(args, Mapping):
            raise ValueError("arguments must be an object")
        cfg = self._host_config
        max_timeout = (
            cfg.max_timeout_seconds if cfg is not None else MAX_RAW_TIMEOUT_SECONDS
        )
        payload = dict(args)
        if "timeout_seconds" not in payload and max_timeout < MAX_RAW_TIMEOUT_SECONDS:
            payload["timeout_seconds"] = max_timeout
        try:
            validated = RawShellExecInput.model_validate(payload)
        except PydanticValidationError as exc:
            raise ValueError("arguments do not match the shell_exec schema") from exc
        directory = (
            Path(validated.initial_directory)
            if validated.initial_directory is not None
            else Path(self._initial_directory())
        )
        if validated.timeout_seconds > max_timeout:
            raise ValueError(
                f"timeout_seconds exceeds configured limit ({max_timeout}s)"
            )
        use_pty = bool(validated.pty)
        if use_pty and not (cfg is not None and cfg.pty_enabled):
            raise ValueError("pty execution is disabled in [tools.raw_shell]")
        request = RawCliRequest(
            invocation_id=invocation_id,
            caller="model",
            command=validated.command,
            shell=validated.shell,
            initial_directory=directory,
            timeout_seconds=validated.timeout_seconds,
            console_session_id=self.console_session_id,
            pty=use_pty,
            env_include_dev_toolchains=(
                cfg.include_dev_toolchains if cfg is not None else False
            ),
            env_passthrough=(cfg.env_passthrough if cfg is not None else ()),
            env_denylist=(cfg.env_denylist if cfg is not None else ()),
            max_timeout_seconds=max_timeout,
        )
        request = validate_raw_cli_request(request, max_timeout_seconds=max_timeout)
        try:
            roots = self._protected_roots()
            if not isinstance(roots, tuple) or any(
                not isinstance(root, Path)
                or not root.is_absolute()
                or "\0" in str(root)
                for root in roots
            ):
                raise ValueError("invalid workspace folder bindings")
        except Exception:
            raise RawCliHardlineViolation("workspace-protection-unavailable") from None
        if not roots:
            return request
        request = replace(request, protected_roots=roots)
        try:
            resolve_checked_workspace_shell_argv(request)
        except FileNotFoundError:
            # Leave the usual permission flow and unavailable-shell outcome in place.
            pass
        return request

    def pending_gate_for(self, call: ToolCall) -> MCPPendingCall | None:
        """Build one complete, independently addressable raw approval row.

        Args:
            call: Proposed model tool call.

        Returns:
            A command-visible approval row, or ``None`` when no review is
            required or the call is invalid or unavailable.
        """
        if call.name not in {RAW_SHELL_TOOL_NAME, RAW_SHELL_START_TOOL_NAME} or not self.catalog_enabled():
            return None
        if call.name == RAW_SHELL_START_TOOL_NAME and not self._background_enabled:
            return None
        try:
            if call.name == RAW_SHELL_START_TOOL_NAME:
                parsed_start = RawShellStartInput.model_validate(dict(call.args))
                start_args: dict[str, object] = {
                    "command": parsed_start.command,
                    "shell": parsed_start.shell,
                }
                if parsed_start.initial_directory is not None:
                    start_args["initial_directory"] = parsed_start.initial_directory
                request = self._validated_request(
                    start_args,
                    invocation_id=call.call_id or "raw-shell-approval",
                )
            else:
                request = self._validated_request(
                    call.args,
                    invocation_id=call.call_id or "raw-shell-approval",
                )
            state = resolve_raw_shell_state(self._resolve_state(self.hub_tool()))
            session_granted = self._runtime.model_session_granted(
                self.console_session_id
            )
        except Exception:
            return None
        if state != "ask":
            return None
        from tldw_chatbook.MCP.one_way_door import (
            ONE_WAY_DOOR_OPTIONS,
            ONE_WAY_DOOR_REASON,
            classify_shell_command_one_way_door,
            format_one_way_door_warning,
        )

        owd_match = classify_shell_command_one_way_door(request.command)
        if owd_match is None and session_granted:
            return None
        posix_shell = _is_posix_shell(request.shell)
        if (
            owd_match is None
            and call.name == RAW_SHELL_TOOL_NAME
            and self._prefix_allowlist
            and command_matches_prefix_allowlist(
                request.command, self._prefix_allowlist, posix=posix_shell
            )
        ):
            return None
        from tldw_chatbook.Chat.approval_presentation import ApprovalAuthority

        return MCPPendingCall(
            presentation_authority=ApprovalAuthority("raw_shell", self.console_session_id,
                "Console chat", str(request.initial_directory), "console_chat", "call", "Disarm or exit"),
            requires_individual_review=True,
            llm_name=call.name,
            server_key=RAW_SHELL_SERVER_KEY,
            tool_name=call.name,
            server_label=RAW_SHELL_SERVER_LABEL,
            arguments=(
                {
                    "command": request.command,
                    "shell": request.shell,
                    "initial_directory": str(request.initial_directory),
                }
                if call.name == RAW_SHELL_START_TOOL_NAME
                else {
                    "command": request.command,
                    "shell": request.shell,
                    "initial_directory": str(request.initial_directory),
                    "timeout_seconds": request.timeout_seconds,
                }
            ),
            reason=ONE_WAY_DOOR_REASON if owd_match is not None else "ask",
            options=(
                ONE_WAY_DOOR_OPTIONS
                if owd_match is not None
                else RAW_SHELL_APPROVAL_OPTIONS
            ),
            call_id=call.call_id,
            full_command=request.command,
            warning=(
                format_one_way_door_warning(owd_match)
                if owd_match is not None
                else RAW_SHELL_APPROVAL_WARNING
            ),
            scope_notice="" if owd_match is not None else RAW_SHELL_SESSION_SCOPE_NOTICE,
        )

    def apply_batch_decisions(
        self,
        run_id: str,
        decisions: dict[str, str],
        pending: Sequence[MCPPendingCall] = (),
        *,
        authority_generation: int | None = None,
    ) -> None:
        """Replace this run's stamps and apply any session-wide grant.

        Args:
            run_id: Agent run that will consume the decisions.
            decisions: Approval decision keyed by normalized call id.
            pending: Approval rows shown to the user.
            authority_generation: Optional generation captured before review.
        """
        from .approval_observation import (
            ApprovalObservationContext,
            approval_contexts_scope,
            decision_approval_contexts,
            publish_grant_application,
        )

        from tldw_chatbook.MCP.one_way_door import (
            ONE_WAY_DOOR_REASON,
            classify_shell_command_one_way_door,
        )

        def _row_command(row: MCPPendingCall) -> str:
            if row.full_command:
                return row.full_command
            args_map = row.captured_arguments if row.captured_arguments is not None else row.arguments
            return str((args_map or {}).get("command", ""))

        def _is_owd_row(row: MCPPendingCall) -> bool:
            return (
                row.reason == ONE_WAY_DOOR_REASON
                or classify_shell_command_one_way_door(_row_command(row)) is not None
            )

        keys = tuple(
            row.call_id or row.llm_name
            for row in pending
            if not _is_owd_row(row)
            and decisions.get(row.call_id or row.llm_name) == "approve_session"
        )
        contexts = decision_approval_contexts(decisions, keys)
        observations = []
        buffered = tuple(
            ApprovalObservationContext(context.identity, observations.append)
            for context in contexts
        )

        def apply():
            with self._stamps_lock:
                if (
                    authority_generation is not None
                    and authority_generation != self._authority_generation
                ):
                    publish_grant_application(
                        "not_applied", error_code="authority_unavailable"
                    )
                    return
                self._stamps = {
                    key: value for key, value in self._stamps.items() if key[0] != run_id
                }
                if self._one_way_door_stamps is not None:
                    self._one_way_door_stamps.clear_run(run_id)
                grant_session = False
                for row in pending:
                    key = row.call_id or row.llm_name
                    decision = decisions.get(key)
                    if _is_owd_row(row):
                        if decision is None:
                            continue
                        row_args = (
                            row.captured_arguments
                            if row.captured_arguments is not None
                            else row.arguments
                        ) or {}
                        self._owd_stamps().record(
                            run_id,
                            row.call_id,
                            decision,
                            row.tool_name or RAW_SHELL_TOOL_NAME,
                            self._owd_fingerprint_args(
                                _row_command(row),
                                row_args.get("shell"),
                                row_args.get("initial_directory"),
                            ),
                            unanswered=approval_key_unanswered(decisions, key),
                        )
                        continue
                    if decision not in RAW_SHELL_APPROVAL_OPTIONS:
                        continue
                    self._stamps[(run_id, key)] = approval_stamp(
                        decision,
                        unanswered=approval_key_unanswered(decisions, key),
                        allowing=("approve_once", "approve_session"),
                    )
                    if decision == "approve_session":
                        grant_session = True
                if not grant_session:
                    return
                try:
                    state = resolve_raw_shell_state(self._resolve_state(self.hub_tool()))
                    if self.catalog_enabled() and state == "ask":
                        # Keep the provider lock through the runtime write. Disarm
                        # closes the runtime first and then waits on this same lock
                        # to advance the generation, so an old approval can land
                        # either wholly before disarm or wholly before revocation,
                        # never after a completed disarm/re-arm cycle.
                        self._runtime.grant_model_session(self.console_session_id)
                    else:
                        publish_grant_application(
                            "not_applied", error_code="authority_unavailable"
                        )
                except Exception:
                    publish_grant_application("failed", error_code="writer_failed")
                    return

        with approval_contexts_scope(buffered):
            apply()
        for observation in observations:
            for context in contexts:
                if context.identity == observation.identity:
                    context.publish(
                        observation.kind,
                        observation.outcome,
                        actual_scope=observation.actual_scope,
                        error_code=observation.error_code,
                    )

    @property
    def authority_generation(self) -> int:
        """Return the generation that approval round trips must still match.

        Returns:
            Current raw-shell authority generation.
        """
        with self._stamps_lock:
            return self._authority_generation

    def close_background_processes(self) -> int:
        """Stop all session-owned background shell process trees."""
        snapshots = self._background_manager.close_all()
        return len(snapshots)

    def revoke_approval_stamps(self) -> int:
        """Invalidate every pending stamp and terminate active background shells.

        Returns:
            Number of approval stamps removed.
        """
        with self._stamps_lock:
            revoked = len(self._stamps)
            self._stamps.clear()
            if self._one_way_door_stamps is not None:
                revoked += self._one_way_door_stamps.clear_all()
            self._authority_generation += 1
        self.close_background_processes()
        return revoked

    def _pop_stamp(self, run_id: str, fallback: str) -> str | None:
        stamp = self._pop_stamp_detail(run_id, fallback)
        return stamp.decision if stamp is not None else None

    def _pop_stamp_detail(self, run_id: str, fallback: str) -> ApprovalStamp | None:
        key = current_tool_call_id() or fallback
        with self._stamps_lock:
            stamp = self._stamps.pop((run_id, key), None)
            if stamp is None and key != fallback:
                stamp = self._stamps.pop((run_id, fallback), None)
            return stamp

    @contextmanager
    def stamp_scope(self, run_id: str) -> Iterator[None]:
        """Hide and restore this run's approvals around a nested child run.

        Args:
            run_id: Parent run whose stamps must be isolated.

        Yields:
            Control while the parent run's stamps are hidden.
        """
        with self._stamps_lock:
            authority_generation = self._authority_generation
            saved = {
                key: value for key, value in self._stamps.items() if key[0] == run_id
            }
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            saved_owd = (
                self._one_way_door_stamps.snapshot_run(run_id, clear=True)
                if self._one_way_door_stamps is not None
                else None
            )
        try:
            yield
        finally:
            with self._stamps_lock:
                self._stamps = {
                    key: value
                    for key, value in self._stamps.items()
                    if key[0] != run_id
                }
                if self._one_way_door_stamps is not None:
                    if (
                        authority_generation == self._authority_generation
                        and saved_owd is not None
                    ):
                        self._one_way_door_stamps.restore_run(run_id, saved_owd)
                    else:
                        self._one_way_door_stamps.clear_run(run_id)
                if authority_generation == self._authority_generation:
                    self._stamps.update(saved)

    def invoke(self, tool_id: str, args: Mapping[str, object]) -> ToolResult:
        """Validate, authorize, and execute one model raw-shell call.

        Args:
            tool_id: Catalog id or tool name being invoked.
            args: Untrusted model arguments for ``shell_exec``.

        Returns:
            A bounded ordinary tool result or a fail-closed refusal.
        """
        name = tool_id.split(":", 1)[-1]
        if self._background_enabled and name in _BACKGROUND_TOOL_NAMES:
            return self._invoke_background_tool(name, args)
        if name != RAW_SHELL_TOOL_NAME:
            return ToolResult(ok=False, error=f"Unknown raw shell tool: {name}")
        run_id = current_run_id()
        call_id = current_tool_call_id() or RAW_SHELL_TOOL_NAME
        from .workflow_task_scope import check_task_provider

        try:
            check_task_provider(self, tool_id, dict(args))
        except Exception:  # noqa: BLE001 - authority failures must refuse
            self._discard_owd_stamp(run_id)
            return ToolResult.blocked("workflow task scope refused")
        try:
            request = self._validated_request(
                args,
                invocation_id=current_tool_call_id() or f"raw-shell-{uuid4()}",
            )
        except RawCliHardlineViolation as exc:
            self._discard_owd_stamp(run_id)
            if exc.rule.startswith("workspace-"):
                from tldw_chatbook.MCP.one_way_door import (
                    classify_shell_command_one_way_door,
                )

                raw_cmd = args.get("command") if isinstance(args, Mapping) else ""
                if (
                    not isinstance(raw_cmd, str)
                    or classify_shell_command_one_way_door(raw_cmd) is None
                ):
                    self._pop_stamp_detail(run_id, RAW_SHELL_TOOL_NAME)
            return _hardline_refusal(exc)
        except (TypeError, ValueError, OSError) as exc:
            self._discard_owd_stamp(run_id)
            return ToolResult(ok=False, error=f"invalid shell_exec request: {exc}")
        from tldw_chatbook.MCP.one_way_door import classify_shell_command_one_way_door

        is_owd = classify_shell_command_one_way_door(request.command) is not None
        if not self.catalog_enabled():
            self._discard_owd_stamp(run_id)
            if not is_owd:
                self._pop_stamp_detail(run_id, RAW_SHELL_TOOL_NAME)
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        try:
            state = resolve_raw_shell_state(self._resolve_state(self.hub_tool()))
        except Exception:
            self._discard_owd_stamp(run_id)
            if not is_owd:
                self._pop_stamp_detail(run_id, RAW_SHELL_TOOL_NAME)
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        if state == "deny":
            self._discard_owd_stamp(run_id)
            if not is_owd:
                self._pop_stamp_detail(run_id, RAW_SHELL_TOOL_NAME)
            return ToolResult.blocked(
                RAW_SHELL_DENY_REFUSAL, approval_decision="denied"
            )
        if is_owd:
            owd_detail = (
                self._one_way_door_stamps.pop_verified_detail(
                    run_id,
                    current_tool_call_id(),
                    RAW_SHELL_TOOL_NAME,
                    self._owd_fingerprint_args(
                        request.command,
                        request.shell,
                        request.initial_directory,
                    ),
                )
                if self._one_way_door_stamps is not None
                else None
            )
            if owd_detail is None:
                return ToolResult.blocked(RAW_SHELL_APPROVAL_REFUSAL)
            owd_verdict, owd_unanswered = owd_detail
            if owd_verdict != "approve_once":
                return ToolResult.blocked(
                    RAW_SHELL_APPROVAL_REFUSAL,
                    approval_decision=None if owd_unanswered else "denied",
                )
        else:
            detail = self._pop_stamp_detail(run_id, RAW_SHELL_TOOL_NAME)
            stamp = detail.decision if detail is not None else None
            if detail is not None and detail.decision in {"deny", "timeout"}:
                return ToolResult.blocked(
                    RAW_SHELL_APPROVAL_REFUSAL, approval_decision=detail.approval_decision
                )
            approved = stamp in {"approve_once", "approve_session"}
            if not approved:
                try:
                    approved = self._runtime.model_session_granted(
                        self.console_session_id
                    )
                except Exception:
                    approved = False
            allowlisted_argv: tuple[str, ...] | None = None
            if not approved and self._prefix_allowlist:
                posix_shell = _is_posix_shell(request.shell)
                allowlisted_argv = parse_allowlisted_argv(
                    request.command, self._prefix_allowlist, posix=posix_shell
                )
                if allowlisted_argv is not None:
                    approved = True
                    request = replace(request, direct_argv=allowlisted_argv)
            if not approved:
                return ToolResult.blocked(RAW_SHELL_APPROVAL_REFUSAL)

        # Final provider-side recheck immediately before handing the validated
        # request to RawCliRuntime. The runtime performs its own lock-protected
        # permission/arm recheck again at worker admission.
        if not self.catalog_enabled():
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        try:
            if resolve_raw_shell_state(self._resolve_state(self.hub_tool())) == "deny":
                return ToolResult.blocked(
                    RAW_SHELL_DENY_REFUSAL, approval_decision="denied"
                )
            from .code_review_checks import current_check_execution

            check_execution = current_check_execution()
            callbacks = {}
            if check_execution is not None:
                if (
                    check_execution.provider is not self
                    or dict(args) != check_execution.arguments
                ):
                    return ToolResult.blocked(
                        "check execution owner or specification mismatch"
                    )
                callbacks["on_started"] = lambda _started: check_execution.accepted(
                    request.invocation_id
                )
                callbacks["admission_scope"] = check_execution.admission_scope
            try:
                check_task_provider(self, tool_id, dict(args))
            except Exception:  # noqa: BLE001 - authority failures must refuse
                return ToolResult.blocked("workflow task scope refused")
            from .workflow_task_scope import current_task_authorization

            authorization = current_task_authorization()
            observation = None
            if authorization is not None and authorization._required_evidence:
                observation = authorization._required_evidence[0].begin_shell(
                    self, request
                )
            bind_model_raw_cli(self, request)
            result = self._runtime.execute(
                request,
                lambda event: self._emit_progress(run_id, call_id, event),
                **callbacks,
                **(
                    {"required_output": observation.output}
                    if observation is not None
                    else {}
                ),
            )
            if check_execution is not None:
                check_execution.settled(result)
            if observation is not None:
                authorization._required_evidence[0].finish_shell(observation, result)
            self._emit_progress(run_id, call_id, result)
        except RawCliHardlineViolation as exc:
            return _hardline_refusal(exc)
        except Exception as exc:
            detail = (str(exc) or type(exc).__name__)[:300]
            return ToolResult(
                ok=False,
                error=f"raw shell execution failed: {detail}",
                outcome="failed",
            )
        return self._tool_result(result, command=request.command)

    def _invoke_background_tool(
        self, name: str, args: Mapping[str, object]
    ) -> ToolResult:
        from .workflow_task_scope import check_task_provider

        run_id = current_run_id()
        is_start = name == RAW_SHELL_START_TOOL_NAME
        try:
            check_task_provider(self, f"{SOURCE}:{name}", dict(args))
        except Exception:  # noqa: BLE001 - authority failures must refuse
            if is_start:
                self._discard_owd_stamp(run_id)
            return ToolResult.blocked("workflow task scope refused")
        if not self.catalog_enabled():
            if is_start:
                self._discard_owd_stamp(run_id)
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        try:
            state = resolve_raw_shell_state(self._resolve_state(self.hub_tool()))
        except Exception:
            if is_start:
                self._discard_owd_stamp(run_id)
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        if state == "deny":
            if is_start:
                self._discard_owd_stamp(run_id)
            return ToolResult.blocked(
                RAW_SHELL_DENY_REFUSAL, approval_decision="denied"
            )
        if name in {RAW_SHELL_POLL_TOOL_NAME, RAW_SHELL_STOP_TOOL_NAME}:
            try:
                parsed = RawShellProcessIdInput.model_validate(dict(args))
            except PydanticValidationError as exc:
                return ToolResult(ok=False, error=f"invalid {name} request: {exc}")
            try:
                snap = (
                    self._background_manager.poll(parsed.proc_id)
                    if name == RAW_SHELL_POLL_TOOL_NAME
                    else self._background_manager.stop(parsed.proc_id)
                )
            except KeyError as exc:
                return ToolResult(ok=False, error=str(exc))
            return ToolResult(
                ok=True,
                content=(
                    f"proc_id: {snap.proc_id}\n"
                    f"running: {str(snap.running).lower()}\n"
                    f"exit_code: {snap.exit_code}\n"
                    f"truncated: {str(snap.truncated).lower()}\n"
                    f"cleanup_proven: {str(snap.cleanup_proven).lower()}\n"
                    f"stdout:\n{snap.stdout_delta or '(no output)'}\n"
                    f"stderr:\n{snap.stderr_delta or '(no output)'}"
                ),
            )
        # shell_start requires explicit approval stamp (and OWD single-use stamp for OWD commands).
        try:
            parsed_start = RawShellStartInput.model_validate(dict(args))
            request = self._validated_request(
                {
                    "command": parsed_start.command,
                    "shell": parsed_start.shell,
                    **(
                        {"initial_directory": parsed_start.initial_directory}
                        if parsed_start.initial_directory is not None
                        else {}
                    ),
                },
                invocation_id=current_tool_call_id() or f"raw-shell-bg-{uuid4()}",
            )
        except RawCliHardlineViolation as exc:
            self._discard_owd_stamp(run_id)
            return _hardline_refusal(exc)
        except (PydanticValidationError, TypeError, ValueError, OSError) as exc:
            self._discard_owd_stamp(run_id)
            return ToolResult(ok=False, error=f"invalid shell_start request: {exc}")
        from tldw_chatbook.MCP.one_way_door import classify_shell_command_one_way_door

        if classify_shell_command_one_way_door(request.command) is not None:
            owd_detail = (
                self._one_way_door_stamps.pop_verified_detail(
                    run_id,
                    current_tool_call_id(),
                    RAW_SHELL_START_TOOL_NAME,
                    self._owd_fingerprint_args(
                        request.command,
                        request.shell,
                        request.initial_directory,
                    ),
                )
                if self._one_way_door_stamps is not None
                else None
            )
            if owd_detail is None:
                return ToolResult.blocked(RAW_SHELL_APPROVAL_REFUSAL)
            owd_verdict, owd_unanswered = owd_detail
            if owd_verdict != "approve_once":
                return ToolResult.blocked(
                    RAW_SHELL_APPROVAL_REFUSAL,
                    approval_decision=None if owd_unanswered else "denied",
                )
        else:
            detail = self._pop_stamp_detail(run_id, RAW_SHELL_START_TOOL_NAME)
            stamp = detail.decision if detail is not None else None
            if detail is not None and detail.decision in {"deny", "timeout"}:
                return ToolResult.blocked(
                    RAW_SHELL_APPROVAL_REFUSAL, approval_decision=detail.approval_decision
                )
            approved = stamp in {"approve_once", "approve_session"} or bool(
                self._runtime.model_session_granted(self.console_session_id)
            )
            if not approved:
                return ToolResult.blocked(RAW_SHELL_APPROVAL_REFUSAL)
        # Post-approval recheck right before spawning host process.
        if not self.catalog_enabled():
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        try:
            if resolve_raw_shell_state(self._resolve_state(self.hub_tool())) == "deny":
                return ToolResult.blocked(
                    RAW_SHELL_DENY_REFUSAL, approval_decision="denied"
                )
        except Exception:
            return ToolResult.blocked(RAW_SHELL_DENY_REFUSAL)
        try:
            argv = resolve_shell_argv(request.shell, request.command)
        except FileNotFoundError:
            return ToolResult(
                ok=False, error="raw CLI shell unavailable", outcome="failed"
            )
        env = build_scrubbed_environment(
            include_dev_toolchains=request.env_include_dev_toolchains,
            extra_passthrough_globs=request.env_passthrough,
            extra_denylist_globs=request.env_denylist,
        )
        try:
            proc_id = self._background_manager.start(
                argv,
                command=request.command,
                cwd=request.initial_directory,
                env=env,
            )
        except Exception as exc:
            return ToolResult(ok=False, error=f"shell_start failed: {exc}")
        return ToolResult(ok=True, content=f"proc_id: {proc_id}\nrunning: true")

    def _emit_progress(
        self,
        run_id: str,
        call_id: str,
        event: RawCliStreamEvent | RawCliResult,
    ) -> None:
        """Forward bounded session-only progress without affecting execution."""
        sink = self._progress_sink
        if sink is None:
            return
        try:
            sink(run_id, call_id, event)
        except Exception:
            return

    @staticmethod
    def _tool_result(result: RawCliResult, *, command: str = "") -> ToolResult:
        """Map one executor settlement to the ordinary bounded tool contract."""
        from tldw_chatbook.Tools.shell_search_outcomes import is_empty_search

        if result.prelaunch_refusal_rule is not None:
            return _hardline_refusal(
                RawCliHardlineViolation(result.prelaunch_refusal_rule)
            )

        exit_code = "none" if result.exit_code is None else str(result.exit_code)
        detail = (
            f"terminal_state: {result.terminal_state}\n"
            f"resolved_shell: {result.resolved_shell}\n"
            f"initial_directory: {result.initial_directory}\n"
            f"elapsed_seconds: {result.elapsed_seconds:.3f}\n"
            f"exit_code: {exit_code}\n"
            f"truncated: {str(result.truncated).lower()}\n"
            f"cleanup_proven: {str(result.cleanup_proven).lower()}\n"
            f"stdout:\n{result.stdout_preview or '(no output)'}\n"
            f"stderr:\n{result.stderr_preview or '(no output)'}"
        )
        # TASK-26006: one labeled recovery line for known failure shapes,
        # APPENDED after the untouched output -- never on success, never
        # more than one, absent for unrecognized failures.
        hint = failure_hint(
            result.exit_code,
            f"{result.stdout_preview}\n{result.stderr_preview}",
        )
        if hint is not None:
            detail = f"{detail}\n{hint}"
        if result.terminal_state == "exited" and (
            result.exit_code == 0
            or not result.truncated
            and is_empty_search(
                command,
                result.exit_code,
                result.stderr_preview,
                shell=result.resolved_shell,
            )
        ):
            return ToolResult(ok=True, content=detail)
        if result.terminal_state == "timed_out":
            outcome = "timeout"
        elif result.terminal_state == "cancelled":
            outcome = "cancelled"
        elif result.terminal_state == "refused":
            outcome = "blocked"
        else:
            outcome = "failed"
        return ToolResult(ok=False, error=detail, outcome=outcome)


__all__ = [
    "RAW_SHELL_ALL_TOOL_NAMES",
    "RAW_SHELL_POLL_TOOL_NAME",
    "RAW_SHELL_SERVER_KEY",
    "RAW_SHELL_SERVER_LABEL",
    "RAW_SHELL_START_TOOL_NAME",
    "RAW_SHELL_STOP_TOOL_NAME",
    "RAW_SHELL_TOOL_NAME",
    "RawShellProgressSink",
    "RawShellToolProvider",
    "resolve_raw_shell_state",
]


# Original pure metadata for the conditional prospective planning descriptor.
from copy import deepcopy as _planning_deepcopy

_PLANNING_SHELL_SCHEMA = _planning_deepcopy(_MODEL_SCHEMA)
_PLANNING_SHELL_DESCRIPTOR = (
    raw_shell_schema,
    raw_shell_schema.__code__,
    raw_shell_schema.__defaults__,
    raw_shell_schema.__kwdefaults__,
    tuple((raw_shell_schema.__kwdefaults__ or {}).items()),
    raw_shell_schema.__closure__,
    tuple((c, c.cell_contents) for c in raw_shell_schema.__closure__ or ()),
)


def planning_shell_schema_changed() -> bool:
    """Compare the live descriptor schema with its original planning snapshot."""
    return _MODEL_SCHEMA != _PLANNING_SHELL_SCHEMA
