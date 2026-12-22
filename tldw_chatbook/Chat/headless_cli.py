"""Viewless headless CLI modes (-p print, --mode json, --mode rpc) and --cwd repo binding (TASK-48310, ADR-428).

Deliberately imports ZERO Textual modules so automation, CI pipelines, and
IDE/Antigravity embedding pay zero TUI import cost.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import threading
from typing import Any, Literal, TextIO
from uuid import uuid4

from tldw_chatbook.Utils.launch_options import build_launch_parser

ApprovalMode = Literal["fail-closed", "sandbox-auto", "policy-only"]
HeadlessMode = Literal["print", "json", "rpc"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_STUCK = 2
EXIT_DENIED = 3


@dataclass(frozen=True, slots=True)
class CwdWorkspaceBinding:
    """Validated ``--cwd`` repository binding with explicit first-time consent state."""

    root: Path
    workspace_name: str
    consent_verified: bool
    admitted_roots: tuple[Path, ...]


def resolve_cwd_binding(
    cwd: str | Path,
    *,
    workspace_name: str | None = None,
    consent_store_path: Path | None = None,
    grant_consent: bool = False,
) -> CwdWorkspaceBinding:
    """Validate ``--cwd`` and check/record first-time repository consent."""
    resolved = Path(cwd).expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"--cwd target is not an existing directory: {resolved}")
    name = (workspace_name or "").strip() or resolved.name or "workspace"

    consented: set[str] = set()
    if consent_store_path is not None and consent_store_path.is_file():
        try:
            raw = json.loads(consent_store_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                consented = {str(item) for item in raw if isinstance(item, str)}
        except (OSError, json.JSONDecodeError):
            consented = set()

    key = str(resolved)
    verified = key in consented
    if grant_consent and not verified:
        consented.add(key)
        verified = True
        if consent_store_path is not None:
            consent_store_path.parent.mkdir(parents=True, exist_ok=True)
            consent_store_path.write_text(
                json.dumps(sorted(consented), indent=2),
                encoding="utf-8",
            )

    return CwdWorkspaceBinding(
        root=resolved,
        workspace_name=name,
        consent_verified=verified,
        admitted_roots=(resolved,) if verified else (),
    )


@dataclass(frozen=True, slots=True)
class HeadlessApprovalDecision:
    """Result of evaluating a tool call under non-interactive approval posture."""

    allowed: bool
    reason: str = ""


class HeadlessApprovalPolicy:
    """Fail-closed non-interactive approval gate (never hangs on an absent TUI modal)."""

    def __init__(
        self,
        mode: ApprovalMode = "fail-closed",
        *,
        sandbox_verified: bool = False,
        rpc_approver: Callable[[str, Mapping[str, Any]], bool] | None = None,
    ) -> None:
        self.mode = mode
        self.sandbox_verified = sandbox_verified
        self._rpc_approver = rpc_approver

    def evaluate(
        self,
        tool_name: str,
        effective_state: Literal["allow", "ask", "deny"],
        args: Mapping[str, Any] | None = None,
    ) -> HeadlessApprovalDecision:
        if effective_state == "deny":
            return HeadlessApprovalDecision(
                allowed=False,
                reason=f"Tool {tool_name!r} is denied by policy.",
            )
        if effective_state == "allow":
            return HeadlessApprovalDecision(allowed=True, reason="policy allow")
        # effective_state == "ask":
        if self._rpc_approver is not None:
            approved = bool(self._rpc_approver(tool_name, args or {}))
            return HeadlessApprovalDecision(
                allowed=approved,
                reason="approved via rpc" if approved else "denied via rpc",
            )
        if self.mode == "sandbox-auto" and self.sandbox_verified:
            return HeadlessApprovalDecision(
                allowed=True,
                reason="auto-approved under verified sandbox",
            )
        return HeadlessApprovalDecision(
            allowed=False,
            reason=(
                f"Tool {tool_name!r} requires approval and was refused in "
                f"non-interactive mode (--approval-mode {self.mode})."
            ),
        )


@dataclass(frozen=True, slots=True)
class HeadlessEvent:
    """Structured event emitted by ``--mode json`` (NDJSON) and ``--mode rpc``."""

    kind: Literal[
        "run_start",
        "text_delta",
        "thinking_delta",
        "tool_call",
        "tool_result",
        "usage",
        "terminal",
    ]
    run_id: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.kind, "run_id": self.run_id, **self.data}

    def to_ndjson_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class HeadlessTurnRequest:
    """Normalized request for one viewless agent turn."""

    prompt: str
    provider: str | None = None
    model: str | None = None
    cwd: Path | None = None
    workspace: str | None = None
    approval_mode: ApprovalMode = "fail-closed"
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    history: tuple[Mapping[str, Any], ...] = ()
    max_turns: int = 8
    max_tokens: int | None = None
    read_only: bool = False
    enable_tools: bool = True


@dataclass(frozen=True, slots=True)
class HeadlessTurnOutcome:
    """Deterministic terminal outcome of one headless turn."""

    run_id: str
    status: Literal["done", "error", "stuck", "denied", "cancelled"]
    final_text: str = ""
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        if self.status == "done":
            return EXIT_OK
        if self.status == "stuck":
            return EXIT_STUCK
        if self.status == "denied":
            return EXIT_DENIED
        return EXIT_ERROR


HeadlessTurnRunner = Callable[
    [
        HeadlessTurnRequest,
        HeadlessApprovalPolicy,
        Callable[[HeadlessEvent], None],
        threading.Event,
        Callable[[], list[str]],
    ],
    HeadlessTurnOutcome,
]


def _extract_reply_fields(
    raw_reply: Any,
) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
    """Extract ``(text, reasoning, tool_calls, usage)`` from a ``chat_api_call`` return value."""
    if isinstance(raw_reply, str):
        return raw_reply, "", [], {}
    if not isinstance(raw_reply, Mapping):
        return "", "", [], {}
    usage = dict(raw_reply.get("usage")) if isinstance(raw_reply.get("usage"), Mapping) else {}
    choices = raw_reply.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            content = msg.get("content")
            text = content if isinstance(content, str) else ""
            reasoning = str(msg.get("reasoning_content") or "")
            raw_calls = msg.get("tool_calls")
            tool_calls = (
                [dict(c) for c in raw_calls if isinstance(c, Mapping)]
                if isinstance(raw_calls, list)
                else []
            )
            return text, reasoning, tool_calls, usage
    fallback_text = raw_reply.get("content") or raw_reply.get("text") or ""
    return (fallback_text if isinstance(fallback_text, str) else ""), "", [], usage


def _build_headless_local_tools(
    cwd: Path | None, *, read_only: bool
) -> tuple[list[dict[str, Any]], dict[str, Callable[[Mapping[str, Any]], str]], set[str]]:
    """Compose viewless ``fs_*`` tools scoped strictly to ``cwd``."""
    if cwd is None or not Path(cwd).is_dir():
        return [], {}, set()
    root = Path(cwd).resolve()
    try:
        from tldw_chatbook.Tools import local_tool_impls as lti
    except Exception:
        return [], {}, set()

    schemas: list[dict[str, Any]] = []
    executors: dict[str, Callable[[Mapping[str, Any]], str]] = {}
    mutating: set[str] = set()

    specs = (
        (
            "fs_list",
            "list_directory",
            "List files and directories under the admitted workspace root.",
            {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
            False,
            lambda a: str(lti.list_directory(str(a.get("path") or "."), workspace_root=root)),
        ),
        (
            "fs_read",
            "read_file",
            "Read a UTF-8 file under the admitted workspace root.",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            False,
            lambda a: str(lti.read_file(str(a["path"]), workspace_root=root)),
        ),
        (
            "fs_glob",
            "glob_files",
            "Find files matching a glob pattern under the admitted workspace root.",
            {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
            False,
            lambda a: str(lti.glob_files(str(a["pattern"]), workspace_root=root)),
        ),
        (
            "fs_grep",
            "grep_files",
            "Search text across files under the admitted workspace root.",
            {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
            False,
            lambda a: str(lti.grep_files(str(a["pattern"]), workspace_root=root)),
        ),
        (
            "fs_write",
            "write_file",
            "Write a UTF-8 file under the admitted workspace root.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            True,
            lambda a: str(
                lti.write_file(str(a["path"]), str(a["content"]), workspace_root=root)
            ),
        ),
    )

    for name, impl_attr, desc, params, is_mutating, fn in specs:
        if is_mutating and read_only:
            continue
        if not hasattr(lti, impl_attr):
            continue
        schemas.append(
            {
                "type": "function",
                "function": {"name": name, "description": desc, "parameters": params},
            }
        )
        executors[name] = fn
        if is_mutating:
            mutating.add(name)
    return schemas, executors, mutating


def _resolve_headless_api_key(provider: str) -> str | None:
    try:
        from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
        from tldw_chatbook.config import get_runtime_config_snapshot

        cfg = get_runtime_config_snapshot().values
        readiness = get_provider_readiness(provider, cfg)
        if readiness.ready and readiness.api_key:
            return readiness.api_key
    except Exception:
        pass
    return None


def default_headless_turn_runner(
    request: HeadlessTurnRequest,
    approval_policy: HeadlessApprovalPolicy,
    emit: Callable[[HeadlessEvent], None],
    cancel_event: threading.Event,
    drain_steering: Callable[[], list[str]],
) -> HeadlessTurnOutcome:
    """Execute one viewless multi-turn agentic loop without importing Textual."""
    provider = request.provider or "openai"
    emit(
        HeadlessEvent(
            kind="run_start",
            run_id=request.run_id,
            data={
                "provider": provider,
                "model": request.model or "",
                "cwd": str(request.cwd) if request.cwd else None,
            },
        )
    )
    if cancel_event.is_set():
        outcome = HeadlessTurnOutcome(
            run_id=request.run_id, status="cancelled", error="Cancelled before start"
        )
        emit(
            HeadlessEvent(
                kind="terminal",
                run_id=request.run_id,
                data={"status": outcome.status, "exit_code": outcome.exit_code},
            )
        )
        return outcome

    from tldw_chatbook.Chat.Chat_Functions import chat_api_call

    messages: list[dict[str, Any]] = [
        dict(entry) for entry in request.history if isinstance(entry, Mapping)
    ]
    messages.append({"role": "user", "content": request.prompt})

    tool_schemas, tool_executors, mutating_tools = (
        _build_headless_local_tools(request.cwd, read_only=request.read_only)
        if request.enable_tools
        else ([], {}, set())
    )
    resolved_key = _resolve_headless_api_key(provider)
    max_rounds = max(1, int(request.max_turns))
    last_text = ""
    total_usage: dict[str, Any] = {}
    outcome: HeadlessTurnOutcome | None = None

    try:
        for _turn_idx in range(max_rounds):
            if cancel_event.is_set():
                outcome = HeadlessTurnOutcome(
                    run_id=request.run_id,
                    status="cancelled",
                    final_text=last_text,
                    error="Cancelled",
                    usage=total_usage,
                )
                break
            for steer_msg in drain_steering():
                if steer_msg:
                    messages.append({"role": "user", "content": steer_msg})

            call_kwargs: dict[str, Any] = {
                "api_endpoint": provider,
                "messages_payload": messages,
                "model": request.model,
                "streaming": False,
            }
            if resolved_key:
                call_kwargs["api_key"] = resolved_key
            if tool_schemas:
                call_kwargs["tools"] = tool_schemas
            if request.max_tokens is not None:
                call_kwargs["max_tokens"] = int(request.max_tokens)

            raw_reply = chat_api_call(**call_kwargs)
            text, reasoning, tool_calls, usage = _extract_reply_fields(raw_reply)
            if reasoning:
                emit(
                    HeadlessEvent(
                        kind="thinking_delta",
                        run_id=request.run_id,
                        data={"delta": reasoning},
                    )
                )
            if text:
                last_text = text
                emit(
                    HeadlessEvent(
                        kind="text_delta",
                        run_id=request.run_id,
                        data={"delta": text},
                    )
                )
            if usage:
                for k, v in usage.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        prev = total_usage.get(k, 0)
                        total_usage[k] = (prev + v) if isinstance(prev, (int, float)) and not isinstance(prev, bool) else v
                    else:
                        total_usage[k] = v
                emit(
                    HeadlessEvent(
                        kind="usage", run_id=request.run_id, data={"usage": dict(total_usage)}
                    )
                )

            if not tool_calls:
                outcome = HeadlessTurnOutcome(
                    run_id=request.run_id,
                    status="done",
                    final_text=last_text,
                    usage=total_usage,
                )
                break

            messages.append(
                {"role": "assistant", "content": text, "tool_calls": tool_calls}
            )
            denied_any = False
            for idx, call in enumerate(tool_calls):
                call_id = str(call.get("id") or f"call_{idx}")
                fn_obj = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                tool_name = str(fn_obj.get("name") or "")
                raw_args = fn_obj.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, Mapping):
                    parsed_args = dict(raw_args)
                else:
                    parsed_args = {}
                if not isinstance(parsed_args, Mapping):
                    parsed_args = {}

                emit(
                    HeadlessEvent(
                        kind="tool_call",
                        run_id=request.run_id,
                        data={"call_id": call_id, "name": tool_name, "arguments": dict(parsed_args)},
                    )
                )
                effective_state: Literal["allow", "ask", "deny"] = (
                    "ask" if tool_name in mutating_tools else "allow"
                )
                decision = approval_policy.evaluate(
                    tool_name, effective_state, parsed_args
                )
                tool_ok = True
                if not decision.allowed:
                    denied_any = True
                    tool_ok = False
                    result_text = json.dumps(
                        {"ok": False, "denied": True, "reason": decision.reason}
                    )
                elif tool_name not in tool_executors:
                    tool_ok = False
                    result_text = json.dumps(
                        {"ok": False, "error": f"Unknown tool: {tool_name}"}
                    )
                else:
                    try:
                        result_text = tool_executors[tool_name](parsed_args)
                    except Exception as exc:
                        tool_ok = False
                        result_text = json.dumps({"ok": False, "error": str(exc)})
                emit(
                    HeadlessEvent(
                        kind="tool_result",
                        run_id=request.run_id,
                        data={
                            "call_id": call_id,
                            "name": tool_name,
                            "ok": tool_ok,
                            "result": result_text,
                        },
                    )
                )
                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": result_text}
                )
            if denied_any and approval_policy.mode == "fail-closed":
                outcome = HeadlessTurnOutcome(
                    run_id=request.run_id,
                    status="denied",
                    final_text=last_text,
                    error="Tool call denied by fail-closed non-interactive approval policy.",
                    usage=total_usage,
                )
                break
        if outcome is None:
            outcome = HeadlessTurnOutcome(
                run_id=request.run_id,
                status="stuck",
                final_text=last_text,
                error=f"Reached max_turns ({max_rounds}) without final response.",
                usage=total_usage,
            )
    except Exception as exc:
        outcome = HeadlessTurnOutcome(
            run_id=request.run_id, status="error", error=str(exc), usage=total_usage
        )

    emit(
        HeadlessEvent(
            kind="terminal",
            run_id=request.run_id,
            data={
                "status": outcome.status,
                "exit_code": outcome.exit_code,
                "error": outcome.error,
            },
        )
    )
    return outcome


def run_headless_turn(
    request: HeadlessTurnRequest,
    *,
    mode: Literal["print", "json"] = "print",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    turn_runner: HeadlessTurnRunner = default_headless_turn_runner,
    sandbox_verified: bool = False,
) -> HeadlessTurnOutcome:
    """Execute one print or NDJSON turn and write deterministic output."""
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    policy = HeadlessApprovalPolicy(
        mode=request.approval_mode, sandbox_verified=sandbox_verified
    )
    cancel_event = threading.Event()

    def emit(event: HeadlessEvent) -> None:
        if mode == "json":
            out_stream.write(event.to_ndjson_line() + "\n")
            out_stream.flush()

    outcome = turn_runner(request, policy, emit, cancel_event, lambda: [])
    if mode == "print":
        if outcome.final_text:
            text = outcome.final_text
            if not text.endswith("\n"):
                text += "\n"
            out_stream.write(text)
            out_stream.flush()
        if outcome.error and outcome.status != "done":
            err_stream.write(f"error ({outcome.status}): {outcome.error}\n")
            err_stream.flush()
    return outcome


class HeadlessRpcServer:
    """Bidirectional JSON-RPC 2.0 stdio server for IDE/Antigravity embedding (ADR-428)."""

    def __init__(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        cwd: Path | None = None,
        provider: str | None = None,
        model: str | None = None,
        approval_mode: ApprovalMode = "fail-closed",
        sandbox_verified: bool = False,
        turn_runner: HeadlessTurnRunner = default_headless_turn_runner,
    ) -> None:
        self._stdin = sys.stdin if stdin is None else stdin
        self._stdout = sys.stdout if stdout is None else stdout
        self._cwd = cwd
        self._provider = provider
        self._model = model
        self._approval_mode: ApprovalMode = approval_mode
        self._sandbox_verified = sandbox_verified
        self._turn_runner = turn_runner
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._active_thread: threading.Thread | None = None
        self._steering_queue: list[str] = []
        self._pending_approvals: dict[str, tuple[threading.Event, list[bool]]] = {}

    def _send(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False)
        with self._write_lock:
            self._stdout.write(line + "\n")
            self._stdout.flush()

    def _send_result(self, req_id: Any, result: Mapping[str, Any]) -> None:
        if req_id is None:
            return
        self._send({"jsonrpc": "2.0", "id": req_id, "result": dict(result)})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": code, "message": message},
            }
        )

    def _send_notification(self, method: str, params: Mapping[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": dict(params)})

    def _rpc_approve(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        approval_id = uuid4().hex[:12]
        gate = threading.Event()
        holder: list[bool] = [False]
        with self._state_lock:
            self._pending_approvals[approval_id] = (gate, holder)
        self._send_notification(
            "approval.request",
            {"approval_id": approval_id, "tool_name": tool_name, "arguments": dict(args)},
        )
        deadline = 30.0
        elapsed = 0.0
        while elapsed < deadline:
            if cancel_event is not None and cancel_event.is_set():
                break
            if gate.wait(timeout=0.05):
                break
            elapsed += 0.05
        with self._state_lock:
            self._pending_approvals.pop(approval_id, None)
        return bool(holder[0])

    def _drain_steering(self) -> list[str]:
        with self._state_lock:
            items = list(self._steering_queue)
            self._steering_queue.clear()
            return items

    def _run_turn_async(
        self, req_id: Any, request: HeadlessTurnRequest, cancel_event: threading.Event
    ) -> None:
        policy = HeadlessApprovalPolicy(
            mode=request.approval_mode,
            sandbox_verified=self._sandbox_verified,
            rpc_approver=lambda name, a: self._rpc_approve(
                name, a, cancel_event=cancel_event
            ),
        )

        def emit(event: HeadlessEvent) -> None:
            self._send_notification("turn.event", event.to_dict())

        outcome = self._turn_runner(
            request, policy, emit, cancel_event, self._drain_steering
        )
        self._send_result(
            req_id,
            {
                "run_id": outcome.run_id,
                "status": outcome.status,
                "final_text": outcome.final_text,
                "error": outcome.error,
                "exit_code": outcome.exit_code,
                "usage": outcome.usage,
            },
        )

    def serve_forever(self) -> int:
        """Process JSON-RPC 2.0 requests line-by-line until EOF or ``shutdown``."""
        for raw_line in self._stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._send_error(None, -32700, "Parse error")
                continue
            if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
                self._send_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
                continue
            is_notification = "id" not in msg
            req_id = None if is_notification else msg.get("id")
            method = msg["method"]
            raw_params = msg.get("params")
            if raw_params is not None and not isinstance(raw_params, Mapping):
                if not is_notification:
                    self._send_error(req_id, -32602, "params must be an object")
                continue
            params = raw_params if isinstance(raw_params, Mapping) else {}

            if method == "initialize":
                self._send_result(
                    req_id,
                    {
                        "protocol_version": "1.0",
                        "approval_mode": self._approval_mode,
                        "cwd": str(self._cwd) if self._cwd else None,
                        "capabilities": {
                            "streaming_events": True,
                            "interactive_approvals": True,
                            "steering": True,
                            "cancellation": True,
                        },
                    },
                )
            elif method == "turn.submit":
                prompt = str(params.get("prompt") or "").strip()
                if not prompt:
                    if not is_notification:
                        self._send_error(req_id, -32602, "prompt is required")
                    continue
                with self._state_lock:
                    busy = (
                        self._active_thread is not None
                        and self._active_thread.is_alive()
                    )
                if busy:
                    if not is_notification:
                        self._send_error(
                            req_id, -32000, "A turn is already in progress; cancel or wait first"
                        )
                    continue
                resolved_cwd = self._cwd
                if params.get("cwd") is not None:
                    if self._cwd is None:
                        if not is_notification:
                            self._send_error(
                                req_id,
                                -32602,
                                "Server started without an admitted --cwd root; per-turn cwd is not allowed",
                            )
                        continue
                    candidate_cwd = Path(str(params["cwd"])).expanduser().resolve()
                    base_cwd = self._cwd.resolve()
                    if not (
                        candidate_cwd == base_cwd
                        or candidate_cwd.is_relative_to(base_cwd)
                    ):
                        if not is_notification:
                            self._send_error(
                                req_id,
                                -32602,
                                f"Requested cwd {candidate_cwd} is outside admitted root {base_cwd}",
                            )
                        continue
                    if not candidate_cwd.is_dir():
                        if not is_notification:
                            self._send_error(
                                req_id, -32602, f"cwd is not an existing directory: {candidate_cwd}"
                            )
                        continue
                    resolved_cwd = candidate_cwd
                cancel_event = threading.Event()
                request = HeadlessTurnRequest(
                    prompt=prompt,
                    provider=str(params.get("provider") or self._provider or "") or None,
                    model=str(params.get("model") or self._model or "") or None,
                    cwd=resolved_cwd,
                    approval_mode=self._approval_mode,
                )
                worker = threading.Thread(
                    target=self._run_turn_async,
                    args=(req_id, request, cancel_event),
                    daemon=True,
                )
                with self._state_lock:
                    self._active_cancel = cancel_event
                    self._active_thread = worker
                worker.start()
            elif method == "approval.respond":
                approval_id = str(params.get("approval_id") or "")
                approved = bool(params.get("approved", False))
                with self._state_lock:
                    entry = self._pending_approvals.get(approval_id)
                if entry is None:
                    if not is_notification:
                        self._send_error(req_id, -32602, f"Unknown approval_id: {approval_id}")
                    continue
                gate, holder = entry
                holder[0] = approved
                gate.set()
                if not is_notification:
                    self._send_result(req_id, {"accepted": True})
            elif method == "turn.steer":
                text = str(params.get("message") or "").strip()
                if text:
                    with self._state_lock:
                        self._steering_queue.append(text)
                if not is_notification:
                    self._send_result(req_id, {"queued": bool(text)})
            elif method == "turn.cancel":
                with self._state_lock:
                    cancel = self._active_cancel
                if cancel is not None:
                    cancel.set()
                if not is_notification:
                    self._send_result(req_id, {"cancelled": cancel is not None})
            elif method == "shutdown":
                with self._state_lock:
                    cancel = self._active_cancel
                    worker = self._active_thread
                if cancel is not None:
                    cancel.set()
                if worker is not None:
                    worker.join(timeout=2.0)
                if not is_notification:
                    self._send_result(req_id, {"ok": True})
                return EXIT_OK
            else:
                if not is_notification:
                    self._send_error(req_id, -32601, f"Method not found: {method}")

        with self._state_lock:
            worker = self._active_thread
        if worker is not None:
            worker.join(timeout=5.0)
        return EXIT_OK


def run_headless_cli(
    argv: list[str],
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    turn_runner: HeadlessTurnRunner = default_headless_turn_runner,
    consent_store_path: Path | None = None,
    grant_cwd_consent: bool = False,
) -> int:
    """Parse headless CLI flags and dispatch to print, json, or rpc mode (no Textual import)."""
    args = build_launch_parser().parse_args(argv)
    mode = args.mode or ("print" if args.print_prompt is not None else "tui")
    cwd: Path | None = None
    if args.cwd:
        try:
            binding = resolve_cwd_binding(
                args.cwd,
                workspace_name=args.workspace,
                consent_store_path=consent_store_path,
                grant_consent=grant_cwd_consent,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr if stderr is None else stderr)
            return EXIT_ERROR
        if consent_store_path is not None and not binding.consent_verified:
            print(
                f"error: repository root {binding.root} has not been consented for headless access",
                file=sys.stderr if stderr is None else stderr,
            )
            return EXIT_DENIED
        cwd = binding.root

    if mode == "rpc":
        server = HeadlessRpcServer(
            stdin=stdin,
            stdout=stdout,
            cwd=cwd,
            provider=args.provider,
            model=args.model,
            approval_mode=args.approval_mode,
            turn_runner=turn_runner,
        )
        return server.serve_forever()

    prompt = args.print_prompt
    if prompt is None:
        in_stream = sys.stdin if stdin is None else stdin
        prompt = in_stream.read().strip()
    if not prompt:
        err_stream = sys.stderr if stderr is None else stderr
        err_stream.write("error: headless print/json mode requires -p/--print PROMPT or stdin input\n")
        return EXIT_ERROR

    request = HeadlessTurnRequest(
        prompt=prompt,
        provider=args.provider,
        model=args.model,
        cwd=cwd,
        workspace=args.workspace,
        approval_mode=args.approval_mode,
    )
    outcome = run_headless_turn(
        request,
        mode="json" if mode == "json" else "print",
        stdout=stdout,
        stderr=stderr,
        turn_runner=turn_runner,
    )
    return outcome.exit_code


__all__ = [
    "ApprovalMode",
    "CwdWorkspaceBinding",
    "EXIT_DENIED",
    "EXIT_ERROR",
    "EXIT_OK",
    "EXIT_STUCK",
    "HeadlessApprovalDecision",
    "HeadlessApprovalPolicy",
    "HeadlessEvent",
    "HeadlessMode",
    "HeadlessRpcServer",
    "HeadlessTurnOutcome",
    "HeadlessTurnRequest",
    "default_headless_turn_runner",
    "resolve_cwd_binding",
    "run_headless_cli",
    "run_headless_turn",
]
