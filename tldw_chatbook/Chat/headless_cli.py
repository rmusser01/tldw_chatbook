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


def default_headless_turn_runner(
    request: HeadlessTurnRequest,
    approval_policy: HeadlessApprovalPolicy,
    emit: Callable[[HeadlessEvent], None],
    cancel_event: threading.Event,
    drain_steering: Callable[[], list[str]],
) -> HeadlessTurnOutcome:
    """Execute one viewless turn via ``Chat_Functions.chat_api_call`` (no Textual import)."""
    del approval_policy, drain_steering
    emit(
        HeadlessEvent(
            kind="run_start",
            run_id=request.run_id,
            data={
                "provider": request.provider or "",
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

    try:
        raw_reply = chat_api_call(
            api_endpoint=request.provider or "openai",
            messages_payload=[{"role": "user", "content": request.prompt}],
            model=request.model,
            streaming=False,
        )
        text = raw_reply if isinstance(raw_reply, str) else str(raw_reply or "")
        if text:
            emit(
                HeadlessEvent(
                    kind="text_delta", run_id=request.run_id, data={"delta": text}
                )
            )
        outcome = HeadlessTurnOutcome(
            run_id=request.run_id, status="done", final_text=text
        )
    except Exception as exc:
        outcome = HeadlessTurnOutcome(
            run_id=request.run_id, status="error", error=str(exc)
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

    def _rpc_approve(self, tool_name: str, args: Mapping[str, Any]) -> bool:
        approval_id = uuid4().hex[:12]
        gate = threading.Event()
        holder: list[bool] = [False]
        with self._state_lock:
            self._pending_approvals[approval_id] = (gate, holder)
        self._send_notification(
            "approval.request",
            {"approval_id": approval_id, "tool_name": tool_name, "arguments": dict(args)},
        )
        gate.wait(timeout=30.0)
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
            rpc_approver=self._rpc_approve,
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
            req_id = msg.get("id")
            method = msg["method"]
            params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}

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
                    self._send_error(req_id, -32602, "prompt is required")
                    continue
                cancel_event = threading.Event()
                request = HeadlessTurnRequest(
                    prompt=prompt,
                    provider=str(params.get("provider") or self._provider or "") or None,
                    model=str(params.get("model") or self._model or "") or None,
                    cwd=Path(params["cwd"]) if params.get("cwd") else self._cwd,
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
                    self._send_error(req_id, -32602, f"Unknown approval_id: {approval_id}")
                    continue
                gate, holder = entry
                holder[0] = approved
                gate.set()
                self._send_result(req_id, {"accepted": True})
            elif method == "turn.steer":
                text = str(params.get("message") or "").strip()
                if text:
                    with self._state_lock:
                        self._steering_queue.append(text)
                self._send_result(req_id, {"queued": bool(text)})
            elif method == "turn.cancel":
                with self._state_lock:
                    cancel = self._active_cancel
                if cancel is not None:
                    cancel.set()
                self._send_result(req_id, {"cancelled": cancel is not None})
            elif method == "shutdown":
                with self._state_lock:
                    cancel = self._active_cancel
                    worker = self._active_thread
                if cancel is not None:
                    cancel.set()
                if worker is not None:
                    worker.join(timeout=2.0)
                self._send_result(req_id, {"ok": True})
                return EXIT_OK
            else:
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
) -> int:
    """Parse headless CLI flags and dispatch to print, json, or rpc mode (no Textual import)."""
    args = build_launch_parser().parse_args(argv)
    mode = args.mode or ("print" if args.print_prompt is not None else "tui")
    cwd = Path(args.cwd) if args.cwd else None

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
