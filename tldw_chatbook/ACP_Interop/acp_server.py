"""Real Agent Client Protocol (ACP) JSON-RPC 2.0 stdio server over viewless headless runtime (TASK-48312, ADR-428)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import threading
from typing import Any, TextIO
from uuid import uuid4

from tldw_chatbook.Chat.headless_cli import (
    ApprovalMode,
    HeadlessApprovalPolicy,
    HeadlessEvent,
    HeadlessTurnOutcome,
    HeadlessTurnRequest,
    HeadlessTurnRunner,
    default_headless_turn_runner,
)

ACP_PROTOCOL_VERSION = "2025-05-01"


@dataclass
class AcpSession:
    """In-memory state for one ACP multi-turn session."""

    session_id: str
    cwd: Path | None = None
    provider: str = "tldw_server"
    model: str | None = None
    approval_mode: ApprovalMode = "fail-closed"
    history: list[dict[str, str]] = field(default_factory=list)


class AcpJsonRpcServer:
    """Real ACP JSON-RPC 2.0 stdio server supporting sessions, streaming, model switching, permissions, and cancel."""

    def __init__(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        default_provider: str = "tldw_server",
        default_model: str | None = None,
        turn_runner: HeadlessTurnRunner = default_headless_turn_runner,
        admitted_roots: tuple[Path, ...] = (),
        sandbox_verified: bool = False,
    ) -> None:
        self._stdin = sys.stdin if stdin is None else stdin
        self._stdout = sys.stdout if stdout is None else stdout
        self._default_provider = default_provider
        self._default_model = default_model
        self._turn_runner = turn_runner
        self._admitted_roots = tuple(Path(r).expanduser().resolve() for r in admitted_roots)
        self._sandbox_verified = bool(sandbox_verified)
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sessions: dict[str, AcpSession] = {}
        self._active_cancels: dict[str, threading.Event] = {}
        self._active_threads: list[threading.Thread] = []
        self._pending_permissions: dict[str, tuple[threading.Event, list[bool]]] = {}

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

    def _request_permission(
        self,
        session_id: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        perm_id = f"perm-{uuid4().hex[:10]}"
        gate = threading.Event()
        holder: list[bool] = [False]
        with self._state_lock:
            self._pending_permissions[perm_id] = (gate, holder)
        self._send_notification(
            "session/request_permission",
            {
                "sessionId": session_id,
                "permissionId": perm_id,
                "toolName": tool_name,
                "arguments": dict(args),
            },
        )
        elapsed = 0.0
        while elapsed < 30.0:
            if cancel_event is not None and cancel_event.is_set():
                break
            if gate.wait(timeout=0.05):
                break
            elapsed += 0.05
        with self._state_lock:
            self._pending_permissions.pop(perm_id, None)
        return bool(holder[0])

    def _run_prompt(
        self,
        req_id: Any,
        session: AcpSession,
        prompt: str,
        cancel_event: threading.Event,
        *,
        is_notification: bool = False,
    ) -> None:
        with self._state_lock:
            prior_history = tuple(dict(m) for m in session.history)
            provider = session.provider
            model = session.model
            cwd = session.cwd
            approval_mode = session.approval_mode
        policy = HeadlessApprovalPolicy(
            mode=approval_mode,
            sandbox_verified=self._sandbox_verified,
            rpc_approver=lambda tool_name, args: self._request_permission(
                session.session_id, tool_name, args, cancel_event=cancel_event
            ),
        )
        request = HeadlessTurnRequest(
            prompt=prompt,
            provider=provider,
            model=model,
            cwd=cwd,
            approval_mode=approval_mode,
            history=prior_history,
        )

        def emit(event: HeadlessEvent) -> None:
            update_type = {
                "text_delta": "agent_message_chunk",
                "thinking_delta": "agent_thought_chunk",
                "tool_call": "tool_call",
                "tool_result": "tool_call_update",
                "usage": "usage",
            }.get(event.kind, event.kind)
            self._send_notification(
                "session/update",
                {
                    **event.data,
                    "sessionId": session.session_id,
                    "updateType": update_type,
                    "runId": event.run_id,
                },
            )

        try:
            outcome: HeadlessTurnOutcome = self._turn_runner(
                request, policy, emit, cancel_event, lambda: []
            )
            if outcome.status == "done" and not cancel_event.is_set():
                with self._state_lock:
                    session.history.append({"role": "user", "content": prompt})
                    if outcome.final_text:
                        session.history.append(
                            {"role": "assistant", "content": outcome.final_text}
                        )
            stop_reason = (
                "cancelled"
                if cancel_event.is_set() or outcome.status == "cancelled"
                else ("end_turn" if outcome.status == "done" else outcome.status)
            )
            if not is_notification:
                self._send_result(
                    req_id,
                    {
                        "sessionId": session.session_id,
                        "runId": outcome.run_id,
                        "stopReason": stop_reason,
                        "answer": outcome.final_text,
                        "error": outcome.error,
                        "usage": outcome.usage,
                    },
                )
        finally:
            with self._state_lock:
                if self._active_cancels.get(session.session_id) is cancel_event:
                    self._active_cancels.pop(session.session_id, None)

    def serve_forever(self) -> int:
        """Read ACP JSON-RPC 2.0 messages line-by-line until EOF or ``shutdown``."""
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
                self._send_error(
                    msg.get("id") if isinstance(msg, dict) else None,
                    -32600,
                    "Invalid Request",
                )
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
                if not is_notification:
                    self._send_result(
                        req_id,
                        {
                            "protocolVersion": ACP_PROTOCOL_VERSION,
                            "agentInfo": {"name": "tldw_chatbook", "title": "Chatbook ACP"},
                            "agentCapabilities": {
                                "loadSession": True,
                                "modelSelection": True,
                                "permissionElicitation": True,
                                "cancellation": True,
                            },
                        },
                    )
            elif method == "session/new":
                cwd_val = params.get("cwd")
                cwd_path: Path | None = None
                if cwd_val is not None:
                    if not isinstance(cwd_val, str) or not cwd_val.strip():
                        if not is_notification:
                            self._send_error(
                                req_id, -32602, "cwd must be a non-empty string"
                            )
                        continue
                    resolved = Path(cwd_val).expanduser().resolve()
                    if not resolved.is_dir():
                        if not is_notification:
                            self._send_error(req_id, -32602, f"Invalid cwd: {cwd_val}")
                        continue
                    if self._admitted_roots and not any(
                        resolved == r or resolved.is_relative_to(r)
                        for r in self._admitted_roots
                    ):
                        if not is_notification:
                            self._send_error(
                                req_id, -32602, f"cwd {resolved} is outside admitted roots"
                            )
                        continue
                    cwd_path = resolved
                requested_mode = str(params.get("approvalMode") or "fail-closed")
                if requested_mode == "sandbox-auto" and not self._sandbox_verified:
                    if not is_notification:
                        self._send_error(
                            req_id,
                            -32602,
                            "approvalMode 'sandbox-auto' requires a verified active sandbox",
                        )
                    continue
                sid = f"acp-{uuid4().hex[:12]}"
                session = AcpSession(
                    session_id=sid,
                    cwd=cwd_path,
                    provider=str(params.get("provider") or self._default_provider),
                    model=str(params.get("model") or self._default_model or "") or None,
                    approval_mode="sandbox-auto"
                    if requested_mode == "sandbox-auto"
                    else "fail-closed",
                )
                with self._state_lock:
                    self._sessions[sid] = session
                if not is_notification:
                    self._send_result(
                        req_id,
                        {
                            "sessionId": sid,
                            "provider": session.provider,
                            "model": session.model,
                            "cwd": str(session.cwd) if session.cwd else None,
                        },
                    )
            elif method == "session/load":
                sid = str(params.get("sessionId") or "")
                with self._state_lock:
                    existing = self._sessions.get(sid)
                if existing is None:
                    if not is_notification:
                        self._send_error(req_id, -32602, f"Unknown sessionId: {sid}")
                    continue
                if not is_notification:
                    self._send_result(
                        req_id,
                        {
                            "sessionId": existing.session_id,
                            "provider": existing.provider,
                            "model": existing.model,
                            "turnCount": len(existing.history) // 2,
                        },
                    )
            elif method == "session/set_model":
                sid = str(params.get("sessionId") or "")
                with self._state_lock:
                    existing = self._sessions.get(sid)
                    if existing is not None:
                        if params.get("provider"):
                            existing.provider = str(params["provider"]).strip()
                        if "model" in params:
                            existing.model = str(params["model"]).strip() or None
                        updated_provider = existing.provider
                        updated_model = existing.model
                if existing is None:
                    if not is_notification:
                        self._send_error(req_id, -32602, f"Unknown sessionId: {sid}")
                    continue
                if not is_notification:
                    self._send_result(
                        req_id,
                        {
                            "sessionId": existing.session_id,
                            "provider": updated_provider,
                            "model": updated_model,
                        },
                    )
            elif method == "session/prompt":
                sid = str(params.get("sessionId") or "")
                prompt = str(params.get("prompt") or "").strip()
                with self._state_lock:
                    self._active_threads = [
                        t for t in self._active_threads if t.is_alive()
                    ]
                    existing = self._sessions.get(sid)
                    already_active = sid in self._active_cancels
                if existing is None:
                    if not is_notification:
                        self._send_error(req_id, -32602, f"Unknown sessionId: {sid}")
                    continue
                if not prompt:
                    if not is_notification:
                        self._send_error(req_id, -32602, "prompt must be non-empty")
                    continue
                if already_active:
                    if not is_notification:
                        self._send_error(
                            req_id,
                            -32000,
                            f"Session {sid} already has an active prompt; cancel or wait first",
                        )
                    continue
                cancel_event = threading.Event()
                worker = threading.Thread(
                    target=self._run_prompt,
                    args=(req_id, existing, prompt, cancel_event),
                    kwargs={"is_notification": is_notification},
                    daemon=True,
                )
                with self._state_lock:
                    self._active_cancels[sid] = cancel_event
                    self._active_threads.append(worker)
                worker.start()
            elif method == "session/permission_response":
                perm_id = str(params.get("permissionId") or "")
                approved = bool(params.get("approved", False))
                with self._state_lock:
                    entry = self._pending_permissions.get(perm_id)
                if entry is None:
                    if not is_notification:
                        self._send_error(req_id, -32602, f"Unknown permissionId: {perm_id}")
                    continue
                gate, holder = entry
                holder[0] = approved
                gate.set()
                if not is_notification:
                    self._send_result(req_id, {"accepted": True})
            elif method == "session/cancel":
                sid = str(params.get("sessionId") or "")
                with self._state_lock:
                    cancel = self._active_cancels.get(sid)
                if cancel is not None:
                    cancel.set()
                if not is_notification:
                    self._send_result(req_id, {"cancelled": cancel is not None})
            elif method == "shutdown":
                with self._state_lock:
                    for cancel in self._active_cancels.values():
                        cancel.set()
                    threads = list(self._active_threads)
                for thread in threads:
                    thread.join(timeout=2.0)
                if not is_notification:
                    self._send_result(req_id, {"ok": True})
                return 0
            else:
                if not is_notification:
                    self._send_error(req_id, -32601, f"Method not found: {method}")

        with self._state_lock:
            threads = list(self._active_threads)
        for thread in threads:
            thread.join(timeout=5.0)
        return 0


def main() -> int:
    """Entrypoint for ``python -m tldw_chatbook.ACP`` and ``tldw-cli acp serve``."""
    return AcpJsonRpcServer().serve_forever()


__all__ = [
    "ACP_PROTOCOL_VERSION",
    "AcpJsonRpcServer",
    "AcpSession",
    "main",
]
