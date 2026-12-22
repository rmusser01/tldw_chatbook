"""Opt-in bounded agentic delegation for MCP/server.py (TASK-48312, ADR-428)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import threading
from typing import Any, Literal
from uuid import uuid4

from tldw_chatbook.Chat.headless_cli import (
    HeadlessApprovalPolicy,
    HeadlessEvent,
    HeadlessTurnOutcome,
    HeadlessTurnRequest,
    HeadlessTurnRunner,
    default_headless_turn_runner,
)

DelegationMode = Literal["read_only", "sandboxed"]
DEFAULT_DELEGATION_TIMEOUT_S = 120.0
MAX_DELEGATION_TIMEOUT_S = 600.0


@dataclass(frozen=True, slots=True)
class DelegationPolicy:
    """Host-configured authority boundary for external MCP agent delegation."""

    enabled: bool = False
    admitted_roots: tuple[Path, ...] = ()
    max_timeout_s: float = MAX_DELEGATION_TIMEOUT_S
    max_turns: int = 8
    max_tokens: int = 32768
    sandbox_verified: bool = False


@dataclass(frozen=True, slots=True)
class DelegationRequest:
    """External MCP client request to delegate one bounded agent turn."""

    prompt: str
    provider: str = "tldw_server"
    model: str | None = None
    cwd: str | None = None
    mode: DelegationMode = "read_only"
    timeout_s: float = DEFAULT_DELEGATION_TIMEOUT_S


@dataclass(frozen=True, slots=True)
class DelegationResult:
    """Structured delegation result returned to the calling MCP client (e.g. Antigravity)."""

    run_id: str
    status: Literal["done", "error", "stuck", "denied", "cancelled", "timed_out"]
    answer: str
    provider: str
    model: str | None
    mode: DelegationMode
    tool_trace_summary: tuple[dict[str, Any], ...] = ()
    file_diff_summary: tuple[dict[str, Any], ...] = ()
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_mcp_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "answer": self.answer,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "tool_trace_summary": list(self.tool_trace_summary),
            "file_diff_summary": list(self.file_diff_summary),
            "usage": dict(self.usage),
            "error": self.error,
        }


def _validate_admitted_cwd(
    cwd: str | None, admitted_roots: tuple[Path, ...]
) -> Path:
    if not admitted_roots:
        raise PermissionError(
            "No admitted workspace roots are configured for delegate_agent_turn"
        )
    if cwd is None:
        default_root = Path(admitted_roots[0]).expanduser().resolve()
        if not default_root.is_dir():
            raise ValueError(
                f"Default admitted workspace root does not exist or is not a directory: {default_root}"
            )
        return default_root
    raw = str(cwd).strip()
    if not raw:
        raise ValueError("cwd must be non-empty when provided")
    candidate = Path(raw).expanduser().resolve()
    if not candidate.is_dir():
        raise ValueError(f"cwd does not exist or is not a directory: {candidate}")
    for root in admitted_roots:
        resolved_root = Path(root).expanduser().resolve()
        if candidate == resolved_root or candidate.is_relative_to(resolved_root):
            return candidate
    raise PermissionError(
        f"cwd {candidate} is outside admitted workspace roots"
    )


def delegation_policy_from_env(
    env: Mapping[str, str] | None = None,
    *,
    app_config: Mapping[str, Any] | None = None,
) -> DelegationPolicy:
    """Build a fail-closed ``DelegationPolicy`` from env vars and ``[mcp]`` config."""
    src = os.environ if env is None else env
    mcp_cfg: Mapping[str, Any] = {}
    if isinstance(app_config, Mapping):
        raw_mcp = app_config.get("mcp")
        if isinstance(raw_mcp, Mapping):
            mcp_cfg = raw_mcp
    elif env is None:
        try:
            from tldw_chatbook.config import get_runtime_config_snapshot

            raw_mcp = get_runtime_config_snapshot().values.get("mcp")
            if isinstance(raw_mcp, Mapping):
                mcp_cfg = raw_mcp
        except Exception:
            mcp_cfg = {}

    env_flag = str(src.get("TLDW_MCP_ALLOW_AGENT_DELEGATION") or "").strip().lower()
    if env_flag in ("1", "true", "yes"):
        enabled = True
    elif env_flag in ("0", "false", "no"):
        enabled = False
    else:
        enabled = bool(mcp_cfg.get("allow_agent_delegation", False))

    raw_roots = str(src.get("TLDW_MCP_ADMITTED_ROOTS") or "").strip()
    if raw_roots:
        roots = tuple(
            Path(p.strip()).expanduser().resolve()
            for p in raw_roots.split(os.pathsep)
            if p.strip()
        )
    else:
        cfg_roots = mcp_cfg.get("admitted_roots") or ()
        roots = tuple(
            Path(str(p).strip()).expanduser().resolve()
            for p in (cfg_roots if isinstance(cfg_roots, (list, tuple)) else ())
            if str(p).strip()
        )
    raw_max_timeout = mcp_cfg.get("delegation_max_timeout_s", mcp_cfg.get("max_timeout_s"))
    max_timeout_s = DEFAULT_DELEGATION_TIMEOUT_S
    if isinstance(raw_max_timeout, (int, float)) and not isinstance(raw_max_timeout, bool) and math.isfinite(raw_max_timeout) and raw_max_timeout > 0:
        max_timeout_s = min(float(raw_max_timeout), MAX_DELEGATION_TIMEOUT_S)
    raw_max_turns = mcp_cfg.get("delegation_max_turns", mcp_cfg.get("max_turns"))
    max_turns = 8
    if isinstance(raw_max_turns, int) and not isinstance(raw_max_turns, bool) and raw_max_turns > 0:
        max_turns = min(raw_max_turns, 64)
    raw_max_tokens = mcp_cfg.get("delegation_max_tokens", mcp_cfg.get("max_tokens"))
    max_tokens: int | None = None
    if isinstance(raw_max_tokens, int) and not isinstance(raw_max_tokens, bool) and raw_max_tokens > 0:
        max_tokens = raw_max_tokens
    return DelegationPolicy(
        enabled=enabled,
        admitted_roots=roots,
        max_timeout_s=max_timeout_s,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )


def execute_delegated_agent_turn(
    request: DelegationRequest,
    policy: DelegationPolicy,
    *,
    turn_runner: HeadlessTurnRunner = default_headless_turn_runner,
) -> DelegationResult:
    """Validate authority, run one bounded viewless turn, and return structured evidence."""
    run_id = f"mcp-del-{uuid4().hex[:12]}"
    if not policy.enabled:
        return DelegationResult(
            run_id=run_id,
            status="denied",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error=(
                "delegate_agent_turn is disabled by default; opt in via "
                "[mcp] allow_agent_delegation = true or TLDW_MCP_ALLOW_AGENT_DELEGATION=1"
            ),
        )
    if not isinstance(request.prompt, str) or not request.prompt.strip():
        return DelegationResult(
            run_id=run_id,
            status="error",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error="prompt must be a non-empty string",
        )
    if request.mode not in ("read_only", "sandboxed"):
        return DelegationResult(
            run_id=run_id,
            status="error",
            answer="",
            provider=request.provider,
            model=request.model,
            mode="read_only",
            error=f"unsupported delegation mode: {request.mode!r}",
        )
    if request.mode == "sandboxed" and not policy.sandbox_verified:
        return DelegationResult(
            run_id=run_id,
            status="denied",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error="sandboxed delegation requires a verified active sandbox preflight",
        )
    try:
        resolved_cwd = _validate_admitted_cwd(request.cwd, policy.admitted_roots)
    except (ValueError, PermissionError) as exc:
        return DelegationResult(
            run_id=run_id,
            status="denied",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error=str(exc),
        )

    raw_timeout = request.timeout_s
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or not math.isfinite(raw_timeout)
        or raw_timeout <= 0
    ):
        return DelegationResult(
            run_id=run_id,
            status="error",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error="timeout_s must be a finite positive number",
        )
    effective_timeout = max(
        0.1, min(float(raw_timeout), float(policy.max_timeout_s))
    )
    approval_mode = "sandbox-auto" if request.mode == "sandboxed" else "fail-closed"
    approval_policy = HeadlessApprovalPolicy(
        mode=approval_mode,
        sandbox_verified=policy.sandbox_verified,
    )
    turn_req = HeadlessTurnRequest(
        prompt=request.prompt.strip(),
        provider=request.provider,
        model=request.model,
        cwd=resolved_cwd,
        approval_mode=approval_mode,
        run_id=run_id,
        max_turns=policy.max_turns,
        max_tokens=policy.max_tokens,
        read_only=(request.mode == "read_only"),
    )

    tool_trace: list[dict[str, Any]] = []
    file_diffs: list[dict[str, Any]] = []
    usage_accum: dict[str, Any] = {}
    cancel_event = threading.Event()
    outcome_box: list[HeadlessTurnOutcome] = []
    error_box: list[BaseException] = []

    def emit(event: HeadlessEvent) -> None:
        if event.kind == "tool_call":
            tool_trace.append(
                {
                    "tool": event.data.get("tool") or event.data.get("name"),
                    "status": "called",
                }
            )
        elif event.kind == "tool_result":
            tool_trace.append(
                {
                    "tool": event.data.get("tool") or event.data.get("name"),
                    "ok": bool(event.data.get("ok", True)),
                }
            )
            diff_entry = event.data.get("file_diff")
            if isinstance(diff_entry, Mapping):
                file_diffs.append(dict(diff_entry))
        elif event.kind == "usage":
            raw_usage = event.data.get("usage")
            if isinstance(raw_usage, Mapping):
                usage_accum.update(raw_usage)
            else:
                usage_accum.update(event.data)

    def _run() -> None:
        try:
            outcome_box.append(
                turn_runner(turn_req, approval_policy, emit, cancel_event, lambda: [])
            )
        except BaseException as exc:
            error_box.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=effective_timeout)
    if worker.is_alive():
        cancel_event.set()
        worker.join(timeout=1.0)
        return DelegationResult(
            run_id=run_id,
            status="timed_out",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            tool_trace_summary=tuple(tool_trace),
            file_diff_summary=tuple(file_diffs),
            usage=usage_accum,
            error=f"delegated agent turn exceeded timeout ({effective_timeout:.1f}s)",
        )
    if error_box:
        return DelegationResult(
            run_id=run_id,
            status="error",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            tool_trace_summary=tuple(tool_trace),
            file_diff_summary=tuple(file_diffs),
            usage=usage_accum,
            error=str(error_box[0]),
        )
    if not outcome_box:
        return DelegationResult(
            run_id=run_id,
            status="error",
            answer="",
            provider=request.provider,
            model=request.model,
            mode=request.mode,
            error="delegated turn produced no outcome",
        )
    outcome = outcome_box[0]
    merged_usage = dict(usage_accum)
    merged_usage.update(outcome.usage)
    return DelegationResult(
        run_id=run_id,
        status=outcome.status,
        answer=outcome.final_text,
        provider=request.provider,
        model=request.model,
        mode=request.mode,
        tool_trace_summary=tuple(tool_trace),
        file_diff_summary=tuple(file_diffs),
        usage=merged_usage,
        error=outcome.error,
    )


__all__ = [
    "DEFAULT_DELEGATION_TIMEOUT_S",
    "DelegationMode",
    "DelegationPolicy",
    "DelegationRequest",
    "DelegationResult",
    "MAX_DELEGATION_TIMEOUT_S",
    "delegation_policy_from_env",
    "execute_delegated_agent_turn",
]
