"""App-free, Textual-free view service for the ACP destination (ADR-385 Rule 5 Step 1).

Owns ACP runtime/session snapshot resolution, status/action derivation, and
serialized runtime lifecycle & Console-follow commands without holding a
reference to ``TldwCli`` or importing Textual/``UI.*`` modules.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.ACP_Interop.runtime_process import ACPRuntimeProcessStatus
from tldw_chatbook.ACP_Interop.runtime_session import (
    ACPRuntimeSessionState,
    acp_session_record_id,
)
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch

#: Default title used when launching or restarting an ACP runtime session.
DEFAULT_ACP_SESSION_TITLE = "ACP agent session"

#: Canonical recovery copy shared by Textual ACPScreen and external Ratatui clients.
ACP_RUNTIME_NOT_CONFIGURED_TOOLTIP = (
    "Configure an ACP-compatible runtime in ACP before launching an ACP agent."
)
ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP = (
    "Configure an ACP runtime and start a session before following it in Console."
)
ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP = (
    "Start or resume an ACP session in ACP before following it in Console."
)

#: Canonical valid process status strings surfaced across the ACP boundary.
VALID_ACP_PROCESS_STATUSES: frozenset[str] = frozenset(
    {status.value for status in ACPRuntimeProcessStatus} | {"unknown"}
)

_MAX_PROCESS_ID = 0xFFFFFFFF


def format_acp_display_status(value: str) -> str:
    """Format a snake_case ACP process status for human-readable display."""
    status = (value or "unknown").replace("_", " ").strip()
    return status[:1].upper() + status[1:] if status else "Unknown"


def _normalize_process_status(raw: Any) -> str:
    text = str(raw or "not_configured").strip().lower()
    if text in VALID_ACP_PROCESS_STATUSES:
        return text
    return "unknown"


@dataclass(frozen=True, slots=True)
class ACPProcessSnapshot:
    """Normalized process-manager state for one ACP runtime."""

    status: str = "not_configured"
    launch_available: bool = False
    stop_available: bool = False
    recovery: str = ""
    command_display: str = "not configured"


@dataclass(frozen=True, slots=True)
class ACPConsoleFollowIntent:
    """Secret-free host navigation payload for following an ACP session in Console."""

    destination: str
    target_id: str
    session_id: str
    runtime_id: str
    runtime_label: str
    title: str
    status: str


@dataclass(frozen=True, slots=True)
class ACPViewSnapshot:
    """Immutable view model for the ACP destination (shared by Textual and Ratatui)."""

    revision: int
    runtime_configured: bool
    has_session_payload: bool
    process_status: str
    display_process_status: str
    title_state: str
    state_summary: str
    runtime_id: str
    runtime_display_name: str
    runtime_version: str
    session_id: str
    session_display_name: str
    session_status: str
    process_id: int | None
    started_at: str | None
    command_display: str
    launch_available: bool
    stop_available: bool
    process_recovery: str
    follow_label: str
    follow_disabled_reason: str
    launch_reason: str
    list_row_label: str
    list_row_badges: str
    session_detail_title: str
    runtime_line: str
    session_line: str
    pending_launch: ConsoleLiveWorkLaunch | None = None


@dataclass(frozen=True, slots=True)
class ACPCommandResult:
    """Outcome of one ACP host command (launch, restart, stop, follow, refresh)."""

    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: ACPViewSnapshot
    follow_intent: ACPConsoleFollowIntent | None = None
    reason: str | None = None


class ACPViewService:
    """App-free, thread-safe host service backing the ACP destination."""

    def __init__(
        self,
        *,
        read_session_state: Callable[[], Any] | None = None,
        read_explicit_session_state: Callable[[], Any] | None = None,
        write_session_state: Callable[[ACPRuntimeSessionState], None] | None = None,
        read_process_snapshot: Callable[[], Mapping[str, Any] | None] | None = None,
        start_runtime_session: Callable[..., Any] | None = None,
        stop_runtime: Callable[[], Any] | None = None,
        open_console_live_work: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        self._read_session_state = read_session_state
        self._read_explicit_session_state = read_explicit_session_state
        self._write_session_state = write_session_state
        self._read_process_snapshot = read_process_snapshot
        self._start_runtime_session = start_runtime_session
        self._stop_runtime = stop_runtime
        self._open_console_live_work = open_console_live_work
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.Lock()
        self._revision: int = 0
        self._last_fingerprint: str | None = None

    def _safe_read_explicit_state(self) -> ACPRuntimeSessionState:
        if self._read_explicit_session_state is None:
            return ACPRuntimeSessionState()
        try:
            raw = self._read_explicit_session_state()
        except Exception:  # noqa: BLE001 - fail closed on unreadable state
            raw = None
        return ACPRuntimeSessionState.from_any(raw)

    def _safe_read_process_snapshot_raw(self) -> dict[str, Any] | None:
        if self._read_process_snapshot is None:
            return None
        try:
            raw = self._read_process_snapshot()
        except Exception:  # noqa: BLE001 - fail closed on unavailable manager
            return None
        return dict(raw) if isinstance(raw, Mapping) else None

    def _resolve_session_state_from(
        self,
        explicit: ACPRuntimeSessionState,
        raw_snap: dict[str, Any] | None,
    ) -> ACPRuntimeSessionState:
        if self._read_session_state is not None:
            try:
                raw = self._read_session_state()
            except Exception:  # noqa: BLE001
                raw = None
            if raw is not None:
                return ACPRuntimeSessionState.from_any(raw)
        if explicit.runtime_configured or explicit.session_id:
            return explicit
        if raw_snap is not None:
            return ACPRuntimeSessionState.from_any(raw_snap)
        return explicit

    def _resolve_process_snapshot_from(
        self,
        explicit_state: ACPRuntimeSessionState,
        raw_snapshot: dict[str, Any] | None,
        resolved_state: ACPRuntimeSessionState | None = None,
    ) -> ACPProcessSnapshot:
        if raw_snapshot is not None:
            manager_status = _normalize_process_status(
                raw_snapshot.get("status") or "not_configured"
            )
            if (
                explicit_state.runtime_configured
                and manager_status == "not_configured"
            ):
                return ACPProcessSnapshot(
                    status=(
                        "running"
                        if explicit_state.has_console_session_payload
                        else "configured"
                    ),
                    launch_available=False,
                    stop_available=False,
                    recovery="ACP runtime session state is available.",
                    command_display=explicit_state.runtime_display_name,
                )
            return ACPProcessSnapshot(
                status=manager_status,
                launch_available=bool(raw_snapshot.get("launch_available")),
                stop_available=bool(raw_snapshot.get("stop_available")),
                recovery=str(raw_snapshot.get("recovery") or ""),
                command_display=str(
                    raw_snapshot.get("command_display") or "not configured"
                ),
            )

        state = (
            explicit_state
            if explicit_state.runtime_configured
            else resolved_state
            if resolved_state is not None
            else self._resolve_session_state_from(explicit_state, None)
        )
        return ACPProcessSnapshot(
            status=(
                "running"
                if state.has_console_session_payload
                else "configured"
                if state.runtime_configured
                else "not_configured"
            ),
            launch_available=False,
            stop_available=False,
            recovery="ACP runtime process manager is unavailable.",
            command_display="not configured",
        )

    def resolve_session_state(self) -> ACPRuntimeSessionState:
        """Resolve normalized ``ACPRuntimeSessionState`` matching ``ACPScreen`` precedence."""
        explicit = self._safe_read_explicit_state()
        raw_snap = self._safe_read_process_snapshot_raw()
        return self._resolve_session_state_from(explicit, raw_snap)

    def resolve_process_snapshot(self) -> ACPProcessSnapshot:
        """Resolve normalized process snapshot matching ``ACPScreen._runtime_process_snapshot``."""
        explicit_state = self._safe_read_explicit_state()
        raw_snapshot = self._safe_read_process_snapshot_raw()
        return self._resolve_process_snapshot_from(explicit_state, raw_snapshot)

    @staticmethod
    def _fingerprint_inputs(
        state: ACPRuntimeSessionState,
        proc: ACPProcessSnapshot,
        has_session_payload: bool,
    ) -> str:
        payload = state.session_payload
        raw_pid = payload.get("pid")
        pid = (
            raw_pid
            if type(raw_pid) is int and 0 <= raw_pid <= _MAX_PROCESS_ID
            else None
        )
        raw_started = payload.get("started_at")
        started_at = str(raw_started) if raw_started else None
        blob = {
            "runtime_id": state.runtime_id,
            "runtime_label": state.runtime_label,
            "runtime_version": state.runtime_version,
            "session_id": state.session_id,
            "session_title": state.session_title,
            "session_status": state.session_status,
            "has_session_payload": has_session_payload,
            "pid": pid,
            "started_at": started_at,
            "process_status": proc.status,
            "launch_available": proc.launch_available,
            "stop_available": proc.stop_available,
            "recovery": proc.recovery,
            "command_display": proc.command_display,
        }
        encoded = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def _next_revision_for_fingerprint(self, fingerprint: str) -> int:
        with self._lock:
            if self._last_fingerprint != fingerprint:
                self._revision += 1
                self._last_fingerprint = fingerprint
            elif self._revision == 0:
                self._revision = 1
            return self._revision

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def snapshot(self) -> ACPViewSnapshot:
        """Build a fresh immutable :class:`ACPViewSnapshot` from one coherent read."""
        explicit = self._safe_read_explicit_state()
        raw_proc = self._safe_read_process_snapshot_raw()
        state = self._resolve_session_state_from(explicit, raw_proc)
        proc = self._resolve_process_snapshot_from(explicit, raw_proc, state)
        runtime_configured = state.runtime_configured
        console_launch = state.to_console_live_work_launch()
        has_session_payload = console_launch is not None
        process_status = proc.status
        display_process_status = format_acp_display_status(process_status)
        console_status = "Console-ready" if has_session_payload else "Console blocked"
        state_summary = f"State: {display_process_status} · {console_status}"
        title_state = (
            "Runtime ready"
            if runtime_configured and process_status != "running"
            else "Runtime running"
            if process_status == "running"
            else "Runtime needed"
        )
        runtime_display_name = state.runtime_display_name
        session_display_name = state.session_display_name
        runtime_line = (
            f"  Runtime configured: {runtime_display_name}"
            if runtime_configured
            else "  Runtime blocked"
        )
        session_line = (
            f"  Session: {session_display_name}"
            if runtime_configured
            else "  No sessions"
        )
        list_row_label = (
            session_display_name if has_session_payload else runtime_display_name
        )
        list_row_badges = (
            f"({str(state.session_status or process_status)}) (console-ready)"
            if has_session_payload
            else f"({process_status}) (console-blocked)"
            if runtime_configured
            else "(blocked) (setup-needed)"
        )
        session_detail_title = (
            "Active Session"
            if has_session_payload
            else "Runtime Ready"
            if runtime_configured
            else "Runtime Setup"
        )
        follow_label = (
            "Follow ACP Session in Console"
            if has_session_payload
            else "Console follow unavailable"
        )
        follow_disabled_reason = (
            "Console follow ready: session payload available"
            if has_session_payload
            else "Console follow disabled: no ACP session payload"
            if runtime_configured
            else "Console follow disabled: no session"
        )
        launch_reason = (
            "Launch ready: runtime command configured"
            if proc.launch_available
            else "Launch disabled: runtime missing"
            if not runtime_configured
            else f"Launch disabled: {proc.recovery}"
        )
        payload = state.session_payload
        raw_pid = payload.get("pid")
        process_id = (
            raw_pid
            if type(raw_pid) is int and 0 <= raw_pid <= _MAX_PROCESS_ID
            else None
        )
        raw_started = payload.get("started_at")
        started_at = str(raw_started) if raw_started else None
        runtime_version = state.runtime_version or "n/a"

        fingerprint = self._fingerprint_inputs(state, proc, has_session_payload)
        revision = self._next_revision_for_fingerprint(fingerprint)

        return ACPViewSnapshot(
            revision=revision,
            runtime_configured=runtime_configured,
            has_session_payload=has_session_payload,
            process_status=process_status,
            display_process_status=display_process_status,
            title_state=title_state,
            state_summary=state_summary,
            runtime_id=state.runtime_id,
            runtime_display_name=runtime_display_name,
            runtime_version=runtime_version,
            session_id=state.session_id,
            session_display_name=session_display_name,
            session_status=state.session_status,
            process_id=process_id,
            started_at=started_at,
            command_display=proc.command_display,
            launch_available=proc.launch_available,
            stop_available=proc.stop_available,
            process_recovery=proc.recovery,
            follow_label=follow_label,
            follow_disabled_reason=follow_disabled_reason,
            launch_reason=launch_reason,
            list_row_label=list_row_label,
            list_row_badges=list_row_badges,
            session_detail_title=session_detail_title,
            runtime_line=runtime_line,
            session_line=session_line,
            pending_launch=console_launch,
        )

    def _apply_lifecycle_result(
        self,
        action: str,
        result: Any,
        *,
        success_message: str | None = None,
    ) -> ACPCommandResult:
        session_state = getattr(result, "session_state", None)
        if session_state is not None and self._write_session_state is not None:
            self._write_session_state(ACPRuntimeSessionState.from_any(session_state))
        raw_status = getattr(result, "status", "unknown")
        status_str = _normalize_process_status(
            raw_status.value if hasattr(raw_status, "value") else raw_status
        )
        raw_recovery = str(
            getattr(result, "recovery", "ACP runtime state updated.")
            or "ACP runtime state updated."
        )
        if action in {"launch", "restart"}:
            accepted = status_str == "running"
            message = (
                success_message
                if accepted and success_message
                else raw_recovery
            )
            severity = "information" if accepted else "warning"
            reason = None if accepted else f"runtime_{status_str}"
        else:
            accepted = status_str in {"stopped", "configured", "not_configured"}
            message = raw_recovery
            severity = "information" if accepted else "warning"
            reason = None if accepted else f"runtime_{status_str}"
        snap = self.snapshot()
        return ACPCommandResult(
            action=action,
            accepted=accepted,
            revision=snap.revision,
            status=status_str,
            message=message,
            severity=severity,
            snapshot=snap,
            reason=reason,
        )

    def launch(self, *, title: str = DEFAULT_ACP_SESSION_TITLE) -> ACPCommandResult:
        """Start the configured ACP runtime (or refuse if unavailable/already running)."""
        return self._run_start_action("launch", title=title, allow_when_running=False)

    def restart(self, *, title: str = DEFAULT_ACP_SESSION_TITLE) -> ACPCommandResult:
        """Restart the configured ACP runtime (stopping any running instance first)."""
        return self._run_start_action("restart", title=title, allow_when_running=True)

    def _run_start_action(
        self,
        action: str,
        *,
        title: str,
        allow_when_running: bool,
    ) -> ACPCommandResult:
        clean_title = (title or "").strip() or DEFAULT_ACP_SESSION_TITLE
        with self._lifecycle_lock:
            if self._start_runtime_session is None:
                snap = self.snapshot()
                return ACPCommandResult(
                    action=action,
                    accepted=False,
                    revision=snap.revision,
                    status=snap.process_status,
                    message="ACP runtime launch is unavailable.",
                    severity="warning",
                    snapshot=snap,
                    reason="runtime_launch_unavailable",
                )
            if not allow_when_running:
                current = self.resolve_process_snapshot()
                if current.status in {"running", "starting"}:
                    snap = self.snapshot()
                    return ACPCommandResult(
                        action=action,
                        accepted=False,
                        revision=snap.revision,
                        status=snap.process_status,
                        message="ACP runtime is already running.",
                        severity="warning",
                        snapshot=snap,
                        reason="runtime_already_running",
                    )
            try:
                result = self._start_runtime_session(title=clean_title)
            except Exception as exc:  # noqa: BLE001 - surface refusal cleanly
                snap = self.snapshot()
                return ACPCommandResult(
                    action=action,
                    accepted=False,
                    revision=snap.revision,
                    status="failed",
                    message=f"ACP runtime launch failed: {type(exc).__name__}",
                    severity="warning",
                    snapshot=snap,
                    reason="runtime_launch_failed",
                )
            return self._apply_lifecycle_result(
                action,
                result,
                success_message="ACP runtime started. Console follow is ready.",
            )

    def stop(self) -> ACPCommandResult:
        """Stop the running ACP runtime process."""
        with self._lifecycle_lock:
            if self._stop_runtime is None:
                snap = self.snapshot()
                return ACPCommandResult(
                    action="stop",
                    accepted=False,
                    revision=snap.revision,
                    status=snap.process_status,
                    message="ACP runtime stop is unavailable.",
                    severity="warning",
                    snapshot=snap,
                    reason="runtime_stop_unavailable",
                )
            current = self.resolve_process_snapshot()
            if not current.stop_available and current.status != "running":
                snap = self.snapshot()
                return ACPCommandResult(
                    action="stop",
                    accepted=False,
                    revision=snap.revision,
                    status=snap.process_status,
                    message="No running ACP runtime to stop.",
                    severity="warning",
                    snapshot=snap,
                    reason="runtime_not_running",
                )
            try:
                result = self._stop_runtime()
            except Exception as exc:  # noqa: BLE001
                snap = self.snapshot()
                return ACPCommandResult(
                    action="stop",
                    accepted=False,
                    revision=snap.revision,
                    status="failed",
                    message=f"ACP runtime stop failed: {type(exc).__name__}",
                    severity="warning",
                    snapshot=snap,
                    reason="runtime_stop_failed",
                )
            return self._apply_lifecycle_result("stop", result, success_message=None)

    def follow_in_console(self) -> ACPCommandResult:
        """Validate and trigger Console follow for the active ACP session payload."""
        # Do not acquire _lifecycle_lock here: snapshot() already performs one coherent
        # read, and taking _lifecycle_lock from the UI thread or asyncio event loop
        # would stall/deadlock against off-thread start/stop marshaling via call_from_thread.
        snap = self.snapshot()
        launch = snap.pending_launch
        if launch is None:
            return ACPCommandResult(
                action="follow_in_console",
                accepted=False,
                revision=snap.revision,
                status=snap.process_status,
                message=(
                    ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP
                    if snap.runtime_configured
                    else ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP
                ),
                severity="warning",
                snapshot=snap,
                reason="no_session_payload",
            )
        target_id = acp_session_record_id(snap.session_id) or ""
        intent = ACPConsoleFollowIntent(
            destination="chat",
            target_id=target_id,
            session_id=snap.session_id,
            runtime_id=snap.runtime_id,
            runtime_label=snap.runtime_display_name,
            title=snap.session_display_name,
            status=snap.session_status or snap.process_status,
        )
        if self._open_console_live_work is not None:
            try:
                self._open_console_live_work(launch.to_pending_payload())
            except Exception as exc:  # noqa: BLE001
                return ACPCommandResult(
                    action="follow_in_console",
                    accepted=False,
                    revision=snap.revision,
                    status=snap.process_status,
                    message=f"Console live-work handoff failed: {type(exc).__name__}",
                    severity="warning",
                    snapshot=snap,
                    reason="console_handoff_failed",
                )
        return ACPCommandResult(
            action="follow_in_console",
            accepted=True,
            revision=snap.revision,
            status=snap.process_status,
            message="Opened ACP session in Console.",
            severity="information",
            snapshot=snap,
            follow_intent=intent,
        )

    def refresh(self) -> ACPCommandResult:
        """Re-read ACP state and return the latest snapshot."""
        snap = self.snapshot()
        return ACPCommandResult(
            action="refresh",
            accepted=True,
            revision=snap.revision,
            status=snap.process_status,
            message="ACP runtime state refreshed.",
            severity="information",
            snapshot=snap,
        )
