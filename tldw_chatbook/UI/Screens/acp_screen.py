"""ACP destination shell for agent sessions and runtimes."""

import threading
from collections.abc import Mapping
from typing import Any

from tldw_chatbook.Utils.input_validation import escape_markup
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Rule, Static

from ...ACP_Interop.acp_view_service import (
    ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP,
    ACP_RUNTIME_NOT_CONFIGURED_TOOLTIP,
    ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP,
    ACPCommandResult,
    ACPViewService,
    format_acp_display_status,
)
from ...ACP_Interop.runtime_process import ACPRuntimeProcessResult
from ...ACP_Interop.runtime_session import (
    ACPRuntimeSessionState,
    is_current_acp_session_record,
)
from ..Navigation.pending_handoff_store import HandoffChannel
from ...Widgets.destination_workbench import DestinationModeStrip
from ..Navigation.base_app_screen import BaseAppScreen
from .destination_recovery import DestinationRecoveryState


ACP_CURRENT_SESSION_TARGET_UNAVAILABLE = (
    "Only the current ACP runtime session is available. "
    "Return to Console and choose it again."
)

ACP_RUNTIME_NOT_CONFIGURED = DestinationRecoveryState(
    status_label="Runtime not configured",
    unavailable_what="ACP agent launch",
    why="no ACP-compatible runtime is configured",
    next_action="Configure ACP runtime setup in ACP before launch.",
    recovery_action="ACP",
    authority_owner="ACP runtime",
    stable_selector="acp-empty-state",
    disabled_tooltip=ACP_RUNTIME_NOT_CONFIGURED_TOOLTIP,
)

ACP_CONSOLE_FOLLOW_UNAVAILABLE = DestinationRecoveryState(
    status_label="Runtime not configured",
    unavailable_what="Console follow for ACP sessions",
    why="ACP session payloads require a configured ACP runtime",
    next_action="Configure an ACP runtime and start a session before following it in Console.",
    recovery_action="ACP",
    authority_owner="ACP runtime",
    stable_selector="acp-console-unavailable",
    disabled_tooltip=ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP,
)

ACP_SESSION_FOLLOW_UNAVAILABLE = DestinationRecoveryState(
    status_label="No ACP session payload",
    unavailable_what="Console follow for ACP sessions",
    why="no ACP session payload is available",
    next_action="Start or resume an ACP session in ACP before following it in Console.",
    recovery_action="ACP",
    authority_owner="ACP runtime",
    stable_selector="acp-console-unavailable",
    disabled_tooltip=ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP,
)


class ACPScreen(BaseAppScreen):
    """Agent Client Protocol agents, sessions, runtimes, diffs, and terminals."""

    def __init__(self, app_instance, **kwargs):
        super().__init__(app_instance, "acp", **kwargs)
        self._view_service: ACPViewService = self._build_acp_view_service()

    def _build_acp_view_service(self) -> ACPViewService:
        """Build the screen's app-free ACPViewService backed by narrow callbacks."""
        app_ref = self.app_instance

        def _read_session() -> Any:
            provider = getattr(app_ref, "get_acp_runtime_session_state", None)
            if callable(provider):
                return provider()
            return None

        def _read_explicit() -> Any:
            return getattr(app_ref, "acp_runtime_session_state", None)

        def _write_state(state: ACPRuntimeSessionState) -> None:
            def _assign() -> None:
                app_ref.acp_runtime_session_state = state

            if self.is_attached and getattr(self.app, "_thread_id", None) != threading.get_ident():
                self.app.call_from_thread(_assign)
            else:
                _assign()

        def _read_proc() -> Any:
            manager = getattr(app_ref, "acp_runtime_process_manager", None)
            snap_fn = getattr(manager, "snapshot", None)
            return snap_fn() if callable(snap_fn) else None

        def _start_session(*, title: str = "ACP agent session") -> Any:
            manager = getattr(app_ref, "acp_runtime_process_manager", None)
            launcher = getattr(manager, "start_session", None)
            if not callable(launcher):
                raise RuntimeError("ACP runtime launch is unavailable.")
            return launcher(title=title)

        def _stop_runtime() -> Any:
            manager = getattr(app_ref, "acp_runtime_process_manager", None)
            stopper = getattr(manager, "stop", None)
            if not callable(stopper):
                raise RuntimeError("ACP runtime stop is unavailable.")
            return stopper()

        def _open_console_live_work(payload: Mapping[str, Any]) -> Any:
            opener = getattr(app_ref, "open_console_for_live_work", None)
            if not callable(opener):
                raise LookupError("Console live-work handoff is unavailable.")
            return opener(**payload)

        return ACPViewService(
            read_session_state=_read_session,
            read_explicit_session_state=_read_explicit,
            write_session_state=_write_state,
            read_process_snapshot=_read_proc,
            start_runtime_session=_start_session,
            stop_runtime=_stop_runtime,
            open_console_live_work=_open_console_live_work,
        )

    def _acp_view_service(self) -> ACPViewService:
        """Return the screen's app-free ACPViewService."""
        return self._view_service

    def on_mount(self) -> None:
        """Consume an owned current-session target after the real pane mounts."""
        # No super().on_mount(): the dispatcher already invokes
        # BaseAppScreen.on_mount separately for this Mount event.
        self.call_after_refresh(self._consume_pending_session_target)

    def _consume_pending_session_target(self) -> None:
        """Focus an exact current ACP target and settle the claimed revision."""
        store = self.app_instance.pending_handoffs
        claim = store.claim(HandoffChannel.ACP_SESSION_TARGET)
        if claim is None:
            return

        message = ACP_CURRENT_SESSION_TARGET_UNAVAILABLE
        severity = "warning"
        try:
            state = self._runtime_session_state()
            if is_current_acp_session_record(claim.value, state.session_id):
                row = self.query_one("#acp-session-list-row")
                detail = self.query_one("#acp-detail-pane")
                row.add_class("acp-selected-session-row")
                detail.scroll_visible(animate=False)
                message = "Opened the current ACP session details."
                severity = "information"
        except Exception:
            pass

        try:
            self.notify(message, severity=severity)
        finally:
            store.acknowledge(claim)

    @staticmethod
    def _display_status(value: str) -> str:
        return format_acp_display_status(value)

    @staticmethod
    def _column_divider(identifier: str) -> Rule:
        divider = Rule(orientation="vertical", id=identifier)
        divider.add_class("destination-pane-divider")
        return divider

    def _runtime_session_state(self) -> ACPRuntimeSessionState:
        return self._acp_view_service().resolve_session_state()

    def _runtime_process_snapshot(self) -> dict:
        proc = self._acp_view_service().resolve_process_snapshot()
        return {
            "status": proc.status,
            "launch_available": proc.launch_available,
            "stop_available": proc.stop_available,
            "recovery": proc.recovery,
            "command_display": proc.command_display,
        }

    def compose_content(self) -> ComposeResult:
        snap = self._acp_view_service().snapshot()
        runtime_configured = snap.runtime_configured
        has_session_payload = snap.has_session_payload
        process_status = snap.process_status
        launch_available = snap.launch_available
        stop_available = snap.stop_available
        process_recovery = snap.process_recovery
        runtime_display_name = escape_markup(snap.runtime_display_name)
        session_display_name = escape_markup(snap.session_display_name)
        state_summary = escape_markup(snap.state_summary)
        title_state = snap.title_state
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
            f"({escape_markup(str(snap.session_status or process_status))}) (console-ready)"
            if has_session_payload
            else f"({escape_markup(process_status)}) (console-blocked)"
            if runtime_configured
            else "(blocked) (setup-needed)"
        )
        session_detail_title = snap.session_detail_title
        process_id = snap.process_id
        started_at = snap.started_at
        console_recovery = (
            ACP_SESSION_FOLLOW_UNAVAILABLE
            if runtime_configured
            else ACP_CONSOLE_FOLLOW_UNAVAILABLE
        )
        follow_label = snap.follow_label
        follow_disabled_reason = snap.follow_disabled_reason
        version = escape_markup(snap.runtime_version)
        session_id_escaped = escape_markup(snap.session_id)

        with Vertical(id="acp-shell"):
            yield Static(
                f"ACP | Agent protocol sessions and runtimes | {title_state} | Local/Remote",
                id="acp-title",
                classes="ds-destination-header",
            )
            yield Static(
                "Agent Client Protocol interoperability for agent sessions, runtimes, diffs, and terminals.",
                id="acp-purpose",
                classes="destination-purpose",
            )
            with DestinationModeStrip(
                id="acp-mode-strip", classes="destination-mode-strip"
            ):
                yield Static(
                    "View: Agents / Sessions / Runtimes / Compatibility | Scope: Ready + Blocked",
                    id="acp-mode-label",
                    classes="destination-section",
                )
            with Horizontal(
                id="acp-workbench", classes="ds-panel destination-workbench"
            ):
                with Vertical(
                    id="acp-list-pane",
                    classes="destination-workbench-pane acp-framed-pane",
                ):
                    yield Static(
                        "Agents / Sessions",
                        classes="destination-section acp-column-title",
                    )
                    yield Static(
                        f"> {list_row_label} {list_row_badges}",
                        id="acp-session-list-row",
                        classes="acp-selected-session-row",
                    )
                    yield Static(
                        f"  Runtime: {runtime_display_name}", id="acp-runtime-display"
                    )
                    yield Static(session_line, id="acp-session-status")
                    yield Static(runtime_line, id="acp-runtime-status")
                    yield Static(
                        "  Diffs: not supported by current runtime payload",
                        id="acp-diffs-unavailable",
                    )
                    yield Static(
                        "  Terminal: no terminal stream attached",
                        id="acp-terminal-unavailable",
                    )
                yield self._column_divider("acp-list-detail-divider")
                with Vertical(
                    id="acp-detail-pane",
                    classes="destination-workbench-pane acp-framed-pane",
                ):
                    yield Static(
                        session_detail_title,
                        classes="destination-section acp-column-title",
                    )
                    if runtime_configured:
                        yield Static(state_summary, id="acp-state-summary")
                        yield Static("Runtime configured", id="acp-runtime-ready-state")
                        yield Static(
                            f"Runtime: {runtime_display_name}", id="acp-runtime-summary"
                        )
                        yield Static(
                            f"Session: {session_display_name}", id="acp-session-summary"
                        )
                        if has_session_payload:
                            yield Static(
                                f"Session ready: {session_display_name}",
                                id="acp-session-ready",
                            )
                            yield Static(
                                "Console follow ready: session payload available",
                                id="acp-console-ready",
                            )
                            if process_id is not None:
                                yield Static(
                                    f"Process: pid {escape_markup(str(process_id))}",
                                    id="acp-process-id",
                                )
                            if started_at:
                                yield Static(
                                    f"Started: {escape_markup(str(started_at))}",
                                    id="acp-started-at",
                                )
                            yield Static(
                                f"Handoff ID: {session_id_escaped}",
                                id="acp-console-target",
                            )
                        else:
                            yield Static(
                                ACP_SESSION_FOLLOW_UNAVAILABLE.visible_copy,
                                id=ACP_SESSION_FOLLOW_UNAVAILABLE.stable_selector,
                            )
                    else:
                        yield Static(
                            ACP_RUNTIME_NOT_CONFIGURED.visible_copy,
                            id=ACP_RUNTIME_NOT_CONFIGURED.stable_selector,
                        )
                        yield Static(
                            "Setup steps:\n"
                            "1. Add an ACP-compatible runtime.\n"
                            "2. Start or resume an ACP session.\n"
                            "3. Follow live work in Console.",
                            id="acp-runtime-setup-steps",
                        )
                        yield Static(
                            ACP_CONSOLE_FOLLOW_UNAVAILABLE.visible_copy,
                            id=ACP_CONSOLE_FOLLOW_UNAVAILABLE.stable_selector,
                        )
                yield self._column_divider("acp-detail-inspector-divider")
                with Vertical(
                    id="acp-inspector-pane",
                    classes="destination-workbench-pane ds-inspector acp-framed-pane",
                ):
                    yield Static(
                        "Compatibility / Actions",
                        classes="destination-section acp-column-title",
                    )
                    yield Static(
                        "Compatibility",
                        id="acp-compatibility-group-title",
                        classes="destination-section acp-inspector-group-title",
                    )
                    yield Static(f"ACP version: {version}", id="acp-version-status")
                    yield Static("Runtime owner: ACP", id="acp-runtime-owner")
                    yield Static(
                        f"Runtime state: {escape_markup(process_status)}",
                        id="acp-runtime-process-state",
                    )
                    yield Static(
                        f"Runtime recovery: {escape_markup(process_recovery)}",
                        id="acp-runtime-process-recovery",
                    )
                    launch_reason = (
                        "Launch ready: runtime command configured"
                        if launch_available
                        else "Launch disabled: runtime missing"
                        if not runtime_configured
                        else f"Launch disabled: {escape_markup(process_recovery)}"
                    )
                    yield Static(
                        "Actions",
                        classes="destination-section acp-inspector-group-title",
                    )
                    if has_session_payload:
                        yield Static(
                            "Primary action",
                            id="acp-primary-action-group-title",
                            classes="destination-section acp-inspector-group-title",
                        )
                    yield Static(
                        follow_disabled_reason, id="acp-follow-disabled-reason"
                    )
                    yield Button(
                        follow_label,
                        id="acp-follow-in-console",
                        disabled=not has_session_payload,
                        tooltip=(
                            "Open this ACP session in Console."
                            if has_session_payload
                            else console_recovery.disabled_tooltip
                        ),
                    )
                    yield Static(
                        "Runtime controls",
                        id="acp-runtime-controls-title",
                        classes="destination-section acp-inspector-group-title",
                    )
                    if process_status == "running":
                        yield Static(
                            "Launch/restart hidden: runtime is already running.",
                            id="acp-launch-disabled-reason",
                        )
                    else:
                        yield Static(launch_reason, id="acp-launch-disabled-reason")
                        yield Button(
                            "Launch ACP Agent",
                            id="acp-launch-agent",
                            disabled=not launch_available,
                            tooltip=(
                                "Start the configured ACP runtime."
                                if launch_available
                                else ACP_RUNTIME_NOT_CONFIGURED.disabled_tooltip
                                if not runtime_configured
                                else process_recovery
                            ),
                        )
                        yield Button(
                            "Restart Runtime",
                            id="acp-restart-runtime",
                            disabled=not launch_available,
                            tooltip=(
                                "Restart the configured ACP runtime."
                                if launch_available
                                else "ACP runtime is not ready to restart."
                            ),
                        )
                    yield Button(
                        "Stop Runtime",
                        id="acp-stop-runtime",
                        disabled=not stop_available,
                        tooltip=(
                            "Stop the running ACP runtime."
                            if stop_available
                            else "No running ACP runtime to stop."
                        ),
                    )

    @on(Button.Pressed, "#acp-launch-agent")
    @on(Button.Pressed, "#acp-restart-runtime")
    def launch_acp_runtime(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = getattr(getattr(event, "button", None), "id", None)
        if button_id == "acp-launch-agent":
            self._launch_acp_runtime_worker("ACP agent session", restart=False)
        else:
            self._launch_acp_runtime_worker("ACP agent session")

    @work(exclusive=True, group="acp-launch-runtime", thread=True)
    def _launch_acp_runtime_worker(self, title: str, *, restart: bool = True) -> None:
        manager = getattr(self.app_instance, "acp_runtime_process_manager", None)
        launcher = getattr(manager, "start_session", None)
        if not callable(launcher):
            self.app.call_from_thread(
                self.notify,
                "ACP runtime launch is unavailable.",
                severity="warning",
            )
            return
        service = self._acp_view_service()
        result = service.restart(title=title) if restart else service.launch(title=title)
        self.app.call_from_thread(self._apply_acp_command_result, result)

    def _apply_acp_command_result(self, result: ACPCommandResult) -> None:
        self.notify(result.message, severity=result.severity)
        self.refresh(recompose=True)

    def _apply_acp_runtime_result(
        self,
        result: ACPRuntimeProcessResult | Any,
        success_message: str | None = None,
    ) -> None:
        session_state = getattr(result, "session_state", None)
        if session_state is not None:
            self.app_instance.acp_runtime_session_state = session_state
        status = str(getattr(result, "status", "unknown"))
        recovery = (
            success_message
            if status == "running" and success_message
            else str(getattr(result, "recovery", "ACP runtime state updated."))
        )
        severity = "information" if status == "running" else "warning"
        self.notify(recovery, severity=severity)
        self.refresh(recompose=True)

    @on(Button.Pressed, "#acp-stop-runtime")
    def stop_acp_runtime(self, event: Button.Pressed) -> None:
        event.stop()
        self._stop_acp_runtime_worker()

    @work(exclusive=True, group="acp-stop-runtime", thread=True)
    def _stop_acp_runtime_worker(self) -> None:
        manager = getattr(self.app_instance, "acp_runtime_process_manager", None)
        stopper = getattr(manager, "stop", None)
        if not callable(stopper):
            self.app.call_from_thread(
                self.notify,
                "ACP runtime stop is unavailable.",
                severity="warning",
            )
            return
        result = self._acp_view_service().stop()
        self.app.call_from_thread(self._apply_acp_command_result, result)

    @on(Button.Pressed, "#acp-follow-in-console")
    def follow_acp_session_in_console(self, event: Button.Pressed) -> None:
        event.stop()
        result = self._acp_view_service().follow_in_console()
        if not result.accepted:
            message = (
                "Console live-work handoff is unavailable."
                if result.reason == "console_handoff_failed"
                and not callable(
                    getattr(self.app_instance, "open_console_for_live_work", None)
                )
                else result.message
            )
            self.notify(message, severity=result.severity)
