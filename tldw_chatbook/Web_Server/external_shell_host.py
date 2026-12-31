"""Presentation-layer wiring between ``TldwCli`` and the external Ratatui shell (ADR-385).

Lives in Rank 3 (``Web_Server/``, presentation layer per ``Docs/Architecture/layer-map.md``)
so it can legally compose ``Chat/console_shell_host.py`` (domain), ``Web_Server/``
(served relay publisher & served control handlers), and ``UI/Navigation/main_navigation.py``
(``NavigateToScreen``) with zero upward layer-direction imports.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Any

from tldw_chatbook.ACP_Interop.acp_view_service import ACPViewService
from tldw_chatbook.ACP_Interop.protocol import ACPProtocolHandler
from tldw_chatbook.Calendar_Interop.calendar_workbench_service import (
    CalendarChangeNotification,
    CalendarWorkbenchService,
)
from tldw_chatbook.Calendar_Interop.protocol import (
    CalendarChangedEvent,
    CalendarProtocolHostHandler,
)
from tldw_chatbook.Canvas.control_protocol import ControlMessage, ControlProtocolError
from tldw_chatbook.Chat.console_shell_host import (
    _ENV_FLIPPED_ROUTES,
    _MISSING,
    ConsoleShellRouteGuard,
    _canonicalize_route,
)
from tldw_chatbook.Home.home_view_service import HomeViewService
from tldw_chatbook.Home.protocol import HomeProtocolHandler
from tldw_chatbook.Kanban_Interop.kanban_view_service import (
    KanbanViewService,
    KanbanViewSnapshot,
)
from tldw_chatbook.Kanban_Interop.protocol import (
    KanbanChangedEvent,
    KanbanProtocolHostHandler,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    suspend_textual_host_for_shell,
)
from tldw_chatbook.Plugins.plugins_view_service import PluginsViewService
from tldw_chatbook.Plugins.protocol import PluginsProtocolHandler
from tldw_chatbook.Scheduling.protocol import (
    SchedulesChangedEvent,
    SchedulesProtocolHostHandler,
)
from tldw_chatbook.Scheduling.schedules_view_service import (
    SchedulesViewService,
    SchedulesViewSnapshot,
)
from tldw_chatbook.Subscriptions.protocol import (
    WatchlistsChangedEvent,
    WatchlistsProtocolHostHandler,
)
from tldw_chatbook.Subscriptions.watchlists_view_service import (
    WatchlistsChangeNotification,
    WatchlistsViewService,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Web_Server import served_console_app
from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher
from tldw_chatbook.Workflows.protocol import (
    WorkflowsChangedEvent,
    WorkflowsProtocolHostHandler,
)
from tldw_chatbook.Workflows.workflows_view_service import (
    WorkflowsViewService,
    WorkflowsViewSnapshot,
)
from tldw_chatbook.Writing_Interop.protocol import (
    WritingChangedEvent,
    WritingProtocolHostHandler,
)
from tldw_chatbook.Writing_Interop.writing_view_service import (
    WritingChangeNotification,
    WritingViewService,
)


class AppConsoleShellBridge:
    """Opt-in unified host adapter exposing ``logs.*`` + ``console.*`` from a real app.

    Attaches to ``app.console_runtime``, ``logs_service``, and an optional
    ``LogsBufferHandler`` over one :class:`LogsShellHostBridge` +
    :class:`ServedRelayPublisher` while enforcing :class:`ConsoleShellRouteGuard`
    (ADR-385 Rule 5) and single control-channel ownership (ADR-385 Rule 8).
    """

    def __init__(
        self,
        app: Any,
        bridge: LogsShellHostBridge,
        route_guard: ConsoleShellRouteGuard,
        *,
        home_protocol: HomeProtocolHandler | None = None,
        acp_protocol: ACPProtocolHandler | None = None,
        plugins_protocol: PluginsProtocolHandler | None = None,
        kanban_protocol: KanbanProtocolHostHandler | None = None,
        schedules_protocol: SchedulesProtocolHostHandler | None = None,
        workflows_protocol: WorkflowsProtocolHostHandler | None = None,
        calendar_protocol: CalendarProtocolHostHandler | None = None,
        watchlists_protocol: WatchlistsProtocolHostHandler | None = None,
        writing_protocol: WritingProtocolHostHandler | None = None,
        buffer_handler: Any = None,
        poll_interval: float = 0.5,
    ) -> None:
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)):
            raise ValueError("poll_interval must be a positive finite number")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive finite number")

        self._app = app
        self._bridge = bridge
        self._route_guard = route_guard
        self._home_protocol = home_protocol
        self._acp_protocol = acp_protocol
        self._plugins_protocol = plugins_protocol
        self._kanban_protocol = kanban_protocol
        self._schedules_protocol = schedules_protocol
        self._workflows_protocol = workflows_protocol
        self._calendar_protocol = calendar_protocol
        self._watchlists_protocol = watchlists_protocol
        self._writing_protocol = writing_protocol
        self._buffer_handler = buffer_handler
        self._publisher = ServedRelayPublisher(
            bridge.client, poll_interval=float(poll_interval)
        )
        self._started = False
        self._previous_route_guard: Any = _MISSING
        self._installed_route_guard = False
        self._kanban_unsubscribe: Callable[[], None] | None = None
        self._schedules_unsubscribe: Callable[[], None] | None = None
        self._workflows_unsubscribe: Callable[[], None] | None = None
        self._calendar_unsubscribe: Callable[[], None] | None = None
        self._watchlists_unsubscribe: Callable[[], None] | None = None
        self._writing_unsubscribe: Callable[[], None] | None = None

    @classmethod
    def from_environment(
        cls,
        app: Any,
        environment: Mapping[str, str],
        *,
        logs_service: Any,
        runtime_snapshot_id: str,
        home_service: HomeViewService | None = None,
        acp_service: ACPViewService | None = None,
        plugins_service: PluginsViewService | None = None,
        kanban_service: KanbanViewService | None = None,
        schedules_service: SchedulesViewService | None = None,
        workflows_service: WorkflowsViewService | None = None,
        calendar_service: CalendarWorkbenchService | None = None,
        watchlists_service: WatchlistsViewService | None = None,
        writing_service: WritingViewService | None = None,
        buffer_handler: Any = None,
        route_guard: ConsoleShellRouteGuard | None = None,
        on_report_bug: Any = None,
        on_shutdown: Any = None,
        on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None,
        poll_interval: float = 0.5,
        scrub_environment: bool = True,
    ) -> AppConsoleShellBridge | None:
        """Build an opt-in unified shell bridge when ``CHATBOOK_CANVAS_CONTROL_*`` is set."""
        resolved_guard = (
            route_guard
            if route_guard is not None
            else ConsoleShellRouteGuard.from_environment(environment)
        )

        async def _console_handler(request: ControlMessage) -> ControlMessage:
            if not request.message_type.startswith("console."):
                raise ControlProtocolError("authority_unavailable")
            return await served_console_app._handle_served_control_request(app, request)

        home_protocol = (
            HomeProtocolHandler(home_service) if home_service is not None else None
        )
        home_handler = (
            home_protocol.handle_message_async if home_protocol is not None else None
        )

        acp_protocol = (
            ACPProtocolHandler(acp_service) if acp_service is not None else None
        )
        acp_handler = (
            acp_protocol.handle_message_async if acp_protocol is not None else None
        )

        plugins_protocol = (
            PluginsProtocolHandler(plugins_service)
            if plugins_service is not None
            else None
        )
        plugins_handler = (
            plugins_protocol.handle_message_async
            if plugins_protocol is not None
            else None
        )

        kanban_protocol = (
            KanbanProtocolHostHandler(kanban_service)
            if kanban_service is not None
            else None
        )
        kanban_handler = (
            kanban_protocol.handle_message if kanban_protocol is not None else None
        )

        schedules_protocol = (
            SchedulesProtocolHostHandler(schedules_service)
            if schedules_service is not None
            else None
        )
        schedules_handler = (
            schedules_protocol.handle_message
            if schedules_protocol is not None
            else None
        )

        workflows_protocol = (
            WorkflowsProtocolHostHandler(workflows_service)
            if workflows_service is not None
            else None
        )
        workflows_handler = (
            workflows_protocol.handle_message
            if workflows_protocol is not None
            else None
        )

        calendar_protocol = (
            CalendarProtocolHostHandler(calendar_service)
            if calendar_service is not None
            else None
        )
        calendar_handler = (
            calendar_protocol.handle_message if calendar_protocol is not None else None
        )

        watchlists_protocol = (
            WatchlistsProtocolHostHandler(watchlists_service)
            if watchlists_service is not None
            else None
        )
        watchlists_handler = (
            watchlists_protocol.handle_message
            if watchlists_protocol is not None
            else None
        )

        writing_protocol = (
            WritingProtocolHostHandler(writing_service)
            if writing_service is not None
            else None
        )
        writing_handler = (
            writing_protocol.handle_message_async
            if writing_protocol is not None
            else None
        )

        bridge = LogsShellHostBridge.from_environment(
            environment,
            logs_service=logs_service,
            runtime_snapshot_id=runtime_snapshot_id,
            on_report_bug=on_report_bug,
            on_shutdown=on_shutdown,
            console_handler=_console_handler,
            home_handler=home_handler,
            acp_handler=acp_handler,
            plugins_handler=plugins_handler,
            kanban_handler=kanban_handler,
            schedules_handler=schedules_handler,
            workflows_handler=workflows_handler,
            calendar_handler=calendar_handler,
            watchlists_handler=watchlists_handler,
            writing_handler=writing_handler,
            on_handoff=on_handoff,
            scrub_environment=scrub_environment,
        )
        if bridge is None:
            return None
        if home_service is None:
            # Never claim shell ownership of "home" unless a real HomeViewService is wired
            # so Textual HomeScreen stays authoritative and handoff to "home" succeeds.
            resolved_guard.rollback_route("home")
        if acp_service is None:
            # Never claim shell ownership of "acp" unless a real ACPViewService is wired
            # so Textual ACPScreen stays authoritative and handoff to "acp" succeeds.
            resolved_guard.rollback_route("acp")
        if plugins_service is None:
            # Never claim shell ownership of "plugins" unless a real PluginsViewService is wired
            # so Textual PluginsScreen stays authoritative and handoff to "plugins" succeeds.
            resolved_guard.rollback_route("plugins")
        if kanban_service is None:
            # Never claim shell ownership of "kanban" unless a real KanbanViewService is wired
            # so Textual KanbanBoardScreen stays authoritative and handoff to "kanban" succeeds.
            resolved_guard.rollback_route("kanban")
        if schedules_service is None:
            # Never claim shell ownership of "schedules" unless a real SchedulesViewService is wired
            # so Textual SchedulesWorkbenchScreen stays authoritative and handoff to "schedules" succeeds.
            resolved_guard.rollback_route("schedules")
        if workflows_service is None:
            # Never claim shell ownership of "workflows" unless a real WorkflowsViewService is wired
            # so Textual WorkflowsScreen stays authoritative and handoff to "workflows" succeeds.
            resolved_guard.rollback_route("workflows")
        if calendar_service is None:
            # Never claim shell ownership of "calendar" unless a real CalendarWorkbenchService is wired
            # so Textual CalendarScreen stays authoritative and handoff to "calendar" succeeds.
            resolved_guard.rollback_route("calendar")
        if watchlists_service is None:
            # Never claim shell ownership of "watchlists_collections" unless a real
            # WatchlistsViewService is wired so Textual WatchlistsCollectionsScreen stays
            # authoritative and handoff to "watchlists_collections" succeeds.
            resolved_guard.rollback_route("watchlists_collections")
        if writing_service is None:
            # Never claim shell ownership of "writing" unless a real WritingViewService is
            # wired so Textual WritingScreen stays authoritative and handoff to "writing" succeeds.
            resolved_guard.rollback_route("writing")
        if scrub_environment and isinstance(environment, MutableMapping):
            environment.pop(_ENV_FLIPPED_ROUTES, None)
        return cls(
            app,
            bridge,
            resolved_guard,
            home_protocol=home_protocol,
            acp_protocol=acp_protocol,
            plugins_protocol=plugins_protocol,
            kanban_protocol=kanban_protocol,
            schedules_protocol=schedules_protocol,
            workflows_protocol=workflows_protocol,
            calendar_protocol=calendar_protocol,
            watchlists_protocol=watchlists_protocol,
            writing_protocol=writing_protocol,
            buffer_handler=buffer_handler,
            poll_interval=poll_interval,
        )

    @property
    def bridge(self) -> LogsShellHostBridge:
        return self._bridge

    @property
    def home_protocol(self) -> HomeProtocolHandler | None:
        return self._home_protocol

    @property
    def acp_protocol(self) -> ACPProtocolHandler | None:
        return self._acp_protocol

    @property
    def plugins_protocol(self) -> PluginsProtocolHandler | None:
        return self._plugins_protocol

    @property
    def kanban_protocol(self) -> KanbanProtocolHostHandler | None:
        return self._kanban_protocol

    @property
    def schedules_protocol(self) -> SchedulesProtocolHostHandler | None:
        return self._schedules_protocol

    @property
    def workflows_protocol(self) -> WorkflowsProtocolHostHandler | None:
        return self._workflows_protocol

    @property
    def calendar_protocol(self) -> CalendarProtocolHostHandler | None:
        return self._calendar_protocol

    @property
    def watchlists_protocol(self) -> WatchlistsProtocolHostHandler | None:
        return self._watchlists_protocol

    @property
    def writing_protocol(self) -> WritingProtocolHostHandler | None:
        return self._writing_protocol

    @property
    def route_guard(self) -> ConsoleShellRouteGuard:
        return self._route_guard

    async def return_to_shell(
        self,
        handoff_id: str,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> None:
        """Notify the parent shell that Textual released the terminal (ADR-385 Rule 3)."""
        await self._bridge.send_handoff_returned(
            handoff_id,
            return_destination,
            late_keys=late_keys,
            reason=reason,
        )

    async def start(self) -> None:
        """Authenticate against the parent shell and attach Q6 Console + Logs push publishing."""
        if self._started:
            return
        existing_control = getattr(self._app, "served_canvas_control", None)
        if existing_control is not None and existing_control is not self._bridge.client:
            raise RuntimeError(
                "served_canvas_control is already attached to another client"
            )
        try:
            await self._bridge.start()
            self._app.served_canvas_control = self._bridge.client
            if not self._installed_route_guard:
                self._previous_route_guard = getattr(
                    self._app, "_shell_route_guard", _MISSING
                )
                self._installed_route_guard = True
            self._app._shell_route_guard = self._route_guard

            if self._buffer_handler is not None:
                self._bridge.bind_buffer_handler(self._buffer_handler)

            if self._kanban_protocol is not None and self._kanban_unsubscribe is None:
                kanban_proto = self._kanban_protocol

                def _on_kanban_changed(snapshot: KanbanViewSnapshot) -> None:
                    with contextlib.suppress(Exception):
                        payload = kanban_proto.changed_event_from_snapshot(snapshot)
                        self._bridge.publish_kanban_changed(
                            KanbanChangedEvent(
                                revision=payload["revision"],
                                active_board_key=payload["active_board_key"],
                                board_count=payload["board_count"],
                                column_count=payload["column_count"],
                                visible_card_count=payload["visible_card_count"],
                                read_only=payload["read_only"],
                            )
                        )

                self._kanban_unsubscribe = kanban_proto.service.subscribe(
                    _on_kanban_changed
                )

            if (
                self._schedules_protocol is not None
                and self._schedules_unsubscribe is None
            ):
                schedules_proto = self._schedules_protocol

                def _on_schedules_changed(snapshot: SchedulesViewSnapshot) -> None:
                    with contextlib.suppress(Exception):
                        payload = schedules_proto.changed_event_from_snapshot(snapshot)
                        self._bridge.publish_schedules_changed(
                            SchedulesChangedEvent(
                                revision=payload["revision"],
                                view=payload["view"],
                                active_count=payload["active_count"],
                                unread_results_count=payload["unread_results_count"],
                                open_conflicts_count=payload["open_conflicts_count"],
                                liveness_state=payload["liveness_state"],
                            )
                        )

                self._schedules_unsubscribe = schedules_proto.service.subscribe(
                    _on_schedules_changed
                )

            if (
                self._workflows_protocol is not None
                and self._workflows_unsubscribe is None
            ):
                workflows_proto = self._workflows_protocol

                def _on_workflows_changed(snapshot: WorkflowsViewSnapshot) -> None:
                    with contextlib.suppress(Exception):
                        payload = workflows_proto.changed_event_from_snapshot(snapshot)
                        self._bridge.publish_workflows_changed(
                            WorkflowsChangedEvent(
                                revision=payload["revision"],
                                view=payload["view"],
                                total_workflows_count=payload["total_workflows_count"],
                                issue_count=payload["issue_count"],
                                draft_status=payload["draft_status"],
                                run_state=payload["run_state"],
                            )
                        )

                self._workflows_unsubscribe = workflows_proto.service.subscribe(
                    _on_workflows_changed
                )

            if (
                self._calendar_protocol is not None
                and self._calendar_unsubscribe is None
            ):
                calendar_proto = self._calendar_protocol

                def _on_calendar_changed(note: CalendarChangeNotification) -> None:
                    with contextlib.suppress(Exception):
                        self._bridge.publish_calendar_changed(
                            CalendarChangedEvent.from_notification(note)
                        )

                self._calendar_unsubscribe = calendar_proto.service.subscribe(
                    _on_calendar_changed
                )

            if (
                self._watchlists_protocol is not None
                and self._watchlists_unsubscribe is None
            ):
                watchlists_proto = self._watchlists_protocol

                def _on_watchlists_changed(
                    note: WatchlistsChangeNotification,
                ) -> None:
                    with contextlib.suppress(Exception):
                        self._bridge.publish_watchlists_changed(
                            WatchlistsChangedEvent.from_notification(note)
                        )

                self._watchlists_unsubscribe = watchlists_proto.service.subscribe(
                    _on_watchlists_changed
                )

            if (
                self._writing_protocol is not None
                and self._writing_unsubscribe is None
            ):
                writing_proto = self._writing_protocol

                def _on_writing_changed(note: WritingChangeNotification) -> None:
                    with contextlib.suppress(Exception):
                        self._bridge.publish_writing_changed(
                            WritingChangedEvent.from_notification(note)
                        )

                self._writing_unsubscribe = writing_proto.service.subscribe(
                    _on_writing_changed
                )

            def _projection_source() -> Any:
                runtime = getattr(self._app, "console_runtime", None)
                if runtime is None:
                    return None
                ensure = getattr(runtime, "ensure_remote_projection", None)
                if callable(ensure):
                    return ensure(self._bridge.client.host_identity)
                return getattr(runtime, "_remote_projection", None)

            self._publisher.attach(projection_source=_projection_source)
            self._started = True
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Detach Q6 relay publishing, restore app state, release flipped routes, and close."""
        self._started = False
        unsub_kanban = self._kanban_unsubscribe
        self._kanban_unsubscribe = None
        if callable(unsub_kanban):
            with contextlib.suppress(Exception):
                unsub_kanban()
        unsub_schedules = self._schedules_unsubscribe
        self._schedules_unsubscribe = None
        if callable(unsub_schedules):
            with contextlib.suppress(Exception):
                unsub_schedules()
        unsub_workflows = self._workflows_unsubscribe
        self._workflows_unsubscribe = None
        if callable(unsub_workflows):
            with contextlib.suppress(Exception):
                unsub_workflows()
        unsub_calendar = self._calendar_unsubscribe
        self._calendar_unsubscribe = None
        if callable(unsub_calendar):
            with contextlib.suppress(Exception):
                unsub_calendar()
        unsub_watchlists = self._watchlists_unsubscribe
        self._watchlists_unsubscribe = None
        if callable(unsub_watchlists):
            with contextlib.suppress(Exception):
                unsub_watchlists()
        unsub_writing = self._writing_unsubscribe
        self._writing_unsubscribe = None
        if callable(unsub_writing):
            with contextlib.suppress(Exception):
                unsub_writing()
        try:
            self._route_guard.release_all()
            if self._installed_route_guard:
                self._installed_route_guard = False
                if getattr(self._app, "_shell_route_guard", _MISSING) is self._route_guard:
                    if self._previous_route_guard is _MISSING:
                        with contextlib.suppress(AttributeError):
                            delattr(self._app, "_shell_route_guard")
                    else:
                        self._app._shell_route_guard = self._previous_route_guard
                self._previous_route_guard = _MISSING
            try:
                await self._publisher.aclose()
            finally:
                if getattr(self._app, "served_canvas_control", None) is self._bridge.client:
                    self._app.served_canvas_control = None
        finally:
            await self._bridge.close()


def _resolve_app_logs_service(app: Any) -> Any:
    """Resolve the app-owned ``LogsViewService`` or fall back to an empty instance."""
    from tldw_chatbook.Utils.logs_service import LogsViewService

    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    candidate = getattr(platform, "logs_service", None) if platform is not None else None
    if isinstance(candidate, LogsViewService):
        return candidate
    return LogsViewService()


def _resolve_app_home_service(app: Any) -> HomeViewService | None:
    """Resolve an app-owned ``HomeViewService`` when registered, else ``None``."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "home_service", None) if services is not None else None,
        getattr(platform, "home_service", None) if platform is not None else None,
        getattr(app, "home_view_service", None),
    ):
        if isinstance(candidate, HomeViewService):
            return candidate
    return None


def _resolve_app_acp_service(app: Any) -> ACPViewService | None:
    """Resolve an app-owned ``ACPViewService`` when registered, else ``None``."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "acp_service", None) if services is not None else None,
        getattr(platform, "acp_service", None) if platform is not None else None,
        getattr(app, "acp_view_service", None),
    ):
        if isinstance(candidate, ACPViewService):
            return candidate
    return None


def _resolve_app_plugins_service(app: Any) -> PluginsViewService | None:
    """Resolve an app-owned ``PluginsViewService`` without eagerly starting plugin authority."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "plugins_service", None) if services is not None else None,
        getattr(platform, "plugins_service", None) if platform is not None else None,
        getattr(app, "plugins_view_service", None),
    ):
        if isinstance(candidate, PluginsViewService):
            return candidate
    return None


def _resolve_app_kanban_service(app: Any) -> KanbanViewService | None:
    """Resolve an app-owned ``KanbanViewService`` without eagerly opening Kanban SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "kanban_service", None) if services is not None else None,
        getattr(platform, "kanban_service", None) if platform is not None else None,
        getattr(app, "kanban_view_service", None),
    ):
        if isinstance(candidate, KanbanViewService):
            return candidate
    return None


def _resolve_app_schedules_service(app: Any) -> SchedulesViewService | None:
    """Resolve an app-owned ``SchedulesViewService`` without eagerly opening Scheduling SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "schedules_service", None) if services is not None else None,
        getattr(platform, "schedules_service", None) if platform is not None else None,
        getattr(app, "schedules_view_service", None),
    ):
        if isinstance(candidate, SchedulesViewService):
            return candidate
    return None


def _resolve_app_workflows_service(app: Any) -> WorkflowsViewService | None:
    """Resolve an app-owned ``WorkflowsViewService`` without eagerly opening Workflows SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "workflows_service", None) if services is not None else None,
        getattr(platform, "workflows_service", None) if platform is not None else None,
        getattr(app, "workflows_view_service", None),
    ):
        if isinstance(candidate, WorkflowsViewService):
            return candidate
    return None


def _resolve_app_calendar_service(app: Any) -> CalendarWorkbenchService | None:
    """Resolve an app-owned ``CalendarWorkbenchService`` without eagerly opening Calendar SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "calendar_workbench_service", None)
        if services is not None
        else None,
        getattr(services, "calendar_service", None) if services is not None else None,
        getattr(platform, "calendar_workbench_service", None)
        if platform is not None
        else None,
        getattr(platform, "calendar_service", None) if platform is not None else None,
        getattr(app, "calendar_workbench_service", None),
        getattr(app, "calendar_view_service", None),
    ):
        if isinstance(candidate, CalendarWorkbenchService):
            return candidate
    return None


def _resolve_app_watchlists_service(app: Any) -> WatchlistsViewService | None:
    """Resolve an app-owned ``WatchlistsViewService`` without eagerly opening Watchlists SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "watchlists_view_service", None)
        if services is not None
        else None,
        getattr(services, "watchlists_service", None)
        if services is not None
        else None,
        getattr(platform, "watchlists_view_service", None)
        if platform is not None
        else None,
        getattr(platform, "watchlists_service", None)
        if platform is not None
        else None,
        getattr(app, "watchlists_view_service", None),
        getattr(app, "watchlists_service", None),
    ):
        if isinstance(candidate, WatchlistsViewService):
            return candidate
    return None


def _resolve_app_writing_service(app: Any) -> WritingViewService | None:
    """Resolve an app-owned ``WritingViewService`` without eagerly opening Writing SQLite."""
    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    for candidate in (
        getattr(services, "writing_view_service", None)
        if services is not None
        else None,
        getattr(services, "writing_service", None)
        if services is not None
        else None,
        getattr(platform, "writing_view_service", None)
        if platform is not None
        else None,
        getattr(platform, "writing_service", None)
        if platform is not None
        else None,
        getattr(app, "writing_view_service", None),
        getattr(app, "writing_service", None),
    ):
        if isinstance(candidate, WritingViewService):
            return candidate
    return None


class AppTerminalHandoffController:
    """Coordinates real Textual suspend/resume handoff with ``tldw-shell`` (ADR-385 Rule 3).

    Holds Textual inside :func:`suspend_textual_host_for_shell` whenever the
    external Ratatui shell owns the terminal, resumes Textual + navigates via
    ``handle_screen_navigation(NavigateToScreen(destination))`` on
    ``shell.handoff.request``, and re-enters ``suspend_textual_host_for_shell``
    *before* emitting ``shell.handoff.returned`` when the user navigates back
    to a shell-owned route.
    """

    def __init__(
        self,
        app: Any,
        route_guard: ConsoleShellRouteGuard,
    ) -> None:
        self._app = app
        self._route_guard = route_guard
        self._adapter: AppConsoleShellBridge | None = None
        self._hold_task: asyncio.Task[None] | None = None
        self._show_requested = asyncio.Event()
        self._return_requested = asyncio.Event()
        self._hidden_ready = asyncio.Event()
        self._shown_ready = asyncio.Event()
        self._active_handoff_id: str | None = None
        self._is_shown = False
        self._closed = False
        self._hold_error: BaseException | None = None

    @staticmethod
    def can_support_handoff(app: Any) -> bool:
        """Return ``True`` only when ``app`` has real suspend + navigation support."""
        driver = getattr(app, "_driver", None)
        if driver is not None and not getattr(driver, "can_suspend", True):
            return False
        if callable(getattr(app, "_enter_shell_handoff", None)):
            return True
        return (
            callable(getattr(app, "suspend", None))
            and callable(getattr(app, "batch_update", None))
            and callable(getattr(app, "handle_screen_navigation", None))
        )

    @property
    def is_shown(self) -> bool:
        return self._is_shown

    @property
    def active_handoff_id(self) -> str | None:
        return self._active_handoff_id

    def attach_adapter(self, adapter: AppConsoleShellBridge) -> None:
        self._adapter = adapter

    async def start_hidden_hold(self) -> None:
        """Enter ``suspend_textual_host_for_shell`` and wait until Textual is suspended."""
        if self._hold_task is not None or self._closed:
            return
        self._hidden_ready.clear()
        self._hold_error = None
        self._hold_task = asyncio.create_task(
            self._hold_loop(), name="external-shell-hidden-hold"
        )
        await self._hidden_ready.wait()
        if self._hold_error is not None:
            err = self._hold_error
            self._hold_error = None
            raise err

    async def _hold_loop(self) -> None:
        try:
            while not self._closed:
                self._show_requested.clear()
                async with suspend_textual_host_for_shell(self._app):
                    self._is_shown = False
                    self._hidden_ready.set()
                    await self._show_requested.wait()
                    if self._closed:
                        return
                # Textual has resumed application mode after exiting suspend_textual_host_for_shell.
                self._is_shown = True
                self._return_requested.clear()
                self._shown_ready.set()
                await self._return_requested.wait()
                self._shown_ready.clear()
                self._hidden_ready.clear()
        except asyncio.CancelledError:
            self._is_shown = False
            raise
        except BaseException as exc:  # noqa: BLE001
            self._is_shown = False
            self._hold_error = exc
            self._hidden_ready.set()
            self._shown_ready.set()

    async def handle_handoff(
        self,
        handoff_id: str,
        destination: str,
        late_keys: list[str],
    ) -> tuple[bool, str | None]:
        """Accept ``shell.handoff.request``, resume Textual, and navigate to ``destination``."""
        driver = getattr(self._app, "_driver", None)
        if driver is not None and not getattr(driver, "can_suspend", True):
            return False, "driver_cannot_suspend"
        if self._route_guard.owns_route(destination):
            return False, "already_owned_by_shell"
        if self._active_handoff_id is not None or self._is_shown:
            return False, "handoff_already_active"

        custom_hook = getattr(self._app, "_enter_shell_handoff", None)
        if callable(custom_hook):
            outcome = custom_hook(handoff_id, destination, late_keys)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if isinstance(outcome, tuple) and len(outcome) == 2:
                accepted = bool(outcome[0])
                reason = outcome[1] if isinstance(outcome[1], str) else None
                if accepted:
                    self._active_handoff_id = handoff_id
                    self._is_shown = True
                return accepted, reason
            accepted = bool(outcome)
            if accepted:
                self._active_handoff_id = handoff_id
                self._is_shown = True
            return accepted, None

        if self._hold_task is None or self._hold_task.done():
            return False, "handoff_unavailable"

        nav = getattr(self._app, "handle_screen_navigation", None)
        if not callable(nav):
            return False, "handoff_unavailable"

        self._active_handoff_id = handoff_id
        self._shown_ready.clear()
        self._show_requested.set()
        try:
            await self._shown_ready.wait()
            if self._hold_error is not None or not self._is_shown:
                self._active_handoff_id = None
                return False, "handoff_resume_failed"

            result = nav(NavigateToScreen(destination))
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            self._active_handoff_id = None
            if self._is_shown and self._hold_task is not None and not self._hold_task.done():
                self._return_requested.set()
            raise
        except Exception:  # noqa: BLE001 -- re-suspend Textual if navigation fails
            self._active_handoff_id = None
            self._hidden_ready.clear()
            self._return_requested.set()
            await self._hidden_ready.wait()
            if self._hold_error is not None:
                err = self._hold_error
                self._hold_error = None
                # Textual failed to re-suspend: close control channel so parent shell
                # exits fail-closed instead of reclaiming stdin alongside Textual.
                if self._adapter is not None:
                    await self._adapter.close()
                raise RuntimeError(
                    "failed to re-suspend Textual after navigation failure"
                ) from err
            return False, "navigation_failed"
        return True, None

    async def return_to_shell(
        self,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> bool:
        """Re-suspend Textual FIRST (ADR-385 Rule 3), then emit ``shell.handoff.returned``."""
        handoff_id = self._active_handoff_id
        if handoff_id is None or not self._is_shown:
            return False
        self._active_handoff_id = None
        if self._hold_task is not None and not self._hold_task.done():
            self._hidden_ready.clear()
            self._return_requested.set()
            await self._hidden_ready.wait()
            if self._hold_error is not None:
                err = self._hold_error
                self._hold_error = None
                # Do NOT emit shell.handoff.returned while Textual failed to release terminal.
                if self._adapter is not None:
                    await self._adapter.close()
                raise RuntimeError(
                    "failed to re-suspend Textual before returning to shell"
                ) from err
        else:
            self._is_shown = False

        if self._adapter is not None:
            await self._adapter.return_to_shell(
                handoff_id,
                return_destination,
                late_keys=late_keys,
                reason=reason,
            )
        return True

    async def maybe_return_for_navigation(self, screen_name: str) -> bool:
        """Intercept Textual navigation to a shell-owned route during an active handoff."""
        if not self._is_shown or self._active_handoff_id is None:
            return False
        if not self._route_guard.owns_route(screen_name):
            return False
        canonical = _canonicalize_route(screen_name)
        return_dest = "console" if canonical == "chat" else canonical
        return await self.return_to_shell(
            return_dest, reason="user_switched_destination"
        )

    async def aclose(self) -> None:
        self._closed = True
        self._active_handoff_id = None
        self._show_requested.set()
        self._return_requested.set()
        task = self._hold_task
        self._hold_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._is_shown = False


def start_external_shell_host(
    app: Any,
    *,
    after_refresh: bool = False,
) -> bool:
    """Start the opt-in ``AppConsoleShellBridge`` captured during ``TldwCli.__init__``."""
    launch_env = getattr(app, "_external_shell_launch_env", None)
    if not isinstance(launch_env, Mapping):
        return False
    # Consume and clear the captured launch dict immediately so secrets never linger.
    app._external_shell_launch_env = None
    if getattr(app, "_external_shell_start_task", None) is not None:
        return True

    from tldw_chatbook.Canvas.profiles import (
        load_application_profile_snapshot,
        runtime_snapshot_id,
    )

    existing_guard = getattr(app, "_shell_route_guard", None)
    route_guard = (
        existing_guard
        if isinstance(existing_guard, ConsoleShellRouteGuard)
        else ConsoleShellRouteGuard.from_environment(launch_env)
    )

    def _on_shutdown() -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                served_console_app._retire_after_control_loss(app),
                name="external-shell-shutdown",
            )
        except RuntimeError:
            exit_fn = getattr(app, "exit", None)
            if callable(exit_fn):
                exit_fn()

    handoff_controller: AppTerminalHandoffController | None = None
    on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None
    if AppTerminalHandoffController.can_support_handoff(app):
        handoff_controller = AppTerminalHandoffController(app, route_guard)
        on_handoff = handoff_controller.handle_handoff

    adapter: AppConsoleShellBridge | None = None
    try:
        snapshot = getattr(app, "_canvas_profile_snapshot", None)
        if snapshot is None:
            snapshot = load_application_profile_snapshot()
            app._canvas_profile_snapshot = snapshot
        snap_id = runtime_snapshot_id(snapshot)

        adapter = AppConsoleShellBridge.from_environment(
            app,
            dict(launch_env),
            logs_service=_resolve_app_logs_service(app),
            runtime_snapshot_id=snap_id,
            home_service=_resolve_app_home_service(app),
            acp_service=_resolve_app_acp_service(app),
            plugins_service=_resolve_app_plugins_service(app),
            kanban_service=_resolve_app_kanban_service(app),
            schedules_service=_resolve_app_schedules_service(app),
            workflows_service=_resolve_app_workflows_service(app),
            calendar_service=_resolve_app_calendar_service(app),
            watchlists_service=_resolve_app_watchlists_service(app),
            writing_service=_resolve_app_writing_service(app),
            buffer_handler=getattr(app, "_persistent_log_handler", None),
            route_guard=route_guard,
            on_shutdown=_on_shutdown,
            on_handoff=on_handoff,
            scrub_environment=True,
        )
    except (ControlProtocolError, ValueError, RuntimeError, OSError):
        adapter = None

    if adapter is None:
        app._external_shell_handoff = None
        app._external_shell_lifetime_task = asyncio.create_task(
            served_console_app._retire_after_control_loss(app),
            name="external-shell-unavailable",
        )
        return True

    app._external_shell_bridge = adapter
    if handoff_controller is not None:
        handoff_controller.attach_adapter(adapter)
        app._external_shell_handoff = handoff_controller
    else:
        app._external_shell_handoff = None

    async def _run_start() -> None:
        if after_refresh:
            refreshed: asyncio.Future[BaseException | None] = (
                asyncio.get_running_loop().create_future()
            )

            def _done(error: BaseException | None = None) -> None:
                if not refreshed.done():
                    refreshed.set_result(error)

            def _register() -> None:
                if refreshed.done():
                    return
                try:
                    screen = getattr(app, "screen", None)
                    if screen is None or not screen.call_after_refresh(_done):
                        _done(None)
                except Exception as err:  # noqa: BLE001
                    _done(err)

            call_next = getattr(app, "call_next", None)
            if callable(call_next):
                call_next(_register)
                error = await refreshed
                if error is not None:
                    raise error
        if getattr(app, "_shutting_down", False) or getattr(app, "_exit", False):
            raise asyncio.CancelledError
        if (
            handoff_controller is not None
            and not callable(getattr(app, "_enter_shell_handoff", None))
        ):
            await handoff_controller.start_hidden_hold()
        await adapter.start()

    task = asyncio.create_task(_run_start(), name="start_external_shell_host")
    app._external_shell_start_task = task

    async def _watch_shell() -> None:
        await adapter.bridge.wait_until_done()
        if (
            getattr(app, "_external_shell_bridge", None) is adapter
            and not getattr(app, "_shutting_down", False)
            and not getattr(app, "_exit", False)
        ):
            await served_console_app._retire_after_control_loss(app)

    def _observe(completed: asyncio.Task[None]) -> None:
        if (
            getattr(app, "_external_shell_bridge", None) is not adapter
            or getattr(app, "_shutting_down", False)
            or getattr(app, "_exit", False)
        ):
            return
        try:
            completed.result()
            app._external_shell_lifetime_task = asyncio.create_task(
                _watch_shell(),
                name="external-shell-lifetime",
            )
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 -- fail-closed retirement on shell attach failure
            app._external_shell_lifetime_task = asyncio.create_task(
                served_console_app._retire_after_control_loss(app),
                name="external-shell-refused",
            )

    task.add_done_callback(_observe)
    return True


async def stop_external_shell_host(app: Any) -> None:
    """Cancel external shell background tasks, release hidden hold, and close bridge."""
    app._external_shell_launch_env = None
    lifetime = getattr(app, "_external_shell_lifetime_task", None)
    app._external_shell_lifetime_task = None
    if lifetime is not None and not lifetime.done():
        lifetime.cancel()
        await asyncio.gather(lifetime, return_exceptions=True)
    start_task = getattr(app, "_external_shell_start_task", None)
    app._external_shell_start_task = None
    if start_task is not None and not start_task.done():
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)
    handoff = getattr(app, "_external_shell_handoff", None)
    app._external_shell_handoff = None
    try:
        if handoff is not None:
            await handoff.aclose()
    finally:
        adapter = getattr(app, "_external_shell_bridge", None)
        app._external_shell_bridge = None
        if adapter is not None:
            await adapter.close()
