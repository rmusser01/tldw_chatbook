"""Opt-in standalone Console shell host for ADR-385 Step 3 loopback.

Serves ``console.snapshot``, ``console.reply_tail`` (Q6), ``console.events``,
``console.ticket``, ``console.command``, and ``console.receipt`` over
:class:`LogsShellHostBridge` using the real ``ConsoleChatStore``,
``ConsoleChatController``, ``ConsoleRuntime``, ``ConsoleRemoteProjection``,
``ConsoleRemoteCommands``, ``ConsoleRemoteReceipts``, and
``ConsoleCommandReceiptRepository`` (in-memory SQLite in ``--seed-demo`` mode,
zero profile I/O, zero Textual ``App`` instantiation).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import os
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tldw_chatbook.ACP_Interop.acp_view_service import (
    DEFAULT_ACP_SESSION_TITLE,
    ACPViewService,
)
from tldw_chatbook.ACP_Interop.protocol import ACPProtocolHandler
from tldw_chatbook.ACP_Interop.runtime_process import (
    ACPRuntimeProcessResult,
    ACPRuntimeProcessStatus,
)
from tldw_chatbook.ACP_Interop.runtime_session import ACPRuntimeSessionState
from tldw_chatbook.Calendar_Interop.calendar_scope_service import CalendarScopeService
from tldw_chatbook.Calendar_Interop.calendar_workbench_service import (
    CalendarWorkbenchService,
)
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.Calendar_Interop.protocol import (
    CalendarChangedEvent,
    CalendarProtocolHostHandler,
)
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_remote_commands import ConsoleRemoteCommands
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
from tldw_chatbook.Chat.console_remote_receipts import (
    ConsoleRemoteReceipts,
    ExpiredConsoleCommand,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.Workflows_DB import WorkflowsDB
from tldw_chatbook.DB.console_command_receipts import ConsoleCommandReceiptRepository
from tldw_chatbook.Home.dashboard_state import (
    HOME_RESUME_KIND_CONVERSATION,
    HomeActiveWorkItem,
    HomeDashboardInput,
)
from tldw_chatbook.Home.home_view_service import HomeViewService
from tldw_chatbook.Home.protocol import HomeProtocolHandler
from tldw_chatbook.Kanban_Interop.kanban_view_service import KanbanViewService
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.Kanban_Interop.protocol import (
    KanbanChangedEvent,
    KanbanProtocolHostHandler,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    _CONTROL_ENV_KEYS,
    LogsShellHostBridge,
    _build_demo_logs_service,
)
from tldw_chatbook.Notifications.client_notifications_db import ClientNotificationsDB
from tldw_chatbook.Plugins.plugins_view_service import PluginsViewService
from tldw_chatbook.Plugins.protocol import PluginsChangedEvent, PluginsProtocolHandler
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.protocol import (
    SchedulesChangedEvent,
    SchedulesProtocolHostHandler,
)
from tldw_chatbook.Scheduling.scheduler_heartbeat import SchedulerHeartbeat
from tldw_chatbook.Scheduling.schedules_view_service import SchedulesViewService
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService
from tldw_chatbook.Subscriptions.protocol import (
    WatchlistsChangedEvent,
    WatchlistsProtocolHostHandler,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Subscriptions.watchlist_scope_service import WatchlistScopeService
from tldw_chatbook.Subscriptions.watchlists_view_service import WatchlistsViewService
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.protocol import (
    WorkflowsChangedEvent,
    WorkflowsProtocolHostHandler,
)
from tldw_chatbook.Workflows.workflows_view_service import WorkflowsViewService
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.protocol import (
    WritingChangedEvent,
    WritingProtocolHostHandler,
)
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService
from tldw_chatbook.Writing_Interop.writing_view_service import WritingViewService


class _DemoConsoleCommands(ConsoleRemoteCommands):
    """In-memory demo command executor for zero-profile loopback tests.

    Validates host identity, session incarnation, and all five native
    ``expected_revisions`` via the real ``ConsoleRemoteCommands`` checks, then
    appends the user prompt and streams a deterministic UTF-8 reply in chunks
    so Q6 ``console.changed`` + ``console.reply_tail`` are exercised end to end.
    """

    def __init__(
        self,
        runtime: ConsoleRuntime,
        host_identity: ConsoleHostIdentity,
    ) -> None:
        super().__init__(runtime, host_identity)
        self._stream_tasks: set[asyncio.Task[None]] = set()

    async def send(
        self,
        target: ConsoleTarget,
        text: str,
        command_id: str,
        *,
        expected_revisions: dict[str, int],
    ) -> str:
        store, _controller, session = self._resolve(target)
        if target.handle_id is not None or target.round_id is not None:
            raise ValueError("Send requires a chat target.")
        self._revisions(session, expected_revisions)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Send text must be a non-empty string.")
        store.append_message(session.id, role=ConsoleMessageRole.USER, content=text)
        reply = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        store.append_stream_chunk(reply.id, "Echo — ")

        async def _stream_reply() -> None:
            for chunk in (f"{text} ", "🌍 [ok]"):
                await asyncio.sleep(0.05)
                store.append_stream_chunk(reply.id, chunk)
            store.finish_stream_message(reply.id)

        task = asyncio.create_task(_stream_reply())
        self._stream_tasks.add(task)
        task.add_done_callback(self._stream_tasks.discard)
        return command_id

    async def aclose(self) -> None:
        pending = list(self._stream_tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._stream_tasks.clear()


class DemoConsoleHost:
    """In-memory ADR-244 + ADR-385 Q6 Console authority wired for loopback testing."""

    def __init__(
        self,
        host_identity: ConsoleHostIdentity,
        *,
        seed_demo: bool = True,
    ) -> None:
        self.host_identity = host_identity
        self.store = ConsoleChatStore()
        self.session = self.store.create_session(title="Live Console Chat")
        self.store.active_session_id = self.session.id
        self.controller = ConsoleChatController(
            store=self.store, provider_gateway=None
        )
        self.runtime = ConsoleRuntime(SimpleNamespace())  # type: ignore[arg-type]
        self.runtime._chat_store = self.store
        self.runtime._chat_controller = self.controller
        self.events = ConsoleEventBuffer(limit=128)
        self.projection = ConsoleRemoteProjection(
            self.runtime, host_identity, self.events
        )
        self.runtime._remote_projection = self.projection
        self._db = AgentRunsDB(":memory:", "shell-demo", reconcile_on_init=False)
        try:
            self._repo = ConsoleCommandReceiptRepository(self._db)
            self.commands = _DemoConsoleCommands(self.runtime, host_identity)
            self.receipts = ConsoleRemoteReceipts(
                self.commands, self._repo, host_identity
            )
            self.runtime._remote_receipts = self.receipts
            self.seed_message_id: str | None = None
            if seed_demo:
                self.store.append_message(
                    self.session.id,
                    role=ConsoleMessageRole.USER,
                    content="Hello from demo seed",
                )
                assistant_msg = self.store.append_message(
                    self.session.id,
                    role=ConsoleMessageRole.ASSISTANT,
                    content="",
                )
                self.store.append_stream_chunk(assistant_msg.id, "Initial — ")
                self.seed_message_id = assistant_msg.id
        except BaseException:
            with contextlib.suppress(Exception):
                self.projection.close()
            with contextlib.suppress(Exception):
                self.events.close()
            with contextlib.suppress(Exception):
                self._db.close()
            raise

    async def handle_control_message(self, request: ControlMessage) -> ControlMessage:
        """Dispatch ``console.*`` RPCs with the exact wire contract of ``served_console_app``."""
        reply_type = request.message_type.removesuffix(".request") + ".response"

        def reply(payload: dict[str, Any]) -> ControlMessage:
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                reply_type,
                request.request_id,
                None,
                payload,
            )

        data = request.payload.get("request")
        if not isinstance(data, Mapping):
            raise ControlProtocolError("invalid_console_request")

        try:
            if request.message_type == "console.snapshot.request":
                if set(data) - {"target", "cursor", "limit", "receipt_cursor"}:
                    raise ValueError("Unexpected snapshot fields.")
                target = (
                    ConsoleTarget.model_validate(data["target"])
                    if data.get("target") is not None
                    else None
                )
                snapshot = self.projection.snapshot(
                    target,
                    cursor=data.get("cursor"),
                    limit=data.get("limit", 50),
                    receipt_cursor=data.get("receipt_cursor"),
                )
                snapshot["execution_admitted"] = True
                return reply({"snapshot": snapshot})

            if request.message_type == "console.reply_tail.request":
                allowed = {
                    "target",
                    "message_id",
                    "after_offset",
                    "max_chars",
                    "expected_prefix_sha256",
                }
                if set(data) - allowed or not {"target", "message_id"} <= set(data):
                    raise ValueError("Unexpected reply tail fields.")
                target = ConsoleTarget.model_validate(data["target"])
                tail_kwargs: dict[str, Any] = {}
                for field in ("after_offset", "max_chars", "expected_prefix_sha256"):
                    if field in data:
                        tail_kwargs[field] = data[field]
                tail = self.projection.read_reply_tail(
                    target, data["message_id"], **tail_kwargs
                )
                return reply({"tail": tail})

            if request.message_type == "console.events.request":
                def _serialize_batch(after_sequence: int) -> dict[str, Any]:
                    ev_batch = self.projection.subscribe(after_sequence)
                    return {
                        "sequence": ev_batch.sequence,
                        "reset_required": ev_batch.reset_required,
                        "events": list(ev_batch.events),
                    }

                operation = data.get("operation", "read")
                if operation == "read" and set(data) <= {"operation", "after_sequence"}:
                    return reply(
                        {"batch": _serialize_batch(data.get("after_sequence", 0))}
                    )
                if operation in {"register", "disconnect"} and set(data) == {
                    "operation",
                    "client_id",
                }:
                    method = (
                        self.projection.register_client
                        if operation == "register"
                        else self.projection.disconnect_client
                    )
                    method(data["client_id"])
                elif operation == "acknowledge" and set(data) == {
                    "operation",
                    "sequence",
                }:
                    self.projection.acknowledge_snapshot(data["sequence"])
                elif operation == "answerable" and set(data) == {
                    "operation",
                    "client_id",
                    "target",
                    "answerable",
                }:
                    self.projection.set_answerable(
                        data["client_id"],
                        ConsoleTarget.model_validate(data["target"]),
                        answerable=data["answerable"],
                    )
                else:
                    raise ValueError("Invalid Console subscription operation.")
                return reply(
                    {"batch": _serialize_batch(self.projection.events.sequence)}
                )

            if request.message_type == "console.ticket.request":
                if set(data) != {"action", "target", "payload"} or not isinstance(
                    data["payload"], dict
                ):
                    raise ValueError("Unexpected ticket fields.")
                target_raw = data["target"]
                if not isinstance(target_raw, Mapping):
                    raise ValueError("Invalid target.")
                parsed_target: ConsoleHostIdentity | ConsoleTarget = (
                    ConsoleTarget.model_validate(target_raw)
                    if "session_id" in target_raw
                    else ConsoleHostIdentity.model_validate(target_raw)
                )
                ticket = self.receipts.issue(
                    data["action"], parsed_target, dict(data["payload"])
                )
                return reply(
                    {
                        "ticket": {
                            "token": ticket.token,
                            "command_id": ticket.command_id,
                        }
                    }
                )

            if request.message_type == "console.command.request":
                if set(data) != {"ticket", "payload"} or not isinstance(
                    data["payload"], dict
                ):
                    raise ValueError("Unexpected command fields.")
                receipt = await self.receipts.submit(
                    data["ticket"], dict(data["payload"])
                )
                return reply(
                    {
                        "receipt": dict(
                            receipt.public(),
                            payload_fingerprint=receipt.payload_fingerprint,
                        )
                    }
                )

            if request.message_type == "console.receipt.request":
                if set(data) != {"command_id"} or not isinstance(
                    data["command_id"], str
                ):
                    raise ValueError("Unexpected receipt fields.")
                receipt = self.receipts.query(data["command_id"])
                return reply(
                    {
                        "receipt": (
                            dict(
                                receipt.public(),
                                payload_fingerprint=receipt.payload_fingerprint,
                            )
                            if receipt is not None
                            else None
                        )
                    }
                )

            raise ControlProtocolError("authority_unavailable")
        except ExpiredConsoleCommand as error:
            raise ControlProtocolError("command_expired") from error
        except (ValueError, TypeError, KeyError) as error:
            raise ControlProtocolError("invalid_console_request") from error
        except (RuntimeError, PermissionError) as error:
            raise ControlProtocolError("authority_unavailable") from error

    async def aclose(self) -> None:
        try:
            with contextlib.suppress(Exception):
                self.projection.close()
            with contextlib.suppress(Exception):
                self.events.close()
            await self.commands.aclose()
        finally:
            self._db.close()


_SUPPORTED_FLIPPED_ROUTES: frozenset[str] = frozenset(
    {
        "home",
        "chat",
        "logs",
        "acp",
        "plugins",
        "kanban",
        "schedules",
        "workflows",
        "calendar",
        "watchlists_collections",
        "writing",
    }
)
_ENV_FLIPPED_ROUTES = "CHATBOOK_SHELL_FLIPPED_ROUTES"
_SHELL_LAUNCH_MARKERS: tuple[str, ...] = (
    "CHATBOOK_SHELL_PID",
    "CHATBOOK_SHELL_FLIPPED_ROUTES",
    "CHATBOOK_SHELL_START_HIDDEN",
)
_MISSING = object()


def _canonicalize_route(route_id: str) -> str:
    """Normalize route/destination aliases to canonical ADR-385 route ids."""
    normalized = str(route_id).strip().lower()
    if normalized in {"console", "coding"}:
        return "chat"
    if normalized in {"watchlists", "subscriptions", "subscription"}:
        return "watchlists_collections"
    return normalized


def is_external_shell_launch(environment: Mapping[str, str]) -> bool:
    """Return ``True`` when launched as an opt-in child of ``tldw-shell``.

    Strictly isolated from ``textual-serve`` (``CHATBOOK_SERVED_CHILD`` always
    keeps served mode) and native launches (requires both control channel vars
    and an explicit shell launch marker).
    """
    if "CHATBOOK_SERVED_CHILD" in environment:
        return False
    has_control = any(key in environment for key in _CONTROL_ENV_KEYS)
    if not has_control:
        return False
    return any(bool(str(environment.get(marker, "")).strip()) for marker in _SHELL_LAUNCH_MARKERS)


def capture_external_shell_launch(
    app: Any,
    environment: Mapping[str, str],
) -> bool:
    """Detect an external ``tldw-shell`` launch, scrub secrets, and arm route guard.

    Called early in ``TldwCli.__init__`` (ADR-385 Rules 4, 5, and 6) before any
    tool, hook, or MCP subprocess can inherit ``CHATBOOK_CANVAS_CONTROL_*``.
    Returns ``True`` when external shell mode is active (so ``TldwCli`` skips
    its ``textual-serve`` control branch).
    """
    if not is_external_shell_launch(environment):
        app._external_shell_launch_env = None
        app._external_shell_bridge = None
        return False

    snapshot = {
        key: environment[key]
        for key in (*_CONTROL_ENV_KEYS, _ENV_FLIPPED_ROUTES)
        if key in environment
    }
    if isinstance(environment, MutableMapping):
        for key in (*_CONTROL_ENV_KEYS, _ENV_FLIPPED_ROUTES):
            environment.pop(key, None)

    app._external_shell_launch_env = snapshot
    app._external_shell_bridge = None
    app._external_shell_start_task = None
    app._external_shell_lifetime_task = None
    app._shell_route_guard = ConsoleShellRouteGuard.from_environment(snapshot)
    return True


class ConsoleShellRouteGuard:
    """ADR-385 Rule 5 one-owner route-flip policy for an external Ratatui shell.

    Tracks which canonical routes (``home``, ``chat``, ``logs``, ``acp``,
    ``plugins``, ``kanban``, ``schedules``, ``workflows``, ``calendar``) are currently owned by the parent ``tldw-shell`` process. When
    a route is flipped to the shell:
    - Its Textual screen must not be treated as the active owner.
    - For ``chat``, Textual's hidden 0.2 s Console run-poll timer must stay
      paused so a flipped Console route does not pay both hidden Textual poll
      CPU and the Ratatui client (ADR-385 Rule 5).
    - Flipping back (removing the route or calling :meth:`release_all`) restores
      Textual ownership immediately (instant rollback).
    """

    def __init__(self, flipped_routes: frozenset[str] = frozenset()) -> None:
        canonical = {_canonicalize_route(route) for route in flipped_routes}
        self._flipped_routes: set[str] = set(canonical & _SUPPORTED_FLIPPED_ROUTES)
        self._listeners: list[Callable[[frozenset[str]], None]] = []

    def add_change_listener(
        self, listener: Callable[[frozenset[str]], None]
    ) -> None:
        """Subscribe to route-ownership changes (flip, rollback, release_all)."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_change_listener(
        self, listener: Callable[[frozenset[str]], None]
    ) -> None:
        """Unsubscribe a previously registered route-ownership listener."""
        with contextlib.suppress(ValueError):
            self._listeners.remove(listener)

    def _notify_listeners(self) -> None:
        current = frozenset(self._flipped_routes)
        for listener in list(self._listeners):
            with contextlib.suppress(Exception):
                listener(current)

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str]
    ) -> ConsoleShellRouteGuard:
        """Parse ``CHATBOOK_SHELL_FLIPPED_ROUTES`` (comma-separated route or destination ids)."""
        raw = str(environment.get(_ENV_FLIPPED_ROUTES, "")).strip()
        if not raw:
            return cls()
        tokens = {
            _canonicalize_route(part)
            for part in raw.split(",")
            if part.strip()
        }
        return cls(frozenset(tokens))

    @property
    def flipped_routes(self) -> frozenset[str]:
        return frozenset(self._flipped_routes)

    def owns_route(self, route_id: str) -> bool:
        """Return ``True`` when the Ratatui shell currently owns ``route_id``."""
        return _canonicalize_route(route_id) in self._flipped_routes

    def should_suppress_textual_screen_poll(self, route_id: str) -> bool:
        """Return ``True`` when the hidden Textual screen for ``route_id`` must stop polling."""
        return self.owns_route(route_id)

    def flip_route(self, route_id: str) -> bool:
        """Flip a supported route to the Ratatui shell; returns ``False`` if unsupported."""
        canonical = _canonicalize_route(route_id)
        if canonical not in _SUPPORTED_FLIPPED_ROUTES:
            return False
        if canonical not in self._flipped_routes:
            self._flipped_routes.add(canonical)
            self._notify_listeners()
        return True

    def rollback_route(self, route_id: str) -> None:
        """Hand ``route_id`` back to Textual immediately."""
        canonical = _canonicalize_route(route_id)
        if canonical in self._flipped_routes:
            self._flipped_routes.discard(canonical)
            self._notify_listeners()

    def release_all(self) -> None:
        """Release all shell-owned routes (used on shell disconnect / rollback)."""
        if self._flipped_routes:
            self._flipped_routes.clear()
            self._notify_listeners()


def _build_demo_home_service(
    *, seed_demo: bool
) -> tuple[HomeViewService, HomeProtocolHandler, list[HomeDashboardInput]]:
    """Build an in-memory profile-free HomeViewService for standalone loopback runs."""
    fixed_now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    if seed_demo:
        initial = HomeDashboardInput(
            runtime_source="local",
            model_ready=True,
            console_ready=True,
            acp_ready=True,
            pending_approval_count=1,
            active_run_count=2,
            running_run_count=1,
            conversation_count=3,
            note_count=5,
            media_count=2,
            resume_kind=HOME_RESUME_KIND_CONVERSATION,
            resume_id="conv-42",
            resume_title="Architecture planning",
            resume_updated_at="2026-12-29T11:50:00+00:00",
            active_work_items=(
                HomeActiveWorkItem(
                    item_id="run-approval-1",
                    title="Approve repo patch",
                    status="approval_required",
                    source="Console",
                    detail_route="chat",
                    updated_at="2026-12-29T11:58:00+00:00",
                ),
                HomeActiveWorkItem(
                    item_id="run-active-2",
                    title="Index documentation",
                    status="running",
                    source="Library",
                    detail_route="library",
                    updated_at="2026-12-29T11:55:00+00:00",
                ),
            ),
        )
    else:
        initial = HomeDashboardInput(runtime_source="local", model_ready=True, console_ready=True)
    holder: list[HomeDashboardInput] = [initial]
    persisted_prefs: dict[str, bool] = {}

    def _save_pref(section_id: str, is_open: bool) -> None:
        persisted_prefs[section_id] = bool(is_open)

    service = HomeViewService(
        read_dashboard_input=lambda: holder[0],
        save_rail_preference=_save_pref,
        now_fn=lambda: fixed_now,
    )
    handler = HomeProtocolHandler(service)
    return service, handler, holder


def _build_demo_acp_service(
    *, seed_demo: bool
) -> tuple[ACPViewService, ACPProtocolHandler, dict[str, Any]]:
    """Build an in-memory profile-free ACPViewService for standalone loopback runs."""
    state_lock = threading.Lock()
    if seed_demo:
        initial_state = ACPRuntimeSessionState(
            runtime_id="local-acp-runtime",
            runtime_label="Local ACP Runtime",
            runtime_version="1.2.0",
        )
        state_box: dict[str, Any] = {
            "session": initial_state,
            "status": "configured",
            "launch_available": True,
            "stop_available": False,
            "recovery": "ACP runtime is configured.",
            "seq": 0,
        }
    else:
        state_box = {
            "session": ACPRuntimeSessionState(),
            "status": "not_configured",
            "launch_available": False,
            "stop_available": False,
            "recovery": "Configure an ACP runtime in ACP before launch.",
            "seq": 0,
        }

    def _read_session() -> ACPRuntimeSessionState:
        with state_lock:
            return state_box["session"]

    def _write_session(session: ACPRuntimeSessionState) -> None:
        with state_lock:
            state_box["session"] = session

    def _read_proc() -> dict[str, Any]:
        with state_lock:
            return {
                "status": state_box["status"],
                "launch_available": state_box["launch_available"],
                "stop_available": state_box["stop_available"],
                "recovery": state_box["recovery"],
                "command_display": "acp-agent --stdio" if seed_demo else "not configured",
            }

    def _start(*, title: str = DEFAULT_ACP_SESSION_TITLE) -> ACPRuntimeProcessResult:
        with state_lock:
            state_box["seq"] += 1
            seq = state_box["seq"]
            launched = ACPRuntimeSessionState(
                runtime_id="local-acp-runtime",
                runtime_label="Local ACP Runtime",
                runtime_version="1.2.0",
                session_id=f"acp-session-{seq:03d}",
                session_title=title,
                session_status="running",
                session_payload={
                    "pid": 4200 + seq,
                    "started_at": "2026-12-30T07:30:00+00:00",
                    "command": "acp-agent --stdio",
                },
            )
            state_box["session"] = launched
            state_box["status"] = "running"
            state_box["launch_available"] = False
            state_box["stop_available"] = True
            state_box["recovery"] = "ACP runtime is running."
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.RUNNING,
            recovery="ACP runtime is running.",
            session_state=launched,
        )

    def _stop() -> ACPRuntimeProcessResult:
        stopped_state = ACPRuntimeSessionState(
            runtime_id="local-acp-runtime",
            runtime_label="Local ACP Runtime",
            runtime_version="1.2.0",
        )
        with state_lock:
            state_box["session"] = stopped_state
            state_box["status"] = "stopped"
            state_box["launch_available"] = True
            state_box["stop_available"] = False
            state_box["recovery"] = "ACP runtime stopped."
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.STOPPED,
            recovery="ACP runtime stopped.",
            session_state=stopped_state,
        )

    service = ACPViewService(
        read_session_state=_read_session,
        read_explicit_session_state=_read_session,
        write_session_state=_write_session,
        read_process_snapshot=_read_proc,
        start_runtime_session=_start if seed_demo else None,
        stop_runtime=_stop if seed_demo else None,
    )
    handler = ACPProtocolHandler(service)
    return service, handler, state_box


def _build_demo_plugins_service(
    *, seed_demo: bool
) -> tuple[PluginsViewService, PluginsProtocolHandler, dict[str, Any]]:
    """Build an in-memory profile-free PluginsViewService for standalone loopback runs."""
    state_lock = threading.Lock()
    if seed_demo:
        installed = [
            SimpleNamespace(
                installation_id="inst-review-001",
                alias="Code Review Helper",
                effective_active=True,
                override="workspace enabled",
                activation_default=True,
                trusted=True,
                selected_components=("skill.review",),
                ready_components=("skill.review",),
                revision_digest="sha256:rev001",
                dialect="chatbook-native",
                source_id="src-official",
                origin="https://plugins.example.test/review.git",
                ref="v1.2.0",
                commit="abc123def456",
                components=(
                    SimpleNamespace(
                        component_id="skill.review",
                        support="supported",
                        evidence=(),
                        dependencies=(),
                        blockers=(),
                    ),
                ),
            )
        ]
        sources = [
            SimpleNamespace(
                source_id="src-official",
                locator=SimpleNamespace(
                    url="https://plugins.example.test/catalog.git",
                    ref="main",
                ),
                catalog_path=".agents/plugins/marketplace.json",
                fetched_at="2026-12-30T08:05:00+00:00",
                cached=True,
                refresh_error=None,
            )
        ]
        entries = [
            SimpleNamespace(
                name="Remote Diff Guard",
                source_id="src-official",
                identity="src-official:remote-diff-guard",
                support="supported",
                local_path=None,
                package_locator="https://plugins.example.test/diff-guard.git",
                digest="sha256:entry001",
                diagnostics=(),
            )
        ]
    else:
        installed = []
        sources = []
        entries = []

    state_box: dict[str, Any] = {
        "lock": state_lock,
        "workspace": (
            ("workspace-a", "Workspace Alpha") if seed_demo else (None, "Global default")
        ),
        "installed": installed,
        "sources": sources,
        "entries": entries,
        "authority": "ready",
    }

    def _read_workspace() -> tuple[str | None, str]:
        with state_lock:
            return state_box["workspace"]

    def _read_installed(
        _ws: str | None, query: str, offset: int, limit: int
    ) -> tuple[Any, ...]:
        with state_lock:
            rows = [
                r
                for r in state_box["installed"]
                if query.casefold() in r.alias.casefold()
            ]
        return tuple(rows[offset : offset + limit])

    def _search_entries(query: str, offset: int, limit: int) -> tuple[Any, ...]:
        with state_lock:
            rows = [
                e
                for e in state_box["entries"]
                if query.casefold() in e.name.casefold()
            ]
        return tuple(rows[offset : offset + limit])

    def _list_sources() -> tuple[Any, ...]:
        with state_lock:
            return tuple(state_box["sources"])

    def _refresh_source(source_id: str) -> Any:
        with state_lock:
            for src in state_box["sources"]:
                if src.source_id == source_id:
                    src.refresh_error = None
                    src.cached = True
        return SimpleNamespace(source_id=source_id, refresh_error=None)

    def _read_readme(inst_id: str, rev: str, _ws: str | None) -> str:
        return f"# {inst_id}\nRetained revision {rev} verified."

    def _read_authority() -> str:
        with state_lock:
            return str(state_box["authority"])

    service = PluginsViewService(
        read_active_workspace=_read_workspace,
        read_installed=_read_installed,
        load_cached=lambda: None,
        search_entries=_search_entries,
        list_sources=_list_sources,
        refresh_source=_refresh_source if seed_demo else None,
        read_readme=_read_readme if seed_demo else None,
        read_authority_status=_read_authority,
    )
    handler = PluginsProtocolHandler(service)
    return service, handler, state_box


async def _build_demo_kanban_service(
    *, seed_demo: bool
) -> tuple[
    KanbanViewService,
    KanbanProtocolHostHandler,
    tempfile.TemporaryDirectory[str],
]:
    """Build an ephemeral profile-free KanbanViewService in a private tempdir."""
    tmpdir = tempfile.TemporaryDirectory(prefix="tldw-kanban-demo-")
    try:
        db_path = Path(tmpdir.name) / "kanban_demo.sqlite"
        store = LocalKanbanService(db_path=db_path)
        service = KanbanViewService.from_local_service(store)
        if seed_demo:
            await service.bootstrap_board()
            await service.create_card(
                title="Wire Ratatui Kanban board",
                status="Doing",
                description="Keyboard-first columns and inspector.\nVerify checklist toggle.",
                priority="high",
                labels=("ratatui", "architecture"),
            )
            first_snap = await service.snapshot()
            if first_snap.selected_card_id:
                await service.add_checklist_item(
                    first_snap.selected_card_id, "Verify live loopback"
                )
            await service.create_card(
                title="Review F9 shortcut handoff",
                status="To Do",
                priority="medium",
                labels=("ux",),
            )
            if first_snap.selected_card_id:
                await service.select_card(first_snap.selected_card_id)
        handler = KanbanProtocolHostHandler(service)
        return service, handler, tmpdir
    except BaseException:
        tmpdir.cleanup()
        raise


async def _build_demo_schedules_service(
    *, seed_demo: bool
) -> tuple[
    SchedulesViewService,
    SchedulesProtocolHostHandler,
    tempfile.TemporaryDirectory[str],
]:
    """Build an ephemeral profile-free SchedulesViewService in a private tempdir."""
    tmpdir = tempfile.TemporaryDirectory(prefix="tldw-schedules-demo-")
    try:
        db_path = Path(tmpdir.name) / "schedules_demo.sqlite"
        db = ScheduledTasksDB(db_path=db_path)
        sched_svc = SchedulingService(db=db, runtime_source="local")
        now = datetime.now(timezone.utc)
        heartbeat = SchedulerHeartbeat(
            last_tick_at=now,
            last_success_at=now,
            poll_interval=30.0,
            tick_count=4,
        )
        service = SchedulesViewService(
            scheduling_service=sched_svc,
            heartbeat_reader=lambda: heartbeat,
        )
        if seed_demo:
            await service.create_reminder(
                title="Morning standup briefing",
                schedule_kind="recurring",
                cron="0 9 * * *",
                body="Review open tasks and overnight digests.",
                timezone_name="UTC",
            )
            def_id = db.create_automation_definition(
                owner_id="local",
                family="recurring_question",
                name="Weekly architecture digest",
                schedule={"kind": "cron", "cron": "0 8 * * 1", "timezone": "UTC"},
                input={"question": "Summarize architecture changes this week."},
                lifecycle="configured",
            )
            db.create_automation_result(
                owner_id="local",
                definition_id=def_id,
                run_id="demo-run-1",
                kind="finding",
                title="Weekly digest ready",
                summary="3 ADRs updated and 2 services extracted.",
                answer={"text": "All ADR-385 services verified cleanly."},
                dedupe_key="demo-dk-1",
                source_refs=[{"title": "ADR-385", "url": "https://example.test/adr-385"}],
            )
            await service.refresh()
        handler = SchedulesProtocolHostHandler(service)
        return service, handler, tmpdir
    except BaseException:
        tmpdir.cleanup()
        raise


async def _build_demo_workflows_service(
    *, seed_demo: bool
) -> tuple[WorkflowsViewService, WorkflowsProtocolHostHandler, WorkflowsDB]:
    """Build an in-memory profile-free WorkflowsViewService for loopback testing."""
    db = WorkflowsDB(Path(":memory:"))
    service: WorkflowsViewService | None = None
    try:
        docs = DocumentService(db)
        service = WorkflowsViewService(documents=docs)
        if seed_demo:
            await service.create_workflow("Daily Research Digest")
            await service.add_step("prompt")
            await service.edit_field(
                "/steps/0/config/template", "Summarize {{inputs.topic}}"
            )
            await service.save_revision()
            await service.refresh()
        handler = WorkflowsProtocolHostHandler(service)
        return service, handler, db
    except BaseException:
        if service is not None:
            with contextlib.suppress(Exception):
                await service.aclose()
        db.close()
        raise


async def _build_demo_calendar_service(
    *, seed_demo: bool
) -> tuple[CalendarWorkbenchService, CalendarProtocolHostHandler]:
    """Build an in-memory profile-free CalendarWorkbenchService for loopback testing."""
    initial_day = date(2026, 12, 30)
    local_svc = LocalCalendarService(db_path=":memory:")
    scope = CalendarScopeService(local_service=local_svc, server_service=None)
    auto_sync_box = {"enabled": False}

    def _set_auto_sync(enabled: bool) -> bool:
        auto_sync_box["enabled"] = bool(enabled)
        return True

    service = CalendarWorkbenchService(
        scope,
        initial_date=initial_day,
        timezone_name="UTC",
        source_mode="local",
        server_configured=False,
        auto_sync_getter=lambda: auto_sync_box["enabled"],
        auto_sync_setter=_set_auto_sync,
        today_provider=lambda: initial_day,
        owns_service=True,
    )
    try:
        if seed_demo:
            cal_res = await service.apply_command(
                "create_calendar",
                {"name": "Work", "timezone": "UTC", "color": "#4f8cff"},
            )
            cal_id = (
                cal_res.snapshot.calendars[0].calendar_id
                if cal_res.snapshot.calendars
                else None
            )
            if cal_id is not None:
                ev_res = await service.apply_command(
                    "create_item",
                    {
                        "calendar_id": cal_id,
                        "kind": "event",
                        "title": "Daily Standup",
                        "start_at": "2026-12-30T09:00:00+00:00",
                        "end_at": "2026-12-30T09:30:00+00:00",
                        "location": "Bridge A",
                        "description": "Review blockers and release tasks",
                    },
                )
                first_item_id = ev_res.snapshot.selected_item_id
                first_cal_item_id = (
                    ev_res.snapshot.selected_item.calendar_item_id
                    if ev_res.snapshot.selected_item is not None
                    else None
                )
                if first_cal_item_id is not None:
                    await service.apply_command(
                        "create_link",
                        {
                            "calendar_item_id": first_cal_item_id,
                            "target_type": "scheduled_task",
                            "target_id": "task-standup-1",
                            "label": "Daily Standup Task",
                        },
                    )
                await service.apply_command(
                    "create_item",
                    {
                        "calendar_id": cal_id,
                        "kind": "todo",
                        "title": "Prepare release notes",
                        "due_at": "2026-12-30T17:00:00+00:00",
                    },
                )
                if first_item_id:
                    await service.apply_command(
                        "select_item", {"item_id": first_item_id}
                    )
        handler = CalendarProtocolHostHandler(service)
        return service, handler
    except BaseException:
        with contextlib.suppress(Exception):
            await service.aclose()
        raise


async def _build_demo_watchlists_service(
    *, seed_demo: bool
) -> tuple[WatchlistsViewService, WatchlistsProtocolHostHandler]:
    """Build an in-memory profile-free WatchlistsViewService for loopback testing."""
    subs_db: SubscriptionsDB | None = None
    notif_db: ClientNotificationsDB | None = None
    service: WatchlistsViewService | None = None
    try:
        subs_db = SubscriptionsDB(":memory:", "shell-demo")
        notif_db = ClientNotificationsDB(":memory:", "shell-demo")

        def _demo_executor(_ctx: Any) -> dict[str, Any]:
            return {
                "items": [
                    {
                        "title": "Rust Loopback Engineering Notes",
                        "url": "https://example.test/rust-loopback",
                        "content": "# Rust Loopback\nDeterministic demo check item.",
                        "content_hash": "demo-hash-rust-loopback-1",
                        "author": "Systems Bot",
                    }
                ],
                "stats": {"items_found": 1, "items_ingested": 1},
            }

        local_svc = LocalWatchlistsService(
            db_factory=lambda: subs_db,
            run_executor=_demo_executor,
        )
        scope = WatchlistScopeService(local_service=local_svc, server_service=None)
        bundles = WatchlistBundleService(subs_db)
        fixed_now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        service = WatchlistsViewService(
            scope,
            bundle_service=bundles,
            notifications_db=notif_db,
            backend="local",
            section="items",
            server_configured=False,
            now_provider=lambda: fixed_now,
            owns_service=True,
        )
        if seed_demo:
            wl_res = await service.apply_command(
                "create_watchlist",
                {"name": "Systems", "description": "Core Rust and OS feeds"},
            )
            wl_id = (
                wl_res.snapshot.watchlists[0].watchlist_id
                if wl_res.snapshot.watchlists
                else None
            )
            src_res = await service.apply_command(
                "create_source",
                {
                    "name": "Systems Weekly",
                    "url": "https://example.test/feed.xml",
                    "source_type": "rss",
                    "tags": ["rust", "systems"],
                    **({"watchlist_id": wl_id} if wl_id is not None else {}),
                },
            )
            if src_res.snapshot.sources:
                src_item_id = src_res.snapshot.sources[0].item_id
                await service.apply_command(
                    "check_source_now", {"source_id": src_item_id}
                )
            notif_db.insert_notification(
                title="Systems Weekly check complete",
                message="1 new item ingested from Systems Weekly.",
                category="watchlists",
                severity="info",
                source_backend="local",
            )
            if wl_id is not None:
                bid = subs_db.insert_briefing(wl_id, status="complete")
                subs_db.update_briefing(
                    bid,
                    body_markdown="# Systems Daily\nKey updates from Systems Weekly.",
                )
            await service.get_snapshot(refresh=True)
        handler = WatchlistsProtocolHostHandler(service)
        return service, handler
    except BaseException:
        if service is not None:
            with contextlib.suppress(Exception):
                await service.aclose()
        else:
            if notif_db is not None:
                with contextlib.suppress(Exception):
                    notif_db.close()
            if subs_db is not None:
                with contextlib.suppress(Exception):
                    subs_db.close()
        raise


async def _build_demo_writing_service(
    *, seed_demo: bool
) -> tuple[WritingViewService, WritingProtocolHostHandler]:
    """Build an in-memory profile-free WritingViewService for loopback testing."""
    local_svc: LocalWritingService | None = None
    service: WritingViewService | None = None
    try:
        local_svc = LocalWritingService(":memory:")
        scope = WritingScopeService(local_service=local_svc, server_service=None)
        service = WritingViewService(
            scope,
            backend="local",
            mode="workbench",
            section="outline",
            server_configured=False,
            owns_service=True,
        )
        if seed_demo:
            await service.execute_command(
                "create_project",
                title="Starlight Chronicle",
                subtitle="Deterministic demo novel for live Rust loopback.",
            )
            await service.execute_command("create_manuscript", title="Act I")
            await service.execute_command("create_chapter", title="Chapter 1: Departure")
            sc_res = await service.execute_command(
                "create_scene", title="Opening Beat"
            )
            primary_scene_id = (
                sc_res.snapshot.selected_scene_id
                if sc_res.snapshot is not None
                else ""
            )
            if primary_scene_id:
                await service.execute_command(
                    "save_scene",
                    scene_id=primary_scene_id,
                    title="Opening Beat",
                    body_markdown="The dock lights flickered over dark water.",
                )
                await service.execute_command(
                    "create_version",
                    scene_id=primary_scene_id,
                    label="Initial Draft",
                )
            extra_res = await service.execute_command(
                "create_scene", title="Cut Epilogue"
            )
            extra_scene_id = (
                extra_res.snapshot.selected_scene_id
                if extra_res.snapshot is not None
                else ""
            )
            if extra_scene_id:
                await service.execute_command(
                    "delete_entity",
                    entity_kind="scene",
                    entity_id=extra_scene_id,
                )
            await service.execute_command(
                "create_bible_entry",
                bible_kind="character",
                name="Captain Aria",
                summary="Navigator of the outer-rim courier.",
            )
            if primary_scene_id:
                await service.execute_command(
                    "apply_nav_context",
                    section="outline",
                    mode="workbench",
                    scene_id=primary_scene_id,
                )
            await service.get_snapshot(force_refresh=True)
        handler = WritingProtocolHostHandler(service)
        return service, handler
    except BaseException:
        if service is not None:
            with contextlib.suppress(Exception):
                await service.aclose()
        elif local_svc is not None:
            with contextlib.suppress(Exception):
                local_svc.close()
        raise


async def _run_standalone_console_host(
    *,
    seed_demo: bool,
    emit_after_ms: int | None,
    emit_log_after_ms: int | None = None,
    emit_home_after_ms: int | None = None,
    emit_acp_after_ms: int | None = None,
    emit_plugins_after_ms: int | None = None,
    emit_kanban_after_ms: int | None = None,
    emit_schedules_after_ms: int | None = None,
    emit_workflows_after_ms: int | None = None,
    emit_calendar_after_ms: int | None = None,
    emit_watchlists_after_ms: int | None = None,
    emit_writing_after_ms: int | None = None,
    test_handoff_return_ms: int | None = None,
) -> int:
    logs_service, records = _build_demo_logs_service()
    home_service, home_protocol, home_input_holder = _build_demo_home_service(
        seed_demo=seed_demo
    )
    acp_service, acp_protocol, _acp_state_box = _build_demo_acp_service(
        seed_demo=seed_demo
    )
    plugins_service, plugins_protocol, plugins_state_box = _build_demo_plugins_service(
        seed_demo=seed_demo
    )
    kanban_lock = asyncio.Lock()
    kanban_state: dict[str, Any] = {}

    async def _ensure_kanban_ready() -> tuple[KanbanViewService, KanbanProtocolHostHandler]:
        existing = kanban_state.get("pair")
        if existing is not None:
            return existing
        async with kanban_lock:
            existing = kanban_state.get("pair")
            if existing is not None:
                return existing
            svc, proto, tmpdir = await _build_demo_kanban_service(seed_demo=seed_demo)
            pair = (svc, proto)
            kanban_state["pair"] = pair
            kanban_state["tmpdir"] = tmpdir
            return pair

    async def _kanban_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_kanban_ready()
        return await proto.handle_message(request)

    schedules_lock = asyncio.Lock()
    schedules_state: dict[str, Any] = {}

    async def _ensure_schedules_ready() -> tuple[
        SchedulesViewService, SchedulesProtocolHostHandler
    ]:
        existing = schedules_state.get("pair")
        if existing is not None:
            return existing
        async with schedules_lock:
            existing = schedules_state.get("pair")
            if existing is not None:
                return existing
            svc, proto, tmpdir = await _build_demo_schedules_service(
                seed_demo=seed_demo
            )
            pair = (svc, proto)
            schedules_state["pair"] = pair
            schedules_state["tmpdir"] = tmpdir
            return pair

    async def _schedules_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_schedules_ready()
        return await proto.handle_message(request)

    workflows_lock = asyncio.Lock()
    workflows_state: dict[str, Any] = {}

    async def _ensure_workflows_ready() -> tuple[
        WorkflowsViewService, WorkflowsProtocolHostHandler
    ]:
        existing = workflows_state.get("pair")
        if existing is not None:
            return existing
        async with workflows_lock:
            existing = workflows_state.get("pair")
            if existing is not None:
                return existing
            svc, proto, db = await _build_demo_workflows_service(seed_demo=seed_demo)
            pair = (svc, proto)
            workflows_state["pair"] = pair
            workflows_state["db"] = db
            return pair

    async def _workflows_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_workflows_ready()
        return await proto.handle_message(request)

    calendar_lock = asyncio.Lock()
    calendar_state: dict[str, Any] = {}

    async def _ensure_calendar_ready() -> tuple[
        CalendarWorkbenchService, CalendarProtocolHostHandler
    ]:
        existing = calendar_state.get("pair")
        if existing is not None:
            return existing
        async with calendar_lock:
            existing = calendar_state.get("pair")
            if existing is not None:
                return existing
            svc, proto = await _build_demo_calendar_service(seed_demo=seed_demo)
            pair = (svc, proto)
            calendar_state["pair"] = pair
            return pair

    async def _calendar_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_calendar_ready()
        return await proto.handle_message(request)

    watchlists_lock = asyncio.Lock()
    watchlists_state: dict[str, Any] = {}

    async def _ensure_watchlists_ready() -> tuple[
        WatchlistsViewService, WatchlistsProtocolHostHandler
    ]:
        existing = watchlists_state.get("pair")
        if existing is not None:
            return existing
        async with watchlists_lock:
            existing = watchlists_state.get("pair")
            if existing is not None:
                return existing
            svc, proto = await _build_demo_watchlists_service(seed_demo=seed_demo)
            pair = (svc, proto)
            watchlists_state["pair"] = pair
            return pair

    async def _watchlists_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_watchlists_ready()
        return await proto.handle_message(request)

    writing_lock = asyncio.Lock()
    writing_state: dict[str, Any] = {}

    async def _ensure_writing_ready() -> tuple[
        WritingViewService, WritingProtocolHostHandler
    ]:
        existing = writing_state.get("pair")
        if existing is not None:
            return existing
        async with writing_lock:
            existing = writing_state.get("pair")
            if existing is not None:
                return existing
            svc, proto = await _build_demo_writing_service(seed_demo=seed_demo)
            pair = (svc, proto)
            writing_state["pair"] = pair
            return pair

    async def _writing_handler(request: ControlMessage) -> ControlMessage:
        _svc, proto = await _ensure_writing_ready()
        return await proto.handle_message_async(request)

    snapshot_id = hashlib.sha256(
        f"console-shell-host-{os.getpid()}".encode("utf-8")
    ).hexdigest()

    host_holder: dict[str, DemoConsoleHost] = {}
    bridge_holder: dict[str, LogsShellHostBridge] = {}
    emitter_tasks: list[asyncio.Task[None]] = []

    async def _console_handler(request: ControlMessage) -> ControlMessage:
        host = host_holder.get("host")
        if host is None:
            raise ControlProtocolError("authority_unavailable")
        return await host.handle_control_message(request)

    on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None
    if test_handoff_return_ms is not None and test_handoff_return_ms >= 0:

        async def _test_handoff(
            handoff_id: str,
            destination: str,
            _late_keys: list[str],
        ) -> tuple[bool, str | None]:
            if _canonicalize_route(destination) in _SUPPORTED_FLIPPED_ROUTES:
                return False, "already_owned_by_shell"

            async def _return_later() -> None:
                await asyncio.sleep(test_handoff_return_ms / 1000.0)
                active_bridge = bridge_holder.get("bridge")
                if active_bridge is not None:
                    with contextlib.suppress(ControlProtocolError):
                        await active_bridge.send_handoff_returned(
                            handoff_id,
                            "logs",
                            late_keys=["4"],
                            reason="user_switched_destination",
                        )

            task = asyncio.create_task(_return_later())
            emitter_tasks.append(task)
            return True, None

        on_handoff = _test_handoff

    bridge = LogsShellHostBridge.from_environment(
        os.environ,
        logs_service=logs_service,
        runtime_snapshot_id=snapshot_id,
        console_handler=_console_handler,
        home_handler=home_protocol.handle_message_async,
        acp_handler=acp_protocol.handle_message_async,
        plugins_handler=plugins_protocol.handle_message_async,
        kanban_handler=_kanban_handler,
        schedules_handler=_schedules_handler,
        workflows_handler=_workflows_handler,
        calendar_handler=_calendar_handler,
        watchlists_handler=_watchlists_handler,
        writing_handler=_writing_handler,
        on_handoff=on_handoff,
    )
    if bridge is None:
        print(
            "console_shell_host requires CHATBOOK_CANVAS_CONTROL_* environment variables.",
            file=sys.stderr,
        )
        return 2
    bridge_holder["bridge"] = bridge

    host: DemoConsoleHost | None = None
    try:
        await bridge.start()
        raw_identity = bridge.client.host_identity
        if raw_identity is None:
            return 1
        identity = ConsoleHostIdentity.model_validate(raw_identity)
        host = DemoConsoleHost(identity, seed_demo=seed_demo)
        host_holder["host"] = host

        # Wire immediate Q6 event-on-append -> `console.changed` push directly over
        # `bridge.client` using domain-layer projection primitives (no upward imports).
        async def _publish_projection_changes() -> None:
            assert host is not None
            projection = host.projection
            events = projection.events
            last_seq = 0
            while True:
                seq = events.sequence
                if seq > last_seq:
                    last_seq = seq
                    await bridge.client.send_relay_event(
                        "console.changed", {"sequence": seq}
                    )
                polled = projection.poll_changes()
                if polled is not None and polled > last_seq:
                    last_seq = polled
                    await bridge.client.send_relay_event(
                        "console.changed", {"sequence": polled}
                    )
                try:
                    await asyncio.wait_for(events.wait_changed(last_seq), timeout=0.5)
                except TimeoutError:
                    pass

        emitter_tasks.append(asyncio.create_task(_publish_projection_changes()))

        if emit_after_ms is not None and emit_after_ms >= 0 and host.seed_message_id:

            async def _emit_later() -> None:
                assert host is not None and host.seed_message_id is not None
                await asyncio.sleep(emit_after_ms / 1000.0)
                host.store.append_stream_chunk(host.seed_message_id, "🌍 live tail!")
                host.store.finish_stream_message(host.seed_message_id)

            emitter_tasks.append(asyncio.create_task(_emit_later()))

        if emit_log_after_ms is not None and emit_log_after_ms >= 0:

            async def _emit_log_later() -> None:
                await asyncio.sleep(emit_log_after_ms / 1000.0)
                new_rec = (
                    "ERROR",
                    "tldw.shell.live",
                    "2026-12-29 13:45:00 - tldw.shell.live - ERROR - unified shell live log",
                )
                records.append(new_rec)
                bridge.publish_record(*new_rec, sequence=len(records))

            emitter_tasks.append(asyncio.create_task(_emit_log_later()))

        if emit_home_after_ms is not None and emit_home_after_ms >= 0:

            async def _emit_home_later() -> None:
                await asyncio.sleep(emit_home_after_ms / 1000.0)
                cur = home_input_holder[0]
                extra_item = HomeActiveWorkItem(
                    item_id="run-approval-live-3",
                    title="Approve live shell deploy",
                    status="approval_required",
                    source="Console",
                    detail_route="chat",
                    updated_at="2026-12-29T11:59:30+00:00",
                )
                home_input_holder[0] = HomeDashboardInput(
                    runtime_source=cur.runtime_source,
                    model_ready=cur.model_ready,
                    console_ready=cur.console_ready,
                    acp_ready=cur.acp_ready,
                    pending_approval_count=cur.pending_approval_count + 1,
                    active_run_count=cur.active_run_count + 1,
                    running_run_count=cur.running_run_count,
                    conversation_count=cur.conversation_count,
                    note_count=cur.note_count,
                    media_count=cur.media_count,
                    resume_kind=cur.resume_kind,
                    resume_id=cur.resume_id,
                    resume_title=cur.resume_title,
                    resume_updated_at=cur.resume_updated_at,
                    active_work_items=(extra_item, *cur.active_work_items),
                )
                refreshed = home_service.refresh()
                bridge.publish_home_changed(
                    home_protocol.changed_event_from_snapshot(refreshed)
                )

            emitter_tasks.append(asyncio.create_task(_emit_home_later()))

        if emit_acp_after_ms is not None and emit_acp_after_ms >= 0:

            async def _emit_acp_later() -> None:
                await asyncio.sleep(emit_acp_after_ms / 1000.0)
                result = await asyncio.to_thread(
                    acp_service.restart, title="Live ACP Agent"
                )
                bridge.publish_acp_changed(
                    acp_protocol.changed_event_from_snapshot(result.snapshot)
                )

            emitter_tasks.append(asyncio.create_task(_emit_acp_later()))

        if emit_plugins_after_ms is not None and emit_plugins_after_ms >= 0:

            async def _emit_plugins_later() -> None:
                await asyncio.sleep(emit_plugins_after_ms / 1000.0)
                with plugins_state_box["lock"]:
                    plugins_state_box["installed"].append(
                        SimpleNamespace(
                            installation_id="inst-live-002",
                            alias="Live Audit Skill",
                            effective_active=True,
                            override="workspace enabled",
                            activation_default=True,
                            trusted=True,
                            selected_components=("skill.audit",),
                            ready_components=("skill.audit",),
                            revision_digest="sha256:rev002",
                            dialect="chatbook-native",
                            source_id="src-official",
                            origin="https://plugins.example.test/audit.git",
                            ref="v2.0.0",
                            commit="feedface",
                            components=(),
                        )
                    )
                refreshed = await plugins_service.snapshot(refresh=True)
                bridge.publish_plugins_changed(
                    PluginsChangedEvent.from_service_snapshot(refreshed)
                )

            emitter_tasks.append(asyncio.create_task(_emit_plugins_later()))

        if emit_kanban_after_ms is not None and emit_kanban_after_ms >= 0:

            async def _emit_kanban_later() -> None:
                await asyncio.sleep(emit_kanban_after_ms / 1000.0)
                kanban_service, kanban_protocol = await _ensure_kanban_ready()
                snap = await kanban_service.snapshot()
                if not snap.has_board:
                    await kanban_service.bootstrap_board()
                created = await kanban_service.create_card(
                    title="Live pushed Kanban task",
                    status="To Do",
                    priority="high",
                    labels=("live",),
                )
                if created.snapshot is not None:
                    evt_payload = kanban_protocol.changed_event_from_snapshot(
                        created.snapshot
                    )
                    bridge.publish_kanban_changed(
                        KanbanChangedEvent(
                            revision=evt_payload["revision"],
                            active_board_key=evt_payload["active_board_key"],
                            board_count=evt_payload["board_count"],
                            column_count=evt_payload["column_count"],
                            visible_card_count=evt_payload["visible_card_count"],
                            read_only=evt_payload["read_only"],
                        )
                    )

            emitter_tasks.append(asyncio.create_task(_emit_kanban_later()))

        if emit_schedules_after_ms is not None and emit_schedules_after_ms >= 0:

            async def _emit_schedules_later() -> None:
                await asyncio.sleep(emit_schedules_after_ms / 1000.0)
                schedules_service, schedules_protocol = await _ensure_schedules_ready()
                created = await schedules_service.create_reminder(
                    title="Live pushed scheduled check",
                    schedule_kind="recurring",
                    cron="30 14 * * *",
                    timezone_name="UTC",
                )
                if created.snapshot is not None:
                    evt_payload = schedules_protocol.changed_event_from_snapshot(
                        created.snapshot
                    )
                    bridge.publish_schedules_changed(
                        SchedulesChangedEvent(
                            revision=evt_payload["revision"],
                            view=evt_payload["view"],
                            active_count=evt_payload["active_count"],
                            unread_results_count=evt_payload["unread_results_count"],
                            open_conflicts_count=evt_payload["open_conflicts_count"],
                            liveness_state=evt_payload["liveness_state"],
                        )
                    )

            emitter_tasks.append(asyncio.create_task(_emit_schedules_later()))

        if emit_workflows_after_ms is not None and emit_workflows_after_ms >= 0:

            async def _emit_workflows_later() -> None:
                await asyncio.sleep(emit_workflows_after_ms / 1000.0)
                workflows_service, workflows_protocol = await _ensure_workflows_ready()
                created = await workflows_service.create_workflow(
                    "Live pushed workflow"
                )
                if created.snapshot is not None:
                    evt_payload = workflows_protocol.changed_event_from_snapshot(
                        created.snapshot
                    )
                    bridge.publish_workflows_changed(
                        WorkflowsChangedEvent(
                            revision=evt_payload["revision"],
                            view=evt_payload["view"],
                            total_workflows_count=evt_payload["total_workflows_count"],
                            issue_count=evt_payload["issue_count"],
                            draft_status=evt_payload["draft_status"],
                            run_state=evt_payload["run_state"],
                        )
                    )

            emitter_tasks.append(asyncio.create_task(_emit_workflows_later()))

        if emit_calendar_after_ms is not None and emit_calendar_after_ms >= 0:

            async def _emit_calendar_later() -> None:
                await asyncio.sleep(emit_calendar_after_ms / 1000.0)
                calendar_service, _calendar_protocol = await _ensure_calendar_ready()
                snap = await calendar_service.get_snapshot()
                if not snap.calendars:
                    cal_res = await calendar_service.apply_command(
                        "create_calendar", {"name": "Work", "timezone": "UTC"}
                    )
                    cal_id = (
                        cal_res.snapshot.calendars[0].calendar_id
                        if cal_res.snapshot.calendars
                        else None
                    )
                else:
                    cal_id = snap.calendars[0].calendar_id
                if cal_id is None:
                    return
                created = await calendar_service.apply_command(
                    "create_item",
                    {
                        "calendar_id": cal_id,
                        "kind": "event",
                        "title": "Live pushed Calendar check",
                        "start_at": "2026-12-30T14:00:00+00:00",
                        "end_at": "2026-12-30T14:45:00+00:00",
                    },
                )
                bridge.publish_calendar_changed(
                    CalendarChangedEvent.from_snapshot(created.snapshot)
                )

            emitter_tasks.append(asyncio.create_task(_emit_calendar_later()))

        if emit_watchlists_after_ms is not None and emit_watchlists_after_ms >= 0:

            async def _emit_watchlists_later() -> None:
                await asyncio.sleep(emit_watchlists_after_ms / 1000.0)
                watchlists_service, _watchlists_protocol = (
                    await _ensure_watchlists_ready()
                )
                created = await watchlists_service.apply_command(
                    "create_source",
                    {
                        "name": "Live Pushed Watchlists Feed",
                        "url": "https://pushed.example.test/rss",
                        "source_type": "rss",
                    },
                )
                bridge.publish_watchlists_changed(
                    WatchlistsChangedEvent.from_snapshot(created.snapshot)
                )

            emitter_tasks.append(asyncio.create_task(_emit_watchlists_later()))

        if emit_writing_after_ms is not None and emit_writing_after_ms >= 0:

            async def _emit_writing_later() -> None:
                await asyncio.sleep(emit_writing_after_ms / 1000.0)
                writing_service, _writing_protocol = await _ensure_writing_ready()
                created = await writing_service.execute_command(
                    "create_scene",
                    title="Live Pushed Writing Scene",
                )
                if created.accepted and created.snapshot is not None:
                    bridge.publish_writing_changed(
                        WritingChangedEvent.from_snapshot(created.snapshot)
                    )

            emitter_tasks.append(asyncio.create_task(_emit_writing_later()))

        await bridge.wait_until_done()
    finally:
        for task in emitter_tasks:
            if not task.done():
                task.cancel()
        if emitter_tasks:
            await asyncio.gather(*emitter_tasks, return_exceptions=True)
        host_holder.pop("host", None)
        try:
            await bridge.close()
        finally:
            if host is not None:
                await host.aclose()
        kanban_tmpdir = kanban_state.get("tmpdir")
        if kanban_tmpdir is not None:
            with contextlib.suppress(Exception):
                kanban_tmpdir.cleanup()
        schedules_tmpdir = schedules_state.get("tmpdir")
        if schedules_tmpdir is not None:
            with contextlib.suppress(Exception):
                schedules_tmpdir.cleanup()
        workflows_pair = workflows_state.get("pair")
        if workflows_pair is not None:
            with contextlib.suppress(Exception):
                await workflows_pair[0].aclose()
        workflows_db = workflows_state.get("db")
        if workflows_db is not None:
            with contextlib.suppress(Exception):
                workflows_db.close()
        calendar_pair = calendar_state.get("pair")
        if calendar_pair is not None:
            with contextlib.suppress(Exception):
                await calendar_pair[0].aclose()
        watchlists_pair = watchlists_state.get("pair")
        if watchlists_pair is not None:
            with contextlib.suppress(Exception):
                await watchlists_pair[0].aclose()
        writing_pair = writing_state.get("pair")
        if writing_pair is not None:
            with contextlib.suppress(Exception):
                await writing_pair[0].aclose()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tldw_chatbook.Chat.console_shell_host",
        description="Run the opt-in ADR-385 Step 3/4 unified Console+Logs host bridge for tldw-shell.",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Seed deterministic in-memory sample Console chat + Logs (zero profile I/O).",
    )
    parser.add_argument(
        "--emit-after-ms",
        type=int,
        default=None,
        help="Optional test hook: append a live UTF-8 Console stream chunk after N milliseconds.",
    )
    parser.add_argument(
        "--emit-log-after-ms",
        type=int,
        default=None,
        help="Optional test hook: emit a live ERROR log record after N milliseconds.",
    )
    parser.add_argument(
        "--emit-home-after-ms",
        type=int,
        default=None,
        help="Optional test hook: emit a live home.changed approval item after N milliseconds.",
    )
    parser.add_argument(
        "--emit-acp-after-ms",
        type=int,
        default=None,
        help="Optional test hook: start a live ACP session and emit acp.changed after N milliseconds.",
    )
    parser.add_argument(
        "--emit-plugins-after-ms",
        type=int,
        default=None,
        help="Optional test hook: append a live installed plugin and emit plugins.changed after N ms.",
    )
    parser.add_argument(
        "--emit-kanban-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live Kanban card and emit kanban.changed after N ms.",
    )
    parser.add_argument(
        "--emit-schedules-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live reminder and emit schedules.changed after N ms.",
    )
    parser.add_argument(
        "--emit-workflows-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live workflow and emit workflows.changed after N ms.",
    )
    parser.add_argument(
        "--emit-calendar-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live Calendar event and emit calendar.changed after N ms.",
    )
    parser.add_argument(
        "--emit-watchlists-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live Watchlists source and emit watchlists.changed after N ms.",
    )
    parser.add_argument(
        "--emit-writing-after-ms",
        type=int,
        default=None,
        help="Optional test hook: create a live Writing scene and emit writing.changed after N ms.",
    )
    parser.add_argument(
        "--test-handoff-return-ms",
        type=int,
        default=None,
        help="Optional test hook: accept shell.handoff.request and emit shell.handoff.returned after N ms.",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(
            _run_standalone_console_host(
                seed_demo=bool(args.seed_demo),
                emit_after_ms=args.emit_after_ms,
                emit_log_after_ms=args.emit_log_after_ms,
                emit_home_after_ms=args.emit_home_after_ms,
                emit_acp_after_ms=args.emit_acp_after_ms,
                emit_plugins_after_ms=args.emit_plugins_after_ms,
                emit_kanban_after_ms=args.emit_kanban_after_ms,
                emit_schedules_after_ms=args.emit_schedules_after_ms,
                emit_workflows_after_ms=args.emit_workflows_after_ms,
                emit_calendar_after_ms=args.emit_calendar_after_ms,
                emit_watchlists_after_ms=args.emit_watchlists_after_ms,
                emit_writing_after_ms=args.emit_writing_after_ms,
                test_handoff_return_ms=args.test_handoff_return_ms,
            )
        )
    except ControlProtocolError as err:
        print(f"console host bridge protocol error: {err.code}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
