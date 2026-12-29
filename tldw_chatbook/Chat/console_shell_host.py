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
import inspect
import math
import os
import sqlite3
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping, MutableMapping
from types import SimpleNamespace
from typing import Any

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
from tldw_chatbook.DB.console_command_receipts import (
    COMMAND_RECEIPT_MIGRATION,
    ConsoleCommandReceiptRepository,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    _CONTROL_ENV_KEYS,
    LogsShellHostBridge,
    _build_demo_logs_service,
)


class _InMemoryReceiptsDB:
    """Minimal ``AgentRunsDB`` connection/transaction adapter over ``sqlite3(':memory:')``."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)"
            )
            for statement in COMMAND_RECEIPT_MIGRATION:
                conn.execute(statement)

    @contextlib.contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        yield self._conn

    @contextlib.contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        try:
            yield self._conn
        except BaseException:
            self._conn.rollback()
            raise
        else:
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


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
        self._db = _InMemoryReceiptsDB()
        self._repo = ConsoleCommandReceiptRepository(self._db)  # type: ignore[arg-type]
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
        self.projection.close()
        self.events.close()
        await self.commands.aclose()
        self._db.close()


_SUPPORTED_FLIPPED_ROUTES: frozenset[str] = frozenset({"chat", "logs"})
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

    Tracks which canonical routes (``chat``, ``logs``) are currently owned by the
    parent ``tldw-shell`` process. When a route is flipped to the shell:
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


class AppConsoleShellBridge:
    """Opt-in unified host adapter exposing ``logs.*`` + ``console.*`` from a real app.

    Attaches to ``app.console_runtime``, ``logs_service``, and an optional
    ``LogsBufferHandler`` over one :class:`LogsShellHostBridge` +
    :class:`ServedRelayPublisher` while enforcing :class:`ConsoleShellRouteGuard`
    (ADR-385 Rule 5) and single control-channel ownership (ADR-385 Rule 8).
    Does not import Textual.
    """

    def __init__(
        self,
        app: Any,
        bridge: LogsShellHostBridge,
        route_guard: ConsoleShellRouteGuard,
        *,
        buffer_handler: Any = None,
        poll_interval: float = 0.5,
    ) -> None:
        from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher

        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)):
            raise ValueError("poll_interval must be a positive finite number")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive finite number")

        self._app = app
        self._bridge = bridge
        self._route_guard = route_guard
        self._buffer_handler = buffer_handler
        self._publisher = ServedRelayPublisher(
            bridge.client, poll_interval=float(poll_interval)
        )
        self._started = False
        self._previous_route_guard: Any = _MISSING
        self._installed_route_guard = False

    @classmethod
    def from_environment(
        cls,
        app: Any,
        environment: Mapping[str, str],
        *,
        logs_service: Any,
        runtime_snapshot_id: str,
        buffer_handler: Any = None,
        route_guard: ConsoleShellRouteGuard | None = None,
        on_report_bug: Any = None,
        on_shutdown: Any = None,
        on_handoff: Callable[[str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None,
        poll_interval: float = 0.5,
        scrub_environment: bool = True,
    ) -> AppConsoleShellBridge | None:
        """Build an opt-in unified shell bridge when ``CHATBOOK_CANVAS_CONTROL_*`` is set."""
        from tldw_chatbook.Web_Server.served_console_app import (
            _handle_served_control_request,
        )

        resolved_guard = (
            route_guard
            if route_guard is not None
            else ConsoleShellRouteGuard.from_environment(environment)
        )

        async def _console_handler(request: ControlMessage) -> ControlMessage:
            return await _handle_served_control_request(app, request)

        bridge = LogsShellHostBridge.from_environment(
            environment,
            logs_service=logs_service,
            runtime_snapshot_id=runtime_snapshot_id,
            on_report_bug=on_report_bug,
            on_shutdown=on_shutdown,
            console_handler=_console_handler,
            on_handoff=on_handoff,
            scrub_environment=scrub_environment,
        )
        if bridge is None:
            return None
        if scrub_environment and isinstance(environment, MutableMapping):
            environment.pop(_ENV_FLIPPED_ROUTES, None)
        return cls(
            app,
            bridge,
            resolved_guard,
            buffer_handler=buffer_handler,
            poll_interval=poll_interval,
        )

    @property
    def bridge(self) -> LogsShellHostBridge:
        return self._bridge

    @property
    def route_guard(self) -> ConsoleShellRouteGuard:
        return self._route_guard

    async def return_to_shell(
        self,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> None:
        """Notify the parent shell that Textual released the terminal (ADR-385 Rule 3)."""
        await self._bridge.send_handoff_returned(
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


def _build_app_handoff_handler(
    app: Any,
    route_guard: ConsoleShellRouteGuard,
) -> Callable[[str, list[str]], Awaitable[tuple[bool, str | None]]]:
    """Build the ADR-385 Rule 3 host-side terminal handoff handler for ``TldwCli``."""

    async def _on_handoff(
        destination: str,
        late_keys: list[str],
    ) -> tuple[bool, str | None]:
        driver = getattr(app, "_driver", None)
        if driver is not None and not getattr(driver, "can_suspend", True):
            return False, "driver_cannot_suspend"
        if route_guard.owns_route(destination):
            return False, "already_owned_by_shell"

        custom_hook = getattr(app, "_enter_shell_handoff", None)
        if callable(custom_hook):
            outcome = custom_hook(destination, late_keys)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if isinstance(outcome, tuple) and len(outcome) == 2:
                return bool(outcome[0]), outcome[1]
            return bool(outcome), None

        for nav_name in ("open_destination", "switch_to_tab"):
            nav = getattr(app, nav_name, None)
            if callable(nav):
                result = nav(destination)
                if inspect.isawaitable(result):
                    await result
                return True, None
        return False, "handoff_unavailable"

    return _on_handoff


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
    from tldw_chatbook.Web_Server import served_console_app

    snapshot = getattr(app, "_canvas_profile_snapshot", None)
    if snapshot is None:
        snapshot = load_application_profile_snapshot()
        app._canvas_profile_snapshot = snapshot
    snap_id = runtime_snapshot_id(snapshot)

    existing_guard = getattr(app, "_shell_route_guard", None)
    route_guard = (
        existing_guard
        if isinstance(existing_guard, ConsoleShellRouteGuard)
        else ConsoleShellRouteGuard.from_environment(launch_env)
    )

    def _on_shutdown() -> None:
        exit_fn = getattr(app, "exit", None)
        if callable(exit_fn):
            exit_fn()

    try:
        adapter = AppConsoleShellBridge.from_environment(
            app,
            dict(launch_env),
            logs_service=_resolve_app_logs_service(app),
            runtime_snapshot_id=snap_id,
            buffer_handler=getattr(app, "_persistent_log_handler", None),
            route_guard=route_guard,
            on_shutdown=_on_shutdown,
            on_handoff=_build_app_handoff_handler(app, route_guard),
            scrub_environment=True,
        )
    except ControlProtocolError:
        adapter = None

    if adapter is None:
        app._external_shell_lifetime_task = asyncio.create_task(
            served_console_app._retire_after_control_loss(app),
            name="external-shell-unavailable",
        )
        return True

    app._external_shell_bridge = adapter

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
        await adapter.start()

    task = asyncio.create_task(_run_start(), name="start_external_shell_host")
    app._external_shell_start_task = task

    async def _watch_shell() -> None:
        await adapter.bridge.wait_until_done()
        if not getattr(app, "_shutting_down", False) and not getattr(app, "_exit", False):
            await served_console_app._retire_after_control_loss(app)

    def _observe(completed: asyncio.Task[None]) -> None:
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
    """Cancel external shell background tasks and close ``AppConsoleShellBridge``."""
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
    adapter = getattr(app, "_external_shell_bridge", None)
    app._external_shell_bridge = None
    if adapter is not None:
        await adapter.close()


async def _run_standalone_console_host(
    *,
    seed_demo: bool,
    emit_after_ms: int | None,
    emit_log_after_ms: int | None = None,
    test_handoff_return_ms: int | None = None,
) -> int:
    logs_service, records = _build_demo_logs_service()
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

    on_handoff: Callable[[str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None
    if test_handoff_return_ms is not None and test_handoff_return_ms >= 0:

        async def _test_handoff(
            destination: str,
            _late_keys: list[str],
        ) -> tuple[bool, str | None]:
            if destination in {"console", "chat", "logs"}:
                return False, "already_owned_by_shell"

            async def _return_later() -> None:
                await asyncio.sleep(test_handoff_return_ms / 1000.0)
                active_bridge = bridge_holder.get("bridge")
                if active_bridge is not None:
                    with contextlib.suppress(ControlProtocolError):
                        await active_bridge.send_handoff_returned(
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
        on_handoff=on_handoff,
    )
    if bridge is None:
        print(
            "console_shell_host requires CHATBOOK_CANVAS_CONTROL_* environment variables.",
            file=sys.stderr,
        )
        return 2
    bridge_holder["bridge"] = bridge

    await bridge.start()
    host: DemoConsoleHost | None = None
    publisher: Any | None = None
    try:
        raw_identity = bridge.client.host_identity
        if raw_identity is None:
            return 1
        identity = ConsoleHostIdentity.model_validate(raw_identity)
        host = DemoConsoleHost(identity, seed_demo=seed_demo)
        host_holder["host"] = host

        # Wire immediate Q6 event-on-append -> coalesced `console.changed` push via
        # the real ServedRelayPublisher over `bridge.client`.
        from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher

        publisher = ServedRelayPublisher(bridge.client, poll_interval=0.5)
        publisher.attach(projection_source=lambda: host.projection)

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

        await bridge.wait_until_done()
    finally:
        for task in emitter_tasks:
            if not task.done():
                task.cancel()
        if emitter_tasks:
            await asyncio.gather(*emitter_tasks, return_exceptions=True)
        if publisher is not None:
            await publisher.aclose()
        if host is not None:
            await host.aclose()
        await bridge.close()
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
