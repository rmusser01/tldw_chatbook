"""ADR-385 Step 4: Native host bridge wiring LogsProtocolHandler onto the shell control channel.

Connects the app-free :class:`LogsViewService` and :class:`LogsProtocolHandler`
to an external ``tldw-shell`` parent over the single ``Canvas/control_protocol.py``
loopback channel (v3).

Opt-in only (ADR-385 Rule 6): :meth:`LogsShellHostBridge.from_environment` returns
``None`` unless the parent shell populated ``CHATBOOK_CANVAS_CONTROL_*``, and
scrubs those keys from mutable environments (such as ``os.environ``) immediately
so child processes (tools, hooks, MCP servers) never inherit the one-use secret
(ADR-385 Rule 4).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, MutableMapping
from typing import Any

from tldw_chatbook.ACP_Interop.protocol import ACPChangedEvent
from tldw_chatbook.Calendar_Interop.protocol import CalendarChangedEvent
from tldw_chatbook.Canvas.control_protocol import (
    _ENV_CHILD_ID,
    _ENV_HOST,
    _ENV_PORT,
    _ENV_SECRET,
    _ENV_VERSION,
    CONTROL_PROTOCOL_VERSION,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Home.protocol import HomeChangedEvent
from tldw_chatbook.Kanban_Interop.protocol import KanbanChangedEvent
from tldw_chatbook.Logs.protocol import LogsChangedEvent, LogsProtocolHandler
from tldw_chatbook.Plugins.protocol import PluginsChangedEvent
from tldw_chatbook.Scheduling.protocol import SchedulesChangedEvent
from tldw_chatbook.Subscriptions.protocol import WatchlistsChangedEvent
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Workflows.protocol import WorkflowsChangedEvent
from tldw_chatbook.Writing_Interop.protocol import WritingChangedEvent

_CONTROL_ENV_KEYS: tuple[str, ...] = (
    _ENV_HOST,
    _ENV_PORT,
    _ENV_CHILD_ID,
    _ENV_SECRET,
    _ENV_VERSION,
)


class LogsShellHostBridge:
    """Host-side bridge serving ``logs.*``, ``health``, and ``shutdown`` to ``tldw-shell``."""

    def __init__(
        self,
        environment: Mapping[str, str],
        *,
        logs_service: LogsViewService,
        runtime_snapshot_id: str,
        on_report_bug: Callable[[], bool] | None = None,
        on_shutdown: Callable[[], None] | None = None,
        console_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        home_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        acp_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        plugins_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        kanban_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        schedules_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        workflows_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        calendar_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        watchlists_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        writing_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None,
    ) -> None:
        self._service = logs_service
        self._handler = LogsProtocolHandler(logs_service, on_report_bug=on_report_bug)
        self._on_shutdown = on_shutdown
        self._console_handler = console_handler
        self._home_handler = home_handler
        self._acp_handler = acp_handler
        self._plugins_handler = plugins_handler
        self._kanban_handler = kanban_handler
        self._schedules_handler = schedules_handler
        self._workflows_handler = workflows_handler
        self._calendar_handler = calendar_handler
        self._watchlists_handler = watchlists_handler
        self._writing_handler = writing_handler
        self._on_handoff = on_handoff
        self._client = CanvasControlClient(
            environment,
            runtime_snapshot_id=runtime_snapshot_id,
            handler=self._handle_control_message,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown_requested = asyncio.Event()
        self._pending_changed: LogsChangedEvent | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._pending_console_changed: tuple[int, bool] | None = None
        self._console_flush_task: asyncio.Task[None] | None = None
        self._pending_home_changed: HomeChangedEvent | None = None
        self._last_sent_home_revision: int | None = None
        self._home_flush_task: asyncio.Task[None] | None = None
        self._pending_acp_changed: ACPChangedEvent | None = None
        self._last_sent_acp_revision: int | None = None
        self._acp_flush_task: asyncio.Task[None] | None = None
        self._pending_plugins_changed: PluginsChangedEvent | None = None
        self._last_sent_plugins_revision: int | None = None
        self._plugins_flush_task: asyncio.Task[None] | None = None
        self._pending_kanban_changed: KanbanChangedEvent | None = None
        self._last_sent_kanban_revision: int | None = None
        self._kanban_flush_task: asyncio.Task[None] | None = None
        self._pending_schedules_changed: SchedulesChangedEvent | None = None
        self._last_sent_schedules_revision: int | None = None
        self._schedules_flush_task: asyncio.Task[None] | None = None
        self._pending_workflows_changed: WorkflowsChangedEvent | None = None
        self._last_sent_workflows_revision: int | None = None
        self._workflows_flush_task: asyncio.Task[None] | None = None
        self._pending_calendar_changed: CalendarChangedEvent | None = None
        self._last_sent_calendar_revision: int | None = None
        self._calendar_flush_task: asyncio.Task[None] | None = None
        self._pending_watchlists_changed: WatchlistsChangedEvent | None = None
        self._last_sent_watchlists_revision: int | None = None
        self._watchlists_flush_task: asyncio.Task[None] | None = None
        self._pending_writing_changed: WritingChangedEvent | None = None
        self._last_sent_writing_revision: int | None = None
        self._writing_flush_task: asyncio.Task[None] | None = None
        self._bound_buffer_handler: Any | None = None

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str],
        *,
        logs_service: LogsViewService,
        runtime_snapshot_id: str,
        on_report_bug: Callable[[], bool] | None = None,
        on_shutdown: Callable[[], None] | None = None,
        console_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        home_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        acp_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        plugins_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        kanban_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        schedules_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        workflows_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        calendar_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        watchlists_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        writing_handler: Callable[[ControlMessage], Awaitable[ControlMessage]] | None = None,
        on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None,
        scrub_environment: bool = True,
    ) -> LogsShellHostBridge | None:
        """Return a bridge only when launched with ``CHATBOOK_CANVAS_CONTROL_*`` env vars.

        When ``environment`` is a ``MutableMapping`` (such as ``os.environ``) and
        ``scrub_environment`` is ``True`` (the default), all five control env vars
        are popped immediately so tools, hooks, and MCP servers never inherit the
        one-use capability secret (ADR-385 Rule 4).
        """
        present = [key in environment for key in _CONTROL_ENV_KEYS]
        if not any(present):
            return None
        snapshot = {key: environment[key] for key in _CONTROL_ENV_KEYS if key in environment}
        if scrub_environment and isinstance(environment, MutableMapping):
            for key in _CONTROL_ENV_KEYS:
                environment.pop(key, None)
        if not all(present):
            raise ControlProtocolError("invalid_spawn_environment")
        return cls(
            snapshot,
            logs_service=logs_service,
            runtime_snapshot_id=runtime_snapshot_id,
            on_report_bug=on_report_bug,
            on_shutdown=on_shutdown,
            console_handler=console_handler,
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
        )

    @property
    def protocol_handler(self) -> LogsProtocolHandler:
        return self._handler

    @property
    def client(self) -> CanvasControlClient:
        return self._client

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_requested.is_set()

    def bind_buffer_handler(self, buffer_handler: Any) -> None:
        """Subscribe to live redacted log records from ``LogsBufferHandler``."""
        if self._bound_buffer_handler is buffer_handler:
            return
        self.unbind_buffer_handler()
        add_fn = getattr(buffer_handler, "add_record_listener", None)
        if callable(add_fn):
            add_fn(self._on_buffer_record)
            self._bound_buffer_handler = buffer_handler

    def unbind_buffer_handler(self) -> None:
        """Unsubscribe from any bound ``LogsBufferHandler``."""
        handler = self._bound_buffer_handler
        self._bound_buffer_handler = None
        if handler is None:
            return
        remove_fn = getattr(handler, "remove_record_listener", None)
        if callable(remove_fn):
            remove_fn(self._on_buffer_record)

    async def start(self) -> None:
        """Connect and authenticate against the parent shell's loopback broker."""
        self._loop = asyncio.get_running_loop()
        await self._client.start()

    async def wait_until_done(self) -> None:
        """Wait until the shell requests shutdown (after reply drains) or closes the channel."""

        async def _wait_disconnect() -> None:
            while True:
                try:
                    await self._client.wait_disconnected(timeout=30.0)
                    return
                except ControlProtocolError as err:
                    if err.code == "connection_deadline_exceeded":
                        continue
                    return

        shutdown_task = asyncio.create_task(self._shutdown_requested.wait())
        disconnect_task = asyncio.create_task(_wait_disconnect())
        try:
            await asyncio.wait(
                {shutdown_task, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            for task in (shutdown_task, disconnect_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(shutdown_task, disconnect_task, return_exceptions=True)

    async def close(self) -> None:
        """Unbind live log subscription, cancel pending pushes, and close the channel."""
        self.unbind_buffer_handler()
        self._loop = None
        tasks = [
            task
            for task in (
                self._flush_task,
                self._console_flush_task,
                self._home_flush_task,
                self._acp_flush_task,
                self._plugins_flush_task,
                self._kanban_flush_task,
                self._schedules_flush_task,
                self._workflows_flush_task,
                self._calendar_flush_task,
                self._watchlists_flush_task,
                self._writing_flush_task,
            )
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._flush_task = None
        self._pending_changed = None
        self._console_flush_task = None
        self._pending_console_changed = None
        self._home_flush_task = None
        self._pending_home_changed = None
        self._last_sent_home_revision = None
        self._acp_flush_task = None
        self._pending_acp_changed = None
        self._last_sent_acp_revision = None
        self._plugins_flush_task = None
        self._pending_plugins_changed = None
        self._last_sent_plugins_revision = None
        self._kanban_flush_task = None
        self._pending_kanban_changed = None
        self._last_sent_kanban_revision = None
        self._schedules_flush_task = None
        self._pending_schedules_changed = None
        self._last_sent_schedules_revision = None
        self._workflows_flush_task = None
        self._pending_workflows_changed = None
        self._last_sent_workflows_revision = None
        self._calendar_flush_task = None
        self._pending_calendar_changed = None
        self._last_sent_calendar_revision = None
        self._watchlists_flush_task = None
        self._pending_watchlists_changed = None
        self._last_sent_watchlists_revision = None
        self._writing_flush_task = None
        self._pending_writing_changed = None
        self._last_sent_writing_revision = None
        await self._client.aclose()

    def publish_record(
        self,
        level: str,
        name: str,
        message: str,
        *,
        sequence: int | None = None,
    ) -> LogsChangedEvent | None:
        """Ingest a log record and schedule a coalesced ``logs.changed`` push.

        Safe to call from any thread once :meth:`start` has captured the running loop:
        off-loop callers marshal both ingestion and push scheduling onto the event loop
        so ``LogsProtocolHandler`` and ``LogsViewService`` stay strictly single-threaded.
        """
        loop = self._loop
        if loop is not None:
            if loop.is_closed():
                return None
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not loop:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(
                        self._ingest_and_schedule, level, name, message, sequence
                    )
                return None
        return self._ingest_and_schedule(level, name, message, sequence)

    def _ingest_and_schedule(
        self,
        level: str,
        name: str,
        message: str,
        sequence: int | None,
    ) -> LogsChangedEvent | None:
        event = self._handler.ingest_record(level, name, message, sequence=sequence)
        if event is not None and self._loop is not None and not self._loop.is_closed():
            self._schedule_coalesced_push(event)
        return event

    def _on_buffer_record(
        self, level: str, name: str, message: str, sequence: int
    ) -> None:
        self.publish_record(level, name, message, sequence=sequence)

    def _schedule_coalesced_push(self, event: LogsChangedEvent) -> None:
        if (
            self._pending_changed is not None
            and event.revision < self._pending_changed.revision
        ):
            return
        self._pending_changed = event
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._flush_pending_changed())

    async def _flush_pending_changed(self) -> None:
        while self._pending_changed is not None:
            event = self._pending_changed
            self._pending_changed = None
            try:
                await self._client.send_logs_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_console_changed(
        self, sequence: int, *, reset_required: bool = False
    ) -> None:
        """Schedule a coalesced content-free ``console.changed`` push (ADR-385 Q6).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        Preserves ``reset_required=True`` across coalesced pushes until flushed.
        """
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if type(reset_required) is not bool:
            raise TypeError("reset_required must be a bool")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_console_push, sequence, reset_required
                )
            return
        self._schedule_coalesced_console_push(sequence, reset_required)

    def _schedule_coalesced_console_push(
        self, sequence: int, reset_required: bool
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if self._pending_console_changed is not None:
            prev_seq, prev_reset = self._pending_console_changed
            sequence = max(prev_seq, sequence)
            reset_required = prev_reset or reset_required
        self._pending_console_changed = (sequence, reset_required)
        if self._console_flush_task is None or self._console_flush_task.done():
            self._console_flush_task = asyncio.create_task(
                self._flush_pending_console_changed()
            )

    async def _flush_pending_console_changed(self) -> None:
        while self._pending_console_changed is not None:
            sequence, reset_required = self._pending_console_changed
            self._pending_console_changed = None
            payload: dict[str, Any] = {"sequence": sequence}
            if reset_required:
                payload["reset_required"] = True
            try:
                await self._client.send_relay_event("console.changed", payload)
            except ControlProtocolError:
                return

    def publish_home_changed(self, event: HomeChangedEvent) -> None:
        """Schedule a coalesced ``home.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, HomeChangedEvent):
            raise TypeError("event must be a HomeChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_coalesced_home_push, event)
            return
        self._schedule_coalesced_home_push(event)

    def _schedule_coalesced_home_push(self, event: HomeChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_home_revision is not None
            and event.revision < self._last_sent_home_revision
        ):
            return
        if (
            self._pending_home_changed is not None
            and event.revision < self._pending_home_changed.revision
        ):
            return
        self._pending_home_changed = event
        if self._home_flush_task is None or self._home_flush_task.done():
            self._home_flush_task = asyncio.create_task(
                self._flush_pending_home_changed()
            )

    async def _flush_pending_home_changed(self) -> None:
        while self._pending_home_changed is not None:
            event = self._pending_home_changed
            self._pending_home_changed = None
            if (
                self._last_sent_home_revision is not None
                and event.revision < self._last_sent_home_revision
            ):
                continue
            self._last_sent_home_revision = event.revision
            try:
                await self._client.send_home_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_acp_changed(self, event: ACPChangedEvent) -> None:
        """Schedule a coalesced ``acp.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, ACPChangedEvent):
            raise TypeError("event must be an ACPChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_coalesced_acp_push, event)
            return
        self._schedule_coalesced_acp_push(event)

    def _schedule_coalesced_acp_push(self, event: ACPChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_acp_revision is not None
            and event.revision < self._last_sent_acp_revision
        ):
            return
        if (
            self._pending_acp_changed is not None
            and event.revision < self._pending_acp_changed.revision
        ):
            return
        self._pending_acp_changed = event
        if self._acp_flush_task is None or self._acp_flush_task.done():
            self._acp_flush_task = asyncio.create_task(
                self._flush_pending_acp_changed()
            )

    async def _flush_pending_acp_changed(self) -> None:
        while self._pending_acp_changed is not None:
            event = self._pending_acp_changed
            self._pending_acp_changed = None
            if (
                self._last_sent_acp_revision is not None
                and event.revision < self._last_sent_acp_revision
            ):
                continue
            self._last_sent_acp_revision = event.revision
            try:
                await self._client.send_acp_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_plugins_changed(self, event: PluginsChangedEvent) -> None:
        """Schedule a coalesced ``plugins.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, PluginsChangedEvent):
            raise TypeError("event must be a PluginsChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_plugins_push, event
                )
            return
        self._schedule_coalesced_plugins_push(event)

    def _schedule_coalesced_plugins_push(self, event: PluginsChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_plugins_revision is not None
            and event.revision < self._last_sent_plugins_revision
        ):
            return
        if (
            self._pending_plugins_changed is not None
            and event.revision < self._pending_plugins_changed.revision
        ):
            return
        self._pending_plugins_changed = event
        if self._plugins_flush_task is None or self._plugins_flush_task.done():
            self._plugins_flush_task = asyncio.create_task(
                self._flush_pending_plugins_changed()
            )

    async def _flush_pending_plugins_changed(self) -> None:
        while self._pending_plugins_changed is not None:
            event = self._pending_plugins_changed
            self._pending_plugins_changed = None
            if (
                self._last_sent_plugins_revision is not None
                and event.revision < self._last_sent_plugins_revision
            ):
                continue
            self._last_sent_plugins_revision = event.revision
            try:
                await self._client.send_plugins_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_kanban_changed(self, event: KanbanChangedEvent) -> None:
        """Schedule a coalesced ``kanban.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, KanbanChangedEvent):
            raise TypeError("event must be a KanbanChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_kanban_push, event
                )
            return
        self._schedule_coalesced_kanban_push(event)

    def _schedule_coalesced_kanban_push(self, event: KanbanChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_kanban_revision is not None
            and event.revision < self._last_sent_kanban_revision
        ):
            return
        if (
            self._pending_kanban_changed is not None
            and event.revision < self._pending_kanban_changed.revision
        ):
            return
        self._pending_kanban_changed = event
        if self._kanban_flush_task is None or self._kanban_flush_task.done():
            self._kanban_flush_task = asyncio.create_task(
                self._flush_pending_kanban_changed()
            )

    async def _flush_pending_kanban_changed(self) -> None:
        while self._pending_kanban_changed is not None:
            event = self._pending_kanban_changed
            self._pending_kanban_changed = None
            if (
                self._last_sent_kanban_revision is not None
                and event.revision < self._last_sent_kanban_revision
            ):
                continue
            self._last_sent_kanban_revision = event.revision
            try:
                await self._client.send_kanban_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_schedules_changed(self, event: SchedulesChangedEvent) -> None:
        """Schedule a coalesced ``schedules.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, SchedulesChangedEvent):
            raise TypeError("event must be a SchedulesChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_schedules_push, event
                )
            return
        self._schedule_coalesced_schedules_push(event)

    def _schedule_coalesced_schedules_push(
        self, event: SchedulesChangedEvent
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_schedules_revision is not None
            and event.revision < self._last_sent_schedules_revision
        ):
            return
        if (
            self._pending_schedules_changed is not None
            and event.revision < self._pending_schedules_changed.revision
        ):
            return
        self._pending_schedules_changed = event
        if (
            self._schedules_flush_task is None
            or self._schedules_flush_task.done()
        ):
            self._schedules_flush_task = asyncio.create_task(
                self._flush_pending_schedules_changed()
            )

    async def _flush_pending_schedules_changed(self) -> None:
        while self._pending_schedules_changed is not None:
            event = self._pending_schedules_changed
            self._pending_schedules_changed = None
            if (
                self._last_sent_schedules_revision is not None
                and event.revision < self._last_sent_schedules_revision
            ):
                continue
            self._last_sent_schedules_revision = event.revision
            try:
                await self._client.send_schedules_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_workflows_changed(self, event: WorkflowsChangedEvent) -> None:
        """Schedule a coalesced ``workflows.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, WorkflowsChangedEvent):
            raise TypeError("event must be a WorkflowsChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_workflows_push, event
                )
            return
        self._schedule_coalesced_workflows_push(event)

    def _schedule_coalesced_workflows_push(self, event: WorkflowsChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_workflows_revision is not None
            and event.revision < self._last_sent_workflows_revision
        ):
            return
        if (
            self._pending_workflows_changed is not None
            and event.revision < self._pending_workflows_changed.revision
        ):
            return
        self._pending_workflows_changed = event
        if self._workflows_flush_task is None or self._workflows_flush_task.done():
            self._workflows_flush_task = asyncio.create_task(
                self._flush_pending_workflows_changed()
            )

    async def _flush_pending_workflows_changed(self) -> None:
        while self._pending_workflows_changed is not None:
            event = self._pending_workflows_changed
            self._pending_workflows_changed = None
            if (
                self._last_sent_workflows_revision is not None
                and event.revision < self._last_sent_workflows_revision
            ):
                continue
            self._last_sent_workflows_revision = event.revision
            try:
                await self._client.send_workflows_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_calendar_changed(self, event: CalendarChangedEvent) -> None:
        """Schedule a coalesced ``calendar.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, CalendarChangedEvent):
            raise TypeError("event must be a CalendarChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_calendar_push, event
                )
            return
        self._schedule_coalesced_calendar_push(event)

    def _schedule_coalesced_calendar_push(self, event: CalendarChangedEvent) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_calendar_revision is not None
            and event.revision < self._last_sent_calendar_revision
        ):
            return
        if (
            self._pending_calendar_changed is not None
            and event.revision < self._pending_calendar_changed.revision
        ):
            return
        self._pending_calendar_changed = event
        if self._calendar_flush_task is None or self._calendar_flush_task.done():
            self._calendar_flush_task = asyncio.create_task(
                self._flush_pending_calendar_changed()
            )

    async def _flush_pending_calendar_changed(self) -> None:
        while self._pending_calendar_changed is not None:
            event = self._pending_calendar_changed
            self._pending_calendar_changed = None
            if (
                self._last_sent_calendar_revision is not None
                and event.revision < self._last_sent_calendar_revision
            ):
                continue
            self._last_sent_calendar_revision = event.revision
            try:
                await self._client.send_calendar_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_watchlists_changed(self, event: WatchlistsChangedEvent) -> None:
        """Schedule a coalesced ``watchlists.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, WatchlistsChangedEvent):
            raise TypeError("event must be a WatchlistsChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_watchlists_push, event
                )
            return
        self._schedule_coalesced_watchlists_push(event)

    def _schedule_coalesced_watchlists_push(
        self, event: WatchlistsChangedEvent
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_watchlists_revision is not None
            and event.revision < self._last_sent_watchlists_revision
        ):
            return
        if (
            self._pending_watchlists_changed is not None
            and event.revision < self._pending_watchlists_changed.revision
        ):
            return
        self._pending_watchlists_changed = event
        if self._watchlists_flush_task is None or self._watchlists_flush_task.done():
            self._watchlists_flush_task = asyncio.create_task(
                self._flush_pending_watchlists_changed()
            )

    async def _flush_pending_watchlists_changed(self) -> None:
        while self._pending_watchlists_changed is not None:
            event = self._pending_watchlists_changed
            self._pending_watchlists_changed = None
            if (
                self._last_sent_watchlists_revision is not None
                and event.revision < self._last_sent_watchlists_revision
            ):
                continue
            self._last_sent_watchlists_revision = event.revision
            try:
                await self._client.send_watchlists_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    def publish_writing_changed(self, event: WritingChangedEvent) -> None:
        """Schedule a coalesced ``writing.changed`` push (latest-wins by revision).

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        if not isinstance(event, WritingChangedEvent):
            raise TypeError("event must be a WritingChangedEvent")
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(
                    self._schedule_coalesced_writing_push, event
                )
            return
        self._schedule_coalesced_writing_push(event)

    def _schedule_coalesced_writing_push(
        self, event: WritingChangedEvent
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if (
            self._last_sent_writing_revision is not None
            and event.revision < self._last_sent_writing_revision
        ):
            return
        if (
            self._pending_writing_changed is not None
            and event.revision < self._pending_writing_changed.revision
        ):
            return
        self._pending_writing_changed = event
        if self._writing_flush_task is None or self._writing_flush_task.done():
            self._writing_flush_task = asyncio.create_task(
                self._flush_pending_writing_changed()
            )

    async def _flush_pending_writing_changed(self) -> None:
        while self._pending_writing_changed is not None:
            event = self._pending_writing_changed
            self._pending_writing_changed = None
            if (
                self._last_sent_writing_revision is not None
                and event.revision < self._last_sent_writing_revision
            ):
                continue
            self._last_sent_writing_revision = event.revision
            try:
                await self._client.send_writing_changed_event(event.to_payload())
            except ControlProtocolError:
                return

    async def send_handoff_returned(
        self,
        handoff_id: str,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> None:
        """Push ``shell.handoff.returned`` once the Textual host has released the terminal."""
        payload: dict[str, Any] = {
            "handoff_id": handoff_id,
            "return_destination": return_destination,
        }
        if late_keys:
            payload["late_keys"] = list(late_keys)
        if reason is not None:
            payload["reason"] = reason
        await self._client.send_relay_event("shell.handoff.returned", payload)

    @staticmethod
    def _sanitize_handoff_reason(raw: Any, fallback: str = "handoff_refused") -> str:
        if not isinstance(raw, str):
            return fallback
        cleaned = "".join(ch for ch in raw if 0x20 <= ord(ch) <= 0x7E).strip()
        if not cleaned:
            return fallback
        return cleaned[:128]

    async def _handle_control_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "health.request":
            health_payload: dict[str, Any] = {"status": "ok"}
            if self._on_handoff is not None:
                health_payload["handoff_supported"] = True
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "health.response",
                message.request_id,
                None,
                health_payload,
            )
        if message.message_type == "shell.handoff.request":
            handoff_id = str(message.payload["handoff_id"])
            destination = str(message.payload["destination"])
            late_keys = list(message.payload.get("late_keys") or [])
            if self._on_handoff is None:
                return ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "shell.handoff.response",
                    message.request_id,
                    None,
                    {
                        "handoff_id": handoff_id,
                        "accepted": False,
                        "reason": "handoff_unavailable",
                    },
                )
            try:
                accepted, reason = await self._on_handoff(
                    handoff_id, destination, late_keys
                )
            except Exception as err:  # noqa: BLE001 -- host handoff failure must not drop channel
                return ControlMessage(
                    CONTROL_PROTOCOL_VERSION,
                    "shell.handoff.response",
                    message.request_id,
                    None,
                    {
                        "handoff_id": handoff_id,
                        "accepted": False,
                        "reason": self._sanitize_handoff_reason(
                            f"handoff_error:{type(err).__name__}",
                            fallback="handoff_error",
                        ),
                    },
                )
            resp_payload: dict[str, Any] = {
                "handoff_id": handoff_id,
                "accepted": bool(accepted),
            }
            if accepted:
                resp_payload["destination"] = destination
            else:
                resp_payload["reason"] = self._sanitize_handoff_reason(reason)
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "shell.handoff.response",
                message.request_id,
                None,
                resp_payload,
            )
        if message.message_type == "shutdown.request":
            if self._on_shutdown is not None:
                with contextlib.suppress(Exception):
                    self._on_shutdown()
            # Signal _shutdown_requested only AFTER CanvasControlClient._dispatch
            # finishes writing & draining shutdown.response (Carbon I5).
            dispatch_task = asyncio.current_task()
            if dispatch_task is not None:
                dispatch_task.add_done_callback(lambda _t: self._shutdown_requested.set())
            else:
                self._shutdown_requested.set()
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "shutdown.response",
                message.request_id,
                None,
                {"status": "shutting_down"},
            )
        if message.message_type.startswith("console."):
            if self._console_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._console_handler(message)
        if message.message_type.startswith("home."):
            if self._home_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._home_handler(message)
        if message.message_type.startswith("acp."):
            if self._acp_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._acp_handler(message)
        if message.message_type.startswith("plugins."):
            if self._plugins_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._plugins_handler(message)
        if message.message_type.startswith("kanban."):
            if self._kanban_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._kanban_handler(message)
        if message.message_type.startswith("schedules."):
            if self._schedules_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._schedules_handler(message)
        if message.message_type.startswith("workflows."):
            if self._workflows_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._workflows_handler(message)
        if message.message_type.startswith("calendar."):
            if self._calendar_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._calendar_handler(message)
        if message.message_type.startswith("watchlists."):
            if self._watchlists_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._watchlists_handler(message)
        if message.message_type.startswith("writing."):
            if self._writing_handler is None:
                raise ControlProtocolError("authority_unavailable")
            return await self._writing_handler(message)
        return await self._handler.handle_message_async(message)


@contextlib.asynccontextmanager
async def suspend_textual_host_for_shell(app: Any) -> AsyncIterator[None]:
    """Guard Textual suspension while an external shell owns the terminal (ADR-385 Rule 3).

    Enforces the exact visibility and driver-resume invariants:
    1. Reject drivers that cannot suspend (e.g. served WebDriver) BEFORE toggling
       ``presentation_hidden``.
    2. Mark ``presentation_hidden = True`` before holding updates so no unseen
       receipts, decision clocks, or notices slip through during teardown.
    3. Hold both ``batch_update()`` and ``suspend()`` while preserving host
       ``sys.stdout``/``sys.stderr`` redirections (Textual's ``suspend()``
       redirects to ``sys.__stdout__``/``sys.__stderr__``).
    4. Catch any body ``BaseException`` (including ``asyncio.CancelledError``)
       inside the ``ExitStack`` so Textual's non-``try/finally`` ``App.suspend()``
       always runs ``resume_application_mode()`` before ``batch_update()`` exits
       and before ``set_presentation_hidden(False)`` runs, then re-raise.
    """
    driver = getattr(app, "_driver", None)
    if driver is not None and not getattr(driver, "can_suspend", True):
        raise RuntimeError("Textual driver does not support suspend for shell handoff")

    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    set_hidden = getattr(app, "set_presentation_hidden", None)
    hidden_entered = False
    captured: BaseException | None = None
    try:
        with contextlib.ExitStack() as stack:
            if callable(set_hidden):
                set_hidden(True)
                hidden_entered = True
            batch_fn = getattr(app, "batch_update", None)
            if callable(batch_fn):
                stack.enter_context(batch_fn())
            suspend_fn = getattr(app, "suspend", None)
            if callable(suspend_fn):
                stack.enter_context(suspend_fn())
            # Keep quiet-start stream redirections active across App.suspend().
            stack.enter_context(contextlib.redirect_stdout(saved_stdout))
            stack.enter_context(contextlib.redirect_stderr(saved_stderr))
            try:
                yield
            except BaseException as exc:
                # Let ExitStack exit cleanly (None, None, None) so App.suspend()
                # always executes resume_application_mode() before re-raising.
                captured = exc
    finally:
        if hidden_entered and callable(set_hidden):
            set_hidden(False)
    if captured is not None:
        raise captured


def _build_demo_logs_service() -> tuple[LogsViewService, list[tuple[str, str, str]]]:
    """Build an in-memory profile-free LogsViewService for loopback smoke/integration runs."""
    records: list[tuple[str, str, str]] = [
        (
            "DEBUG",
            "tldw.host.trace",
            "2026-12-28 09:00:00 - tldw.host.trace - DEBUG - trace startup detail",
        ),
        (
            "INFO",
            "tldw.host.boot",
            "2026-12-28 09:00:01 - tldw.host.boot - INFO - host bridge ready",
        ),
        (
            "WARNING",
            "tldw.host.sync",
            "2026-12-28 09:00:02 - tldw.host.sync - WARNING - slow remote response",
        ),
        (
            "ERROR",
            "tldw.host.auth",
            "2026-12-28 09:00:03 - tldw.host.auth - ERROR - provider request failed",
        ),
    ]
    persisted: dict[str, Any] = {"last_level_chip": "info", "last_filter": ""}

    def _read_buffer_snapshot() -> tuple[int, tuple[tuple[str, str, str], ...]]:
        return len(records), tuple(records)

    def _read_all_lines() -> tuple[str, ...]:
        return tuple(msg for _lvl, _name, msg in records)

    def _read_setting(_section: str, key: str, default: Any = None) -> Any:
        return persisted.get(key, default)

    def _save_settings(updates: dict[str, Any]) -> None:
        persisted.update(updates.get("logs", {}))

    service = LogsViewService(
        read_buffer_snapshot=_read_buffer_snapshot,
        read_all_lines=_read_all_lines,
        read_setting=_read_setting,
        save_settings=_save_settings,
    )
    return service, records


async def _run_standalone_bridge(
    *,
    seed_demo: bool,
    emit_after_ms: int | None,
) -> int:
    """Connect to a parent ``tldw-shell`` broker and serve Logs RPCs until shutdown."""
    if seed_demo:
        service, records = _build_demo_logs_service()
    else:
        records = []
        service = LogsViewService(
            read_buffer_snapshot=lambda: (len(records), tuple(records)),
            read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
            read_setting=lambda _s, _k, default=None: default,
            save_settings=lambda _u: None,
        )

    snapshot_id = hashlib.sha256(
        f"logs-shell-host-{os.getpid()}".encode("utf-8")
    ).hexdigest()
    bridge = LogsShellHostBridge.from_environment(
        os.environ,
        logs_service=service,
        runtime_snapshot_id=snapshot_id,
    )
    if bridge is None:
        print(
            "LogsShellHostBridge requires CHATBOOK_CANVAS_CONTROL_* environment variables.",
            file=sys.stderr,
        )
        return 2

    await bridge.start()
    emitter_task: asyncio.Task[None] | None = None
    if emit_after_ms is not None and emit_after_ms >= 0:

        async def _emit_later() -> None:
            await asyncio.sleep(emit_after_ms / 1000.0)
            new_rec = (
                "ERROR",
                "tldw.host.live",
                "2026-12-28 09:00:10 - tldw.host.live - ERROR - live push event from python host",
            )
            records.append(new_rec)
            bridge.publish_record(*new_rec, sequence=len(records))

        emitter_task = asyncio.create_task(_emit_later())

    try:
        await bridge.wait_until_done()
    finally:
        if emitter_task is not None and not emitter_task.done():
            emitter_task.cancel()
            await asyncio.gather(emitter_task, return_exceptions=True)
        await bridge.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tldw_chatbook.Logs.shell_host_bridge",
        description="Run the opt-in ADR-385 Logs host bridge for tldw-shell.",
    )
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Seed deterministic in-memory sample log records (zero profile I/O).",
    )
    parser.add_argument(
        "--emit-after-ms",
        type=int,
        default=None,
        help="Optional test hook: emit one live ERROR log record after N milliseconds.",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(
            _run_standalone_bridge(
                seed_demo=bool(args.seed_demo),
                emit_after_ms=args.emit_after_ms,
            )
        )
    except ControlProtocolError as err:
        print(f"logs host bridge protocol error: {err.code}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
