"""ADR-385 Step 4: Native host bridge wiring LogsProtocolHandler onto the shell control channel.

Connects the app-free :class:`LogsViewService` and :class:`LogsProtocolHandler`
to an external ``tldw-shell`` parent over the single ``Canvas/control_protocol.py``
loopback channel (v3).

Opt-in only (ADR-385 Rule 6): :meth:`LogsShellHostBridge.from_environment` returns
``None`` unless the parent shell populated ``CHATBOOK_CANVAS_CONTROL_*``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import os
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Logs.protocol import LogsChangedEvent, LogsProtocolHandler
from tldw_chatbook.Utils.logs_service import LogsViewService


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
    ) -> None:
        self._service = logs_service
        self._handler = LogsProtocolHandler(logs_service, on_report_bug=on_report_bug)
        self._on_shutdown = on_shutdown
        self._client = CanvasControlClient(
            environment,
            runtime_snapshot_id=runtime_snapshot_id,
            handler=self._handle_control_message,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._shutdown_requested = asyncio.Event()
        self._pending_changed: LogsChangedEvent | None = None
        self._flush_task: asyncio.Task[None] | None = None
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
    ) -> LogsShellHostBridge | None:
        """Return a bridge only when launched with ``CHATBOOK_CANVAS_CONTROL_*`` env vars."""
        # Reuse CanvasControlClient's exact presence/partial-env validation.
        probe = CanvasControlClient.from_environment(
            environment,
            runtime_snapshot_id=runtime_snapshot_id,
        )
        if probe is None:
            return None
        return cls(
            environment,
            logs_service=logs_service,
            runtime_snapshot_id=runtime_snapshot_id,
            on_report_bug=on_report_bug,
            on_shutdown=on_shutdown,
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
        """Wait until the shell requests shutdown or closes the control channel."""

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
            if self._shutdown_requested.is_set():
                # Allow CanvasControlClient._dispatch to flush shutdown.response before closing.
                try:
                    await self._client.wait_disconnected(timeout=0.25)
                except ControlProtocolError as err:
                    if err.code != "connection_deadline_exceeded":
                        raise
        finally:
            for task in (shutdown_task, disconnect_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(shutdown_task, disconnect_task, return_exceptions=True)

    async def close(self) -> None:
        """Unbind live log subscription, cancel pending pushes, and close the channel."""
        self.unbind_buffer_handler()
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
            await asyncio.gather(self._flush_task, return_exceptions=True)
        self._flush_task = None
        self._pending_changed = None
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

        Safe to call from any thread once :meth:`start` has captured the running loop.
        """
        event = self._handler.ingest_record(level, name, message, sequence=sequence)
        if event is None:
            return None
        loop = self._loop
        if loop is None or loop.is_closed():
            return event
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._schedule_coalesced_push(event)
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_coalesced_push, event)
        return event

    def _on_buffer_record(
        self, level: str, name: str, message: str, sequence: int
    ) -> None:
        self.publish_record(level, name, message, sequence=sequence)

    def _schedule_coalesced_push(self, event: LogsChangedEvent) -> None:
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

    async def _handle_control_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "health.request":
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "health.response",
                message.request_id,
                None,
                {"status": "ok"},
            )
        if message.message_type == "shutdown.request":
            self._shutdown_requested.set()
            if self._on_shutdown is not None:
                with contextlib.suppress(Exception):
                    self._on_shutdown()
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "shutdown.response",
                message.request_id,
                None,
                {"status": "shutting_down"},
            )
        return await self._handler.handle_message_async(message)


@contextlib.asynccontextmanager
async def suspend_textual_host_for_shell(app: Any) -> AsyncIterator[None]:
    """Guard Textual suspension while an external shell owns the terminal (ADR-385 Rule 3).

    Enforces the exact visibility ordering contract:
    1. Mark ``presentation_hidden = True`` before holding updates so no unseen
       receipts, decision clocks, or notices slip through during teardown.
    2. Hold both ``batch_update()`` and ``suspend()`` while hidden so
       ``WriterThread`` cannot wedge on hidden repaints.
    3. Release ``suspend()`` and ``batch_update()`` FIRST on return, and call
       ``set_presentation_hidden(False)`` ONLY after the terminal driver is
       emitting writes again.
    """
    set_hidden = getattr(app, "set_presentation_hidden", None)
    if callable(set_hidden):
        set_hidden(True)
    try:
        with contextlib.ExitStack() as stack:
            batch_fn = getattr(app, "batch_update", None)
            if callable(batch_fn):
                stack.enter_context(batch_fn())
            suspend_fn = getattr(app, "suspend", None)
            if callable(suspend_fn):
                stack.enter_context(suspend_fn())
            yield
    finally:
        if callable(set_hidden):
            set_hidden(False)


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
