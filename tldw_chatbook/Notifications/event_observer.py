"""Transport-pluggable observer for normalized realtime events."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from tldw_chatbook.Notifications.event_cursor_store import (
    CursorAdvanceResult,
    CursorAdvanceStatus,
)
from tldw_chatbook.runtime_policy.server_parity_models import (
    EventCursor,
    NormalizedEventRecord,
    SourceAuthority,
)


class EventStreamTransport(Protocol):
    def stream(self, cursor: EventCursor) -> Any: ...


class EventCursorStateStore(Protocol):
    def get_cursor(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        stream_name: str,
        stream_instance_id: str,
        authenticated_principal_id: str | None = None,
    ) -> EventCursor: ...

    def is_duplicate_event(self, event: NormalizedEventRecord) -> bool: ...

    def acknowledge_event(
        self,
        event: NormalizedEventRecord,
        *,
        expected_cursor: str | None,
    ) -> CursorAdvanceResult: ...

    def remember_event(self, event: NormalizedEventRecord) -> Any: ...

    def reset_cursor(
        self, cursor: EventCursor, *, reason: str = "stale_cursor"
    ) -> CursorAdvanceResult: ...


class StaleCursorError(RuntimeError):
    """Raised by a transport when a cursor is too old and must be requeried."""


class UnsupportedCursorError(RuntimeError):
    """Raised by a transport when a stream cannot resume from a cursor."""


Handler = Callable[[NormalizedEventRecord], bool | Awaitable[bool]]
Backoff = Callable[[int], None | Awaitable[None]]


@dataclass(frozen=True, slots=True)
class EventObserverResult:
    handled_events: int
    reset: CursorAdvanceResult | None = None
    cancelled: bool = False


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class _CancelledByEvent(Exception):
    pass


async def _await_with_cancel(
    awaitable: Awaitable[Any], cancel_event: asyncio.Event | None
) -> Any:
    if cancel_event is None:
        return await awaitable
    if cancel_event.is_set():
        # A transport or handler can set the event while returning its awaitable.
        # Submitting a fresh coroutine would start it under Textual's eager factory.
        if isinstance(awaitable, asyncio.Future):
            awaitable.cancel()
            await asyncio.gather(awaitable, return_exceptions=True)
        elif callable(close := getattr(awaitable, "close", None)):
            close()
        raise _CancelledByEvent

    task = asyncio.ensure_future(awaitable)
    watcher = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {task, watcher}, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done:
            return task.result()
        raise _CancelledByEvent
    finally:
        task.cancel()
        watcher.cancel()
        drained = asyncio.gather(task, watcher, return_exceptions=True)
        cancelled = False
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                # A Textual worker can be cancelled repeatedly during cooperative
                # stream teardown; keep draining before letting iterator.aclose run.
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError


async def _maybe_await_with_cancel(
    value: Any, cancel_event: asyncio.Event | None
) -> Any:
    if inspect.isawaitable(value):
        return await _await_with_cancel(value, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        raise _CancelledByEvent
    return value


async def _close_iterator(iterator: Any) -> None:
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose):
        await _maybe_await(aclose())


async def bounded_exponential_backoff(
    attempt: int,
    *,
    base_delay: float = 0.25,
    max_delay: float = 5.0,
) -> None:
    await asyncio.sleep(min(max_delay, base_delay * (2 ** max(0, attempt - 1))))


class EventObserver:
    def __init__(
        self,
        *,
        store: EventCursorStateStore,
        transport: EventStreamTransport,
        backoff: Backoff | None = None,
    ) -> None:
        self.store = store
        self.transport = transport
        self.backoff = backoff or bounded_exponential_backoff

    async def run(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        stream_name: str,
        stream_instance_id: str,
        handler: Handler,
        authenticated_principal_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        max_events: int | None = None,
        max_reconnects: int = 0,
    ) -> EventObserverResult:
        handled_events = 0
        reconnects = 0
        last_reset: CursorAdvanceResult | None = None

        while True:
            if cancel_event is not None and cancel_event.is_set():
                return EventObserverResult(
                    handled_events=handled_events, reset=last_reset, cancelled=True
                )

            cursor = self.store.get_cursor(
                source_authority=source_authority,
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                stream_name=stream_name,
                stream_instance_id=stream_instance_id,
            )
            expected_ack_cursor = cursor.cursor

            try:
                stream = self.transport.stream(cursor)
                iterator = stream.__aiter__()
                try:
                    while True:
                        try:
                            event = await _await_with_cancel(
                                anext(iterator), cancel_event
                            )
                        except StopAsyncIteration:
                            return EventObserverResult(
                                handled_events=handled_events, reset=last_reset
                            )

                        if cancel_event is not None and cancel_event.is_set():
                            return EventObserverResult(
                                handled_events=handled_events,
                                reset=last_reset,
                                cancelled=True,
                            )
                        if self.store.is_duplicate_event(event):
                            continue

                        should_ack = bool(
                            await _maybe_await_with_cancel(handler(event), cancel_event)
                        )
                        handled_events += 1
                        if should_ack:
                            advance = self.store.acknowledge_event(
                                event, expected_cursor=expected_ack_cursor
                            )
                            if advance.status is CursorAdvanceStatus.ADVANCED:
                                self.store.remember_event(event)
                                expected_ack_cursor = advance.cursor.cursor
                            elif advance.status is not CursorAdvanceStatus.STALE_RESET:
                                self.store.remember_event(event)
                            else:
                                last_reset = advance

                        if max_events is not None and handled_events >= max_events:
                            return EventObserverResult(
                                handled_events=handled_events, reset=last_reset
                            )
                finally:
                    await _close_iterator(iterator)

            except _CancelledByEvent:
                return EventObserverResult(
                    handled_events=handled_events, reset=last_reset, cancelled=True
                )
            except StaleCursorError:
                last_reset = self.store.reset_cursor(cursor, reason="stale_cursor")
            except UnsupportedCursorError:
                last_reset = self.store.reset_cursor(
                    cursor, reason="unsupported_cursor"
                )
            except Exception:
                if reconnects >= max_reconnects:
                    raise

            reconnects += 1
            if reconnects > max_reconnects:
                return EventObserverResult(
                    handled_events=handled_events, reset=last_reset
                )
            try:
                await _maybe_await_with_cancel(self.backoff(reconnects), cancel_event)
            except _CancelledByEvent:
                return EventObserverResult(
                    handled_events=handled_events, reset=last_reset, cancelled=True
                )
