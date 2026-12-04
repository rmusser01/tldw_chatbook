"""Handler for scheduled reminder tasks."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any, Callable

from tldw_chatbook.Notifications.client_notifications_db import ClientNotificationsDB
from tldw_chatbook.Notifications.notification_dispatch_service import (
    NotificationDispatchService,
)


class ReminderHandler:
    """Dispatch a reminder notification for a scheduled task."""

    def __init__(
        self,
        dispatch_service: NotificationDispatchService,
        notify: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize the handler.

        Args:
            dispatch_service: Service used to persist the reminder as an
                inbox notification and attempt transient (toast) delivery.
            notify: The app's bound ``notify``; dispatch() attempts transient
                toast delivery only when given one.
        """
        self.dispatch_service = dispatch_service
        self.notify = notify

    async def handle(self, task: dict[str, Any]) -> None:
        """Dispatch a reminder notification.

        Args:
            task: A scheduled task row from ``reminder_tasks``.
        """
        dispatch = partial(
            self.dispatch_service.dispatch,
            category="reminder",
            title=task.get("title", "Reminder"),
            message=task.get("body") or "",
            source_entity_kind="scheduled_task",
            source_entity_id=task.get("id"),
        )

        store = self.dispatch_service.store
        if not isinstance(store, ClientNotificationsDB) or store.is_memory_db:
            dispatch(notify=self.notify)
            return

        loop = asyncio.get_running_loop()
        notify = self.notify

        def present(*args: Any, **kwargs: Any) -> None:
            if notify is not None:
                loop.call_soon_threadsafe(partial(notify, *args, **kwargs))

        def persist() -> None:
            try:
                dispatch(notify=present if notify is not None else None)
            finally:
                # The file store keeps one SQLite connection per thread.
                store.close()

        writer = asyncio.create_task(asyncio.to_thread(persist))
        try:
            await asyncio.shield(writer)
        except asyncio.CancelledError:
            # The SQLite transaction may already be in progress. Keep ownership
            # until its connection is closed before allowing scheduler shutdown.
            while not writer.done():
                try:
                    await asyncio.shield(writer)
                except asyncio.CancelledError:
                    continue
            writer.result()
            raise

    async def __call__(self, task: dict[str, Any]) -> None:
        """Allow the handler to be invoked directly by the scheduler loop."""
        await self.handle(task)
