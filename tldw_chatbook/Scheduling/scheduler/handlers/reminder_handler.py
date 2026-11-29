"""Handler for scheduled reminder tasks."""

from __future__ import annotations

from typing import Any, Callable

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
        self.dispatch_service.dispatch(
            notify=self.notify,
            category="reminder",
            title=task.get("title", "Reminder"),
            message=task.get("body") or "",
            source_entity_kind="scheduled_task",
            source_entity_id=task.get("id"),
        )

    async def __call__(self, task: dict[str, Any]) -> None:
        """Allow the handler to be invoked directly by the scheduler loop."""
        await self.handle(task)
