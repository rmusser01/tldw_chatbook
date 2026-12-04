"""Exercise public reminder mutations after the scheduler has selected its due batch."""

import asyncio
from datetime import datetime, timedelta, UTC
import pytest
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.scheduler.loop import SchedulerLoop
from tldw_chatbook.Scheduling.scheduler.handlers.reminder_handler import ReminderHandler
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.Notifications.client_notifications_db import ClientNotificationsDB
from tldw_chatbook.Notifications.notification_dispatch_service import (
    NotificationDispatchService,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["control", "disable", "delete", "postpone", "edit", "manual"]
)
async def test_scheduled_snapshot_honors_acknowledged_changes(tmp_path, mode):
    now = datetime.now(UTC).replace(microsecond=0)
    db = ScheduledTasksDB(tmp_path / "tasks.db")
    inbox = ClientNotificationsDB(tmp_path / "inbox.db")
    try:
        reminder_handler = ReminderHandler(NotificationDispatchService(inbox))
        started = asyncio.Event()
        release = asyncio.Event()

        async def handler(task):
            if task["title"] == "first":
                started.set()
                await release.wait()
            await reminder_handler(task)

        sched = SchedulerLoop(db, handlers={"reminder": handler}, clock=lambda: now)
        api = SchedulingService(db, on_queue_changed=sched.request_reload)
        for pos, title in [(1, "first"), (0, "second")]:
            due = now - timedelta(seconds=pos)
            task_id = db.create_reminder_task(
                "local",
                title,
                schedule_kind="one_time",
                run_at=due.isoformat(),
                timezone="UTC",
                next_run_at=due.isoformat(),
                enabled=True,
            )
        sched.queue.load()
        tick = asyncio.create_task(sched.tick())
        await asyncio.wait_for(started.wait(), 2)
        if mode == "disable":
            edit = await api.update_reminder(
                task_id, {"enabled": False}, owner_id="local"
            )
        elif mode == "delete":
            edit = await api.delete_reminder(task_id, owner_id="local")
        elif mode == "postpone":
            edit = await api.update_reminder(
                task_id,
                {"run_at": (now + timedelta(days=1)).isoformat()},
                owner_id="local",
            )
        elif mode == "manual":
            edit = await api.run_reminder_now(task_id, loop=sched)
        elif mode == "edit":
            edit = await api.update_reminder(
                task_id, {"title": "new title", "body": "new body"}, owner_id="local"
            )
        else:
            edit = True
        before = db.get_reminder_task(task_id)
        release.set()
        await asyncio.wait_for(tick, 4)
        after = db.get_reminder_task(task_id)
        notes = inbox.list_notifications()

        assert edit
        second = [n for n in notes if n["title"] != "first"]
        if mode in {"disable", "delete", "postpone"}:
            assert not second
            assert not db.list_task_runs(task_id)
            assert after == before
        else:
            assert len(second) == 1
            assert len(db.list_task_runs(task_id)) == 1
            if mode == "edit":
                assert second[0]["title"] == before["title"]
                assert second[0]["message"] == before["body"]
    finally:
        inbox.close()
        db.close()


@pytest.mark.asyncio
async def test_locked_inbox_allows_loop_callback_and_toasts_on_owner_thread(tmp_path):
    import sqlite3
    import threading

    inbox = ClientNotificationsDB(tmp_path / "inbox.db")
    inbox.get_settings()
    held = threading.Event()
    release = threading.Event()
    progress = []
    owner = threading.get_ident()
    presentations = []

    def lock_inbox():
        with sqlite3.connect(inbox.db_path_str) as writer:
            writer.execute("BEGIN IMMEDIATE")
            held.set()
            progress.append(release.wait(1.5))

    lock = asyncio.create_task(asyncio.to_thread(lock_inbox))
    try:
        assert await asyncio.to_thread(held.wait, 3)
        asyncio.get_running_loop().call_later(0.05, release.set)
        handler = ReminderHandler(
            NotificationDispatchService(inbox),
            notify=lambda *a, **k: presentations.append(threading.get_ident()),
        )
        await handler({"id": "r1", "title": "Reminder"})
        await lock
        await asyncio.sleep(0)
        assert progress == [True]
        assert presentations == [owner]
        assert [row["source_entity_id"] for row in inbox.list_notifications()] == ["r1"]
    finally:
        release.set()
        await lock
        inbox.close()


@pytest.mark.asyncio
async def test_cancelled_inbox_writer_settles_and_releases_its_own_connection(
    tmp_path, monkeypatch
):
    import threading

    inbox = ClientNotificationsDB(tmp_path / "inbox.db")
    inbox.get_settings()
    owner = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    writers = []
    closed = []
    original_insert = inbox.insert_notification
    original_close = inbox.close

    def insert(**kwargs):
        writers.append(threading.get_ident())
        entered.set()
        release.wait(2)
        return original_insert(**kwargs)

    def close():
        closed.append(threading.get_ident())
        original_close()

    monkeypatch.setattr(inbox, "insert_notification", insert)
    monkeypatch.setattr(inbox, "close", close)
    handler = ReminderHandler(NotificationDispatchService(inbox))
    task = asyncio.create_task(handler({"id": "r2", "title": "Reminder"}))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(writers) == 1 and writers[0] != owner
        assert closed == writers
        assert len(inbox.list_notifications()) == 1
    finally:
        release.set()
        original_close()
