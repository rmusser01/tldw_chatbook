"""TASK-49037: a private database helper slower than its limit must not end the app.

The slow start is real: the helper is spawned as in production, only its limit is
cut far below the time a process needs to start, so the genuine
``HelperTimeoutError`` travels the genuine path.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from textual.widgets import Button, DataTable
from textual.worker import WorkerFailed, WorkerState

from Tests.UI.app_factory import _build_test_app
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.DB import private_sqlite_process as process
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Research_Workspace.source_association import (
    ResearchSourceAssociationScheduler,
)
from tldw_chatbook.Research_Workspace.source_operation_store import (
    ResearchSourceOperationStore,
)
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.UI.Screens.scheduling import schedules_workbench
from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import SchedulesWorkbench
from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.skipif(os.name == "nt", reason="Windows starts no database helper"),
]


@pytest.fixture
def slow_helper(monkeypatch):
    """Cut the helper's limit for the database paths a test names."""
    state = SimpleNamespace(paths=set(), slow=True, timeouts=0, threads=set())
    prepared = process.HelperLease.prepared

    def limited(request, *, reservation, deadline):
        if request.path not in state.paths:
            return prepared(request, reservation=reservation, deadline=deadline)
        state.threads.add(threading.get_ident())
        if not state.slow:
            return prepared(request, reservation=reservation, deadline=deadline)
        try:
            return process.HelperLease.start(
                request,
                operation="prepare",
                reservation=reservation,
                deadline=deadline.bounded(0.001),
            )
        except process.HelperTimeoutError:
            state.timeouts += 1
            raise

    monkeypatch.setattr(process.HelperLease, "prepared", staticmethod(limited))
    return state


async def _until(pilot, condition, what: str, timeout: float = 45.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        await pilot.pause(0.02)


def _record_notices(app, monkeypatch) -> list[str]:
    notices: list[str] = []
    monkeypatch.setattr(
        app, "notify", lambda message, **_kwargs: notices.append(str(message))
    )
    return notices


class _SchedulesApp(ConsolidatedCSSApp):
    scheduling_service = None


def _schedules_app(tmp_path) -> tuple[_SchedulesApp, ScheduledTasksDB]:
    db = ScheduledTasksDB(tmp_path / "scheduled_tasks.db")
    db.record_conflict(
        local_id="l1",
        primitive="reminder_task",
        owner_id="local",
        server_state={"title": "Server"},
        local_state={"title": "Local"},
    )
    app = _SchedulesApp()
    app.scheduling_service = SchedulingService(
        db=db, server_client=None, runtime_source="local"
    )
    return app, db


def _header_label(screen) -> str:
    return screen.query_one(
        "#schedules-destination-header", DestinationHeader
    ).state.status_label


@pytest.mark.asyncio
async def test_schedules_opens_and_recovers_from_a_slow_helper(
    tmp_path, monkeypatch, slow_helper
):
    monkeypatch.setattr(
        schedules_workbench, "STATUS_READ_RETRY_SECONDS", 0.05, raising=False
    )
    monkeypatch.setattr(
        schedules_workbench, "STATUS_READ_RETRIES", 10_000, raising=False
    )
    app, db = _schedules_app(tmp_path)
    slow_helper.paths.add(db.db_path_str)
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            notices = _record_notices(app, monkeypatch)
            screen = SchedulesWorkbench(app_instance=app)
            await app.push_screen(screen)
            await _until(
                pilot,
                lambda: _header_label(screen) == "Could not read sync status",
                "the failure on the Schedules header",
            )
            assert app.is_running and app.screen is screen
            assert slow_helper.timeouts
            assert any("Trying again" in notice for notice in notices), notices
            # Mounting went on past the failed read.
            assert len(screen.query_one("#scheduling-task-table", DataTable).columns)

            slow_helper.slow = False
            badge = screen.query_one("#scheduling-conflicts-badge", Button)
            await _until(
                pilot,
                lambda: str(badge.label) == "Conflicts (1)",
                "the retried read",
            )
            assert _header_label(screen) == "Local only — no server connection"
            assert threading.get_ident() not in slow_helper.threads, (
                "Schedules opened its database on the UI thread"
            )
    finally:
        db.close()


@pytest.mark.asyncio
async def test_schedules_stops_retrying_and_says_how_to_try_again(
    tmp_path, monkeypatch, slow_helper
):
    monkeypatch.setattr(schedules_workbench, "STATUS_READ_RETRY_SECONDS", 0.01)
    app, db = _schedules_app(tmp_path)
    slow_helper.paths.add(db.db_path_str)
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            notices = _record_notices(app, monkeypatch)
            screen = SchedulesWorkbench(app_instance=app)
            await app.push_screen(screen)
            await _until(
                pilot,
                lambda: any("Reopen Schedules" in notice for notice in notices),
                "the final notice",
            )
            assert app.is_running and app.screen is screen
            assert _header_label(screen) == "Could not read sync status"
            assert (
                notices.count("Could not read the schedules database. Trying again.")
                == 1
            )
    finally:
        db.close()


@pytest.mark.asyncio
async def test_a_slow_automations_read_alone_is_tried_again(tmp_path, monkeypatch):
    """It used to show a queue without automations, and nothing read it again."""
    monkeypatch.setattr(schedules_workbench, "STATUS_READ_RETRY_SECONDS", 0.01)
    app, db = _schedules_app(tmp_path)
    db.create_automation_definition(
        owner_id="local", family="recurring_question", name="Daily digest"
    )
    read, slow = db.list_automation_definitions, [True, True]

    def slow_twice(*args, **kwargs):
        if slow:
            slow.pop()
            raise process.HelperTimeoutError()
        return read(*args, **kwargs)

    monkeypatch.setattr(db, "list_automation_definitions", slow_twice)
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            notices = _record_notices(app, monkeypatch)
            screen = SchedulesWorkbench(app_instance=app)
            await app.push_screen(screen)
            await _until(pilot, lambda: screen._all_rows, "the automation's row")
            assert sum("Could not load tasks" in notice for notice in notices) == 1
    finally:
        db.close()


@pytest.mark.asyncio
async def test_the_header_claims_nothing_before_the_first_read(tmp_path, monkeypatch):
    monkeypatch.setattr(SchedulesWorkbench, "_server_available", lambda *_args: True)
    app, db = _schedules_app(tmp_path)
    read, release = db.get_sync_state, threading.Event()

    def held(owner_id):
        release.wait(45)
        return read(owner_id)

    monkeypatch.setattr(db, "get_sync_state", held)
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            screen = SchedulesWorkbench(app_instance=app)
            await app.push_screen(screen)
            await pilot.pause()
            assert _header_label(screen) == "Checking sync status…"
            release.set()
            await _until(
                pilot,
                lambda: _header_label(screen) == "Local schedules",
                "the first read",
            )
    finally:
        release.set()
        db.close()


@pytest.mark.asyncio
async def test_a_newer_status_request_replaces_a_failed_read_and_its_retry(
    tmp_path, monkeypatch
):
    app, db = _schedules_app(tmp_path)
    try:
        async with app.run_test(size=(160, 48)) as pilot:
            notices = _record_notices(app, monkeypatch)
            screen = SchedulesWorkbench(app_instance=app)
            await app.push_screen(screen)
            badge = screen.query_one("#scheduling-conflicts-badge", Button)
            await _until(pilot, lambda: str(badge.label) == "Conflicts (1)", "a read")
            read, slow = db.get_sync_state, [True]

            def fail(owner_id):
                if slow:
                    screen._status_read_again = slow.pop()
                    raise process.HelperTimeoutError()
                return read(owner_id)

            # Asked again while the read was failing: read on, say nothing.
            monkeypatch.setattr(db, "get_sync_state", fail)
            screen._request_status_read()
            await _until(pilot, lambda: not screen._status_read_running, "the reads")
            assert not slow and not notices and screen._status_retry_timer is None

            # Failed with nothing newer: a retry is armed, and a request ends it.
            slow.append(False)
            screen._request_status_read()
            await _until(pilot, lambda: screen._status_retry_timer, "the retry")
            screen._request_status_read()
            assert screen._status_retry_timer is None
            await _until(pilot, lambda: not screen._status_read_failed, "recovery")
    finally:
        db.close()


def _research_scheduler(tmp_path) -> tuple[ResearchSourceAssociationScheduler, str]:
    """The real start-up scheduler over a store whose first open is the slow one."""
    path = tmp_path / "workspace.db"
    WorkspaceDB(path, client_id="seed").close()
    database = WorkspaceDB(path, client_id="startup")
    database.close()
    return (
        ResearchSourceAssociationScheduler(
            coordinator=SimpleNamespace(),
            operation_store=ResearchSourceOperationStore(database),
        ),
        database.db_path_str,
    )


def _start_research_resume(app, scheduler):
    app.research_source_association_scheduler = scheduler
    app._research_source_startup_pending = True
    app._schedule_research_source_startup()
    return next(
        worker
        for worker in app.workers
        if worker.name == "resume_startup" and not worker.is_finished
    )


@pytest.mark.asyncio
async def test_startup_resume_survives_a_slow_helper_and_tries_again(
    tmp_path, monkeypatch, slow_helper
):
    from tldw_chatbook import app_ingest_queue

    monkeypatch.setattr(
        app_ingest_queue,
        "RESEARCH_RESUME_RETRY_PAUSES",
        (0.05,) * 10_000,
        raising=False,
    )
    scheduler, path = _research_scheduler(tmp_path)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        notices = _record_notices(app, monkeypatch)
        slow_helper.paths.add(path)
        worker = _start_research_resume(app, scheduler)
        await _until(
            pilot,
            lambda: slow_helper.timeouts and (notices or worker.is_finished),
            "the slow helper",
        )
        assert app.is_running and app._exception is None
        assert any("research sources" in notice for notice in notices), notices

        slow_helper.slow = False
        await _until(pilot, lambda: worker.is_finished, "the retried resume")
        assert worker.state is WorkerState.SUCCESS


@pytest.mark.asyncio
async def test_startup_resume_gives_up_with_a_notice(
    tmp_path, monkeypatch, slow_helper
):
    from tldw_chatbook import app_ingest_queue

    monkeypatch.setattr(app_ingest_queue, "RESEARCH_RESUME_RETRY_PAUSES", (0.01,))
    scheduler, path = _research_scheduler(tmp_path)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        notices = _record_notices(app, monkeypatch)
        slow_helper.paths.add(path)
        worker = _start_research_resume(app, scheduler)
        await _until(pilot, lambda: worker.is_finished, "the resume to give up")
        # At least: the app's own startup may queue a second resume worker.
        assert slow_helper.timeouts >= 2
        assert app.is_running and app._exception is None
        assert "Restart the app" in notices[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("thread", [False, True])
async def test_any_worker_hit_by_a_slow_helper_leaves_the_app_up(
    tmp_path, monkeypatch, slow_helper, thread
):
    """The shared guard: hundreds of workers keep ``exit_on_error``'s default."""
    db = ScheduledTasksDB(tmp_path / "other.db")

    def read() -> None:
        with closing(db._get_connection()):
            pass

    async def read_off_thread() -> None:
        await asyncio.to_thread(read)

    app = _build_test_app()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            notices = _record_notices(app, monkeypatch)
            slow_helper.paths.add(db.db_path_str)
            worker = app.run_worker(
                read if thread else read_off_thread, group="t49037", thread=thread
            )
            await _until(pilot, lambda: worker.is_finished, "the worker")
            await pilot.pause()
            assert worker.state is WorkerState.ERROR
            assert app.is_running and app._exception is None
            assert any("too long to open" in notice for notice in notices), notices
    finally:
        db.close()


@pytest.mark.asyncio
async def test_scheduler_restarts_and_never_repeats_a_delivered_reminder(
    tmp_path, monkeypatch, slow_helper
):
    """The real loop: a slow first load restarts it; a slow mark does not.

    Left dead it would fire no reminder. Restarted after the handler ran but
    before the row was marked, it would deliver the same reminder again.
    """
    from tldw_chatbook import app as app_module
    from tldw_chatbook.Scheduling.scheduler import loop as loop_module

    monkeypatch.setattr(app_module, "SCHEDULER_RESTART_PAUSE_SECONDS", 0.01)
    monkeypatch.setattr(loop_module, "MARK_RETRY_PAUSE_SECONDS", 0.01)
    db = ScheduledTasksDB(tmp_path / "scheduled_tasks.db")
    due = datetime.now(timezone.utc) - timedelta(seconds=1)
    task_id = db.create_reminder_task(
        "local", "Once", schedule_kind="one_time", run_at=due, next_run_at=due
    )
    slow_helper.paths.add(db.db_path_str)
    delivered: list[int] = []

    async def deliver(_task) -> None:
        delivered.append(slow_helper.timeouts)
        slow_helper.slow = True

    loop = loop_module.SchedulerLoop(
        db,
        {"reminder": deliver},
        poll_interval=0.01,
        heartbeat_path=tmp_path / "heartbeat.json",
        emergency_stop_path=tmp_path / "emergency_stop.json",
    )
    notices: list[str] = []
    app = SimpleNamespace(
        _scheduling_local_ready=None,
        _shutting_down=False,
        _exit=False,
        scheduler_loop=loop,
        loguru_logger=SimpleNamespace(warning=lambda *_args: None),
        notify=lambda message, **_kwargs: notices.append(message),
    )

    async def until(condition, what: str) -> None:
        deadline = time.monotonic() + 45
        while not condition():
            assert not running.done(), running.exception()
            assert time.monotonic() < deadline, f"timed out waiting for {what}"
            await asyncio.sleep(0.02)

    running = asyncio.create_task(
        app_module.TldwCli._run_scheduler_after_local_recovery(app)
    )
    try:
        await until(lambda: slow_helper.timeouts >= 2, "two failed starts")
        slow_helper.slow = False
        await until(lambda: delivered, "the delivery")
        await until(lambda: slow_helper.timeouts >= delivered[0] + 4, "slow marks")
        slow_helper.slow = False
        await until(
            lambda: not db.get_reminder_task(task_id)["enabled"], "the recorded mark"
        )
        assert len(delivered) == 1
        assert len(notices) == 1 and "Reminders may be late" in notices[0]
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        db.close()


def test_a_waiter_that_dies_of_a_slow_helper_still_exits(monkeypatch):
    """A raised ``WorkerFailed`` means a handler's own message loop has ended."""
    app = _build_test_app()
    notices = _record_notices(app, monkeypatch)
    try:
        raise WorkerFailed(process.HelperTimeoutError())
    except WorkerFailed as error:
        app._handle_exception(error)
    assert app._return_code == 1
    assert not notices


def test_a_worker_that_waited_on_a_slow_worker_leaves_the_app_up(monkeypatch):
    app = _build_test_app()
    notices = _record_notices(app, monkeypatch)
    app._handle_exception(WorkerFailed(WorkerFailed(process.HelperTimeoutError())))
    assert app._return_code is None
    assert any("too long to open" in notice for notice in notices), notices


@pytest.mark.asyncio
async def test_a_slow_open_inside_the_resume_fan_out_reaches_the_retry(monkeypatch):
    """One operation's timeout was only logged, so nothing tried it again."""
    readiness: list[int] = []

    async def resume_readiness(*, limit: int) -> None:
        readiness.append(limit)

    async def resume(_operation_id: str) -> None:
        raise process.HelperTimeoutError()

    waiting = SimpleNamespace(
        operation_id="a", catalog_status=None, association_status=None
    )
    scheduler = ResearchSourceAssociationScheduler(
        coordinator=SimpleNamespace(),
        operation_store=SimpleNamespace(
            list_association_actionable=lambda limit: [waiting]
        ),
        readiness_coordinator=SimpleNamespace(resume_incomplete=resume_readiness),
    )
    monkeypatch.setattr(scheduler, "resume", resume)
    with pytest.raises(process.HelperTimeoutError):
        await scheduler.resume_startup()
    assert readiness == [50], "the other stage lost its turn"


@pytest.mark.asyncio
async def test_a_delivered_manual_run_is_not_reported_as_failed(tmp_path, monkeypatch):
    from tldw_chatbook.Scheduling.scheduler.loop import SchedulerLoop

    db = ScheduledTasksDB(tmp_path / "scheduled_tasks.db")
    due = datetime.now(timezone.utc) + timedelta(hours=1)
    task_id = db.create_reminder_task(
        "local", "Once", schedule_kind="one_time", run_at=due, next_run_at=due
    )
    delivered: list[str] = []

    async def deliver(task) -> None:
        delivered.append(task["id"])

    async def slow_load() -> None:
        raise process.HelperTimeoutError()

    loop = SchedulerLoop(
        db,
        {"reminder": deliver},
        heartbeat_path=tmp_path / "heartbeat.json",
        emergency_stop_path=tmp_path / "emergency_stop.json",
    )
    reloads: list[bool] = []
    monkeypatch.setattr(loop, "_load_queue", slow_load)
    monkeypatch.setattr(loop, "request_reload", lambda: reloads.append(True))
    try:
        assert await loop.run_reminder_now(task_id) is True
        assert delivered == [task_id] and reloads == [True]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_startup_resume_cancellation_skips_readiness_stage(monkeypatch):
    """Cancelling startup association resume must not open readiness during shutdown."""
    readiness: list[int] = []

    async def resume_readiness(*, limit: int) -> None:
        readiness.append(limit)

    async def cancelled_resume(*, limit: int) -> None:
        raise asyncio.CancelledError()

    scheduler = ResearchSourceAssociationScheduler(
        coordinator=SimpleNamespace(),
        operation_store=SimpleNamespace(),
        readiness_coordinator=SimpleNamespace(resume_incomplete=resume_readiness),
    )
    monkeypatch.setattr(scheduler, "resume_incomplete", cancelled_resume)
    with pytest.raises(asyncio.CancelledError):
        await scheduler.resume_startup()
    assert readiness == []


@pytest.mark.asyncio
async def test_mark_dispatched_stops_and_backs_off_when_stopped(tmp_path, monkeypatch):
    """Calling stop() must terminate _mark_dispatched instead of spinning forever."""
    from tldw_chatbook.Scheduling.scheduler import loop as loop_module

    sleeps: list[float] = []
    attempts = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        if len(sleeps) >= 2:
            loop.stop()

    def always_timeout(*_args, **_kwargs) -> None:
        nonlocal attempts
        attempts += 1
        raise process.HelperTimeoutError()

    monkeypatch.setattr(loop_module, "MARK_RETRY_PAUSE_SECONDS", 1.0)
    monkeypatch.setattr(loop_module, "MARK_RETRY_MAX_PAUSE_SECONDS", 30.0)
    monkeypatch.setattr(loop_module.asyncio, "sleep", fake_sleep)

    db = SimpleNamespace(mark_reminder_dispatched=always_timeout)
    loop = loop_module.SchedulerLoop(
        db,
        {},
        heartbeat_path=tmp_path / "heartbeat.json",
        emergency_stop_path=tmp_path / "emergency_stop.json",
    )
    with pytest.raises(process.HelperTimeoutError):
        await loop._mark_dispatched("task-1", datetime.now(timezone.utc), True)
    assert attempts == 3
    assert sleeps == [1.0, 2.0]
