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
from types import SimpleNamespace

import pytest
from textual.widgets import Button, DataTable
from textual.worker import WorkerState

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
            assert sum("Trying again" in notice for notice in notices) == 1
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
        assert slow_helper.timeouts == 2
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
async def test_scheduler_restarts_after_a_slow_helper(monkeypatch):
    """Left dead, it would fire no reminder while the app still looks healthy."""
    from tldw_chatbook import app as app_module

    monkeypatch.setattr(
        app_module, "SCHEDULER_RESTART_PAUSE_SECONDS", 0.0, raising=False
    )
    app = _build_test_app()
    runs: list[int] = []
    notices = _record_notices(app, monkeypatch)

    async def run() -> None:
        runs.append(1)
        if len(runs) < 3:
            raise process.HelperTimeoutError()

    monkeypatch.setattr(app.scheduler_loop, "run", run)
    monkeypatch.setattr(app, "_scheduling_local_ready", None)
    await app._run_scheduler_after_local_recovery()

    assert len(runs) == 3
    assert len(notices) == 1 and "Reminders may be late" in notices[0]
