"""The Schedules queue can locate local briefings without owning their jobs."""

from types import SimpleNamespace

import pytest
from textual import on
from textual.widgets import Button, DataTable, Select, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.schedules_test_helpers import (
    MockSchedulingServiceMixin,
    painted_glyphs_at,
    settle_schedules_workbench,
)
from tldw_chatbook.Constants import TAB_LIBRARY, TAB_WATCHLISTS_COLLECTIONS
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import SchedulesWorkbench


pytestmark = pytest.mark.bootstrap_profile


class _EmptyQueue(MockSchedulingServiceMixin):
    sync_engine = SimpleNamespace(
        _settle_orphaned_transfer_mutations=lambda owner: None
    )

    async def list_tasks(self, owner_id=None, include_projections=True):
        return []


class _App(ConsolidatedCSSApp):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, db):
        super().__init__()
        self.subscriptions_db = db
        self.scheduling_service = _EmptyQueue()
        self.scheduler_loop = SimpleNamespace(running=False)
        self.requests = []

    @on(NavigateToScreen)
    def _record(self, message):
        self.requests.append((message.screen_name, message.screen_context))


@pytest.fixture
def app(tmp_path):
    # Each thread has its own SQLite connection. Share the file with the reader.
    db = SubscriptionsDB(tmp_path / "subscriptions.db", "test")
    try:
        WatchlistBundleService(db).create(name="Off")
        yield _App(db)
    finally:
        db.close()


def _schedule(db, name, *, daily=False):
    service = WatchlistBundleService(db)
    wid = service.create(name=name)["id"]
    sid = db.add_subscription(
        name=name,
        type="rss",
        source=f"https://example.com/{wid}",
        auto_pause_threshold=10,
    )
    service.add_source(wid, sid)
    if daily:
        db.set_watchlist_briefing_settings(
            wid, briefing_local_time="08:00", briefing_timezone="UTC"
        )
    else:
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=3600)
    return wid


async def _open(pilot):
    screen = SchedulesWorkbench(app_instance=pilot.app)
    await pilot.app.push_screen(screen)
    await settle_schedules_workbench(pilot)
    assert screen.query_one("#scheduling-task-table", DataTable).row_count == 0
    return painted_glyphs_at(
        pilot.app, screen.query_one("#scheduling-briefing-summary", Static)
    )


def _expected(wid, revision=1):
    return (
        TAB_WATCHLISTS_COLLECTIONS,
        {
            "section": "artifacts",
            "backend": "local",
            "watchlist_id": wid,
            "schedule_revision": revision,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (160, 42), (235, 52)])
async def test_single_daily_schedule_still_reachable_with_empty_queue(app, size):
    wid = _schedule(app.subscriptions_db, "Morning", daily=True)
    async with app.run_test(size=size) as pilot:
        summary = await _open(pilot)
        assert "1 saved" in summary and "scheduler stopped" in summary.lower()
        empty = app.screen.query_one("#scheduling-task-detail-empty-state", Static)
        assert "in this queue" in empty.visual.plain
        assert "Manage briefings" in empty.visual.plain
        assert "Press n" not in empty.visual.plain
        manage = app.screen.query_one("#scheduling-manage-briefings", Button)
        assert "Manage briefings" in painted_glyphs_at(app, manage)
        assert manage.variant == "primary"
        assert app.screen.query_one("#scheduling-new-task", Button).variant != "primary"
        assert await pilot.click("#scheduling-manage-briefings")
        assert app.requests == [_expected(wid)]
        assert await pilot.click("#scheduling-briefing-reports")
        assert app.requests[-1] == (TAB_LIBRARY, {"mode": "artifacts-reports"})
        assert app.subscriptions_db.list_briefings(wid) == []


@pytest.mark.asyncio
async def test_resume_refreshes_only_a_live_briefing_summary(app, monkeypatch):
    """A queued resume can reach Schedules while its children are being removed."""
    from tldw_chatbook.UI.Screens.scheduling.briefing_summary import BriefingSummary

    async with app.run_test(size=(100, 30)) as pilot:
        await _open(pilot)
        screen = app.screen
        summary = screen.query_one(BriefingSummary)
        refreshed = []
        monkeypatch.setattr(summary, "reload_summary", lambda: refreshed.append(True))
        screen.on_screen_resume()
        assert refreshed == [True]

        with monkeypatch.context() as removal:
            removal.setattr(screen, "_pruning", True)
            screen.on_screen_resume()
        assert refreshed == [True]

        await summary.remove()
        screen.on_screen_resume()


@pytest.mark.asyncio
async def test_disabled_multiple_schedules_require_explicit_selection(app, monkeypatch):
    from tldw_chatbook import config

    get_setting = config.get_cli_setting
    monkeypatch.setattr(
        config,
        "get_cli_setting",
        lambda section, key, *args, **kwargs: (
            "false"
            if key == "briefing_schedules_enabled"
            else get_setting(section, key, *args, **kwargs)
        ),
    )
    app.scheduler_loop.running = True
    db = app.subscriptions_db
    _schedule(db, "Morning", daily=True)
    wid = _schedule(db, "Second [list]")
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=7200)
    async with app.run_test(size=(100, 30)) as pilot:
        summary = await _open(pilot)
        assert "2 saved" in summary and "disabled" in summary.lower()
        assert await pilot.click("#scheduling-manage-briefings")
        chooser = app.screen.query_one("#scheduling-briefing-chooser", Select)
        assert chooser.expanded and chooser.value is Select.NULL
        assert not app.requests
        await pilot.press("end", "enter")
        assert app.requests == [_expected(wid, 2)]


@pytest.mark.asyncio
async def test_paged_chooser_never_opens_a_list_automatically(app, monkeypatch):
    from tldw_chatbook.UI.Screens.scheduling import briefing_summary

    monkeypatch.setattr(briefing_summary, "_PAGE_SIZE", 2)
    for name in ("Morning", "Midday"):
        _schedule(app.subscriptions_db, name)
    last = _schedule(app.subscriptions_db, "Night")
    async with app.run_test(size=(100, 30)) as pilot:
        assert "3 saved" in await _open(pilot)
        assert await pilot.click("#scheduling-manage-briefings")
        await pilot.press("end", "enter")
        await settle_schedules_workbench(pilot)
        chooser = app.screen.query_one("#scheduling-briefing-chooser", Select)
        assert chooser.expanded and chooser.value is Select.NULL
        assert not app.requests
        await pilot.press("home", "down", "enter")
        assert app.requests == [_expected(last)]


@pytest.mark.asyncio
async def test_off_and_read_failure_are_distinct_and_reports_remain_available(
    app, monkeypatch
):
    import sqlite3

    from tldw_chatbook.UI.Screens.scheduling import briefing_summary

    def fail_read(db, offset):
        raise sqlite3.OperationalError("unavailable")

    async with app.run_test(size=(100, 30)) as pilot:
        assert "0 saved" in await _open(pilot)
        assert await pilot.click("#scheduling-manage-briefings")
        assert app.requests == [
            (TAB_WATCHLISTS_COLLECTIONS, {"backend": "local", "section": "artifacts"})
        ]
        app.requests.clear()
        monkeypatch.setattr(briefing_summary, "_read_page", fail_read)
        app.screen._refresh_next_run_rendering()
        await settle_schedules_workbench(pilot)
        summary = app.screen.query_one("#scheduling-briefing-summary", Static)
        assert "unavailable" in summary.visual.plain
        assert app.screen.query_one("#scheduling-manage-briefings", Button).disabled
        assert await pilot.click("#scheduling-briefing-reports")
        assert app.requests == [(TAB_LIBRARY, {"mode": "artifacts-reports"})]


@pytest.mark.asyncio
async def test_an_unchanged_tick_leaves_the_summary_line_alone(app, monkeypatch):
    """The 60 s clock re-reads the store but repaints only a changed line.

    ``Static.update`` lays out the whole screen by default, so an unconditional
    write armed a reflow every tick (TASK-47810). A changed count still shows.
    """
    async with app.run_test(size=(100, 30)) as pilot:
        assert "0 saved" in await _open(pilot)
        summary = app.screen.query_one("#scheduling-briefing-summary", Static)
        writes = []
        update = summary.update
        monkeypatch.setattr(
            summary, "update", lambda *a, **k: (writes.append(a), update(*a, **k))[1]
        )
        app.screen._refresh_next_run_rendering()
        await settle_schedules_workbench(pilot)
        assert writes == []

        _schedule(app.subscriptions_db, "Morning")
        app.screen._refresh_next_run_rendering()
        await settle_schedules_workbench(pilot)
        assert len(writes) == 1
        empty = app.screen.query_one("#scheduling-task-detail-empty-state", Static)
        assert "Manage briefings" in empty.visual.plain
        assert "1 saved" in painted_glyphs_at(app, summary)
        (row,) = app.subscriptions_db.list_briefing_schedules()
        app.subscriptions_db.set_watchlist_briefing_settings(
            row["watchlist_id"], briefing_cadence_seconds=None
        )
        app.screen.on_screen_resume()
        await settle_schedules_workbench(pilot)
        assert "0 saved" in painted_glyphs_at(app, summary)
        assert "Press n" in empty.visual.plain
        assert app.screen.query_one("#scheduling-new-task", Button).variant == "primary"


@pytest.mark.asyncio
async def test_saved_briefing_does_not_displace_queue_selection(app):
    from Tests.UI.test_schedules_workbench import MockSchedulingService

    service = app.scheduling_service = MockSchedulingService()
    wid = _schedule(app.subscriptions_db, "Daily")
    async with app.run_test(size=(160, 42)) as pilot:
        screen = SchedulesWorkbench(app_instance=app)
        await app.push_screen(screen)
        await settle_schedules_workbench(pilot)
        assert "1 saved" in painted_glyphs_at(
            app, screen.query_one("#scheduling-briefing-summary")
        )
        assert screen.query_one("#scheduling-task-table", DataTable).row_count == 1
        assert not screen.query_one("#scheduling-task-detail-empty-state").display
        assert screen.query_one("#scheduling-new-task", Button).variant == "primary"
        assert await pilot.click("#scheduling-manage-briefings")
        assert app.requests == [_expected(wid)]
        assert service.created == service.updated == service.deleted_ids == []
