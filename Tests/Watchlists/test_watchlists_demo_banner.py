"""Watchlists demo banner: shown only while no briefing schedule exists.

Real app + real SubscriptionsDB via `_build_test_app`; visibility comes from
real `list_briefing_schedules` rows, dismissal from the real config file the
test conftest isolates.
"""

import asyncio
import os
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_destination_visual_parity_correction import (
    _visual_destination_harness,
)
from Tests.UI.test_library_reports_demo_consent import _counts, _ZERO, _painted_flat
from tldw_chatbook.Subscriptions import briefing_service
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
    WatchlistsCollectionsScreen,
)

pytestmark = [pytest.mark.ui, pytest.mark.bootstrap_profile]


def _seed_schedule(app) -> None:
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )

    db = app.subscriptions_db
    watchlist_id = int(WatchlistBundleService(db).create("Daily Brief")["id"])
    WatchlistBundleService(db).add_source(
        watchlist_id, db.add_subscription("News", "rss", "https://example.org/feed")
    )
    db.set_watchlist_briefing_settings(watchlist_id, briefing_cadence_seconds=86_400)


@asynccontextmanager
async def _open(app, *, size=(180, 50)):
    host = _visual_destination_harness(app, "watchlists_collections")
    async with host.run_test(size=size) as pilot:
        await pilot.pause(0.2)
        screen = host.screen_stack[-1]
        assert isinstance(screen, WatchlistsCollectionsScreen)
        # Give the banner-resolution worker its turn(s).
        for _ in range(50):
            await pilot.pause(0.05)
            if screen.query("#watchlists-daily-report-banner"):
                break
        yield screen, pilot


@pytest.mark.asyncio
async def test_banner_mounts_when_no_schedule_exists():
    app = _build_test_app(configured_default="watchlists_collections")
    async with _open(app) as (screen, pilot):
        assert screen.query_one("#watchlists-daily-report-banner")


@pytest.mark.asyncio
async def test_banner_resolution_after_the_screen_detached_mounts_nothing(monkeypatch):
    """TASK-45981: the schedule read runs on a thread. If the screen is no
    longer attached when it returns (`is_attached` turns False as soon as the
    app starts exiting), the resolver must mount nothing: Textual's `mount`
    raises MountError on a detached node, and the worker fails."""
    app = _build_test_app(configured_default="watchlists_collections")
    async with _open(app) as (screen, pilot):
        db = screen._briefings_db()
        assert db is not None and not db.list_briefing_schedules()
        for banner in screen.query("#watchlists-daily-report-banner"):
            await banner.remove()
        with monkeypatch.context() as patch:
            patch.setattr(
                WatchlistsCollectionsScreen, "is_attached", property(lambda _: False)
            )
            # The worker body, resumed after the screen detached.
            await WatchlistsCollectionsScreen._resolve_daily_report_banner.__wrapped__(
                screen
            )
        assert not screen.query("#watchlists-daily-report-banner")


@pytest.mark.asyncio
async def test_banner_absent_when_a_schedule_exists():
    app = _build_test_app(configured_default="watchlists_collections")
    _seed_schedule(app)
    async with _open(app) as (screen, pilot):
        for _ in range(20):
            await pilot.pause(0.05)
        assert not screen.query("#watchlists-daily-report-banner")


@pytest.mark.asyncio
@private_profile_test
async def test_dismiss_persists_and_removes_banner(request: pytest.FixtureRequest):
    app = _build_test_app(configured_default="watchlists_collections")
    async with _open(app) as (screen, pilot):
        screen.query_one("#watchlists-daily-report-banner-dismiss").press()
        for _ in range(20):
            await pilot.pause(0.05)
        assert not screen.query("#watchlists-daily-report-banner")
        config_path = os.environ["TLDW_CONFIG_PATH"]
        data = tomllib.loads(await asyncio.to_thread(Path(config_path).read_text))
        assert data["scheduling"]["daily_report_demo_banner_dismissed"] is True


@pytest.mark.asyncio
@private_profile_test
async def test_dismiss_after_worker_removed_banner_does_not_raise(
    request: pytest.FixtureRequest,
):
    """A Dismiss press queued just before demo-worker completion dispatches
    after the worker already took the banner down; the handler must no-op
    (an unhandled NoMatches from query_one panics the app)."""
    app = _build_test_app(configured_default="watchlists_collections")
    async with _open(app) as (screen, pilot):
        dismiss = screen.query_one("#watchlists-daily-report-banner-dismiss")
        # The demo worker's own teardown path removes the banner first.
        screen.query("#watchlists-daily-report-banner").first().remove()
        for _ in range(5):
            await pilot.pause(0.05)
        assert not screen.query("#watchlists-daily-report-banner")
        # The late-arriving press dispatches against a banner-less screen.
        screen.post_message(Button.Pressed(dismiss))
        for _ in range(20):
            await pilot.pause(0.05)
        assert not screen.query("#watchlists-daily-report-banner")
        config_path = os.environ["TLDW_CONFIG_PATH"]
        data = tomllib.loads(await asyncio.to_thread(Path(config_path).read_text))
        assert data["scheduling"]["daily_report_demo_banner_dismissed"] is True


class _Demo:
    def __init__(self, result="complete"):
        self.started = 0
        self.result = result

    def run_demo_detached(self, *, consent):
        self.started += 1
        if self.result == "busy":
            return None
        if self.result == "raise":
            raise RuntimeError("private detail")
        return asyncio.create_task(asyncio.sleep(0, result={"status": self.result}))


@pytest.fixture
def configured(monkeypatch):
    app = _build_test_app(configured_default="watchlists_collections")
    app.daily_report_demo_service = _Demo()
    monkeypatch.setattr(
        briefing_service,
        "inspect_briefing_provider",
        lambda preset=None: SimpleNamespace(
            provider="openai",
            endpoint="openai",
            model="example-model",
            ready=True,
            issue="",
        ),
        raising=False,
    )
    return app


async def _open_consent(screen, pilot, *, keyboard=False):
    button = screen.query_one("#watchlists-daily-report-demo")
    if keyboard:
        button.focus()
        await pilot.press("enter")
    else:
        assert await pilot.click(button)
    for _ in range(40):
        await pilot.pause(0.03)
        if (
            isinstance(screen.app.screen, ConfirmationDialog)
            and screen.app.screen.focused
        ):
            await pilot.pause()
            break
    modal = screen.app.screen
    assert isinstance(modal, ConfirmationDialog)
    assert modal.focused is modal.query_one("#cancel-button")
    return modal


@pytest.mark.parametrize("size", [(100, 30), (160, 42), (235, 52)])
@pytest.mark.asyncio
async def test_banner_painted_and_cancel_has_no_side_effects(
    configured, monkeypatch, size
):
    app = configured
    fetches = []

    async def record(*args, **kwargs):
        fetches.append(1)
        raise AssertionError("unexpected fetch")

    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.monitoring_engine.guarded_fetch_httpx_async",
        record,
    )
    async with _open(app, size=size) as (screen, pilot):
        for suffix, label in (
            ("demo", "Use example feeds"),
            ("banner-dismiss", "Dismiss"),
        ):
            control = screen.query_one("#watchlists-daily-report-" + suffix)
            control.focus()
            await pilot.pause()
            assert screen.focused is control
            assert screen.region.contains_region(control.region)
            assert label in _painted_flat(screen, control.region)
        for keyboard in (True, False):
            modal = await _open_consent(screen, pilot, keyboard=keyboard)
            visible = _painted_flat(modal, modal.query_one(".dialog-message").region)
            for phrase in (
                "Hacker News",
                "BBC World News",
                "Ars Technica",
                "hourly",
                "every 24 h",
                "openai · example-model",
                "API quota",
                "cast script",
                "TTS provider",
                "Turn off briefing",
            ):
                assert phrase in visible, visible
            if keyboard:
                await pilot.press("escape")
            else:
                assert await pilot.click("#cancel-button")
            await pilot.pause()
            assert screen.app.screen is screen
            assert screen.focused.id == "watchlists-daily-report-demo"
            assert _counts(app) == _ZERO
            assert app.daily_report_demo_service.started == 0
            assert fetches == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result", ["complete", "busy", "raise", "unavailable", "error"]
)
async def test_demo_start_and_recovery(configured, result):
    app = configured
    runner = app.daily_report_demo_service
    runner.result = result
    async with _open(app) as (screen, pilot):
        await _open_consent(screen, pilot, keyboard=True)
        assert runner.started == 0
        await pilot.press("tab", "enter")
        await pilot.pause(0.2)
        assert runner.started == 1
        assert screen.app.screen is screen
        if result == "complete":
            assert not screen.query("#watchlists-daily-report-banner")
        else:
            banner = screen.query_one("#watchlists-daily-report-banner")
            message = _painted_flat(screen, banner.region)
            assert ("already running" if result == "busy" else "try again") in message
            assert "private detail" not in message


@pytest.mark.asyncio
async def test_changed_schedule_cannot_redirect_banner_consent(configured):
    app = configured
    async with _open(app) as (screen, pilot):
        await _open_consent(screen, pilot)
        _seed_schedule(app)
        await pilot.click("#confirm-button")
        await pilot.pause(0.2)
        assert app.daily_report_demo_service.started == 0
        assert not screen.query("#watchlists-daily-report-banner")


@pytest.mark.asyncio
async def test_demo_missing_provider_explains_repair(configured, monkeypatch):
    app = configured
    monkeypatch.setattr(
        briefing_service,
        "inspect_briefing_provider",
        lambda preset=None: SimpleNamespace(
            provider="", model="", ready=False, issue=""
        ),
    )
    async with _open(app) as (screen, pilot):
        screen.query_one("#watchlists-daily-report-demo").press()
        await pilot.pause(0.2)
        assert "Settings" in _painted_flat(screen, screen.region)
        assert app.daily_report_demo_service.started == 0
        assert _counts(app) == _ZERO


@pytest.mark.asyncio
async def test_real_app_cancel_never_reaches_seeding_or_network(monkeypatch):
    """Run through the real shell as well as the destination harness."""
    app = _build_test_app(configured_default="watchlists_collections")
    calls = []
    from tldw_chatbook.Subscriptions.daily_report_demo import DailyReportDemoService

    def record_start(*args, **kwargs):
        calls.append("start")

    async def record_fetch(*args, **kwargs):
        calls.append("fetch")
        raise AssertionError("Cancel must never fetch")

    monkeypatch.setattr(DailyReportDemoService, "run_demo_detached", record_start)
    monkeypatch.setattr(
        "tldw_chatbook.Subscriptions.monitoring_engine.guarded_fetch_httpx_async",
        record_fetch,
    )
    monkeypatch.setattr(
        briefing_service,
        "resolve_persisted_briefing_defaults",
        lambda: ("local_llm", "local-model"),
    )
    async with app.run_test(size=(160, 42)) as pilot:
        await pilot.pause(0.4)
        if not isinstance(app.screen, WatchlistsCollectionsScreen):
            await pilot.press("ctrl+5")
        for _ in range(80):
            await pilot.pause(0.05)
            if app.screen.query("#watchlists-daily-report-demo"):
                break
        screen = app.screen
        assert isinstance(screen, WatchlistsCollectionsScreen)
        assert _counts(app) == _ZERO
        await _open_consent(screen, pilot, keyboard=True)
        await pilot.press("enter")
        await pilot.pause()
        assert app.screen is screen
        assert _counts(app) == _ZERO
        assert not calls
