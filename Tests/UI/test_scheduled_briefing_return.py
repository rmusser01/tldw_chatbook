"""Reopen an owned saved result through the named rail and Schedules."""

import pytest
from textual.widgets import Button

from Tests.UI.app_factory import _build_test_app
from Tests.UI.schedules_test_helpers import painted_glyphs_at
from Tests.Watchlists.test_first_briefing_setup import _wait

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


def _seed(app, name, *, with_text=True):
    service = app.watchlist_bundle_service
    db = service.db
    wid = service.create(name=name)["id"]
    sid = db.add_subscription(
        name=name, type="rss", source=f"https://example.org/{wid}"
    )
    db.record_check_result(sid)
    service.add_source(wid, sid)
    db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=9000)
    if not with_text:
        return wid, None
    result = db.insert_briefing(wid, status="complete")
    db.update_briefing(result, body_markdown=f"News from {name}")
    db.insert_briefing(wid, status="empty")
    return wid, result


async def test_named_rail_opens_latest_and_rejects_stale_or_server_target():
    app = _build_test_app()
    app._cli_no_splash = True
    wid, result = _seed(app, "Morning")
    another, _ = _seed(app, "Evening")
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell")
        await pilot.press("ctrl+5")
        rail = f"#wl-tree-latest-{wid}"
        await _wait(pilot, lambda: app.screen.query(rail), "rail")
        screen = app.screen
        assert "Open latest" in painted_glyphs_at(app, screen.query_one(rail))
        screen.query_one(rail, Button).press()
        await _wait(pilot, lambda: screen._selected_briefing, "rail latest")
        assert screen._selected_briefing["id"] == result
        screen.apply_navigation_context(
            {
                "section": "artifacts",
                "backend": "server",
                "watchlist_id": another,
                "schedule_revision": 1,
            }
        )
        assert (
            screen.tree_scope.watchlist_id == wid and screen.runtime_backend == "local"
        )
        screen.apply_navigation_context(
            {
                "section": "artifacts",
                "backend": "local",
                "watchlist_id": another,
                "schedule_revision": 999,
            }
        )
        await _wait(pilot, lambda: screen.tree_scope.kind == "all", "safe fallback")
        assert not screen._selected_briefing
        app.watchlist_bundle_service.delete(another)
        screen.apply_navigation_context(
            {
                "section": "artifacts",
                "backend": "local",
                "watchlist_id": another,
                "schedule_revision": 1,
            }
        )
        await screen._load_tree_data().wait()
        assert screen.tree_scope.kind == "all"
        assert not screen._selected_briefing


async def test_scheduled_completion_updates_read_rail_without_reopening():
    app = _build_test_app()
    app._cli_no_splash = True
    wid, _ = _seed(app, "Morning", with_text=False)
    db = app.watchlist_bundle_service.db
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell")
        await pilot.press("ctrl+5")
        rail = f"#wl-tree-latest-{wid}"
        await _wait(pilot, lambda: app.screen.query(rail), "rail")
        screen = app.screen
        assert "View schedule" in painted_glyphs_at(app, screen.query_one(rail))
        result = db.insert_briefing(wid, status="complete")
        db.update_briefing(result, body_markdown="First edition")
        screen.refresh_scheduled_briefing(object(), wid)
        await pilot.pause()
        assert "View schedule" in painted_glyphs_at(app, screen.query_one(rail))
        screen.refresh_scheduled_briefing(db, wid)
        await _wait(
            pilot,
            lambda: (
                screen.query(rail)
                and "Open latest" in painted_glyphs_at(app, screen.query_one(rail))
            ),
            "updated rail",
        )
        assert screen.tree_scope.kind == "all"
        assert not screen._selected_briefing


async def test_ctrl7_reopens_latest_and_honors_explicit_context():
    app = _build_test_app()
    app._cli_no_splash = True
    wid, result = _seed(app, "Morning")
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell")
        await pilot.press("ctrl+7")
        await _wait(
            pilot, lambda: app.screen.query("#scheduling-manage-briefings"), "summary"
        )
        manage = app.screen.query_one("#scheduling-manage-briefings", Button)
        await _wait(pilot, lambda: not manage.disabled, "manage")
        manage.focus()
        await pilot.press("enter")
        await _wait(
            pilot,
            lambda: getattr(app.screen, "_selected_briefing", None),
            "latest written text",
        )
        screen = app.screen
        assert (
            screen.active_section,
            screen.tree_scope.watchlist_id,
            screen._selected_briefing["id"],
        ) == ("artifacts", wid, result)
        await pilot.press("ctrl+7")
        await _wait(
            pilot,
            lambda: app.screen.query("#scheduling-manage-briefings"),
            "return to Schedules",
        )
        await pilot.press("ctrl+5")
        await _wait(
            pilot,
            lambda: getattr(app.screen, "_selected_briefing", None),
            "return by shortcut",
        )
        assert app.screen._selected_briefing["id"] == result
        assert len(app.subscriptions_db.list_briefings(wid)) == 2


async def test_read_shows_blocked_schedule_before_first_text(monkeypatch):
    app = _build_test_app()
    app._cli_no_splash = True
    wid, _ = _seed(app, "Daily [blue]", with_text=False)
    from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
        WatchlistsCollectionsScreen,
    )

    monkeypatch.setattr(
        WatchlistsCollectionsScreen, "_briefing_schedules_enabled", lambda self: False
    )
    async with app.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: app._ui_ready, "shell")
        await pilot.press("ctrl+5")
        rail = f"#wl-tree-latest-{wid}"
        await _wait(pilot, lambda: app.screen.query(rail), "rail")
        screen = app.screen
        assert screen.active_section == "items"
        name = screen.query_one(f"#wl-tree-node-watchlist-{wid}")
        assert "Daily [blue]" in painted_glyphs_at(app, name)
        assert "View schedule" in painted_glyphs_at(app, screen.query_one(rail))
        assert "Scheduling disabled" in painted_glyphs_at(
            app, screen.query_one(f"#wl-tree-schedule-{wid}")
        )
        assert await pilot.click(rail)
        await _wait(pilot, lambda: screen.tree_scope.watchlist_id == wid, "saved list")
        assert screen.active_section == "artifacts"
        assert not app.subscriptions_db.list_briefings(wid)
