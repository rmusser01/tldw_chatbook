"""First-use and return states with production styles and a disposable local store."""

import pytest
from textual.widgets import Input

from Tests.UI.app_factory import _build_test_app
from Tests.UI.full_app_destination_context import full_app_destination_context
from Tests.Watchlists.test_briefing_compact import frame
from Tests.Watchlists.test_first_briefing_setup import _wait, _wait_for_read_start
from Tests.Watchlists.test_watchlists_artifacts_pane import _seed_watchlist

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def test_empty_read_has_one_invitation_and_no_result_controls():
    app = _build_test_app()
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(80, 24)) as pilot:
        screen = host.context_screen
        await _wait_for_read_start(pilot, screen)
        await _wait(
            pilot, lambda: screen.query("#watchlists-daily-report-banner"), "examples"
        )
        for size in ((80, 24), (100, 30), (120, 36), (160, 42), (235, 52), (80, 24)):
            await pilot.resize_terminal(*size)
            await pilot.pause()
            text = frame(screen)
            assert text.count("Set up a daily briefing") == 1, text
            for label in (
                "Generate once",
                "Choose a schedule",
                "New source",
                "Import OPML",
                "Use live example feeds",
            ):
                assert label in text, text
            for label in (
                "No matching items",
                "Page 1",
                "Search items",
                "Select a feed to display",
            ):
                assert label not in text, text
            for name in ("items-toolbar", "items-queued-legend", "items-pagination"):
                assert not any(
                    w in screen._compositor.visible_widgets
                    for w in screen.query("#" + name)
                ), text
        assert await pilot.click("#wc-empty-create-source")
        await _wait(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "sources-create-name",
            "editor",
        )
        assert "Use live example feeds" not in frame(screen)
        await pilot.press("escape")
        await _wait(pilot, lambda: screen.query("#wc-setup-briefing"), "return to Read")
        assert not app.watchlist_bundle_service.list_watchlists()


async def test_zero_matches_keep_the_search_and_do_not_offer_personal_setup():
    app = _build_test_app()
    _seed_watchlist(app)
    host = full_app_destination_context(app, "watchlists_collections")
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.context_screen
        await _wait(pilot, lambda: screen._loaded_items, "items")
        search = screen.query_one("#items-search-input", Input)
        search.focus()
        await pilot.press(*"nomatchzyx")
        await _wait(pilot, lambda: "No matching items" in frame(screen), "zero results")
        assert search.has_focus and search.value == "nomatchzyx"
        assert not screen.query("#wc-setup-briefing")
        assert "Use live example feeds" not in frame(screen)


async def test_existing_lists_and_help_do_not_claim_a_failed_search():
    from tldw_chatbook.UI.Watchlists_Modules.overview_pane import OverviewPane
    from tldw_chatbook.UI.Watchlists_Modules.watchlists_help import watchlists_help

    help_text = watchlists_help("items", None).state.render_text()
    assert "Generate once" in help_text and "Choose a schedule" in help_text
    assert "real feeds" in help_text and "paid" in help_text
    overview = OverviewPane()
    assert "Live examples" in overview._first_run_body()
    overview.set_reactive(OverviewPane.watchlist_count, 1)
    assert "Select your Watchlist" in overview._first_run_body()
    assert "Live examples" not in overview._first_run_body()


@pytest.mark.parametrize(
    ("backend", "status", "message"),
    [
        ("local", "lookup_failed", "Retry overview"),
        ("local", "not_configured", "not connected"),
        ("server", None, "Switch to Local"),
    ],
)
async def test_unavailable_and_server_overviews_do_not_offer_personal_setup(
    backend, status, message
):
    from Tests.Watchlists.test_watchlists_overview_pane import OverviewPaneHarness
    from tldw_chatbook.UI.Watchlists_Modules.overview_pane import OverviewPane

    host = OverviewPaneHarness()
    async with host.run_test(size=(100, 30)) as pilot:
        pane = host.query_one(OverviewPane)
        pane.runtime_backend = backend
        pane.data = {"total_sources": 0, "latest_run_status": status}
        await pilot.pause()
        painted = frame(host.screen)
        assert message in painted, painted
        assert (
            "Set up a daily briefing" not in painted and "Live examples" not in painted
        )
        if status:
            assert not pane.profile_is_empty(pane.data)
            assert not pane.query("#overview-first-run")


async def test_retry_overview_reads_activity_without_checking_feeds():
    from unittest.mock import AsyncMock

    app = _build_test_app()
    host = full_app_destination_context(app, "watchlists_collections")
    screen = host.context_screen
    lookup = AsyncMock(side_effect=[ValueError("private"), {"total_sources": 0}])
    screen._controller.get_overview_data = lookup
    async with host.run_test(size=(160, 42)) as pilot:
        await _wait(pilot, lambda: screen.query("#wl-tab-activity"), "Activity")
        assert await pilot.click("#wl-tab-activity")
        overview = screen.query_one("#wl-tab-overview")
        await _wait(pilot, lambda: overview.region.area, "Overview")
        assert await pilot.click("#wl-tab-overview")
        await _wait(pilot, lambda: screen.query("#overview-retry"), "retry")
        assert "private" not in frame(screen) and not screen.query(
            "#overview-first-run"
        )
        assert await pilot.click("#overview-retry")
        await _wait(pilot, lambda: screen.query("#overview-first-run"), "loaded")
        assert lookup.await_count == 2
        assert not screen._refresh_all_in_flight
