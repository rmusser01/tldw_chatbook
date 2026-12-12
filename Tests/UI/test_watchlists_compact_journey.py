"""ADR-402 keyboard journey with a real subscription and full feature styling."""

import asyncio

import pytest


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_compact_list_article_back_and_activity_preserve_keyboard_navigation():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import APP_STYLESHEETS, DestinationHarness
    from tldw_chatbook.Subscriptions.item_persist import persist_subscription_item

    class StyledDestination(DestinationHarness):
        CSS_PATH = list(APP_STYLESHEETS)

    app = _build_test_app()
    db = app.local_watchlists_service._db()
    source = db.add_subscription(
        name="Review", type="rss", source="https://review.invalid/rss"
    )
    with db.transaction() as cursor:
        row = persist_subscription_item(
            cursor,
            source,
            {
                "title": "Coastal flooding",
                "url": "https://review.invalid/story",
                "content": "Rainfall and river levels. " * 120,
                "content_kind": "article",
                "content_format": "text",
                "content_hash": "review",
            },
            None,
            "2026-12-10T00:00:00+00:00",
        )
    host = StyledDestination(app, "watchlists_collections")

    async def focused(widget_id: str) -> None:
        async with asyncio.timeout(20):
            while getattr(host.focused, "id", None) != widget_id:
                await asyncio.sleep(0.02)

    async with host.run_test(size=(80, 24)) as pilot:
        await focused("items-table")
        table = host.screen.query_one("#items-table")
        await pilot.pause()
        assert table.region.height > 0
        assert db.get_item_status(row) == "new"
        await pilot.press("enter")
        await focused("content-body-scroll")
        await pilot.press("pagedown", "escape")
        await focused("items-table")
        assert host.focused is table
        await pilot.press("question")
        await focused("workbench-help-scroll")
        await pilot.press("escape")
        await focused("items-table")
        await pilot.resize_terminal(120, 40)
        await pilot.pause()
        assert await pilot.click("#wl-tab-activity")
        await focused("wl-tab-runs")
        assert await pilot.click("#wl-tab-overview")
        await focused("wl-tab-overview")
