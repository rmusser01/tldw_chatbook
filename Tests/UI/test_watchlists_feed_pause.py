"""Manual feed monitoring and recurring generation are independent."""

import pytest
from textual.widgets import Button, DataTable

from Tests.UI.app_factory import _build_test_app
from Tests.UI.full_app_destination_context import FullAppDestinationContext
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = [pytest.mark.ui, pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def _wait(pilot, predicate):
    for _ in range(90):
        await pilot.pause(0.05)
        if predicate():
            return
    raise AssertionError("Expected feed control did not become available")


async def test_cancel_pause_and_resume_shared_feed():
    app = _build_test_app()
    lists = app.watchlist_bundle_service
    db = lists.db
    sid = db.add_subscription(name="News", type="rss", source="https://example.org/rss")
    db.record_check_result(sid)
    ids = []
    for name in ("Morning", "Evening"):
        wid = lists.create(name=name)["id"]
        lists.add_source(wid, sid)
        db.set_watchlist_briefing_settings(wid, briefing_cadence_seconds=9000)
        ids.append(wid)
    before = db.list_briefing_schedules()
    host = FullAppDestinationContext(app, "watchlists_collections")
    async with host.run_test(size=(160, 42)) as pilot:
        screen = host.screen_stack[-1]
        # The initial tree refresh can replace the inspector and the section
        # swap can restore focus after the table already contains rows.
        await _wait(
            pilot, lambda: screen._wc_loaded and not screen._surface_refresh_draining
        )
        screen.active_section = "sources"
        await _wait(
            pilot,
            lambda: (
                not screen._surface_refresh_draining
                and any(
                    table.row_count and table.region.width
                    for table in screen.query("#sources-table")
                )
            ),
        )
        table = screen.query_one("#sources-table", DataTable)
        table.focus()
        await _wait(pilot, lambda: table.has_focus)
        await pilot.press("enter")
        await _wait(pilot, lambda: screen.selected_source)
        assert screen.selected_source["id"] == f"local:subscription:{sid}"
        for action in ("cancel", "changed", "confirm", "resume"):
            # The previous action can recompose the inspector after its modal closes.
            for worker in list(app.workers):
                if worker.node is screen and worker.group == "wc_sources":
                    await worker.wait()
            await pilot.pause()
            await _wait(
                pilot,
                lambda: any(
                    button.is_mounted and button.region.width and not button.disabled
                    for button in screen.query("#inspector-feed-checks")
                ),
            )
            control = screen.query_one("#inspector-feed-checks", Button)
            assert ("Resume" if action == "resume" else "Pause") in str(control.label)
            control.press()
            await _wait(
                pilot,
                lambda: (
                    isinstance(app.screen, ConfirmationDialog)
                    and app.screen.query("#confirm-button")
                ),
            )
            assert all(
                name in app.screen.message for name in ("Morning", "Evening", "News")
            )
            if action == "changed":
                third = lists.create(name="Lunch")["id"]
                lists.add_source(third, sid)
            if action == "cancel":
                await pilot.press("escape")
            else:
                app.screen.query_one("#confirm-button", Button).press()
            await _wait(pilot, lambda: app.screen is screen)
            await _wait(pilot, lambda: not screen._tree_write_active)
            assert bool(db.get_subscription(sid)["is_active"]) is (action != "confirm")
            if action in {"confirm", "resume"}:
                await _wait(
                    pilot,
                    lambda action=action: (
                        screen.query("#inspector-feed-checks")
                        and ("Resume" if action == "confirm" else "Pause")
                        in str(screen.query_one("#inspector-feed-checks", Button).label)
                    ),
                )
    assert all(lists.list_sources(wid) == [sid] for wid in ids)
    assert before == db.list_briefing_schedules()
