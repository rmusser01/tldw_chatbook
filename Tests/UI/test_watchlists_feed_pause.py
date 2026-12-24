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
    pytest.fail(
        f"Expected feed control did not become available\n{_frame(pilot.app.screen)}"
    )


def _frame(screen):
    return "\n".join(
        strip.text.rstrip() for strip in screen._compositor.render_strips()
    )


async def _tab_to(pilot, screen, control):
    for _ in range(85):
        if control.has_focus:
            return
        await pilot.press("tab")
    pytest.fail(f"Could not tab to {control!r}\n{_frame(screen)}")


@pytest.mark.parametrize(
    ("pointer", "width"),
    [(True, 100), (False, 100), (False, 160)],
    ids=["pointer", "keyboard", "wide-keyboard"],
)
async def test_cancel_pause_and_resume_shared_feed(pointer, width):
    app = _build_test_app()
    lists = app.watchlist_bundle_service
    db = lists.db
    # Pick a different row from the default so a missed click cannot pass.
    other = db.add_subscription(
        name="Arts", type="rss", source="https://example.org/arts"
    )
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
    async with host.run_test(size=(width, 42)) as pilot:
        screen = host.screen_stack[-1]
        # The initial tree refresh can replace the inspector and the section
        # swap can restore focus after the table already contains rows.
        await _wait(
            pilot, lambda: screen._wc_loaded and not screen._surface_refresh_draining
        )
        if pointer:
            assert await pilot.click("#wl-tab-sources", offset=(4, 0))
        else:
            await pilot.press("2")
        await _wait(
            pilot,
            lambda: (
                not screen._surface_refresh_draining
                and any(
                    table.row_count == 2 and table.region.width
                    for table in screen.query("#sources-table")
                )
            ),
        )
        table = screen.query_one("#sources-table", DataTable)
        assert table.cursor_row == 0
        if pointer:
            assert await pilot.click(table, offset=(7, 2))
            grip = screen.query_one("#wl-grip-right_rail", Button)
            assert str(grip.label) == "<---"
            assert await pilot.click(grip, offset=(2, grip.region.height // 2))
        else:
            await pilot.press("f6", "f6")
            await _tab_to(pilot, screen, table)
            await pilot.press("down", "enter")
        await _wait(
            pilot,
            lambda: (
                screen.selected_source
                and screen.selected_source["id"] == f"local:subscription:{sid}"
            ),
        )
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
            verb = "Resume" if action == "resume" else "Pause"
            assert str(control.label) == f"{verb} feed checks"
            if not pointer:
                await _tab_to(pilot, screen, control)
            await _wait(
                pilot, lambda control=control: str(control.label) in _frame(screen)
            )
            if pointer:
                assert await pilot.click(control, offset=(control.region.width // 2, 0))
            else:
                await pilot.press("enter")
            await _wait(
                pilot,
                lambda: (
                    isinstance(app.screen, ConfirmationDialog)
                    and app.screen.query("#confirm-button")
                    and app.screen.query_one("#cancel-button").has_focus
                    and "Affected Watchlists" in _frame(app.screen)
                ),
            )
            cancel = app.screen.query_one("#cancel-button", Button)
            confirm = app.screen.query_one("#confirm-button", Button)
            assert str(confirm.label) == verb
            affected = ("Morning", "Evening", "News")
            if action in {"confirm", "resume"}:
                affected += ("Lunch",)
            frame = _frame(app.screen)
            assert all(name in frame for name in affected), frame
            if action == "changed":
                third = lists.create(name="Lunch")["id"]
                lists.add_source(third, sid)
            if pointer:
                target = cancel if action == "cancel" else confirm
                assert await pilot.click(
                    target, offset=(target.region.width // 2, target.region.height // 2)
                )
            elif action == "cancel":
                await pilot.press("escape")
            else:
                await pilot.press("tab")
                assert confirm.has_focus
                await pilot.press("enter")
            await _wait(pilot, lambda: app.screen is screen)
            await _wait(pilot, lambda: not screen._tree_write_active)
            assert bool(db.get_subscription(sid)["is_active"]) is (action != "confirm")
            assert db.get_subscription(other)["is_active"]
            assert before == db.list_briefing_schedules()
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
