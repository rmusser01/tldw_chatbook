"""TASK-41716: a bare Library landing puts focus in Library, not the nav bar.

Boots the real app, so Textual's compose-time ``AUTO_FOCUS`` (which picks the
nav bar's Home button) and the app's own screen reuse are both in play.
"""

from __future__ import annotations

import pytest

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_shell import (
    _LibraryEvidenceGates,
    _seed_conversations,
    _two_notes,
    _wait_for_condition,
    _wait_for_library_shell,
)
from Tests.UI.test_nav_veto_keeps_highlight import _activate_destination
from tldw_chatbook.Constants import LIBRARY_NAV_CONTEXT_INGEST
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
MEDIA_ROW = "library-row-browse-media"


def _app(start: str):
    app = _build_test_app(configured_default=start)
    _seed_conversations(app, [], notes=_two_notes())
    return app


async def _library(app, pilot) -> LibraryScreen:
    await _wait_for_condition(
        pilot,
        lambda: isinstance(app.screen, LibraryScreen),
        message="Library never became the active screen",
    )
    await _wait_for_library_shell(app.screen, pilot)
    return app.screen


async def _lands_on(app, pilot, widget_id: str) -> None:
    def focused() -> str | None:
        return getattr(app.screen.focused, "id", None)

    await _wait_for_condition(
        pilot,
        lambda: focused() == widget_id,
        message=lambda: f"landed on {focused()!r}, not {widget_id!r}",
    )
    # Late rail and landing syncs must not move it again.
    await pilot.pause(0.5)
    assert focused() == widget_id


async def test_boot_and_reused_returns_land_on_the_first_browse_row():
    app = _app("library")
    async with app.run_test(size=SIZE) as pilot:
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)

        # Leave from the nav bar and come back: once from the landing, once
        # from another canvas. The nav button that left must not keep focus.
        for row in ("", "browse-notes"):
            if row:
                await screen._select_library_rail_row(row)
            screen.set_focus(screen.query_one("#nav-home"))
            await _activate_destination(app, pilot, "home")
            assert app.screen is not screen
            await _activate_destination(app, pilot, "library")
            assert await _library(app, pilot) is screen
            await _lands_on(app, pilot, MEDIA_ROW)


async def test_first_arrival_from_another_screen_lands_on_the_first_browse_row():
    app = _app("home")
    async with app.run_test(size=SIZE) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: bool(app.screen.query("#nav-library")),
            message="Home never mounted",
        )
        await _activate_destination(app, pilot, "library")
        await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)


async def test_collapsed_rail_return_lands_on_its_handle():
    app = _app("library")
    async with app.run_test(size=SIZE) as pilot:
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)
        await pilot.click("#library-rail-collapse")
        await _lands_on(app, pilot, "library-rail-open")
        await _activate_destination(app, pilot, "home")
        await _activate_destination(app, pilot, "library")
        assert await _library(app, pilot) is screen
        await _lands_on(app, pilot, "library-rail-open")


async def test_get_started_rail_lands_on_import():
    gates = _LibraryEvidenceGates()
    gates.release_all()
    app = _build_test_app(configured_default="library")
    app.library_new_profile_admission = False
    library = app.app_config.setdefault("library", {})
    library.setdefault("rail_state", {})["lifecycle"] = "starter"
    gates.install(app)
    async with app.run_test(size=SIZE) as pilot:
        await _library(app, pilot)
        await _lands_on(app, pilot, "library-row-ingest-import-media")


async def test_rail_rebuild_neither_moves_nor_misplaces_the_landing():
    """Evidence that arrives late rebuilds the rail during or after a landing."""
    app = _app("library")
    async with app.run_test(size=SIZE) as pilot:
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)
        rail = screen.query_one("#library-rail")
        old_row = screen.focused

        async def rebuilt() -> None:
            await _wait_for_condition(
                pilot,
                lambda: screen.query_one(f"#{MEDIA_ROW}") is not old_row,
                message="the rail never rebuilt",
            )

        rail.refresh(recompose=True)
        await rebuilt()
        await _lands_on(app, pilot, MEDIA_ROW)

        # Land while the rail is rebuilding and has no rows to offer.
        old_row = screen.focused
        screen.set_focus(None)
        rail.recompose_in_flight = True
        screen._navigation_controller._land_content_focus_if_unfocused()
        assert screen.focused is None
        rail.refresh(recompose=True)
        await rebuilt()
        await _lands_on(app, pilot, MEDIA_ROW)


async def test_a_switch_from_the_landing_still_enters_collections():
    """The landing's own Media row must not pass for a click on Collections'."""
    app = _app("library")
    async with app.run_test(size=SIZE) as pilot:
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)
        await screen._select_library_rail_row("browse-collections")
        assert screen._library_pending_list_entry_focus


async def test_help_closing_over_a_chosen_nav_button_leaves_it_focused():
    """AC#3: only an arrival lands; a nav button the user tabbed to is theirs."""
    app = _app("library")
    async with app.run_test(size=SIZE) as pilot:
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)
        screen.set_focus(screen.query_one("#nav-home"))
        await pilot.press("f1")
        await _wait_for_condition(
            pilot, lambda: app.screen is not screen, message="F1 opened nothing"
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot, lambda: app.screen is screen, message="help never closed"
        )
        await _lands_on(app, pilot, "nav-home")


async def test_deep_link_and_rail_row_keep_their_own_focus():
    """Only a bare landing takes the rail: a link into Import keeps its field."""
    app = _app("home")
    async with app.run_test(size=SIZE) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: bool(app.screen.query("#nav-library")),
            message="Home never mounted",
        )
        link = {LIBRARY_NAV_CONTEXT_INGEST: True}
        for _arrival in ("first", "reused"):
            app.post_message(NavigateToScreen("library", link))
            screen = await _library(app, pilot)
            await _lands_on(app, pilot, "library-ingest-path")
            await _activate_destination(app, pilot, "home")
            assert app.screen is not screen

        await _activate_destination(app, pilot, "library")
        screen = await _library(app, pilot)
        await _lands_on(app, pilot, MEDIA_ROW)
        await pilot.click("#library-row-ingest-import-media")
        await _lands_on(app, pilot, "library-ingest-path")
