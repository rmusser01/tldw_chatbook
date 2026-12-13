"""Read later says where the item went, and that place counts it (TASK-34000.36 L-34).

Owner ruling, 2026-12-13 (binding): Media ▸ Sets ▸ "Review read-later (N)" is
the one place items saved for later are found again. Read later's
confirmation names it, the Sets picker shows the same count, and Home's count
opens it (TASK-32910 is folded in for that last half).

Everything here runs a real ``MediaDatabase`` under ``tmp_path``, the real
``LocalMediaReadingService`` over it, and the test app's real
``LibraryCollectionsDB`` for review sets. "The same store" is therefore a fact
about one database: the save, the count the confirmation quotes, the count
the picker shows and the set it builds all read the same file.
"""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest
from textual.widgets import Button

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Media import LocalMediaReadingService, MediaReadingScopeService
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _seed_conversations,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)

# _build_test_app reads config (TASK-41772); asyncio_mode is "auto".
pytestmark = pytest.mark.bootstrap_profile

SIZE = (160, 45)
TITLES = ("Team handbook", "Paper retrieval practice", "Meeting notes", "Reading list")


def _real_library(tmp_path, *, saved: tuple[int, ...] = (), trashed: tuple[int, ...] = ()):
    """Mount a real ``LibraryScreen`` over one real file-backed Media DB.

    Seeds one ``document`` per title in ``TITLES``, saves ``ids[i]`` for read
    later for each ``i`` in ``saved`` (in that order) and trashes ``ids[i]``
    for each ``i`` in ``trashed``.

    Returns:
        ``(host, app, screen, db, ids, notices)``. ``notices`` records every
        ``app.notify`` call as ``(str(message), kwargs)``.
    """
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-36")
    ids: list[int] = []
    for index, title in enumerate(TITLES):
        media_id, _uuid, _msg = db.add_media_with_keywords(
            title=title, media_type="document", content=f"Body of item {index}."
        )
        ids.append(media_id)
    for index in saved:
        db.save_media_to_read_it_later(ids[index])
    for index in trashed:
        db.mark_as_trash(ids[index])

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=[])
    app.media_db = db
    app.media_reading_scope_service = MediaReadingScopeService(
        LocalMediaReadingService(db), None
    )
    notices: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notices.append((str(message), kwargs))

    screen = LibraryScreen(app)
    host = LibraryProductionCSSHarness(app, screen=screen)
    return host, app, screen, db, ids, notices


async def _press_by_key(screen, pilot, selector: str) -> Button:
    """Focus ``selector``'s Button, wait until it holds focus, press Enter."""
    button = await _wait_for_selector(screen, pilot, selector)
    button.focus()
    await _wait_for_condition(
        pilot,
        lambda: screen.focused is button,
        message=lambda: f"{selector} never took focus; focused={screen.focused!r}",
    )
    await pilot.press("enter")
    return button


async def _open_by_link(screen, pilot, backing_id: int) -> None:
    """Open one Media item by id, as the by-link routes do, and wait for it."""
    canonical = f"local:media:{backing_id}"
    await screen._open_library_item_by_id("media", str(backing_id))
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == canonical
        and screen._media_state.reader_session.pending_request is None,
        message=lambda: (
            f"open-by-link of {backing_id} never settled: "
            f"{screen._media_state.reader_session!r}"
        ),
    )


def _active_set(screen):
    return screen._review_set_service().get_active_review_set()


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text.rstrip()
        for y in range(region.y, min(region.bottom, len(strips)))
    )


async def test_read_later_confirmation_names_where_the_item_went(tmp_path):
    """AC#6a: a first-timer pressed Read later and could not find the item
    again. The confirmation now names the one place it can be found, with
    the count that place shows (owner ruling, 2026-12-13).

    Review Focus 2: Remove later says nothing about where it went.

    RED on 5f89b829c1: the save is silent -- no "Saved for later" notice.
    """
    from tldw_chatbook.Library.review_set_state import read_later_saved_notice

    host, app, screen, db, ids, notices = _real_library(tmp_path)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            await _open_by_link(screen, pilot, ids[2])
            await _press_by_key(screen, pilot, "#library-media-read-later")
            # The save itself must land first, so a missing notice below is
            # the notice's absence and never a lost press.
            await _wait_for_condition(
                pilot,
                lambda: db.count_read_it_later_media() == 1,
                message="the Read later press never saved the item",
            )
            await _wait_for_condition(
                pilot,
                lambda: any(text.startswith("Saved for later") for text, _ in notices),
                message=lambda: f"no Saved-for-later notice; notices={notices!r}",
            )
            saved = [(t, k) for t, k in notices if t.startswith("Saved for later")]
            assert saved == [
                ("Saved for later · find it in Media ▸ Sets ▸ Review read-later (1).",
                 {"markup": False})
            ]
            assert saved[0][0] == read_later_saved_notice(1)
            assert db.count_read_it_later_media() == 1

            await _wait_for_condition(
                pilot,
                lambda: str(screen.query_one("#library-media-read-later", Button).label)
                == "Remove later",
                message="the toggle never showed the saved state",
            )
            await _press_by_key(screen, pilot, "#library-media-read-later")
            await _wait_for_condition(
                pilot,
                lambda: db.count_read_it_later_media() == 0
                and str(screen.query_one("#library-media-read-later", Button).label)
                == "Read later",
                message="Remove later never landed",
            )
            # P5: a notice would be sent after the detail refresh and an awaited
            # off-loop count, so absence is only evidence once the worker is done.
            await _wait_for_condition(
                pilot,
                lambda: not any(
                    w.name == "library_media_read_later_toggle" and not w.is_finished
                    for w in screen.workers
                ),
                message="the Read later toggle worker never finished",
            )
            assert [t for t, _ in notices if t.startswith("Saved for later")] == [saved[0][0]]
    finally:
        db.close_connection()


async def test_sets_names_the_read_later_count_and_opens_those_items(tmp_path):
    """AC#6b: the place the confirmation names shows the count, and pressing
    it opens exactly the saved items, newest saved first.

    RED on 5f89b829c1: the label is "Review read-later", with no count.
    """
    from tldw_chatbook.Widgets.Library.library_review_set_picker import (
        LibraryReviewSetPickerDialog,
    )

    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(0, 2))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()  # setup
            await _wait_for_condition(  # P6: a first-page recompose replaces Sets
                pilot,
                lambda: screen._library_media_browse_controller.applied_result is not None,
                message="the Media page never applied",
            )
            await _press_by_key(screen, pilot, "#library-media-review-sets")
            await _wait_for_condition(
                pilot,
                lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
                message="the Sets picker never opened",
            )
            picker = host.screen
            selector = "#library-review-set-picker-read-later"
            await _wait_for_condition(  # a pushed modal lays out a frame later
                pilot,
                lambda: picker.query_one(selector, Button).region.height > 0,
                message="the picker's read-later action never laid out",
            )
            button = picker.query_one(selector, Button)
            assert str(button.label) == "Review read-later (2)"
            assert "Review read-later (2)" in _painted(host, button.region)
            button.focus()
            await _wait_for_condition(
                pilot, lambda: picker.focused is button, message="never focused"
            )
            await pilot.press("enter")
            expected = db.list_read_it_later_media_ids()
            # Newest saved first, written out: the lister is the one the set
            # is built from, so comparing with it alone proves no order.
            # Same-second saves tie-break by media_id DESC, and ids[2] > ids[0].
            assert expected == [ids[2], ids[0]]
            await _wait_for_condition(
                pilot,
                lambda: _active_set(screen) is not None
                and screen._media_state.reader_session.loaded_id
                == f"local:media:{expected[0]}",
                message="the Read later set never opened in the Reader",
            )
            active = _active_set(screen)
            assert active.origin == "read_later"
            assert [item.backing_media_id for item in active.items] == expected
            await _wait_for_condition(
                pilot,
                lambda: "1 of 2"
                in _painted(host, screen.query_one("#library-media-review-banner").region),
                message=lambda: "the review banner never painted 1 of 2: "
                + repr(screen._active_review_set_banner()),
            )
    finally:
        db.close_connection()


# --- TASK-32910: Home's read-it-later link ----------------------------------


def _home_read_later_context() -> dict:
    """The context the app actually delivers for Home's suggestion (P1): the
    ``media`` alias default laid under Home's own key, as
    ``app_navigation.py:1011`` merges them."""
    from tldw_chatbook.Constants import TAB_MEDIA
    from tldw_chatbook.UI.Navigation.shell_destinations import LEGACY_ROUTE_NAV_CONTEXTS
    from tldw_chatbook.UI.Screens.home_screen import _home_primary_action_context

    home = _home_primary_action_context(SimpleNamespace(action_id="review_read_later"))
    return {**LEGACY_ROUTE_NAV_CONTEXTS[TAB_MEDIA], **home}


@pytest.mark.parametrize("arm", ["mounted", "before-mount", "reused-suspended"])
async def test_home_read_it_later_link_lands_on_the_read_later_set(tmp_path, arm):
    """TASK-32910 AC#1/#2, asserting the landing view, not that navigation
    happened. Three ways the app delivers the context: to a mounted
    Library, before Library mounts, and to a reused Library while it is
    suspended (the app applies context before ``switch_screen``).

    RED on 5f89b829c1: the merged context's mode lands Library on the Media
    list, and nothing reads ``browse_subview``, so no review set opens.
    """
    from textual.screen import Screen

    from tldw_chatbook.Constants import TAB_MEDIA
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA
    from tldw_chatbook.UI.Navigation.screen_registry import resolve_screen_route

    context = _home_read_later_context()
    assert context == {"mode": "media", "browse_subview": "read-it-later"}
    assert resolve_screen_route(TAB_MEDIA).class_name == "LibraryScreen"
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        if arm == "before-mount":
            screen.apply_navigation_context(context)
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            if arm == "mounted":
                screen.apply_navigation_context(context)
            elif arm == "reused-suspended":
                await host.push_screen(Screen())
                await _wait_for_condition(
                    pilot, lambda: host.screen is not screen, message="Library never suspended"
                )
                screen.apply_navigation_context(context)  # app_navigation.py:1048
                await host.pop_screen()                   # ... then the switch, :1088
                await _wait_for_condition(
                    pilot, lambda: host.screen is screen, message="Library never resumed"
                )
            expected = db.list_read_it_later_media_ids()
            # Newest saved first; same-second saves tie-break by media_id DESC.
            assert expected == [ids[3], ids[1]]
            await _wait_for_condition(
                pilot,
                lambda: _active_set(screen) is not None
                and screen._media_state.reader_session.loaded_id
                == f"local:media:{expected[0]}"
                and screen._media_state.reader_session.pending_request is None,
                message=lambda: (
                    f"never landed: row={screen._library_selected_row_id!r} "
                    f"set={_active_set(screen)!r} "
                    f"session={screen._media_state.reader_session!r}"
                ),
            )
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            assert _active_set(screen).origin == "read_later"
            assert [i.backing_media_id for i in _active_set(screen).items] == expected
            # P6: the banner paints a frame after the Reader opens -- poll it.
            await _wait_for_condition(
                pilot,
                lambda: "Read later"
                in _painted(host, screen.query_one("#library-media-review-banner").region)
                and "1 of 2"
                in _painted(host, screen.query_one("#library-media-review-banner").region),
                message=lambda: "the review banner never painted Read later 1 of 2: "
                + repr(screen._active_review_set_banner()),
            )
    finally:
        db.close_connection()


async def test_home_read_it_later_link_says_so_when_the_set_cannot_open(tmp_path):
    """TASK-32910: Home's link builds the Read later set with no picker
    wrapped around it, so a failure says so out loud and opens nothing.

    Without ``_open_read_later_review_set``'s handler the worker (run with
    ``exit_on_error=False``) dies without a word.
    """
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(1, 3))

    def locked_lister(**_kwargs):
        raise sqlite3.OperationalError("database is locked")

    db.list_read_it_later_media_ids = locked_lister
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: ("Couldn't open your read-later items.", {"severity": "error"})
                in notices,
                message=lambda: f"no failure notice; notices={notices!r}",
            )
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            assert _active_set(screen) is None
            assert screen._media_state.reader_session.loaded_id is None
    finally:
        db.close_connection()
