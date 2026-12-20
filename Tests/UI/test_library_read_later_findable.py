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

import asyncio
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


def _real_library(
    tmp_path,
    *,
    saved: tuple[int, ...] = (),
    trashed: tuple[int, ...] = (),
    notes: list | None = None,
):
    """Mount a real ``LibraryScreen`` over one real file-backed Media DB.

    Seeds one ``document`` per title in ``TITLES``, saves ``ids[i]`` for read
    later for each ``i`` in ``saved`` (in that order) and trashes ``ids[i]``
    for each ``i`` in ``trashed``. ``notes`` seeds the Notes source.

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
    _seed_conversations(app, [], notes=notes, media=[])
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


async def _open_media_list(screen, pilot) -> None:
    """Open Media from the rail and wait until the list has finished arriving.

    P6: the first page's recompose replaces Sets, so nothing is pressed
    before it applies. And the rail press owes the list its first-row
    landing (TASK-43528) until real input withdraws it. A programmatic
    ``focus()`` is not input, so a later page result could pay that landing
    again and take focus back from Sets (seen in 1 of 5 whole-file runs,
    twice). The user meets the list with row 0 focused, and anyone who then
    moves on to Sets has pressed a key, which withdraws the landing. So
    wait for row 0, then press an unbound key (``f19``) and wait for the
    landing to be withdrawn.
    """
    screen.query_one("#library-row-browse-media", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._library_media_browse_controller.applied_result is not None
        and getattr(screen.focused, "id", None) == "library-media-row-0",
        message=lambda: (
            "the Media list never arrived with row 0 focused: "
            f"applied={screen._library_media_browse_controller.applied_result is not None} "
            f"focused={screen.focused!r}"
        ),
    )
    await pilot.press("f19")  # the user's own key: no binding, withdraws the landing
    await _wait_for_condition(
        pilot,
        lambda: not screen._media_state.first_row_landing_owed,
        message="the first-row landing was never withdrawn",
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
            await _open_media_list(screen, pilot)  # setup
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

    Without ``library_read_later_door.open_read_later_review_set``'s handler the worker (run with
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


# --- TASK-34000.36 fix round 1 ----------------------------------------------


async def _wait_for_reader(screen, pilot, backing_id: int) -> None:
    """Wait until the Reader has loaded ``backing_id`` with nothing pending."""
    canonical = f"local:media:{backing_id}"
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == canonical
        and screen._media_state.reader_session.pending_request is None,
        message=lambda: (
            f"the Reader never showed {canonical}: "
            f"{screen._media_state.reader_session!r}"
        ),
    )


def _review_work_settled(screen) -> bool:
    """No Home-link flag left and no navigation or review-set worker running
    (Home's door runs in the resume group since the final-review round)."""
    return not screen._pending_library_read_later_review and not any(
        worker.group
        in {"library_nav_context", "library_review_set", "library_review_set_resume"}
        and not worker.is_finished
        for worker in screen.workers
    )


async def _apply_while_suspended(host, screen, pilot, context) -> None:
    """Deliver ``context`` as the app does to a retained Library: applied
    while another screen is on top (``app_navigation.py:1048``), then the
    switch back (``:1088``).

    Waits for ``on_screen_suspend`` itself, not only the stack change: in the
    app Library was suspended long before Home's link, and the handler
    withdraws pending focus landings, so applying ahead of it is a race the
    app never runs.
    """
    from textual.screen import Screen

    await host.push_screen(Screen())
    await _wait_for_condition(
        pilot,
        lambda: host.screen is not screen and screen._library_screen_suspended,
        message="Library never suspended",
    )
    screen.apply_navigation_context(context)
    await host.pop_screen()
    await _wait_for_condition(
        pilot,
        lambda: host.screen is screen and not screen._library_screen_suspended,
        message="Library never resumed",
    )


def _record_resume_rows(monkeypatch, screen) -> list:
    """Record the rail row each resume kick reads, in order.

    The kick (``_refresh_library_visit_surfaces``) runs in the same handler
    that clears ``_library_screen_suspended``, so once
    ``_apply_while_suspended`` returns, the delivery's resume is recorded.
    A suspended delivery bites a missing context-path page request only when
    that resume reads the old row: had the context's worker switched to
    Media first, the kick would request the page itself.
    """
    rows: list = []
    refresh = screen._refresh_library_visit_surfaces

    def recording() -> None:
        rows.append(screen._library_selected_row_id)
        refresh()

    monkeypatch.setattr(screen, "_refresh_library_visit_surfaces", recording)
    return rows


def _assert_resume_read_the_old_row(resume_rows: list) -> None:
    """The precondition a suspended-delivery arm needs (task-4 re-review m1)."""
    assert resume_rows and resume_rows[-1] != "browse-media", (
        "precondition lost: the resume ran after the context switched the row "
        f"to Media (rows read: {resume_rows!r}), so the resume kick requested "
        "the page and this arm no longer tests the context's own request"
    )


def _read_later_sets(screen) -> list:
    return [
        review_set
        for review_set in screen._review_set_service().list_review_sets()
        if review_set.origin == "read_later"
    ]


async def test_a_second_home_visit_resumes_the_read_later_set_where_you_left_it(
    tmp_path,
):
    """Review M2: Home's count stays on Home, so a second visit must resume
    the active, unfinished Read later set at the item reached -- not stack a
    second "Read later" set in Sets and restart at item 1.

    RED on b77654eafa: the second visit builds a new set, pauses the first
    ("Paused 'Read later' …") and reopens item 1.
    """
    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            expected = db.list_read_it_later_media_ids()
            assert expected == [ids[3], ids[1]]
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, expected[0])
            first = _active_set(screen)
            assert first is not None and first.origin == "read_later"
            screen.action_library_media_next_item()  # setup: the Reader's "]"
            await _wait_for_reader(screen, pilot, expected[1])
            await _wait_for_condition(
                pilot,
                lambda: _active_set(screen).cursor == 1,
                message=lambda: f"the walk never moved the cursor: {_active_set(screen)!r}",
            )

            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen),
                message="the second visit never settled",
            )
            assert [s.set_id for s in _read_later_sets(screen)] == [first.set_id]
            assert _active_set(screen).set_id == first.set_id
            assert not [t for t, _ in notices if t.startswith("Paused")]
            await _wait_for_reader(screen, pilot, expected[1])
            await _wait_for_condition(
                pilot,
                lambda: "2 of 2"
                in _painted(host, screen.query_one("#library-media-review-banner").region),
                message=lambda: "the banner never painted 2 of 2: "
                + repr(screen._active_review_set_banner()),
            )
    finally:
        db.close_connection()


async def test_sets_read_later_resumes_the_active_read_later_set(tmp_path, monkeypatch):
    """Review M2, the Sets door: "Review read-later (N)" pressed again while
    its set is active and unfinished resumes that set where it stands.

    Fix round 2, ruling 4: the Sets door lands focus in the Reader through
    the same landing as Home's link. Every Library focus write is recorded.

    RED on b77654eafa: the second press builds a second "Read later" set and
    reopens item 1. RED on 85f7490c1c: focus stays on Sets after the press.
    """
    from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
        LibraryAdaptiveReaderShell,
    )
    from tldw_chatbook.Widgets.Library.library_review_set_picker import (
        LibraryReviewSetPickerDialog,
    )

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0, 2))

    async def review_read_later_from_sets() -> None:
        await _press_by_key(screen, pilot, "#library-media-review-sets")
        await _wait_for_condition(
            pilot,
            lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
            message="the Sets picker never opened",
        )
        picker = host.screen
        selector = "#library-review-set-picker-read-later"
        await _wait_for_condition(  # a pushed modal composes a frame later
            pilot,
            lambda: picker.query_one(selector, Button).region.height > 0,
            message="the picker's read-later action never laid out",
        )
        button = picker.query_one(selector, Button)
        button.focus()
        await _wait_for_condition(
            pilot, lambda: picker.focused is button, message="action never focused"
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: host.screen is screen and _review_work_settled(screen),
            message="the Sets press never settled",
        )

    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            await _open_media_list(screen, pilot)  # setup
            expected = db.list_read_it_later_media_ids()
            assert expected == [ids[2], ids[0]]
            writes: list = []
            set_focus = screen.set_focus

            def record(widget, *args, **kwargs):
                writes.append(widget)
                return set_focus(widget, *args, **kwargs)

            monkeypatch.setattr(screen, "set_focus", record)
            await review_read_later_from_sets()
            await _wait_for_reader(screen, pilot, expected[0])
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "library-media-reader-find",
                message=lambda: (
                    f"focus never reached the Reader: focused={screen.focused!r} "
                    f"writes={[getattr(w, 'id', None) for w in writes]}"
                ),
            )
            reader = screen.query_one(".library-media-route", LibraryAdaptiveReaderShell)
            assert reader.work in screen.focused.ancestors_with_self
            assert writes[-1] is screen.focused
            assert sum(1 for widget in writes if widget is screen.focused) == 1
            first = _active_set(screen)
            assert first is not None and first.origin == "read_later"
            # Setup: the set stands at item 2. Set through the service, not
            # walked: a walk recomposes the Reader, and the list's follow-up
            # then lands focus on row 0 after the Sets focus below -- a test
            # race with the app's own landing (seen once in five whole-file
            # runs, fix round 4).
            screen._review_set_service().set_cursor(first.set_id, 1)

            await review_read_later_from_sets()
            assert [s.set_id for s in _read_later_sets(screen)] == [first.set_id]
            assert _active_set(screen).set_id == first.set_id
            assert not [t for t, _ in notices if t.startswith("Paused")]
            await _wait_for_reader(screen, pilot, expected[1])
    finally:
        db.close_connection()


async def test_a_character_navigation_clears_a_pending_read_later_landing():
    """Review M1 (ruling P2): the Home-link flag is re-decided BEFORE the
    character-admission branch, which returns early. Placed after it, a
    character navigation would leave a stale flag for the next
    after-recompose consumption to open over the character route.
    """
    from tldw_chatbook.UI.Library_Modules.library_unavailable_navigation import (
        _LibraryCharacterNavigationAdmission,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=[])
    screen = LibraryScreen(app)
    screen._pending_library_read_later_review = True
    stale = _LibraryCharacterNavigationAdmission(  # another profile's admission
        route=None, database=object(), generation=0
    )
    screen._apply_navigation_context_state({}, character_admission=stale)
    assert screen._pending_library_character_navigation is stale  # took the branch
    assert screen._pending_library_read_later_review is False


@pytest.mark.parametrize("active", ["another-origin", "finished-read-later"])
async def test_home_link_builds_a_fresh_set_when_no_read_later_set_is_unfinished(
    tmp_path, active
):
    """Review M2 and ruling 2, the other half of the rule: an UNFINISHED Read
    later set, active or paused, is resumed (see the paused pin below). With
    none -- only another origin's set, or a Read later set already finished
    -- a fresh Read later set is built.

    Guard on b77654eafa (which always builds); live once resuming exists.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            expected = db.list_read_it_later_media_ids()
            service = screen._review_set_service()
            if active == "another-origin":  # setup: a "Review these" set
                prior = service.create_review_set(
                    "Handbook", "browse", [(ids[0], TITLES[0])]
                )
            else:  # setup: a Read later set walked to the end
                prior = service.create_review_set(
                    "Read later",
                    "read_later",
                    [(i, dict(zip(ids, TITLES, strict=True))[i]) for i in expected],
                )
                for backing_id in expected:
                    service.mark_item_done(prior, backing_id, True)
                assert service.refresh_completion(prior, lambda _bid: True)
            assert service.get_active_review_set().set_id == prior

            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _active_set(screen).set_id != prior,
                message=lambda: f"the prior set was resumed: {_active_set(screen)!r}",
            )
            await _wait_for_reader(screen, pilot, expected[0])
            fresh = _active_set(screen)
            assert fresh.origin == "read_later"
            assert [item.backing_media_id for item in fresh.items] == expected
    finally:
        db.close_connection()


@pytest.mark.parametrize("origin", ["nav-home", "notes"])
async def test_home_link_puts_focus_in_the_reader(tmp_path, monkeypatch, origin):
    """Review M3: once the Read later set opens, focus is in the Reader --
    its first control, where a pick from a stage-holding list lands
    (TASK-38981) -- so Enter acts there instead of on ``nav-home`` (which
    leaves Library) or on a list control the recompose left behind.

    Every focus write is recorded, not only where focus ends (lesson "A
    focus test that checks only where focus ends passes a moment on a hidden
    control", TASK-41601).

    RED on b77654eafa: focus stays on ``nav-home`` (nav-home origin) or lands
    on ``#library-media-type-filter`` in the list (Notes origin).
    """
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_ROW_BROWSE_MEDIA,
        LIBRARY_ROW_BROWSE_NOTES,
    )
    from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
        LibraryAdaptiveReaderShell,
    )

    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            if origin == "notes":
                screen.query_one("#library-row-browse-notes", Button).press()  # setup
                await _wait_for_condition(
                    pilot,
                    lambda: screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES,
                    message="Notes never opened",
                )
            else:
                nav_home = screen.query_one("#nav-home")
                nav_home.focus()
                await _wait_for_condition(
                    pilot, lambda: screen.focused is nav_home, message="nav-home never focused"
                )
            writes: list = []
            set_focus = screen.set_focus

            def record(widget, *args, **kwargs):
                writes.append(widget)
                return set_focus(widget, *args, **kwargs)

            monkeypatch.setattr(screen, "set_focus", record)
            expected = db.list_read_it_later_media_ids()
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_reader(screen, pilot, expected[0])

            def written() -> list:
                return [getattr(widget, "id", None) for widget in writes]

            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and getattr(screen.focused, "id", None) == "library-media-reader-find",
                message=lambda: (
                    f"focus never reached the Reader: focused={screen.focused!r} "
                    f"writes={written()}"
                ),
            )
            reader = screen.query_one(".library-media-route", LibraryAdaptiveReaderShell)
            assert reader.work in screen.focused.ancestors_with_self
            assert writes[-1] is screen.focused, written()
            assert sum(1 for widget in writes if widget is screen.focused) == 1, written()

            await pilot.press("enter")  # Enter acts in the Reader
            await _wait_for_condition(
                pilot,
                lambda: screen._media_controller._library_media_find_state()[0],
                message=lambda: f"Enter never opened Find; focused={screen.focused!r}",
            )
            assert host.screen is screen
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
    finally:
        db.close_connection()


# --- TASK-34000.36 fix round 2 ----------------------------------------------


@pytest.mark.parametrize(
    ("pinned", "cursor", "saved", "expected", "expected_cursor"),
    [
        ((4, 2), 1, (1, 4, 2), (4, 2, 1), 1),  # appended at the end; cursor kept
        ((4, 2, 1), 1, (1, 2), (2, 1), 0),  # one before it dropped: cursor follows its item
        ((4, 2, 1), 1, (4, 1), (4, 1), 1),  # current dropped: the next remaining
        ((4, 2), 1, (9, 4), (4, 9), 1),  # nothing after it: the first appended
        ((4, 2), 1, (4,), (4,), 0),  # nothing after, nothing appended: last kept
        ((4, 2), 0, (), (), 0),  # nothing saved: nothing remains
        ((4,), 0, (9, 4), (4, 9), 1),  # every kept item reviewed: the first new (R2)
    ],
)
def test_reconcile_pinned_items_mirrors_the_store(
    pinned, cursor, saved, expected, expected_cursor
):
    """Ruling 1 (AC#7): a resumed Read later set mirrors the store. Kept
    items keep their order and done marks, the rest are dropped, new saves
    are appended, positions are dense, and the cursor follows its item."""
    from tldw_chatbook.Library.review_set_state import (
        ReviewSetItem,
        reconcile_pinned_items,
    )

    items = tuple(
        ReviewSetItem(position, bid, f"t{bid}", position == 0, "d" if position == 0 else None)
        for position, bid in enumerate(pinned)
    )
    result, new_cursor, truncated = reconcile_pinned_items(
        items, cursor, saved, {bid: f"t{bid}" for bid in saved}, cap=500
    )
    assert truncated is False
    assert tuple(item.backing_media_id for item in result) == expected
    assert [item.position for item in result] == list(range(len(expected)))
    assert new_cursor == expected_cursor
    for item in result:  # done marks travel with their item; new ones are open
        was_first = item.backing_media_id == pinned[0]
        assert (item.done, item.done_at) == (was_first, "d" if was_first else None)


async def test_resumed_read_later_set_counts_what_home_and_sets_count(tmp_path):
    """Ruling 1 (AC#7): "N of M" after a resume is the store's count, which
    is Home's count and Sets' count.

    1. An item saved after the set exists joins it at the end; the cursor
       stays on the current item.
    2. The current item, removed from Read later, leaves the set; the cursor
       moves to the next remaining item.
    3. A trashed item leaves it too; with nothing after it and nothing new,
       the cursor rests on the last item.

    RED on 85f7490c1c: the resumed set keeps its first snapshot.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    reading = LocalMediaReadingService(db)

    async def visit_from_home() -> None:
        await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
        await _wait_for_condition(
            pilot, lambda: _review_work_settled(screen), message="the visit never settled"
        )

    async def assert_counts_agree(count: int) -> None:
        assert db.count_read_it_later_media() == count  # the store
        assert app._local_read_later_count() == count  # Home's count
        assert await screen._media_controller._library_read_later_count() == count  # Sets'
        assert len(_active_set(screen).items) == count  # M

    def banner() -> str:
        return _painted(host, screen.query_one("#library-media-review-banner").region)

    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            first = _active_set(screen)
            screen.action_library_media_next_item()  # setup: the Reader's "]"
            await _wait_for_reader(screen, pilot, ids[1])

            db.save_media_to_read_it_later(ids[0])  # 1. saved since
            await visit_from_home()
            assert [i.backing_media_id for i in _active_set(screen).items] == [
                ids[3], ids[1], ids[0]
            ]
            assert _active_set(screen).set_id == first.set_id
            await assert_counts_agree(3)
            await _wait_for_reader(screen, pilot, ids[1])
            await _wait_for_condition(
                pilot, lambda: "2 of 3" in banner(), message=lambda: f"banner: {banner()!r}"
            )

            reading.remove_from_read_it_later(ids[1])  # 2. the current item leaves
            await visit_from_home()
            assert [i.backing_media_id for i in _active_set(screen).items] == [ids[3], ids[0]]
            await assert_counts_agree(2)
            await _wait_for_reader(screen, pilot, ids[0])
            await _wait_for_condition(
                pilot, lambda: "2 of 2" in banner(), message=lambda: f"banner: {banner()!r}"
            )

            db.mark_as_trash(ids[0])  # 3. trashed
            await visit_from_home()
            assert [i.backing_media_id for i in _active_set(screen).items] == [ids[3]]
            await assert_counts_agree(1)
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(  # its one item was reviewed by the walk
                pilot,
                lambda: "All 1 reviewed" in banner(),
                message=lambda: f"banner: {banner()!r}",
            )
            assert [s.set_id for s in _read_later_sets(screen)] == [first.set_id]
    finally:
        db.close_connection()


async def test_a_paused_read_later_set_is_reactivated_not_rebuilt(tmp_path):
    """Ruling 2: the newest unfinished Read later set is resumed whether it
    is active or paused, and reactivated. No sibling is built while one
    exists. Here two unfinished ones exist (as stacked before fix round 1)
    and another set is active.

    RED on 85f7490c1c: only an ACTIVE Read later set resumes, so a third
    "Read later" set is built.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            expected = db.list_read_it_later_media_ids()
            titles = dict(zip(ids, TITLES, strict=True))
            pairs = [(bid, titles[bid]) for bid in expected]
            service = screen._review_set_service()  # setup
            older = service.create_review_set("Read later", "read_later", pairs)
            newer = service.create_review_set("Read later", "read_later", pairs)
            service.set_cursor(newer, 1)
            service.create_review_set("Handbook", "browse", [(ids[0], TITLES[0])])
            assert service.get_active_review_set().origin == "browse"

            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _active_set(screen).origin == "read_later"
                and _review_work_settled(screen),
                message=lambda: f"never resumed: {_active_set(screen)!r}",
            )
            assert sorted(s.set_id for s in _read_later_sets(screen)) == sorted(
                [older, newer]
            )
            assert _active_set(screen).set_id == newer
            await _wait_for_reader(screen, pilot, expected[1])
    finally:
        db.close_connection()


# --- TASK-34000.36 fix round 3 ----------------------------------------------


def test_reconcile_caps_only_what_it_appends():
    """Re-review N4: the cap never drops an item that is still saved, nor its
    done mark -- an older saved item outside the newest-titles window is kept.
    Only appended items are capped, and the cut is reported."""
    from tldw_chatbook.Library.review_set_state import (
        ReviewSetItem,
        reconcile_pinned_items,
    )

    items = (ReviewSetItem(0, 4, "t4", True, "d"), ReviewSetItem(1, 2, "t2", False))
    saved_ids = (9, 8, 2, 7, 4)  # every saved id, newest first; 4 and 2 still saved
    titles = {9: "t9", 8: "t8", 7: "t7"}  # the newest-titles window: no 4, no 2
    result, cursor, truncated = reconcile_pinned_items(
        items, 1, saved_ids, titles, cap=3
    )
    assert [(i.backing_media_id, i.done, i.done_at) for i in result] == [
        (4, True, "d"), (2, False, None), (9, False, None)
    ]
    assert cursor == 1
    assert truncated is True  # 8 and 7 are saved but left out

    # R4: below the cap, a saved id with no title yet (trashed between the two
    # reads) is not a cut, and is not reported as one.
    result, _cursor, truncated = reconcile_pinned_items(
        items[:1], 0, (9, 8, 4), {9: "t9"}, cap=500
    )
    assert [i.backing_media_id for i in result] == [4, 9]
    assert truncated is False


async def _choose_in_sets(host, screen, pilot, selector: str) -> Button:
    """Open Sets by key, then press ``selector`` in its picker by key, and
    wait until the press has settled back on Library."""
    from tldw_chatbook.Widgets.Library.library_review_set_picker import (
        LibraryReviewSetPickerDialog,
    )

    await _press_by_key(screen, pilot, "#library-media-review-sets")
    await _wait_for_condition(
        pilot,
        lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
        message="the Sets picker never opened",
    )
    picker = host.screen
    await _wait_for_condition(  # a pushed modal composes a frame later
        pilot,
        lambda: picker.query_one(selector, Button).region.height > 0,
        message=f"{selector} never laid out",
    )
    button = picker.query_one(selector, Button)
    button.focus()
    await _wait_for_condition(
        pilot, lambda: picker.focused is button, message=f"{selector} never focused"
    )
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: host.screen is screen and _review_work_settled(screen),
        message=f"the {selector} press never settled",
    )
    return button


async def test_home_resume_leaves_media_select_mode_so_the_walk_works(tmp_path):
    """Re-review N1: Media's Select mode survives leaving Library, and a
    resume must leave it before the Reader opens (task-31233), as the build
    does -- otherwise "]" is dead in the Reader it opened.

    Fix round 4 (R1): the selection was not consumed, so its discard is
    announced, as leaving Select without acting always is (task-2853 AC4).

    RED on 0316f95020: the resume opens over armed Select mode and "]" does
    nothing. RED on bac04055b4: the 2-item selection vanishes unannounced.
    """
    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])  # the set exists now
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            screen._media_controller._toggle_library_media_select_mode()  # setup: Select
            assert screen._media_state.select_mode is True
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query(".library-media-row")) >= 2,
                message="the list never showed two rows",
            )
            for row in list(screen.query(".library-media-row"))[:2]:  # setup: 2 selected
                screen._media_state.row_selection.toggle(row.media_id)
            assert screen._media_state.row_selection.count == 2

            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and screen._media_state.view == "viewer"
                and getattr(screen.focused, "id", None) == "library-media-reader-find",
                message=lambda: (
                    f"the resume never landed in the Reader: view={screen._media_state.view!r} "
                    f"select_mode={screen._media_state.select_mode} focused={screen.focused!r}"
                ),
            )
            await pilot.press("]")  # the user's walk key, on the landed control
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.reader_session.loaded_id == f"local:media:{ids[1]}"
                and screen._media_state.reader_session.pending_request is None,
                message=lambda: (
                    f'"]" never advanced: select_mode={screen._media_state.select_mode} '
                    f"session={screen._media_state.reader_session!r}"
                ),
            )
            assert screen._media_state.select_mode is False
            assert [t for t, _ in notices if t.startswith("Selection discarded")] == [
                "Selection discarded (2 items)."
            ]
    finally:
        db.close_connection()


async def test_the_picker_row_resumes_read_later_caught_up_with_the_store(tmp_path):
    """Re-review N2: every door that resumes a Read later set reconciles it
    the same way -- here the picker's own row for the set, not its "Review
    read-later" action. M equals the store, Home's and Sets' counts.

    RED on 0316f95020: the row's Open activates the set as pinned.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(0, 2))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            await _open_media_list(screen, pilot)  # setup
            await _choose_in_sets(host, screen, pilot, "#library-review-set-picker-read-later")
            await _wait_for_reader(screen, pilot, ids[2])
            first = _active_set(screen)
            # Setup: the set stands at item 2 (set, not walked: see the Sets
            # resume test above for the focus race a walk starts).
            screen._review_set_service().set_cursor(first.set_id, 1)

            db.save_media_to_read_it_later(ids[3])  # saved since
            row = await _choose_in_sets(host, screen, pilot, "#library-review-set-open-0")
            assert row.review_set_id == first.set_id  # it was the set's own row
            assert [i.backing_media_id for i in _active_set(screen).items] == [
                ids[2], ids[0], ids[3]
            ]
            assert db.count_read_it_later_media() == 3
            assert app._local_read_later_count() == 3
            assert await screen._media_controller._library_read_later_count() == 3
            await _wait_for_reader(screen, pilot, ids[0])  # the set's cursor item
    finally:
        db.close_connection()


async def test_resume_past_the_cap_keeps_saved_items_and_says_so(tmp_path, monkeypatch):
    """Re-review N4, with the cap shrunk to 2 through its one seam
    (``review_set_state.REVIEW_SET_CAP``, read at call time):
    - the set's only item is saved for later but older than the newest-titles
      window (cap + 1), and it is reviewed: it stays, done mark and all;
    - only the newest new save is appended; the cut is said out loud.

    Fix round 4: the notice says what is true ("Showing N of M saved
    items.", R4), at information level, once per session; and with every
    kept item reviewed, the set resumes at its first new item (R2).

    RED on 0316f95020: the old item and its mark are dropped, and the set
    fills with the window instead. RED on bac04055b4: "Showing the first 2
    saved items." as a warning, on every resume.
    """
    from tldw_chatbook.Library import review_set_state

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0,))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            service = screen._review_set_service()  # setup: a reviewed one-item set
            set_id = service.create_review_set("Read later", "read_later", [(ids[0], TITLES[0])])
            service.mark_item_done(set_id, ids[0], True)
            for index in (1, 2, 3):
                db.save_media_to_read_it_later(ids[index])
            assert db.list_read_it_later_media_ids() == [ids[3], ids[2], ids[1], ids[0]]
            monkeypatch.setattr(review_set_state, "REVIEW_SET_CAP", 2)

            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            resumed = _active_set(screen)
            assert resumed.set_id == set_id
            assert [(i.backing_media_id, i.done) for i in resumed.items] == [
                (ids[0], True), (ids[3], False)
            ]
            assert [(t, k) for t, k in notices if t.startswith("Showing")] == [
                ("Showing 2 of 4 saved items.", {"severity": "information"})
            ]
            await _wait_for_reader(screen, pilot, ids[3])  # its first new item

            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled again"
            )
            assert _active_set(screen).set_id == set_id  # resumed again, past the cap
            assert len([t for t, _ in notices if t.startswith("Showing")]) == 1  # once
    finally:
        db.close_connection()


async def test_the_rail_auto_resume_catches_read_later_up_with_the_store(tmp_path):
    """Re-review N2, the fourth door: entering Media from the rail with the
    Read later set active resumes it at its cursor (task-31234) -- caught up
    with the store like every other door.

    RED (the auto-resume without the shared resume, as on 0316f95020): the
    set keeps the item un-saved since, and M is 2 against a store of 1.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    reading = LocalMediaReadingService(db)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            # Setup: back to the list, as auto-resume opens only from it.
            screen._media_controller._exit_library_media_viewer()
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            reading.remove_from_read_it_later(ids[3])  # the current item leaves

            screen.query_one("#library-row-browse-notes", Button).press()  # setup
            await _wait_for_condition(
                pilot,
                lambda: screen._library_selected_row_id == "browse-notes",
                message="Notes never opened",
            )
            screen.query_one("#library-row-browse-media", Button).press()  # the rail entry
            await _wait_for_condition(
                pilot,
                lambda: [i.backing_media_id for i in _active_set(screen).items] == [ids[1]],
                message=lambda: f"never caught up: {_active_set(screen)!r}",
            )
            assert db.count_read_it_later_media() == 1
            assert app._local_read_later_count() == 1
            await _wait_for_reader(screen, pilot, ids[1])
    finally:
        db.close_connection()


# --- TASK-34000.36 fix round 4 ----------------------------------------------


def _auto_resume_settled(screen) -> bool:
    return not any(
        worker.group == "library_review_set_resume" and not worker.is_finished
        for worker in screen.workers
    )


async def _enter_media_from_the_rail(screen, pilot) -> None:
    """Rail to Notes (setup), then back to Media by key: the auto-resume door."""
    screen.query_one("#library-row-browse-notes", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._library_selected_row_id == "browse-notes",
        message="Notes never opened",
    )
    await _press_by_key(screen, pilot, "#library-row-browse-media")


@pytest.mark.parametrize("door", ["home", "rail"])
async def test_a_finished_read_later_set_rolls_on_with_new_saves(tmp_path, door):
    """Ruling R2: a Read later set is one rolling set. A finished set that
    gains new saves becomes unfinished and resumes at its first new item --
    the same from Home's link and from the rail's auto-resume.

    RED on bac04055b4: Home builds a fresh set beside the finished one; the
    rail revives it at its old cursor instead of the new item.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            expected = db.list_read_it_later_media_ids()
            titles = dict(zip(ids, TITLES, strict=True))
            service = screen._review_set_service()  # setup: walked to the end
            finished = service.create_review_set(
                "Read later", "read_later", [(bid, titles[bid]) for bid in expected]
            )
            for bid in expected:
                service.mark_item_done(finished, bid, True)
            service.set_cursor(finished, 1)
            assert service.refresh_completion(finished, lambda _bid: True)
            db.save_media_to_read_it_later(ids[0])  # a new save

            if door == "home":
                screen.apply_navigation_context(_home_read_later_context())
            else:
                await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and _auto_resume_settled(screen)
                and _active_set(screen).set_id == finished
                and _active_set(screen).completed_at is None,
                message=lambda: f"never rolled on: {_active_set(screen)!r}",
            )
            rolled = _active_set(screen)
            assert [i.backing_media_id for i in rolled.items] == [*expected, ids[0]]
            assert rolled.cursor == 2  # its first new item
            assert [s.set_id for s in _read_later_sets(screen)] == [finished]
            await _wait_for_reader(screen, pilot, ids[0])
    finally:
        db.close_connection()


async def test_an_unchanged_read_later_set_is_not_rewritten_on_media_entry(
    tmp_path, monkeypatch
):
    """Fix round 4 (R3): entering Media with the Read later set active and
    nothing changed in the store writes nothing (no revision bump, so the
    on-loop set caches stay warm) and looks up no titles (titles are read
    only for saved ids not yet in the set).

    RED on bac04055b4: every entry rewrites the set and fetches the newest
    titles window.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            service = screen._review_set_service()
            revision = service.revision
            before = _active_set(screen)
            lookups: list = []
            scope = app.media_reading_scope_service
            search = scope.search_media

            def recording(*args, **kwargs):
                if "id_allowlist" in kwargs:
                    lookups.append(list(kwargs["id_allowlist"]))
                return search(*args, **kwargs)

            monkeypatch.setattr(scope, "search_media", recording)

            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _auto_resume_settled(screen)
                and screen._media_state.view == "viewer",
                message=lambda: f"the auto-resume never opened: view={screen._media_state.view!r}",
            )
            await _wait_for_reader(screen, pilot, ids[3])
            assert service.revision == revision
            assert _active_set(screen) == before
            assert lookups == []
    finally:
        db.close_connection()


async def test_the_rail_auto_resume_leaves_select_mode_so_the_walk_works(tmp_path):
    """Fix round 4 (R5): the rail's auto-resume opens the Reader out of
    Select mode too (task-31233), as every Read later door now does -- or
    "]" is dead in the Reader it opened.

    RED on bac04055b4: the Reader opens over armed Select mode.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            screen._media_controller._toggle_library_media_select_mode()  # setup: Select
            assert screen._media_state.select_mode is True

            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _auto_resume_settled(screen)
                and screen._media_state.view == "viewer"
                and screen._media_state.reader_session.loaded_id == f"local:media:{ids[3]}"
                and screen._media_state.reader_session.pending_request is None,
                message=lambda: (
                    f"the auto-resume never opened: view={screen._media_state.view!r} "
                    f"select_mode={screen._media_state.select_mode}"
                ),
            )
            await pilot.press("]")
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.reader_session.loaded_id == f"local:media:{ids[1]}",
                message=lambda: (
                    f'"]" never advanced: select_mode={screen._media_state.select_mode} '
                    f"focused={screen.focused!r} session={screen._media_state.reader_session!r}"
                ),
            )
            assert screen._media_state.select_mode is False
    finally:
        db.close_connection()


# --- TASK-34000.36 fix round 5 ----------------------------------------------


async def test_home_resume_appends_an_id_only_the_other_candidate_pins(tmp_path):
    """Re-review 3, X1: titles are looked up for every saved id that SOME
    rolling candidate lacks, not only for ids no candidate pins. Shape (the
    re-review's probe): A newest and finished, B older, unfinished and active,
    both pinning [4, 2]. 2 is un-saved (Home: B drops it, A is skipped and
    keeps its pin), then saved again. Home resumes B, which must append 2:
    M equals the store and Home's count. The rail then agrees.

    (With two UNFINISHED sets the rolling candidates collapse to one -- the
    newest set is the newest unfinished one -- so the gap needs a finished
    newest set.)

    RED on a2bfdb7b6e: Home resumes B with M == 1 against a store of 2.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    reading = LocalMediaReadingService(db)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            expected = db.list_read_it_later_media_ids()
            assert expected == [ids[3], ids[1]]
            titles = dict(zip(ids, TITLES, strict=True))
            pairs = [(bid, titles[bid]) for bid in expected]
            service = screen._review_set_service()  # setup
            older = service.create_review_set("Read later", "read_later", pairs)
            newest = service.create_review_set("Read later", "read_later", pairs)
            for bid in expected:
                service.mark_item_done(newest, bid, True)
            assert service.refresh_completion(newest, lambda _bid: True)
            service.activate(older)  # as a picker-row reopen leaves it

            reading.remove_from_read_it_later(ids[1])  # setup: B drops 2 at Home
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and [i.backing_media_id for i in _active_set(screen).items] == [ids[3]],
                message=lambda: f"B never dropped 2: {_active_set(screen)!r}",
            )
            assert _active_set(screen).set_id == older

            db.save_media_to_read_it_later(ids[1])  # saved again
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            resumed = _active_set(screen)
            assert resumed.set_id == older
            assert sorted(i.backing_media_id for i in resumed.items) == sorted(expected)
            assert len(resumed.items) == db.count_read_it_later_media() == 2
            assert app._local_read_later_count() == 2

            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _auto_resume_settled(screen) and screen._media_state.view == "viewer",
                message="the auto-resume never opened",
            )
            assert _active_set(screen) == resumed  # the rail agrees, unchanged
    finally:
        db.close_connection()


async def test_a_capped_build_announces_once_and_the_resume_does_not_repeat_it(
    tmp_path, monkeypatch
):
    """Re-review 3 nit: the first Read later build past the cap says "Review
    set capped at the first N items."; the next resume of the same set in the
    same session must not say it again as "Showing N of M saved items."

    RED on a2bfdb7b6e: both notices appear.
    """
    from tldw_chatbook.Library import review_set_state

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0, 1, 2, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            monkeypatch.setattr(review_set_state, "REVIEW_SET_CAP", 2)
            screen.apply_navigation_context(_home_read_later_context())  # builds
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen) and _active_set(screen) is not None,
                message="never built",
            )
            built = _active_set(screen)
            assert len(built.items) == 2
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never resumed"
            )
            assert _active_set(screen).set_id == built.set_id
            cap_notices = [
                t for t, _ in notices if t.startswith(("Review set capped", "Showing"))
            ]
            assert cap_notices == ["Review set capped at the first 2 items."]
    finally:
        db.close_connection()


# --- TASK-34000.36 Task 4: fix round 5's cap-notice latch, carried ----------


@pytest.mark.parametrize("failure", ["storage-missing", "write-error"])
async def test_a_failed_capped_build_leaves_the_next_resume_its_cap_notice(
    tmp_path, monkeypatch, failure
):
    """The session's one Read later cap notice is latched only once it has
    been shown. A capped build that fails says nothing about the cap, so the
    next resume past the cap must still say "Showing N of M saved items."
    (cap 2, 4 saved).

    - storage-missing: an unfinished Read later set waits in review-set
      storage that is unavailable at the first visit, so Home builds and the
      build finds nowhere to pin; storage is back for the second visit,
      which resumes that set.
    - write-error: the newest Read later set is finished and full, so
      catching up adds nothing and Home builds, and the build's write fails;
      one of its items is then un-saved, so the second visit rolls the set on
      with a new item.

    RED on e3e55457e6: the latch was set before the build ran, so the resume
    said nothing.
    """
    from tldw_chatbook.Library import review_set_state

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0, 1, 2, 3))
    titles = dict(zip(ids, TITLES, strict=True))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            newest = db.list_read_it_later_media_ids()[:2]
            service = screen._review_set_service()  # setup
            waiting = service.create_review_set(
                "Read later", "read_later", [(bid, titles[bid]) for bid in newest]
            )
            storage = app.local_library_collections_db
            if failure == "write-error":
                for bid in newest:
                    service.mark_item_done(waiting, bid, True)
                assert service.refresh_completion(waiting, lambda _bid: True)

                def locked(*_args, **_kwargs):
                    raise sqlite3.OperationalError("database is locked")

                monkeypatch.setattr(service, "create_review_set", locked)
                failed = ("Couldn't open your read-later items.", {"severity": "error"})
            else:
                app.local_library_collections_db = None  # the storage goes missing
                screen._cached_review_set_service = None
                failed = ("Review-set storage is unavailable.", {"severity": "error"})
            monkeypatch.setattr(review_set_state, "REVIEW_SET_CAP", 2)

            screen.apply_navigation_context(_home_read_later_context())  # builds, fails
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen) and failed in notices,
                message=lambda: f"the capped build never failed; notices={notices!r}",
            )
            assert not [t for t, _ in notices if t.startswith(("Review set capped", "Showing"))]

            if failure == "write-error":
                LocalMediaReadingService(db).remove_from_read_it_later(newest[1])
            else:
                app.local_library_collections_db = storage  # the storage is back
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never resumed"
            )
            assert _active_set(screen).set_id == waiting
            assert [(t, k) for t, k in notices if t.startswith("Showing")] == [
                (
                    f"Showing 2 of {db.count_read_it_later_media()} saved items.",
                    {"severity": "information"},
                )
            ]
    finally:
        db.close_connection()


# --- TASK-34000.36 Task 4: L-34 AC#7, one store end to end -------------------


@pytest.mark.parametrize("delivery", ["before-mount", "reused"])
async def test_home_count_and_the_read_later_set_agree_when_a_saved_item_is_trashed(
    tmp_path, monkeypatch, delivery
):
    """AC#7: Home's "Read-it-later: N items", the set its link opens, and the
    Sets entry count one store and show the same items -- with a saved item
    trashed after it was saved.

    Two deliveries of Home's context:
    - before-mount: Library's first visit;
    - reused: Library was visited (its hub, so Media never loaded a page),
      then left, and the context reaches it while suspended
      (``app_navigation.py:1048``, then the switch at ``:1088``). The Media
      list beside the opened set must load its page too, with rows, not
      read "No page loaded" (AC#7, controller ruling 2026-12-14).

    RED on 5f89b829c1: the link opens no set (TASK-32910). RED on
    dc0cb6b7cc (reused): the Media page is never requested. Counting the
    trashed item in the Sets entry (``_library_read_later_count`` with
    ``include_trash=True``) fails both.
    """
    from tldw_chatbook.Constants import TAB_MEDIA
    from tldw_chatbook.Home.dashboard_state import HomeDashboardInput, choose_next_best_action
    from tldw_chatbook.UI.Navigation.shell_destinations import LEGACY_ROUTE_NAV_CONTEXTS
    from tldw_chatbook.UI.Screens.home_screen import _home_primary_action_context
    from tldw_chatbook.Widgets.Library.library_review_set_picker import (
        LibraryReviewSetPickerDialog,
    )

    host, app, screen, db, ids, _notices = _real_library(
        tmp_path, saved=(0, 1, 2), trashed=(1,)
    )
    try:
        home_count = app._local_read_later_count()
        assert home_count == 2
        action = choose_next_best_action(
            HomeDashboardInput(model_ready=True, has_library_content=True,
                               console_ready=True, read_later_count=home_count)
        )
        assert action.label == "Read-it-later: 2 items"
        # P1: what the app delivers for Home's action on the ``media`` route.
        assert action.target_route == TAB_MEDIA
        context = {
            **LEGACY_ROUTE_NAV_CONTEXTS[action.target_route],
            **_home_primary_action_context(action),
        }
        if delivery == "before-mount":
            screen.apply_navigation_context(context)
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            if delivery == "reused":
                assert screen._library_media_browse_controller.freshness == "uninitialized"
                resume_rows = _record_resume_rows(monkeypatch, screen)
                await _apply_while_suspended(host, screen, pilot, context)
                _assert_resume_read_the_old_row(resume_rows)
            await _wait_for_condition(
                pilot, lambda: _active_set(screen) is not None,
                message="Home's link opened no set",
            )
            live = [i.backing_media_id for i in _active_set(screen).items]
            assert len(live) == home_count
            assert live == db.list_read_it_later_media_ids()
            assert ids[1] not in live
            browse = screen._library_media_browse_controller
            await _wait_for_condition(  # P6: Sets only after the Media page applied
                pilot,
                lambda: browse.applied_result is not None,
                message=lambda: (
                    f"the Media page never applied: freshness={browse.freshness!r} "
                    f"loading={browse.loading}"
                ),
            )
            # The list beside the Reader shows the page's rows: the live items,
            # trashed one excluded.
            assert browse.freshness == "fresh"
            assert len(browse.retained_items) == len(ids) - 1
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query(".library-media-row")) == len(ids) - 1,
                message=lambda: (
                    f"the list painted {len(screen.query('.library-media-row'))} rows"
                ),
            )
            # The link lands focus on the Reader's Find once its item loads;
            # let that settle first, or it can take focus back from Sets.
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and getattr(screen.focused, "id", None) == "library-media-reader-find",
                message=lambda: f"the link's landing never settled: focused={screen.focused!r}",
            )
            await _press_by_key(screen, pilot, "#library-media-review-sets")
            await _wait_for_condition(
                pilot, lambda: isinstance(host.screen, LibraryReviewSetPickerDialog),
                message="the Sets picker never opened",
            )
            picker = host.screen
            selector = "#library-review-set-picker-read-later"
            await _wait_for_condition(  # a pushed modal composes a frame later
                pilot,
                lambda: picker.query_one(selector, Button).region.height > 0,
                message="the picker's read-later action never laid out",
            )
            label = str(picker.query_one(selector, Button).label)
            assert label == f"Review read-later ({home_count})"
    finally:
        db.close_connection()


# --- TASK-34000.36 Task 4 fix round 1: a Media context loads Media's page once -


def _record_page_fetches(monkeypatch, app, gate=None) -> list:
    """Record each Media list page fetch (the browse page alone passes
    ``match_reasons=True``); with ``gate``, a fetch waits until it is set."""
    fetches: list = []
    scope = app.media_reading_scope_service
    search = scope.search_media

    def recording(*args, **kwargs):
        if kwargs.get("match_reasons"):
            fetches.append(kwargs.get("offset"))
            if gate is not None:
                gate.wait(10)
        return search(*args, **kwargs)

    monkeypatch.setattr(scope, "search_media", recording)
    return fetches


def _media_page_idle(screen) -> bool:
    """No navigation-context worker or Media page load is still running."""
    return not screen._library_media_browse_controller.loading and not any(
        worker.group in {"library_nav_context", "library-media-browse"}
        and not worker.is_finished
        for worker in screen.workers
    )


@pytest.mark.parametrize(
    "route", ["current", "suspended", "worker-first", "current-after-notes"]
)
async def test_a_media_context_loads_a_never_requested_media_page_once(
    tmp_path, monkeypatch, route
):
    """AC#7 (controller ruling 2026-12-14): a plain ``{"mode": "media"}``
    context reaching a Library that never loaded Media requests the first
    page once, as Library's first visit does:
    - current: Library is on screen (no resume follows);
    - suspended: applied while suspended, then switched back at once (the
      resume runs before the context lands);
    - worker-first: the context lands while still suspended, then the switch
      (the resume's own kick reads Media and owns the request);
    - current-after-notes: a Notes context lands first and must request no
      Media page (Media is not the list on screen), so none is left pending.

    RED on dc0cb6b7cc (current, suspended, current-after-notes): no page is ever requested ("No
    page loaded"). worker-first is a guard there (the resume's kick already
    loads it); it pins that the context adds no second fetch.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, trashed=(1,))
    fetches = _record_page_fetches(monkeypatch, app)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            browse = screen._library_media_browse_controller
            assert browse.freshness == "uninitialized" and fetches == []
            context = {"mode": "media"}
            if route == "current-after-notes":
                screen.apply_navigation_context({"mode": "notes"})
                await _wait_for_condition(
                    pilot,
                    lambda: _media_page_idle(screen)
                    and screen._library_selected_row_id == "browse-notes",
                    message=lambda: (
                        f"the Notes context never settled: row={screen._library_selected_row_id!r} "
                        f"media loading={browse.loading} fetches={fetches}"
                    ),
                )
                assert fetches == [] and not browse.loading
            if route.startswith("current"):
                screen.apply_navigation_context(context)
            elif route == "suspended":
                resume_rows = _record_resume_rows(monkeypatch, screen)
                await _apply_while_suspended(host, screen, pilot, context)
                _assert_resume_read_the_old_row(resume_rows)
            else:
                from textual.screen import Screen

                await host.push_screen(Screen())
                await _wait_for_condition(
                    pilot,
                    lambda: host.screen is not screen and screen._library_screen_suspended,
                    message="Library never suspended",
                )
                screen.apply_navigation_context(context)
                await _wait_for_condition(
                    pilot,
                    lambda: _media_page_idle(screen)
                    and screen._library_selected_row_id == "browse-media",
                    message="the context never landed while suspended",
                )
                await host.pop_screen()
            await _wait_for_condition(
                pilot,
                lambda: browse.applied_result is not None and _media_page_idle(screen),
                message=lambda: (
                    f"the Media page never applied: freshness={browse.freshness!r} "
                    f"fetches={fetches}"
                ),
            )
            assert screen._library_selected_row_id == "browse-media"
            assert len(browse.retained_items) == len(ids) - 1
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query(".library-media-row")) == len(ids) - 1,
                message=lambda: f"the list painted {len(screen.query('.library-media-row'))} rows",
            )
            assert len(fetches) == 1, fetches  # one request: no second fetch
    finally:
        db.close_connection()


@pytest.mark.parametrize("page", ["loaded", "loading"])
async def test_a_media_context_leaves_a_loaded_or_loading_media_page_alone(
    tmp_path, monkeypatch, page
):
    """The fix's two guards (guards: both pass on dc0cb6b7cc):
    - loaded: a Media page already applied is not fetched again when a Media
      context arrives (the screen's cached page is reused);
    - loading: a context arriving while the rail's first fetch is still in
      flight does not start a second one.
    """
    import threading

    host, app, screen, db, ids, _notices = _real_library(tmp_path, trashed=(1,))
    gate = threading.Event()
    if page == "loaded":
        gate.set()
    fetches = _record_page_fetches(monkeypatch, app, gate)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            browse = screen._library_media_browse_controller
            if page == "loaded":
                await _open_media_list(screen, pilot)  # setup: the page applied
                await _wait_for_condition(
                    pilot, lambda: _media_page_idle(screen), message="never idle"
                )
                assert fetches == [0]
            else:
                screen.query_one("#library-row-browse-media", Button).press()  # setup
                await _wait_for_condition(
                    pilot,
                    lambda: fetches == [0] and browse.loading,
                    message=lambda: f"the rail's fetch never started: {fetches}",
                )
                assert browse.freshness == "uninitialized"
            screen.apply_navigation_context({"mode": "media"})
            await _wait_for_condition(
                pilot,
                lambda: not any(
                    w.group == "library_nav_context" and not w.is_finished
                    for w in screen.workers
                ),
                message="the context never landed",
            )
            gate.set()
            await _wait_for_condition(
                pilot,
                lambda: browse.applied_result is not None and _media_page_idle(screen),
                message=lambda: f"the page never settled: fetches={fetches}",
            )
            assert fetches == [0]
    finally:
        gate.set()
        db.close_connection()


@pytest.mark.parametrize("first_build", ["browse-capped", "read-later-uncapped"])
async def test_only_a_capped_read_later_build_latches_the_cap_notice(
    tmp_path, monkeypatch, first_build
):
    """Re-review minor 3: the session's Read later cap notice is latched only
    by a capped build OF Read later (cap 2). Guards: both pass on
    dc0cb6b7cc, and each bites a plausible mutation of the latch.

    - browse-capped: a capped "Review these" build says its own cap notice;
      the next Read later resume past the cap must still say "Showing N of
      M" (bites: the latch set for any origin).
    - read-later-uncapped: an uncapped Read later build says no cap notice;
      when later saves push its resume past the cap, that resume must say it
      (bites: the latch set outside ``if truncated``).
    """
    from tldw_chatbook.Library import review_set_state

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0, 1))
    titles = dict(zip(ids, TITLES, strict=True))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            monkeypatch.setattr(review_set_state, "REVIEW_SET_CAP", 2)
            if first_build == "browse-capped":
                service = screen._review_set_service()  # setup: Read later waits
                waiting = service.create_review_set(
                    "Read later", "read_later",
                    [(bid, titles[bid]) for bid in db.list_read_it_later_media_ids()],
                )
                db.save_media_to_read_it_later(ids[2])
                screen._create_and_open_review_set(  # a capped Review these build
                    "All media", "browse", [(bid, titles[bid]) for bid in ids[:3]]
                )
                assert [t for t, _ in notices if t.startswith("Review set capped")] == [
                    "Review set capped at the first 2 items."
                ]
                await _wait_for_condition(
                    pilot,
                    lambda: _active_set(screen).origin == "browse",
                    message="the browse set never became active",
                )
            else:
                screen.apply_navigation_context(_home_read_later_context())  # builds
                await _wait_for_condition(
                    pilot,
                    lambda: _review_work_settled(screen) and _active_set(screen) is not None,
                    message="never built",
                )
                waiting = _active_set(screen).set_id
                assert len(_active_set(screen).items) == 2
                assert not [t for t, _ in notices if t.startswith(("Review set capped", "Showing"))]
                for index in (2, 3):
                    db.save_media_to_read_it_later(ids[index])

            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never resumed"
            )
            assert _active_set(screen).set_id == waiting
            assert [(t, k) for t, k in notices if t.startswith("Showing")] == [
                (
                    f"Showing 2 of {db.count_read_it_later_media()} saved items.",
                    {"severity": "information"},
                )
            ]
    finally:
        db.close_connection()


# --- TASK-34000.36 final-review fix round -----------------------------------


def _hold_the_home_door(screen, monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the Read later door at its title lookup, as a slow store would.

    Returns ``(entered, release)``: ``entered`` is set when the door reaches
    the lookup; setting ``release`` lets it go on.
    """
    entered, release = asyncio.Event(), asyncio.Event()
    lookup = screen._order_selected_review_pairs

    async def held(backing_ids):
        entered.set()
        await release.wait()
        return await lookup(backing_ids)

    monkeypatch.setattr(screen, "_order_selected_review_pairs", held)
    return entered, release


def _record_focus_writes(screen, monkeypatch) -> list:
    writes: list = []
    set_focus = screen.set_focus

    def record(widget, *args, **kwargs):
        writes.append(widget)
        return set_focus(widget, *args, **kwargs)

    monkeypatch.setattr(screen, "set_focus", record)
    return writes


@pytest.mark.parametrize("prior_set", [False, True])
async def test_home_door_stands_down_when_the_user_moves_to_notes(
    tmp_path, monkeypatch, prior_set
):
    """Final review I1: the user follows Home's read-it-later link, then, while
    the door still loads, presses the Notes rail row. When the door finishes,
    it stands down: the user stays on Notes, focus is not taken, and nothing
    is built, written or switched behind their back. With a set already there
    (and a new save it would catch up), the set is left exactly as it was.

    The held door runs in the resume group (row presses cancel it) and never
    in the builds' group (it cannot cancel a "Review these" build).

    RED on 7f0583116f: the door pulls Library back to Media's Reader and moves
    focus into it.
    """
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES

    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            if prior_set:  # setup: a first visit builds the set, then a new save
                screen.apply_navigation_context(_home_read_later_context())
                await _wait_for_reader(screen, pilot, ids[3])
                await _wait_for_condition(
                    pilot, lambda: _review_work_settled(screen), message="never built"
                )
                db.save_media_to_read_it_later(ids[0])
            before = _active_set(screen)
            entered, release = _hold_the_home_door(screen, monkeypatch)
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(pilot, entered.is_set, message="the door never loaded")
            assert any(
                w.group == "library_review_set_resume" and not w.is_finished
                for w in screen.workers
            )
            assert not any(
                w.group == "library_review_set" and not w.is_finished for w in screen.workers
            )
            await _press_by_key(screen, pilot, "#library-row-browse-notes")  # the user moves on
            await _wait_for_condition(
                pilot,
                lambda: screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
                and screen.focused is not None,
                message="Notes never opened",
            )
            focused = screen.focused
            writes = _record_focus_writes(screen, monkeypatch)
            release.set()
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="the door never settled"
            )
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            assert screen.focused is focused
            assert writes == []
            assert _active_set(screen) == before  # None, or the set untouched
    finally:
        db.close_connection()


async def test_home_door_keeps_the_item_the_user_opened_meanwhile(tmp_path, monkeypatch):
    """Final review I1: while Home's link loads, the Media list arrives and the
    user opens "Meeting notes" (not saved for later) by key. The door then
    stands down: the Reader keeps the user's item and no set is opened.

    RED on 7f0583116f: the door replaces the user's item with the newest
    saved one.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    picked = f"local:media:{ids[2]}"
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            entered, release = _hold_the_home_door(screen, monkeypatch)
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(pilot, entered.is_set, message="the door never loaded")
            await _wait_for_condition(
                pilot,
                lambda: any(
                    str(getattr(row, "media_id", "")) == picked
                    for row in screen.query(".library-media-row")
                ),
                message="the Media list never arrived",
            )
            row = next(
                r for r in screen.query(".library-media-row")
                if str(getattr(r, "media_id", "")) == picked
            )
            await _press_by_key(screen, pilot, f"#{row.id}")  # the user's own pick
            await _wait_for_reader(screen, pilot, ids[2])
            release.set()
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="the door never settled"
            )
            # selected_id moves synchronously with any open, so a door that
            # opened its item would show here even before its load lands.
            assert screen._media_state.reader_session.selected_id == picked
            assert screen._media_state.reader_session.loaded_id == picked
            assert _active_set(screen) is None
    finally:
        db.close_connection()


async def test_home_door_leaves_an_unsaved_notes_draft_alone(tmp_path, monkeypatch):
    """Final review I1: while Home's link loads, the user goes to Notes, opens
    a note and types. The door then stands down: the note stays open with
    the typed text, and Library stays on Notes.

    RED on 7f0583116f: the door switches Library to Media's Reader, tearing
    the note editor down.
    """
    from textual.widgets import TextArea

    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
    from Tests.UI.test_library_shell import _two_notes

    host, app, screen, db, ids, _notices = _real_library(
        tmp_path, saved=(1, 3), notes=_two_notes()
    )
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            entered, release = _hold_the_home_door(screen, monkeypatch)
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(pilot, entered.is_set, message="the door never loaded")
            await _press_by_key(screen, pilot, "#library-row-browse-notes")
            first = await _wait_for_selector(screen, pilot, ".library-notes-row")
            await _press_by_key(screen, pilot, f"#{first.id}")
            body = await _wait_for_selector(screen, pilot, "#library-note-body")
            body.focus()
            await _wait_for_condition(
                pilot, lambda: screen.focused is body, message="the note body never focused"
            )
            await pilot.press("end", "space", "d", "r", "a", "f", "t")
            await _wait_for_condition(
                pilot, lambda: body.text.endswith(" draft"), message="the draft never typed"
            )
            typed = body.text
            release.set()
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="the door never settled"
            )
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            assert screen.query_one("#library-note-body", TextArea).text == typed
            assert _active_set(screen) is None
    finally:
        db.close_connection()


async def test_emptied_read_later_does_not_reopen_from_the_rail(tmp_path):
    """Final review M3: with every item un-saved, entering Media from the
    rail opens no removed item: the stale Read later set stops being active
    and Media shows its list.

    RED on 7f0583116f: the auto-resume opens the removed cursor item under
    "Reviewing: Read later".
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    reading = LocalMediaReadingService(db)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            for bid in (ids[3], ids[1]):  # Read later emptied
                reading.remove_from_read_it_later(bid)
            assert db.count_read_it_later_media() == 0

            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _auto_resume_settled(screen) and _review_work_settled(screen),
                message="the auto-resume never settled",
            )
            assert _active_set(screen) is None
            assert screen._media_state.view == "list"
    finally:
        db.close_connection()


async def test_a_refused_read_later_open_keeps_the_selection(tmp_path, monkeypatch):
    """Final review M5: Select mode is left only once the open is known to go
    ahead. With review-set storage gone, Home's link says so, and the 2-item
    selection is kept, unannounced.

    RED on 7f0583116f: Select mode is left (and the discard announced) before
    the build refuses.
    """
    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            await _open_media_list(screen, pilot)  # setup
            screen._media_controller._toggle_library_media_select_mode()  # setup: Select
            await _wait_for_condition(
                pilot,
                lambda: len(screen.query(".library-media-row")) >= 2,
                message="the list never showed two rows",
            )
            for row in list(screen.query(".library-media-row"))[:2]:  # setup: 2 selected
                screen._media_state.row_selection.toggle(row.media_id)
            monkeypatch.setattr(screen, "_review_set_service", lambda: None)  # storage gone

            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_condition(
                pilot,
                lambda: _review_work_settled(screen)
                and ("Review-set storage is unavailable.", {"severity": "error"}) in notices,
                message=lambda: f"never refused: notices={notices!r}",
            )
            assert screen._media_state.select_mode is True
            assert screen._media_state.row_selection.count == 2
            assert not [t for t, _ in notices if t.startswith("Selection discarded")]
    finally:
        db.close_connection()


async def test_a_non_read_later_set_costs_no_extra_read_on_media_entry(tmp_path, monkeypatch):
    """Final review M4: entering Media from the rail with another origin's set
    active resumes it without reading the set a second time to learn its
    origin (the landing resolver now says it).

    RED on 7f0583116f: one extra ``get_review_set`` per entry.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=())
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            service = screen._review_set_service()  # setup: a "Review these" set
            service.create_review_set(
                "Handbook", "browse", [(ids[0], TITLES[0]), (ids[1], TITLES[1])]
            )
            reads: list = []
            get_review_set = service.get_review_set

            def counting(*args, **kwargs):
                reads.append(args)
                return get_review_set(*args, **kwargs)

            monkeypatch.setattr(service, "get_review_set", counting)
            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: _auto_resume_settled(screen) and screen._media_state.view == "viewer",
                message="the auto-resume never opened",
            )
            await _wait_for_reader(screen, pilot, ids[0])
            assert reads == []
    finally:
        db.close_connection()


# --- TASK-34000.36 final nits -----------------------------------------------


async def test_the_empty_store_retire_leaves_a_set_activated_meanwhile_active(
    tmp_path, monkeypatch
):
    """Final re-review N1: the M3 retire deactivates only the stale Read
    later set. A "Review these" set that became active inside the retire
    window stays active: its banner shows and "]" walks it.

    RED on cd253164db: the retire deactivates whatever is active.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    reading = LocalMediaReadingService(db)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never settled"
            )
            screen._media_controller._exit_library_media_viewer()  # setup: the list
            await _wait_for_condition(
                pilot, lambda: screen._media_state.view == "list", message="never listed"
            )
            for bid in (ids[3], ids[1]):  # Read later emptied
                reading.remove_from_read_it_later(bid)
            service = screen._review_set_service()
            handbook: dict = {}
            lister = db.list_read_it_later_media_ids

            def racing_lister(*args, **kwargs):
                # A "Review these" build lands inside the retire window.
                if not handbook:
                    handbook["id"] = service.create_review_set(
                        "Handbook", "browse", [(ids[0], TITLES[0]), (ids[2], TITLES[2])]
                    )
                return lister(*args, **kwargs)

            monkeypatch.setattr(db, "list_read_it_later_media_ids", racing_lister)
            await _enter_media_from_the_rail(screen, pilot)
            await _wait_for_condition(
                pilot,
                lambda: bool(handbook)
                and _auto_resume_settled(screen)
                and _review_work_settled(screen),
                message="the auto-resume never settled",
            )
            assert _active_set(screen).set_id == handbook["id"]

            screen._open_library_media_viewer(f"local:media:{ids[0]}")  # as the build opens it
            await _wait_for_reader(screen, pilot, ids[0])
            await _wait_for_condition(
                pilot,
                lambda: "Handbook"
                in _painted(host, screen.query_one("#library-media-review-banner").region),
                message=lambda: f"no Handbook banner: {screen._active_review_set_banner()!r}",
            )
            await _press_by_key_only(screen, pilot, "#library-media-reader-find", "]")
            await _wait_for_reader(screen, pilot, ids[2])
            assert _active_set(screen).items[0].done is True  # walked, not browsed
    finally:
        db.close_connection()


async def _press_by_key_only(screen, pilot, selector: str, key: str) -> None:
    """Focus ``selector`` (a control that types nothing) and press ``key``."""
    widget = await _wait_for_selector(screen, pilot, selector)
    widget.focus()
    await _wait_for_condition(
        pilot, lambda: screen.focused is widget, message=f"{selector} never focused"
    )
    await pilot.press(key)


async def test_a_pre_write_stand_down_builds_nothing_even_if_the_form_cleans_up(
    tmp_path, monkeypatch
):
    """Final re-review N2: once the door stands down at its pre-write check,
    it returns at once -- no build reads. A Media form that was dirty at the
    check and clean again afterwards does not revive it into building a
    second Read later set beside the rolling one. (Review r1 M3: no latch is
    needed for that; the door returns before anything can change.)

    RED on cd253164db: the door reads the build pairs, finds the form clean
    and builds a sibling set.
    """
    host, app, screen, db, ids, _notices = _real_library(tmp_path, saved=(1, 3))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            screen.apply_navigation_context(_home_read_later_context())  # setup: the set
            await _wait_for_reader(screen, pilot, ids[3])
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never built"
            )
            rolling = _active_set(screen)
            db.save_media_to_read_it_later(ids[0])  # a new save: the door looks it up

            dirty = {"form": ""}
            monkeypatch.setattr(screen, "_library_media_editor_dirty", lambda: dirty["form"])
            build_reads: list = []
            pairs = screen._review_read_later_pairs

            async def cleaning_pairs():
                build_reads.append(True)
                dirty["form"] = ""  # the form is clean again
                return await pairs()

            monkeypatch.setattr(screen, "_review_read_later_pairs", cleaning_pairs)
            entered, release = _hold_the_home_door(screen, monkeypatch)
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_condition(pilot, entered.is_set, message="the door never loaded")
            dirty["form"] = "Unsaved media edits"  # dirty at the pre-write check
            release.set()
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="the door never settled"
            )
            assert build_reads == []
            assert [s.set_id for s in _read_later_sets(screen)] == [rolling.set_id]
            assert _active_set(screen) == rolling  # untouched
    finally:
        db.close_connection()


async def test_the_cap_notice_waits_for_an_open(tmp_path, monkeypatch):
    """Final re-review N3: "Showing N of M saved items." is said, and its
    once-a-session latch spent, only when the door actually opens. A door
    that stands down while its catch-up writes says nothing; the next door
    that opens says it once.

    RED on cd253164db: the stood-down door toasts it (to a user who has moved
    on) and spends the latch, so the opening door says nothing.
    """
    import threading

    from tldw_chatbook.Library import review_set_state
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES

    host, app, screen, db, ids, notices = _real_library(tmp_path, saved=(0,))
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _wait_for_library_shell(screen, pilot)
            service = screen._review_set_service()  # setup: as in the cap pin
            set_id = service.create_review_set("Read later", "read_later", [(ids[0], TITLES[0])])
            service.mark_item_done(set_id, ids[0], True)
            for index in (1, 2, 3):
                db.save_media_to_read_it_later(ids[index])
            monkeypatch.setattr(review_set_state, "REVIEW_SET_CAP", 2)

            writing, release = threading.Event(), threading.Event()
            resume = service.resume_rolling_set

            def held_resume(*args, **kwargs):  # runs on the door's worker thread
                writing.set()
                release.wait(30)
                return resume(*args, **kwargs)

            monkeypatch.setattr(service, "resume_rolling_set", held_resume)
            try:
                await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
                await _wait_for_condition(pilot, writing.is_set, message="never wrote")
                await _press_by_key(screen, pilot, "#library-row-browse-notes")  # moves on
                await _wait_for_condition(
                    pilot,
                    lambda: screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES,
                    message="Notes never opened",
                )
            finally:
                release.set()
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="the door never settled"
            )
            assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            assert not [t for t, _ in notices if t.startswith("Showing")]

            monkeypatch.setattr(service, "resume_rolling_set", resume)
            await _apply_while_suspended(host, screen, pilot, _home_read_later_context())
            await _wait_for_reader(screen, pilot, ids[3])  # this door opens
            await _wait_for_condition(
                pilot, lambda: _review_work_settled(screen), message="never opened"
            )
            assert [(t, k) for t, k in notices if t.startswith("Showing")] == [
                ("Showing 2 of 4 saved items.", {"severity": "information"})
            ]
    finally:
        db.close_connection()
