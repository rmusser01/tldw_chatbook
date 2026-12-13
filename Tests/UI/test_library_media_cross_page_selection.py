"""TASK-34000.32 (L-19): a Media selection is a cross-page basket.

With 23 items the review selected three rows and pressed Next: "Selection
cleared.", select mode exited. ADR-067's 2026-12-11 amendment makes the
selection survive paging, sort, type and query changes; the strip reads
"N selected · M on this page"; every bulk action acts on the whole set in
selection order and says first how many targets are off the page.
Production-shaped static Media service (23 rows, page size 20), real keys.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input

from Tests.UI.library_quit_guard_support import _record_toasts
from Tests.UI.test_library_media_side_by_side import _many_media_items
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _seed_conversations,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_media_state import MediaBrowseScope

pytestmark = pytest.mark.bootstrap_profile

SIZE = (160, 45)


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def _host():
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_many_media_items(23))
    return LibraryProductionCSSHarness(app), app, app.media_reading_scope_service


async def _media_list(screen, pilot) -> None:
    screen.query_one("#library-row-browse-media", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-row-19")
    await pilot.pause()


async def _applied(screen, pilot, scope: MediaBrowseScope) -> None:
    browse = screen._library_media_browse_controller
    await _wait_for_condition(
        pilot,
        lambda: browse.applied_scope == scope and not browse.loading,
        message=lambda: f"scope {scope} never applied: {browse.applied_scope}",
    )
    await pilot.pause()


async def _select_first_rows_by_key(screen, pilot, count: int) -> None:
    """``s`` enters select mode (focus lands on a row); Space / Down pick."""
    await pilot.press("s")
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.select_mode
        and screen.focused is not None
        and screen.focused.has_class("library-media-row"),
        message=lambda: f"select mode never focused a row: {screen.focused!r}",
    )
    for index in range(count):
        await pilot.press("space")
        await _wait_for_condition(
            pilot,
            lambda index=index: screen._media_state.row_selection.count == index + 1,
            message="Space never toggled the focused row",
        )
        if index + 1 < count:
            await pilot.press("down")


def _summary(host, screen) -> str:
    return _painted(host, screen.query_one("#library-media-selected-count").region)


async def test_selection_survives_next_and_reports_on_page(monkeypatch):
    """AC#4: three selected, Next: still selecting, "3 selected · 0 on this
    page", the off-page line, no "Selection cleared."; Previous shows the
    three checked again.

    RED on d8e6e3b175: "Selection cleared." and select mode exited.
    """
    host, app, _service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _media_list(screen, pilot)
        await _select_first_rows_by_key(screen, pilot, 3)
        picked = screen._media_state.row_selection.ordered_ids

        screen.query_one("#library-media-next", Button).press()
        await _applied(screen, pilot, MediaBrowseScope(page=2))

        assert "Selection cleared." not in toasts, toasts
        assert screen._media_state.select_mode is True
        assert screen._media_state.row_selection.ordered_ids == picked
        assert "3 selected · 0 on this page" in _summary(host, screen)
        offpage = screen.query_one("#library-media-selection-offpage")
        assert "Actions include 3 not on this page." in _painted(host, offpage.region)

        screen.query_one("#library-media-previous", Button).press()
        await _applied(screen, pilot, MediaBrowseScope(page=1))
        assert "3 selected · 3 on this page" in _summary(host, screen)
        assert not screen.query("#library-media-selection-offpage")
        checked = [
            str(row.media_id)
            for row in screen.query(".library-media-row").results(Button)
            if getattr(row, "_library_media_checked", False)
        ]
        assert sorted(checked) == sorted(picked)


async def test_a_filter_change_keeps_the_basket():
    """AC#4: a filter that matches nothing keeps the selection and says so."""
    host, _app, _service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _media_list(screen, pilot)
        await _select_first_rows_by_key(screen, pilot, 2)
        screen.query_one("#library-media-filter", Input).value = "zzz-no-match"
        browse = screen._library_media_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: browse.applied_scope is not None
            and browse.applied_scope.query == "zzz-no-match"
            and not browse.loading,
            message="the filter never applied",
        )
        await pilot.pause()
        assert screen._media_state.select_mode is True
        assert screen._media_state.row_selection.count == 2
        assert "2 selected · 0 on this page" in _summary(host, screen)


async def test_delete_names_off_page_targets_and_runs_in_selection_order():
    """AC#4 / amendment point 3, and Review Focus 4: the confirm names the
    off-page count; a page turn withdraws an armed confirm but keeps the
    basket; the delete runs over the whole set in selection order."""
    host, _app, service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _media_list(screen, pilot)
        await _select_first_rows_by_key(screen, pilot, 3)
        screen.query_one("#library-media-next", Button).press()
        await _applied(screen, pilot, MediaBrowseScope(page=2))
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.row_selection.count == 4,
            message="the page-2 row never joined the basket",
        )
        # Pre-flight P2: the row toggle patches the summary in place
        # (``_apply_library_row_toggle``), with both counts.
        await _wait_for_condition(
            pilot,
            lambda: "4 selected · 1 on this page" in _summary(host, screen),
            message=lambda: f"the in-place summary read {_summary(host, screen)!r}",
        )
        order = screen._media_state.row_selection.ordered_ids

        screen.query_one("#library-media-delete-selected", Button).press()
        copy = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm-copy")
        await pilot.pause()
        assert "Delete 4 selected items (3 not on this page)?" in _painted(host, copy.region)

        screen.query_one("#library-media-previous", Button).press()
        await _applied(screen, pilot, MediaBrowseScope(page=1))
        assert screen._media_state.confirming_bulk_delete is False
        assert not screen.query("#library-media-bulk-delete-confirm")
        assert screen._media_state.row_selection.ordered_ids == order

        screen.query_one("#library-media-delete-selected", Button).press()
        confirm = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm")
        before = len(service.delete_calls)
        confirm.press()
        await _wait_for_condition(
            pilot,
            lambda: len(service.delete_calls) - before == 4,
            message=lambda: f"deleted {service.delete_calls[before:]!r}",
        )
        deleted = [call["media_id"] for call in service.delete_calls[before:]]
        assert deleted == [int(canonical.rsplit(":", 1)[-1]) for canonical in order]


def test_analyze_and_export_take_the_whole_basket_in_selection_order():
    """Amendment point 3, unit half: the handlers read the basket, not the
    rendered rows (RED on d8e6e3b175: Analyze read only checked rendered
    rows; Export sent sorted ids)."""
    import asyncio

    from tldw_chatbook.Library.row_selection import RowSelection
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    selection = RowSelection("media")
    for canonical in ("local:media:9", "local:media:2", "local:media:30"):
        selection.toggle(canonical)
    started: list = []
    exported: list = []

    async def open_export(scope):
        exported.append(scope)

    fake = SimpleNamespace(
        _media_state=SimpleNamespace(row_selection=selection, bulk_delete_in_flight=False),
        _build_library_media_state=lambda: SimpleNamespace(rows=()),
        _start_library_media_analyze=lambda ids, **kwargs: started.append((ids, kwargs)),
        _open_library_export_canvas=open_export,
    )
    press = SimpleNamespace(stop=lambda: None)
    LibraryMediaController.handle_library_media_analyze_selected(fake, press)
    assert started == [(("local:media:9", "local:media:2", "local:media:30"), {"overwrite": False})]
    asyncio.run(LibraryMediaController.handle_library_media_export_selected(fake, press))
    assert exported[0].ids == ("local:media:9", "local:media:2", "local:media:30")


def test_both_real_builders_say_how_much_of_the_basket_is_on_the_page():
    """Coordinator ruling 1 guard: both production builders always pass
    ``selected_on_page``. Without it the state reads "all here" (its
    ``None`` default), and the confirm silently loses "(N not on this
    page)"; the Pilots above catch that at a real page turn, this catches
    it per builder."""
    from Tests.UI.library_media_rows import summary_row
    from tldw_chatbook.Library.library_media_state import (
        build_library_media_browse_state,
        build_library_media_state,
        build_media_browse_result,
    )

    scope = MediaBrowseScope()
    items = [summary_row(id=index, media_type="article") for index in (1, 2, 3)]
    result = build_media_browse_result(
        scope, {"items": items, "total": 3, "limit": scope.page_size, "offset": 0}
    )
    basket = frozenset({"local:media:2", "local:media:40", "local:media:41"})
    page = build_library_media_browse_state(
        result, type_options=("All",), select_mode=True, selected_ids=basket
    )
    assert (page.selected_count, page.selected_on_page, page.selected_here) == (3, 1, 1)
    # Before the first page lands the controller uses the record builder.
    unloaded = build_library_media_state((), select_mode=True, selected_ids=basket)
    assert (unloaded.selected_count, unloaded.selected_on_page) == (3, 0)


def test_every_product_canvas_state_says_how_much_is_on_the_page():
    """Task 6 review, minor 1: the test above pins today's two builders. A
    future ``LibraryMediaCanvasState(...)`` that leaves ``selected_on_page``
    out would read "all here" and drop "(K not on this page)" silently, so
    every constructor call under ``tldw_chatbook/`` passes it by name."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    calls, missing = 0, []
    for path in sorted((root / "tldw_chatbook").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "LibraryMediaCanvasState" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            func = getattr(node, "func", None)
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            if not isinstance(node, ast.Call) or name != "LibraryMediaCanvasState":
                continue
            calls += 1
            if "selected_on_page" not in {keyword.arg for keyword in node.keywords}:
                missing.append(f"{path.relative_to(root)}:{node.lineno}")
    assert calls >= 2, f"the census found only {calls} constructor call(s)"
    assert not missing, f"LibraryMediaCanvasState(...) without selected_on_page: {missing}"


def test_the_delete_warning_says_refused_items_left_the_selection():
    """Task 6 review, minor 2: the bulk Delete warning uses Review's and
    Export's clause for items that left the selection, and none when a
    missing service refused nothing."""
    from tldw_chatbook.Library.library_media_state import library_media_delete_failed_notice

    assert library_media_delete_failed_notice(1, 1, left=1) == (
        "Could not delete 1 of 1 selected media item; it left the selection."
    )
    assert library_media_delete_failed_notice(2, 5, left=2) == (
        "Could not delete 2 of 5 selected media items; they left the selection."
    )
    assert library_media_delete_failed_notice(3, 3, left=0) == (
        "Could not delete 3 of 3 selected media items."
    )


async def test_a_refused_delete_leaves_the_basket_and_the_rest_are_trashed(monkeypatch):
    """Pre-flight P6 / amendment point 4: an id the service refuses during a
    bulk delete is reported and dropped from the set; the others are
    trashed and dropped too. (RED on d8e6e3b175: the refused id stayed
    selected "for a retry", the task-3020 contract the amendment retires.)"""
    host, app, service = _host()
    toasts = _record_toasts(monkeypatch, app)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _media_list(screen, pilot)
        await _select_first_rows_by_key(screen, pilot, 3)
        refused, *rest = screen._media_state.row_selection.ordered_ids
        refused_backing = int(refused.rsplit(":", 1)[-1])
        real_delete = service.delete_media_item

        async def refusing(*, media_id, **kwargs):
            if int(media_id) == refused_backing:
                raise ValueError("refused")
            return await real_delete(media_id=media_id, **kwargs)

        monkeypatch.setattr(service, "delete_media_item", refusing)
        screen.query_one("#library-media-delete-selected", Button).press()
        confirm = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm")
        before = len(service.delete_calls)
        confirm.press()
        await _wait_for_condition(
            pilot,
            lambda: not screen._media_state.bulk_delete_in_flight
            and len(service.delete_calls) - before >= len(rest),
            message=lambda: f"the delete never finished: {service.delete_calls!r}",
        )
        # Exactly the others were trashed, in selection order; the refused
        # id never reached the service's delete.
        deleted = [call["media_id"] for call in service.delete_calls[before:]]
        assert deleted == [int(canonical.rsplit(":", 1)[-1]) for canonical in rest]
        # Reported, and the report says it left the selection.
        assert "Could not delete 1 of 3 selected media items; it left the selection." in toasts
        assert screen._media_state.row_selection.count == 0
        assert screen._media_state.select_mode is True  # a partial failure keeps select mode


async def test_moving_one_selected_item_to_trash_takes_it_out_of_the_basket():
    """Pre-flight P6: the Reader's single "Move to trash" on an item that is
    also selected removes it from the selection, so a later bulk Delete
    cannot re-trash it and count it as a success.

    RED against Task 6's basket without the single-delete change (Step 3): the trashed id stayed selected.
    """
    host, _app, service = _host()
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _media_list(screen, pilot)
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id is not None
            and screen._media_state.reader_session.pending_request is None
            and screen._media_state.detail is not None,
            message="row 0 never opened in the Reader",
        )
        opened = screen._media_state.reader_session.loaded_id
        await _select_first_rows_by_key(screen, pilot, 2)
        assert opened in screen._media_state.row_selection.ids
        screen.query_one("#library-media-reader-more", Button).press()
        trash = await _wait_for_selector(screen, pilot, "#library-media-delete")
        trash.press()
        confirm = await _wait_for_selector(screen, pilot, "#library-media-delete-confirm")
        before = len(service.delete_calls)
        confirm.press()
        await _wait_for_condition(
            pilot,
            lambda: len(service.delete_calls) > before
            and not screen._media_state.bulk_delete_in_flight,
            message="the single delete never finished",
        )
        assert opened not in screen._media_state.row_selection.ids
        assert screen._media_state.row_selection.count == 1


def test_the_retired_selection_notice_is_gone_from_media_state():
    """ADR-067 amendment 2026-12-11 retired "Selection cleared." -- the
    notice's only writer. A field nothing writes or reads is removed, not
    left to drift. (RED on d8e6e3b175: the field exists.)"""
    import dataclasses

    from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState

    assert "selection_notice" not in {f.name for f in dataclasses.fields(LibraryMediaState)}
