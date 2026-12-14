"""TASK-34000.32 (L-19): a Media selection is a cross-page basket.

With 23 items the review selected three rows and pressed Next: "Selection
cleared.", select mode exited. ADR-067's 2026-12-11 amendment makes the
selection survive paging, sort, type and query changes; the strip reads
"N selected · M on this page"; every bulk action acts on the whole set in
selection order and says first how many targets are off the page.
Production-shaped static Media service (23 rows, page size 20), real keys.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input

from Tests.UI.library_quit_guard_support import _record_toasts
from Tests.UI.test_library_media_bulk_delete_real_db import _seed
from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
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
from tldw_chatbook.Media import LocalMediaReadingService, MediaReadingScopeService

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

    dropped: list = []

    async def resolve_all(ids):
        return tuple(ids), ()

    async def drop(ids, **kwargs):
        dropped.append((ids, kwargs))

    fake = SimpleNamespace(
        _media_state=SimpleNamespace(row_selection=selection, bulk_delete_in_flight=False),
        _build_library_media_state=lambda: SimpleNamespace(rows=()),
        _start_library_media_analyze=lambda ids, **kwargs: started.append((ids, kwargs)),
        _open_library_export_canvas=open_export,
        _resolve_library_media_basket=resolve_all,
        _drop_unresolved_library_media_selection=drop,
    )
    press = SimpleNamespace(stop=lambda: None)
    LibraryMediaController.handle_library_media_analyze_selected(fake, press)
    # TASK-34000.32 (amendment point 4): the bulk gesture's run resolves the
    # basket before its first item; Skip/Overwrite/Retry and Import runs do not.
    assert started == [
        (
            ("local:media:9", "local:media:2", "local:media:30"),
            {"overwrite": False, "resolve_basket": True},
        )
    ]
    asyncio.run(LibraryMediaController.handle_library_media_export_selected(fake, press))
    assert exported[0].ids == ("local:media:9", "local:media:2", "local:media:30")
    assert dropped == [((), {"action": "Export"})]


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

    # Fix round 2 (ADR-067 amendment point 4, "reported per item"): what
    # left is named, in the shared names shape.
    assert library_media_delete_failed_notice(1, 1, left=1, titles=["Q3 budget"]) == (
        'Could not delete 1 of 1 selected media item ("Q3 budget"); it left the '
        "selection."
    )
    assert library_media_delete_failed_notice(
        5, 5, left=5, titles=["A", "B", "C"]
    ) == (
        'Could not delete 5 of 5 selected media items ("A", "B", "C" and 2 more); '
        "they left the selection."
    )
    assert library_media_delete_failed_notice(3, 3, left=0, titles=()) == (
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
        refused_title = next(
            str(item["title"])
            for item in screen._library_media_browse_controller.retained_items
            if str(item["id"]) == refused
        )
        assert (
            f'Could not delete 1 of 3 selected media items ("{refused_title}"); '
            "it left the selection."
        ) in toasts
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


# --- TASK-34000.32 (L-19, amendment point 4): Review and Export -------------


def _real_host(tmp_path, *, items: int):
    """``_real_media_host``'s shape (``test_library_media_bulk_delete_real_db``)
    on the production stylesheet: a REAL file-backed ``MediaDatabase`` behind
    the real local service (its ``search_media`` honours ``id_allowlist`` and
    excludes trash), toasts recorded."""
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-32")
    _seed(db, items)
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=[])
    app.media_reading_scope_service = MediaReadingScopeService(
        LocalMediaReadingService(db), None
    )
    notified: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notified.append((str(message), kwargs))
    screen = LibraryScreen(app)
    return LibraryProductionCSSHarness(app, screen=screen), screen, db, notified


async def _browse_real(screen, pilot) -> None:
    await _wait_for_library_shell(screen, pilot)
    screen.query_one("#library-row-browse-media", Button).press()
    browse = screen._library_media_browse_controller
    await _wait_for_condition(
        pilot, lambda: browse.applied_result is not None, message="no Media page"
    )
    await _wait_for_selector(screen, pilot, "#library-media-row-0")
    await pilot.pause()


async def _select_real_rows(screen, pilot, count: int) -> tuple[str, ...]:
    screen.query_one("#library-media-select-toggle", Button).press()
    await _wait_for_selector(screen, pilot, "#library-media-select-all")
    for index in range(count):
        screen.query_one(f"#library-media-row-{index}", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.row_selection.count == count,
        message="the basket never filled",
    )
    return screen._media_state.row_selection.ordered_ids


def _backing(canonical: str) -> int:
    return int(canonical.rsplit(":", 1)[-1])


async def test_export_reports_and_drops_an_item_trashed_elsewhere(tmp_path):
    """Amendment point 4 (ruling P9): an item trashed outside this screen is
    named in a notice, leaves the selection, and is not exported; the rest
    export in selection order.

    RED on ffc5ada61a: Export opened over all three ids and said nothing.
    """
    host, screen, db, notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            gone, *kept = await _select_real_rows(screen, pilot, 3)
            db.mark_as_trash(_backing(gone))  # trashed elsewhere: the screen was not told

            screen.query_one("#library-media-export-selected", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: any("Export skipped 1 selected item" in m for m, _k in notified),
                message=lambda: f"no Export notice: {notified!r}",
            )
            assert gone not in screen._media_state.row_selection.ids
            await _wait_for_condition(
                pilot,
                lambda: bool(screen.query("#library-export-name")),
                message="Export never opened",
            )
            assert screen._export_state.scope.ids == tuple(kept)
    finally:
        db.close_connection()


async def test_review_reports_and_drops_an_item_trashed_elsewhere(tmp_path, monkeypatch):
    """Amendment point 4 (ruling P9): Review names the missing item, drops it
    from the selection, and builds its set over the rest only.

    RED on ffc5ada61a: the set was silently one item short.
    """
    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_search = service.search_media
    allowlists: list[list[int]] = []

    async def recording_search(**kwargs):
        if kwargs.get("id_allowlist") is not None:
            allowlists.append(list(kwargs["id_allowlist"]))
        return await real_search(**kwargs)

    # The service instance's read is recorded, not replaced: the code under
    # test (the controller's resolve, the screen's set build) runs as is.
    monkeypatch.setattr(service, "search_media", recording_search)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            gone, *kept = await _select_real_rows(screen, pilot, 3)
            db.mark_as_trash(_backing(gone))

            screen.query_one("#library-media-review-selected", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: any("Review skipped 1 selected item" in m for m, _k in notified),
                message=lambda: f"no Review notice: {notified!r}",
            )
            assert gone not in screen._media_state.row_selection.ids
            survivors = [_backing(c) for c in kept]
            await _wait_for_condition(
                pilot,
                lambda: survivors in allowlists,
                message=lambda: f"the set was never built over the survivors: {allowlists!r}",
            )
    finally:
        db.close_connection()


def test_the_unresolved_notice_names_the_action_and_agrees_in_number():
    """ADR-067 amendment point 4 ("reported per item", owner-approved; fix
    round 2): every bulk action's report names what left, in one shape --
    at most three titles, each clipped, then "and N more". RED on
    521302b4dd: the notice counted items and named none."""
    from tldw_chatbook.Library.library_media_state import library_media_unresolved_notice

    assert library_media_unresolved_notice("Review", 1, ["Q3 budget"]) == (
        'Review skipped 1 selected item that is no longer in the Library '
        '("Q3 budget"); it left the selection.'
    )
    assert library_media_unresolved_notice("Export", 3, ["A", "B", "C"]) == (
        'Export skipped 3 selected items that are no longer in the Library '
        '("A", "B" and "C"); they left the selection.'
    )
    assert library_media_unresolved_notice("Delete", 5, ["A", "B", "C"]) == (
        'Delete skipped 5 selected items that are no longer in the Library '
        '("A", "B", "C" and 2 more); they left the selection.'
    )
    long_title = "An unusually long working title\nthat wraps onto a second line"
    assert library_media_unresolved_notice("Analyze", 2, [long_title, "  "]) == (
        'Analyze skipped 2 selected items that are no longer in the Library '
        '("An unusually long working…" and "Untitled media"); they left the '
        'selection.'
    )
    # A title with no space to break at is cut at the limit.
    assert library_media_unresolved_notice("Review", 1, ["x" * 40]) == (
        'Review skipped 1 selected item that is no longer in the Library '
        f'("{"x" * 29}…"); it left the selection.'
    )


def test_a_basket_read_that_fails_acts_on_nothing_and_drops_nothing(monkeypatch):
    """Amendment point 4's limit: an unreadable Library is not a refusal.
    Analyze, Review, Export, Delete's arm and Delete's confirm each say the
    read failed, keep the whole basket and act on nothing; the arm raises no
    question, and the confirm withdraws its own and releases the write
    interlock it claimed. Analyze leaves select mode only once its read has
    succeeded (fix round 1, review I-1: it used to clear the basket first).

    RED on 5e8d022ccc: Analyze's failed read had already emptied the basket
    and left select mode.
    """
    import asyncio
    import types

    from tldw_chatbook.Library.row_selection import RowSelection
    from tldw_chatbook.UI.Library_Modules import library_media_controller as controller_module
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    monkeypatch.setattr(
        controller_module,
        "resolve_ingest_analysis_provider",
        lambda _config: SimpleNamespace(ready=True),
    )
    monkeypatch.setattr(controller_module, "analysis_unavailable_reason", lambda _r: "")
    basket = ("local:media:4", "local:media:1")
    selection = RowSelection("media")
    for canonical in basket:
        selection.toggle(canonical)
    notified: list = []
    released: list = []
    workers: list = []

    async def unreadable(ids):
        raise OSError("database is locked")

    async def never(*_args, **_kwargs):
        raise AssertionError("acted on a basket nobody could read")

    state = SimpleNamespace(
        row_selection=selection,
        bulk_delete_in_flight=False,
        confirming_bulk_delete=False,
        select_mode=True,
        analyze_running=False,
        analyze_total=0,
        analyze_done=0,
        analyze_failed_ids=(),
        analyze_choice=None,
        analyze_reason_cache=None,
        analyze_origin=None,
    )
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            app_config={},
            notify=lambda message, **kwargs: notified.append((message, kwargs)),
        ),
        _media_state=state,
        _resolve_library_media_basket=unreadable,
        _open_library_export_canvas=never,
        _delete_library_media_selection=never,
        _review_selected_worker=never,
        _complete_library_media_mutation=lambda **kwargs: released.append(kwargs),
        _register_footer_shortcuts=lambda: None,
        run_worker=lambda work, **_kwargs: workers.append(work),
        refresh=lambda **_kwargs: None,
    )
    for seam in (
        "_notify_library_media_delete_warning",
        "_drop_unresolved_library_media_selection",
        "_start_library_media_analyze",
        "_analyze_library_media_selection",
        "_clear_library_media_analyze_receipt",
        "_exit_library_media_select_mode",
    ):
        setattr(fake, seam, types.MethodType(getattr(LibraryMediaController, seam), fake))

    press = SimpleNamespace(stop=lambda: None)
    LibraryMediaController.handle_library_media_analyze_selected(fake, press)
    [analyze] = workers
    asyncio.run(analyze)
    assert (selection.ordered_ids, state.select_mode, state.analyze_running) == (
        basket,
        True,
        False,
    )
    asyncio.run(LibraryMediaController._review_library_media_basket(fake, basket))
    asyncio.run(LibraryMediaController.handle_library_media_export_selected(fake, press))
    asyncio.run(LibraryMediaController._arm_library_media_bulk_delete(fake, basket))
    assert state.confirming_bulk_delete is False
    state.confirming_bulk_delete = True  # armed before the read began failing
    state.bulk_delete_in_flight = True  # the confirm's claim
    asyncio.run(LibraryMediaController._delete_library_media_basket(fake, basket))

    unchecked = "Couldn't check the selected items; "
    assert notified == [
        (unchecked + "nothing was analyzed.", {"severity": "warning"}),
        (unchecked + "no review set was built.", {"severity": "warning"}),
        (unchecked + "nothing was exported.", {"severity": "warning"}),
        # Delete's warnings are literal since fix round 2 (they can name titles).
        (unchecked + "nothing was deleted.", {"severity": "warning", "markup": False}),
        (unchecked + "nothing was deleted.", {"severity": "warning", "markup": False}),
    ]
    assert selection.ordered_ids == basket
    assert state.select_mode is True
    assert state.confirming_bulk_delete is False
    assert released == [{}]


def test_the_basket_read_chunks_by_200_and_keeps_selection_order():
    """Guard (review minor 4): a 450-item basket is read in chunks of 200,
    200 and 50, each in selection order; the read's own row order never
    reorders the result, and an id a later chunk leaves out is unresolved."""
    import asyncio

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    basket = tuple(f"local:media:{n}" for n in range(450, 0, -1))
    missing = 100  # in the second chunk (basket positions 200-399 hold 250..51)
    reads: list[tuple[list[int], int]] = []

    async def search(**kwargs):
        chunk = list(kwargs["id_allowlist"])
        reads.append((chunk, kwargs["limit"]))
        rows = [{"backing_media_id": b} for b in reversed(chunk) if b != missing]
        return {"items": rows}

    async def passthrough(call, *args, isolate_in_worker=False, **kwargs):
        return await call(*args, **kwargs)

    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(search_media=search)
        ),
        _run_library_service_call=passthrough,
    )
    resolved, unresolved = asyncio.run(
        LibraryMediaController._resolve_library_media_basket(fake, basket)
    )
    assert [(len(chunk), limit) for chunk, limit in reads] == [(200, 200), (200, 200), (50, 50)]
    assert [b for chunk, _ in reads for b in chunk] == list(range(450, 0, -1))
    assert unresolved == ("local:media:100",)
    assert resolved == tuple(c for c in basket if c != "local:media:100")


def test_a_basket_read_without_an_item_list_is_a_failed_read():
    """Review minor 3: a payload that is not an item list must not read as
    "every selected item is gone" (that would drop the whole basket). It
    raises, so every caller takes its drops-nothing path.

    RED on 5e8d022ccc: each shape returned the whole basket as unresolved.
    """
    import asyncio

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    async def passthrough(call, *args, isolate_in_worker=False, **kwargs):
        return await call(*args, **kwargs)

    for payload in (None, {}, {"items": None}, {"items": "rows"}):

        async def search(payload=payload, **_kwargs):
            return payload

        fake = SimpleNamespace(
            app_instance=SimpleNamespace(
                media_reading_scope_service=SimpleNamespace(search_media=search)
            ),
            _run_library_service_call=passthrough,
        )
        with pytest.raises(RuntimeError, match="no item list"):
            asyncio.run(
                LibraryMediaController._resolve_library_media_basket(fake, ("local:media:4",))
            )


def test_a_delete_press_retired_while_its_read_runs_arms_nothing():
    """The arm's reads take a moment. A Done in that moment, or another write
    claiming the interlock, retires the press as the handler's own guards
    would have: no question is raised. That holds through the drop's own
    title read too (re-review N-2: an Undo claiming the interlock then used
    to arm the question anyway).

    RED on c2b6c46c68 (the third case): the question armed while an Undo
    held the interlock.
    """
    import asyncio

    from tldw_chatbook.Library.row_selection import RowSelection
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    selection = RowSelection("media")
    for canonical in ("local:media:4", "local:media:1"):
        selection.toggle(canonical)
    state = SimpleNamespace(
        row_selection=selection,
        bulk_delete_in_flight=False,
        confirming_bulk_delete=False,
        select_mode=True,
    )
    dropped: list = []
    no_change = lambda: None  # noqa: E731

    def resolving_after(change):
        async def resolve(ids):
            change()
            return ids[:1], ids[1:]

        return resolve

    def dropping_after(change):
        async def drop(ids, **_kwargs):
            dropped.append(ids)
            change()  # during the drop's title read

        return drop

    fake = SimpleNamespace(
        _media_state=state,
        _register_footer_shortcuts=lambda: None,
        refresh=lambda **_kwargs: None,
    )
    for in_read, in_drop in (
        (lambda: setattr(state, "select_mode", False), no_change),  # Done
        (lambda: setattr(state, "bulk_delete_in_flight", True), no_change),  # an Undo
        (no_change, lambda: setattr(state, "bulk_delete_in_flight", True)),  # N-2
    ):
        state.select_mode, state.bulk_delete_in_flight = True, False
        fake._resolve_library_media_basket = resolving_after(in_read)
        fake._drop_unresolved_library_media_selection = dropping_after(in_drop)
        asyncio.run(LibraryMediaController._arm_library_media_bulk_delete(fake, selection.ordered_ids))
        assert state.confirming_bulk_delete is False
    # Only the third press got as far as reporting what was gone.
    assert dropped == [("local:media:1",)]


@pytest.mark.parametrize("during_read", ["done", "done_then_a_new_pick", "deselect"])
def test_analyze_honours_a_selection_changed_during_its_read(monkeypatch, during_read):
    """Re-review N-1: the select toolbar stays live for Analyze's basket
    read. A Done retires the press (nothing is analyzed), a new session
    started meanwhile is kept, and a deselect is honoured -- the run takes
    only ids still selected, in selection order.

    RED on c2b6c46c68: the run analyzed the press snapshot in every case.
    """
    import asyncio

    from Tests.UI.test_library_multiselect_media import _analyze_fake, _press
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    fake = _analyze_fake(monkeypatch)  # "3", "1", "2" selected, in that order
    state = fake._media_state

    async def resolve_while_the_user_acts(ids):
        if during_read in ("done", "done_then_a_new_pick"):
            fake._toggle_library_media_select_mode()  # Done
        if during_read == "done_then_a_new_pick":
            fake._toggle_library_media_select_mode()  # Select again
            state.row_selection.toggle("9")
        if during_read == "deselect":
            state.row_selection.toggle("1")
        return tuple(ids), ()

    fake._resolve_library_media_basket = resolve_while_the_user_acts
    _press(fake, LibraryMediaController.handle_library_media_analyze_selected)
    [(run, _kwargs)] = fake._worker_calls
    asyncio.run(run)

    assert state.analyze_running is False
    if during_read == "done":
        assert (fake._generated, state.select_mode) == ([], False)
    elif during_read == "done_then_a_new_pick":
        assert fake._generated == []
        assert (state.select_mode, state.row_selection.ordered_ids) == (True, ("9",))
    else:
        assert fake._generated == ["3", "2"]
        assert state.select_mode is False  # the run consumed what it analyzes


def test_report_titles_come_from_the_page_then_a_read_through_trash():
    """Fix round 2: a report's names come from the page's rows first, then
    one allowlist read that also sees Trash and soft-deleted rows. An item
    no read returns reads "Media item N", and a failed read costs only the
    names. Only the first three are looked up.

    RED on 521302b4dd: there is no title lookup.
    """
    import asyncio

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    reads: list = []

    async def search(**kwargs):
        reads.append(kwargs)
        return {"items": [{"backing_media_id": 8, "title": "In Trash"}]}

    async def failing(**kwargs):
        raise OSError("database is locked")

    async def passthrough(call, *args, isolate_in_worker=False, **kwargs):
        return await call(*args, **kwargs)

    basket = ("local:media:7", "local:media:8", "local:media:9", "local:media:10")
    for read, expected in (
        (search, ("On this page", "In Trash", "Media item 9")),
        (failing, ("On this page", "Media item 8", "Media item 9")),
    ):
        fake = SimpleNamespace(
            app_instance=SimpleNamespace(
                media_reading_scope_service=SimpleNamespace(search_media=read)
            ),
            _run_library_service_call=passthrough,
            _library_media_browse_controller=SimpleNamespace(
                retained_items=({"id": "local:media:7", "title": "On this page"},)
            ),
        )
        titles = asyncio.run(LibraryMediaController._library_media_item_titles(fake, basket))
        assert titles == expected
    [only] = reads
    assert (only["id_allowlist"], only["include_trash"], only["include_deleted"]) == (
        [8, 9],
        True,
        True,
    )


# --- TASK-34000.32 (L-19, AC#5): Keywords… on the whole basket -------------


def _keywords_of(db, canonical: str) -> list[str]:
    """Read back over a NEW connection to the same file (the oracle), sorted."""
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    fresh = MediaDatabase(db_path=db.db_path_str, client_id="task-34000-32-oracle")
    try:
        return sorted(
            LocalMediaReadingService(fresh)._local_keywords_for_media(_backing(canonical))
        )
    finally:
        fresh.close_connection()


def _whole(host, container) -> bool:
    """Every Button in ``container`` paints its own live label inside its own
    box, bounded on both sides (the 80x24 census's ``painted_whole`` rule; a
    focused choice's focus bar may sit beside it, a cut never)."""
    from Tests.UI.test_library_label_census_80x24 import painted_whole

    buttons = list(container.query(Button))
    return bool(buttons) and all(
        painted_whole(_painted(host, button.region), " ".join(str(button.label).split()))
        for button in buttons
    )


async def _painted_whole(host, screen, pilot, selector: str) -> None:
    """``_whole`` for ``selector``, once the frame after a patch lands."""
    await _wait_for_condition(
        pilot,
        lambda: _whole(host, screen.query_one(selector)),
        message=lambda: f"{selector} not painted whole: "
        f"{_painted(host, screen.query_one(selector).region)!r}",
    )


async def _focus_by_tab(screen, pilot, widget_id: str) -> None:
    await pilot.press("tab")
    await _wait_for_condition(
        pilot,
        lambda: getattr(screen.focused, "id", None) == widget_id,
        message=lambda: f"Tab never reached #{widget_id}: {screen.focused!r}",
    )


async def _apply_keyword(
    host, screen, pilot, keyword: str, *, remove: bool, title: str = ""
) -> None:
    """Keywords… (a terminal-shaped click) ▸ a choice (Tab, Enter) ▸ type ▸
    Enter. Both choices must be painted whole first (the strip is a clipping
    row); the dialog paints ``title`` when one is given."""
    from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
        LibraryNoteKeywordDialog,
    )

    button = await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
    assert not button.disabled, "Keywords… is still disabled with items selected"
    await _terminal_click(host, pilot, button)
    await _wait_for_condition(
        pilot,
        lambda: getattr(screen.focused, "id", None) == "library-media-keyword-add",
        message=lambda: f"the choice strip never took focus: {screen.focused!r}",
    )
    await _painted_whole(host, screen, pilot, "#library-media-keyword-choices")
    if remove:
        await _focus_by_tab(screen, pilot, "library-media-keyword-remove")
    await pilot.press("enter")
    await _wait_for_condition(
        pilot,
        lambda: isinstance(screen.app.screen, LibraryNoteKeywordDialog)
        and getattr(screen.app.focused, "id", None) == "library-note-folder-name",
        message=lambda: f"the keyword dialog never focused its field: {screen.app.focused!r}",
    )
    if title:
        heading = screen.app.screen.query_one("#library-note-folder-dialog-title")
        assert _painted(host, heading.region).strip() == title
    for char in keyword:
        await pilot.press(char)
    field = screen.app.screen.query_one("#library-note-folder-name", Input)
    assert field.value == keyword, field.value
    await pilot.press("enter")


def _receipt(text: str, *, refused: bool = False) -> tuple[str, dict]:
    return (text, {"severity": "warning" if refused else "information", "markup": False})


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_keywords_adds_and_removes_one_keyword_on_every_selected_item(
    tmp_path, size
):
    """AC#5: two selected, Keywords… ▸ Add keyword… ▸ "x" writes "x" to both
    (real MediaDatabase, read back over a new connection), Remove keyword… ▸
    "bulk" removes it from both, each receipt names the keyword and count, the
    third item is untouched, and Keywords… and both choices are painted whole
    inside the Items pane. Pre-flight P7: the chooser closes when a Media
    write is claimed and when select mode ends.

    RED on 5f143df75a: ``#library-media-keywords-selected`` does not exist.
    """
    from Tests.UI.test_library_media_bulk_delete_real_db import screen_media_ids

    host, screen, db, notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=size) as pilot:
            await _browse_real(screen, pilot)
            ids = screen_media_ids(screen)
            picked = await _select_real_rows(screen, pilot, 2)
            untouched = next(i for i in ids if i not in picked)

            # Pre-flight P1: the row presses flip the select strip IN PLACE
            # (``_apply_library_row_toggle``, no recompose); Keywords… must
            # flip with Delete, Review and Analyze.
            button = screen.query_one("#library-media-keywords-selected", Button)
            assert not button.disabled, "Keywords… stayed disabled after the in-place toggle"
            canvas = screen.query_one("#library-media-canvas")
            assert canvas.region.contains_region(button.region), (button.region, canvas.region)
            await _painted_whole(host, screen, pilot, "#library-media-select-analyze")

            await _apply_keyword(
                host, screen, pilot, "x", remove=False, title="Add a keyword to 2 items"
            )
            added = _receipt('Added "x" to 2 items.')
            await _wait_for_condition(
                pilot,
                lambda: added in notified and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no Add receipt: {notified!r}",
            )
            # The completion refresh recomposes the canvas: focus lands back
            # on Keywords…, not on the pane grip (where Space collapses it).
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "library-media-keywords-selected"
                and not screen._library_media_browse_controller.loading,
                message=lambda: f"focus after the write: {screen.focused!r}",
            )
            assert [_keywords_of(db, c) for c in picked] == [["bulk", "x"]] * 2
            assert _keywords_of(db, untouched) == ["bulk"]

            await _apply_keyword(
                host,
                screen,
                pilot,
                "bulk",
                remove=True,
                title="Remove a keyword from 2 items",
            )
            removed = _receipt('Removed "bulk" from 2 items.')
            await _wait_for_condition(
                pilot,
                lambda: removed in notified and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no Remove receipt: {notified!r}",
            )
            assert [_keywords_of(db, c) for c in picked] == [["x"]] * 2
            assert _keywords_of(db, untouched) == ["bulk"]
            assert screen._media_state.select_mode is True
            assert screen._media_state.row_selection.ordered_ids == picked

            # Pre-flight P7, a write: one claimed while the chooser is open
            # closes it.
            opener = await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
            await _terminal_click(host, pilot, opener)
            await _wait_for_selector(screen, pilot, "#library-media-keyword-choices")
            controller = screen._media_controller

            async def no_write() -> None:
                controller._complete_library_media_mutation()

            controller._claim_library_media_mutation(no_write())
            assert screen._media_state.keyword_choices_visible is False
            await _wait_for_condition(
                pilot,
                lambda: not screen._media_state.bulk_delete_in_flight
                and not screen.query("#library-media-keyword-choices"),
                message="the chooser outlived a Media write",
            )

            # ...and select mode ending with it open.
            opener = await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
            await _terminal_click(host, pilot, opener)
            await _wait_for_selector(screen, pilot, "#library-media-keyword-choices")
            await pilot.press("s")  # Done, with the chooser open
            await _wait_for_condition(
                pilot, lambda: not screen._media_state.select_mode, message="select mode never ended"
            )
            assert screen._media_state.keyword_choices_visible is False
            await pilot.press("s")
            await _wait_for_selector(screen, pilot, "#library-media-select-all")
            assert not screen.query("#library-media-keyword-choices")
    finally:
        db.close_connection()


@pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
async def test_the_keyword_chooser_closes_by_escape_a_second_press_or_delete(
    tmp_path, size
):
    """The Library chooser grammar (review I-1): while the chooser is open the
    footer says "esc cancel", and Escape closes it and returns focus to
    Keywords…, with the basket and select mode kept. A second press of
    Keywords… (reached by Shift+Tab) closes it the same way. Arming Delete
    closes it for good, so Cancel does not bring it back (review minor 7).

    RED on f491d07cc4: Escape moved focus to the rail search box and left the
    chooser open; the footer read "esc focus rail".
    """
    host, screen, db, _notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=size) as pilot:
            await _browse_real(screen, pilot)
            picked = await _select_real_rows(screen, pilot, 2)

            def focused_id():
                return getattr(screen.focused, "id", None)

            async def chooser_closed_on_keywords(how: str) -> None:
                await _wait_for_condition(
                    pilot,
                    lambda: not screen.query("#library-media-keyword-choices")
                    and focused_id() == "library-media-keywords-selected",
                    message=lambda: f"{how}: chooser "
                    f"{bool(screen.query('#library-media-keyword-choices'))}, "
                    f"focus {screen.focused!r}",
                )
                assert screen._media_state.keyword_choices_visible is False
                assert screen._media_state.select_mode is True
                assert screen._media_state.row_selection.ordered_ids == picked

            opener = await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
            await _terminal_click(host, pilot, opener)
            await _wait_for_condition(
                pilot,
                lambda: focused_id() == "library-media-keyword-add",
                message=lambda: f"the chooser never took focus: {screen.focused!r}",
            )
            footer = screen._library_footer_shortcuts_for_current_state()
            assert ("enter", "choose keyword") in footer and ("esc", "cancel") in footer, footer

            await pilot.press("escape")
            await chooser_closed_on_keywords("Escape")
            footer = screen._library_footer_shortcuts_for_current_state()
            assert ("esc", "cancel") not in footer, footer

            # A second press closes it too, by key.
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: focused_id() == "library-media-keyword-add",
                message=lambda: f"Enter never reopened it: {screen.focused!r}",
            )
            await pilot.press("shift+tab")
            await _wait_for_condition(
                pilot,
                lambda: focused_id() == "library-media-keywords-selected",
                message=lambda: f"Shift+Tab never reached Keywords…: {screen.focused!r}",
            )
            await pilot.press("enter")
            await chooser_closed_on_keywords("a second press")

            # Arming Delete closes it; Cancel does not bring it back.
            await pilot.press("enter")
            await _wait_for_selector(screen, pilot, "#library-media-keyword-choices")
            delete = await _wait_for_selector(screen, pilot, "#library-media-delete-selected")
            await _terminal_click(host, pilot, delete)
            await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm")
            assert screen._media_state.keyword_choices_visible is False
            cancel = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-cancel")
            await _terminal_click(host, pilot, cancel)
            await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
            assert not screen.query("#library-media-keyword-choices")
            assert screen._media_state.row_selection.ordered_ids == picked
    finally:
        db.close_connection()


async def test_a_keyword_write_never_parks_focus_on_the_pane_grip(tmp_path, monkeypatch):
    """Review minor 2: while the write runs, every canvas control is gated off,
    and the claim's repaint used to leave focus on the Library pane grip --
    where Enter collapses the pane -- for the whole write. Every change of
    ``Screen.focused`` is recorded (a watcher, so Textual's own resets count
    too): from the moment the write parks focus until it is released, nothing
    is focused (no grip), and Keywords… holds focus once it settles.

    RED on f491d07cc4: focus held on ``library-browse-library-grip``.
    """
    import threading

    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_update = service.update_media_keywords
    release = threading.Event()

    async def held(**kwargs):
        release.wait(30)  # the write runs off the loop (isolate_in_worker)
        return await real_update(**kwargs)

    monkeypatch.setattr(service, "update_media_keywords", held)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            await _select_real_rows(screen, pilot, 2)
            changes: list = []
            screen.watch(
                screen,
                "focused",
                lambda _old, new: changes.append(getattr(new, "id", None)),
                init=False,
            )
            await _apply_keyword(host, screen, pilot, "x", remove=False)
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.bulk_delete_in_flight,
                message="the write never started",
            )
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is None,
                message=lambda: f"focus during the write: {screen.focused!r}",
            )
            parked = len(changes) - 1
            assert changes[parked] is None, changes
            held = len(changes)
            release.set()
            await _wait_for_condition(
                pilot,
                lambda: _receipt('Added "x" to 2 items.') in notified
                and not screen._media_state.bulk_delete_in_flight
                and getattr(screen.focused, "id", None) == "library-media-keywords-selected",
                message=lambda: f"after the write: focus {screen.focused!r}, {notified!r}",
            )
            # The write's whole run, parking to release: nothing but None. The
            # repaints after it go through the shared canvas-sync restore,
            # whose one-frame grip is that seam's (final-review fix round).
            assert changes[parked:held] == [None], changes
    finally:
        release.set()
        db.close_connection()


async def test_a_refused_item_is_named_and_leaves_the_basket(tmp_path, monkeypatch):
    """Review Focus 3 / amendment point 4: one item the service refuses is
    named in the receipt and dropped from the selection; the other changes.

    RED on 5f143df75a: ``#library-media-keywords-selected`` does not exist.
    """
    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_update = service.update_media_keywords
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            refused, kept = await _select_real_rows(screen, pilot, 2)
            title = next(
                str(item["title"])
                for item in screen._library_media_browse_controller.retained_items
                if item["id"] == refused
            )

            async def refusing(*, media_id, **kwargs):
                if int(media_id) == _backing(refused):
                    raise ValueError("refused")
                return await real_update(media_id=media_id, **kwargs)

            # The service instance is patched, not the code under test: the
            # controller's per-item loop, receipt and basket drop all run.
            monkeypatch.setattr(service, "update_media_keywords", refusing)
            await _apply_keyword(host, screen, pilot, "x", remove=False)
            receipt = _receipt(
                f'Added "x" to 1 item. Couldn\'t change 1 item ("{title}"); '
                "it left the selection.",
                refused=True,
            )
            await _wait_for_condition(
                pilot,
                lambda: receipt in notified and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no named refusal: {notified!r}",
            )
            assert _keywords_of(db, kept) == ["bulk", "x"]
            assert _keywords_of(db, refused) == ["bulk"]
            assert screen._media_state.row_selection.ordered_ids == (kept,)
    finally:
        db.close_connection()


async def test_keywords_names_and_drops_an_item_trashed_elsewhere(tmp_path):
    """Amendment point 4: Keywords resolves the basket first, like Review,
    Export, Analyze and Delete. An item trashed elsewhere is named, leaves the
    selection and is not written; the rest change, in selection order.

    RED on 5f143df75a: ``#library-media-keywords-selected`` does not exist.
    """
    host, screen, db, notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            gone, *kept = await _select_real_rows(screen, pilot, 3)
            title = next(
                str(item["title"])
                for item in screen._library_media_browse_controller.retained_items
                if item["id"] == gone
            )
            db.mark_as_trash(_backing(gone))  # trashed elsewhere: the screen was not told

            await _apply_keyword(host, screen, pilot, "x", remove=False)
            added = _receipt('Added "x" to 2 items.')
            await _wait_for_condition(
                pilot,
                lambda: added in notified and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no receipt: {notified!r}",
            )
            skipped = (
                f'Keywords skipped 1 selected item that is no longer in the Library ("{title}"); '
                "it left the selection."
            )
            assert notified == [
                (skipped, {"severity": "warning", "markup": False}),
                added,
            ]
            assert _keywords_of(db, gone) == ["bulk"]
            assert [_keywords_of(db, c) for c in kept] == [["bulk", "x"]] * 2
            assert screen._media_state.row_selection.ordered_ids == tuple(kept)
    finally:
        db.close_connection()


async def test_a_keyword_with_markup_is_written_and_reported_literally(tmp_path):
    """User text in a toast: ``[b]`` is a keyword, not markup. It is stored as
    typed and the receipt renders literally (``markup=False``). Adding it
    again changes nothing: the receipt says the item already had it, the item
    is not rewritten (its version holds), and focus still lands on Keywords…
    (review minor 1).

    RED on 5f143df75a: ``#library-media-keywords-selected`` does not exist.
    RED on f491d07cc4 (the second add): 'Added "[b]x" to 1 item.' and a new
    version.
    """
    host, screen, db, notified = _real_host(tmp_path, items=1)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            (only,) = await _select_real_rows(screen, pilot, 1)
            await _apply_keyword(host, screen, pilot, "[b]x", remove=False)
            added = _receipt('Added "[b]x" to 1 item.')
            await _wait_for_condition(
                pilot,
                lambda: added in notified and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no literal receipt: {notified!r}",
            )
            assert _keywords_of(db, only) == ["[b]x", "bulk"]

            version = db.get_media_by_id(_backing(only))["version"]
            await _apply_keyword(host, screen, pilot, "[b]x", remove=False)
            again = _receipt('Added "[b]x" to 0 items; 1 already had it.')
            await _wait_for_condition(
                pilot,
                lambda: again in notified
                and not screen._media_state.bulk_delete_in_flight
                and getattr(screen.focused, "id", None) == "library-media-keywords-selected",
                message=lambda: f"receipt {notified[-1:]!r}, focus {screen.focused!r}",
            )
            assert db.get_media_by_id(_backing(only))["version"] == version
            assert _keywords_of(db, only) == ["[b]x", "bulk"]
    finally:
        db.close_connection()


def test_a_keyword_change_that_changes_nothing_is_not_a_write(tmp_path):
    """Review minor 1, at the service: adding a keyword an item already has, or
    removing one it lacks, writes nothing (no new version, no sync row) and
    answers ``unchanged``; a real change still writes. Keywords are stored in
    lower case. An item that no longer exists is never "unchanged": a no-op
    Remove on a missing or deleted item raises, as every write does
    (re-review N-1).

    RED on f491d07cc4: both no-ops wrote a new version and said nothing.
    RED on 58be883bfd (N-1): the missing-id Remove answered ``unchanged``.
    """
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-32")
    try:
        (media_id,) = _seed(db, 1)
        service = LocalMediaReadingService(db)

        def version() -> int:
            return db.get_media_by_id(media_id)["version"]

        before = version()
        assert service.update_media_keywords(media_id, keywords=["BULK"], mode="add") == {
            "media_id": media_id,
            "keywords": ["bulk"],
            "unchanged": True,
        }
        assert service.update_media_keywords(media_id, keywords=["absent"], mode="remove")[
            "unchanged"
        ] is True
        assert version() == before
        added = service.update_media_keywords(media_id, keywords=["Reading"], mode="add")
        assert "unchanged" not in added
        assert sorted(added["keywords"]) == ["bulk", "reading"]
        assert version() > before
        with pytest.raises(KeyError, match="not found"):
            service.update_media_keywords(999999, keywords=["nope"], mode="remove")
        assert db.soft_delete_media(media_id)
        with pytest.raises(KeyError, match="not found"):
            service.update_media_keywords(media_id, keywords=["absent"], mode="remove")
    finally:
        db.close_connection()


def test_an_item_deleted_mid_write_is_named_not_counted_as_lacking_it(tmp_path):
    """Re-review N-1, through the Keywords worker over the REAL scope service:
    an item deleted after the basket read (another writer) is refused by the
    service, so the receipt names it and it leaves the selection -- it is
    never counted in "did not have it". The live item still changes.

    RED on 58be883bfd: 'Removed "bulk" from 1 item; 1 did not have it.' and
    the deleted item stayed selected.
    """
    import asyncio
    import types

    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-32")
    try:
        live_id, gone_id = _seed(db, 2)
        db.update_keywords_for_media(gone_id, [])  # it lacks the keyword...
        basket = (f"local:media:{live_id}", f"local:media:{gone_id}")

        async def resolve(ids):
            # ...and is deleted after this read, before its own write.
            assert db.soft_delete_media(gone_id)
            return tuple(ids), ()

        fake, state, _updates, notified, _released, _refreshed = _keyword_run_fake(
            basket, resolve=resolve
        )
        fake.app_instance.media_reading_scope_service = MediaReadingScopeService(
            LocalMediaReadingService(db), None
        )
        fake._drop_unresolved_library_media_selection = types.MethodType(
            LibraryMediaController._drop_unresolved_library_media_selection, fake
        )
        asyncio.run(
            LibraryMediaController._run_library_media_bulk_keyword(
                fake, basket, "bulk", remove=True
            )
        )
        assert notified == [
            _receipt(
                f'Removed "bulk" from 1 item. Couldn\'t change 1 item ("Item {gone_id}"); '
                "it left the selection.",
                refused=True,
            )
        ]
        assert state.row_selection.ordered_ids == (f"local:media:{live_id}",)
        assert _keywords_of(db, f"local:media:{live_id}") == []
    finally:
        db.close_connection()


@pytest.mark.parametrize("typed", ["a, b", "   "], ids=["comma", "blank"])
async def test_a_keyword_with_a_comma_or_nothing_writes_nothing(tmp_path, typed):
    """Review Focus 5: one toast for a comma, nothing for blank (the dialog
    refuses an empty confirm itself); no write, the basket unchanged, and
    focus back on Keywords….

    RED on 5f143df75a: ``#library-media-keywords-selected`` does not exist.
    """
    from Tests.UI.test_library_media_bulk_delete_real_db import screen_media_ids
    from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
        LibraryNoteKeywordDialog,
    )

    host, screen, db, notified = _real_host(tmp_path, items=2)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            ids = screen_media_ids(screen)
            await _select_real_rows(screen, pilot, 1)
            before = {c: _keywords_of(db, c) for c in ids}
            await _apply_keyword(host, screen, pilot, typed, remove=False)
            if "," in typed:
                await _wait_for_condition(
                    pilot,
                    lambda: any("one keyword at a time" in m for m, _k in notified),
                    message=lambda: f"no comma refusal: {notified!r}",
                )
            else:
                assert isinstance(screen.app.screen, LibraryNoteKeywordDialog)
                await pilot.press("escape")
            await _wait_for_condition(
                pilot,
                lambda: not isinstance(screen.app.screen, LibraryNoteKeywordDialog)
                and not screen._media_state.bulk_delete_in_flight,
                message="the dialog never closed",
            )
            # The opener the dialog returns focus to is Keywords… (the choice
            # that opened it left with the strip).
            await _wait_for_condition(
                pilot,
                lambda: getattr(screen.focused, "id", None) == "library-media-keywords-selected",
                message=lambda: f"focus after the dialog: {screen.focused!r}",
            )
            assert {c: _keywords_of(db, c) for c in ids} == before
            assert screen._media_state.row_selection.count == 1
            expected = (
                [("Enter one keyword at a time — a comma separates keywords.",
                  {"severity": "warning", "markup": False})]
                if "," in typed
                else []
            )
            assert notified == expected
    finally:
        db.close_connection()


def _keyword_run_fake(basket, *, resolve, refuse=(), unchanged=()):
    """The Keywords worker over stub seams: the update records, may refuse,
    and answers ``unchanged`` for ids it had nothing to change on. The
    Reader holds ``local:media:2``; its detail re-reads are recorded."""
    from tldw_chatbook.Library.row_selection import RowSelection

    selection = RowSelection("media")
    for canonical in basket:
        selection.toggle(canonical)
    updates: list = []
    notified: list = []
    released: list = []
    refreshed: list = []

    async def update(*, mode, media_id, keywords, update_mode):
        updates.append((media_id, tuple(keywords), update_mode))
        if media_id in refuse:
            raise ValueError("refused")
        return {"media_id": media_id, "unchanged": True} if media_id in unchanged else {}

    async def passthrough(call, *args, isolate_in_worker=False, **kwargs):
        assert isolate_in_worker is True
        return await call(*args, **kwargs)

    async def titles(ids):
        return tuple(f"Item {_backing(c)}" for c in ids[:3])

    async def refresh_detail(media_id):
        refreshed.append(media_id)

    state = SimpleNamespace(
        row_selection=selection,
        select_mode=True,
        bulk_delete_in_flight=True,  # the Apply's claim
        reader_session=SimpleNamespace(loaded_id="local:media:2"),
        detail={"id": "local:media:2"},
    )
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: notified.append((message, kwargs)),
            media_reading_scope_service=SimpleNamespace(update_media_keywords=update),
        ),
        _media_state=state,
        _run_library_service_call=passthrough,
        _resolve_library_media_basket=resolve,
        _library_media_item_titles=titles,
        _required_library_media_backing_id=_backing,
        # The open item is re-read through the form-carrying seam (final
        # review I-1); focus is still parked (nothing focused) at the end.
        _refresh_open_library_media_detail=refresh_detail,
        focused=None,
        # No form is mounted: the read-only gate's re-enable finds nothing.
        query=lambda _selector: SimpleNamespace(results=lambda _cls: iter(())),
        _complete_library_media_mutation=lambda **kwargs: released.append(kwargs),
        refresh=lambda **_kwargs: None,
    )
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    fake._set_library_media_edit_fields_disabled = partial(
        LibraryMediaController._set_library_media_edit_fields_disabled, fake
    )
    return fake, state, updates, notified, released, refreshed


_KEEP_FOCUS = "#library-media-keywords-selected"


@pytest.mark.parametrize(
    "case",
    ["unreadable", "done", "deselect", "two_refused", "already_had", "did_not_have"],
)
def test_keywords_writes_only_what_its_read_left_selected(case):
    """Amendment point 4 and the Task 6b N-1 rule, on the Keywords worker. A
    read that fails writes nothing and drops nothing; a select mode that ended
    during the read retires the run; a deselect is honoured (only ids still
    selected are written, in selection order); refused items are each named
    and leave the selection. The receipt counts only items the keyword
    changed and says how many already had it, or lacked it (review minor 1).
    The Reader's open item is re-read only when the run changed it (review
    minor 4). The interlock is released on every path, and its refresh lands
    focus on Keywords… while the basket still holds items.

    RED on 5f143df75a: ``_run_library_media_bulk_keyword`` does not exist.
    RED on f491d07cc4 (already_had, did_not_have): every item counted as
    changed, and the Reader re-read an item nothing changed.
    """
    import asyncio
    import types

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    basket = ("local:media:3", "local:media:1", "local:media:2")
    holder: dict = {}

    async def resolve(ids):
        state = holder["state"]
        if case == "unreadable":
            raise OSError("database is locked")
        if case == "done":
            state.select_mode = False
            state.row_selection.clear()
        if case == "deselect":
            state.row_selection.toggle("local:media:1")
        return tuple(ids), ()

    refuse = (3, 2) if case == "two_refused" else ()
    unchanged = {"already_had": (2,), "did_not_have": (3, 1)}.get(case, ())
    fake, state, updates, notified, released, refreshed = _keyword_run_fake(
        basket, resolve=resolve, refuse=refuse, unchanged=unchanged
    )
    holder["state"] = state
    fake._drop_unresolved_library_media_selection = types.MethodType(
        LibraryMediaController._drop_unresolved_library_media_selection, fake
    )
    remove = case == "did_not_have"
    asyncio.run(
        LibraryMediaController._run_library_media_bulk_keyword(
            fake, basket, "x", remove=remove
        )
    )

    written = [media_id for media_id, _k, _m in updates]
    if case == "unreadable":
        assert (written, refreshed) == ([], [])
        assert notified == [
            (
                "Couldn't check the selected items; no keywords were changed.",
                {"severity": "warning"},
            )
        ]
        assert state.row_selection.ordered_ids == basket
        assert released == [{"committed": False, "focus_identity": _KEEP_FOCUS}]
    elif case == "done":
        assert (written, notified, refreshed) == ([], [], [])
        assert released == [{"committed": False, "focus_identity": ""}]
    elif case == "deselect":
        assert updates == [(3, ("x",), "add"), (2, ("x",), "add")]
        assert notified == [_receipt('Added "x" to 2 items.')]
        assert refreshed == ["local:media:2"]
        assert released == [{"committed": True, "focus_identity": _KEEP_FOCUS}]
    elif case == "two_refused":
        assert written == [3, 1, 2]
        assert notified == [
            _receipt(
                'Added "x" to 1 item. Couldn\'t change 2 items ("Item 3" and "Item 2"); '
                "they left the selection.",
                refused=True,
            )
        ]
        assert state.row_selection.ordered_ids == ("local:media:1",)
        assert refreshed == []  # the Reader's item was refused
        assert released == [{"committed": True, "focus_identity": _KEEP_FOCUS}]
    elif case == "already_had":
        assert written == [3, 1, 2]
        assert notified == [_receipt('Added "x" to 2 items; 1 already had it.')]
        assert refreshed == []  # the Reader's item already had it
        assert state.row_selection.ordered_ids == basket
        assert released == [{"committed": True, "focus_identity": _KEEP_FOCUS}]
    else:
        assert updates == [(3, ("x",), "remove"), (1, ("x",), "remove"), (2, ("x",), "remove")]
        assert notified == [_receipt('Removed "x" from 1 item; 2 did not have it.')]
        assert refreshed == ["local:media:2"]
        assert released == [{"committed": True, "focus_identity": _KEEP_FOCUS}]


@pytest.mark.parametrize("dirty", [True, False], ids=["dirty", "clean"])
def test_a_dirty_reader_form_vetoes_the_keyword_choice(monkeypatch, dirty):
    """Review minor 4: a Reader authoring form holding unsaved text refuses the
    choice out loud (the shared veto) and asks for no keyword; a clean one
    asks. Either way the chooser closes and Keywords… takes focus first, so
    it is the opener the dialog returns to.

    Guard (passes on f491d07cc4); pinned by mutating the veto out, which
    asks the dialog over the dirty form.
    """
    from tldw_chatbook.Library.row_selection import RowSelection
    from tldw_chatbook.UI.Library_Modules import library_media_controller as controller_module
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    monkeypatch.setattr(
        controller_module,
        "_sync_library_canvas",
        lambda _owner, _kind, *, then=None, **_kwargs: then() if then else None,
    )
    selection = RowSelection("media")
    for canonical in ("local:media:3", "local:media:1"):
        selection.toggle(canonical)
    opener = object()
    calls: list = []
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            row_selection=selection,
            select_mode=True,
            bulk_delete_in_flight=False,
            keyword_choices_visible=True,
        ),
        _library_media_editor_dirty=lambda: "edit" if dirty else "",
        _notify_media_editor_dirty_veto=lambda: calls.append("veto"),
        _ask_library_media_bulk_keyword=lambda ids, *, remove: calls.append(
            ("ask", ids, remove)
        ),
        query=lambda _selector: SimpleNamespace(results=lambda _cls: iter((opener,))),
        set_focus=lambda widget, **_kwargs: calls.append(("focus", widget)),
    )
    press = SimpleNamespace(
        stop=lambda: None, button=SimpleNamespace(choice_value="remove")
    )
    LibraryMediaController.handle_library_media_keyword_choice(fake, press)

    assert fake._media_state.keyword_choices_visible is False
    assert calls == (
        ["veto", ("focus", opener)]
        if dirty
        else [("focus", opener), ("ask", ("local:media:3", "local:media:1"), True)]
    )


@pytest.mark.parametrize("gate", ["", "stale", "mutation"])
async def test_the_keyword_choices_share_the_bulk_actions_gate(gate):
    """Review minor 3: a chooser left open when the page goes stale, or while a
    write runs, offers nothing pressable -- its choices are gated with
    Keywords… itself (ADR-067 amendment point 5).

    RED on f491d07cc4 (stale, mutation): both choices stayed enabled.
    """
    import dataclasses

    from Tests.UI.consolidated_css import ConsolidatedCSSApp
    from Tests.UI.test_library_multiselect_media import _select_mode_canvas_state
    from tldw_chatbook.Widgets.Library.library_media_canvas import LibraryMediaCanvas

    class _ChooserOpenApp(ConsolidatedCSSApp):
        def compose(self):
            yield LibraryMediaCanvas(
                canvas=dataclasses.replace(
                    _select_mode_canvas_state(),
                    selected_count=1,
                    keyword_choices_visible=True,
                ),
                stale_action_reason=(
                    "Media changed; retry to load a current page." if gate == "stale" else ""
                ),
                mutation_action_reason=(
                    "Media change in progress." if gate == "mutation" else ""
                ),
                id="library-media-canvas",
            )

    async with _ChooserOpenApp().run_test() as pilot:
        choices = list(pilot.app.query(".library-media-keyword-choice").results(Button))
        assert [c.id for c in choices] == [
            "library-media-keyword-add",
            "library-media-keyword-remove",
        ]
        keywords = pilot.app.query_one("#library-media-keywords-selected", Button)
        assert [c.disabled for c in choices] == [bool(gate)] * 2
        assert keywords.disabled is bool(gate)


@pytest.mark.parametrize(
    ("typed", "claimed", "toast"),
    [
        ("  Reading list ", "Reading list", None),
        ("a, b", None, "Enter one keyword at a time — a comma separates keywords."),
        (",", None, "No keyword entered — nothing changed."),
        ("<script>x</script>", "scriptx/script", None),
    ],
    ids=["trimmed", "comma", "lone_comma", "sanitized"],
)
def test_one_keyword_is_validated_before_anything_is_claimed(typed, claimed, toast):
    """The Apply's text is one keyword after the Media field sanitizer (the
    edit form's own, ``input_validation``): a comma would smuggle in a
    second, a lone comma names none (the Notes twin's review R0 M-8: never a
    silent close), and markup-like HTML is neutralised before storage. A
    refusal is one literal toast and claims nothing.

    RED on 5f143df75a: ``_bulk_keyword_library_media`` does not exist.
    """
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    notified: list = []
    runs: list = []
    claims: list = []

    async def run() -> None:
        return None

    def make_run(ids, keyword, *, remove):
        runs.append((ids, keyword, remove))
        return run()

    def claim(work, **_kwargs):
        claims.append(work)
        work.close()

    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            notify=lambda message, **kwargs: notified.append((message, kwargs))
        ),
        _media_state=SimpleNamespace(
            select_mode=True,
            bulk_delete_in_flight=False,
            editing=False,
            reader_session=SimpleNamespace(loaded_id=""),
        ),
        _sanitize_media_field=LibraryMediaController._sanitize_media_field,
        _claim_library_media_mutation=claim,
        _run_library_media_bulk_keyword=make_run,
        set_focus=lambda widget, **_kwargs: claims.append(("focus", widget)),
    )
    started = LibraryMediaController._bulk_keyword_library_media(
        fake, ("local:media:1",), typed, remove=False
    )
    assert started is (claimed is not None)
    assert runs == ([(("local:media:1",), claimed, False)] if claimed is not None else [])
    # A claim parks focus on nothing first (review minor 2), then claims.
    assert [c if isinstance(c, tuple) else "claim" for c in claims] == (
        [("focus", None), "claim"] if claimed is not None else []
    )
    assert notified == (
        [(toast, {"severity": "warning", "markup": False})] if toast else []
    )


def test_the_keyword_dialog_title_names_what_is_off_the_page():
    """Planner ruling R3: the Keywords dialog's title names K, the selected
    items not on this page, and names none when all are here. Only the
    dialog's Apply (a keyword) reaches the write; Escape, Cancel and the
    backdrop (``None``) reach nothing.

    RED on 5f143df75a: ``_ask_library_media_bulk_keyword`` does not exist.
    """
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    pushed: list = []
    asked: list = []
    fake = SimpleNamespace(
        app=SimpleNamespace(
            push_screen=lambda dialog, callback: pushed.append((dialog, callback))
        ),
        _library_media_browse_controller=SimpleNamespace(
            retained_items=({"id": "local:media:1"}, {"id": "local:media:9"})
        ),
        _bulk_keyword_library_media=lambda ids, keyword, *, remove: asked.append(
            (ids, keyword, remove)
        ),
        # The Apply waits for the dialog's own focus restore (review minor 2).
        call_after_refresh=lambda call, *args, **kwargs: asked.append("deferred")
        or call(*args, **kwargs),
    )
    basket = ("local:media:3", "local:media:1", "local:media:2")
    LibraryMediaController._ask_library_media_bulk_keyword(fake, basket, remove=True)
    LibraryMediaController._ask_library_media_bulk_keyword(
        fake, ("local:media:1",), remove=False
    )
    assert [dialog._title for dialog, _callback in pushed] == [
        "Remove a keyword from 3 items (2 not on this page)",
        "Add a keyword to 1 item",
    ]
    (_dialog, callback), _second = pushed
    callback(None)
    callback("x")
    assert asked == ["deferred", (basket, "x", True)]


# --- Final review I-1: a bulk write under the Reader's open, untouched form --


def _analysis_of(db, canonical: str) -> str:
    """The analysis the Reader would show, read over a NEW connection."""
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Library.library_media_viewer_state import detail_analysis_text

    fresh = MediaDatabase(db_path=db.db_path_str, client_id="task-34000-32-oracle")
    try:
        detail = LocalMediaReadingService(fresh).get_media_item(
            _backing(canonical), include_version_content=True
        )
        return detail_analysis_text(detail)
    finally:
        fresh.close_connection()


async def _open_reader_row_0(screen, pilot) -> str:
    """Setup: the Reader opens row 0 (``press()``, as the editor file does)."""
    from Tests.UI.test_library_media_bulk_delete_real_db import screen_media_ids

    first = screen_media_ids(screen)[0]
    screen.query_one("#library-media-row-0", Button).press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == first
        and screen._media_state.reader_session.pending_request is None
        and screen._media_state.detail is not None,
        message="row 0 never loaded",
    )
    return first


def _keyword_set(value: str) -> list[str]:
    return sorted(part.strip() for part in value.split(",") if part.strip())


async def test_keywords_carries_an_open_untouched_metadata_form_along(tmp_path):
    """Final review I-1: Edit metadata open on the Reader's item, untouched; a
    bulk Keywords… change on that item. The form follows the new saved
    keywords and stays clean ("Cancel", not "Discard changes"), so its Save
    keeps the bulk keyword and Escape closes it without a veto.

    RED on 923dff90f0: the form kept ``bulk`` and read dirty, and its Save
    wrote ``['bulk']`` back over the bulk change.
    """
    host, screen, db, notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            first = await _open_reader_row_0(screen, pilot)
            controller = screen._media_controller

            async def open_metadata_form() -> Input:
                # The Reader may still be rebuilding after a Save: wait for it.
                await _wait_for_selector(
                    screen, pilot, "#library-media-edit, #library-media-reader-more"
                )
                if not screen.query("#library-media-edit"):
                    screen.query_one("#library-media-reader-more", Button).press()
                (await _wait_for_selector(screen, pilot, "#library-media-edit")).press()
                return await _wait_for_selector(screen, pilot, "#library-media-edit-keywords")

            async def form_follows(expected: list[str]) -> None:
                await _wait_for_condition(
                    pilot,
                    lambda: _keyword_set(
                        screen.query_one("#library-media-edit-keywords", Input).value
                    )
                    == expected
                    and controller._library_media_editor_dirty() == "",
                    message=lambda: "form "
                    f"{screen.query_one('#library-media-edit-keywords', Input).value!r}, "
                    f"dirty {controller._library_media_editor_dirty()!r}",
                )
                cancel = screen.query_one("#library-media-edit-cancel", Button)
                assert str(cancel.label) == "Cancel"

            field = await open_metadata_form()
            assert field.value == "bulk"
            picked = await _select_real_rows(screen, pilot, 2)
            assert first in picked and screen._media_state.editing is True

            def edit_fields() -> list[Input]:
                return [
                    screen.query_one(f"#library-media-edit-{key}", Input)
                    for key in ("title", "author", "url", "keywords")
                ]

            # A write that changes nothing re-reads nothing and rebuilds no
            # form: the fields it made read-only must come back on their own
            # (final re-review 2).
            await _apply_keyword(host, screen, pilot, "bulk", remove=False)
            await _wait_for_condition(
                pilot,
                lambda: _receipt('Added "bulk" to 0 items; 2 already had it.') in notified
                and not screen._media_state.bulk_delete_in_flight,
                message=lambda: f"no no-op receipt: {notified!r}",
            )
            assert [f.disabled for f in edit_fields()] == [False] * 4

            await _apply_keyword(host, screen, pilot, "x", remove=False)
            await _wait_for_condition(
                pilot,
                lambda: _receipt('Added "x" to 2 items.') in notified
                and not screen._media_state.bulk_delete_in_flight
                and not screen._library_media_browse_controller.loading,
                message=lambda: f"no receipt: {notified!r}",
            )
            await form_follows(["bulk", "x"])
            # Read-only only while the write ran (final re-review 2).
            fields = [
                screen.query_one(f"#library-media-edit-{key}", Input)
                for key in ("title", "author", "url", "keywords")
            ]
            assert [f.disabled for f in fields] == [False] * 4
            save = screen.query_one("#library-media-edit-save", Button)
            await _terminal_click(host, pilot, save)
            await _wait_for_condition(
                pilot,
                lambda: not screen._media_state.editing
                and not screen._media_state.bulk_delete_in_flight,
                message="the metadata Save never completed",
            )
            assert _keywords_of(db, first) == ["bulk", "x"]

            await open_metadata_form()
            await _apply_keyword(host, screen, pilot, "bulk", remove=True)
            await _wait_for_condition(
                pilot,
                lambda: _receipt('Removed "bulk" from 2 items.') in notified
                and not screen._media_state.bulk_delete_in_flight
                and not screen._library_media_browse_controller.loading,
                message=lambda: f"no Remove receipt: {notified!r}",
            )
            await form_follows(["x"])
            await pilot.press("escape")
            await _wait_for_condition(
                pilot,
                lambda: not screen._media_state.editing,
                message=lambda: f"Escape never closed the form: {notified[-2:]!r}",
            )
            assert not any("Unsaved" in message for message, _k in notified), notified
            assert _keywords_of(db, first) == ["x"]
    finally:
        db.close_connection()


async def test_bulk_analyze_carries_an_open_untouched_analysis_form_along(
    tmp_path, monkeypatch
):
    """Final review I-1, the same shape on Analyze: "Add analysis" open and
    untouched on the Reader's item, then a bulk Analyze over it. The form
    follows the new analysis and stays clean, and its Save keeps it. Only the
    provider call is replaced; every Library read and write is real.

    RED on 923dff90f0: the form kept "" and read dirty ("Discard changes").
    """
    from textual.widgets import TextArea

    from tldw_chatbook.UI.Library_Modules import library_media_controller

    monkeypatch.setattr(
        library_media_controller, "analysis_unavailable_reason", lambda *_a, **_k: ""
    )
    host, screen, db, notified = _real_host(tmp_path, items=3)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            controller = screen._media_controller
            controller._dispatch_library_media_analysis = (
                lambda content, resolution: "Generated analysis."
            )
            first = await _open_reader_row_0(screen, pilot)
            (await _wait_for_selector(screen, pilot, "#library-media-reader-select-analysis")).press()
            (await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")).press()
            area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
            assert isinstance(area, TextArea) and area.text == ""
            picked = await _select_real_rows(screen, pilot, 2)
            assert first in picked

            analyze = screen.query_one("#library-media-analyze-selected", Button)
            await _terminal_click(host, pilot, analyze)
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.analyze_total > 0
                and not screen._media_state.analyze_running,
                message=lambda: f"the run never finished: {notified!r}",
            )
            assert _analysis_of(db, first) == "Generated analysis."
            await _wait_for_condition(
                pilot,
                lambda: screen.query_one("#library-media-analysis-edit-text", TextArea).text
                == "Generated analysis."
                and controller._library_media_editor_dirty() == "",
                message=lambda: "form "
                f"{screen.query_one('#library-media-analysis-edit-text', TextArea).text!r}, "
                f"dirty {controller._library_media_editor_dirty()!r}",
            )
            cancel = screen.query_one("#library-media-analysis-cancel", Button)
            assert str(cancel.label) == "Cancel"
    finally:
        db.close_connection()


async def test_a_focus_moved_during_the_write_stays_where_the_user_put_it(
    tmp_path, monkeypatch
):
    """Final review M-4 (Task 1's I1 rule): the write ends by landing
    Keywords… only while focus is still parked. A user who clicked into the
    rail search box while it ran is left there.

    RED on 923dff90f0: focus moved to Keywords… when the write ended.
    """
    import threading

    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_update = service.update_media_keywords
    release = threading.Event()

    async def held(**kwargs):
        release.wait(30)
        return await real_update(**kwargs)

    monkeypatch.setattr(service, "update_media_keywords", held)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            await _select_real_rows(screen, pilot, 2)
            await _apply_keyword(host, screen, pilot, "x", remove=False)
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.bulk_delete_in_flight and screen.focused is None,
                message=lambda: f"the write never parked focus: {screen.focused!r}",
            )
            search = screen.query_one("#library-search-input")
            await _terminal_click(host, pilot, search)
            await _wait_for_condition(
                pilot,
                lambda: screen.focused is search,
                message=lambda: f"the click never focused search: {screen.focused!r}",
            )
            moves: list = []
            screen.watch(
                screen,
                "focused",
                lambda _old, new: moves.append(getattr(new, "id", None)),
                init=False,
            )
            gated = screen.query_one("#library-media-keywords-selected")
            release.set()
            browse = screen._library_media_browse_controller
            canvas = screen.query_one("#library-media-canvas")

            def follow_up_ran() -> bool:
                # The completion's repaint (a new Keywords…) and the focus
                # follow-up it queued have both run -- the moment a late
                # landing would happen.
                fresh = screen.query("#library-media-keywords-selected")
                return bool(
                    _receipt('Added "x" to 2 items.') in notified
                    and not screen._media_state.bulk_delete_in_flight
                    and not browse.loading
                    and fresh
                    and fresh.first() is not gated
                    and not fresh.first().disabled
                    and not canvas.has_pending_recompose_callback
                )

            await _wait_for_condition(
                pilot, follow_up_ran, message=lambda: f"the write never settled: {notified!r}"
            )
            assert moves == [] and screen.focused is search, (moves, screen.focused)
    finally:
        release.set()
        db.close_connection()


async def _press_done(host, screen, pilot) -> None:
    """Done, by a terminal-shaped click, once the write's own page refresh
    has settled: the toggle is gated until then and the canvas rebuilds it,
    so the click goes to a live, laid-out, enabled one."""

    def live_toggle():
        for toggle in screen.query("#library-media-select-toggle").results(Button):
            if toggle.is_attached and not toggle.disabled and toggle.region.area:
                return toggle
        return None

    await _wait_for_condition(
        pilot, lambda: live_toggle() is not None, message="Done never became pressable"
    )
    await _terminal_click(host, pilot, live_toggle())
    await _wait_for_condition(
        pilot,
        lambda: not screen._media_state.select_mode,
        message="Done never ended select mode",
    )


async def _open_form_if_closed(screen, pilot, form: str):
    """The Reader's metadata or analysis form, opened again if it is closed."""
    from textual.widgets import TextArea

    state = screen._media_state
    if form == "metadata":
        if not state.editing:
            await _wait_for_selector(
                screen, pilot, "#library-media-edit, #library-media-reader-more"
            )
            if not screen.query("#library-media-edit"):
                screen.query_one("#library-media-reader-more", Button).press()
            (await _wait_for_selector(screen, pilot, "#library-media-edit")).press()
        return await _wait_for_selector(screen, pilot, "#library-media-edit-keywords")
    if not state.editing_analysis:
        (await _wait_for_selector(screen, pilot, "#library-media-reader-select-analysis")).press()
        (await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")).press()
    area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
    assert isinstance(area, TextArea)
    return area


async def _save_open_form(host, screen, pilot, form: str) -> None:
    """Press the form's own Save (a terminal-shaped click) and wait it out."""
    state = screen._media_state
    selector = "#library-media-edit-save" if form == "metadata" else "#library-media-analysis-save"
    await _wait_for_condition(
        pilot,
        lambda: not screen.query_one(selector, Button).disabled,
        message=f"{selector} stayed disabled",
    )
    await _terminal_click(host, pilot, screen.query_one(selector, Button))
    await _wait_for_condition(
        pilot,
        lambda: not (state.editing if form == "metadata" else state.editing_analysis)
        and not state.bulk_delete_in_flight,
        message=f"the {form} Save never completed",
    )


@pytest.mark.parametrize("form", ["metadata", "analysis"])
async def test_a_failed_reread_after_a_bulk_write_never_blanks_the_open_form(
    tmp_path, monkeypatch, form
):
    """Final re-review NI-1: when the open item's re-read fails after a bulk
    write (one transient ``get_media_item`` error), its baseline is empty --
    carrying it blanked every untouched field, and a Save then wiped the
    item. Now nothing is carried: the wholly untouched form is closed (Retry
    would otherwise repaint it stale and dirty), no field is ever written
    blank, and after Retry the form -- reopened if it closed -- shows the
    seeded values, and its Save keeps everything the item had plus the write.

    RED on 0a7ebb1bcb: the form stayed open with every field blank, and its
    Save wiped the seeded author and url (final re-review 2: the outcome is
    the assertion, not only the closed form).
    """
    from collections.abc import Mapping

    from textual.widgets import TextArea

    from tldw_chatbook.UI.Library_Modules import library_media_controller

    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_get = service.get_media_item
    seen = {"written": False, "failed": 0}

    async def get_once_failing(**kwargs):
        if seen["written"] and not seen["failed"]:
            seen["failed"] += 1
            raise RuntimeError("database is locked")  # one transient failure
        return await real_get(**kwargs)

    if form == "metadata":
        real_update = service.update_media_keywords

        async def update(**kwargs):
            result = await real_update(**kwargs)
            seen["written"] = True
            return result

        monkeypatch.setattr(service, "update_media_keywords", update)
    else:
        monkeypatch.setattr(
            library_media_controller, "analysis_unavailable_reason", lambda *_a, **_k: ""
        )
    monkeypatch.setattr(service, "get_media_item", get_once_failing)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            controller = screen._media_controller
            state = screen._media_state
            from Tests.UI.test_library_media_bulk_delete_real_db import screen_media_ids

            first = screen_media_ids(screen)[0]
            # Seeded so a blanked field can show: the seed leaves both empty.
            LocalMediaReadingService(db).update_media_metadata(
                _backing(first), author="Ada Lovelace", url="https://example.test/paper"
            )
            if form == "analysis":
                LocalMediaReadingService(db).save_analysis_version(
                    _backing(first), content="seed body", analysis_content="Old analysis."
                )

                def dispatch(_content, _resolution):
                    seen["written"] = True
                    return "Generated analysis."

                controller._dispatch_library_media_analysis = dispatch
            saved = db.get_media_by_id(_backing(first))
            before = {key: saved[key] for key in ("title", "author", "url")}
            assert await _open_reader_row_0(screen, pilot) == first

            if form == "metadata":
                await _wait_for_selector(
                    screen, pilot, "#library-media-edit, #library-media-reader-more"
                )
                if not screen.query("#library-media-edit"):
                    screen.query_one("#library-media-reader-more", Button).press()
                (await _wait_for_selector(screen, pilot, "#library-media-edit")).press()
                await _wait_for_selector(screen, pilot, "#library-media-edit-keywords")
                await _select_real_rows(screen, pilot, 2)
                await _apply_keyword(host, screen, pilot, "x", remove=False)
                await _wait_for_condition(
                    pilot,
                    lambda: _receipt('Added "x" to 2 items.') in notified
                    and not state.bulk_delete_in_flight
                    and seen["failed"] == 1,
                    message=lambda: f"no failed re-read after the write: {notified!r}",
                )
            else:
                (await _wait_for_selector(screen, pilot, "#library-media-reader-select-analysis")).press()
                (await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")).press()
                area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
                assert isinstance(area, TextArea) and area.text == "Old analysis."
                await _select_real_rows(screen, pilot, 2)
                await _terminal_click(
                    host, pilot, screen.query_one("#library-media-analyze-selected", Button)
                )
                overwrite = await _wait_for_selector(
                    screen, pilot, "#library-media-analyze-overwrite"
                )
                await _terminal_click(host, pilot, overwrite)
                await _wait_for_condition(
                    pilot,
                    lambda: state.analyze_total > 0
                    and not state.analyze_running
                    and seen["failed"] == 1,
                    message=lambda: f"no failed re-read after the run: {notified!r}",
                )

            await _wait_for_condition(
                pilot,
                lambda: state.detail is None and bool(screen.query("#library-media-reader-retry")),
                message="the failed re-read never showed Retry",
            )
            closed_after_failure = (
                (state.editing, state.edit_draft)
                if form == "metadata"
                else (state.editing_analysis, state.analysis_draft)
            )

            if state.select_mode:
                await _press_done(host, screen, pilot)
            retry = await _wait_for_selector(screen, pilot, "#library-media-reader-retry")
            await _terminal_click(host, pilot, retry)
            await _wait_for_condition(
                pilot,
                lambda: isinstance(state.detail, Mapping) and not state.reader_session.error,
                message="Retry never re-read the item",
            )
            # The outcome: the form the user would Save now (reopened if it
            # closed) shows the saved values, and its Save keeps them.
            field = await _open_form_if_closed(screen, pilot, form)
            if form == "metadata":
                shown = {
                    key: screen.query_one(f"#library-media-edit-{key}", Input).value
                    for key in ("title", "author", "url")
                }
                assert shown == before, shown
                assert _keyword_set(field.value) == ["bulk", "x"], field.value
            else:
                assert field.text == "Generated analysis.", field.text
            await _save_open_form(host, screen, pilot, form)
            again = db.get_media_by_id(_backing(first))
            assert {key: again[key] for key in ("title", "author", "url")} == before
            if form == "metadata":
                assert _keywords_of(db, first) == ["bulk", "x"]
            else:
                assert _analysis_of(db, first) == "Generated analysis."
            # ...and how: the untouched form was closed, never carried blank.
            assert closed_after_failure == (False, None), closed_after_failure
    finally:
        db.close_connection()


@pytest.mark.parametrize("case", ["keystroke_in_flight", "failed_reread_typed"])
def test_the_carry_never_overwrites_what_the_user_typed(case):
    """Final re-review N-1: a field is carried only while its draft AND its
    mounted widget still hold the old saved value, so a keystroke whose
    ``Changed`` has not reached the draft yet is never overwritten. And a
    failed re-read (NI-1) leaves a form holding typed text exactly as it was.

    RED on 0a7ebb1bcb: the in-flight keystroke was overwritten; the typed
    form's untouched fields were blanked.
    """
    import asyncio

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    before = {"title": "Q3", "author": "", "url": "", "keywords": "bulk"}
    # The write changed the keywords; the generic carry is also shown on an
    # untouched field it changed (the title).
    after = {"title": "Q3 notes", "author": "", "url": "", "keywords": "bulk, x"}
    empty = {"title": "", "author": "", "url": "", "keywords": ""}
    # A keystroke into the keywords field whose ``Changed`` is still in flight.
    keywords_live = "bulk," if case == "keystroke_in_flight" else "bulk"
    widgets = {
        "#library-media-edit-title": SimpleNamespace(value="Q3"),
        "#library-media-edit-keywords": SimpleNamespace(value=keywords_live),
    }
    draft = dict(before) if case == "keystroke_in_flight" else dict(before, author="Me")
    baselines = iter([(before, ""), (after if case == "keystroke_in_flight" else empty, "")])
    state = SimpleNamespace(
        reader_session=SimpleNamespace(loaded_id="local:media:1"),
        detail={"id": 1},
        editing=True,
        edit_draft=draft,
        editing_analysis=False,
        analysis_draft=None,
    )
    synced: list = []

    async def reread(_media_id):
        if case == "failed_reread_typed":
            state.detail = None

    fake = SimpleNamespace(
        _media_state=state,
        _library_media_editor_baseline=lambda: next(baselines),
        _refresh_library_media_detail=reread,
        query=lambda selector: SimpleNamespace(
            results=lambda _cls: iter([widgets[selector]] if selector in widgets else [])
        ),
        _sync_library_media_viewer_or_recompose=lambda: synced.append(True),
    )
    asyncio.run(
        LibraryMediaController._refresh_open_library_media_detail(fake, "local:media:1")
    )

    if case == "keystroke_in_flight":
        assert widgets["#library-media-edit-keywords"].value == "bulk,"
        assert state.edit_draft == dict(before, title="Q3 notes")
        assert widgets["#library-media-edit-title"].value == "Q3 notes"
    else:
        assert state.editing is True
        assert state.edit_draft == dict(before, author="Me")
        assert [w.value for w in widgets.values()] == ["Q3", "bulk"]
        assert synced == []


async def test_text_typed_during_a_keyword_write_cannot_revert_it(tmp_path, monkeypatch):
    """Final re-review 2 (ruling: remove the race, option A). The Reader's open
    metadata form on a basket item is read-only while a Keywords… write runs:
    the user's click into Title and the keys after it land nowhere, and Cancel
    stays available. So when the re-read after the write fails, the form is
    untouched and closes, and after Retry its Save keeps ``['bulk', 'x']`` --
    nothing reverts the change the receipt reported.

    RED on a10a7f3082: the typed "!" dirtied the form, its keywords field
    kept ``bulk`` through the failed re-read, and Save silently wrote
    ``['bulk']`` back.
    """
    import threading

    host, screen, db, notified = _real_host(tmp_path, items=3)
    service = screen.app_instance.media_reading_scope_service
    real_update = service.update_media_keywords
    real_get = service.get_media_item
    seen = {"written": False, "failed": 0}
    release = threading.Event()

    async def held(**kwargs):
        release.wait(30)  # off the loop (isolate_in_worker)
        result = await real_update(**kwargs)
        seen["written"] = True
        return result

    async def get_once_failing(**kwargs):
        if seen["written"] and not seen["failed"]:
            seen["failed"] += 1
            raise RuntimeError("database is locked")  # one transient failure
        return await real_get(**kwargs)

    monkeypatch.setattr(service, "update_media_keywords", held)
    monkeypatch.setattr(service, "get_media_item", get_once_failing)
    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            first = await _open_reader_row_0(screen, pilot)
            state = screen._media_state
            await _open_form_if_closed(screen, pilot, "metadata")
            title = screen.query_one("#library-media-edit-title", Input)
            original = title.value
            await _select_real_rows(screen, pilot, 2)
            await _apply_keyword(host, screen, pilot, "x", remove=False)
            await _wait_for_condition(
                pilot, lambda: state.bulk_delete_in_flight, message="the write never started"
            )
            # The user's move during the write: click Title, type at its end.
            await _terminal_click(host, pilot, title)
            await pilot.press("end")
            await pilot.press("exclamation_mark")
            read_only_during = (
                title.disabled,
                screen.focused is title,
                screen.query_one("#library-media-edit-cancel", Button).disabled,
            )
            release.set()
            await _wait_for_condition(
                pilot,
                lambda: _receipt('Added "x" to 2 items.') in notified
                and not state.bulk_delete_in_flight
                and seen["failed"] == 1,
                message=lambda: f"no failed re-read after the write: {notified!r}",
            )
            await _wait_for_condition(
                pilot,
                lambda: state.detail is None and bool(screen.query("#library-media-reader-retry")),
                message="the failed re-read never showed Retry",
            )
            if state.select_mode:
                await _press_done(host, screen, pilot)
            retry = await _wait_for_selector(screen, pilot, "#library-media-reader-retry")
            await _terminal_click(host, pilot, retry)
            from collections.abc import Mapping

            await _wait_for_condition(
                pilot,
                lambda: isinstance(state.detail, Mapping) and not state.reader_session.error,
                message="Retry never re-read the item",
            )
            # The outcome: the form the user would Save now, and its Save.
            await _open_form_if_closed(screen, pilot, "metadata")
            await _save_open_form(host, screen, pilot, "metadata")
            assert _keywords_of(db, first) == ["bulk", "x"]
            assert db.get_media_by_id(_backing(first))["title"] == original
            # ...and how: read-only (and not focusable) during the write, with
            # Cancel still pressable.
            assert read_only_during == (True, False, False), read_only_during
    finally:
        release.set()
        db.close_connection()


@pytest.mark.parametrize("reread", ["ok", "failed"])
def test_the_analysis_carry_never_overwrites_a_keystroke_in_flight(reread):
    """Final re-review 2 (N-1's TextArea leg): the analysis form is carried
    only while its draft AND its mounted TextArea still hold the old saved
    text, so a keystroke whose ``Changed`` has not reached the draft yet is
    never overwritten -- after a good re-read or a failed one.

    RED on 0a7ebb1bcb: the in-flight text was replaced ("Generated") or the
    form was blanked ("").
    """
    import asyncio

    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    area = SimpleNamespace(text="Old!")  # typed; the draft has not caught up
    baselines = iter([({}, "Old"), ({}, "Generated" if reread == "ok" else "")])
    state = SimpleNamespace(
        reader_session=SimpleNamespace(loaded_id="local:media:1"),
        detail={"id": 1},
        editing=False,
        edit_draft=None,
        editing_analysis=True,
        analysis_draft="Old",
    )
    synced: list = []

    async def reread_detail(_media_id):
        if reread == "failed":
            state.detail = None

    fake = SimpleNamespace(
        _media_state=state,
        _library_media_editor_baseline=lambda: next(baselines),
        _refresh_library_media_detail=reread_detail,
        query=lambda selector: SimpleNamespace(
            results=lambda _cls: iter(
                [area] if selector == "#library-media-analysis-edit-text" else []
            )
        ),
        _sync_library_media_viewer_or_recompose=lambda: synced.append(True),
    )
    asyncio.run(
        LibraryMediaController._refresh_open_library_media_detail(fake, "local:media:1")
    )

    assert area.text == "Old!"
    assert (state.editing_analysis, state.analysis_draft, synced) == (True, "Old", [])
