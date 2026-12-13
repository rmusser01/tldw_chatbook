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
from Tests.UI.test_library_media_bulk_delete_real_db import _seed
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
    """The arm's read takes a moment. A Done in that moment, or another write
    claiming the interlock, retires the press as the handler's own guards
    would have: no question is raised and nothing is dropped."""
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

    async def drop(ids, **_kwargs):
        dropped.append(ids)

    def resolving_after(change):
        async def resolve(ids):
            change()
            return ids[:1], ids[1:]

        return resolve

    fake = SimpleNamespace(
        _media_state=state,
        _drop_unresolved_library_media_selection=drop,
        _register_footer_shortcuts=lambda: None,
        refresh=lambda **_kwargs: None,
    )
    for change in (
        lambda: setattr(state, "select_mode", False),  # Done
        lambda: setattr(state, "bulk_delete_in_flight", True),  # an Undo claimed
    ):
        state.select_mode, state.bulk_delete_in_flight = True, False
        fake._resolve_library_media_basket = resolving_after(change)
        asyncio.run(LibraryMediaController._arm_library_media_bulk_delete(fake, selection.ordered_ids))
        assert state.confirming_bulk_delete is False
    assert dropped == []


async def test_analyze_reports_and_drops_an_item_trashed_elsewhere(tmp_path, monkeypatch):
    """Amendment point 4 (coordinator, 2026-12-12): Analyze names an item
    trashed elsewhere and runs over the rest, instead of counting it as a
    failure whose "Retry failed" could never succeed. Only the provider call
    is replaced; every Library read is the real one.

    RED on d44ee30a68: the receipt counted the trashed item as "1 failed".
    """
    from tldw_chatbook.UI.Library_Modules import library_media_controller

    host, screen, db, notified = _real_host(tmp_path, items=3)
    monkeypatch.setattr(
        library_media_controller, "analysis_unavailable_reason", lambda *_a, **_k: ""
    )
    generated: list[str] = []

    async def generate(media_id, *, content, resolution, viewer_owned=True):
        generated.append(media_id)
        return True

    try:
        async with host.run_test(size=SIZE) as pilot:
            await _browse_real(screen, pilot)
            screen._media_controller._generate_library_media_analysis = generate
            gone, *kept = await _select_real_rows(screen, pilot, 3)
            db.mark_as_trash(_backing(gone))  # trashed elsewhere: the screen was not told
            analyze = screen.query_one("#library-media-analyze-selected", Button)
            assert analyze.disabled is False

            analyze.press()
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.analyze_total > 0
                and not screen._media_state.analyze_running,
                message=lambda: f"the run never finished: {notified!r}",
            )
            state = screen._media_state
            assert state.analyze_failed_ids == ()
            assert (state.analyze_total, state.analyze_done) == (2, 2)
            assert generated == list(kept)
            gone_title = db.get_media_by_id(_backing(gone), include_trash=True)["title"]
            assert notified == [
                (
                    "Analyze skipped 1 selected item that is no longer in the Library "
                    f'("{gone_title}"); it left the selection.',
                    {"severity": "warning", "markup": False},
                )
            ]
            copy = await _wait_for_selector(screen, pilot, "#library-media-analyze-receipt-copy")
            painted = " ".join(_painted(host, copy.region).split())
            assert "analyzed · 2 of 2" in painted and "failed" not in painted, painted
    finally:
        db.close_connection()


async def test_a_dropped_title_with_markup_is_named_literally(tmp_path):
    """Fix round 2 (ADR-067 amendment point 4, "reported per item"): the
    report names an item by its stored title -- read through Trash once no
    page row shows it -- and the title's own brackets reach the toast as
    text (``markup=False``), never as markup.

    RED on 521302b4dd: the notice named no title.
    """
    host, screen, db, notified = _real_host(tmp_path, items=2)
    marked, _, _ = db.add_media_with_keywords(
        title="[b]Q3[/] budget", content="markup title body", media_type="article", keywords=[]
    )
    marked_id = f"local:media:{marked}"
    expected = (
        "Export skipped 1 selected item that is no longer in the Library "
        '("[b]Q3[/] budget"); it left the selection.'
    )
    try:
        # ``run_test`` mounts no toast rack unless asked (Textual's default).
        async with host.run_test(size=SIZE, notifications=True) as pilot:
            await _browse_real(screen, pilot)
            assert marked_id in await _select_real_rows(screen, pilot, 3)
            db.mark_as_trash(int(marked))
            # A later page read (a resume, a page turn) no longer shows it.
            browse = screen._library_media_browse_controller
            browse.request(browse.applied_scope, focus_identity=None)
            await _wait_for_condition(
                pilot,
                lambda: not browse.loading
                and all(str(item["id"]) != marked_id for item in browse.retained_items),
                message="the page read still shows the trashed item",
            )
            (await _wait_for_selector(screen, pilot, "#library-media-export-selected")).press()
            await _wait_for_condition(
                pilot,
                lambda: any(message == expected for message, _k in notified),
                message=lambda: f"no named Export notice: {notified!r}",
            )
            [kwargs] = [k for message, k in notified if message == expected]
            assert kwargs == {"severity": "warning", "markup": False}
            # Shown exactly as the app shows it: the brackets stay text.
            host.notify(expected, **kwargs)
            toast = await _wait_for_selector(screen, pilot, "Toast")
            await pilot.pause()
            assert "[b]Q3[/]" in _painted(host, toast.region)
    finally:
        db.close_connection()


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
