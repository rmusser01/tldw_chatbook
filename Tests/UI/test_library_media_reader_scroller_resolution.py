"""TASK-22500 Task 6: the three scroller lookups must resolve for real.

``_capture_library_media_loaded_progress``, ``_restore_library_media_loaded_progress``,
and ``_scroll_library_media_content_to_line`` in ``library_screen.py`` each do
``self.query_one("#library-media-viewer-content", VerticalScroll)`` inside a
``try/except (NoMatches, QueryError)``. Since Task 5 the body mounted at that id
is a ``LibraryMediaContentBody`` (a plain ``Container``), so that lookup raises
``WrongType`` -- which IS a ``QueryError`` subclass -- and the except swallows
it. The reader then silently loses scroll capture, scroll restore, and match
scrolling: no exception, no log, just a no-op.

The existing unit tests covering the capture/restore sites
(``Tests/UI/test_library_media_reader_flow.py``) call the bound methods on a
``SimpleNamespace`` fake whose ``query_one`` is ``lambda *_args, **_kwargs:
SimpleNamespace(...)`` -- it ignores the expected-type argument entirely, so
it cannot observe a ``WrongType`` regression. That is why two of these three
breakages were invisible to CI.

The tests below instead drive a REAL mounted ``LibraryScreen`` and call the
screen's own (unmocked) ``query_one``. If any of the three sites regresses --
e.g. back to querying ``VerticalScroll`` -- the real ``query_one`` raises
``WrongType``, the site's except swallows it, and the assertions below fail
because the observable effect (a populated capture dict, a moved scroll
offset, an exact wrap-mapped scroll target) never happens.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.UI.test_library_media_reader_flow import (
    _flow_app,
    _row_identity,
    _wait_for_detail_call,
)
from Tests.UI.test_library_media_side_by_side import WIDE_SIZE, _open_media_list
from Tests.UI.test_library_shell import LibraryProductionCSSHarness, _wait_for_condition
from tldw_chatbook.Widgets.Library.library_media_content import LibraryMediaContentBody


def _document(lines: int = 400) -> str:
    """Build a plain-text document of short, non-wrapping lines.

    Copied from ``Tests/UI/test_library_media_reader_match_nav_t22209.py``
    (module-level helper, no shared fixture to import instead).
    """
    return "\n".join(
        f"line {index}: ordinary reading material" for index in range(lines)
    )


def _wrapping_document(
    target_line: int = 40, long_line_length: int = 400, trailing_lines: int = 60
) -> str:
    """Build a document whose first line wraps across several virtual rows.

    ``target_line`` is an ordinary short line, so treating its source-line
    index as a screen row (the pre-Task-6 behavior) lands above where it
    actually renders once line 0 wraps. Line 0 is padded well past any
    plausible content-panel width so it wraps regardless of layout, and
    ``trailing_lines`` pads the document well past the Raw view's
    ``max_visible_rows`` (18) so the view actually has something to scroll
    (a document that fits entirely within the viewport clamps every
    ``scroll_to`` to a no-op).
    """
    lines = ["A" * long_line_length]
    lines.extend(f"filler line {index}" for index in range(1, target_line))
    lines.append(f"line {target_line}: the target line")
    lines.extend(
        f"filler line {index}"
        for index in range(target_line + 1, target_line + trailing_lines)
    )
    return "\n".join(lines)


def _seed_row_document(screen, service, index: int, content: str):
    """Give row ``index``'s backing item ``content`` before it is fetched.

    Copied from ``test_library_media_reader_match_nav_t22209.py``.
    """
    row = screen.query_one(f"#library-media-row-{index}", Button)
    canonical_id, backing_id, title = _row_identity(row)
    source = next(
        item for item in service.media_items if item["id"] == f"media-{backing_id}"
    )
    source["content"] = content
    return canonical_id, backing_id, title


async def _load_row_with_document(screen, pilot, service, index: int, content: str):
    """Seed row ``index`` with ``content`` and open it from the Items list.

    Copied from ``test_library_media_reader_match_nav_t22209.py``.
    """
    canonical_id, backing_id, title = _seed_row_document(
        screen, service, index, content
    )
    screen.query_one(f"#library-media-row-{index}", Button).press()
    await _wait_for_detail_call(service, backing_id)
    service.release(backing_id)
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id == canonical_id,
        message=f"Row {index} never settled its detail.",
    )
    return canonical_id, backing_id, title


async def _open_raw_view_ready(screen, pilot) -> LibraryMediaContentBody:
    """Return the mounted body once its Raw view has a built wrap index.

    Session state settling (what ``_load_row_with_document`` waits for) can
    land a pump or two before the Raw view's own ``on_mount``/``on_resize``
    layout pass gives it a real size and builds ``wrap_index`` -- without
    this, an immediate ``scroll_to`` right after load can be clamped to 0
    against a still-zero ``virtual_size``.
    """
    body = screen.query_one("#library-media-viewer-content", LibraryMediaContentBody)
    await _wait_for_condition(
        pilot,
        lambda: body.raw_view is not None and body.raw_view.wrap_index is not None,
        message="Raw view's wrap index never built (no layout pass yet).",
    )
    await _wait_for_stable_index(pilot, body.raw_view)
    return body


async def _wait_for_stable_index(pilot, raw_view) -> None:
    """Wait until the Raw view's wrap index has settled at its final width.

    The first index is built from the width measured BEFORE the vertical
    scrollbar exists; once it appears, the render width shrinks and the view
    re-indexes (debounced) to converge. A row number captured across that
    rebuild belongs to the old index and can never be reached, which is how
    this file produced an intermittent timeout under load.
    """

    def settled() -> bool:
        painted = raw_view.scrollable_content_region.width or raw_view.size.width
        return raw_view._reindex_timer is None and raw_view._indexed_width == painted

    await _wait_for_condition(
        pilot,
        settled,
        message="Raw view's wrap index never settled at its painted width.",
    )


def _markdown_wrapping_document(
    target_line: int = 40, long_line_length: int = 400, trailing_lines: int = 60
) -> str:
    """Like ``_wrapping_document``, but content-sniffs as markdown.

    ``LibraryMediaContentBody._normalize_mode`` forces every non-markdown
    body into Raw regardless of the requested mode, so a rendered<->raw
    round-trip is meaningless without a document ``is_markdown`` accepts
    (see ``looks_like_markdown_content`` -- an ATX heading is enough). Line
    2, not line 0, is the one padded to wrap; callers still index
    ``target_line`` directly into the RETURNED document.
    """
    lines = ["# Heading", "", "A" * long_line_length]
    lines.extend(f"filler line {index}" for index in range(3, target_line))
    lines.append(f"line {target_line}: the target line")
    lines.extend(
        f"filler line {index}"
        for index in range(target_line + 1, target_line + trailing_lines)
    )
    return "\n".join(lines)


@pytest.mark.asyncio
async def test_match_scroll_moves_the_visible_scroller_after_a_mode_round_trip():
    """FINDING 2 regression: rendered -> raw -> rendered must scroll Rendered again.

    ``body.raw_view`` is a LIFETIME accessor, not a mode check -- once Raw
    mode has been mounted once it stays mounted (and non-``None``) for the
    rest of the body's life, even after the user switches back to Rendered.
    Before this fix, ``_scroll_library_media_content_to_line`` gated on
    ``body.raw_view is not None`` and kept routing every subsequent match
    scroll to the now-HIDDEN raw view, leaving the visible Rendered
    scroller stuck at its rest position -- exactly the round-trip the
    content search placeholder ("Search content (raw text)...") invites.
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)
    target_line = 40

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        # task-31277 shed five rows of Reader chrome, so the reading surface
        # grew by four rows and this fixture's rendered height (30 rows --
        # every filler line joins ONE markdown paragraph) stopped overflowing
        # it: max_scroll_y went to 0 and the visible scroller had nowhere to
        # move. The trailing filler is sized so the document overflows with
        # room to spare; the precondition below fails loudly if it ever
        # stops overflowing again.
        canonical_id, backing_id, _title = _seed_row_document(
            screen,
            service,
            0,
            _markdown_wrapping_document(target_line, trailing_lines=200),
        )
        # task-32234 removed the media-type allowlist (the content sniff
        # decides alone now), so this forcing is inert: nothing this test
        # touches reads the type. The metadata lines it feeds are painted
        # only by the Info tab, and this test never leaves Read. Kept purely
        # so the fixture stays identical to the pre-32234 one.
        source = next(
            item for item in service.media_items if item["id"] == f"media-{backing_id}"
        )
        source["type"] = "plaintext"

        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_id,
            message="Row never settled its detail.",
        )
        assert screen._media_state.content_mode == "rendered", (
            "Fixture must default to Rendered for the round-trip to mean anything."
        )

        # rendered -> raw: builds and mounts the Raw view for the first time.
        await screen._media_controller._set_library_media_content_mode("raw")
        await pilot.pause()
        body = await _open_raw_view_ready(screen, pilot)
        raw_view = body.raw_view
        assert raw_view is not None

        # raw -> rendered: the Raw view stays MOUNTED (lifetime, not mode).
        await screen._media_controller._set_library_media_content_mode("rendered")
        await pilot.pause()
        assert body.active_mode == "rendered"
        assert body.raw_view is raw_view, (
            "raw_view must stay mounted after leaving Raw."
        )

        markdown_scroll = body.scroller
        assert markdown_scroll is not raw_view

        # Move the now-HIDDEN raw view to a known, nonzero offset so a
        # regression that still routes scrolling to it is observable
        # (either it moves again, or the visible scroller never does).
        raw_view.scroll_to(y=37, animate=False, immediate=True)
        await pilot.pause()
        raw_before = raw_view.scroll_offset.y
        assert raw_before > 0, "Fixture scroll did not move -- test setup is broken."
        assert markdown_scroll.scroll_y == 0, "Rendered scroller must start unscrolled."
        assert markdown_scroll.max_scroll_y > 0, (
            "Fixture document no longer overflows the reading surface -- "
            "there is nothing for a match scroll to move."
        )

        screen._media_controller._scroll_library_media_content_to_line(target_line)
        await _wait_for_condition(
            pilot,
            lambda: markdown_scroll.scroll_y > 0,
            message="Visible (Rendered) scroller never moved.",
        )
        assert raw_view.scroll_offset.y == raw_before, (
            "The hidden Raw view must not move -- match scroll must target "
            "the VISIBLE scroller."
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_capture_progress_resolves_the_real_scroller_and_snapshots_its_offset():
    """``_capture_library_media_loaded_progress`` must find the real scroller.

    Scrolls the mounted Raw view for real, then calls the screen's actual
    (unmocked) capture method and asserts the exact offset it recorded. A
    regression to querying ``VerticalScroll`` makes ``query_one`` raise
    ``WrongType``, the capture method returns early, and
    ``_library_media_read_scroll_by_id`` stays empty -- this assertion fails.
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        canonical_id, _backing_id, _title = await _load_row_with_document(
            screen, pilot, service, 0, _document()
        )
        body = await _open_raw_view_ready(screen, pilot)

        body.scroller.scroll_to(y=37, animate=False, immediate=True)
        await pilot.pause()
        assert body.scroller.scroll_y > 0, (
            "Fixture scroll did not move -- test setup is broken."
        )

        screen._media_state.read_scroll_by_id.clear()
        screen._media_controller._capture_library_media_loaded_progress()

        assert screen._media_state.read_scroll_by_id.get(canonical_id) == (
            int(body.scroller.scroll_x),
            int(body.scroller.scroll_y),
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_restore_progress_resolves_the_real_scroller_and_applies_the_saved_offset():
    """``_restore_library_media_loaded_progress`` must scroll the real target.

    Seeds a saved offset directly (mirroring what capture would have
    written) and calls the screen's actual restore method. A regression to
    querying ``VerticalScroll`` makes ``query_one`` raise ``WrongType``, the
    restore method returns before calling ``scroll_to``, and the scroller
    stays at its rest position -- this assertion fails.
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        canonical_id, _backing_id, _title = await _load_row_with_document(
            screen, pilot, service, 0, _document()
        )
        body = await _open_raw_view_ready(screen, pilot)
        assert body.scroller.scroll_y == 0, "Fixture must start unscrolled."

        screen._media_state.read_scroll_by_id[canonical_id] = (0, 41)
        screen._media_controller._restore_library_media_loaded_progress(canonical_id)
        await pilot.pause()

        assert body.scroller.scroll_y == 41


@pytest.mark.asyncio
async def test_match_scroll_resolves_the_real_scroller_and_maps_through_the_wrap_index():
    """``_scroll_library_media_content_to_line`` must land exactly, post-wrap.

    Line 0 of the fixture wraps across several virtual rows, so the target
    line's true virtual row is strictly greater than its source-line index.
    The old code passed the source-line index straight to ``scroll_to(y=...)``
    as if it were already a screen row, which drifts once anything wraps --
    this asserts the scroller lands on the WRAP-INDEX-mapped row, not the
    raw source-line index. A regression to querying ``VerticalScroll`` (or
    to the old raw ``scroll_to(y=line_index)`` call) makes this fail either
    by leaving the scroller un-moved or by landing on the wrong row.
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)
    target_line = 40

    async with host.run_test(size=WIDE_SIZE) as pilot:
        screen = await _open_media_list(host, pilot)
        await _load_row_with_document(
            screen, pilot, service, 0, _wrapping_document(target_line)
        )
        body = await _open_raw_view_ready(screen, pilot)
        raw_view = body.raw_view
        expected_row = raw_view.wrap_index.line_start_row(target_line)
        assert expected_row > target_line, (
            "Fixture line 0 must actually wrap for this check to mean anything "
            f"(expected_row={expected_row}, target_line={target_line})."
        )
        assert expected_row <= raw_view.max_scroll_y, (
            "Fixture must be tall enough for the target row to be reachable "
            f"(expected_row={expected_row}, max_scroll_y={raw_view.max_scroll_y})."
        )

        screen._media_controller._scroll_library_media_content_to_line(target_line)
        # `scroll_to_source_line` calls `scroll_to(..., animate=False)`
        # without `immediate=True`, so Textual defers applying it to the
        # next screen refresh -- poll rather than assume one pump suffices.
        await _wait_for_condition(
            pilot,
            lambda: raw_view.scroll_offset.y == expected_row,
            message=(
                f"Raw view never scrolled to row {expected_row} "
                f"(stuck at {raw_view.scroll_offset.y})."
            ),
        )
        assert raw_view.scroll_offset.y != target_line


async def _open_rendered_body_ready(screen, pilot) -> LibraryMediaContentBody:
    """Return the body once its rendered Markdown has laid out (max scroll > 0).

    Textual's ``Markdown`` widget parses in an executor and mounts its blocks
    in batches, so the rendered scroller's ``max_scroll_y`` stays 0 for a pump
    or two after the reader session settles -- an immediate ``scroll_to`` right
    then clamps to the top. This waits until the body can actually scroll.
    """
    await _wait_for_condition(
        pilot,
        lambda: (
            screen.query_one(
                "#library-media-viewer-content", LibraryMediaContentBody
            ).active_mode
            == "rendered"
            and screen.query_one(
                "#library-media-viewer-content", LibraryMediaContentBody
            ).scroller.max_scroll_y
            > 0
        ),
        message="Rendered Markdown body never laid out (max_scroll_y stayed 0).",
    )
    return screen.query_one("#library-media-viewer-content", LibraryMediaContentBody)


@pytest.mark.asyncio
async def test_read_analysis_read_round_trip_restores_the_rendered_scroll_offset():
    """task-31968: Read -> Analysis -> Read must land back on the saved offset.

    The mode-change restore fires on the viewer's post-recompose hook, while
    the freshly rebuilt Markdown body is still parsing/laying out -- so the
    container's max scroll is 0 and ``scroll_to`` clamps the captured offset to
    the top. Drive the real mode buttons and assert the rebuilt, laid-out
    rendered scroller returns to the captured offset. Before the fix this
    lands at 0 (the position is lost); after it, the restore re-applies once
    the rebuilt body has laid out.
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_media_list(host, pilot)
        canonical_id, backing_id, _title = _seed_row_document(
            screen, service, 0, _markdown_wrapping_document(trailing_lines=200)
        )
        # The fixture's media items are all video/audio/PDF; force this row's
        # type into the markdown allowlist so the content sniff applies and the
        # Reader defaults to the Rendered view (the parse race is Rendered-only).
        source = next(
            item for item in service.media_items if item["id"] == f"media-{backing_id}"
        )
        source["type"] = "plaintext"

        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_id,
            message="Row never settled its detail.",
        )
        assert screen._media_state.content_mode == "rendered", (
            "Fixture must default to Rendered for the round-trip to mean anything."
        )

        body = await _open_rendered_body_ready(screen, pilot)
        body.scroller.scroll_to(y=12, animate=False, immediate=True)
        await pilot.pause()
        target = int(body.scroller.scroll_y)
        assert target > 0, "Fixture scroll did not move -- test setup is broken."

        # Read -> Analysis captures the Read offset; Analysis -> Read restores.
        screen.query_one("#library-media-reader-select-analysis", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.mode == "analysis",
            message="Never switched to Analysis.",
        )
        screen.query_one("#library-media-reader-select-read", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.mode == "read",
            message="Never switched back to Read.",
        )

        # The rebuilt body must lay out AND land back on the captured offset,
        # read from the real (re-queried) scroll container.
        await _wait_for_condition(
            pilot,
            lambda: (
                int(
                    screen.query_one(
                        "#library-media-viewer-content", LibraryMediaContentBody
                    ).scroller.scroll_y
                )
                == target
            ),
            message=(
                "Rendered scroll offset was not restored after the "
                "Read -> Analysis -> Read round-trip."
            ),
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_mode_change_restore_lands_synchronously_on_the_laid_out_body():
    """task-31968: the restore must apply against the current layout at once.

    The mode-change restore fires on the viewer's post-recompose hook, when
    the rebuilt Markdown body may not have laid out yet. A single DEFERRED
    ``scroll_to`` applies a refresh later -- against a body that is still
    parsing then it clamps to the top and never re-applies, so the reader
    loses its place. The fix applies immediately (so it can tell an unlaid
    body, offset clamped short, from a landed one) and re-arms itself until
    the offset lands.

    This pins the half that is deterministic in this harness: called against
    an already laid-out rendered scroller, the restore lands the saved offset
    SYNCHRONOUSLY, with no intervening refresh. The deferred-only restore
    (``scroll_to`` without ``immediate=True``) leaves the scroller at rest at
    this point, so this reads 0 and fails. (The full sub-frame parse race is
    collapsed by ``pilot.pause`` and is not reproducible end-to-end here --
    see the round-trip test above, a regression guard, and the task notes.)
    """
    app, service = _flow_app(count=4)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_media_list(host, pilot)
        canonical_id, backing_id, _title = _seed_row_document(
            screen, service, 0, _markdown_wrapping_document(trailing_lines=200)
        )
        source = next(
            item for item in service.media_items if item["id"] == f"media-{backing_id}"
        )
        source["type"] = "plaintext"
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_detail_call(service, backing_id)
        service.release(backing_id)
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.reader_session.loaded_id == canonical_id,
            message="Row never settled its detail.",
        )
        body = await _open_rendered_body_ready(screen, pilot)
        body.scroller.scroll_to(y=0, animate=False, immediate=True)
        await pilot.pause()
        assert int(body.scroller.scroll_y) == 0, "Fixture must start unscrolled."
        assert body.scroller.max_scroll_y >= 14, (
            "Fixture must overflow the reading surface for the offset to land."
        )

        screen._media_state.read_scroll_by_id[canonical_id] = (0, 14)
        screen._media_controller._restore_library_media_loaded_progress(canonical_id)
        # No pause: the fix applies against the laid-out scroller immediately;
        # the deferred-only restore would still read 0 here.
        assert int(body.scroller.scroll_y) == 14
