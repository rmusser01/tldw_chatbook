"""Library media Trash view (task-4025): widget, handlers, restore seam.

The Trash view is the third ``_library_media_view`` value of the Browse ▸
Media canvas. These tests mirror ``test_library_multiselect_media.py``'s
structure: pilot tests for the canvas widget's rendered DOM, plain handler
tests over a SimpleNamespace fake, and real-DB tests (file-backed
``MediaDatabase``, never ``:memory:`` -- the restore worker hops threads via
``isolate_in_worker=True``) for the restore path, including a chunked item.
"""

import asyncio
import dataclasses
import threading
import types
from types import SimpleNamespace

import pytest

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.library_media_rows import summary_row
from textual.color import Color
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Media import LocalMediaReadingService, MediaReadingScopeService
from tldw_chatbook.UI.Library_Modules.library_media_controller import (
    LibraryMediaController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Library.library_media_state import (
    LIBRARY_MEDIA_TRASH_EMPTY_COPY,
    LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_EMPTY_TOOLTIP,
    LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_ERROR_TOOLTIP,
    LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_LOADING_TOOLTIP,
    LIBRARY_MEDIA_TRASH_RESTORE_TOOLTIP,
    MediaBrowseScope,
    MediaTrashBrowseState,
    MediaTrashMutationTarget,
    MediaTrashScope,
    apply_media_trash_result,
    begin_media_trash_mutation,
    begin_media_trash_request,
    build_media_trash_result,
    build_library_media_trash_state,
    commit_media_trash_mutation,
    media_trash_age_copy,
    fail_media_trash_mutation,
    fail_media_trash_request,
)
from tldw_chatbook.Library.library_pager_state import build_library_pager_display
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_MEDIA
from tldw_chatbook.Widgets.Library.library_media_trash_canvas import (
    LibraryMediaTrashCanvas,
)
from tldw_chatbook.UI.Library_Modules.library_media_trash_browse_controller import (
    LibraryMediaTrashBrowseController,
    MediaTrashMutationClaim,
)
from tldw_chatbook.css.Themes.themes import _FOCUS_SHIFT, _contrast_ratio


def _canonical_trash_items(count: int = 45) -> list[dict[str, object]]:
    return [
        {
            "id": f"local:media:{index}",
            "backing_media_id": index,
            "title": f"Trash {index:02d}",
            "media_type": "audio" if index % 2 else "video",
            "trash_date": f"2026-08-{(index % 28) + 1:02d}T00:00:00+00:00",
        }
        for index in range(1, count + 1)
    ]


# A held call gives up after this long. Every test releases it by hand, so this
# only ends a stuck run; it must outlast the 15 s waits a loaded machine needs.
_GATE_SECONDS = 60.0


class _MountedTrashFeed:
    """Production-shaped exact Trash source with deterministic gates/failures."""

    def __init__(
        self,
        items: list[dict[str, object]],
        *,
        fail_counts: dict[tuple[str, int], int] | None = None,
        gate_first: bool = False,
    ) -> None:
        self.items = items
        self.calls: list[dict[str, object]] = []
        self.fail_counts = dict(fail_counts or {})
        self.entered = threading.Event()
        self.release = threading.Event()
        if not gate_first:
            self.release.set()

    async def list_library_media_trash(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(dict(kwargs))
        if len(self.calls) == 1:
            self.entered.set()
            await asyncio.to_thread(self.release.wait, _GATE_SECONDS)
        query = str(kwargs.get("query") or "")
        offset = int(kwargs["offset"])
        key = (query, offset)
        remaining_failures = self.fail_counts.get(key, 0)
        if remaining_failures:
            self.fail_counts[key] = remaining_failures - 1
            raise RuntimeError("private-mounted-trash-failure")
        media_type = kwargs.get("media_type")
        rows = [
            item
            for item in self.items
            if query.casefold() in str(item["title"]).casefold()
            and (media_type is None or item["media_type"] == media_type)
        ]
        limit = int(kwargs["limit"])
        return {
            "items": [dict(item) for item in rows[offset : offset + limit]],
            "total": len(rows),
            "limit": limit,
            "offset": offset,
            "types": sorted(
                {
                    str(item["media_type"])
                    for item in self.items
                    if item["media_type"] is not None
                }
            ),
        }

    def install(self, service: object) -> None:
        async def _list_library_media_trash(_service: object, **kwargs: object):
            return await self.list_library_media_trash(**kwargs)

        service.list_library_media_trash = types.MethodType(  # type: ignore[attr-defined]
            _list_library_media_trash,
            service,
        )


# ---------------------------------------------------------------------------
# Canvas widget pilot tests
# ---------------------------------------------------------------------------


def _trash_state(**kwargs):
    records = kwargs.pop(
        "records",
        [
            {
                "id": "11",
                "title": "First trashed",
                "type": "pdf",
                "trash_date": "2026-08-11T11:00:00+00:00",
            },
            {"id": "12", "title": "Second trashed", "type": "video"},
        ],
    )
    kwargs.setdefault("total", len(records or ()))
    return build_library_media_trash_state(records, **kwargs)


class _TrashCanvasApp(ConsolidatedCSSApp):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, state, **presentation):
        super().__init__()
        self._state = state
        self._presentation = presentation

    def compose(self):
        yield LibraryMediaTrashCanvas(
            canvas=self._state,
            **self._presentation,
            id="library-media-trash-canvas",
        )


@pytest.mark.asyncio
async def test_trash_canvas_renders_heading_rows_and_enabled_restore():
    app = _TrashCanvasApp(_trash_state())
    async with app.run_test() as pilot:
        await pilot.pause()
        title = app.query_one("#library-media-trash-title", Static)
        assert "Trash (2)" in str(title.render())
        assert app.query_one("#library-media-trash-back", Button)
        rows = list(app.query(".library-media-trash-row"))
        assert len(rows) == 2
        # Selected-row grammar: leading "▸ " on the auto-selected first row.
        assert str(rows[0].label).startswith("▸ First trashed")
        assert str(rows[1].label).startswith("  Second trashed")
        restore = app.query_one("#library-media-trash-restore", Button)
        assert restore.disabled is False
        assert str(restore.label) == "Restore"
        assert restore.tooltip == LIBRARY_MEDIA_TRASH_RESTORE_TOOLTIP


@pytest.mark.asyncio
async def test_media_trash_permanent_confirmation_disambiguates_full_long_title():
    """Duplicate truncated rows still expose one complete captured identity."""
    shared_prefix = "A" * 140
    full_title = f"{shared_prefix} selected tail"
    other_title = f"{shared_prefix} other tail"
    records = [
        {
            "id": "local:media:11",
            "title": full_title,
            "type": "video",
            "trash_date": "2026-08-11T11:00:00+00:00",
        },
        {
            "id": "local:media:12",
            "title": other_title,
            "type": "video",
            "trash_date": "2026-08-12T12:00:00+00:00",
        },
    ]
    state = _trash_state(records=records, selected_id="local:media:11")
    target = MediaTrashMutationTarget(
        stable_id="local:media:11",
        backing_media_id=11,
        title=full_title,
        media_type="video",
        trash_date="2026-08-11T11:00:00+00:00",
        page_index=0,
    )
    app = _TrashCanvasApp(state, confirmation_target=target)

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        row_labels = [str(row.label) for row in app.query(".library-media-trash-row")]
        assert full_title not in row_labels[0]
        assert other_title not in row_labels[1]
        assert row_labels[0].splitlines()[0].endswith("...")
        assert row_labels[1].splitlines()[0].endswith("...")

        details = app.query_one(
            "#library-media-trash-delete-confirm-details", VerticalScroll
        )
        assert 0 < details.region.height <= 2
        assert (
            app.query_one(
                "#library-media-trash-delete-confirm-title", Static
            ).renderable
            == full_title
        )
        assert (
            app.query_one("#library-media-trash-delete-confirm-type", Static).renderable
            == "video"
        )
        # task-31635 item 2: the row's own relative phrasing, with the exact
        # stamp on the tooltip.
        time_identity = app.query_one(
            "#library-media-trash-delete-confirm-time", Static
        )
        assert time_identity.renderable == media_trash_age_copy(
            "2026-08-11T11:00:00+00:00"
        )
        assert str(time_identity.renderable).startswith("trashed ")
        assert time_identity.tooltip == "2026-08-11T11:00:00+00:00"
        assert not app.query("#library-media-trash-restore")
        assert not app.query("#library-media-trash-delete")
        assert app.query_one("#library-media-trash-delete-cancel", Button)
        assert app.query_one("#library-media-trash-delete-confirm", Button)


@pytest.mark.asyncio
async def test_media_trash_permanent_confirmation_names_missing_identity_fields():
    state = _trash_state(
        records=[
            {
                "id": "local:media:11",
                "title": "Untyped",
                "type": None,
                "trash_date": None,
            }
        ],
        selected_id="local:media:11",
    )
    target = MediaTrashMutationTarget(
        stable_id="local:media:11",
        backing_media_id=11,
        title="Untyped",
        media_type=None,
        trash_date=None,
        page_index=0,
    )
    app = _TrashCanvasApp(state, confirmation_target=target)

    async with app.run_test() as pilot:
        await pilot.pause()
        assert (
            app.query_one("#library-media-trash-delete-confirm-type", Static).renderable
            == "Unknown type"
        )
        assert (
            app.query_one("#library-media-trash-delete-confirm-time", Static).renderable
            == "Unknown deletion time"
        )


class _AppCSSTrashCanvasApp(ConsolidatedCSSApp):
    """Trash canvas under the FULL app CSS tier (bundle + split sheets), not
    just the widget-default sheets ``_TrashCanvasApp`` loads -- the danger role
    on ``#library-media-trash-delete-confirm`` lives in the agentic-library
    split, so it only resolves when those sheets are registered."""

    def __init__(self, state, **presentation):
        super().__init__(css_path=[str(path) for path in APP_STYLESHEETS])
        self._state = state
        self._presentation = presentation

    def compose(self):
        yield LibraryMediaTrashCanvas(
            canvas=self._state,
            **self._presentation,
            id="library-media-trash-canvas",
        )


@pytest.mark.parametrize("size", [(235, 52), (100, 30)], ids=["wide", "narrow"])
@pytest.mark.asyncio
async def test_permanent_delete_confirm_is_danger_marked_and_separated(size):
    """task-31980 (critique #6 P2): the destructive commit must not share the
    neutral body palette one cell from a fully-styled Cancel. It carries the
    theme's readable $error role (colour differs from Cancel) and sits at
    least three cells clear of the safe button, at both regimes."""
    state = _trash_state(
        records=[
            {
                "id": "local:media:11",
                "title": "Doomed clip",
                "type": "video",
                "trash_date": "2026-08-11T11:00:00+00:00",
            }
        ],
        selected_id="local:media:11",
    )
    target = MediaTrashMutationTarget(
        stable_id="local:media:11",
        backing_media_id=11,
        title="Doomed clip",
        media_type="video",
        trash_date="2026-08-11T11:00:00+00:00",
        page_index=0,
    )
    app = _AppCSSTrashCanvasApp(state, confirmation_target=target)

    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        cancel = app.query_one("#library-media-trash-delete-cancel", Button)
        confirm = app.query_one("#library-media-trash-delete-confirm", Button)

        # AC#1/#4: the destructive commit's ink is not the neutral Cancel's.
        assert confirm.styles.color is not None
        assert confirm.styles.color != cancel.styles.color, (
            confirm.styles.color,
            cancel.styles.color,
        )
        # AC#2: at least three empty cells stand between them.
        gap = confirm.region.x - cancel.region.right
        assert gap >= 3, (gap, cancel.region, confirm.region)


@pytest.mark.asyncio
async def test_trash_canvas_empty_state_disables_restore_with_reason():
    app = _TrashCanvasApp(_trash_state(records=[], total=0))
    async with app.run_test() as pilot:
        await pilot.pause()
        status = app.query_one("#library-media-trash-status", Static)
        assert LIBRARY_MEDIA_TRASH_EMPTY_COPY in str(status.render())
        restore = app.query_one("#library-media-trash-restore", Button)
        assert restore.disabled is True
        # F-018 + the non-colour disabled marker.
        assert str(restore.label) == "○ Restore"
        assert restore.tooltip == LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_EMPTY_TOOLTIP


@pytest.mark.asyncio
async def test_trash_canvas_loading_state_never_claims_empty():
    app = _TrashCanvasApp(_trash_state(records=None, total=0))
    async with app.run_test() as pilot:
        await pilot.pause()
        status = app.query_one("#library-media-trash-status", Static)
        rendered = str(status.render())
        assert "Loading Trash…" in rendered
        assert LIBRARY_MEDIA_TRASH_EMPTY_COPY not in rendered
        restore = app.query_one("#library-media-trash-restore", Button)
        assert restore.disabled is True
        assert restore.tooltip == LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_LOADING_TOOLTIP


@pytest.mark.asyncio
async def test_trash_canvas_truncation_status_and_notice_render():
    records = [{"id": str(i), "title": f"T{i}", "type": "pdf"} for i in range(3)]
    app = _TrashCanvasApp(
        _trash_state(records=records, total=9, notice="Restored 'A doc'.")
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        status = app.query_one("#library-media-trash-status", Static)
        assert "showing 3 of 9" in str(status.render())
        notice = app.query_one("#library-media-trash-notice", Static)
        assert "Restored 'A doc'." in str(notice.render())
        title = app.query_one("#library-media-trash-title", Static)
        assert "Trash (9)" in str(title.render())


@pytest.mark.asyncio
async def test_trash_canvas_error_state_shows_error_not_empty_copy():
    app = _TrashCanvasApp(
        _trash_state(records=[], total=0, error="Could not load Trash.")
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        status = app.query_one("#library-media-trash-status", Static)
        rendered = str(status.render())
        assert "Could not load Trash." in rendered
        assert LIBRARY_MEDIA_TRASH_EMPTY_COPY not in rendered


@pytest.mark.asyncio
async def test_trash_canvas_error_state_restore_tooltip_names_the_failure():
    """PR-1505 review: with a failed fetch (``canvas.error`` set) the
    disabled Restore's tooltip must state the TRUE blocker -- the load
    failure -- never the empty-trash copy (F-018 accuracy: an unreadable
    Trash is not an empty Trash)."""
    app = _TrashCanvasApp(
        _trash_state(records=[], total=0, error="Could not load Trash.")
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        restore = app.query_one("#library-media-trash-restore", Button)
        assert restore.disabled is True
        assert str(restore.label) == "○ Restore"
        assert restore.tooltip != LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_EMPTY_TOOLTIP
        assert restore.tooltip == LIBRARY_MEDIA_TRASH_RESTORE_DISABLED_ERROR_TOOLTIP


def _fresh_trash_pager(*, page: int = 1, total: int = 45, rows: int = 20):
    return build_library_pager_display(
        applied_page=page,
        requested_page=page,
        page_size=20,
        row_count=rows,
        total=total,
        freshness="fresh",
    )


@pytest.mark.asyncio
async def test_media_trash_render_pager_filter_and_disabled_action_semantics():
    """The bounded canvas names only applied fresh authority and true blockers."""
    records = [
        {
            "id": str(index),
            "title": f"Trashed item {index:02d}",
            "type": "audio",
            "trash_date": "2026-08-10T12:00:00+00:00",
        }
        for index in range(1, 21)
    ]
    app = _TrashCanvasApp(
        _trash_state(records=records, total=45, selected_id=""),
        pager=_fresh_trash_pager(),
        types=("audio", "video"),
        query_draft="unapplied draft",
        applied_scope_label="",
        applied_type=None,
        type_choices_visible=False,
        action_disabled_reason="Select a Trash item first.",
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        title = app.query_one("#library-media-trash-title", Static)
        assert str(title.renderable) == "Local Trash · 45 items"
        assert app.query_one("#library-media-trash-search", Input).value == (
            "unapplied draft"
        )
        assert (
            str(app.query_one("#library-media-trash-range", Static).renderable)
            == "1-20 of 45"
        )
        assert (
            str(app.query_one("#library-media-trash-page", Static).renderable)
            == "Page 1 of 3"
        )
        previous = app.query_one("#library-media-trash-previous", Button)
        next_button = app.query_one("#library-media-trash-next", Button)
        assert previous.disabled is True
        assert previous.tooltip == "Already on the first page."
        assert next_button.disabled is False
        assert list(app.query(".library-media-trash-row"))[0].region.height == 2
        assert len(list(app.query(".library-media-trash-row"))) == 20
        trash_list = app.query_one("#library-media-trash-list")
        assert str(trash_list.styles.overflow_x) == "hidden"

        for selector in (
            "#library-media-trash-restore",
            "#library-media-trash-delete",
        ):
            action = app.query_one(selector, Button)
            assert action.disabled is True
            assert str(action.label).startswith("○ ")
            assert action.tooltip == "Select a Trash item first."


@pytest.mark.asyncio
async def test_media_trash_type_filter_uses_one_bounded_complete_facet_chooser():
    """Sixty complete-source facets stay in one scrollable keyboard chooser."""
    types = tuple(f"type-{index:02d}" for index in range(60))
    app = _TrashCanvasApp(
        _trash_state(),
        pager=build_library_pager_display(
            applied_page=1,
            requested_page=1,
            page_size=20,
            row_count=2,
            total=2,
            freshness="fresh",
        ),
        types=types,
        query_draft="",
        applied_scope_label="Type: type-59",
        applied_type="type-59",
        type_choices_visible=True,
        action_disabled_reason="",
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        assert not app.query("#library-media-trash-type-filter")
        chooser = app.query_one("#library-media-trash-type-choices", OptionList)
        assert chooser.option_count == 61
        assert not app.query("#library-media-trash-type-choices Button")
        assert str(chooser.get_option_at_index(0).prompt) == "All types"
        assert str(chooser.get_option_at_index(60).prompt) == "█ ✓ type-59"
        chooser.focus()
        await pilot.press("end")
        await pilot.pause()
        assert chooser.highlighted == 60
        assert "type-59" in _compositor_text(app.export_screenshot(simplify=True))


@pytest.mark.parametrize("size", [(235, 52), (100, 30)], ids=["wide", "narrow"])
@pytest.mark.asyncio
async def test_media_trash_type_chooser_paints_its_option_and_its_focus(size):
    """task-32293: the one painted row names the option and shows the focus.

    The app-wide ``*:focus`` outline used to cover the row with a border
    line. The ``█`` cursor is painted with or without focus, so the row's
    background has to change for a keyboard user to see where they are.
    """
    app = _AppCSSTrashCanvasApp(
        _trash_state(),
        pager=_fresh_trash_pager(),
        types=("audio", "video"),
        type_choices_visible=True,
    )

    async with app.run_test(size=size) as pilot:
        chooser = app.query_one("#library-media-trash-type-choices", OptionList)

        def painted_row():
            """The chooser's painted text and the background behind its name."""
            region = chooser.region
            assert region.height == 1
            strip = app.screen._compositor.render_strips()[region.y]
            row = strip.crop(region.x, region.right)
            background = next(
                segment.style.bgcolor for segment in row if segment.text.strip("█ ")
            )
            return row.text.rstrip(), Color.from_rich_color(background)

        app.query_one("#library-media-trash-back", Button).focus()
        await pilot.pause()
        text, blurred = painted_row()
        assert text == "█ ✓ All types"

        chooser.focus()
        await pilot.pause()
        text, focused = painted_row()
        assert text == "█ ✓ All types"
        assert _contrast_ratio(focused, blurred) >= _FOCUS_SHIFT, (focused, blurred)

        await pilot.press("down")
        await pilot.pause()
        assert painted_row()[0] == "█ audio"
        assert [str(option.prompt) for option in chooser.options] == [
            "✓ All types",
            "█ audio",
            "video",
        ]


@pytest.mark.asyncio
async def test_media_trash_type_chooser_keeps_long_types_on_its_one_row():
    """task-32293: a type wider than the chooser is cut short, not wrapped.

    Type names are free text. A wrapped one showed only the ``█`` cursor, or
    the end of the name, because the chooser is one row tall. 32 columns is
    the narrowest the Library's Items pane gets.
    """
    types = ("interview transcripts from the archive", "x" * 60)
    app = _AppCSSTrashCanvasApp(
        _trash_state(),
        pager=_fresh_trash_pager(),
        types=types,
        type_choices_visible=True,
    )

    async with app.run_test(size=(32, 30)) as pilot:
        chooser = app.query_one("#library-media-trash-type-choices", OptionList)
        chooser.focus()

        for key, prompt in (
            ("down", f"█ {types[0]}"),
            ("down", f"█ {types[1]}"),
            ("up", f"█ {types[0]}"),
        ):
            await pilot.press(key)
            await pilot.pause()
            region = chooser.region
            strip = app.screen._compositor.render_strips()[region.y]
            painted = strip.crop(region.x, region.right).text.rstrip()
            assert painted.endswith("…"), painted
            assert prompt.startswith(painted[:-1]) and len(painted) > 20, painted


# ---------------------------------------------------------------------------
# Fold reachability (PR-1505 review): with a full page of trashed items the
# list must scroll -- the repo's L3a clipping lesson (LibraryExportCanvas's
# docstring: a plain Vertical canvas clips content past the fold) applies
# here too, and the whole-branch live smoke only ever had ONE trash row, so
# this was never exercised. Measured in the REAL LibraryHarness (real app
# stylesheet, real #library-canvas host) -- a canvas mounted alone in a bare
# App is not measured against the tier that wins live (task-14900's lesson).
# ---------------------------------------------------------------------------


def _forty_trash_items():
    return [
        {
            "id": f"local:media:{index}",
            "backing_media_id": index,
            "title": f"Trashed item {index:02d}",
            "media_type": "document",
            "trash_date": "2026-08-10T12:00:00+00:00",
        }
        for index in range(1, 21)
    ]


def _compositor_text(svg: str) -> str:
    """Rejoin an exported-screenshot SVG's `<text>` nodes into plain text.

    The established compositor-honest idiom (see
    ``test_console_fleet_discoverability._compositor_text``): scroll-clipped
    or off-screen content never becomes a `<text>` node at all, unlike a
    widget's ``.renderable``/``region``, which exist regardless of paint.
    """
    import re
    from html import unescape

    joined = "".join(re.findall(r"<text[^>]*>([^<]*)</text>", svg))
    return unescape(joined).replace("\xa0", " ")


def _first_media_page_settled(screen) -> bool:
    """Whether the first Media page and its types arrived and were painted.

    Each rebuilds the toolbar that holds the Trash button, so a press before
    then can find no button or be lost. ``loading`` alone is still False
    before the page is asked for. The list entry then focuses the first row,
    and an Enter meant for the button would open that row.
    """
    from Tests.UI.test_library_shell import _media_canvas_repainted

    browse = screen._library_media_browse_controller
    return (
        browse.applied_result is not None
        and not browse.loading
        and not browse.facet_loading
        and not screen._library_pending_list_entry_focus
        and _media_canvas_repainted(screen)
        and bool(screen.query("#library-media-trash-open"))
    )


async def _wait_for_first_media_page(screen, pilot) -> None:
    """Wait until the Trash button can be pressed, or say what is stuck."""
    from Tests.UI.test_library_shell import _wait_for_condition

    browse = screen._library_media_browse_controller
    await _wait_for_condition(
        pilot,
        lambda: _first_media_page_settled(screen),
        message=lambda: (
            "The first Media page never settled: "
            f"applied={browse.applied_result is not None} "
            f"loading={browse.loading} facet_loading={browse.facet_loading} "
            f"entry_focus_pending={screen._library_pending_list_entry_focus} "
            f"trash_button={bool(screen.query('#library-media-trash-open'))} "
            f"error={browse.error_copy!r}"
        ),
    )


def _trash_canvas_repainted(screen) -> bool:
    """Whether the Trash canvas is fully mounted with no rebuild of its own left.

    Each Trash state change rebuilds its controls. Until then a query can find
    nothing or a control about to be removed, and focus rests on a pane grip.
    """
    from Tests.UI.test_library_shell import _no_rebuild_owed

    canvas = screen.query_one("#library-media-trash-canvas", LibraryMediaTrashCanvas)
    return (
        canvas.is_mounted
        and not canvas.has_pending_recompose_callback
        and _no_rebuild_owed(canvas)
    )


async def _wait_for_trash_painted(screen, pilot) -> None:
    """Wait until the last Trash state change is on screen."""
    from Tests.UI.test_library_shell import _wait_for_condition

    def stuck() -> str:
        flags = [
            f"mounted={canvas.is_mounted} pruning={canvas._pruning} "
            f"recompose_required={canvas._recompose_required} "
            f"in_flight={canvas.recompose_in_flight} "
            f"callback_pending={canvas.has_pending_recompose_callback}"
            for canvas in screen.query(LibraryMediaTrashCanvas)
        ]
        return f"The Trash canvas never finished its rebuild: {flags}."

    await _wait_for_condition(
        pilot, lambda: _trash_canvas_repainted(screen), message=stuck
    )


async def _wait_for_trash_status(screen, pilot, expected: str) -> None:
    """Wait until the rebuilt Trash canvas shows ``expected`` as its status."""
    from Tests.UI.test_library_shell import _wait_for_condition

    def shown() -> list[str]:
        return [
            str(status.renderable)
            for status in screen.query("#library-media-trash-status").results(Static)
        ]

    await _wait_for_condition(
        pilot,
        lambda: _trash_canvas_repainted(screen) and shown() == [expected],
        message=lambda: f"Trash status never read {expected!r}: {shown()}.",
    )


async def _wait_for_trash_focus(screen, pilot, widget_id: str) -> None:
    """Wait until the rebuilt Trash canvas has focus on ``widget_id``.

    Focus passes through a pane grip during a rebuild; one that stays there is
    a failure, and the message says so.
    """
    from Tests.UI.test_library_shell import _wait_for_condition

    await _wait_for_condition(
        pilot,
        lambda: (
            _trash_canvas_repainted(screen)
            and screen.focused is screen.query_one(f"#{widget_id}")
        ),
        message=lambda: (
            f"Trash focus never reached {widget_id}: it is on {screen.focused!r}."
        ),
    )


async def _open_media_trash_with_items(host, pilot, trash_items):
    """Drive the real screen into the Trash view over a seeded trash page."""
    from Tests.UI.test_library_shell import (
        _active_library_screen,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)

    feed = _MountedTrashFeed(list(trash_items))
    feed.install(host.app_instance.media_reading_scope_service)

    await _wait_for_selector(screen, pilot, "#library-row-browse-media")
    screen.query_one("#library-row-browse-media").press()
    await _wait_for_first_media_page(screen, pilot)
    screen.query_one("#library-media-trash-open").press()
    await _wait_for_selector(
        screen, pilot, f"#library-media-trash-row-{len(trash_items) - 1}"
    )
    await pilot.pause()
    return screen


async def _assert_trash_rows_and_restore_reachable(host, pilot):
    screen = await _open_media_trash_with_items(host, pilot, _forty_trash_items())
    trash_list = screen.query_one("#library-media-trash-list")
    restore = screen.query_one("#library-media-trash-restore", Button)
    last_row = screen.query_one("#library-media-trash-row-19", Button)
    screen_height = host.size.height

    # The Restore toolbar stays inside the terminal: 20 two-line rows
    # must not push it below the fold.
    assert restore.region.height > 0
    assert restore.region.y + restore.region.height <= screen_height

    # The list owns the vertical scroll -- its content overflows the pane
    # and the overflow is reachable rather than clipped.
    assert trash_list.max_scroll_y > 0

    # Scroll reachability: after scroll_end the LAST row is actually
    # painted (compositor-honest -- clipped content never paints).
    trash_list.scroll_end(animate=False)
    await pilot.pause()
    await pilot.pause()
    painted = _compositor_text(host.export_screenshot(simplify=True))
    assert "Trashed item 20" in painted

    # Keyboard reachability: from the top, focusing the last row
    # auto-scrolls it into view (Screen.set_focus -> scroll_visible).
    trash_list.scroll_home(animate=False)
    await pilot.pause()
    painted_top = _compositor_text(host.export_screenshot(simplify=True))
    assert "Trashed item 20" not in painted_top
    last_row.focus()
    await pilot.pause()
    await pilot.pause()
    painted = _compositor_text(host.export_screenshot(simplify=True))
    assert "Trashed item 20" in painted


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_trash_page_past_fold_reachable_wide_split_layout():
    """Wide (>= the compact breakpoint) on a 24-row terminal: the full page
    trash page scrolls; the last row and Restore both stay reachable."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _seed_conversations,
        _two_conversations,
        _two_media_items,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, _two_conversations(), media=_two_media_items())
    host = LibraryHarness(app)
    async with host.run_test(size=(170, 24)) as pilot:
        await _assert_trash_rows_and_restore_reachable(host, pilot)


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_trash_page_past_fold_reachable_stacked_layout():
    """Below the breakpoint (the ``library-notes-compact`` stacked regime),
    same 24-row terminal: identical reachability contract."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _seed_conversations,
        _two_conversations,
        _two_media_items,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, _two_conversations(), media=_two_media_items())
    host = LibraryHarness(app)
    async with host.run_test(size=(100, 24)) as pilot:
        await _assert_trash_rows_and_restore_reachable(host, pilot)


# ---------------------------------------------------------------------------
# Exact-page screen lifecycle (task-18918 Task 4). The canvas gains its
# visible filter/pager controls in Task 5; these tests pin the mounted Screen
# authority and real event handlers that those controls consume.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_entry_requests_one_independent_initial_page():
    """Entry ignores normal Media filters and exposes no fabricated result."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _media_canvas_repainted,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            media_row = await _wait_for_selector(
                screen, pilot, "#library-row-browse-media"
            )
            media_row.focus()
            await pilot.press("enter")
            await _wait_for_selector(screen, pilot, "#library-media-trash-open")
            # These are genuine normal-Media scope values. Trash must never
            # inherit them when its independent page owner begins.
            screen._media_controller._request_library_media_type("audio", focus_identity=None)
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._library_media_browse_controller.applied_scope
                    == MediaBrowseScope(media_type="audio")
                ),
                message="Normal Media type scope never applied.",
            )
            screen._media_controller._request_library_media_filter("Interview")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._library_media_browse_controller.applied_scope
                    == MediaBrowseScope(query="Interview", media_type="audio")
                ),
                message="Normal Media query scope never applied.",
            )
            # The scope applies before the page repaints, and the repaint
            # replaces the opener and then moves focus, so an Enter can be
            # lost (TASK-41772). Press the opener of the painted page: the
            # scope line updates in place before the toolbar is rebuilt.
            await _wait_for_condition(
                pilot,
                lambda: "Interview"
                in str(screen.query_one("#library-media-scope-line", Static).renderable)
                and _media_canvas_repainted(screen),
                message="The filtered Media page never painted.",
            )
            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Trash entry request never reached the service.",
            )

            controller = screen._library_media_trash_browse_controller
            assert len(feed.calls) == 1
            assert feed.calls[0] == {
                "mode": "local",
                "query": "",
                "media_type": None,
                "limit": 20,
                "offset": 0,
            }
            assert controller.state.requested_scope == MediaTrashScope()
            assert controller.state.applied_result is None
            assert controller.state.loading is True
            status = await _wait_for_selector(
                screen, pilot, "#library-media-trash-status"
            )
            assert status.renderable == "Loading Trash…"

            feed.release.set()
            await _wait_for_condition(
                pilot,
                lambda: controller.state.applied_result is not None,
                message="Trash entry page never applied.",
            )
            assert len(feed.calls) == 1
            assert controller.state.applied_result.scope == MediaTrashScope()
    finally:
        feed.release.set()


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trash_items", "expected_focus"),
    (
        (_canonical_trash_items(2), "library-media-trash-row-0"),
        ([], "library-media-trash-back"),
    ),
)
async def test_media_trash_focus_initial_success_and_empty_fallback(
    trash_items, expected_focus
):
    """The opening Enter lands on one mounted success/empty recovery target."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(trash_items)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        media_row = screen.query_one("#library-row-browse-media", Button)
        media_row.focus()
        await pilot.press("enter")
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")

        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash success never settled.",
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "id", None) == expected_focus
                and screen.focused is screen.query_one(f"#{expected_focus}", Button)
            ),
            message="Initial Trash focus did not settle on its mounted fallback.",
        )
        assert screen._media_state.view == "trash"
        assert len(feed.calls) == 1


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_media_trash_initial_entry_failure_sets_retry_focus_intent():
    """An initial read failure mounts one Retry and gives it real DOM focus."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), fail_counts={("", 0): 1})
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.error_copy == "Could not load Trash.",
            message="Initial Trash failure never settled.",
        )

        assert len(feed.calls) == 1
        assert controller.state.applied_result is None
        assert controller.state.failed_scope == MediaTrashScope()
        assert screen._media_state.trash_focus_identity == "#library-media-trash-retry"
        status = await _wait_for_selector(screen, pilot, "#library-media-trash-status")
        assert status.renderable == "Could not load Trash · Retry"
        await _wait_for_selector(screen, pilot, "#library-media-trash-retry")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused is screen.query_one("#library-media-trash-retry", Button)
            ),
            message="Initial Trash failure did not focus mounted Retry.",
        )
        assert len(list(screen.query("#library-media-trash-retry"))) == 1
        retry = screen.query_one("#library-media-trash-retry", Button)
        assert screen.focused is retry
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope == MediaTrashScope()
            ),
            message="Keyboard Retry did not apply the initial page.",
        )
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-media-trash-row-0",
            message="Retry success did not settle focus on the mounted first row.",
        )


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_media_trash_focus_falls_back_when_next_becomes_disabled():
    """A real Next Enter lands on Previous when the last page removes Next."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(21))
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )

        await _wait_for_selector(screen, pilot, "#library-media-trash-next")
        await pilot.pause()
        next_button = screen.query_one("#library-media-trash-next", Button)
        assert next_button.disabled is False
        next_button.focus()
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope == MediaTrashScope(page=2)
            ),
            message="Last Trash page never became authoritative.",
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused
                is screen.query_one("#library-media-trash-previous", Button)
            ),
            message="Disabled Next did not fall back to mounted Previous.",
        )
        assert screen.query_one("#library-media-trash-next", Button).disabled is True


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_media_trash_filter_retry_page_and_type_use_applied_scope():
    """Real submitted/chooser events preserve requested/applied separation."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(
        _canonical_trash_items(),
        fail_counts={("failed", 0): 2},
    )
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_selector(screen, pilot, "#library-media-trash-row-1")

        screen.query_one("#library-media-trash-row-1", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: controller.state.selected_id == "local:media:2",
            message="Trash row selection never settled.",
        )

        calls_before_bound = len(feed.calls)
        long_input = Input(id="library-media-trash-search")
        long_event = Input.Submitted(long_input, "x" * 201)
        screen._media_controller.handle_library_media_trash_search_submitted(long_event)
        await pilot.pause()
        assert len(feed.calls) == calls_before_bound
        assert controller.state.applied_result.scope == MediaTrashScope()
        assert controller.state.failed_scope is None
        assert screen._media_state.trash_focus_identity == "#library-media-trash-search"
        await _wait_for_trash_status(
            screen, pilot, "Search is limited to 200 characters."
        )

        failed_input = Input(id="library-media-trash-search")
        screen._media_controller.handle_library_media_trash_search_submitted(
            Input.Submitted(failed_input, "failed")
        )
        await _wait_for_condition(
            pilot,
            lambda: bool(controller.state.error_copy),
            message="Failed Trash filter never exposed Retry state.",
        )
        assert controller.state.selected_id == ""
        assert controller.state.applied_result.scope == MediaTrashScope()
        assert controller.state.requested_scope == MediaTrashScope(query="failed")
        await _wait_for_trash_status(
            screen, pilot, "Filter not applied — showing All Trash · Retry"
        )

        # Validation remains a Search-owned concern even when a prior
        # failed browse target is still retained for a later Retry.
        calls_before_failed_bound = len(feed.calls)
        screen._media_controller.handle_library_media_trash_search_submitted(
            Input.Submitted(long_input, "y" * 201)
        )
        await pilot.pause()
        assert len(feed.calls) == calls_before_failed_bound
        assert controller.state.failed_scope == MediaTrashScope(query="failed")
        assert screen._media_state.trash_focus_identity == "#library-media-trash-search"
        await _wait_for_trash_status(
            screen, pilot, "Search is limited to 200 characters."
        )

        retry = Button("Retry", id="library-media-trash-retry")
        screen._media_controller.handle_library_media_trash_retry(Button.Pressed(retry))
        await _wait_for_condition(
            pilot,
            lambda: len(feed.calls) == calls_before_bound + 2,
            message="Trash Retry did not repeat the failed target.",
        )
        assert feed.calls[-1]["query"] == "failed"
        assert controller.state.applied_result.scope == MediaTrashScope()

        # After that second failure, Next derives from the visible applied
        # All-Trash page, never the failed query draft.
        next_button = Button("Next", id="library-media-trash-next")
        screen._media_controller.handle_library_media_trash_next(
            Button.Pressed(next_button)
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope == MediaTrashScope(page=2)
            ),
            message="Trash Next did not use the visible applied scope.",
        )
        assert feed.calls[-1]["query"] == ""
        assert feed.calls[-1]["offset"] == 20

        # The bounded chooser event changes only the visible applied scope
        # and clears the current-page selection before dispatch.
        controller.select("local:media:22")
        option_list = OptionList(id="library-media-trash-type-choices")
        option = Option("audio")
        option.choice_value = "audio"
        screen._media_controller.handle_library_media_trash_type_choice(
            OptionList.OptionSelected(option_list, option, 0)
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope
                == MediaTrashScope(media_type="audio")
            ),
            message="Trash type choice never applied page 1.",
        )
        assert controller.state.selected_id == ""


@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.asyncio
async def test_media_trash_filter_type_focus_and_escape_use_real_keyboard_inputs():
    """Search/type intents reacquire current controls; chooser Escape is inert."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )

        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
        search = screen.query_one("#library-media-trash-search", Input)
        search.focus()
        await pilot.press("t", "r", "a", "s", "h", "enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope.query == "trash"
                and not controller.state.loading
            ),
            message="Submitted Trash query never became applied authority.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-search")
        assert (
            screen.query_one("#library-media-trash-scope", Static).renderable
            == "Query: trash"
        )

        calls_before_open = len(feed.calls)
        await pilot.press("tab")
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-type-filter")
        await pilot.press("enter")
        chooser = await _wait_for_selector(
            screen, pilot, "#library-media-trash-type-choices"
        )
        assert isinstance(chooser, OptionList)
        assert len(feed.calls) == calls_before_open
        assert chooser.highlighted == 0
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused
                is screen.query_one("#library-media-trash-type-choices", OptionList)
            ),
            message="Type chooser did not receive mounted focus after paint.",
        )
        chooser = screen.query_one("#library-media-trash-type-choices", OptionList)
        await pilot.press("down", "enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                controller.state.applied_result is not None
                and controller.state.applied_result.scope.media_type == "audio"
            ),
            message="Keyboard type choice never became applied authority.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-type-filter")

        applied_before_escape = controller.state.applied_result.scope
        requested_before_escape = controller.state.requested_scope
        type_filter = screen.query_one("#library-media-trash-type-filter", Button)
        assert screen.focused is type_filter
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-media-trash-type-choices")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused
                is screen.query_one("#library-media-trash-type-choices", OptionList)
            ),
            message="Reopened type chooser did not receive mounted focus.",
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused
                is screen.query_one("#library-media-trash-type-filter", Button)
            ),
            message="Escape did not restore mounted type-filter focus.",
        )
        assert controller.state.applied_result.scope == applied_before_escape
        assert controller.state.requested_scope == requested_before_escape
        assert getattr(screen.focused, "id", None) == (
            "library-media-trash-type-filter"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_type_filter_uses_complete_production_facets():
    """The mounted chooser includes facets absent from the visible page."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    items = [
        {
            "id": f"local:media:{index}",
            "backing_media_id": index,
            "title": f"Facet source {index:02d}",
            "media_type": f"type-{(index - 1) % 60:02d}",
            "trash_date": "2026-08-10T12:00:00+00:00",
        }
        for index in range(1, 81)
    ]
    feed = _MountedTrashFeed(items)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message=lambda: (
                "Complete-facet Trash page never applied: "
                f"calls={feed.calls!r}, state={controller.state!r}."
            ),
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
        assert len(list(screen.query(".library-media-trash-row"))) == 20
        type_filter = await _wait_for_selector(
            screen, pilot, "#library-media-trash-type-filter"
        )
        type_filter.focus()
        await pilot.press("enter")
        chooser = await _wait_for_selector(
            screen, pilot, "#library-media-trash-type-choices"
        )
        assert isinstance(chooser, OptionList)
        assert chooser.option_count == 61
        assert str(chooser.get_option_at_index(60).prompt) == "type-59"
        chooser = screen.query_one("#library-media-trash-type-choices", OptionList)
        chooser.focus()
        await pilot.pause()
        assert screen.focused is chooser
        await pilot.press("end")
        assert chooser.highlighted == 60


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_focus_completion_does_not_steal_newer_tab_intent():
    """A gated page completion yields to a later real keyboard focus choice."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).focus()
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Initial Trash request never reached its gate.",
            )
            # Opening Trash queues a focus move of its own: Back, while there are
            # no rows. Let it land first, or it can take focus from Search.
            await _wait_for_trash_focus(screen, pilot, "library-media-trash-back")
            screen.query_one("#library-media-trash-search", Input).focus()
            await pilot.press("tab")
            await _wait_for_trash_focus(
                screen, pilot, "library-media-trash-type-filter"
            )
            newer_focus = screen.focused

            feed.release.set()
            controller = screen._library_media_trash_browse_controller
            await _wait_for_condition(
                pilot,
                lambda: controller.state.applied_result is not None,
                message="Gated Trash page never applied.",
            )
            await _wait_for_trash_focus(
                screen, pilot, "library-media-trash-type-filter"
            )
            assert getattr(screen.focused, "id", None) == (
                "library-media-trash-type-filter"
            )
            assert screen.focused is screen.query_one(
                "#library-media-trash-type-filter", Button
            )
            assert screen.focused is not newer_focus
    finally:
        feed.release.set()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.parametrize(
    ("moment", "selector"),
    [
        ("before_opening_focus", "#library-media-trash-search"),
        ("after_opening_focus", "#library-media-trash-search"),
        ("before_page_result", "#library-media-trash-search"),
        ("in_page_rebuild", "#library-media-trash-search"),
        ("in_page_rebuild_unhandled", "#library-media-trash-search"),
        ("before_new_request", "#library-media-trash-search"),
        # Loading disables Next, so focus has to wait elsewhere for the result.
        ("before_new_request", "#library-media-trash-next"),
        ("while_loading", "#library-media-trash-type-choices"),
        ("while_loading_fails", "#library-media-trash-type-choices"),
        ("while_loading_fails_reopened", "#library-media-trash-type-filter"),
        ("on_return", "#library-media-trash-search"),
        ("before_opening_focus", "#library-search-input"),
        ("before_page_result", "#library-search-input"),
        ("after_choosing_search", "#library-search-input"),
        ("on_parked_grip", "#library-browse-library-grip"),
    ],
)
async def test_media_trash_app_focus_yields_to_a_move_the_screen_has_not_counted(
    monkeypatch, moment, selector
):
    """The control the user chose keeps focus through Trash's own focus moves.

    The app's move or claim comes before the screen has handled the user's focus
    event (``before_*``, ``after_opening_focus``), or a rebuild removes the
    control the user just chose, with its event handled or not
    (``in_page_rebuild*``). ``on_return`` is the refresh a return to the Library
    makes, which claims no focus of its own. ``while_loading`` opens the type
    chooser before the page it asked for earlier comes back, or fails to;
    ``_reopened`` also closes it, which returns focus to that request's target.
    ``after_choosing_search`` leaves Trash again: the choice made there must not
    bring focus back. ``on_parked_grip`` clicks the grip a rebuild has just
    parked focus on, before the screen handles the parking.
    """
    from textual.events import DescendantFocus

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(21), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)
    moved_to: list[Widget] = []

    try:
        async with host.run_test(size=(235, 52)) as pilot:
            screen = _active_library_screen(host)
            media = screen._media_controller
            trash = screen._library_media_trash_browse_controller
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)

            def user_moves(to: str = selector, *, event_handled: bool = False) -> None:
                """Move focus as a click or Tab does, up to its queued event."""
                target = screen.query_one(to)
                screen._mark_library_notes_user_interaction()
                screen._library_input_focus = target
                screen.set_focus(target)
                assert screen.focused is target
                if event_handled:
                    screen.on_descendant_focus(DescendantFocus(target))
                moved_to.append(target)

            async def settle_with_focus_on(expected: str) -> None:
                await _wait_for_condition(
                    pilot,
                    lambda: f"#{getattr(screen.focused, 'id', None)}" == expected,
                    message=lambda: f"{expected} lacks focus: {screen.focused!r}.",
                )
                for _ in range(5):
                    await pilot.pause(0.05)
                assert screen.focused is screen.query_one(expected)

            after_paint = media._focus_library_media_trash_after_paint
            sync = media._sync_library_media_trash_state

            def forced_after_paint(identity, generation):
                if moment == "before_opening_focus" and not moved_to:
                    user_moves()
                if moment == "after_choosing_search" and not moved_to:
                    user_moves("#library-media-trash-search")
                after_paint(identity, generation)
                if moment == "after_opening_focus" and not moved_to:
                    user_moves()

            def forced_sync(focus_identity):
                in_rebuild = moment.startswith("in_page_rebuild")
                if moment == "before_new_request":
                    due = trash.state.loading and trash.state.applied_result is not None
                else:
                    due = not trash.state.loading and (
                        in_rebuild or moment == "before_page_result"
                    )
                due = due and not moved_to
                if due and not in_rebuild:
                    user_moves()
                sync(focus_identity)
                if due and in_rebuild:
                    user_moves(event_handled=moment == "in_page_rebuild")

            monkeypatch.setattr(
                media, "_focus_library_media_trash_after_paint", forced_after_paint
            )
            monkeypatch.setattr(media, "_sync_library_media_trash_state", forced_sync)
            reset_focus = screen._reset_focus

            def forced_reset(widget, avoiding=None):
                reset_focus(widget, avoiding)
                parked = f"#{getattr(screen.focused, 'id', None)}" == selector
                if moment == "on_parked_grip" and parked and not moved_to:
                    if trash.state.applied_result is not None:
                        user_moves()

            monkeypatch.setattr(screen, "_reset_focus", forced_reset)

            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Initial Trash request never reached its gate.",
            )
            if moment.endswith("_opening_focus"):
                await _wait_for_condition(
                    pilot,
                    lambda: bool(moved_to),
                    message="The app's opening focus move never ran.",
                )
                await pilot.press("d", "r", "a", "f", "t")
                await pilot.pause()
                assert screen.focused is moved_to[0]
                assert moved_to[0].value == "draft"
            elif moment == "after_choosing_search":
                await _wait_for_condition(
                    pilot,
                    lambda: bool(moved_to),
                    message="The app's opening focus move never ran.",
                )
                await settle_with_focus_on("#library-media-trash-search")
                user_moves()
                await pilot.pause()
            else:
                await settle_with_focus_on("#library-media-trash-back")

            feed.release.set()
            loading_moment = moment.startswith("while_loading")
            if moment in ("before_new_request", "on_return") or loading_moment:
                await settle_with_focus_on("#library-media-trash-row-0")
                feed.calls.clear()
                feed.entered.clear()
                feed.release.clear()
                feed.fail_counts[("", 0)] = int("_fails" in moment)
                reopened = moment.endswith("_reopened")
                target = selector if reopened else "#library-media-trash-back"
                if moment == "on_return":
                    user_moves()
                    await pilot.pause()
                    trash.request(
                        MediaTrashScope(), origin="entry", focus_identity=None
                    )
                else:
                    trash.retry(focus_identity=target)
                if loading_moment:
                    await settle_with_focus_on(target)
                    user_moves("#library-media-trash-type-filter")
                    await pilot.press("enter")
                    await settle_with_focus_on("#library-media-trash-type-choices")
                if reopened:
                    await pilot.press("escape")
                    await settle_with_focus_on(selector)
                await _wait_for_condition(
                    pilot,
                    lambda: (
                        feed.entered.is_set()
                        and bool(screen.query(selector))
                        and screen.query_one(selector) is not moved_to[0]
                    ),
                    message="The new request never rebuilt Trash.",
                )
                for _ in range(5):
                    await pilot.pause(0.05)
                feed.release.set()
            await _wait_for_condition(
                pilot,
                lambda: (
                    bool(moved_to)
                    and not trash.state.loading
                    and bool(screen.query("#library-media-trash-row-0"))
                ),
                message="The page result never rebuilt Trash.",
            )
            await settle_with_focus_on(selector)
            if "_fails" in moment:
                assert screen.query("#library-media-trash-retry")
            if moment == "while_loading_fails":
                await pilot.press("escape")
                await settle_with_focus_on("#library-media-trash-type-filter")
    finally:
        feed.release.set()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_app_focus_does_not_yield_to_its_own_earlier_move(
    monkeypatch,
):
    """A control the app itself just focused does not block the first row."""
    from Tests.UI.test_library_shell import (
        _active_library_screen,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    host = _trash_production_host()
    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        media = screen._media_controller
        await _wait_for_library_shell(screen, pilot)
        _MountedTrashFeed(_one_trash_item()).install(
            host.app_instance.media_reading_scope_service
        )
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        after_paint = media._focus_library_media_trash_after_paint
        forced: list[bool] = []

        def forced_after_paint(identity, generation):
            if not forced and screen.query("#library-media-trash-row-0"):
                forced.append(True)
                back = screen.query_one("#library-media-trash-back", Button)
                screen._library_notes_programmatic_focus_target = back
                screen.set_focus(back)
            after_paint(identity, generation)

        monkeypatch.setattr(
            media, "_focus_library_media_trash_after_paint", forced_after_paint
        )
        # As the click or key that opens Trash does; a move counts only then.
        screen._mark_library_notes_user_interaction()
        screen.query_one("#library-media-trash-open", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                bool(forced)
                and getattr(screen.focused, "id", None) == "library-media-trash-row-0"
            ),
            message=lambda: f"The first row never took focus: {screen.focused!r}.",
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.parametrize("action", ["delete", "restore"])
@pytest.mark.parametrize("succeeds", [True, False])
async def test_media_trash_finished_action_leaves_focus_where_the_user_went(
    action, succeeds
):
    """A delete or restore that ends while the user types elsewhere takes no focus."""
    from Tests.UI.test_library_shell import (
        _active_library_screen,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    host = _trash_production_host()
    service = host.app_instance.media_reading_scope_service
    feed = _MountedTrashFeed(_canonical_trash_items(3))
    feed.install(service)
    started, release = threading.Event(), threading.Event()

    async def finish(_service, *, mode, media_id, **_kwargs):
        started.set()
        await asyncio.to_thread(release.wait, 10.0)
        if not succeeds:
            return None
        item = next(i for i in feed.items if i["backing_media_id"] == media_id)
        feed.items.remove(item)
        if action == "delete":
            return {"ok": True, "media_id": media_id}
        return {
            "id": media_id,
            "title": item["title"],
            "type": item["media_type"],
            "deleted": 0,
            "is_trash": 0,
            "last_modified": "2026-08-30T00:00:00+00:00",
        }

    finisher = types.MethodType(finish, service)
    service.permanently_delete_media_item = service.restore_media_item = finisher
    try:
        async with host.run_test(size=(235, 52)) as pilot:
            screen = _active_library_screen(host)
            trash = screen._library_media_trash_browse_controller
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_selector(screen, pilot, "#library-media-trash-row-0")
            await pilot.pause()
            screen.query_one(f"#library-media-trash-{action}", Button).press()
            if action == "delete":
                confirm = "#library-media-trash-delete-confirm"
                await _wait_for_selector(screen, pilot, confirm)
                await pilot.pause()
                screen.query_one(confirm, Button).press()
            await _wait_for_condition(
                pilot, started.is_set, message=f"The {action} never started."
            )
            await pilot.pause()

            await pilot.click("#library-search-input")
            await pilot.press("d", "r", "a", "f", "t")
            loads = len(feed.calls)
            release.set()
            await _wait_for_condition(
                pilot,
                lambda: (
                    not trash.state.mutation_pending
                    and not trash.state.loading
                    and len(feed.calls) == loads + succeeds
                ),
                message=f"The {action} never finished.",
            )
            for _ in range(5):
                await pilot.pause(0.05)
            await pilot.press("x")
            search = screen.query_one("#library-search-input", Input)
            assert screen.focused is search
            # A restored item changes the rail's counts, which rebuilds the box
            # without its unsubmitted text; the new key must still land there.
            rebuilt = succeeds and action == "restore"
            assert search.value == ("x" if rebuilt else "draftx")
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
@pytest.mark.parametrize("key_action", ["next", "previous"])
async def test_library_pane_keys_move_focus_at_once_as_the_users_own(key_action):
    """F6 and Shift+F6 count like Tab, so no older app move undoes them."""
    from Tests.UI.test_library_shell import (
        _active_library_screen,
        _wait_for_library_shell,
    )

    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen._notes_state.resize_settling = True
        before = screen.focused
        getattr(screen, f"action_focus_{key_action}_workbench_pane")()
        assert screen.focused is not before
        assert screen.focused is screen._library_input_focus
        assert screen._notes_state.resize_settling is False


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_render_retry_matches_recoverable_browse_authority():
    """Retry copy, control, and focus exist only for a retryable browse."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        ordinary = controller.state
        first = ordinary.retained_items[0]
        target = MediaTrashMutationTarget(
            stable_id=str(first["id"]),
            backing_media_id=int(first["backing_media_id"]),
            title=str(first["title"]),
            media_type=str(first["media_type"]),
            trash_date=str(first["trash_date"]),
            page_index=0,
        )

        mutation_error = fail_media_trash_mutation(
            begin_media_trash_mutation(ordinary),
            target,
            copy="Could not restore this media item.",
        )
        controller.state = mutation_error
        screen._media_state.trash_focus_identity = "#library-media-trash-restore"
        screen._media_controller._sync_library_media_trash_state(None)
        await pilot.pause()
        assert (
            screen.query_one("#library-media-trash-status", Static).renderable
            == "Could not restore this media item."
        )
        assert not screen.query("#library-media-trash-retry")
        assert (
            screen._media_state.trash_focus_identity == "#library-media-trash-restore"
        )

        stale_loading = dataclasses.replace(
            ordinary,
            freshness="stale",
            loading=True,
            stale_copy="List may be out of date.",
            selected_id="",
            request_origin="mutation",
            failed_scope=None,
            failed_origin=None,
        )
        controller.state = stale_loading
        screen._media_controller._sync_library_media_trash_state(
            "#library-media-trash-row-0"
        )
        await pilot.pause()
        loading_status = str(
            screen.query_one("#library-media-trash-status", Static).renderable
        )
        assert "Retry" not in loading_status
        assert not screen.query("#library-media-trash-retry")
        assert screen._media_state.trash_focus_identity != "#library-media-trash-retry"

        stale_failure = fail_media_trash_request(
            stale_loading,
            stale_loading.requested_scope,
            copy="List may be out of date.",
        )
        controller.state = stale_failure
        screen._media_controller._sync_library_media_trash_state(
            screen._media_state.trash_focus_identity
        )
        await pilot.pause()
        assert (
            screen.query_one("#library-media-trash-status", Static).renderable
            == "List may be out of date · Retry"
        )
        assert len(list(screen.query("#library-media-trash-retry"))) == 1
        assert screen._media_state.trash_focus_identity == "#library-media-trash-retry"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_filter_draft_survives_background_recompose():
    """A typed, unsubmitted draft survives an unrelated request completion."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            opener = screen.query_one("#library-media-trash-open", Button)
            opener.focus()
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Initial Trash request never reached its gate.",
            )

            # Opening Trash queues a focus move of its own: Back, while there are
            # no rows. Let it land first, or it can take focus from Search.
            await _wait_for_trash_focus(screen, pilot, "library-media-trash-back")
            search_before = screen.query_one("#library-media-trash-search", Input)
            search_before.focus()
            await _wait_for_trash_focus(screen, pilot, "library-media-trash-search")
            # Until the screen has handled this focus change, the page landing may
            # still move focus elsewhere.
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._notes_state.focus_intent_generation
                    != screen._media_state.trash_focus_authority_generation
                ),
                message="The screen never counted Search as the user's choice.",
            )
            await pilot.press("d", "r", "a", "f", "t")
            await _wait_for_condition(
                pilot,
                lambda: (
                    search_before.value == "draft"
                    and screen._media_state.trash_query_draft == "draft"
                ),
                message=lambda: (
                    f"Only {search_before.value!r} was typed: "
                    f"draft={screen._media_state.trash_query_draft!r} "
                    f"attached={search_before.is_attached} "
                    f"focused={screen.focused!r}."
                ),
            )

            feed.release.set()
            controller = screen._library_media_trash_browse_controller
            await _wait_for_condition(
                pilot,
                lambda: controller.state.applied_result is not None,
                message="Background Trash completion never applied.",
            )
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.query_one("#library-media-trash-search", Input)
                    is not search_before
                ),
                message="Trash completion did not mount a current Search input.",
            )
            search_after = screen.query_one("#library-media-trash-search", Input)
            assert search_after.value == "draft"
            assert screen._media_state.trash_query_draft == "draft"
            assert controller.state.applied_result.scope == MediaTrashScope()
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen.focused
                    is screen.query_one("#library-media-trash-search", Input)
                ),
                message="Draft-preserving completion did not restore current Search.",
            )
    finally:
        feed.release.set()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_compact_status_folds_after_two_readable_rows():
    """An overflowing compact status paints two rows plus a clear fold."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._media_state.reader_layout.items_width
                + screen._media_state.reader_layout.reader_width
                > 0
            ),
            message="Compact Media layout never settled.",
        )
        if not screen._media_state.reader_layout.items_open:
            grip = screen.query_one("#library-browse-items-grip", Button)
            grip.focus()
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.reader_layout.items_open,
                message="Compact Items pane never opened.",
            )
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        assert "▼ more status" not in _compositor_text(
            host.export_screenshot(simplify=True)
        )

        long_copy = (
            "Could not load this Trash page. The local source stayed available "
            "but its full recovery detail does not fit in the compact status area."
        )
        controller.state = fail_media_trash_request(
            begin_media_trash_request(
                MediaTrashBrowseState(), MediaTrashScope(), origin="entry"
            ),
            MediaTrashScope(),
            copy=long_copy,
        )
        screen._media_controller._sync_library_media_trash_state(None)
        await pilot.pause()
        await pilot.pause()

        status = screen.query_one("#library-media-trash-status", Static)
        fold = screen.query_one("#library-media-trash-status-fold", Static)
        trash_list = screen.query_one("#library-media-trash-list")
        pager = screen.query_one("#library-media-trash-pager")
        actions = screen.query_one("#library-media-trash-actions")
        items = screen.query_one("#library-canvas")
        assert status.region.height == 2
        assert fold.region.height == 1
        assert fold.region.y == status.region.bottom
        assert fold.tooltip == f"{long_copy.rstrip('.')} · Retry"
        # task-28015: the row list is auto-height under a measured cap, so
        # this retained-nothing error posture takes no space at all instead
        # of holding a blank band above the pager.
        assert not screen.query(".library-media-trash-row")
        assert trash_list.region.height == 0
        assert items.region.contains_region(pager.region)
        assert items.region.contains_region(actions.region)
        painted = _compositor_text(host.export_screenshot(simplify=True))
        assert "▼ more status" in painted


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "click", (None, "before_rebuild", "before_grip_event", "before_restore")
)
async def test_media_trash_search_focus_leaves_only_a_grip_the_user_did_not_choose(
    monkeypatch, click
):
    """A late grip event is Textual's reset; a click on that grip is the user's.

    A click on the old search box, about to be removed, still gets focus back.

    The rebuild removes the focused search box and Textual parks focus on the
    Library grip. The screen's queue is held until the rebuilt canvas has asked
    for its focus back, so the grip's event is handled after the restore guard
    is gone.
    """
    from textual.events import MouseDown

    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        browse = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: browse.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_selector(screen, pilot, "#library-media-trash-search")
        screen.query_one("#library-media-trash-search", Input).focus()
        await pilot.press("t", "r", "a", "s", "h")

        grip = screen.query_one("#library-browse-library-grip")
        media = screen._media_controller
        real_sync = media._sync_library_media_trash_state
        real_intent = media._focus_library_media_trash_intent
        real_restore = media._focus_library_media_trash_after_paint
        restore_asked = asyncio.Event()
        parked_on: list[object] = []
        syncs: list[str] = []
        restores: list[str] = []
        clicked_at: list[int] = []

        def press_mouse_on(widget) -> None:
            assert screen.focused is widget
            x, y = widget.region.center
            screen._forward_event(
                MouseDown(
                    widget, int(x), int(y), 0, 0, 1, False, False, False, int(x), int(y)
                )
            )
            clicked_at.append(screen._notes_state.focus_intent_generation)

        async def hold_screen_queue() -> None:
            await asyncio.wait_for(restore_asked.wait(), 30)
            parked_on.append(screen.focused)
            if click == "before_grip_event":
                press_mouse_on(grip)

        def sync_then_stall(focus_identity) -> None:
            real_sync(focus_identity)
            syncs.append(focus_identity)
            if len(syncs) == 1:
                screen.call_next(hold_screen_queue)
                if click == "before_rebuild":
                    press_mouse_on(screen.query_one("#library-media-trash-search"))

        def intent() -> None:
            real_intent()
            restore_asked.set()

        def restore(identity, generation) -> None:
            if click == "before_restore" and not restores:
                press_mouse_on(grip)
            restores.append(identity)
            real_restore(identity, generation)

        monkeypatch.setattr(media, "_sync_library_media_trash_state", sync_then_stall)
        monkeypatch.setattr(media, "_focus_library_media_trash_intent", intent)
        monkeypatch.setattr(media, "_focus_library_media_trash_after_paint", restore)

        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                browse.state.applied_result.scope.query == "trash"
                and not browse.state.loading
                and restores
            ),
            message=lambda: (
                f"Query applied: {browse.state.applied_result.scope.query!r}; "
                f"focus restores run: {restores}; focus is on {screen.focused!r}."
            ),
        )
        assert parked_on[0] is grip, "The rebuild never parked focus on the grip."
        if click in (None, "before_rebuild"):
            await _wait_for_condition(
                pilot,
                lambda: (
                    getattr(screen.focused, "id", None) == "library-media-trash-search"
                ),
                message=lambda: f"Trash focus stayed on {screen.focused!r}.",
            )
        else:
            for _ in range(5):
                await pilot.pause(0.05)
            assert screen.focused is grip
        if click == "before_grip_event":
            # The late event itself counts as the user's once they clicked.
            assert screen._notes_state.focus_intent_generation > clicked_at[0]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_media_trash_delete_key_takes_focus_off_a_grip_the_user_chose():
    """Sitting on a pane grip does not keep "x" from focusing Cancel."""
    from Tests.UI.test_library_shell import _wait_for_condition

    host = _trash_production_host()
    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        grip = screen.query_one("#library-browse-library-grip")
        screen.query_one("#library-media-trash-back", Button).focus()
        await pilot.press("shift+tab")
        assert screen.focused is grip
        assert screen._library_input_focus is grip

        await pilot.press("x")
        await _wait_for_condition(
            pilot,
            lambda: (
                screen.focused
                is screen.query_one("#library-media-trash-delete-cancel", Button)
            ),
            message=lambda: f"Cancel never took focus: {screen.focused!r}.",
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_focus_recovers_after_suppressed_canvas_sync(monkeypatch):
    """A suppressed sync releases focus authority to a later real Tab."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_selector(screen, pilot, "#library-media-trash-search")
        search = screen.query_one("#library-media-trash-search", Input)
        search.focus()
        await pilot.pause()
        screen._library_notes_programmatic_focus_target = search
        older_generation = screen._notes_state.focus_intent_generation

        with monkeypatch.context() as patch:
            patch.setattr(
                "tldw_chatbook.UI.Library_Modules.library_media_controller._sync_library_canvas",
                lambda *args, **kwargs: False,
            )
            screen._media_controller._sync_library_media_trash_state("#library-media-trash-search")

        assert screen._library_notes_restoring_focus is False
        assert screen._library_notes_programmatic_focus_target is None
        await pilot.press("tab")
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "id", None) == "library-media-trash-type-filter"
            ),
            message="Real Tab did not leave Search after a suppressed sync.",
        )
        assert screen._notes_state.focus_intent_generation > older_generation
        screen._media_controller._focus_library_media_trash_after_paint(
            "#library-media-trash-search", older_generation
        )
        await pilot.pause()
        assert getattr(screen.focused, "id", None) == "library-media-trash-type-filter"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_disabled_browse_controls_name_mutation_interlock():
    """Every conflicting browse control is visibly disabled during mutation."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        failed_scope = MediaTrashScope(query="failed")
        controller.state = fail_media_trash_request(
            begin_media_trash_request(controller.state, failed_scope, origin="search"),
            failed_scope,
            copy="Filter not applied — showing All Trash.",
        )
        screen._media_state.bulk_delete_in_flight = True
        screen._media_controller._sync_library_media_trash_state(None)
        await pilot.pause()

        reason = "Trash is refreshing."
        search = screen.query_one("#library-media-trash-search", Input)
        assert search.disabled is True
        assert search.tooltip == reason
        expected_labels = {
            "#library-media-trash-type-filter": "○ Type: All",
            "#library-media-trash-previous": "○ Previous",
            "#library-media-trash-next": "○ Next",
            "#library-media-trash-retry": "○ Retry",
        }
        for selector, label in expected_labels.items():
            control = screen.query_one(selector, Button)
            assert control.disabled is True
            assert str(control.label) == label
            assert control.tooltip == reason
        screen._media_state.bulk_delete_in_flight = False


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_confirmation_focus_cancel_escape_and_explicit_commit():
    """Cancel owns initial focus and the opener Enter never commits deletion."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(3))
    feed.install(app.media_reading_scope_service)
    permanent_calls = []

    async def permanently_delete(_service, *, mode, media_id):
        permanent_calls.append({"mode": mode, "media_id": media_id})
        feed.items[:] = [
            item for item in feed.items if item["backing_media_id"] != media_id
        ]
        return {"ok": True, "media_id": media_id}

    app.media_reading_scope_service.permanently_delete_media_item = types.MethodType(
        permanently_delete,
        app.media_reading_scope_service,
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")

        delete = screen.query_one("#library-media-trash-delete", Button)
        delete.focus()
        await pilot.press("enter")
        await _wait_for_selector(screen, pilot, "#library-media-trash-delete-cancel")
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "id", None)
                == "library-media-trash-delete-cancel"
            ),
            message="Cancel did not receive initial confirmation focus.",
        )
        assert permanent_calls == []

        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: (
                not screen.query("#library-media-trash-delete-confirmation")
                and getattr(screen.focused, "id", None) == "library-media-trash-delete"
            ),
            message="Escape did not safely cancel and restore opener focus.",
        )
        assert permanent_calls == []

        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: (
                getattr(screen.focused, "id", None)
                == "library-media-trash-delete-cancel"
            ),
            message="Reopened confirmation did not focus Cancel.",
        )
        await pilot.press("tab")
        await _wait_for_trash_focus(
            screen, pilot, "library-media-trash-delete-confirm"
        )
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: len(permanent_calls) == 1,
            message="Later explicit confirmation did not commit.",
        )
        assert permanent_calls == [{"mode": "local", "media_id": 1}]


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_restore_refreshes_normal_page_without_forging_rank():
    """task-31275: Restore refreshes the page it fenced, from the service.

    The original contract here (task-4025) was that the ranked normal-Media
    page is never re-ranked by a guessed insertion -- it was implemented by
    marking the page stale and making the user press Retry. Critique #4
    caught the cost: the app demanded a manual Retry for a change it made
    itself. Ranking is still never forged -- the page is re-read through the
    service, exactly like every other committed Media mutation."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(3))
    feed.install(app.media_reading_scope_service)

    async def restore_item(_service, *, mode, media_id, **_kwargs):
        assert mode == "local"
        restored = next(
            item for item in feed.items if item["backing_media_id"] == media_id
        )
        feed.items[:] = [
            item for item in feed.items if item["backing_media_id"] != media_id
        ]
        return {
            "id": media_id,
            "title": restored["title"],
            "type": restored["media_type"],
            "deleted": 0,
            "is_trash": 0,
            "last_modified": "2026-08-30T00:00:00+00:00",
        }

    app.media_reading_scope_service.restore_media_item = types.MethodType(
        restore_item,
        app.media_reading_scope_service,
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        normal = screen._library_media_browse_controller
        await _wait_for_first_media_page(screen, pilot)
        retained_applied = normal.applied_result
        retained_items = normal.retained_items
        retained_requested_scope = normal.requested_scope
        retained_selected_id = screen._media_state.selected_media_id

        screen.query_one("#library-media-trash-open", Button).press()
        trash = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: trash.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
        screen.query_one("#library-media-trash-restore", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                trash.state.applied_result is not None
                and trash.state.applied_result.total == 2
                and trash.state.freshness == "fresh"
            ),
            message="Authoritative post-Restore Trash page never applied.",
        )

        await _wait_for_condition(
            pilot,
            lambda: normal.freshness == "fresh" and not normal.loading,
            message="Normal Media page never refreshed itself after Restore.",
        )
        # Re-read through the service, never re-ranked in place.
        assert normal.applied_result is not retained_applied
        assert normal.retained_items is not retained_items
        assert normal.retained_items == retained_items
        assert normal.requested_scope == retained_requested_scope
        # A refresh the user never asked for must not move their selection.
        assert screen._media_state.selected_media_id == retained_selected_id
        assert normal.pager.title_count is not None
        assert normal.pager.retry_visible is False
        assert trash.state.freshness == "fresh"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_commit_unknown_blocks_back_but_refresh_can_be_abandoned():
    """Only the irreversible-call phase owns the temporary Back exclusion."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(3))
    commit_entered = threading.Event()
    release_commit = threading.Event()
    refresh_entered = threading.Event()
    release_refresh = threading.Event()
    list_calls = 0

    async def list_trash(_service, **kwargs):
        nonlocal list_calls
        list_calls += 1
        if list_calls > 1:
            refresh_entered.set()
            await asyncio.to_thread(release_refresh.wait, _GATE_SECONDS)
        return await feed.list_library_media_trash(**kwargs)

    async def permanently_delete(_service, *, mode, media_id):
        assert mode == "local"
        commit_entered.set()
        await asyncio.to_thread(release_commit.wait, _GATE_SECONDS)
        feed.items[:] = [
            item for item in feed.items if item["backing_media_id"] != media_id
        ]
        return {"ok": True, "media_id": media_id}

    scope_service = app.media_reading_scope_service
    scope_service.list_library_media_trash = types.MethodType(list_trash, scope_service)
    scope_service.permanently_delete_media_item = types.MethodType(
        permanently_delete, scope_service
    )
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).press()
            controller = screen._library_media_trash_browse_controller
            await _wait_for_condition(
                pilot,
                lambda: controller.state.applied_result is not None,
                message="Initial Trash page never applied.",
            )
            await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
            screen.query_one("#library-media-trash-delete", Button).press()
            await _wait_for_selector(
                screen, pilot, "#library-media-trash-delete-confirm"
            )
            screen.query_one("#library-media-trash-delete-confirm", Button).press()
            await _wait_for_condition(
                pilot,
                commit_entered.is_set,
                message="Permanent delete did not reach its commit gate.",
            )

            assert controller.state.mutation_pending is True
            assert screen._media_state.bulk_delete_in_flight is True
            await _wait_for_trash_status(screen, pilot, "Finishing this action…")
            back = screen.query_one("#library-media-trash-back", Button)
            assert back.disabled is True
            assert back.tooltip == "Finishing this action…"
            assert screen.check_action("library_media_trash_back", ()) is False
            screen._media_controller.action_library_media_trash_back()
            assert screen._media_state.view == "trash"

            release_commit.set()
            await _wait_for_condition(
                pilot,
                refresh_entered.is_set,
                message="Committed delete did not begin its Trash refresh.",
            )
            assert controller.state.mutation_pending is False
            assert controller.state.loading is True
            assert screen._media_state.bulk_delete_in_flight is False
            await _wait_for_trash_painted(screen, pilot)
            back = screen.query_one("#library-media-trash-back", Button)
            assert back.disabled is False
            assert screen.check_action("library_media_trash_back", ()) is True

            await pilot.press("escape")
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.view == "list",
                message="Post-commit refresh could not be abandoned.",
            )
            release_refresh.set()
            await pilot.pause()
            assert screen._media_state.view == "list"
    finally:
        release_commit.set()
        release_refresh.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "error_copy", "expected_focus_id"),
    (
        (
            "restore",
            "Could not restore this media item.",
            "library-media-trash-restore",
        ),
        (
            "permanent-delete",
            "Could not delete this media item permanently.",
            "library-media-trash-delete",
        ),
    ),
    ids=("restore", "permanent-delete"),
)
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_precommit_failure_releases_mounted_controls_without_refresh(
    operation, error_copy, expected_focus_id
):
    """A settled pre-commit failure republishes Trash after releasing its lease."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    service_calls = []

    async def fail_mutation(_service, *, mode, media_id, **_kwargs):
        service_calls.append({"mode": mode, "media_id": media_id})
        raise PermissionError("private policy detail")

    service = app.media_reading_scope_service
    if operation == "restore":
        service.restore_media_item = types.MethodType(fail_mutation, service)
    else:
        service.permanently_delete_media_item = types.MethodType(fail_mutation, service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")

        retained_applied = controller.state.applied_result
        retained_items = controller.state.retained_items
        retained_selected_id = controller.state.selected_id
        assert retained_applied is not None
        assert retained_applied.total == 45
        assert len(feed.calls) == 1

        if operation == "restore":
            action = screen.query_one("#library-media-trash-restore", Button)
            action.focus()
            await pilot.press("enter")
        else:
            action = screen.query_one("#library-media-trash-delete", Button)
            action.focus()
            await pilot.press("enter")
            await _wait_for_selector(
                screen, pilot, "#library-media-trash-delete-confirm"
            )
            await _wait_for_condition(
                pilot,
                lambda: (
                    getattr(screen.focused, "id", None)
                    == "library-media-trash-delete-cancel"
                ),
                message="Permanent-delete confirmation never focused Cancel.",
            )
            await pilot.press("tab")
            await _wait_for_trash_focus(
                screen, pilot, "library-media-trash-delete-confirm"
            )
            await pilot.press("enter")

        def settled_with_enabled_controls() -> bool:
            if (
                controller.state.mutation_pending
                or screen._media_state.bulk_delete_in_flight
                or controller.state.error_copy != error_copy
            ):
                return False
            selectors = (
                "#library-media-trash-restore",
                "#library-media-trash-delete",
                "#library-media-trash-search",
                "#library-media-trash-type-filter",
                "#library-media-trash-next",
            )
            controls = [screen.query_one(selector) for selector in selectors]
            return (
                _trash_canvas_repainted(screen)
                and all(not control.disabled for control in controls)
                and getattr(screen.focused, "id", None) == expected_focus_id
            )

        await _wait_for_condition(
            pilot,
            settled_with_enabled_controls,
            message=(
                f"{operation} failure never republished enabled Trash controls "
                "with recoverable action focus."
            ),
        )

        assert service_calls == [{"mode": "local", "media_id": 1}]
        assert len(feed.calls) == 1
        assert controller.state.applied_result is retained_applied
        assert controller.state.retained_items is retained_items
        assert controller.state.selected_id == retained_selected_id
        assert controller.state.freshness == "fresh"
        assert controller.state.loading is False
        assert controller.state.applied_result.total == 45
        assert (
            screen.query_one("#library-media-trash-status", Static).renderable
            == error_copy
        )
        assert (
            screen.query_one("#library-media-trash-previous", Button).disabled is True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "outcome"),
    (
        ("permanent-delete", {"ok": True, "media_id": 999}),
        ("permanent-delete", {"ok": False, "media_id": 1}),
        ("permanent-delete", {"ok": True}),
        ("permanent-delete", {"ok": True, "media_id": True}),
        ("permanent-delete", ["malformed"]),
        (
            "restore",
            {
                "id": 999,
                "title": "Wrong identity",
                "type": "audio",
                "deleted": 0,
                "is_trash": 0,
            },
        ),
        ("restore", {"ok": False, "media_id": 999}),
        (
            "restore",
            {"id": 1, "title": "Missing state", "type": "audio"},
        ),
        (
            "restore",
            {
                "id": True,
                "title": "Wrong type",
                "type": "audio",
                "deleted": 0,
                "is_trash": 0,
            },
        ),
        ("restore", ["malformed"]),
    ),
)
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_malformed_mutation_results_fail_closed(operation, outcome):
    """Malformed acknowledgements retain truthful fresh action authority."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(1))
    feed.install(app.media_reading_scope_service)
    mutation_calls: list[dict[str, object]] = []

    async def mutate(_service, **kwargs):
        mutation_calls.append(dict(kwargs))
        return outcome

    service = app.media_reading_scope_service
    method_name = (
        "restore_media_item"
        if operation == "restore"
        else "permanently_delete_media_item"
    )
    setattr(service, method_name, types.MethodType(mutate, service))
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_first_media_page(screen, pilot)
        screen.query_one("#library-media-trash-open", Button).press()
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
        retained_applied = controller.state.applied_result
        retained_items = controller.state.retained_items
        retained_selected_id = controller.state.selected_id
        records_before = screen._local_source_records.get("media", ())

        if operation == "restore":
            action_selector = "#library-media-trash-restore"
            expected_error = "Could not restore this media item."
        else:
            action_selector = "#library-media-trash-delete"
            expected_error = "Could not delete this media item permanently."
        screen.query_one(action_selector, Button).focus()
        await pilot.press("enter")
        if operation == "permanent-delete":
            await _wait_for_trash_focus(
                screen, pilot, "library-media-trash-delete-cancel"
            )
            await pilot.press("tab")
            await _wait_for_trash_focus(
                screen, pilot, "library-media-trash-delete-confirm"
            )
            await pilot.press("enter")

        await _wait_for_condition(
            pilot,
            lambda: (
                bool(mutation_calls)
                and not controller.state.mutation_pending
                and not screen._media_state.bulk_delete_in_flight
            ),
            message="Malformed mutation response did not settle.",
        )

        if operation == "restore":
            assert mutation_calls == [
                {
                    "mode": "local",
                    "media_id": 1,
                    "include_content": False,
                    "include_versions": False,
                }
            ]
        else:
            assert mutation_calls == [{"mode": "local", "media_id": 1}]
        assert controller.state.applied_result is retained_applied
        assert controller.state.retained_items is retained_items
        assert controller.state.selected_id == retained_selected_id
        assert controller.state.freshness == "fresh"
        assert controller.state.error_copy == expected_error
        assert controller.state.committed_notice == ""
        assert screen._local_source_records.get("media", ()) is records_before
        assert len(feed.calls) == 1
        await _wait_for_trash_painted(screen, pilot)
        assert not screen.query_one(action_selector, Button).disabled


def test_media_trash_restore_summary_accepts_blank_persisted_type():
    """A committed restore normalizes the schema-valid blank type to None."""
    summary = LibraryMediaController._validated_library_media_trash_restore_summary(
        {
            "id": 7,
            "title": "Restored",
            "type": "   ",
            "deleted": 0,
            "is_trash": 0,
        },
        media_id=7,
    )

    assert summary == {
        "id": 7,
        "title": "Restored",
        "type": None,
        "deleted": 0,
        "is_trash": 0,
    }


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_restore_bounds_request_and_retained_summary():
    """A successful restore never requests or retains unbounded detail."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    restored_id = 41
    trash_item = {
        "id": f"local:media:{restored_id}",
        "backing_media_id": restored_id,
        "title": "Large restored item",
        "media_type": "document",
        "trash_date": "2026-08-30T00:00:00+00:00",
    }
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed([trash_item])
    feed.install(app.media_reading_scope_service)
    restore_calls: list[dict[str, object]] = []

    async def restore(_service, **kwargs):
        restore_calls.append(dict(kwargs))
        feed.items.clear()
        return {
            "id": restored_id,
            "title": "Large restored item",
            "type": "document",
            "deleted": 0,
            "is_trash": 0,
            "content": "private-large-content" * 10_000,
            "versions": [{"content": "private-version-content" * 10_000}],
            "documents": [{"body": "private-document-body" * 10_000}],
        }

    app.media_reading_scope_service.restore_media_item = types.MethodType(
        restore,
        app.media_reading_scope_service,
    )
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        normal = screen._library_media_browse_controller
        await _wait_for_first_media_page(screen, pilot)
        retained_normal_result = normal.applied_result
        retained_normal_items = normal.retained_items
        screen.query_one("#library-media-trash-open", Button).press()
        trash = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: trash.state.applied_result is not None,
            message="Initial Trash page never applied.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
        screen.query_one("#library-media-trash-restore", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: (
                trash.state.applied_result is not None
                and trash.state.applied_result.total == 0
                and trash.state.freshness == "fresh"
            ),
            message="Post-restore Trash page never settled empty.",
        )

        assert restore_calls == [
            {
                "mode": "local",
                "media_id": restored_id,
                "include_content": False,
                "include_versions": False,
            }
        ]
        restored_summaries = tuple(
            record
            for record in screen._local_source_records.get("media", ())
            if screen._source_record_id(record) == str(restored_id)
        )
        assert restored_summaries == (
            {
                "id": restored_id,
                "title": "Large restored item",
                "type": "document",
                "deleted": 0,
                "is_trash": 0,
            },
        )
        assert "private-" not in repr(restored_summaries)
        # task-31275: the fenced page refreshes ITSELF after the app's own
        # restore -- but only through the service, so nothing unbounded from
        # the restore response can reach the retained page either.
        await _wait_for_condition(
            pilot,
            lambda: normal.freshness == "fresh" and not normal.loading,
            message="Normal Media page never refreshed itself after Restore.",
        )
        assert normal.applied_result is not retained_normal_result
        assert normal.retained_items is not retained_normal_items
        assert "private-" not in repr(normal.retained_items)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((160, 50), (120, 35), (100, 30), (80, 24)))
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_geometry_four_sizes_paints_all_fixed_controls(size):
    """All four postures keep the bounded vertical grammar in the Items pane."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryProductionCSSHarness(app)

    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        media_row = screen.query_one("#library-row-browse-media", Button)
        media_row.focus()
        await pilot.press("enter")
        await _wait_for_first_media_page(screen, pilot)
        await _wait_for_condition(
            pilot,
            lambda: (
                screen._media_state.reader_layout.items_width
                + screen._media_state.reader_layout.reader_width
                > 0
            ),
            message="Media reader allocation never settled for geometry inspection.",
        )
        if not screen._media_state.reader_layout.items_open:
            items_grip = screen.query_one("#library-browse-items-grip", Button)
            items_grip.focus()
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._media_state.reader_layout.items_open
                    and screen.query_one("#library-canvas").region.area > 0
                ),
                message="Items pane never opened for compact Trash inspection.",
            )
        await pilot.pause()
        await _wait_for_first_media_page(screen, pilot)
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.state.applied_result is not None,
            message="Trash page never applied for geometry inspection.",
        )

        ordinary = controller.state
        first_item = ordinary.retained_items[0]
        full_confirmation_title = f"{'A' * 140} selected tail"
        confirmation_target = MediaTrashMutationTarget(
            stable_id=str(first_item["id"]),
            backing_media_id=int(first_item["backing_media_id"]),
            title=full_confirmation_title,
            media_type=str(first_item["media_type"]),
            trash_date=str(first_item["trash_date"]),
            page_index=0,
        )
        postures = {
            "ordinary": ordinary,
            "confirmation": dataclasses.replace(
                ordinary,
                selected_id=confirmation_target.stable_id,
                confirmation_target=confirmation_target,
            ),
            "stale": dataclasses.replace(
                ordinary,
                freshness="stale",
                stale_copy="List may be out of date.",
                selected_id="",
                failed_scope=MediaTrashScope(page=2),
                failed_origin="next",
            ),
            "initial-error": fail_media_trash_request(
                begin_media_trash_request(
                    MediaTrashBrowseState(), MediaTrashScope(), origin="entry"
                ),
                MediaTrashScope(),
                copy="Could not load Trash.",
            ),
        }
        for posture, state in postures.items():
            controller.state = state
            screen._media_controller._sync_library_media_trash_state(None)
            await pilot.pause()
            await pilot.pause()

            heading = screen.query_one("#library-media-trash-heading")
            filters = screen.query_one("#library-media-trash-filters")
            status = screen.query_one("#library-media-trash-status")
            trash_list = screen.query_one("#library-media-trash-list")
            pager = screen.query_one("#library-media-trash-pager")
            action_region = screen.query_one(
                "#library-media-trash-delete-confirmation"
                if posture == "confirmation"
                else "#library-media-trash-actions"
            )
            items_pane = screen.query_one("#library-canvas")
            assert (
                heading.region.y
                <= filters.region.y
                <= status.region.y
                <= trash_list.region.y
                <= trash_list.region.bottom
                <= pager.region.y
                < action_region.region.y
            ), (
                f"{posture}: heading={heading.region!r}, "
                f"filters={filters.region!r}, status={status.region!r}, "
                f"list={trash_list.region!r}, pager={pager.region!r}, "
                f"actions={action_region.region!r}, "
                f"layout={screen._media_state.reader_layout!r}, "
                f"items_display={items_pane.display!r}, "
                f"items={items_pane.region!r}, "
                "canvas="
                f"{screen.query_one('#library-media-trash-canvas').region!r}"
            )
            assert status.region.height <= 3
            row_count = len(screen.query(".library-media-trash-row"))
            if row_count:
                assert trash_list.region.height >= (4 if size == (80, 24) else 1)
            else:
                # task-28015: auto height -- a posture with no retained rows
                # holds no blank band.
                assert trash_list.region.height == 0
            previous = screen.query_one("#library-media-trash-previous", Button)
            next_button = screen.query_one("#library-media-trash-next", Button)
            checked_controls = [
                pager,
                action_region,
                previous,
                next_button,
            ]
            if posture == "confirmation":
                details = screen.query_one(
                    "#library-media-trash-delete-confirm-details", VerticalScroll
                )
                title = screen.query_one(
                    "#library-media-trash-delete-confirm-title", Static
                )
                media_type = screen.query_one(
                    "#library-media-trash-delete-confirm-type", Static
                )
                deletion_time = screen.query_one(
                    "#library-media-trash-delete-confirm-time", Static
                )
                cancel = screen.query_one("#library-media-trash-delete-cancel", Button)
                confirm = screen.query_one(
                    "#library-media-trash-delete-confirm", Button
                )
                assert 0 < details.region.height <= 2
                assert title.renderable == full_confirmation_title
                checked_controls.extend(
                    (details, media_type, deletion_time, cancel, confirm)
                )
            else:
                restore = screen.query_one("#library-media-trash-restore", Button)
                delete = screen.query_one("#library-media-trash-delete", Button)
                checked_controls.extend((restore, delete))
            if screen.query("#library-media-trash-retry"):
                checked_controls.append(
                    screen.query_one("#library-media-trash-retry", Button)
                )
            for widget in checked_controls:
                assert items_pane.region.contains_region(widget.region), (
                    f"{posture}: {widget.id}={widget.region!r}, "
                    f"items={items_pane.region!r}"
                )
                hit, _ = screen.get_widget_at(*widget.region.center)
                assert (
                    hit is widget or widget in hit.ancestors or hit in widget.ancestors
                )

            painted = _compositor_text(host.export_screenshot(simplify=True))
            if size == (80, 24):
                # LIB-02: at 80x24 with no item open, Items owns the full stage (80 - 5 - 5).
                assert items_pane.region.width == 70
            assert "Previous" in painted
            assert "Next" in painted
            if screen.query("#library-media-trash-retry"):
                assert "Retry" in painted
            if posture == "confirmation":
                assert "cannot be undone" in painted
                assert confirmation_target.media_type in painted
                # task-31635 item 2: the relative form, not the raw stamp.
                assert media_trash_age_copy(confirmation_target.trash_date) in painted
                assert "Cancel" in painted
                assert "Delete permanently" in painted
            else:
                assert "Restore" in painted
                # task-31635 item 3: the shorter destructive word is what
                # makes the two-cell gap fit this 32-cell pane.
                assert "Delete forever" in painted, (
                    f"{posture}: items={items_pane.region!r}, "
                    f"actions={action_region.region!r}, "
                    f"delete={delete.region!r}, label={str(delete.label)!r}"
                )
            # task-28015: auto height under a measured cap replaced the 1fr
            # that docked Restore ~36 rows below a one-item page; the cap is
            # what keeps a full page's pager and actions on the terminal.
            assert trash_list.styles.height.is_auto
            assert trash_list.styles.min_height.value == 0
            if row_count:
                assert trash_list.styles.max_height is not None
                assert trash_list.region.height <= trash_list.styles.max_height.value
            if posture == "initial-error":
                assert (
                    screen.query_one("#library-media-trash-title", Static).renderable
                    == "Local Trash"
                )
                assert not screen.query_one(
                    "#library-media-trash-page", Static
                ).renderable
            elif posture == "stale":
                assert "List may be out of date" in painted


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_key", ("button", "escape"))
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_back_and_escape_restore_distinct_media_return(exit_key):
    """A Trash round-trip restores Media without consuming Viewer receipt."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    media = [
        {
            "id": f"media-{index}",
            "title": f"Media {index:02d}",
            "type": "video",
            "last_modified": f"2026-08-{(index % 28) + 1:02d}T00:00:00Z",
        }
        for index in range(1, 46)
    ]
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=media)
    feed = _MountedTrashFeed(_canonical_trash_items())
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    async with host.run_test(size=(100, 30)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        controller = screen._library_media_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: controller.applied_scope == MediaBrowseScope(),
            message="Initial Media page never applied.",
        )
        screen._media_controller._request_library_media_page(2, focus_identity=None)
        await _wait_for_condition(
            pilot,
            lambda: controller.applied_scope == MediaBrowseScope(page=2),
            message="Media page 2 never applied.",
        )
        await _wait_for_first_media_page(screen, pilot)
        selected_id = str(controller.retained_items[4]["id"])
        screen._media_state.selected_media_id = selected_id
        row_scroll = screen.query_one("#library-media-row-scroll")
        row_scroll.scroll_to(y=4, animate=False, force=True, immediate=True)
        await pilot.pause()
        scroll_offset = (int(row_scroll.scroll_x), int(row_scroll.scroll_y))
        assert scroll_offset[1] > 0

        viewer_receipt = ("viewer-sentinel", (0, 1))
        screen._media_state.viewer_return = viewer_receipt
        opener = screen.query_one("#library-media-trash-open", Button)
        opener.focus()
        await pilot.press("enter")
        trash_controller = screen._library_media_trash_browse_controller
        await _wait_for_condition(
            pilot,
            lambda: trash_controller.state.applied_result is not None,
            message="Trash page never applied.",
        )
        screen._media_controller._request_library_media_trash_page(
            2, focus_identity="#library-media-trash-next"
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                trash_controller.state.applied_result is not None
                and trash_controller.state.applied_result.scope
                == MediaTrashScope(page=2)
            ),
            message="Independent Trash page 2 never applied.",
        )
        await _wait_for_condition(
            pilot,
            lambda: (
                list(screen.query("#library-media-trash-row-0"))
                and getattr(
                    screen.query_one("#library-media-trash-row-0"),
                    "media_id",
                    "",
                )
                == "local:media:21"
            ),
            message="Independent Trash page 2 never reached the mounted canvas.",
        )
        await _wait_for_trash_focus(screen, pilot, "library-media-trash-next")

        if exit_key == "escape":
            assert screen.check_action("library_media_trash_back", ()) is True
            await pilot.press("escape")
        else:
            back = screen.query_one("#library-media-trash-back", Button)
            back.focus()
            await pilot.pause()
            back.press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.view == "list",
            message=f"Trash {exit_key} exit never reached normal Media.",
        )
        await _wait_for_selector(screen, pilot, "#library-media-canvas")
        await _wait_for_condition(
            pilot,
            lambda: getattr(screen.focused, "id", None) == "library-media-trash-open",
            message="Trash return did not restore toolbar focus.",
        )

        assert controller.applied_scope == MediaBrowseScope(page=2)
        assert screen._media_state.selected_media_id == selected_id
        assert screen._media_state.viewer_return == viewer_receipt
        restored_scroll = screen.query_one("#library-media-row-scroll")
        assert (int(restored_scroll.scroll_x), int(restored_scroll.scroll_y)) == (
            scroll_offset
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_back_generation_fences_late_reactivated_completion():
    """Back invalidation survives a later reactivation of the same subview."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Late Trash request never reached its gate.",
            )
            trash_controller = screen._library_media_trash_browse_controller
            screen._media_controller._exit_library_media_trash()
            await _wait_for_selector(screen, pilot, "#library-media-canvas")

            # Model the same retained Screen becoming Trash-active again before
            # any new request generation starts. Only Back's explicit
            # invalidation can fence the first session in this interval.
            screen._media_state.view = "trash"
            feed.release.set()
            await pilot.pause()
            await pilot.pause()
            screen._media_state.view = "list"

            assert trash_controller.state.applied_result is None
            assert screen.query("#library-media-canvas")
    finally:
        feed.release.set()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_unmount_generation_fences_late_completion():
    """Unmount invalidation rejects a local read even if its route reactivates."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(), gate_first=True)
    feed.install(app.media_reading_scope_service)
    host = LibraryHarness(app)
    invalidated = asyncio.Event()
    release_after_unmount = None

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_condition(
                pilot,
                feed.entered.is_set,
                message="Late Trash request never reached its gate.",
            )
            controller = screen._library_media_trash_browse_controller
            original_invalidate = controller.invalidate

            def invalidate_and_signal():
                generation = original_invalidate()
                invalidated.set()
                return generation

            controller.invalidate = invalidate_and_signal

            async def reactivate_and_release_after_unmount():
                await invalidated.wait()
                # Match the Back inverse: make the retained predicates active
                # again so only the explicit generation fence can reject the
                # first session's completion.
                screen._media_state.view = "trash"
                feed.release.set()
                await asyncio.sleep(0)

            release_after_unmount = asyncio.create_task(
                reactivate_and_release_after_unmount()
            )

        await asyncio.wait_for(release_after_unmount, timeout=2.0)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        assert invalidated.is_set()
        assert controller.state.applied_result is None
    finally:
        feed.release.set()
        if release_after_unmount is not None and not release_after_unmount.done():
            release_after_unmount.cancel()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_unmount_fences_inflight_restore_completion():
    """A detached Trash route releases its interlock without projecting success."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _two_media_items,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    class RestoreGate:
        def __init__(self) -> None:
            self.entered = threading.Event()
            self.release = threading.Event()
            self.calls: list[dict[str, object]] = []

        async def restore(self, **kwargs: object) -> dict[str, object]:
            self.calls.append(dict(kwargs))
            self.entered.set()
            await asyncio.to_thread(self.release.wait, _GATE_SECONDS)
            media_id = int(kwargs["media_id"])
            return {
                "id": media_id,
                "title": "Trash 01",
                "type": "audio",
                "deleted": 0,
                "is_trash": 0,
            }

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    feed = _MountedTrashFeed(_canonical_trash_items(1))
    feed.install(app.media_reading_scope_service)
    restore_gate = RestoreGate()

    async def restore_media_item(_service: object, **kwargs: object):
        return await restore_gate.restore(**kwargs)

    app.media_reading_scope_service.restore_media_item = types.MethodType(
        restore_media_item,
        app.media_reading_scope_service,
    )
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            await _wait_for_first_media_page(screen, pilot)
            screen.query_one("#library-media-trash-open", Button).press()
            await _wait_for_selector(screen, pilot, "#library-media-trash-row-0")
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._library_media_trash_browse_controller.state.freshness
                    == "fresh"
                ),
                message="Trash page did not settle before restore.",
            )
            screen.query_one("#library-media-trash-restore", Button).press()
            await _wait_for_condition(
                pilot,
                restore_gate.entered.is_set,
                message="Restore mutation never reached its gate.",
            )
            controller = screen._library_media_trash_browse_controller
            records_before = screen._local_source_records.get("media", ())
            count_before = screen._local_source_counts.get("media", 0)
            list_calls_before = len(feed.calls)

            await screen.on_unmount()
            invalidated_state = controller.state
            sync_calls: list[str | None] = []
            refresh_calls: list[dict[str, object]] = []
            screen._media_controller._sync_library_media_trash_state = sync_calls.append
            original_refresh = screen.refresh

            def record_refresh(*args, **kwargs):
                refresh_calls.append(dict(kwargs))
                return original_refresh(*args, **kwargs)

            screen.refresh = record_refresh
            screen._library_selected_row_id = LIBRARY_ROW_BROWSE_MEDIA
            screen._media_state.view = "trash"
            restore_gate.release.set()
            await _wait_for_condition(
                pilot,
                lambda: not screen._media_state.bulk_delete_in_flight,
                message="Stale restore did not release the shared interlock.",
            )

            assert controller.state is invalidated_state
            assert controller.state.committed_notice == ""
            assert screen._local_source_records.get("media", ()) is records_before
            assert screen._local_source_counts.get("media", 0) == count_before
            assert len(feed.calls) == list_calls_before
            assert sync_calls == []
            assert not any(call.get("recompose") is True for call in refresh_calls)
    finally:
        restore_gate.release.set()


# ---------------------------------------------------------------------------
# The media list toolbar's "Trash" entry point (AC#1 reachability)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_media_list_toolbar_offers_trash_outside_select_mode():
    """AC#1: the Trash surface is reachable from the Media canvas -- the
    list toolbar carries a "Trash" action (hidden in select mode like
    "Export…"; Select's toolbar acts on the selection, never navigates)."""
    import dataclasses as _dataclasses

    from tldw_chatbook.Widgets.Library.library_media_canvas import (
        LibraryMediaCanvas,
    )
    from tldw_chatbook.Library.library_media_state import build_library_media_state

    list_state = build_library_media_state([{"id": "1", "title": "One", "type": "pdf"}])

    class _ListApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def __init__(self, state):
            super().__init__()
            self._state = state

        def compose(self):
            yield LibraryMediaCanvas(canvas=self._state, id="library-media-canvas")

    app = _ListApp(list_state)
    async with app.run_test() as pilot:
        await pilot.pause()
        trash_btn = app.query_one("#library-media-trash-open", Button)
        assert trash_btn.display is True
        assert str(trash_btn.label) == "Trash"

    select_state = _dataclasses.replace(list_state, select_mode=True)
    app = _ListApp(select_state)
    async with app.run_test() as pilot:
        await pilot.pause()
        trash_btn = app.query_one("#library-media-trash-open", Button)
        assert trash_btn.display is False


@pytest.mark.asyncio
async def test_confirm_copies_and_receipt_point_at_trash():
    """AC#3 (ADR-055 Pattern A): both delete confirmations and the receipt
    name the durable recovery path -- Trash -- instead of the old
    "there's no Trash view" copy."""
    import dataclasses as _dataclasses

    from tldw_chatbook.Widgets.Library.library_media_canvas import (
        LibraryMediaCanvas,
    )
    from tldw_chatbook.Library.library_media_state import build_library_media_state
    from tldw_chatbook.Library.library_media_viewer_state import (
        build_library_media_viewer_state,
    )
    from tldw_chatbook.Widgets.Library.library_media_viewer import (
        LibraryMediaViewer,
    )

    confirming_state = _dataclasses.replace(
        build_library_media_state(
            [{"id": "1", "title": "One", "type": "pdf"}],
            select_mode=True,
            selected_ids=frozenset({"1"}),
        ),
        confirming_bulk_delete=True,
    )
    receipt_state = _dataclasses.replace(
        build_library_media_state([{"id": "1", "title": "One", "type": "pdf"}]),
        delete_receipt_count=2,
    )

    class _ConfirmApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def __init__(self, state):
            super().__init__()
            self._state = state

        def compose(self):
            yield LibraryMediaCanvas(canvas=self._state, id="library-media-canvas")

    app = _ConfirmApp(confirming_state)
    async with app.run_test() as pilot:
        await pilot.pause()
        copy = str(
            app.query_one("#library-media-bulk-delete-confirm-copy", Static).renderable
        )
        assert "restore later from Trash" in copy
        assert "no Trash view" not in copy

    app = _ConfirmApp(receipt_state)
    async with app.run_test() as pilot:
        await pilot.pause()
        receipt = str(
            app.query_one("#library-media-bulk-delete-receipt-copy", Static).renderable
        )
        assert receipt == "✓ deleted · 2 items · in Trash"

    class _ViewerApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self):
            yield LibraryMediaViewer(
                build_library_media_viewer_state(
                    {"id": "1", "title": "One", "type": "pdf", "content": "x"}
                ),
                confirming_delete=True,
                id="library-media-viewer",
            )

    app = _ViewerApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        copy = str(
            app.query_one("#library-media-delete-confirm-copy", Static).renderable
        )
        assert "restore later from Trash" in copy
        assert "no Trash view" not in copy
        # TASK-34000.18 AC#3: with no title handed in, the generic subject.
        assert copy.startswith("Move this item to Trash?"), copy

    class _NamedViewerApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self):
            yield LibraryMediaViewer(
                build_library_media_viewer_state(
                    {"id": "1", "title": "One", "type": "pdf", "content": "x"}
                ),
                confirming_delete=True,
                delete_target_title="One [b]bold[/b]",
                id="library-media-viewer",
            )

    app = _NamedViewerApp(); app_width = 120
    async with app.run_test(size=(app_width, 40)) as pilot:
        await pilot.pause()
        await pilot.pause()
        widget = app.query_one("#library-media-delete-confirm-copy", Static)
        copy = str(widget.renderable)
        # TASK-34000.18 AC#3: the confirm names the item and keeps the
        # Trash-path promise.
        assert copy.startswith('Move "One [b]bold[/b]" to Trash?'), copy
        assert "restore later from Trash" in copy
        # Fix round 1 (minor): literally -- the PAINTED text carries the
        # brackets, which ``markup=True`` would have swallowed as a bold tag.
        strips = list(app.screen._compositor.render_strips())
        painted = "\n".join(
            strips[y].crop(widget.region.x, widget.region.right).text.rstrip()
            for y in range(widget.region.y, min(widget.region.bottom, len(strips)))
        )
        assert 'Move "One [b]bold[/b]" to Trash?' in painted, painted


# ---------------------------------------------------------------------------
# Handler tests (SimpleNamespace fakes, mirroring test_library_multiselect_media)
# ---------------------------------------------------------------------------


def _bind_trash_mutation_seams(fake):
    """Give direct restore fakes the production mutation boundary shape."""
    events = []
    scope = MediaBrowseScope()
    fake._mutation_events = events
    fake._library_media_browse_controller = SimpleNamespace(
        mutation_refresh_scope=scope,
        begin_mutation=lambda: events.append(("begin",)) or scope,
        reconcile_committed_mutation=lambda **kwargs: events.append(
            ("reconcile", kwargs)
        ),
        request=lambda requested, **kwargs: events.append(
            ("request", requested, kwargs)
        ),
        request_facets=lambda **kwargs: events.append(("facets", kwargs)),
    )
    fake._media_state.mutation_scope = None
    fake._media_state.mutation_authority = None
    fake._media_state.lifecycle_generation = 0
    fake._library_selected_row_id = LIBRARY_ROW_BROWSE_MEDIA
    fake._media_state.type_choices_visible = False
    fake._sync_library_media_browse_state = lambda *_args: events.append(("sync",))
    fake._sync_library_media_viewer_mutation_gate = lambda: None
    fake._begin_library_media_mutation = types.MethodType(
        LibraryMediaController._begin_library_media_mutation, fake
    )
    # task-31220: the one seam every mutation handler claims the shared
    # write interlock through.
    fake._claim_library_media_mutation = types.MethodType(
        LibraryMediaController._claim_library_media_mutation, fake
    )
    fake._library_media_backing_id = types.MethodType(
        LibraryMediaController._library_media_backing_id, fake
    )
    fake._required_library_media_backing_id = types.MethodType(
        LibraryMediaController._required_library_media_backing_id, fake
    )
    fake._library_media_mutation_summary = types.MethodType(
        LibraryMediaController._library_media_mutation_summary, fake
    )
    # TASK-34000.40 review R1 N-2: the release clears the metadata
    # form's refusal line on the mounted viewer (none mounted here).
    fake._mounted_library_media_viewer = lambda: None
    fake._complete_library_media_mutation = types.MethodType(
        LibraryMediaController._complete_library_media_mutation, fake
    )
    if fake._media_state.bulk_delete_in_flight:
        fake._begin_library_media_mutation()
    return fake


def _trash_view_fake(
    *,
    records=None,
    total=0,
    selected_id="",
    view="trash",
    in_flight=False,
):
    from tldw_chatbook.Library.row_selection import RowSelection

    notified = []
    refresh_calls = []
    worker_calls = []
    after_refresh = []
    trash_controller_calls = []
    first_record = next(iter(records or ()), None)
    target_id = selected_id or (
        LibraryScreen._source_record_id(first_record)
        if isinstance(first_record, dict)
        else ""
    )
    mutation_target = (
        _trash_mutation_target(target_id, str(first_record.get("title") or "Untitled"))
        if target_id and isinstance(first_record, dict)
        else None
    )
    trash_controller = SimpleNamespace(
        state=MediaTrashBrowseState(
            retained_items=tuple(records or ()), selected_id=selected_id
        ),
        invalidate=lambda: trash_controller_calls.append(("invalidate",)),
        request=lambda scope, **kwargs: trash_controller_calls.append(
            ("request", scope, kwargs)
        ),
        select=lambda stable_id: trash_controller_calls.append(("select", stable_id)),
        claim_mutation=lambda: (
            _trash_mutation_claim(mutation_target)
            if mutation_target is not None
            else None
        ),
    )
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            select_mode=False,
            row_selection=RowSelection("media"),
            confirming_bulk_delete=False,
            bulk_delete_in_flight=in_flight,
            delete_receipt_ids=("stale-receipt-id",),
            view=view,
            trash_query_draft="",
            trash_input_error="",
            trash_type_choices_visible=False,
            trash_focus_identity="#library-media-trash-row-0",
            trash_return=None,
        ),
        # WIRING (a live prior-extracted controller instance) and shell
        # state -- neither is a `LibraryMediaState` field, so both stay flat
        # and move below the block wave-7 task 3 nests under `_media_state`.
        _library_media_trash_browse_controller=trash_controller,
        _notes_state=SimpleNamespace(
            focus_intent_generation=0,
        ),
        _trash_controller_calls=trash_controller_calls,
        app_instance=SimpleNamespace(notify=lambda msg, **k: notified.append((msg, k))),
        _notified=notified,
        _refresh_calls=refresh_calls,
        _worker_calls=worker_calls,
        _after_refresh=after_refresh,
        is_mounted=True,
        refresh=lambda **k: refresh_calls.append(k),
        run_worker=lambda coro, **k: worker_calls.append((coro, k)),
        call_after_refresh=lambda fn, *a: after_refresh.append(fn),
        _focus_library_media_trash_entry=lambda: None,
        _arm_library_list_entry_focus=lambda: None,
        _capture_library_media_trash_return=lambda: None,
        _disarm_library_media_return_for_route_change=lambda: None,
    )
    fake._exit_library_media_select_mode = types.MethodType(
        LibraryMediaController._exit_library_media_select_mode, fake
    )
    fake._notify_library_media_selection_discarded = types.MethodType(
        LibraryMediaController._notify_library_media_selection_discarded, fake
    )
    fake._build_library_media_trash_state = types.MethodType(
        LibraryMediaController._build_library_media_trash_state, fake
    )
    fake._exit_library_media_trash = types.MethodType(
        LibraryMediaController._exit_library_media_trash, fake
    )
    return _bind_trash_mutation_seams(fake)


def _failed_trash_restore_screen_fake():
    record = _canonical_trash_items(1)[0]
    scope = MediaTrashScope()
    loading = begin_media_trash_request(MediaTrashBrowseState(), scope, origin="entry")
    applied = apply_media_trash_result(
        loading,
        build_media_trash_result(
            scope,
            {
                "items": [record],
                "total": 1,
                "limit": 20,
                "offset": 0,
                "types": ["audio"],
            },
        ),
    )
    target = MediaTrashMutationTarget(
        stable_id="local:media:1",
        backing_media_id=1,
        title="Trash 01",
        media_type="audio",
        trash_date=str(record["trash_date"]),
        page_index=0,
    )
    state = fail_media_trash_mutation(
        begin_media_trash_mutation(applied),
        target,
        copy="Could not restore this media item.",
    )
    fake = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _media_state=SimpleNamespace(
            view="trash",
            trash_input_error="",
            trash_focus_identity="#library-media-trash-restore",
        ),
        # (wave-8 task 3) `_sync_library_media_trash_state` reads the NOTES
        # focus-intent counter, a `LibraryNotesState` field now
        # (`getattr(self._notes_state, "focus_intent_generation", 0)`). This
        # duck-typed fake is not a `LibraryScreen`, so it carries the object.
        _notes_state=SimpleNamespace(focus_intent_generation=0),
        # WIRING, not state -- stays flat (see the note in `_trash_view_fake`).
        _library_media_trash_browse_controller=SimpleNamespace(state=state),
        _focus_library_media_trash_intent=lambda: None,
    )
    fake._library_media_trash_retry_visible = types.MethodType(
        LibraryMediaController._library_media_trash_retry_visible, fake
    )
    return fake


def test_media_trash_restore_failure_does_not_offer_browse_retry():
    """A failed mutation keeps its selected row and has no list-read action."""
    fake = _failed_trash_restore_screen_fake()

    presentation = LibraryMediaController._build_library_media_trash_state(fake)

    assert presentation.error == "Could not restore this media item."
    assert "Retry" not in presentation.error
    assert presentation.selected_id == "local:media:1"
    assert len(presentation.rows) == 1
    assert presentation.rows[0].selected is True


def test_media_trash_restore_failure_preserves_restore_focus_not_retry(monkeypatch):
    """Mutation errors keep Restore authority rather than targeting read Retry."""
    fake = _failed_trash_restore_screen_fake()
    sync_calls = []
    monkeypatch.setattr(
        "tldw_chatbook.UI.Library_Modules.library_media_controller._sync_library_canvas",
        lambda *args, **kwargs: sync_calls.append((args, kwargs)),
    )

    LibraryMediaController._sync_library_media_trash_state(fake, None)

    assert fake._media_state.trash_focus_identity == "#library-media-trash-restore"
    assert len(sync_calls) == 1


def test_media_trash_committed_refresh_failure_keeps_success_notice_and_retry():
    """A follow-up read failure cannot recast a committed Restore as failed."""
    scope = MediaTrashScope()
    applied = apply_media_trash_result(
        begin_media_trash_request(MediaTrashBrowseState(), scope, origin="entry"),
        build_media_trash_result(
            scope,
            {
                "items": _canonical_trash_items(2),
                "total": 2,
                "limit": 20,
                "offset": 0,
                "types": ["audio", "video"],
            },
        ),
    )
    target = MediaTrashMutationTarget(
        stable_id="local:media:1",
        backing_media_id=1,
        title="Trash 01",
        media_type="audio",
        trash_date="2026-08-02T00:00:00+00:00",
        page_index=0,
    )
    committed = commit_media_trash_mutation(
        begin_media_trash_mutation(applied),
        target,
        notice="Restored 'Trash 01'.",
    )
    failed = fail_media_trash_request(
        committed,
        committed.requested_scope,
        copy="List may be out of date.",
    )
    fake = SimpleNamespace(
        _library_media_trash_browse_controller=SimpleNamespace(state=failed),
        _media_state=SimpleNamespace(
            trash_input_error="",
        ),
    )
    fake._library_media_trash_retry_visible = types.MethodType(
        LibraryMediaController._library_media_trash_retry_visible, fake
    )

    presentation = LibraryMediaController._build_library_media_trash_state(fake)

    assert presentation.error == (
        "Restored 'Trash 01'. List may be out of date · Retry"
    )
    assert "Could not restore" not in presentation.error
    assert presentation.notice == "Restored 'Trash 01'."


def test_media_trash_mutation_focus_falls_to_same_position_then_previous_then_back():
    fake = SimpleNamespace()

    assert LibraryMediaController._library_media_trash_focus_selectors(
        fake, "#library-media-trash-row-3"
    ) == (
        "#library-media-trash-row-3",
        "#library-media-trash-row-2",
        "#library-media-trash-retry",
        "#library-media-trash-back",
    )
    assert LibraryMediaController._library_media_trash_focus_selectors(
        fake, "#library-media-trash-row-0"
    ) == (
        "#library-media-trash-row-0",
        "#library-media-trash-retry",
        "#library-media-trash-back",
    )


@pytest.mark.parametrize(
    ("generation", "focused", "held", "chosen_at", "moved"),
    [
        (4, "search", True, None, False),  # nothing counted since
        (5, "search", True, None, True),
        (5, "grip", False, None, False),  # parked, then refocused with the window
        (5, None, False, None, True),  # moved, then left for another window
        (5, "grip", False, 5, True),  # the chosen row is being rebuilt
        (5, "grip", False, 3, False),  # an older choice says nothing
    ],
)
def test_user_moved_since_tells_a_move_from_parked_focus(
    generation, focused, held, chosen_at, moved
):
    """A finished delete or restore claims focus only when the user stayed put."""
    from tldw_chatbook.UI.Library_Modules.library_media_focus_preservation import (
        user_moved_since,
    )

    chosen = None if chosen_at is None else ("#library-media-trash-row-1", chosen_at)
    owner = SimpleNamespace(
        focused=focused,
        _notes_state=SimpleNamespace(focus_intent_generation=generation),
        _media_state=SimpleNamespace(trash_chosen=chosen),
        _library_focus_is_held=lambda: held,
    )
    assert user_moved_since(owner, 4) is moved


def test_trash_open_enters_view_resets_state_and_kicks_fetch():
    """Entering Trash clears the stale receipt (the Trash view IS the
    durable path the receipt points at), resets the fetch/session state,
    recomposes, and schedules exactly one fetch worker."""
    fake = _trash_view_fake(view="list", records=("stale",), total=7)

    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_open(fake, event)

    assert fake._media_state.view == "trash"
    assert fake._media_state.delete_receipt_ids == ()
    assert fake._library_media_trash_browse_controller.state == MediaTrashBrowseState()
    assert fake._media_state.trash_query_draft == ""
    assert fake._media_state.trash_input_error == ""
    assert fake._refresh_calls == [{"recompose": True}]
    assert fake._trash_controller_calls == [
        ("invalidate",),
        (
            "request",
            MediaTrashScope(),
            {
                "origin": "entry",
                "focus_identity": "#library-media-trash-row-0",
            },
        ),
    ]


def test_trash_row_press_updates_selection():
    fake = _trash_view_fake(
        records=(
            {"id": "1", "title": "A", "type": "pdf"},
            {"id": "2", "title": "B", "type": "pdf"},
        ),
        total=2,
    )
    event = SimpleNamespace(button=SimpleNamespace(media_id="2"), stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_row(fake, event)

    assert fake._trash_controller_calls == [("select", "2")]


def test_trash_back_returns_to_list_and_drops_session_state():
    events = []
    controller = SimpleNamespace(
        state=SimpleNamespace(retained_items=({"id": "local:media:1"},)),
        invalidate=lambda: events.append("invalidate"),
    )
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=False,
            view="trash",
            trash_query_draft="old",
            trash_input_error="old error",
            trash_type_choices_visible=True,
            trash_focus_identity="#old-focus",
            trash_return=None,
        ),
        # WIRING, not state -- stays flat.
        _library_media_trash_browse_controller=controller,
        _apply_library_media_list_return=LibraryScreen._apply_library_media_list_return,
        call_next=lambda callback, receipt: events.append(
            ("return", callback, receipt)
        ),
    )
    fake._exit_library_media_trash = types.MethodType(
        LibraryMediaController._exit_library_media_trash, fake
    )
    fake._library_media_return_candidate = types.MethodType(
        LibraryMediaController._library_media_return_candidate, fake
    )
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_back(fake, event)

    assert fake._media_state.view == "list"
    assert controller.state.requested_scope == MediaTrashScope()
    assert fake._media_state.trash_query_draft == ""
    assert fake._media_state.trash_input_error == ""
    assert fake._media_state.trash_type_choices_visible is False
    assert events[0] == "invalidate"
    assert events[1][0] == "return"
    assert events[1][1] == LibraryScreen._apply_library_media_list_return


def test_trash_restore_reads_resolved_selection_and_claims_shared_flag():
    """The restore worker joins the ONE bulk-delete interlock (PR-1473's
    one-flag rule): same flag, same exclusive worker group -- it is the
    fourth mutator of the shared records/counts state."""
    fake = _trash_view_fake(
        records=(
            {"id": "5", "title": "A", "type": "pdf"},
            {"id": "6", "title": "B", "type": "pdf"},
        ),
        total=2,
    )
    restore_calls = []

    async def _restore(media_id):
        restore_calls.append(media_id)

    fake._restore_library_media_from_trash = _restore
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_restore(fake, event)

    assert fake._media_state.bulk_delete_in_flight is True
    assert len(fake._worker_calls) == 1
    coro, kwargs = fake._worker_calls[0]
    assert kwargs.get("exclusive") is True
    assert kwargs.get("group") == "library_media_bulk_delete"
    import asyncio

    asyncio.run(coro)
    # No explicit selection -> the state builder's first-row fallback,
    # exactly what the "▸" marker shows.
    assert len(restore_calls) == 1
    assert restore_calls[0].target.stable_id == "5"
    assert restore_calls[0].target.backing_media_id == 5


def test_trash_restore_refused_while_delete_or_undo_in_flight():
    fake = _trash_view_fake(
        records=({"id": "5", "title": "A", "type": "pdf"},),
        total=1,
        in_flight=True,
    )
    fake.run_worker = lambda coro, **k: pytest.fail("must not start a worker")
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_restore(fake, event)

    assert fake._media_state.bulk_delete_in_flight is True


def test_trash_restore_noop_when_trash_empty():
    fake = _trash_view_fake(records=(), total=0)
    fake.run_worker = lambda coro, **k: pytest.fail("must not start a worker")
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_restore(fake, event)

    assert fake._media_state.bulk_delete_in_flight is False


def test_media_trash_completion_refreshes_the_page_it_fenced():
    """task-31275: a committed Trash write completes like every other one.

    Both Trash mutators used to release the interlock without refreshing
    (Restore additionally marked the page stale), so returning to Media
    demanded a manual Retry for a change the app had just made. They now
    take the ONE completion path -- reconcile the committed change, then
    re-request page and facets -- without disturbing the retained page's
    presentation (selection, focus intent, scroll)."""
    restore = _trash_view_fake(
        records=({"id": "5", "title": "A", "type": "pdf"},),
        total=1,
        in_flight=True,
    )
    restore._media_state.selected_media_id = "local:media:22"
    restore._library_media_focus_identity = "#library-media-row-1"
    restore._library_media_scroll_offset = (0, 7)
    retained_presentation = (
        restore._media_state.selected_media_id,
        restore._library_media_focus_identity,
        restore._library_media_scroll_offset,
    )
    restored_summary = {
        "id": "local:media:5",
        "backing_media_id": 5,
        "title": "A",
        "media_type": "pdf",
        "updated_at": None,
    }

    LibraryMediaController._complete_library_media_mutation(
        restore,
        committed=True,
        upsert_items=(restored_summary,),
    )

    assert (
        restore._media_state.selected_media_id,
        restore._library_media_focus_identity,
        restore._library_media_scroll_offset,
    ) == retained_presentation
    assert restore._media_state.bulk_delete_in_flight is False
    assert not any(event[0] == "mark-stale" for event in restore._mutation_events)
    assert (
        "reconcile",
        {"remove_ids": (), "upsert_items": (restored_summary,)},
    ) in restore._mutation_events
    assert [event[0] for event in restore._mutation_events].count("request") == 1
    assert any(event[0] == "facets" for event in restore._mutation_events)

    permanent = _trash_view_fake(
        records=({"id": "5", "title": "A", "type": "pdf"},),
        total=1,
        in_flight=True,
    )
    LibraryMediaController._complete_library_media_mutation(permanent, committed=True)

    assert permanent._media_state.bulk_delete_in_flight is False
    assert not any(event[0] == "mark-stale" for event in permanent._mutation_events)
    assert (
        "reconcile",
        {"remove_ids": (), "upsert_items": ()},
    ) in permanent._mutation_events
    assert [event[0] for event in permanent._mutation_events].count("request") == 1
    assert any(event[0] == "facets" for event in permanent._mutation_events)


def test_media_trash_delete_opener_is_consumed_and_only_opens_confirmation():
    fake = _trash_view_fake(
        records=({"id": "5", "title": "Same visible title", "type": "pdf"},),
        total=1,
        selected_id="5",
    )
    target = _trash_mutation_target(5, "Same visible title")
    calls = []
    fake._library_media_trash_browse_controller.open_delete_confirmation = lambda: (
        calls.append(("open", target.stable_id)) or target
    )
    stopped = []
    event = SimpleNamespace(stop=lambda: stopped.append(True))

    LibraryMediaController.handle_library_media_trash_delete(fake, event)

    assert stopped == [True]
    assert calls == [("open", "5")]
    assert fake._worker_calls == []
    assert fake._media_state.bulk_delete_in_flight is False
    assert fake._media_state.trash_focus_identity == (
        "#library-media-trash-delete-cancel"
    )


def test_media_trash_permanent_confirm_double_press_schedules_one_shared_worker():
    fake = _trash_view_fake(
        records=({"id": "5", "title": "Captured", "type": "pdf"},),
        total=1,
        selected_id="5",
    )
    target = _trash_mutation_target(5, "Captured")
    fake._library_media_trash_browse_controller.state = dataclasses.replace(
        fake._library_media_trash_browse_controller.state,
        confirmation_target=target,
    )
    claims = []
    fake._library_media_trash_browse_controller.claim_mutation = lambda: (
        claims.append(target.stable_id) or _trash_mutation_claim(target)
    )

    async def delete_permanently(_target):
        return None

    fake._permanently_delete_library_media_from_trash = delete_permanently
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_trash_delete_confirm(fake, event)
    LibraryMediaController.handle_library_media_trash_delete_confirm(fake, event)

    assert claims == ["5"]
    assert fake._media_state.bulk_delete_in_flight is True
    assert len(fake._worker_calls) == 1
    coroutine, worker_kwargs = fake._worker_calls[0]
    assert worker_kwargs == {
        "exclusive": True,
        "group": "library_media_bulk_delete",
    }
    coroutine.close()


@pytest.mark.asyncio
async def test_media_trash_permanent_delete_uses_only_scope_service_target_seam():
    target = MediaTrashMutationTarget(
        stable_id="local:media:41",
        backing_media_id=41,
        title="Duplicate visible title",
        media_type="document",
        trash_date="2026-08-30T00:00:00+00:00",
        page_index=3,
    )
    service_calls = []

    class ScopeService:
        async def permanently_delete_media_item(self, **kwargs):
            service_calls.append(("permanently_delete_media_item", kwargs))
            return {"ok": True, "media_id": kwargs["media_id"]}

        def __getattr__(self, name):
            if name in {
                "empty_media_trash",
                "permanently_delete_backing_media_item",
                "delete_media_item",
            }:
                pytest.fail(f"unexpected delete seam: {name}")
            raise AttributeError(name)

    events = []
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            media_reading_scope_service=ScopeService(),
            notify=lambda *_args, **_kwargs: None,
        ),
        _library_media_trash_browse_controller=SimpleNamespace(
            finish_mutation_failure=lambda *args: (
                events.append(("failure", args)) or True
            ),
            finish_mutation_commit=lambda *args: (
                events.append(("commit", args)) or True
            ),
            request_after_mutation=lambda *_args, **kwargs: events.append(
                ("trash-request", kwargs)
            ),
        ),
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=True,
            mutation_scope=MediaBrowseScope(page=2),
            mutation_authority=7,
            lifecycle_generation=7,
        ),
        _notes_state=SimpleNamespace(focus_intent_generation=0),
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _library_media_browse_controller=SimpleNamespace(
            mutation_refresh_scope=MediaBrowseScope(page=2),
            reconcile_committed_mutation=lambda **kwargs: events.append(
                ("reconcile", kwargs)
            ),
            request=lambda *args, **kwargs: events.append(
                ("media-request", args, kwargs)
            ),
            request_facets=lambda **kwargs: events.append(("facets", kwargs)),
        ),
        _sync_library_media_browse_state=lambda *_args: events.append(("sync",)),
        _run_library_service_call=LibraryScreen._run_library_service_call,
    )
    # TASK-34000.40 review R1 N-2: the release clears the metadata
    # form's refusal line on the mounted viewer (none mounted here).
    fake._mounted_library_media_viewer = lambda: None
    fake._complete_library_media_mutation = types.MethodType(
        LibraryMediaController._complete_library_media_mutation, fake
    )

    claim = _trash_mutation_claim(target)
    await LibraryMediaController._permanently_delete_library_media_from_trash(fake, claim)

    assert service_calls == [
        (
            "permanently_delete_media_item",
            {"mode": "local", "media_id": 41},
        )
    ]
    assert (
        "commit",
        (claim, "Deleted 'Duplicate visible title' permanently."),
    ) in events
    assert ("trash-request", {"focus_identity": "#library-media-trash-row-3"}) in events
    # task-31275: the fence this write raised over the normal Media page is
    # lifted by the ONE completion path, not left for a manual Retry.
    assert not any(event[0] == "mark-stale" for event in events)
    assert ("reconcile", {"remove_ids": (), "upsert_items": ()}) in events
    assert any(event[0] == "media-request" for event in events)
    assert any(event[0] == "facets" for event in events)
    assert fake._media_state.bulk_delete_in_flight is False


@pytest.mark.asyncio
async def test_media_trash_permanent_failure_keeps_fresh_row_and_skips_refresh():
    scope = MediaTrashScope()
    item = _canonical_trash_items(1)[0]

    # Use the real controller reducer boundary so row/selection/total authority
    # is exercised rather than represented by a permissive callback fake.
    class ControllerScreen:
        pending = []

        def run_worker(self, work, **_kwargs):
            self.pending.append(work)
            return work

    class ListService:
        async def list_library_media_trash(self, **_kwargs):
            return {
                "items": [item],
                "total": 1,
                "limit": 20,
                "offset": 0,
                "types": [str(item["media_type"])],
            }

    async def call_service(fn, **kwargs):
        assert kwargs.pop("isolate_in_worker") is True
        return await fn(**kwargs)

    controller_screen = ControllerScreen()
    controller = LibraryMediaTrashBrowseController(
        screen=controller_screen,
        run_service_call=lambda: call_service,
        media_service=lambda: ListService(),
        sync_view=lambda: lambda _focus: None,
        request_is_active=lambda: True,
    )
    controller.request(scope, origin="entry", focus_identity=None)
    await controller_screen.pending.pop()
    claim = controller.claim_mutation()
    assert claim is not None
    target = claim.target

    class FailingScopeService:
        async def permanently_delete_media_item(self, **_kwargs):
            raise PermissionError("private policy detail")

    events = []
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            media_reading_scope_service=FailingScopeService(),
            notify=lambda message, **_kwargs: events.append(("notify", message)),
        ),
        _library_media_trash_browse_controller=controller,
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=True,
            mutation_scope=MediaBrowseScope(),
            mutation_authority=2,
            lifecycle_generation=2,
        ),
        # (wave-8 task 3) The trash failure legs stamp
        # `_media_state.trash_focus_authority_generation` from the NOTES
        # focus-intent counter, a `LibraryNotesState` field now
        # (`getattr(self._notes_state, "focus_intent_generation", 0)`). This
        # duck-typed fake is not a `LibraryScreen`, so it carries the object.
        _notes_state=SimpleNamespace(focus_intent_generation=0),
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _library_media_browse_controller=SimpleNamespace(
            mutation_refresh_scope=MediaBrowseScope(),
            reconcile_committed_mutation=lambda **kwargs: events.append(
                ("reconcile", kwargs)
            ),
            request=lambda *args, **kwargs: events.append(
                ("media-request", args, kwargs)
            ),
            request_facets=lambda **kwargs: events.append(("facets", kwargs)),
        ),
        _sync_library_media_browse_state=lambda *_args: events.append(("sync",)),
        _run_library_service_call=LibraryScreen._run_library_service_call,
        _notify_library_media_delete_warning=lambda message: events.append(
            ("warning", message)
        ),
    )
    # TASK-34000.40 review R1 N-2: the release clears the metadata
    # form's refusal line on the mounted viewer (none mounted here).
    fake._mounted_library_media_viewer = lambda: None
    fake._complete_library_media_mutation = types.MethodType(
        LibraryMediaController._complete_library_media_mutation, fake
    )

    await LibraryMediaController._permanently_delete_library_media_from_trash(fake, claim)

    assert controller.state.retained_items == (item,)
    assert controller.state.selected_id == target.stable_id
    assert controller.state.freshness == "fresh"
    assert controller.state.applied_result is not None
    assert controller.state.applied_result.total == 1
    assert (
        controller.state.error_copy == "Could not delete this media item permanently."
    )
    assert not any(
        event[0]
        in {"trash-request", "media-request", "facets", "reconcile", "mark-stale"}
        for event in events
    )
    assert fake._media_state.bulk_delete_in_flight is False


async def _trash_screen_over_a_real_controller(
    *, begin_raises=None, worker_raises=None
):
    """A Trash screen fake whose controller is REAL and whose claim seam refuses.

    ``claim_mutation`` advances the controller generation and publishes
    ``mutation_pending=True`` BEFORE the shared claim seam fences and
    schedules, so a fence/scheduling failure is only observable against the
    real reducer -- ``mutation_pending`` is what disables every Trash control
    and blocks every subsequent refresh.
    """
    item = _canonical_trash_items(1)[0]

    class ControllerScreen:
        def __init__(self):
            self.pending = []

        def run_worker(self, work, **_kwargs):
            self.pending.append(work)
            return work

    class ListService:
        async def list_library_media_trash(self, **_kwargs):
            return {
                "items": [item],
                "total": 1,
                "limit": 20,
                "offset": 0,
                "types": [str(item["media_type"])],
            }

    async def call_service(fn, **kwargs):
        kwargs.pop("isolate_in_worker", None)
        return await fn(**kwargs)

    controller_screen = ControllerScreen()
    controller = LibraryMediaTrashBrowseController(
        screen=controller_screen,
        run_service_call=lambda: call_service,
        media_service=lambda: ListService(),
        sync_view=lambda: lambda _focus: None,
        request_is_active=lambda: True,
    )
    controller.request(MediaTrashScope(), origin="entry", focus_identity=None)
    await controller_screen.pending.pop()

    def _refuse_worker(work, **_kwargs):
        if worker_raises is not None:
            raise worker_raises
        pytest.fail("no worker may start on a refused claim")

    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=False,
            trash_focus_identity="#library-media-trash-row-0",
        ),
        # WIRING and shell state -- neither is a `LibraryMediaState` field.
        _library_media_trash_browse_controller=controller,
        _notes_state=SimpleNamespace(
            focus_intent_generation=0,
        ),
        is_mounted=False,
        refresh=lambda **_kwargs: None,
        call_after_refresh=lambda fn, *_args: None,
        run_worker=_refuse_worker,
        _focus_library_media_trash_entry=lambda: None,
    )
    _bind_trash_mutation_seams(fake)
    # The real worker bodies: the seam is handed the production coroutine
    # (and must close it), never a stand-in that would not warn if leaked.
    fake._permanently_delete_library_media_from_trash = types.MethodType(
        LibraryMediaController._permanently_delete_library_media_from_trash, fake
    )
    fake._restore_library_media_from_trash = types.MethodType(
        LibraryMediaController._restore_library_media_from_trash, fake
    )
    if begin_raises is not None:

        def _begin():
            raise begin_raises

        fake._begin_library_media_mutation = _begin
    return fake


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ("delete", "restore"))
@pytest.mark.parametrize("failure_kind", ("fence", "schedule"))
async def test_trash_claim_is_rolled_back_when_the_mutation_never_reaches_a_worker(
    action, failure_kind
):
    """Qodo #3: the Trash claim outlives a refused shared claim.

    Both Trash handlers claim the controller (generation advanced,
    ``mutation_pending=True``) before ``_claim_library_media_mutation``
    fences and schedules. Its failure path released only the shared screen
    interlock, so a fence/scheduling error left Trash pending forever --
    every control disabled and every refresh request dropped, for the rest
    of the session.
    """
    boom = RuntimeError("fence/scheduling refused")
    fake = await _trash_screen_over_a_real_controller(
        begin_raises=boom if failure_kind == "fence" else None,
        worker_raises=boom if failure_kind == "schedule" else None,
    )
    controller = fake._library_media_trash_browse_controller
    event = SimpleNamespace(stop=lambda: None)
    if action == "delete":
        assert controller.open_delete_confirmation() is not None
        handler = LibraryMediaController.handle_library_media_trash_delete_confirm
    else:
        handler = LibraryMediaController.handle_library_media_trash_restore

    with pytest.raises(RuntimeError, match="refused"):
        handler(fake, event)

    assert controller.state.mutation_pending is False
    assert fake._media_state.bulk_delete_in_flight is False
    # The row survives an attempt that never touched the database, and the
    # surface says so rather than sitting silently disabled.
    assert controller.state.retained_items == (_canonical_trash_items(1)[0],)
    assert controller.state.error_copy != ""
    # A rolled-back claim is a fresh claim opportunity, not a dead surface.
    assert controller.claim_mutation() is not None


def test_escape_gate_only_passes_in_trash_view():
    """check_action: ``library_media_trash_back`` fires only while the
    media canvas genuinely shows its Trash view; the viewer's own gate is
    False there (disjoint-gate contract of the escape chain)."""
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_ROW_BROWSE_MEDIA,
    )

    in_trash = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _media_state=SimpleNamespace(
            view="trash",
            bulk_delete_in_flight=False,
        ),
    )
    assert LibraryScreen.check_action(in_trash, "library_media_trash_back", ()) is True
    assert (
        LibraryScreen.check_action(in_trash, "library_media_viewer_back", ()) is False
    )

    in_list = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_MEDIA,
        _media_state=SimpleNamespace(
            view="list",
        ),
    )
    assert LibraryScreen.check_action(in_list, "library_media_trash_back", ()) is False

    other_row = SimpleNamespace(
        _library_selected_row_id="browse-notes",
        _media_state=SimpleNamespace(
            view="trash",
        ),
    )
    assert (
        LibraryScreen.check_action(other_row, "library_media_trash_back", ()) is False
    )


# ---------------------------------------------------------------------------
# The restore seam against a REAL (file-backed) MediaDatabase -- never
# :memory: (the worker hops threads via ``isolate_in_worker=True``; a fresh
# :memory: connection on a new thread is a distinct, empty database).
# ---------------------------------------------------------------------------


def _restore_fake(*, db, trash_records, media_records, media_count):
    local_service = LocalMediaReadingService(db)
    scope_service = MediaReadingScopeService(local_service, None)
    notified = []
    refresh_calls = []
    after_refresh = []
    trash_controller_events = []
    trash_controller = SimpleNamespace(
        finish_mutation_failure=lambda claim, copy: (
            trash_controller_events.append(("failure", claim.target, copy)) or True
        ),
        finish_mutation_commit=lambda claim, notice: (
            trash_controller_events.append(("commit", claim.target, notice)) or True
        ),
        request_after_mutation=lambda *_args, **kwargs: trash_controller_events.append(
            ("request", kwargs)
        ),
    )
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            media_reading_scope_service=scope_service,
            notify=lambda msg, **k: notified.append((msg, k)),
        ),
        _notified=notified,
        _refresh_calls=refresh_calls,
        _after_refresh=after_refresh,
        _trash_controller_events=trash_controller_events,
        _library_media_trash_browse_controller=trash_controller,
        _local_source_records={"media": tuple(media_records)},
        _local_source_counts={"media": media_count},
        # The real caller (``handle_library_media_trash_restore``) claims
        # the shared flag BEFORE scheduling this coroutine.
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=True,
        ),
        # (wave-8 task 3) The trash failure legs stamp
        # `_media_state.trash_focus_authority_generation` from the NOTES
        # focus-intent counter, which is a `LibraryNotesState` field now --
        # `getattr(self._notes_state, "focus_intent_generation", 0)`, where it
        # used to be `getattr(self, "_library_notes_focus_intent_generation",
        # 0)` on the screen itself. This duck-typed fake is not a
        # `LibraryScreen`, so it carries the state object.
        _notes_state=SimpleNamespace(focus_intent_generation=0),
        is_mounted=True,
        refresh=lambda **k: refresh_calls.append(k),
        call_after_refresh=lambda fn, *a: after_refresh.append(fn),
        _focus_library_media_trash_entry=lambda: None,
        _run_library_service_call=LibraryScreen._run_library_service_call,
        _source_record_id=LibraryScreen._source_record_id,
    )
    fake._notify_library_media_delete_warning = types.MethodType(
        LibraryMediaController._notify_library_media_delete_warning, fake
    )
    return _bind_trash_mutation_seams(fake)


def _trash_mutation_target(media_id: int | str, title: str) -> MediaTrashMutationTarget:
    return MediaTrashMutationTarget(
        stable_id=str(media_id),
        backing_media_id=int(media_id),
        title=title,
        media_type="document",
        trash_date=None,
        page_index=0,
    )


def _trash_mutation_claim(
    target: MediaTrashMutationTarget, generation: int = 1
) -> MediaTrashMutationClaim:
    return MediaTrashMutationClaim(target=target, generation=generation)


@pytest.mark.asyncio
async def test_restore_via_real_db_moves_item_back_and_updates_counts(tmp_path):
    """AC#2: restore flips ``is_trash`` back through the existing seam
    (``restore_media_item`` -> ``restore_from_trash``, never raw SQL). The
    broad rail snapshot may update, but the exact normal-Media page is retained
    in place and marked stale rather than receiving an unranked row."""
    db = MediaDatabase(
        db_path=str(tmp_path / "media.db"), client_id="task-4025-restore"
    )
    keep_id, _, _ = db.add_media_with_keywords(
        title="Keep", content="keep", media_type="article", keywords=[]
    )
    trashed_id, _, _ = db.add_media_with_keywords(
        title="Trashed Doc", content="body", media_type="document", keywords=[]
    )
    assert db.mark_as_trash(trashed_id) is True

    fake = _restore_fake(
        db=db,
        trash_records=(
            {"id": str(trashed_id), "title": "Trashed Doc", "type": "document"},
        ),
        media_records=({"id": str(keep_id), "title": "Keep"},),
        media_count=1,
    )

    target = _trash_mutation_target(trashed_id, "Trashed Doc")
    await LibraryMediaController._restore_library_media_from_trash(
        fake, _trash_mutation_claim(target)
    )

    row = db.get_media_by_id(trashed_id)
    assert row is not None
    assert not row["is_trash"]

    restored_ids = {
        LibraryScreen._source_record_id(r) for r in fake._local_source_records["media"]
    }
    assert str(trashed_id) in restored_ids
    assert fake._local_source_counts["media"] == 2
    assert ("commit", target, "Restored 'Trashed Doc'.") in (
        fake._trash_controller_events
    )
    assert any(event[0] == "request" for event in fake._trash_controller_events)
    assert fake._notified == []
    assert fake._refresh_calls == [{"recompose": True}]
    assert fake._media_state.bulk_delete_in_flight is False
    assert fake._mutation_events[0] == ("begin",)
    # task-31275: the app's own restore reconciles the page it fenced and
    # re-reads it, instead of leaving a Retry the user has to press.
    assert not any(event[0] == "mark-stale" for event in fake._mutation_events)
    assert (
        "reconcile",
        {
            "remove_ids": (),
            "upsert_items": (
                summary_row(
                    id=trashed_id,
                    title="Trashed Doc",
                    media_type="document",
                    updated_at=None,
                ),
            ),
        },
    ) in fake._mutation_events
    assert any(event[0] == "request" for event in fake._mutation_events)
    assert any(event[0] == "facets" for event in fake._mutation_events)

    db.close_connection()


@pytest.mark.asyncio
async def test_restore_via_real_db_chunked_item_keeps_chunks_and_url(tmp_path):
    """Chunked variant (the batch's real-DB requirement) + the
    url-canonicalization decision pin: Trash-surface restore is an
    ``is_trash`` flag flip on the existing row -- it must leave the stored
    chunks AND the row's url byte-identical (task-4026's one-directional
    url-canonicalization edge lives only in ``add_media_with_keywords``'s
    restore-by-re-import path, which this surface never takes)."""
    db = MediaDatabase(
        db_path=str(tmp_path / "media.db"), client_id="task-4025-restore-chunked"
    )
    url = "https://example.com/task-4025/chunked.txt"
    media_id, _, _ = db.add_media_with_keywords(
        title="Chunked Doc",
        content="chunked content",
        media_type="document",
        keywords=[],
        url=url,
        chunks=[
            {"text": "chunk one", "chunk_type": "text"},
            {"text": "chunk two", "chunk_type": "text"},
        ],
    )
    assert db.mark_as_trash(media_id) is True

    def _chunk_texts():
        return {
            r["chunk_text"]
            for r in db.execute_query(
                "SELECT chunk_text FROM UnvectorizedMediaChunks "
                "WHERE media_id = ? AND deleted = 0",
                (media_id,),
            ).fetchall()
        }

    assert _chunk_texts() == {"chunk one", "chunk two"}

    fake = _restore_fake(
        db=db,
        trash_records=(
            {"id": str(media_id), "title": "Chunked Doc", "type": "document"},
        ),
        media_records=(),
        media_count=0,
    )

    await LibraryMediaController._restore_library_media_from_trash(
        fake, _trash_mutation_claim(_trash_mutation_target(media_id, "Chunked Doc"))
    )

    row = db.get_media_by_id(media_id)
    assert row is not None
    assert not row["is_trash"]
    assert row["url"] == url
    assert row["content"] == "chunked content"
    assert _chunk_texts() == {"chunk one", "chunk two"}
    assert fake._local_source_counts["media"] == 1

    db.close_connection()


@pytest.mark.asyncio
async def test_restore_failure_warns_keeps_row_and_clears_flag(tmp_path):
    db = MediaDatabase(
        db_path=str(tmp_path / "media.db"), client_id="task-4025-restore-fail"
    )
    trash_records = ({"id": "999999", "title": "Ghost", "type": "document"},)
    fake = _restore_fake(
        db=db,
        trash_records=trash_records,
        media_records=(),
        media_count=0,
    )

    target = _trash_mutation_target(999999, "Ghost")
    await LibraryMediaController._restore_library_media_from_trash(
        fake, _trash_mutation_claim(target)
    )

    assert fake._local_source_records["media"] == ()
    assert fake._local_source_counts["media"] == 0
    assert len(fake._notified) == 1
    assert "Could not restore" in fake._notified[0][0]
    assert ("failure", target, "Could not restore this media item.") in (
        fake._trash_controller_events
    )
    assert fake._media_state.bulk_delete_in_flight is False

    db.close_connection()


@pytest.mark.asyncio
async def test_trash_controller_fetches_page_through_real_seam(tmp_path):
    """AC#1: the fetch worker lists every ``is_trash=1`` item through the
    existing ``list_media_trash`` seam and maps items + total into the
    view's session state (trash_date included, for the "trashed <age>"
    secondary)."""
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-4025-load")
    active_id, _, _ = db.add_media_with_keywords(
        title="Active", content="a", media_type="article", keywords=[]
    )
    trashed_a, _, _ = db.add_media_with_keywords(
        title="Trash A", content="b", media_type="document", keywords=[]
    )
    trashed_b, _, _ = db.add_media_with_keywords(
        title="Trash B", content="c", media_type="video", keywords=[]
    )
    assert db.mark_as_trash(trashed_a) is True
    assert db.mark_as_trash(trashed_b) is True

    scope_service = MediaReadingScopeService(LocalMediaReadingService(db), None)
    controller = LibraryMediaTrashBrowseController(
        screen=SimpleNamespace(run_worker=lambda *_args, **_kwargs: None),
        run_service_call=lambda: LibraryScreen._run_library_service_call,
        media_service=lambda: scope_service,
        sync_view=lambda: lambda _focus: None,
        request_is_active=lambda: True,
    )
    result = await controller._list(MediaTrashScope())

    listed_ids = {int(r["backing_media_id"]) for r in result.items}
    assert listed_ids == {trashed_a, trashed_b}
    assert active_id not in listed_ids
    assert result.total == 2
    assert all(r.get("trash_date") for r in result.items)

    db.close_connection()


# ---------------------------------------------------------------------------
# The FTS decision (AC#4's explicit question), pinned against a real DB:
# trashed items are EXCLUDED from search results. The FTS5 index itself
# retains the trashed row's content (``mark_as_trash`` documents "does not
# affect FTS" -- an index-level property that makes restore instant), but
# every reachable query path filters ``is_trash = 0`` at query time:
# ``search_media_db`` (the Library keyword-search seam AND the RAG
# ``search_media_fts5`` leg both route through it with the default
# ``include_trash=False``) and ``rag_service``'s direct media_fts query
# (hard-coded ``m.is_trash = 0``). These tests pin both directions so the
# exclusion can never silently regress.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trashed_item_excluded_from_search_until_restored(tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-4025-fts")
    active_id, _, _ = db.add_media_with_keywords(
        title="Active zebra notes",
        content="the zebra grazes quietly",
        media_type="document",
        keywords=[],
    )
    trashed_id, _, _ = db.add_media_with_keywords(
        title="Trashed zebra notes",
        content="the zebra sleeps soundly",
        media_type="document",
        keywords=[],
    )
    assert db.mark_as_trash(trashed_id) is True
    service = LocalMediaReadingService(db)

    # The Library keyword-search seam (library_local_rag_search_service ->
    # scope service -> this): the trashed item must not surface.
    hits = service.search_media(query="zebra", limit=10)
    hit_ids = {int(item["id"]) for item in hits["items"]}
    assert hit_ids == {active_id}

    # The DB layer's own default, which the RAG fts5 leg also uses.
    rows, total = db.search_media_db(search_query="zebra")
    assert {int(r["id"]) for r in rows} == {active_id}
    assert total == 1

    # Symmetric: restore brings it straight back into search results (the
    # index never dropped it, so no re-index is needed).
    assert db.restore_from_trash(trashed_id) is True
    hits = service.search_media(query="zebra", limit=10)
    hit_ids = {int(item["id"]) for item in hits["items"]}
    assert hit_ids == {active_id, trashed_id}

    db.close_connection()


# ---------------------------------------------------------------------------
# task-31275: the app's OWN Trash mutations refresh the list they fenced.
# The honest-stale gate exists for changes the app did not make; a Restore or
# a permanent delete it performed itself must never demand a manual Retry.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_restore_from_trash_returns_a_fresh_media_list(tmp_path):
    """Restore in Trash, press "‹ Media": the list is current, with no Retry."""
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryHarness,
        _active_library_screen,
        _seed_conversations,
        _wait_for_condition,
        _wait_for_library_shell,
        _wait_for_selector,
    )

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-31275")
    for title in ("Kept one", "Kept two", "Trashed three"):
        db.add_media_with_keywords(
            title=title, content=title, media_type="article", keywords=[]
        )
    trashed_id, _, _ = db.add_media_with_keywords(
        title="Restored item",
        content="restored body",
        media_type="article",
        keywords=[],
    )
    assert db.mark_as_trash(trashed_id) is True

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=[])
    app.media_reading_scope_service = MediaReadingScopeService(
        LocalMediaReadingService(db), None
    )
    host = LibraryHarness(app)

    try:
        async with host.run_test(size=(100, 30)) as pilot:
            screen = _active_library_screen(host)
            await _wait_for_library_shell(screen, pilot)
            screen.query_one("#library-row-browse-media", Button).press()
            normal = screen._library_media_browse_controller
            await _wait_for_first_media_page(screen, pilot)
            assert len(normal.retained_items) == 3

            screen.query_one("#library-media-trash-open", Button).press()
            trash = screen._library_media_trash_browse_controller
            await _wait_for_condition(
                pilot,
                lambda: trash.state.applied_result is not None,
                message="Initial Trash page never applied.",
            )
            await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
            screen.query_one("#library-media-trash-restore", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: (
                    trash.state.applied_result is not None
                    and trash.state.applied_result.total == 0
                ),
                message="Post-Restore Trash page never applied.",
            )

            await _wait_for_trash_painted(screen, pilot)
            screen.query_one("#library-media-trash-back", Button).press()
            await _wait_for_condition(
                pilot,
                lambda: (
                    screen._media_state.view == "list"
                    and not normal.loading
                    and bool(screen.query("#library-media-canvas"))
                ),
                message="Media list never returned from Trash.",
            )
            await _wait_for_selector(screen, pilot, "#library-media-row-0")
            await pilot.pause()

            assert normal.freshness == "fresh"
            assert len(normal.retained_items) == 4
            assert {str(item["title"]) for item in normal.retained_items} == {
                "Kept one",
                "Kept two",
                "Trashed three",
                "Restored item",
            }
            assert not screen.query("#library-media-retry")
            painted = _compositor_text(host.export_screenshot(simplify=True))
            assert "Media changed" not in painted
            assert "Page boundary is unknown" not in painted
            assert "Restored item" in painted
    finally:
        db.close_connection()


# ---------------------------------------------------------------------------
# task-28015 (critique #4): with one trashed item the 1fr list held ~36 blank
# rows between the row and its Restore action, and the heading clipped the
# item count to "Local Trash · 1 i" at the Items pane's real width.
# ---------------------------------------------------------------------------


def _one_trash_item():
    return [
        {
            "id": "local:media:1",
            "backing_media_id": 1,
            "title": "Trashed item 01",
            "media_type": "document",
            "trash_date": "2026-08-10T12:00:00+00:00",
        }
    ]


async def _open_trash_production(host, pilot, items):
    """Drive the real screen (production stylesheet) into Trash over `items`."""
    from Tests.UI.test_library_shell import (
        _active_library_screen,
        _wait_for_condition,
        _wait_for_library_shell,
    )

    screen = _active_library_screen(host)
    await _wait_for_library_shell(screen, pilot)
    feed = _MountedTrashFeed(list(items))
    feed.install(host.app_instance.media_reading_scope_service)
    screen.query_one("#library-row-browse-media", Button).press()
    await _wait_for_first_media_page(screen, pilot)
    screen.query_one("#library-media-trash-open", Button).press()
    controller = screen._library_media_trash_browse_controller
    await _wait_for_condition(
        pilot,
        lambda: controller.state.applied_result is not None,
        message="Trash page never applied.",
    )
    await _wait_for_trash_focus(screen, pilot, "library-media-trash-row-0")
    assert screen.query(f"#library-media-trash-row-{len(items) - 1}")
    await pilot.pause()
    await pilot.pause()
    return screen


def _trash_production_host():
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_library_shell import (
        LibraryProductionCSSHarness,
        _seed_conversations,
        _two_media_items,
    )

    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items())
    return LibraryProductionCSSHarness(app)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_actions_sit_under_the_last_row():
    """Restore renders beside the item, not ~36 rows below it (task-28015).

    The pinned vertical grammar is list -> pager -> actions (see
    ``test_media_trash_geometry_four_sizes_paints_all_fixed_controls``), and
    the pager is two rows, so "directly below the last row" means each block
    abuts the one above it: the pager within a row-margin of the last row and
    the actions immediately under the pager.
    """
    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        row = screen.query_one("#library-media-trash-row-0", Button)
        trash_list = screen.query_one("#library-media-trash-list")
        pager = screen.query_one("#library-media-trash-pager")
        actions = screen.query_one("#library-media-trash-actions")
        assert trash_list.region.bottom <= row.region.bottom + 2, (
            f"list={trash_list.region!r}, row={row.region!r}"
        )
        assert pager.region.y <= row.region.bottom + 2, (
            f"pager={pager.region!r}, row={row.region!r}"
        )
        assert actions.region.y <= pager.region.bottom, (
            f"actions={actions.region!r}, pager={pager.region!r}"
        )
        # The whole gap the critique measured (~36 blank rows) is gone.
        assert actions.region.y - row.region.bottom <= 4, (
            f"actions={actions.region!r}, row={row.region!r}"
        )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_header_paints_in_full():
    """The heading paints its whole label at the Items pane width (task-28015)."""
    from Tests.UI.test_library_media_render_fixes import _painted

    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        heading = screen.query_one("#library-media-trash-heading")
        painted = _painted(host, heading.region)
        assert "Local Trash · 1 item" in painted, painted


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_status_fold_recaps_the_list_so_actions_stay_inside():
    """A status fold appearing re-measures the cap (task-28015 review).

    The fold row is composed hidden and flips to shown one refresh later, so
    a cap measured before the flip is one row too generous -- with a full
    page (the cap binding) that pushed the actions toolbar past the canvas's
    ``overflow: hidden`` bottom and clipped Restore away entirely.
    """
    from Tests.UI.test_library_shell import _wait_for_condition, _wait_for_selector

    # TASK-41772: with no item open the Items pane takes the Reader's columns
    # (task-32217), so at 235 the status is 132 wide. The single sentence pair
    # fits its two rows there; three of them do not.
    long_copy = " ".join(
        [
            "Could not load this Trash page. The local source stayed available "
            "but its full recovery detail does not fit in the compact status area."
        ]
        * 3
    )
    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _forty_trash_items())
        controller = screen._library_media_trash_browse_controller
        scope = controller.state.requested_scope
        controller.state = fail_media_trash_request(
            begin_media_trash_request(controller.state, scope, origin="next"),
            scope,
            copy=long_copy,
        )
        screen._media_controller._sync_library_media_trash_state(None)
        await _wait_for_selector(screen, pilot, "#library-media-trash-status-fold")
        # Query fresh every poll: the sync recomposes the canvas, so a
        # captured child reference goes stale mid-wait.
        await _wait_for_condition(
            pilot,
            lambda: screen.query_one("#library-media-trash-status-fold").display,
            message="Long status never folded.",
        )
        await pilot.pause()
        await pilot.pause()

        fold = screen.query_one("#library-media-trash-status-fold", Static)
        canvas = screen.query_one("#library-media-trash-canvas")
        trash_list = screen.query_one("#library-media-trash-list")
        actions = screen.query_one("#library-media-trash-actions")
        assert len(screen.query(".library-media-trash-row")) == 20
        assert trash_list.max_scroll_y > 0  # the cap is binding
        assert actions.region.bottom <= canvas.region.bottom, (
            f"actions={actions.region!r}, canvas={canvas.region!r}, "
            f"list={trash_list.region!r}, fold={fold.region!r}"
        )
        painted = _compositor_text(host.export_screenshot(simplify=True))
        assert "Restore" in painted


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_trash_list_cap_follows_a_resize():
    """Shrinking the terminal re-measures the cap and keeps Restore inside."""
    from Tests.UI.test_library_shell import _wait_for_condition

    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _forty_trash_items())
        trash_list = screen.query_one("#library-media-trash-list")
        wide_cap = trash_list.styles.max_height.value

        await pilot.resize_terminal(100, 30)
        await pilot.pause()
        if not screen._media_state.reader_layout.items_open:
            grip = screen.query_one("#library-browse-items-grip", Button)
            grip.focus()
            await pilot.press("enter")
            await _wait_for_condition(
                pilot,
                lambda: screen._media_state.reader_layout.items_open,
                message="Items pane never reopened after the resize.",
            )
        trash_list = screen.query_one("#library-media-trash-list")
        await _wait_for_condition(
            pilot,
            lambda: trash_list.styles.max_height.value < wide_cap,
            message="The list cap never shrank with the terminal.",
        )
        await pilot.pause()

        canvas = screen.query_one("#library-media-trash-canvas")
        actions = screen.query_one("#library-media-trash-actions")
        assert actions.region.bottom <= canvas.region.bottom, (
            f"actions={actions.region!r}, canvas={canvas.region!r}"
        )
        painted = _compositor_text(host.export_screenshot(simplify=True))
        assert "Restore" in painted


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_tab_reaches_restore_from_a_trash_row():
    """AC#2: a keyboard path leads from a trash row to Restore."""
    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        screen.query_one("#library-media-trash-row-0", Button).focus()
        await pilot.pause()
        seen = []
        for _ in range(6):
            await pilot.press("tab")
            await pilot.pause()
            focused = host.focused
            seen.append(getattr(focused, "id", None))
            assert not isinstance(focused, Input), seen
            if seen[-1] == "library-media-trash-restore":
                break
        assert seen[-1] == "library-media-trash-restore", seen


# ---------------------------------------------------------------------------
# task-31635 (critique #5 items 2 and 3): the confirmation's deletion time
# reads like the row it came from, and the two Trash row actions are neither
# adjacent nor typographically alike -- plus keyboard access to both.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_media_trash_confirmation_dates_the_item_in_relative_words():
    """Item 2: the confirm reads "trashed 6h", the raw stamp lives in the tip.

    The row that opened this confirmation says "document · trashed 6h";
    the confirmation answered with a raw ISO timestamp, so the one screen
    named the same instant two different ways and neither matched the
    other. The absolute value is still available -- as the tooltip.
    """
    from datetime import datetime, timedelta, timezone

    trashed_at = datetime.now(timezone.utc) - timedelta(hours=6, minutes=3)
    raw = trashed_at.isoformat()
    records = [
        {
            "id": "local:media:11",
            "title": "Recently trashed",
            "type": "video",
            "trash_date": raw,
        }
    ]
    target = MediaTrashMutationTarget(
        stable_id="local:media:11",
        backing_media_id=11,
        title="Recently trashed",
        media_type="video",
        trash_date=raw,
        page_index=0,
    )
    app = _TrashCanvasApp(
        _trash_state(records=records, selected_id="local:media:11"),
        confirmation_target=target,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        time_identity = app.query_one(
            "#library-media-trash-delete-confirm-time", Static
        )
        assert time_identity.renderable == "trashed 6h"
        assert time_identity.tooltip == raw
        # The row this confirmation came from says exactly the same thing.
        assert "trashed 6h" in str(
            app.query_one("#library-media-trash-row-0", Button).label
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action_disabled_reason", ("", "Refresh Trash before changing this item.")
)
async def test_media_trash_delete_is_gapped_and_classed_apart_from_restore(
    action_disabled_reason,
):
    """Item 3: recovery and destruction are two cells and one class apart.

    They shared their adjacent line-pad cells (a NEGATIVE gap), so the
    irreversible action began one cell after the recoverable one ended, in
    the same weight -- at the pane's 32-cell floor, in both action states.
    """
    app = _TrashCanvasApp(
        _trash_state(),
        pager=_fresh_trash_pager(total=2, rows=2),
        action_disabled_reason=action_disabled_reason,
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        canvas = app.query_one("#library-media-trash-canvas")
        canvas.styles.width = 32
        await pilot.pause()
        await pilot.pause()
        restore = app.query_one("#library-media-trash-restore", Button)
        delete = app.query_one("#library-media-trash-delete", Button)
        assert delete.has_class("library-media-action-danger")
        assert delete.region.x - restore.region.right >= 2, (
            restore.region,
            delete.region,
        )
        # Both still whole inside the 32-cell Items floor: a gap that
        # clips the label it separates is not an improvement.
        assert canvas.region.contains_region(restore.region), (
            canvas.region,
            restore.region,
        )
        assert canvas.region.contains_region(delete.region), (
            canvas.region,
            delete.region,
        )
        painted = _compositor_text(app.export_screenshot(simplify=True))
        assert "Restore" in painted
        assert "Delete forever" in painted


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_keys_restore_and_arm_permanent_delete():
    """Item 3: "r" and "x" do what the two Trash row actions do.

    Both actions were mouse-or-Tab only -- Tab from a row needed six
    presses to reach Restore (the test above this block) and the footer
    named neither.
    """
    from Tests.UI.test_library_shell import _wait_for_condition

    restored: list[dict[str, object]] = []

    host = _trash_production_host()

    async def restore_media_item(_service: object, **kwargs: object):
        restored.append(dict(kwargs))
        return {"id": int(kwargs["media_id"]), "title": "Trashed item 01"}

    host.app_instance.media_reading_scope_service.restore_media_item = types.MethodType(
        restore_media_item,
        host.app_instance.media_reading_scope_service,
    )

    async with host.run_test(size=(100, 30)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        controller = screen._library_media_trash_browse_controller
        screen.query_one("#library-media-trash-row-0", Button).focus()
        await pilot.pause()

        # "x" arms the same confirmation the button opens...
        await pilot.press("x")
        await _wait_for_condition(
            pilot,
            lambda: controller.state.confirmation_target is not None,
            message='"x" never armed the permanent-delete confirmation.',
        )
        await pilot.press("escape")
        await _wait_for_condition(
            pilot,
            lambda: controller.state.confirmation_target is None,
            message="Escape never cancelled the armed confirmation.",
        )

        # ...and "r" runs the same restore.
        screen.query_one("#library-media-trash-row-0", Button).focus()
        await pilot.pause()
        await pilot.press("r")
        await _wait_for_condition(
            pilot,
            lambda: bool(restored),
            message='"r" never reached the restore seam.',
        )
        assert restored[0]["media_id"] == 1


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile  # TASK-41772: _build_test_app reads config
async def test_media_trash_footer_advertises_the_restore_and_delete_keys():
    """Item 3: the keys are announced where every other Library key is.

    Honest-footer rule (task-28005): they appear only while the actions
    they invoke are genuinely pressable, so a stale page drops both chips
    rather than teaching a key that no-ops.
    """
    host = _trash_production_host()
    async with host.run_test(size=(235, 52)) as pilot:
        screen = await _open_trash_production(host, pilot, _one_trash_item())
        shortcuts = screen._library_footer_shortcuts_for_current_state()
        assert ("r", "restore") in shortcuts, shortcuts
        assert ("x", "delete") in shortcuts, shortcuts
        painted = _compositor_text(host.export_screenshot(simplify=True))
        assert "restore" in painted
        assert "delete" in painted

        controller = screen._library_media_trash_browse_controller
        controller.state = dataclasses.replace(
            controller.state,
            freshness="stale",
            stale_copy="List may be out of date.",
        )
        screen._media_controller._sync_library_media_trash_state(None)
        await pilot.pause()
        stale_shortcuts = screen._library_footer_shortcuts_for_current_state()
        assert ("r", "restore") not in stale_shortcuts, stale_shortcuts
        assert ("x", "delete") not in stale_shortcuts, stale_shortcuts
