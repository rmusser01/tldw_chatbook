"""Contract tests for the Library review-set picker dialog (task-28243).

The dialog is dumb: it renders pre-computed ``(set_id, name, progress_label,
active)`` rows (built by ``build_picker_rows``) and dismisses with an
``(action, set_id)`` decision -- ``("open", id)`` to resume/switch,
``("dismiss", id)`` to soft-delete, or ``None`` on cancel. All service work
happens in the screen's worker, never here.
"""

from __future__ import annotations

import time

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, Static

from tldw_chatbook.Widgets.Library.library_review_set_picker import (
    LibraryReviewSetPickerDialog,
)
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp

ROWS = [
    ("s1", "All media", "2 of 5 · 1 reviewed", True),
    ("s2", "pdf items", "All 3 reviewed", False),
]

_UNSET = object()
"""``ModalHarness``'s "no count given" default (TASK-34000.36 L-34): the
dialog is then built exactly as before the keyword existed, while an explicit
``None`` still goes through the keyword."""


class ModalHarness(App[None]):
    """Minimal host capturing the picker's typed dismissal result."""

    def __init__(
        self,
        rows: list[tuple[str, str, str, bool]],
        *,
        read_later_count: object = _UNSET,
    ) -> None:
        super().__init__()
        self.rows = rows
        self.read_later_count = read_later_count
        self.results: list[tuple[str, str] | None] = []

    def compose(self) -> ComposeResult:
        yield Static("Library")

    def show(self) -> None:
        if self.read_later_count is _UNSET:
            dialog = LibraryReviewSetPickerDialog(self.rows)
        else:
            dialog = LibraryReviewSetPickerDialog(
                self.rows, read_later_count=self.read_later_count
            )
        self.push_screen(dialog, callback=self.results.append)


async def _until(pilot, predicate, message, seconds: float = 5.0) -> None:
    """Poll ``predicate`` until true; no focus or result check rests on one pause.

    ``message`` may be a zero-argument callable, evaluated only on timeout so
    it reports the state that was stuck.
    """
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(message() if callable(message) else message)
        await pilot.pause(0.02)


class _StyledModalHarness(ModalHarness, ConsolidatedCSSApp):
    """``ModalHarness`` with the app stylesheets, for painted claims.

    The picker's own rules are ``BUNDLED_CSS`` (the widget-defaults sheets
    ``ConsolidatedCSSApp`` registers); without them the dialog lays out
    full-screen. Task 1's ``_StyledItemsApp`` is the precedent.
    """

    CSS_PATH = list(APP_STYLESHEETS)


def _painted(app, region) -> str:
    strips = list(app.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text.rstrip()
        for y in range(region.y, min(region.bottom, len(strips)))
    )


@pytest.mark.asyncio
async def test_rows_render_name_progress_and_active_marker() -> None:
    app = ModalHarness(ROWS)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        opens = list(app.screen.query(".library-review-set-open"))
        labels = [str(button.label) for button in opens]

        assert len(opens) == 2
        assert "All media" in labels[0] and "2 of 5 · 1 reviewed" in labels[0]
        assert labels[0].startswith("✓")  # the active set carries the marker
        assert "pdf items" in labels[1] and not labels[1].startswith("✓")


@pytest.mark.asyncio
async def test_picking_a_set_dismisses_with_open_decision() -> None:
    app = ModalHarness(ROWS)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        opens = list(app.screen.query(".library-review-set-open"))
        opens[1].press()
        await pilot.pause()

        assert app.results == [("open", "s2")]


@pytest.mark.asyncio
async def test_dismiss_button_dismisses_with_dismiss_decision() -> None:
    app = ModalHarness(ROWS)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        dismisses = list(app.screen.query(".library-review-set-dismiss"))
        assert len(dismisses) == 2
        dismisses[0].press()
        await pilot.pause()

        assert app.results == [("dismiss", "s1")]


@pytest.mark.asyncio
async def test_empty_rows_show_empty_copy_and_close_returns_none() -> None:
    app = ModalHarness([])
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        copy = str(
            app.screen.query_one("#library-review-set-picker-empty", Static).renderable
        )
        assert "No saved review sets" in copy
        assert not list(app.screen.query(".library-review-set-open"))

        app.screen.query_one("#library-review-set-picker-close", Button).press()
        await pilot.pause()
        assert app.results == [None]


@pytest.mark.asyncio
async def test_read_later_action_dismisses_with_read_later_decision() -> None:
    """The picker's "Review read-later" action resolves its own decision.

    task-28244: the picker is the set hub, so the action lives in its
    actions row -- present even with no saved sets, since the read-later
    queue is independent of them.
    """
    app = ModalHarness([])
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        app.screen.query_one(
            "#library-review-set-picker-read-later", Button
        ).press()
        await pilot.pause()

        assert app.results == [("read_later", "")]


@pytest.mark.asyncio
async def test_escape_cancels_with_none() -> None:
    app = ModalHarness(ROWS)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

        assert app.results == [None]


@pytest.mark.asyncio
async def test_many_rows_scroll_and_close_stays_reachable() -> None:
    # Qodo #2337: rows must live in a scrolling region so a long set list
    # cannot push lower rows and the Close action past the modal's height cap.
    rows = [
        (f"s{n}", f"Set {n}", "1 of 1 · 0 reviewed", False) for n in range(40)
    ]
    app = ModalHarness(rows)
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        modal = app.screen
        scroll = modal.query_one("#library-review-set-picker-rows")
        assert len(scroll.query(".library-review-set-row")) == 40
        actions = modal.query_one("#library-review-set-picker-actions")
        assert scroll not in actions.ancestors  # Close is outside the scroll

        close = modal.query_one("#library-review-set-picker-close", Button)
        close.press()
        await pilot.pause()
        assert app.results == [None]


@pytest.mark.asyncio
async def test_markup_in_set_names_renders_literally() -> None:
    # Set names derive from user search queries -- hostile markup must not
    # style the label or crash compose (home/library escape_markup lesson).
    app = ModalHarness([("s1", "[red]evil[/red]", "1 of 1 · 0 reviewed", False)])
    async with app.run_test(size=(100, 30)) as pilot:
        app.show()
        await pilot.pause()
        button = app.screen.query_one(".library-review-set-open", Button)

        assert "[red]evil[/red]" in str(button.label)


# --- TASK-34000.36 (L-34): the entry point names the read-later count -----


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "label"),
    [(None, "Review read-later"), (3, "Review read-later (3)")],
)
async def test_read_later_action_names_the_queue_count(count, label) -> None:
    """AC#6b. RED on 5f89b829c1: TypeError, no ``read_later_count``."""
    app = ModalHarness([], read_later_count=count)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show()
        await pilot.pause()
        button = app.screen.query_one("#library-review-set-picker-read-later", Button)
        assert str(button.label) == label
        assert not button.disabled
        assert not app.screen.query("#library-review-set-picker-read-later-reason")


@pytest.mark.asyncio
async def test_read_later_action_is_disabled_with_a_reason_when_nothing_is_saved() -> None:
    """Review Focus 1: an empty queue is a disabled "○" action with its reason
    painted right above it, never a press that opens nothing. The reason wears
    the Library's shared disabled-reason style."""
    from tldw_chatbook.Library.review_set_state import READ_LATER_EMPTY_REASON

    app = _StyledModalHarness([], read_later_count=0)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show()
        await pilot.pause()
        reason_id = "#library-review-set-picker-read-later-reason"
        await _until(
            pilot,
            lambda: app.screen.query_one(reason_id, Static).region.height > 0,
            "the reason line never laid out",
        )
        button = app.screen.query_one("#library-review-set-picker-read-later", Button)
        assert str(button.label) == "○ Review read-later (0)"
        assert button.disabled
        reason = app.screen.query_one(reason_id, Static)
        assert str(reason.renderable) == READ_LATER_EMPTY_REASON
        assert reason.has_class("library-disabled-reason")
        painted = _painted(app, reason.region)
        assert " ".join(painted.split()) == READ_LATER_EMPTY_REASON, painted
        actions = app.screen.query_one("#library-review-set-picker-actions")
        assert reason.region.bottom == actions.region.y  # directly above it
        assert "○ Review read-later (0)" in _painted(app, button.region)


@pytest.mark.asyncio
async def test_read_later_action_by_key_dismisses_with_read_later_decision() -> None:
    """The user's Enter on the counted action resolves the same decision."""
    app = ModalHarness([], read_later_count=2)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show()
        await pilot.pause()
        button = app.screen.query_one("#library-review-set-picker-read-later", Button)
        button.focus()
        await _until(pilot, lambda: app.screen.focused is button, "the action never took focus")
        await pilot.press("enter")
        await _until(pilot, lambda: app.results == [("read_later", "")], f"no decision: {app.results!r}")


def _picker_regions(app) -> str:
    screen = app.screen
    return ", ".join(
        f"{name}={tuple(screen.query_one(selector).region)}"
        for name, selector in (
            ("dialog", "#library-review-set-picker-dialog"),
            ("rows", "#library-review-set-picker-rows"),
            ("actions", "#library-review-set-picker-actions"),
        )
    )


def _actions_painted_inside_the_dialog(app) -> bool:
    screen = app.screen
    dialog = screen.query_one("#library-review-set-picker-dialog")
    actions = screen.query_one("#library-review-set-picker-actions")
    if actions.region.height == 0:
        return False
    if not dialog.content_region.contains_region(actions.region):
        return False
    painted = _painted(app, actions.region)
    return "○ Review read-later (0)" in painted and "Close" in painted


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
async def test_many_saved_sets_never_push_the_actions_out_of_the_picker(size) -> None:
    """TASK-34000.36 L-34 fix round 1: the empty-queue reason line takes two
    rows, and a fixed 20-row cap on the set list let a long list push the
    actions row past the dialog's 80% ceiling. The list now gets the space
    that is left, so the actions row paints inside the dialog at both sizes
    and the list scrolls instead.

    RED on 62786912e5 at 80x24: the actions row lies below the dialog's
    content; 120x36 had room already (a guard).
    """
    rows = [(f"s{n}", f"Set {n}", "1 of 1 · 0 reviewed", False) for n in range(40)]
    app = _StyledModalHarness(rows, read_later_count=0)
    async with app.run_test(size=size) as pilot:
        app.show()
        await pilot.pause()
        await _until(
            pilot,
            lambda: _actions_painted_inside_the_dialog(app),
            lambda: f"actions not painted inside the dialog at {size}: {_picker_regions(app)}",
        )
        screen = app.screen
        reason = screen.query_one("#library-review-set-picker-read-later-reason")
        assert screen.query_one("#library-review-set-picker-dialog").content_region.contains_region(
            reason.region
        )
        scroll = screen.query_one("#library-review-set-picker-rows")
        assert 0 < scroll.region.height < 40  # the list scrolls; it is not hidden
        assert scroll.max_scroll_y > 0


@pytest.mark.asyncio
async def test_a_few_saved_sets_keep_the_picker_compact() -> None:
    """Guard for the fix above: capping the list at the space left must not
    stretch a short list to fill it (the dialog stays as tall as its content).
    """
    rows = [(f"s{n}", f"Set {n}", "1 of 1 · 0 reviewed", False) for n in range(2)]
    app = _StyledModalHarness(rows, read_later_count=3)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show()
        await pilot.pause()
        scroll_id = "#library-review-set-picker-rows"
        await _until(
            pilot,
            lambda: app.screen.query_one(scroll_id).region.height == 2,
            lambda: f"the two-set list is not two rows tall: {_picker_regions(app)}",
        )
        dialog = app.screen.query_one("#library-review-set-picker-dialog")
        assert dialog.region.height < 19, _picker_regions(app)  # below the 80% ceiling


@pytest.mark.asyncio
async def test_resizing_the_terminal_refits_the_set_list() -> None:
    """The list's cap follows the room left as the terminal changes size:
    it grows back to the 20-row ceiling when there is room, and shrinks
    again so the actions row stays painted when there is not."""
    rows = [(f"s{n}", f"Set {n}", "1 of 1 · 0 reviewed", False) for n in range(40)]
    app = _StyledModalHarness(rows, read_later_count=0)
    async with app.run_test(size=(80, 24)) as pilot:
        app.show()
        await pilot.pause()
        await _until(
            pilot,
            lambda: _actions_painted_inside_the_dialog(app),
            lambda: f"actions not painted at 80x24: {_picker_regions(app)}",
        )
        scroll_id = "#library-review-set-picker-rows"
        await pilot.resize_terminal(120, 36)
        await _until(
            pilot,
            lambda: app.screen.query_one(scroll_id).region.height == 20,
            lambda: f"the list never grew back at 120x36: {_picker_regions(app)}",
        )
        await _until(
            pilot,
            lambda: _actions_painted_inside_the_dialog(app),
            lambda: f"actions not painted at 120x36: {_picker_regions(app)}",
        )
        await pilot.resize_terminal(80, 24)
        await _until(
            pilot,
            lambda: _actions_painted_inside_the_dialog(app),
            lambda: f"actions not painted after shrinking to 80x24: {_picker_regions(app)}",
        )
