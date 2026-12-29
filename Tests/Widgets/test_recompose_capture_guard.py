# test_recompose_capture_guard.py
# Description: Regression coverage for RecomposeCaptureGuard's exception logging.
"""
PR #905 review (finding 3): ``RecomposeCaptureGuard`` used to log capture
release/sweep failures with ``logger.debug(..., exc_info=True)``. Loguru does
not honor the stdlib ``exc_info`` kwarg -- it is bound as an opaque "extra"
field instead of triggering traceback formatting -- so the traceback was
silently dropped, defeating the whole point of logging it. The fix uses
loguru's own mechanism, ``logger.opt(exception=True)``.
"""

from __future__ import annotations

import asyncio
import io

import pytest
from loguru import logger
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Static

from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard


@pytest.fixture
def loguru_sink():
    """Capture loguru output into an in-memory buffer for one test."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level="DEBUG", format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


class _FailingApp:
    """Minimal stand-in whose capture_mouse always raises, to hit the log line."""

    def capture_mouse(self, widget) -> None:
        raise RuntimeError("capture_mouse boom")


class _GuardHost(RecomposeCaptureGuard):
    """Bare host exercising the mixin's logging without any real Textual app."""

    def __init__(self) -> None:
        self.app = _FailingApp()


def test_release_own_capture_failure_logs_traceback_via_loguru_opt(loguru_sink) -> None:
    """``_release_own_capture_if_any`` must attach a real traceback on failure.

    Regression for the exc_info=True bug: before the fix this assertion is
    RED because loguru's stdlib-style ``exc_info=True`` kwarg is bound as an
    inert "extra" field rather than formatting a traceback, so the emitted
    line never contains ``RuntimeError`` or ``capture_mouse boom`` -- the
    failure is logged with its cause silently discarded.
    """
    host = _GuardHost()

    # _capture_is_within_self must see a captured widget that is "within"
    # self for the guarded capture_mouse(None) call (and its except branch)
    # to run at all.
    host._capture_is_within_self = lambda captured: True  # type: ignore[method-assign]

    host._release_own_capture_if_any(context="before recompose")

    output = loguru_sink.getvalue()
    assert "mouse-capture release before recompose skipped" in output
    assert "RuntimeError" in output
    assert "capture_mouse boom" in output
    assert "Traceback" in output


# ---- Keeping focus across a guarded widget's own rebuild (TASK-33621.12) ----
#
# Live, closing Console's Save .md… prompt re-synced the Conversations tray,
# whose recompose removed the focused row control. Textual's automatic
# `_reset_focus` then moved focus to whatever preceded it in the focus chain --
# the section toggle, "New conversation", even the Console header's Settings
# control, where a following Enter opened Settings. An opted-in guard puts
# focus back on the same-id replacement once its rebuild has mounted.


class _SlowTeardown(Static):
    """Holds the rebuild's teardown open, as a large tray's rebuild does."""

    async def on_unmount(self) -> None:
        await asyncio.sleep(0.2)


class _KeepsFocusRows(RecomposeCaptureGuard, Vertical):
    RECOMPOSE_KEEPS_FOCUS = True
    DEFAULT_CSS = "_KeepsFocusRows { height: auto; }"

    def compose(self) -> ComposeResult:
        yield _SlowTeardown("slow teardown")
        yield Button("Row", id="rebuild-row")


class _DefaultRows(_KeepsFocusRows):
    RECOMPOSE_KEEPS_FOCUS = False


class _RebuildHost(App[None]):
    def __init__(self, rows_class: type[Vertical], *, rows_first: bool = False) -> None:
        super().__init__()
        self._rows_class = rows_class
        self._rows_first = rows_first

    def compose(self) -> ComposeResult:
        if self._rows_first:
            # The row is first in the focus chain, so Textual's reset wraps
            # around to the LAST focusable control ("elsewhere").
            yield self._rows_class()
            yield Button("Outside", id="outside")
        else:
            # Precedes the rows in the focus chain, so it is where Textual's
            # reset sends focus when the focused row is torn down.
            yield Button("Outside", id="outside")
            yield self._rows_class()
        # Follows the rows: never the reset target in the default order --
        # the stand-in for the Console composer a row selection focuses.
        yield Button("Elsewhere", id="elsewhere")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rows_class", "expected_id"),
    [(_KeepsFocusRows, "rebuild-row"), (_DefaultRows, "outside")],
    ids=["opted-in", "default"],
)
async def test_rebuild_returns_focus_to_the_same_id_replacement_when_opted_in(
    rows_class, expected_id
) -> None:
    app = _RebuildHost(rows_class)
    async with app.run_test() as pilot:
        rows = app.query_one(rows_class)
        original = app.query_one("#rebuild-row", Button)
        original.focus()
        await pilot.pause()
        assert app.focused is original

        rows.refresh(recompose=True)
        await pilot.pause(0.6)

        focused = app.focused
        assert focused is not original, "the rebuild did not replace the row"
        assert focused is not None and focused.id == expected_id, focused
        assert rows.recompose_in_flight is False


@pytest.mark.asyncio
async def test_rebuild_never_pulls_focus_that_was_elsewhere_before_it() -> None:
    """Only a rebuild that removed the focused control restores anything."""
    app = _RebuildHost(_KeepsFocusRows)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsFocusRows)
        outside = app.query_one("#outside", Button)
        outside.focus()
        await pilot.pause()

        rows.refresh(recompose=True)
        await pilot.pause(0.6)

        assert app.focused is outside


async def _wait_for_teardown(rows) -> None:
    # Plain sleeps: `pilot.pause()` first waits for the screen to go idle,
    # which only happens once the whole rebuild has finished.
    for _ in range(100):
        if rows.recompose_in_flight:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("the rebuild never started its teardown")


@pytest.mark.asyncio
async def test_rebuild_leaves_focus_that_moved_on_purpose_during_it() -> None:
    """Focus moved deliberately mid-rebuild is not pulled back to the row.

    Selecting a Console conversation focuses the composer while the tray is
    still rebuilding. The first opt-in refocused the row whenever focus sat
    outside the rebuilt widget, so the composer lost focus and the next keys
    went to the row (2026-09-30 review: 3 of 3 Pilot clicks, 4 of 14 live).
    Only focus still where Textual's reset put it may be taken back.
    """
    app = _RebuildHost(_KeepsFocusRows)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsFocusRows)
        elsewhere = app.query_one("#elsewhere", Button)
        app.query_one("#rebuild-row", Button).focus()
        await pilot.pause()

        rows.refresh(recompose=True)
        await _wait_for_teardown(rows)
        elsewhere.focus()
        await pilot.pause(0.6)

        assert rows.recompose_in_flight is False
        assert app.focused is elsewhere, app.focused


@pytest.mark.asyncio
async def test_rebuild_refocuses_after_a_reset_that_wrapped_around() -> None:
    """The row is first in the chain, so the reset wraps to the last control.

    The guard predicts where Textual's reset will land; this pins that the
    prediction follows the wrap-around, or the row would never be restored.
    """
    app = _RebuildHost(_KeepsFocusRows, rows_first=True)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsFocusRows)
        original = app.query_one("#rebuild-row", Button)
        original.focus()
        await pilot.pause()

        rows.refresh(recompose=True)
        await _wait_for_teardown(rows)
        assert app.focused is app.query_one("#elsewhere", Button), (
            "Textual's reset no longer wraps to the last control"
        )
        await pilot.pause(0.6)

        focused = app.focused
        assert focused is not original and focused is not None
        assert focused.id == "rebuild-row", focused


@pytest.mark.asyncio
async def test_a_move_queued_behind_a_busy_app_still_wins() -> None:
    """The restore happens as the rebuild ends -- it is never queued.

    ``Widget.focus`` only queues the change on the app (``call_later``), so a
    move requested during the rebuild can be applied after it has finished
    when the app is busy -- traced in the Console, where the composer's
    focus arrived 340 ms into the tray's rebuild. The restore must not join
    that queue behind the move, or it lands last and overrides it.
    """
    app = _RebuildHost(_KeepsFocusRows)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsFocusRows)
        elsewhere = app.query_one("#elsewhere", Button)
        app.query_one("#rebuild-row", Button).focus()
        await pilot.pause()

        async def keep_the_app_busy_until_rebuilt() -> None:
            for _ in range(200):
                if not rows.recompose_in_flight:
                    return
                await asyncio.sleep(0.005)

        rows.refresh(recompose=True)
        await _wait_for_teardown(rows)
        app.call_later(keep_the_app_busy_until_rebuilt)
        elsewhere.focus()
        await pilot.pause(0.6)

        assert rows.recompose_in_flight is False
        assert app.focused is elsewhere, app.focused


# ---- A rebuild that keeps one child mounted (TASK-33622.6 review) ----------
#
# The Console tray's rebuild keeps its mounted filter row so typing survives a
# search. That row stays in the focus chain, so when the rebuild removes a
# focused row control, Textual's reset lands on the kept row's control. The
# guard predicted the reset as if every child were removed, so its
# prediction missed and it never restored focus: the kept filter input held
# focus, and the next key typed there ('m' for the row menu) started a search.


class _KeepsItsFirstChild:
    """Rebuild every child except the first, as the Console tray keeps its filter row."""

    def _recompose_kept_child(self):
        return self.query_one("#kept-control") if self.children else None

    async def recompose(self) -> None:
        from textual.compose import compose

        kept = self._recompose_kept_child()
        async with self.batch():
            await self.remove_children(
                [child for child in self.children if child is not kept]
            )
            nodes = [node for node in compose(self) if node.id != "kept-control"]
            await self.mount_all(nodes, after=kept)


class _KeepsOneChild(RecomposeCaptureGuard, _KeepsItsFirstChild, Vertical):
    RECOMPOSE_KEEPS_FOCUS = True
    DEFAULT_CSS = "_KeepsOneChild { height: auto; }"

    def compose(self) -> ComposeResult:
        # Precedes the row in the focus chain and survives the rebuild, so it
        # is where Textual's reset sends focus when the row is torn down.
        yield Button("Kept", id="kept-control")
        yield _SlowTeardown("slow teardown")
        yield Button("Row", id="rebuild-row")


@pytest.mark.asyncio
async def test_a_rebuild_that_keeps_a_child_returns_focus_from_it() -> None:
    """Textual's reset lands on the kept child; the guard still restores the row."""
    app = _RebuildHost(_KeepsOneChild)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsOneChild)
        kept = app.query_one("#kept-control", Button)
        original = app.query_one("#rebuild-row", Button)
        original.focus()
        await pilot.pause()
        assert app.focused is original

        rows.refresh(recompose=True)
        await _wait_for_teardown(rows)
        assert app.focused is kept, (
            f"setup: Textual's reset no longer lands on the kept child ({app.focused})"
        )
        await pilot.pause(0.6)

        assert kept.is_attached, "setup: the rebuild did not keep the child"
        focused = app.focused
        assert focused is not original and focused is not None
        assert focused.id == "rebuild-row", f"focus was left on {focused}"


@pytest.mark.asyncio
async def test_a_rebuild_leaves_focus_on_the_child_it_keeps() -> None:
    """Focus already on the kept child is never touched: nothing it holds is removed."""
    app = _RebuildHost(_KeepsOneChild)
    async with app.run_test() as pilot:
        rows = app.query_one(_KeepsOneChild)
        kept = app.query_one("#kept-control", Button)
        kept.focus()
        await pilot.pause()

        assert rows._focus_to_keep() is None
        rows.refresh(recompose=True)
        await pilot.pause(0.6)

        assert rows.recompose_in_flight is False
        assert app.focused is kept, app.focused


class _ParkedFocusScreen(BaseAppScreen):
    def compose_content(self) -> ComposeResult:
        yield Button("Outside", id="outside")
        yield _KeepsFocusRows()
        yield Button("Chosen", id="chosen")


class _ParkedFocusHost(App[None]):
    async def on_mount(self) -> None:
        await self.push_screen(_ParkedFocusScreen(self, "home"))


@pytest.mark.asyncio
async def test_a_rebuild_does_not_turn_parked_focus_into_a_choice() -> None:
    """Focus Textual parked on a row is not where the user put it (TASK-49587).

    A Notes repaint reads ``focus_place`` to tell the two apart, so the rebuild
    puts focus back on the row's replacement but leaves that alone.
    """
    app = _ParkedFocusHost()
    async with app.run_test() as pilot:
        screen = app.screen
        chosen = screen.query_one("#chosen", Button)
        chosen.focus()
        await pilot.pause()
        await chosen.remove()
        row = screen.query_one("#rebuild-row", Button)
        assert screen.focused is row, f"setup: focus parked on {screen.focused}"
        assert screen.focus_place is chosen

        screen.query_one(_KeepsFocusRows).refresh(recompose=True)
        await pilot.pause(0.6)

        assert screen.focused is not row, "setup: the rows were not rebuilt"
        row = screen.query_one("#rebuild-row", Button)
        assert screen.focused is row
        assert screen.focus_place is chosen

        row.focus()  # now it is a choice, and the rebuild moves it along
        await pilot.pause()
        screen.query_one(_KeepsFocusRows).refresh(recompose=True)
        await pilot.pause(0.6)
        assert screen.focused is not row
        assert screen.focus_place is screen.focused


# ---- A prompt opened from a list row (Qodo #2932, checkpoint review) --------
#
# A modal restores focus to the widget that was focused under it, and falls
# back to that widget's DOM id when a rebuild has replaced it. A list row's id
# is positional, so a rebuild that reordered the list while the prompt was up
# sent focus to whichever item now held the slot. A row carrying its own
# `focus_identity` is found again by that identity, or -- when its item left
# the list -- replaced by the stand-in `resolve_focus_anchor` picks.


class _KeyedRows(RecomposeCaptureGuard, Vertical):
    RECOMPOSE_KEEPS_FOCUS = True
    DEFAULT_CSS = "_KeyedRows { height: auto; }"

    def __init__(self, keys: tuple[str, ...]) -> None:
        super().__init__()
        self.keys = keys

    def compose(self) -> ComposeResult:
        for index, key in enumerate(self.keys):
            row = Button(key, id=f"keyed-row-{index}")
            row.focus_identity = f"keyed-row:{key}"
            row.row_key = key
            yield row


def _prompt_class():
    from textual.screen import ModalScreen

    from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

    class _Prompt(SafeModalDismissMixin, ModalScreen[None]):
        SAFE_MODAL_CONTENT = "#prompt-box"
        BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

        def compose(self) -> ComposeResult:
            with Vertical(id="prompt-box"):
                yield Button("OK", id="prompt-ok")

    return _Prompt


class _PromptHost(App[None]):
    def compose(self) -> ComposeResult:
        yield Button("Outside", id="outside")
        yield _KeyedRows(("a", "b", "c"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("focused_key", "keys_after", "expected_key"),
    [
        ("b", ("c", "a", "b"), "b"),  # reordered: its own row, wherever it went
        ("b", ("a", "c"), "c"),  # left the list: the row now in its place
        ("c", ("a", "b"), "b"),  # the last row left: the nearest row
    ],
    ids=["reordered", "left-the-list", "last-row-left"],
)
async def test_closing_a_prompt_returns_focus_to_the_openers_item(
    focused_key, keys_after, expected_key
) -> None:
    app = _PromptHost()
    async with app.run_test() as pilot:
        main = app.screen
        rows = app.query_one(_KeyedRows)
        (opener,) = [row for row in rows.query(Button) if row.row_key == focused_key]
        opener.focus()
        await pilot.pause()
        app.push_screen(_prompt_class()())
        await pilot.pause(0.2)
        assert app.screen is not main

        rows.keys = keys_after
        rows.refresh(recompose=True)
        await pilot.pause(0.6)
        assert not opener.is_attached and not rows.recompose_in_flight
        await pilot.press("escape")
        await pilot.pause(0.3)

        assert app.screen is main
        focused = app.focused
        assert focused is not None and focused.is_attached, focused
        assert getattr(focused, "row_key", None) == expected_key, (
            f"focus went to {focused.id} (item {getattr(focused, 'row_key', None)!r})"
        )


class _ScrolledList(RecomposeCaptureGuard, Vertical):
    RECOMPOSE_KEEPS_SCROLL = "#rows"
    DEFAULT_CSS = "#rows { height: 1fr; overflow-y: auto; }"
    count = 40
    starts_over = ""

    def compose(self) -> ComposeResult:
        if self.starts_over == "during":
            self.forget_scroll()
        with Vertical(id="rows"):
            for index in range(self.count):
                yield Static(f"row {index}", id=f"row-{index}")


class _ListHost(App[None]):
    def compose(self) -> ComposeResult:
        yield _ScrolledList()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("starts_over", "on_top"),
    [
        pytest.param("", "row-6", id="stays where it was"),
        pytest.param("before", "row-0", id="told to start over"),
        pytest.param("during", "row-0", id="told so while it is rebuilt"),
    ],
)
async def test_a_rebuilt_list_is_in_its_place_from_its_first_layout_on(
    starts_over, on_top
) -> None:
    """TASK-49936: one frame at the top, and a click there hits another row."""
    app = _ListHost()
    async with app.run_test(size=(40, 24)) as pilot:
        canvas = app.query_one(_ScrolledList)
        old = canvas.query_one("#rows")
        old.scroll_to(y=6, animate=False, force=True, immediate=True)
        await pilot.pause()
        shown = []
        layout = app.screen._refresh_layout

        def seen(*args, **kwargs):
            layout(*args, **kwargs)
            shown.append(app.screen.get_widget_at(1, 0)[0].id)

        app.screen._refresh_layout = seen
        scrolled = []
        canvas.watch(old, "scroll_y", lambda: scrolled.append(1), init=False)
        canvas.starts_over = starts_over
        if starts_over == "before":
            canvas.forget_scroll()
        canvas.refresh(recompose=True)
        await pilot.pause(0.5)

        rows = canvas.query_one("#rows")
        assert rows is not old and shown and set(shown) == {on_top}
        assert not scrolled, "this looks as if the user had scrolled"
        # The wheel goes on from there, and the thumb shows it.
        offset = int(on_top.removeprefix("row-"))
        assert rows.scroll_target_y == rows.vertical_scrollbar.position == offset


@pytest.mark.asyncio
async def test_a_rebuilt_list_that_got_shorter_is_as_far_down_as_it_goes() -> None:
    app = _ListHost()
    async with app.run_test(size=(40, 24)) as pilot:
        canvas = app.query_one(_ScrolledList)
        canvas.query_one("#rows").scroll_to(
            y=6, animate=False, force=True, immediate=True
        )
        await pilot.pause()
        canvas.count = 25
        canvas.refresh(recompose=True)
        await pilot.pause(0.5)
        assert app.screen.get_widget_at(1, 0)[0].id == "row-1"

        canvas.count = 5
        canvas.refresh(recompose=True)
        await pilot.pause(0.5)
        assert app.screen.get_widget_at(1, 0)[0].id == "row-0"
