"""A widget painted after its removal must not end the app (TASK-32049, TASK-33162).

Textual clears a widget's component styles when it detaches, and the compositor
keeps the widget until the next layout. A paint in between reaches
`TextArea.render_lines`, whose theme step asks for `text-area--gutter` and
raises KeyError: in the paint timer, where nothing keeps the app alive.

`tldw_chatbook._install_removed_widget_style_guard` answers that lookup for
every widget, so a plain `TextArea` is as safe as `DetachSafeTextArea`. The
control below runs the same paint on stock Textual, so an upgrade that fixes or
moves the defect is noticed here.
"""

import pytest
import textual.widgets
from textual import events
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.dom import DOMNode
from textual.geometry import Region
from textual.widget import Widget
from textual.widgets import DataTable, OptionList, TextArea, Tree

from tldw_chatbook.Widgets.detach_safe_text_area import DetachSafeTextArea
from tldw_chatbook.Widgets.Library.library_notes_canvas import NoteEditorTextArea


class _Host(App):
    def __init__(self, widget_type: type[TextArea]) -> None:
        super().__init__()
        self._widget_type = widget_type

    def compose(self) -> ComposeResult:
        yield self._widget_type('{"a": 1}', id="editor")


async def _render_after_removal(widget_type: type[TextArea]) -> list:
    app = _Host(widget_type)
    async with app.run_test(size=(60, 10)) as pilot:
        editor = app.query_one("#editor", TextArea)
        await pilot.pause()
        await editor.remove()
        return editor.render_lines(Region(0, 0, 20, 3))


class _HandlerError(Exception):
    """Raised by a widget's own handler in these tests."""


#: Textual's widgets that do work of their own before a paint (`render_lines`).
#: For every other widget a removed one has no region left, so Textual paints it
#: blank without asking the widget for anything.
_PAINTS_ITSELF = {
    DataTable: DataTable,
    OptionList: lambda: OptionList("one", "two"),
    TextArea: lambda: TextArea("one\ntwo"),
    Tree: lambda: Tree("root"),
}


async def _remove(widget: Widget) -> None:
    await widget.remove()


async def _paint_a_clicked_widget_after_its_removal(make, remove=_remove) -> str:
    """Click ``make()``, remove it and let the screen's paint timer run before a layout."""

    class _Page(App):
        CSS = "Vertical > * { width: 20; height: 5; }"

        def compose(self) -> ComposeResult:
            with Vertical():
                yield make()

        def _handle_exception(self, error: Exception) -> None:
            """Stay up after a handler's error, as `TldwCli` does."""
            if not isinstance(error, _HandlerError):
                super()._handle_exception(error)

    app = _Page()
    async with app.run_test(size=(40, 6)) as pilot:
        widget = app.query_one(Vertical).children[0]
        await pilot.click(widget)
        await pilot.pause()
        assert widget.has_focus
        await remove(widget)
        widget.refresh()  # A style still cached would hide the missing one.
        screen, compositor = app.screen, app.screen._compositor
        assert widget in compositor.visible_widgets
        # Paint, not lay out: a layout drops the removed widget.
        screen._layout_required = screen._scroll_required = False
        screen._dirty_widgets.add(screen)
        compositor._dirty_regions.add(compositor.size.region)
        screen._on_timer_update()
        assert not compositor._dirty_regions, "nothing was painted"
        return compositor.render_strips()[0].text


def test_the_widgets_that_paint_themselves_are_all_listed():
    """A Textual upgrade that adds one must add it to the paint test below."""
    exported = {getattr(textual.widgets, name) for name in textual.widgets.__all__}
    assert {
        widget
        for widget in exported
        if isinstance(widget, type)
        and issubclass(widget, Widget)
        and "render_lines" in vars(widget)
    } == set(_PAINTS_ITSELF)


@pytest.mark.asyncio
@pytest.mark.parametrize("widget", _PAINTS_ITSELF, ids=lambda widget: widget.__name__)
async def test_a_removed_widget_is_painted_blank_until_the_next_layout(widget):
    """Only ``TextArea`` needs the guard; the others show what Textual itself does."""
    line = await _paint_a_clicked_widget_after_its_removal(_PAINTS_ITSELF[widget])

    assert line == " " * 40


@pytest.mark.asyncio
async def test_a_text_area_whose_own_handler_raised_is_painted_blank():
    """Textual detaches it without closing it, and the app stays up around it."""

    class _Broken(TextArea):
        def on_paste(self) -> None:
            raise _HandlerError

    async def fail(widget: Widget) -> None:
        pump = widget._task
        widget.post_message(events.Paste("text"))
        await pump
        assert not widget._closing and widget.parent is None

    line = await _paint_a_clicked_widget_after_its_removal(_Broken, fail)

    assert line == " " * 40


@pytest.mark.asyncio
async def test_stock_textual_raises_when_a_removed_text_area_is_painted(monkeypatch):
    """Negative control: proves the race is real on the pinned Textual."""
    monkeypatch.setattr(
        DOMNode, "get_component_styles", DOMNode.get_component_styles.__wrapped__
    )
    with pytest.raises(KeyError, match="text-area--gutter"):
        await _paint_a_clicked_widget_after_its_removal(_PAINTS_ITSELF[TextArea])


@pytest.mark.asyncio
async def test_only_a_removed_widget_gets_styles_it_no_longer_has():
    """A wrong name, or a lookup before mounting, still fails loudly."""
    waiting = TextArea()
    app = _Host(TextArea)
    async with app.run_test(size=(60, 10)):
        editor = app.query_one("#editor", TextArea)
        assert editor.get_component_styles("text-area--cursor").has_rule("background")
        with pytest.raises(KeyError):
            editor.get_component_styles("no-such-component")
        with pytest.raises(KeyError):
            waiting.get_component_styles("text-area--cursor")
        await editor.remove()
        assert not editor.get_component_styles("text-area--cursor").has_rule(
            "background"
        )
        with pytest.raises(KeyError):
            editor.get_component_styles("no-such-component")


@pytest.mark.asyncio
async def test_detach_safe_text_area_renders_blank_after_detach():
    """A detached DetachSafeTextArea renders blank strips instead of raising."""
    lines = await _render_after_removal(DetachSafeTextArea)

    assert len(lines) == 3
    assert all(line.cell_length == 20 for line in lines)
    assert all(not line.text.strip() for line in lines)


@pytest.mark.asyncio
async def test_attached_detach_safe_text_area_renders_like_stock():
    """The guard must not change rendering while attached."""
    rendered = {}
    for widget_type in (TextArea, DetachSafeTextArea):
        app = _Host(widget_type)
        async with app.run_test(size=(60, 10)) as pilot:
            await pilot.pause()
            editor = app.query_one("#editor", TextArea)
            rendered[widget_type] = [
                line.text for line in editor.render_lines(Region(0, 0, 20, 3))
            ]
    assert rendered[DetachSafeTextArea] == rendered[TextArea]


@pytest.mark.asyncio
async def test_library_note_body_renders_blank_after_detach():
    """TASK-34789: the Library note body is a ``DetachSafeTextArea``.

    A rail switch away from an open note removes its work pane
    (``LibraryBrowseReaderShell.swap_work``) while the screen's handler is
    still running, so the screen cannot reflow yet and the next repaint still
    renders the removed body. RED on dev 1115b492f8 with the KeyError the UI
    Fast Lane hit in
    ``test_new_note_with_saved_content_survives_a_rail_round_trip``.
    """
    lines = await _render_after_removal(NoteEditorTextArea)

    assert len(lines) == 3
    assert all(line.cell_length == 20 for line in lines)
    assert all(not line.text.strip() for line in lines)
