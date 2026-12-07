from types import SimpleNamespace
from unittest.mock import Mock

from tldw_chatbook.Widgets.Persona_Widgets.world_book_picker import WorldBookPicker


class _Listing:
    def __init__(self) -> None:
        self.rows = []
        self.index = None

    def clear(self) -> None:
        self.rows.clear()

    def append(self, row) -> None:
        self.rows.append(row)


def _picker(books):
    picker = WorldBookPicker(books)
    listing = _Listing()
    picker.query_one = Mock(return_value=listing)
    picker.dismiss = Mock()
    picker.dismiss_safe_once = Mock()
    return picker, listing


def test_pick_returns_int_id():
    books = [
        {"world_book_id": 10, "name": "Alpha"},
        {"world_book_id": 20, "name": "Beta"},
    ]
    picker, listing = _picker(books)
    picker._populate(books)
    listing.index = 1
    event = SimpleNamespace(stop=Mock())

    picker._confirm(event)

    event.stop.assert_called_once_with()
    picker.dismiss.assert_called_once_with(20)


def test_filter_then_select():
    books = [
        {"world_book_id": 10, "name": "Alpha"},
        {"world_book_id": 20, "name": "Beta"},
    ]
    picker, listing = _picker(books)

    # task-15476: `_filter` itself now only arms a debounce `Timer`, which
    # requires a running Textual message pump this synchronous, unmounted
    # unit test never provides. `_apply_filter_debounced` is where the
    # actual filter-then-populate logic this test exercises now lives; the
    # debounce mechanics themselves are covered by a dedicated test
    # (`test_console_character_picker_debounce.py`) that runs a real App.
    picker._apply_filter_debounced("beta")
    listing.index = 0

    assert picker._selected_id() == 20
    assert picker._row_ids == [20]


def test_cancel_returns_none():
    picker, _listing = _picker([{"world_book_id": 10, "name": "Alpha"}])
    event = SimpleNamespace(stop=Mock())

    picker._cancel(event)

    event.stop.assert_called_once_with()
    picker.dismiss_safe_once.assert_called_once_with(None)


import pytest  # noqa: E402


@pytest.mark.asyncio
async def test_world_book_picker_mounted_enter_empty_state_and_dialog_buttons():
    from textual.app import App
    from textual.containers import Horizontal
    from textual.widgets import Button, ListView, Static

    class _Host(App):
        def __init__(self, books):
            super().__init__()
            self._books = books
            self.result = "unset"

        def on_mount(self):
            self.run_worker(self._drive)

        async def _drive(self):
            self.result = await self.push_screen_wait(WorldBookPicker(self._books))

    empty_app = _Host([])
    async with empty_app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        picker = empty_app.screen
        assert isinstance(picker.query_one("#worldbook-pick-actions"), Horizontal)
        assert picker.query_one("#worldbook-pick-actions").has_class("dialog-buttons")
        confirm = picker.query_one("#worldbook-pick-confirm", Button)
        assert confirm.has_class("console-action-primary")
        assert confirm.disabled is True
        assert picker.query_one("#worldbook-pick-empty", Static).display is True
        await pilot.press("escape")
        await pilot.pause()
    assert empty_app.result is None

    app = _Host([{"world_book_id": 42, "name": "Blackreach"}])
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        listing = app.screen.query_one("#worldbook-pick-list", ListView)
        listing.index = 0
        listing.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert app.result == 42
