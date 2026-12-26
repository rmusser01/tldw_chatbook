"""P1f: the dictionary picker returns int dictionary ids."""

import pytest
from textual.app import App
from textual.widgets import Input, ListView

from tldw_chatbook.Widgets.Persona_Widgets.dictionary_picker import (
    SEARCH_DEBOUNCE_SECONDS,
    DictionaryPicker,
)

pytestmark = pytest.mark.asyncio

DICTS = [
    {"dictionary_id": 3, "name": "Slang"},
    {"dictionary_id": 7, "name": "Period Vocab"},
]


class _Host(App):
    def __init__(self):
        super().__init__()
        self.result = "unset"

    def on_mount(self):
        self.run_worker(self._drive)

    async def _drive(self):
        self.result = await self.push_screen_wait(DictionaryPicker(list(DICTS)))


async def test_picker_returns_selected_int_id():
    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        picker = app.screen
        picker.query_one("#dict-pick-list", ListView).index = 1  # Period Vocab
        await pilot.pause()
        await pilot.click("#dict-pick-confirm")
        await pilot.pause()
    assert app.result == 7
    assert isinstance(app.result, int)


async def test_picker_search_filters_by_name():
    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        picker = app.screen
        picker.query_one("#dict-pick-search", Input).value = "slang"
        # Debounced (task-15476): the list only rebuilds once the filter
        # settles, not on every keystroke.
        await pilot.pause(SEARCH_DEBOUNCE_SECONDS + 0.1)
        assert len(picker.query_one("#dict-pick-list", ListView).children) == 1
        picker.query_one("#dict-pick-list", ListView).index = 0
        await pilot.pause()
        await pilot.click("#dict-pick-confirm")
        await pilot.pause()
    assert app.result == 3


async def test_picker_cancel_returns_none():
    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#dict-pick-cancel")
        await pilot.pause()
    assert app.result is None


async def test_picker_enter_attaches_and_empty_state_disables_confirm():
    from textual.containers import Horizontal
    from textual.widgets import Button, Static

    class _EmptyHost(App):
        def __init__(self):
            super().__init__()
            self.result = "unset"

        def on_mount(self):
            self.run_worker(self._drive)

        async def _drive(self):
            self.result = await self.push_screen_wait(DictionaryPicker([]))

    empty_app = _EmptyHost()
    async with empty_app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        picker = empty_app.screen
        assert isinstance(picker.query_one("#dict-pick-actions"), Horizontal)
        assert picker.query_one("#dict-pick-actions").has_class("dialog-buttons")
        confirm = picker.query_one("#dict-pick-confirm", Button)
        assert confirm.has_class("console-action-primary")
        assert confirm.disabled is True
        assert picker.query_one("#dict-pick-empty", Static).display is True
        await pilot.press("escape")
        await pilot.pause()
    assert empty_app.result is None

    app = _Host()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        listing = app.screen.query_one("#dict-pick-list", ListView)
        listing.index = 0
        listing.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert app.result == 3
