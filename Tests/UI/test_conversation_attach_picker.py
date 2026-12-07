import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input, ListView

from tldw_chatbook.Widgets.Persona_Widgets.conversation_attach_picker import (
    SEARCH_DEBOUNCE_SECONDS,
    ConversationAttachPicker,
)


class _PickerHost(App):
    def __init__(self, convs):
        super().__init__()
        self._convs = convs
        self.result = "unset"

    def compose(self) -> ComposeResult:
        yield from ()

    def on_mount(self) -> None:
        # push_screen_wait requires an active worker (NoActiveWorker otherwise);
        # mirrors the pattern used by the merged sibling test
        # (Tests/UI/test_dictionary_attach_picker.py).
        self.run_worker(self._drive)

    async def _drive(self) -> None:
        self.result = await self.push_screen_wait(ConversationAttachPicker(self._convs))


@pytest.mark.asyncio
async def test_picker_select_returns_string_id():
    convs = [
        {"conversation_id": "c1", "title": "Alpha"},
        {"conversation_id": "c2", "title": "Beta"},
    ]
    app = _PickerHost(convs)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen.query_one("#conversation-attach-list", ListView).index = 1
        await pilot.pause()
        await pilot.click("#conversation-attach-confirm")
        await pilot.pause()
    assert app.result == "c2"


@pytest.mark.asyncio
async def test_picker_filter_narrows_then_selects():
    # After filtering to "beta", index 0 must be Beta (c2) — proving the filter
    # rebuilt the row-id list. If the filter did nothing, index 0 would be c1.
    convs = [
        {"conversation_id": "c1", "title": "Alpha"},
        {"conversation_id": "c2", "title": "Beta"},
    ]
    app = _PickerHost(convs)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        app.screen.query_one("#conversation-attach-search", Input).value = "beta"
        # Debounced (task-15476): the list only rebuilds once the filter
        # settles, not on every keystroke.
        await pilot.pause(SEARCH_DEBOUNCE_SECONDS + 0.1)
        app.screen.query_one("#conversation-attach-list", ListView).index = 0
        await pilot.pause()
        await pilot.click("#conversation-attach-confirm")
        await pilot.pause()
    assert app.result == "c2"


@pytest.mark.asyncio
async def test_picker_cancel_returns_none():
    convs = [{"conversation_id": "c1", "title": "Alpha"}]
    app = _PickerHost(convs)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#conversation-attach-cancel")
        await pilot.pause()
    assert app.result is None


@pytest.mark.asyncio
async def test_picker_escape_enter_empty_state_and_dialog_buttons():
    from textual.containers import Horizontal
    from textual.widgets import Button, Static

    # Empty state & Escape safe cancel
    app_empty = _PickerHost([])
    async with app_empty.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        picker = app_empty.screen
        assert isinstance(picker.query_one("#conversation-attach-actions"), Horizontal)
        assert picker.query_one("#conversation-attach-actions").has_class(
            "dialog-buttons"
        )
        confirm = picker.query_one("#conversation-attach-confirm", Button)
        assert confirm.has_class("console-action-primary")
        assert confirm.disabled is True
        assert "Select an item to attach." in str(confirm.tooltip or "")
        assert picker.query_one("#conversation-attach-empty", Static).display is True
        await pilot.press("escape")
        await pilot.pause()
    assert app_empty.result is None

    # Enter on ListView attaches
    app_enter = _PickerHost([{"conversation_id": "c1", "title": "Alpha"}])
    async with app_enter.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        listing = app_enter.screen.query_one("#conversation-attach-list", ListView)
        listing.index = 0
        listing.focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
    assert app_enter.result == "c1"
