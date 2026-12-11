"""Mount the native decision surface and use the keyboard to review exact scope."""

import threading
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Button, Input, Static

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_external_file_approval import (
    access_for,
    external_approval as external_approval,  # noqa: PLC0414 - expose fixture
    request_review,
)
from Tests.Chat.test_console_reference_custody import until
from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
from tldw_chatbook.Widgets.Chat_Widgets.chat_task_cards import ChatTaskCards

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _ReviewApp(App):
    CSS_PATH = (
        Path(__file__).resolve().parents[2] / "tldw_chatbook/css/tldw_cli_modular.tcss"
    )

    def __init__(self, case):
        super().__init__()
        self.case = case
        self.notices = []

    def compose(self):
        yield ChatTaskCards(id="console-task-surface")

    def on_mount(self):
        self.case.controller.set_pending_decision = self.show_decision

    def show_decision(self, projection):
        return self.query_one(ChatTaskCards).sync_state(
            TaskResumeState(
                pending_approval=dict(projection.payload) if projection else None
            ),
            folder_access_host=self.case.host,
        )

    def notify(self, message, **kwargs):
        self.notices.append(str(message))


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
async def test_keyboard_can_review_full_paths_and_confirm_at_80_by_24(
    external_approval, size
):
    case = external_approval
    path = case.first / ("supplier-notes-" * 5)
    path.mkdir()
    cancelled = threading.Event()
    scope = access_for(case, "keyboard-review", cancelled)
    app = _ReviewApp(case)
    bind_app(case.controller, app)
    async with app.run_test(size=size) as pilot:
        async with request_review(case, scope, cancelled) as (_request_id, task):
            await until(
                lambda: app.focused and app.focused.id == "folder-access-summary"
            )
            button = app.query_one("#folder-access-allow", Button)
            assert button.disabled
            summary = str(app.query_one("#folder-access-details", Static).render())
            assert "Reading workspace" in summary
            assert "This turn" in summary
            assert "https://review.example/api/v1" in summary
            assert "hidden" not in summary
            await pilot.press("tab")
            field = app.query_one("#folder-access-path", Input)
            assert app.focused is field
            field.value = str(path)
            await pilot.press("enter")
            await until(lambda: not button.disabled)
            assert str(path) in str(
                app.query_one("#folder-access-details", Static).render()
            )
            assert button.region.bottom <= size[1]
            for _ in range(12):
                if app.focused is button:
                    break
                await pilot.press("tab")
            assert app.focused is button
            await pilot.press("enter")
            assert (await task).action == "allow_search"
            assert scope.approved_paths == (path,)
            assert any("this turn" in notice.lower() for notice in app.notices)


async def test_late_picker_callback_cannot_change_replacement_request(
    external_approval,
):
    case = external_approval
    app = _ReviewApp(case)
    bind_app(case.controller, app)
    async with app.run_test(size=(80, 24)):
        cancelled = threading.Event()
        scope = access_for(case, "stopped", cancelled)
        async with request_review(case, scope, cancelled) as (_request_id, task):
            await until(
                lambda: app.focused and app.focused.id == "folder-access-summary"
            )
            card = app.query_one("#console-folder-access-card")
            late_picker = card.picker_callback()
            cancelled.set()
            assert await task is None
        retry_cancelled = threading.Event()
        retry = access_for(case, "replacement", retry_cancelled)
        async with request_review(case, retry, retry_cancelled):
            await until(
                lambda: app.focused and app.focused.id == "folder-access-summary"
            )
            await late_picker(case.first)
            assert app.query_one("#folder-access-allow", Button).disabled
            assert retry.approved_paths == ()
