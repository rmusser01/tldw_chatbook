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


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
async def test_pin_card_shows_workspace_and_snapshot_scope_at_80_by_24(
    external_approval, size
):
    from tldw_chatbook.Chat.console_external_file_access import FolderPinProposal
    from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewConsent,
        ChangeReviewState,
    )
    from tldw_chatbook.Workspaces.models import WorkspaceRecord

    case = external_approval
    workspace = WorkspaceRecord(case.session.workspace_id, "Reading workspace")
    consent = ChangeReviewConsent(ChangeReviewState.ENABLED, "reviewed-revision")
    pin = FolderPinProposal(
        workspace, case.first, capture_directory_chain(case.first), consent
    )
    cancelled = threading.Event()
    scope = access_for(case, "keyboard-pin", cancelled)
    app = _ReviewApp(case)
    bind_app(case.controller, app)
    async with app.run_test(size=size) as pilot:
        async with request_review(case, scope, cancelled, pin=pin) as (
            _request_id,
            task,
        ):
            await until(
                lambda: app.focused and app.focused.id == "folder-access-summary"
            )
            body = str(app.query_one("#folder-access-details", Static).render())
            assert str(case.first) in body
            assert "Reading workspace" in body
            assert "Read-only" in body and "Future turns" in body
            assert "local snapshot" in body and "Change Review" in body
            button = app.query_one("#folder-access-allow", Button)
            assert str(button.label) == "Pin folder"
            assert str(app.query_one("#folder-access-deny", Button).label) == "Skip"
            assert button.region.bottom <= size[1]
            await pilot.press("tab")
            assert app.focused is button
            await pilot.press("enter")
            assert (await task).action == "pin"
            assert scope.approved_paths == ()


async def test_queued_gesture_cannot_approve_an_edited_selection(external_approval):
    case = external_approval
    app = _ReviewApp(case)
    bind_app(case.controller, app)
    async with app.run_test(size=(80, 24)) as pilot:
        cancelled = threading.Event()
        scope = access_for(case, "queued-choice", cancelled)
        async with request_review(case, scope, cancelled) as (_request_id, task):
            await until(
                lambda: app.focused and app.focused.id == "folder-access-summary"
            )
            field = app.query_one("#folder-access-path", Input)
            await pilot.press("tab")
            field.value = str(case.first)
            await pilot.press("enter")
            button = app.query_one("#folder-access-allow", Button)
            await until(lambda: not button.disabled)
            sent = []
            with pytest.MonkeyPatch.context() as changes:
                changes.setattr(
                    button, "post_message", lambda message: sent.append(message) or True
                )
                button.press()
            assert sent
            field.value = str(case.second)
            await pilot.press("enter")
            await until(
                lambda: (
                    str(case.second)
                    in str(app.query_one("#folder-access-details", Static).render())
                )
            )
            button.post_message(sent[-1])
            await pilot.pause()
            assert not task.done()
            assert scope.approved_paths == ()
