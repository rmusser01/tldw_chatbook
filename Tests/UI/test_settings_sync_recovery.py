"""The actual Settings screen must expose the seven choices and honor Cancel."""

import pytest

from Tests.private_profile import private_profile_test
from Tests.UI.test_settings_reading_sync import _wait_for_dialog_control


@pytest.mark.asyncio
@private_profile_test
async def test_recovery_opens_from_settings_and_cancels_without_enrollment(request):
    from textual.widgets import Button, OptionList
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
    )
    from tldw_chatbook.UI.Workflows_Modules.library import ChoiceModal

    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(128, 48)) as pilot:
        screen = _active_destination_screen(host)
        screen.query_one("#settings-sync-recovery", Button).press()
        await _wait_for_dialog_control(pilot, host, ChoiceModal, OptionList)
        assert {label for label, _ in host.screen.choices} == {
            "Notes",
            "Chat",
            "Media",
            "Reading List",
            "Personal collections",
            "Prompts and recipes",
            "Research workspaces",
        }
        await pilot.press("escape")
        await screen.workers.wait_for_complete()
        assert host.screen is screen


@pytest.mark.asyncio
@pytest.mark.parametrize("enrolled", [True, False])
async def test_recovery_retry_requires_existing_enrollment_and_confirmation(enrolled):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from tldw_chatbook.UI.Settings_Modules.sync_recovery import (
        open_sync_recovery_dialog,
    )

    action = SimpleNamespace(
        server="home", selected={"bound": True} if enrolled else None
    )
    screen = SimpleNamespace(
        app_instance=SimpleNamespace(
            collections_capture_repository=object(),
            reading_bookmark_sync=SimpleNamespace(capture=lambda: action),
        ),
        is_mounted=True,
        _run_reading_bookmarks=Mock(),
    )
    app = screen.app = SimpleNamespace(
        screen=screen,
        push_screen_wait=AsyncMock(side_effect=["content", "bookmarks"]),
        notify=Mock(),
        push_screen=Mock(),
    )
    await open_sync_recovery_dialog(screen)
    screen._run_reading_bookmarks.assert_not_called()
    if enrolled:
        dialog = app.push_screen.call_args.args[0]
        assert dialog.title == "Sync Reading List bookmarks"
        await dialog.confirm_callback()
        screen._run_reading_bookmarks.assert_called_once_with(action)
    else:
        app.push_screen.assert_not_called()
        assert "Enable" in app.notify.call_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["cancel", "local"])
async def test_comparison_cancel_or_home_switch_keeps_both_copies(monkeypatch, choice):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from tldw_chatbook.Sync_Interop.native_review import NativeReview
    from tldw_chatbook.UI.Settings_Modules import sync_recovery as recovery

    review = NativeReview(
        {"content": "[red]draft"}, {"content": "home text"}, ("owner",)
    )
    control = SimpleNamespace(
        preview=lambda **kw: SimpleNamespace(
            notes_enabled=True, notes_target=("a",), can_run=True
        ),
        review_native=AsyncMock(return_value=review),
    )
    screen = SimpleNamespace(
        app_instance=SimpleNamespace(manual_sync_control_service=control),
        is_mounted=True,
        _manual_sync_run_in_flight=False,
    )
    app = screen.app = SimpleNamespace(
        screen=screen,
        push_screen_wait=AsyncMock(side_effect=["notes", "compare", choice]),
        notify=Mock(),
    )
    scope = {"server_profile_id": "one"}
    monkeypatch.setattr(
        recovery.manual_sync,
        "active_scope",
        AsyncMock(side_effect=[scope, scope, {"server_profile_id": "two"}]),
    )
    changed = Mock()
    monkeypatch.setattr(recovery.manual_sync, "selection_changed", changed)
    await recovery.open_sync_recovery_dialog(screen)
    dialog = app.push_screen_wait.call_args.args[0]
    assert "[red]draft" in dialog.detail and "home text" in dialog.detail
    assert dialog.choices[0][1] == "cancel"
    control.review_native.assert_awaited_once_with("notes", ("a",), **scope)
    assert changed.called == (choice == "local")


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["compare", "retry"])
async def test_research_actions_keep_the_selected_component(monkeypatch, operation):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from tldw_chatbook.UI.Settings_Modules import sync_recovery as recovery

    screen = SimpleNamespace(is_mounted=True)
    dialog = AsyncMock()
    monkeypatch.setattr(recovery.reading_sync, "open_reading_dialog", dialog)
    monkeypatch.setattr(recovery, "_status", AsyncMock(return_value=""))
    for _, component, _ in recovery.reading_sync.WORKSPACE_SYNC_ACTIONS:
        app = screen.app = SimpleNamespace(
            screen=screen,
            push_screen_wait=AsyncMock(side_effect=["research", component, operation]),
        )
        await recovery.open_sync_recovery_dialog(screen)
        parts = app.push_screen_wait.call_args_list[1].args[0].choices
        assert component in [key for _, key in parts]
        purpose = component + "-review" if operation == "compare" else component
        dialog.assert_awaited_once_with(screen, purpose, retry_only=True)
        dialog.reset_mock()


@pytest.mark.asyncio
async def test_last_check_hides_results_from_another_selection(monkeypatch):
    from types import SimpleNamespace
    from tldw_chatbook.UI.Settings_Modules import sync_recovery as recovery

    schedule = SimpleNamespace(active=True, target="new", grant="new")
    control = SimpleNamespace(last_automatic_prompts=("old", "previous result"))
    screen = SimpleNamespace(
        app_instance=SimpleNamespace(reading_bookmark_sync=control)
    )
    monkeypatch.setattr(recovery.reading_sync, "_capture", lambda *args: schedule)
    assert await recovery._status(screen, "prompts") == ""
    control.last_automatic_prompts = ("new", "current result")
    assert await recovery._status(screen, "prompts") == "current result"
