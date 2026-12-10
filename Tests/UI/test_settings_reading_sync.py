from types import SimpleNamespace

import pytest
from Tests.private_profile import private_profile_test


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selected, title",
    [
        (None, "Enable Reading List bookmarks"),
        ({"source": "bound"}, "Sync Reading List bookmarks"),
    ],
)
async def test_reading_settings_waits_for_confirmation_with_captured_target(
    selected, title
):
    from tldw_chatbook.UI.Settings_Modules.reading_sync import open_reading_dialog

    action = SimpleNamespace(server="test-home", selected=selected)
    dialogs, runs = [], []
    screen = SimpleNamespace(
        app=SimpleNamespace(push_screen=dialogs.append),
        is_mounted=True,
        app_instance=SimpleNamespace(
            collections_capture_repository=object(),
            reading_bookmark_sync=SimpleNamespace(capture=lambda: action),
        ),
        _run_reading_bookmarks=runs.append,
    )
    await open_reading_dialog(screen)
    (dialog,) = dialogs
    assert dialog.title == title
    assert "test-home" in dialog.message
    assert not runs
    await dialog.confirm_callback()
    assert runs == [action]


@pytest.mark.asyncio
@private_profile_test
async def test_settings_overview_button_cancel_and_confirm(request):
    from textual.widgets import Button
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
    from tldw_chatbook.Sync_Interop.reading_control import ReadingSyncControl

    app = _build_test_app()
    assert isinstance(app.reading_bookmark_sync, ReadingSyncControl)
    runs = []
    action = SimpleNamespace(server="fixture-home", selected=None)

    async def perform(confirmed):
        runs.append(confirmed)
        return "Reading List bookmarks enabled."

    app.collections_capture_repository = object()
    app.reading_bookmark_sync = SimpleNamespace(capture=lambda: action, perform=perform)
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(128, 48)) as pilot:
        screen = _active_destination_screen(host)
        button = screen.query_one("#settings-reading-bookmarks", Button)
        for choice in ("#cancel-button", "#confirm-button"):
            button.press()
            await pilot.pause()
            await screen.workers.wait_for_complete()
            assert isinstance(host.screen, ConfirmationDialog)
            assert host.screen.title == "Enable Reading List bookmarks"
            host.screen.query_one(choice, Button).press()
            await pilot.pause()
            await screen.workers.wait_for_complete()
            assert runs == ([] if choice == "#cancel-button" else [action])


@pytest.mark.asyncio
@private_profile_test
async def test_content_consent_and_review_are_separate_mounted_settings_actions(
    request,
):
    from textual.widgets import Button, OptionList
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_destination_shells import (
        DestinationHarness,
        _active_destination_screen,
    )
    from Tests.UI.library_quit_guard_support import _until
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
    from tldw_chatbook.UI.Workflows_Modules.library import ChoiceModal

    app = _build_test_app()
    app.collections_capture_repository = object()
    calls = []
    row = dict(
        id="entry",
        reason="independent_edits",
        record={"name": "Home value"},
        local={"name": "Desktop value"},
    )

    def capture_content(*, review):
        return SimpleNamespace(server="personal-home", selected=review, review=review)

    async def perform(action, *, decision=None):
        calls.append((action.review, decision))
        if action.review and decision is None:
            return [row]
        return "Confirmed"

    app.reading_bookmark_sync = SimpleNamespace(
        capture_content=capture_content, perform=perform
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(128, 48)) as pilot:
        screen = _active_destination_screen(host)
        for choice in ("#cancel-button", "#confirm-button"):
            screen.query_one("#settings-reading-content", Button).press()
            await _until(
                pilot,
                lambda: isinstance(host.screen, ConfirmationDialog),
                "content consent",
            )
            assert "Enable Reading List content" == host.screen.title
            assert (
                "kept offline files" in host.screen.message
                and "linked Notes" in host.screen.message
            )
            host.screen.query_one(choice, Button).press()
            await pilot.pause()
            await screen.workers.wait_for_complete()
        assert calls == [(False, None)]
        screen.query_one("#settings-reading-review", Button).press()
        await _until(pilot, lambda: isinstance(host.screen, ChoiceModal), "review list")
        host.screen.query_one(OptionList).action_select()
        await _until(
            pilot,
            lambda: (
                isinstance(host.screen, ChoiceModal)
                and host.screen.title_text == "Compare Reading List versions"
            ),
            "version comparison",
        )
        assert (
            "Desktop value" in host.screen.detail and "Home value" in host.screen.detail
        )
        host.screen.query_one(OptionList).action_select()
        await pilot.pause()
        await screen.workers.wait_for_complete()
        assert calls[-1] == (True, (row, "local"))
