from types import SimpleNamespace

import pytest
from Tests.private_profile import private_profile_test


async def _wait_for_dialog_control(pilot, app, dialog_type, selector, *, title=None):
    from Tests.UI.library_quit_guard_support import _until

    def ready():
        dialog = app.screen
        return (
            isinstance(dialog, dialog_type)
            and (title is None or dialog.title_text == title)
            and any(widget.is_mounted for widget in dialog.query(selector))
        )

    await _until(pilot, ready, f"{dialog_type.__name__} {selector}")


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
            await _wait_for_dialog_control(pilot, host, ConfirmationDialog, choice)
            assert host.screen.title == "Enable Reading List bookmarks"
            host.screen.query_one(choice, Button).press()
            await pilot.pause()
            await screen.workers.wait_for_complete()
            assert runs == ([] if choice == "#cancel-button" else [action])


@pytest.mark.asyncio
@private_profile_test
@pytest.mark.parametrize(
    "capture,button,review_button,title,shared,comparison",
    [
        (
            "capture_content",
            "#settings-reading-content",
            "#settings-reading-review",
            "Enable Reading List content",
            ("kept offline files", "linked Notes"),
            "Compare Reading List versions",
        ),
        (
            "capture_personal_collections",
            "#settings-personal-collections",
            "#settings-personal-collections-review",
            "Enable personal collections",
            ("descriptions", "ordered member references"),
            "Compare personal collection versions",
        ),
        (
            "capture_prompts", "#settings-prompts", "#settings-prompts-review",
            "Enable prompts and recipes", ("system and user text", "keywords"), "Compare prompt versions",
        ),
        (
            "capture_research_chat", "#settings-research-workspace-chat", "#settings-research-workspace-chat-review",
            "Enable Research workspace Chat", ("conversations and messages", "workspaces you own"),
            "Compare workspace conversation versions",
        ),
        (
            "capture_research_chat_details", "#settings-research-workspace-chat-details", "#settings-research-workspace-chat-details-review",
            "Enable Research Chat details", ("attachments", "arguments", "citation excerpts", "sensitive data"),
            "Compare workspace conversation versions",
        ),
        (
            "capture_research_studio_files",
            "#settings-research-studio-files",
            "#settings-research-studio-files-review",
            "Enable Research Studio files",
            (
                "audio",
                "video",
                "presentations",
                "images",
                "earlier versions",
                "workspaces you own and share",
            ),
            "Compare Studio artifact versions",
        ),
        (
            "capture_research_studio",
            "#settings-research-studio",
            "#settings-research-studio-review",
            "Enable Research Studio artifacts",
            (
                "summaries",
                "reports",
                "flashcards",
                "quizzes",
                "mind maps",
                "timelines",
                "tables",
                "earlier versions",
                "workspaces you own and share",
            ),
            "Compare Studio artifact versions",
        ),
        (
            "capture_quick_notes", "#settings-research-quick-notes", "#settings-research-quick-notes-review",
            "Enable Research Quick Notes", ("workspace links", "workspaces you own and share"),
            "Compare workspace Quick Notes versions",
        ),
        (
            "capture_research_sources", "#settings-research-workspace-sources", "#settings-research-workspace-sources-review",
            "Enable Research workspace sources", ("membership, order, and selection", "visible to collaborators"),
            "Compare workspace source list versions",
        ),
        (
            "capture_workspaces", "#settings-owned-workspaces", "#settings-owned-workspaces-review",
            "Enable owned workspaces", ("descriptions", "visible to collaborators"), "Compare workspace versions",
        ),
    ],
)
async def test_content_consent_and_review_are_separate_mounted_settings_actions(
    request, capture, button, review_button, title, shared, comparison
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

    def capture_action(*, review):
        return SimpleNamespace(server="personal-home", selected=review, review=review)

    async def perform(action, *, decision=None):
        calls.append((action.review, decision))
        if action.review and decision is None:
            return [row]
        return "Confirmed"

    app.reading_bookmark_sync = SimpleNamespace(
        **{capture: capture_action}, perform=perform
    )
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(128, 48)) as pilot:
        screen = _active_destination_screen(host)
        for choice in ("#cancel-button", "#confirm-button"):
            screen.query_one(button, Button).press()
            await _wait_for_dialog_control(pilot, host, ConfirmationDialog, choice)
            assert host.screen.title == title
            assert all(label in host.screen.message for label in shared)
            host.screen.query_one(choice, Button).press()
            await _until(pilot, lambda: host.screen is screen, "return to settings")
            await screen.workers.wait_for_complete()
        assert calls == [(False, None)]
        screen.query_one(review_button, Button).press()
        await _wait_for_dialog_control(pilot, host, ChoiceModal, OptionList)
        host.screen.query_one(OptionList).action_select()
        await _wait_for_dialog_control(pilot, host, ChoiceModal, OptionList, title=comparison)
        assert (
            "Desktop value" in host.screen.detail and "Home value" in host.screen.detail
        )
        host.screen.query_one(OptionList).action_select()
        await pilot.pause()
        await screen.workers.wait_for_complete()
        assert calls[-1] == (True, (row, "local"))


@pytest.mark.asyncio
async def test_missing_home_collection_only_offers_to_restore_the_local_copy():
    from tldw_chatbook.UI.Settings_Modules.reading_sync import _review_dialog

    dialogs, actions = [], []

    async def choose(dialog):
        dialogs.append(dialog)
        return "0" if len(dialogs) == 1 else "local"

    row = {
        "id": "missing",
        "local": {"name": "Field notes"},
        "record": None,
        "reason": "missing_from_home",
    }
    screen = SimpleNamespace(
        app=SimpleNamespace(push_screen_wait=choose),
        _run_reading_bookmarks=lambda action, decision: actions.append(decision),
    )
    await _review_dialog(screen, object(), [row], subject="personal collection")
    assert "Field notes" in dialogs[0].choices[0][0]
    assert "missing from the home" in dialogs[1].detail
    assert dialogs[1].choices == (
        ("Restore Chatbook copy on home", "local"),
        ("Close", "close"),
    )
    assert actions == [(row, "local")]


def test_quick_note_review_distinguishes_equal_titles_and_provenance_counts():
    from tldw_chatbook.UI.Settings_Modules.reading_sync import _describe_quick_notes

    notes = [
        {"note_id": uid, "tags": [], "sources": [source], "messages": []}
        for uid, source in (("n1", "source-A"), ("n2", "source-B"))
    ]
    text = _describe_quick_notes({"notes": notes}, {"n1": "Log", "n2": "Log"})
    assert "Log (n1)\n  Sources · source-A" in text
    assert "Log (n2)\n  Sources · source-B" in text


@pytest.mark.asyncio
async def test_studio_review_explains_keep_copy_after_home_removal():
    from tldw_chatbook.UI.Settings_Modules.reading_sync import _review_dialog

    dialogs = []

    async def choose(dialog):
        dialogs.append(dialog)
        return "0" if len(dialogs) == 1 else None

    row = {
        "id": "output",
        "local": {
            "artifact": {
                "artifact_type": "quiz",
                "title": "Granite",
                "content": "Which rock?",
            },
            "history": [{"artifact_type": "quiz", "title": "Earlier quiz"}],
        },
        "record": {"deleted": True, "artifact": None},
        "reason": "independent_edits",
    }
    screen = SimpleNamespace(app=SimpleNamespace(push_screen_wait=choose))
    await _review_dialog(screen, object(), [row], subject="Studio artifact")
    assert "quiz · Granite" in dialogs[0].choices[0][0]
    assert "Removed from Studio" in dialogs[1].detail
    assert "Earlier quiz" in dialogs[1].detail
    assert "entire history" in dialogs[1].detail
    assert dialogs[1].choices[0] == ("Save as a new Chatbook copy", "local")
