"""Drive Speech Lab profile pickers, editing and keyboard cancellation."""

import asyncio

import pytest
from textual.widgets import Button, Input

from Tests.UI.test_voice_cloning_delete_journey import _Harness, _ready
from tldw_chatbook.Widgets.enhanced_file_picker import (
    EnhancedFileOpen,
    EnhancedSelectDirectory,
)
from tldw_chatbook.Widgets.voice_profile_dialog import VoiceProfileDialog

pytestmark = pytest.mark.bootstrap_profile


class Manager:
    def __init__(self):
        self.calls = []
        self.profile = {
            "name": "narrator",
            "display_name": "Old narrator",
            "reference_audio": "reference.wav",
            "language": "en",
            "description": "",
            "tags": [],
            "created_at": "2026-01-01",
        }

    def list_profiles(self):
        return [self.profile.copy()]

    def get_profile(self, name):
        return self.profile.copy()

    def create_profile(self, **data):
        self.calls.append(("new", data))
        return True, "created"

    def update_profile(self, name, **changes):
        self.calls.append(("edit", name, changes))
        self.profile.update(changes)
        return True, "saved"

    def import_profile(self, path, overwrite=False):
        self.calls.append(("import", path, overwrite))
        return True, "imported"

    def export_profile(self, name, path):
        self.calls.append(("export", name, path))
        return True, "exported"


@pytest.mark.asyncio
async def test_unavailable_profile_edit_is_skipped_by_keyboard():
    app = _Harness()
    async with app.run_test(size=(100, 40)) as pilot:
        widget, _ = await _ready(pilot)
        # A selected row may still be displayed while a backend switch loads.
        widget.backend_managers = {}
        widget._update_button_states()
        edit = widget.query_one("#edit-profile-btn", Button)
        assert edit.disabled
        assert not edit.focusable


async def wait_until(condition, pilot):
    async with asyncio.timeout(4):
        while not condition():
            await pilot.pause(0.01)


async def mounted_dialog(pilot, dialog_type):
    """Wait until Textual has mounted the active dialog and its controls."""
    await wait_until(
        lambda: (
            isinstance(pilot.app.screen, dialog_type) and pilot.app.screen.is_mounted
        ),
        pilot,
    )
    return pilot.app.screen


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["new", "import", "export", "edit"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_selected_profile_action_resolves_once_and_returns_to_view(
    tmp_path, action, cancel
):
    app = _Harness()
    manager, other = Manager(), Manager()
    async with app.run_test(size=(100, 40)) as pilot:
        widget, _ = await _ready(pilot)
        widget.backend_managers = {"higgs": manager, "omnivoice": other}
        widget._update_profile_display(manager.list_profiles())
        widget.selected_profile = "narrator"
        widget._update_button_states()
        origin = app.screen
        button = widget.query_one(f"#{action}-profile-btn", Button)
        button.focus()
        await pilot.press("enter")
        dialog_type = {
            "export": EnhancedSelectDirectory,
            "edit": VoiceProfileDialog,
        }.get(action, EnhancedFileOpen)
        screen = await mounted_dialog(pilot, dialog_type)
        if cancel:
            if action == "edit":
                await pilot.press("escape")
            else:
                screen.dismiss(None)
            await pilot.pause()
            assert app.screen is origin
            assert app.focused is button
            assert manager.calls == other.calls == []
            return
        # The selected manager and profile must survive changes behind a modal.
        widget.selected_profile = "other-profile"
        widget.current_backend = "omnivoice"
        if action == "new":
            path = tmp_path / "reference.wav"
            path.touch()
            screen.dismiss(path)
            dialog = await mounted_dialog(pilot, VoiceProfileDialog)
            dialog.query_one("#profile-name-input", Input).value = "new"
            dialog.query_one("#display-name-input", Input).value = "New voice"
            dialog.query_one("#save-btn", Button).press()
        elif action == "edit":
            assert screen.query_one("#profile-name-input", Input).disabled
            assert (
                screen.query_one("#display-name-input", Input).value == "Old narrator"
            )
            screen.query_one("#display-name-input", Input).value = "Revised narrator"
            screen.query_one("#save-btn", Button).press()
        else:
            path = tmp_path if action == "export" else tmp_path / "profile.json"
            screen.dismiss(path)
        await wait_until(lambda: bool(manager.calls), pilot)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.screen is origin
        assert other.calls == []
        assert len(manager.calls) == 1
        call = manager.calls[0]
        if action == "new":
            assert call[1]["reference_audio_path"] == str(path)
            assert call[1]["profile_name"] == "new"
            assert "reference_text" not in call[1]
        elif action == "edit":
            assert (
                call[1] == "narrator" and call[2]["display_name"] == "Revised narrator"
            )
        elif action == "export":
            assert call == ("export", "narrator", str(tmp_path))
        else:
            assert call == ("import", str(path), False)


@pytest.mark.asyncio
async def test_real_omnivoice_package_import_refreshes_the_mounted_list(tmp_path):
    from Tests.TTS.test_omnivoice_voice_manager import _write_wav
    from tldw_chatbook.TTS.omnivoice_voice_manager import OmniVoiceVoiceManager

    clip = tmp_path / "reference.wav"
    _write_wav(clip)
    source = OmniVoiceVoiceManager(tmp_path / "source")
    ok, message = source.create_profile(
        "narrator", str(clip), reference_text="the reference transcript"
    )
    assert ok, message
    target = OmniVoiceVoiceManager(tmp_path / "target")
    app = _Harness()
    async with app.run_test(size=(100, 40)) as pilot:
        widget, _ = await _ready(pilot)
        widget.backend_managers = {"omnivoice": source}
        widget.current_backend = "omnivoice"
        widget.selected_profile = "narrator"
        widget._update_button_states()
        widget.action_export_profile()
        export_dialog = await mounted_dialog(pilot, EnhancedSelectDirectory)
        folder = tmp_path / "exports"
        folder.mkdir()
        export_dialog.dismiss(folder)
        await wait_until(lambda: bool(list(folder.glob("*/profile.json"))), pilot)
        await app.workers.wait_for_complete()
        widget.backend_managers["omnivoice"] = target
        widget._update_profile_display([])
        widget.action_import_profile()
        import_dialog = await mounted_dialog(pilot, EnhancedFileOpen)
        import_dialog.dismiss(next(folder.glob("*/profile.json")))
        await wait_until(
            lambda: any(row["name"] == "narrator" for row in widget.profiles_data),
            pilot,
        )
        stored = target.get_profile("narrator")
        assert stored["reference_text"] == "the reference transcript"
        assert stored["description"] is None
        assert (
            tmp_path / "target" / "narrator" / stored["reference_audio"]
        ).read_bytes() == clip.read_bytes()
        # Editing a real OmniVoice profile whose persisted description is None
        # must mount VoiceProfileDialog without crashing TextArea(None).
        widget.selected_profile = "narrator"
        widget._update_button_states()
        widget.query_one("#edit-profile-btn", Button).press()
        edit_dialog = await mounted_dialog(pilot, VoiceProfileDialog)
        edit_dialog.query_one("#display-name-input", Input).value = "Edited narrator"
        edit_dialog.query_one("#save-btn", Button).press()
        await wait_until(
            lambda: (target.get_profile("narrator") or {}).get("display_name")
            == "Edited narrator",
            pilot,
        )
        await app.workers.wait_for_complete()
