"""Raw TOML recovery through the mounted canonical Settings screen."""

import asyncio
import threading
from pathlib import Path

import pytest
from textual.widgets import TextArea

from Tests.private_profile import is_private_profile_child, private_profile_test
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
from Tests.UI.test_destination_shells import DestinationHarness, _static_text
from Tests.UI.test_settings_category_sweep import (
    _build_test_app,
    _click_settings_category,
    _settle_settings,
    _wait_for,
)
from tldw_chatbook import config
from tldw_chatbook.UI.Settings_Modules.settings_advanced_config import AdvancedConfigSettings
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

# How long a held worker thread may take to reach, or be released from, its
# hold. A liveness cap only: each test still asserts the event happened. Two
# seconds was exceeded under load (-n 4 at load ~85: the save reached
# replace_snapshot after 2.0 s, and the test failed on the bound).
_EVENT_WAIT_SECONDS = 30.0


class RawSettingsHarness(DestinationHarness):
    CSS_PATH = str(BUNDLED_STYLESHEET)


@pytest.fixture
def raw_profile(monkeypatch, request):
    """Seed the case's own selected profile; the parent of a case does nothing.

    TASK-47113: this fixture used to point ``TLDW_CONFIG_PATH`` at a tmp file
    and force a reload. Since #2642 the config source stays bound to the
    profile it was imported under, so that redirect raised
    ``RecoveryRequired('raw_source_selection_changed')`` at setup for all 26
    cases. Every case runs under ``@private_profile_test``, as the sibling
    ``test_settings_web_search.py`` has since 53cad29c5e, and seeds the child's
    own config file and backup.
    """
    if not is_private_profile_child(request):
        return None
    path = Path(config.get_cli_config_path())
    path.write_text('[SearchSettings]\nsearch_provider_default = "serper"\n')
    path.with_suffix(".toml.bak").write_text(
        '[SearchSettings]\nsearch_provider_default = "brave"\n'
    )
    for name in (
        "_CONFIG_CACHE",
        "_CONFIG_CACHE_SOURCE",
        "_SETTINGS_CACHE",
        "_SETTINGS_CACHE_SOURCE",
        "_CONFIG_GENERATION",
        "settings",
    ):
        monkeypatch.setattr(config, name, getattr(config, name))
    config.load_cli_config_and_ensure_existence(force_reload=True)
    return path


def _read_disk(path):
    """What a post-write read sees, read without the guarded config reader.

    A fault wrapper cannot delegate to
    ``config._try_read_cli_config_serialized_unlocked``: once its module
    attribute is patched, the guarded original refuses with ``RecoveryRequired('config_source_not_installed')``
    (``config_participants.guarded``, #2642), so the raw save failed before
    its write (TASK-47113).
    """
    try:
        # Bytes, as the product reader does: text mode would turn a Windows
        # CRLF snapshot into LF and fail the snapshot comparison instead.
        return Path(path).read_bytes().decode("utf-8")
    except FileNotFoundError:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ['[broken\napi_key = "synthetic-key"', ""])
@private_profile_test
async def test_invalid_and_empty_raw_drafts_survive_navigation(
    request, raw_profile, text
):
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        screen.query_one("#settings-advanced-config-editor", TextArea).text = text
        await pilot.pause()
        await _click_settings_category(pilot, "overview")
        await _click_settings_category(pilot, "advanced-config")
        assert (
            screen.query_one("#settings-advanced-config-editor", TextArea).text == text
        )
        assert screen._category_has_unsaved_changes(SettingsCategoryId.ADVANCED_CONFIG)
        # TASK-33002.4 (2821551ce4) keeps the badge and counts the fields.
        assert _static_text(screen.query_one(".settings-state-banner")) == (
            "State: Validate, then Save · 1 unsaved | Draft kept when you leave; "
            "use raw editor controls."
        )
        assert "Save (s)" not in _static_text(
            screen.query_one(".settings-state-banner")
        )
        assert screen.query_one("#settings-advanced-save-config").disabled


@pytest.mark.asyncio
@private_profile_test
async def test_raw_draft_survives_settings_destination_recreation(request, raw_profile):
    host = RawSettingsHarness(_build_test_app(), "settings")
    text = '# unfinished edit\n[SearchSettings]\nsearch_provider_default = "exa"\n'
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        host.screen.query_one("#settings-advanced-config-editor", TextArea).text = text
        await pilot.pause()
        state = host.screen.save_state()
    restored = RawSettingsHarness(_build_test_app(), "settings", restored_state=state)
    async with restored.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        assert (
            restored.screen.query_one("#settings-advanced-config-editor", TextArea).text
            == text
        )
        assert restored.screen._category_has_unsaved_changes(
            SettingsCategoryId.ADVANCED_CONFIG
        )


@pytest.mark.asyncio
@private_profile_test
async def test_load_backup_requires_confirmation_before_replacing_draft(
    request, raw_profile
):
    original = raw_profile.read_text()
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        editor.text = "# valuable draft\n[SearchSettings]\n"
        await pilot.pause()
        await pilot.click("#settings-advanced-load-backup")
        assert await _wait_for(
            pilot, lambda: _dialog_button_laid_out(host, "#cancel-button")
        )
        assert isinstance(host.screen, ConfirmationDialog)
        assert await pilot.click("#cancel-button")
        await pilot.pause()
        assert editor.text.startswith("# valuable draft")
        assert raw_profile.read_text() == original


@pytest.mark.asyncio
@private_profile_test
async def test_validation_result_does_not_validate_newer_text(request, raw_profile):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    original = model.adapter.validate_raw_toml
    started, release = threading.Event(), threading.Event()

    def validate(text):
        started.set()
        release.wait(_EVENT_WAIT_SECONDS)
        return original(text)

    model.adapter.validate_raw_toml = validate
    task = asyncio.create_task(model.validate())
    assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
    model.edit("[broken")
    release.set()
    await task
    assert not model.can_save
    assert "Ready to save" not in model.result


@pytest.mark.asyncio
@private_profile_test
async def test_save_keeps_edits_made_while_write_is_running(request, raw_profile):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    submitted = '[SearchSettings]\nsearch_provider_default = "brave"\n'
    newer = submitted + "# later edit\n"
    model.edit(submitted)
    await model.validate()
    original = model.adapter.replace_snapshot
    started, release = threading.Event(), threading.Event()

    def save(text, snapshot):
        started.set()
        release.wait(_EVENT_WAIT_SECONDS)
        return original(text, snapshot)

    model.adapter.replace_snapshot = save
    task = asyncio.create_task(model.save())
    assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
    model.edit(newer)
    release.set()
    await task
    assert raw_profile.read_text() == submitted
    assert model.state.text == newer and model.state.is_dirty
    assert not model.can_save
    assert "Newer edits remain unsaved" in model.result


@pytest.mark.asyncio
@private_profile_test
async def test_delayed_backup_never_replaces_newer_draft(request, raw_profile):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    original = model.adapter.read_backup_serialized
    started, release = threading.Event(), threading.Event()

    def read():
        started.set()
        release.wait(_EVENT_WAIT_SECONDS)
        return original()

    model.adapter.read_backup_serialized = read
    task = asyncio.create_task(model.replace_draft("backup", model.state.revision))
    assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
    model.edit("# newest draft")
    release.set()
    await task
    assert model.state.text == "# newest draft"
    assert "Newer edits kept" in model.result


@pytest.mark.asyncio
@private_profile_test
async def test_external_edit_blocks_raw_save_and_preserves_backup(request, raw_profile):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    model.edit('[SearchSettings]\nsearch_provider_default = "brave"\n')
    await model.validate()
    backup = raw_profile.with_suffix(".toml.bak").read_text()
    config.save_setting_to_cli_config(
        "SearchSettings", "search_provider_default", "exa"
    )
    external = raw_profile.read_text()
    await model.inspect_current()
    assert not model.can_save and model.state.file_changed
    await model.save()
    assert raw_profile.read_text() == external
    assert raw_profile.with_suffix(".toml.bak").read_text() == backup
    assert model.state.is_dirty and "brave" in model.state.text


@pytest.mark.asyncio
@private_profile_test
async def test_save_failure_keeps_raw_work_and_safe_diagnostic(request, raw_profile):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    model.edit("# credential-draft\n[SearchSettings]\n")
    await model.validate()

    def fail(*args):
        raise OSError("synthetic-sensitive-content")

    model.adapter.replace_snapshot = fail
    await model.save()
    assert model.state.is_dirty and "credential-draft" in model.state.text
    assert "synthetic-sensitive-content" not in model.status


@pytest.mark.asyncio
async def test_bound_data_folder_refusal_says_why_and_what_to_do(tmp_path):
    """TASK-47104: the config owner's refusal reaches the editor as guidance.

    The refusal itself is pinned against real writers in
    Tests/Backup_Recovery/test_config_binding_writes.py; this pins the copy.
    """
    saved = config.ConfigFileSnapshot(
        tmp_path / "config.toml", '[general]\nusers_name = "default_user"\n'
    )
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    model.adapter.read_snapshot = lambda: saved

    def refuse(*args):
        raise config.ConfigDataFolderBoundError()

    model.adapter.replace_snapshot = refuse
    await model.inspect_current()
    model.edit('[general]\nusers_name = "alice"\n')
    await model.validate()
    assert model.can_save
    await model.save()
    assert model.state.snapshot == saved
    assert model.state.is_dirty and "alice" in model.state.text
    # Round 6: a Replace binds before publication and the binding survives an
    # abort, so "restored from a backup" is not true of every bound profile.
    assert model.status.startswith("Not saved: a backup Replace was started on this profile")
    assert "or an isolated restore created it" in model.status
    assert "ties it to its data folder" in model.status
    assert "restored from a backup" not in model.status
    assert "Changing that folder" in model.status
    assert "users_name" in model.status and "[paths]/[Paths] data_dir" in model.status
    assert "is not supported yet, and neither is a relative data_dir" in model.status
    # Round 5: true for every refused case, so no claim about the next start.
    assert "refuse to start" not in model.status
    assert "Restore the values that select the current folder" in model.status


@pytest.mark.asyncio
async def test_bound_storage_path_refusal_says_why_and_what_to_do(tmp_path):
    """TASK-47119: a database path outside a bound profile's folders.

    The refusal itself is pinned against real writers in
    Tests/Backup_Recovery/test_config_binding_writes.py; this pins the copy,
    which says which reason applied to which setting.
    """
    saved = config.ConfigFileSnapshot(tmp_path / "config.toml", "[general]\n")
    folder = tmp_path / "data" / "recovered"
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    model.adapter.read_snapshot = lambda: saved

    def refuse(*args):
        raise config.ConfigStoragePathBoundError(
            (
                ("media_db_path", "outside"),
                ("subscriptions_db_path", "relative"),
                ("evals_db_path", "outside"),
                ("writing_db_path", "not_a_path"),
            ),
            folder,
        )

    model.adapter.replace_snapshot = refuse
    await model.inspect_current()
    model.edit('[general]\n[database]\nmedia_db_path = "/elsewhere/media.db"\n')
    await model.validate()
    assert model.can_save
    await model.save()
    assert model.state.snapshot == saved
    assert model.state.is_dirty and "/elsewhere/media.db" in model.state.text
    assert model.status == (
        "Not saved: a backup Replace was started on this profile, or an isolated"
        " restore created it, and that keeps its databases inside the folders"
        " the restore covered. This save would put [database] media_db_path,"
        " [database] evals_db_path outside them. This save would give [database]"
        " subscriptions_db_path a relative path, which depends on the folder the"
        " app is started from. This save would set [database] writing_db_path to"
        " a value that is not a path. Choose an absolute path in a folder that"
        f" already exists inside this profile's folder ({folder}), or keep the"
        " current one, then Save again. Draft kept."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["snapshot", "runtime", "view"])
@pytest.mark.parametrize("newer_edit", [False, True])
@private_profile_test
async def test_committed_raw_save_survives_refresh_failure(
    request, raw_profile, monkeypatch, failure_phase, newer_edit
):
    original_text = raw_profile.read_text()
    submitted = '[SearchSettings]\nsearch_provider_default = "brave"\n'
    newer = submitted + "# later edit\n"

    def fail_refresh(*args, **kwargs):
        raise RuntimeError("synthetic-sensitive-content")

    model = AdvancedConfigSettings(
        lambda: None, fail_refresh if failure_phase == "view" else lambda loaded: None
    )
    await model.inspect_current()
    model.edit(submitted)
    await model.validate()
    if failure_phase == "runtime":
        monkeypatch.setattr(config, "_publish_runtime_config_unlocked", fail_refresh)
    elif failure_phase == "snapshot":
        read = _read_disk

        def fail_post_write_read(path):
            serialized = read(path)
            if serialized == submitted:
                fail_refresh()
            return serialized

        monkeypatch.setattr(
            config, "_try_read_cli_config_serialized_unlocked", fail_post_write_read
        )

    replace = model.adapter.replace_snapshot
    started, release = threading.Event(), threading.Event()

    def replace_then_wait(text, snapshot):
        try:
            return replace(text, snapshot)
        finally:
            started.set()
            release.wait(_EVENT_WAIT_SECONDS)

    model.adapter.replace_snapshot = replace_then_wait
    task = asyncio.create_task(model.save())
    try:
        assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
        assert raw_profile.read_text() == submitted
        if newer_edit:
            model.edit(newer)
    finally:
        release.set()
        await task

    assert raw_profile.with_suffix(".toml.bak").read_text() == original_text
    assert model.state.baseline_text == submitted
    assert model.state.text == (newer if newer_edit else submitted)
    assert model.state.is_dirty is newer_edit
    assert model.status.startswith("Saved to disk")
    assert "restart" in model.status.lower()
    assert "synthetic-sensitive-content" not in model.status
    if newer_edit:
        assert not model.can_save
        assert "Newer edits remain unsaved" in model.status
    if failure_phase == "snapshot":
        assert model.state.snapshot is None
        assert not model.can_save
        assert "Revert" in model.status
    else:
        assert model.state.snapshot.serialized == submitted


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_edit", [False, True])
@private_profile_test
async def test_missing_committed_snapshot_requires_explicit_reload_after_navigation(
    request, raw_profile, monkeypatch, newer_edit
):
    submitted = '[SearchSettings]\nsearch_provider_default = "brave"\n'
    external = '[SearchSettings]\nsearch_provider_default = "exa"\n'
    newer = submitted + "# valuable newer edit\n"
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        model = screen._raw_config_model()
        screen.query_one(TextArea).text = submitted
        await model.validate()
        read = _read_disk

        def fail_post_write_read(path):
            serialized = read(path)
            if serialized == submitted:
                raise OSError("synthetic post-write read failure")
            return serialized

        with monkeypatch.context() as fault:
            fault.setattr(
                config, "_try_read_cli_config_serialized_unlocked", fail_post_write_read
            )
            await model.save()
        assert raw_profile.read_text() == submitted
        assert model.state.snapshot is None
        if newer_edit:
            screen.query_one(TextArea).text = newer
        await _click_settings_category(pilot, "overview")
        raw_profile.write_text(external)
        await _click_settings_category(pilot, "advanced-config")
        await host.workers.wait_for_complete()
        await model.validate()
        assert model.state.snapshot is None
        assert not model.can_save
        assert screen.query_one("#settings-advanced-save-config").disabled
        assert "Revert" in model.status
        await model.save()
        assert raw_profile.read_text() == external
        assert screen.query_one(TextArea).text == (newer if newer_edit else submitted)

        await pilot.click("#settings-advanced-revert-config")
        if isinstance(host.screen, ConfirmationDialog):
            assert await _wait_for(
                pilot, lambda: _dialog_button_laid_out(host, "#confirm-button")
            )
            assert await pilot.click("#confirm-button")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert model.state.snapshot.serialized == external
        assert screen.query_one(TextArea).text == external
        await model.validate()
        assert model.can_save


def _dialog_button_laid_out(host, selector: str) -> bool:
    """A confirmation dialog is on top and its ``selector`` button has a region."""
    if not isinstance(host.screen, ConfirmationDialog):
        return False
    buttons = host.screen.query(selector)
    return bool(buttons) and buttons.first().region.height > 0


@pytest.mark.asyncio
@private_profile_test
async def test_revert_cancel_keeps_draft_then_confirm_reloads_latest(
    request, raw_profile
):
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        editor = screen.query_one(TextArea)
        editor.text = "# keep until confirmed"
        await pilot.pause()
        await pilot.click("#settings-advanced-revert-config")
        # Pilot.click aims at the button's region when called. A dialog button
        # that has mounted but not yet been laid out has Region(0, 0, 0, 0),
        # so the click missed and the dialog stayed open (1 run in 5 under
        # load). Wait for the button's layout and require the click to land.
        assert await _wait_for(
            pilot, lambda: _dialog_button_laid_out(host, "#cancel-button")
        )
        assert await pilot.click("#cancel-button")
        assert await _wait_for(pilot, lambda: host.screen is screen)
        assert editor.text == "# keep until confirmed"
        config.save_setting_to_cli_config(
            "SearchSettings", "search_provider_default", "tavily"
        )
        await pilot.click("#settings-advanced-revert-config")
        assert await _wait_for(
            pilot, lambda: _dialog_button_laid_out(host, "#confirm-button")
        )
        assert await pilot.click("#confirm-button")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert "tavily" in editor.text
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.ADVANCED_CONFIG
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 35), (80, 24)])
@private_profile_test
async def test_raw_controls_fit_and_keyboard_save_revert_work(
    request, raw_profile, size
):
    import os

    from textual.widgets import Button

    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=size) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        editor = screen.query_one(TextArea)
        for button in screen.query("#settings-advanced-config-actions Button"):
            assert button.region.width >= 16
            assert 0 <= button.region.y < size[1] - 1
            # TASK-47113: the stacked-actions rule (41ba82aa86) laid this grid
            # out as a column inside its two-row height, so Load Backup and
            # Revert sat under the status lines and a click hit the text.
            region = button.region
            center = (region.x + region.width // 2, region.y + region.height // 2)
            assert screen.get_widget_at(*center)[0] is button, button.id
        assert editor.content_region.height >= 3
        if capture_dir := os.environ.get("RAW_UX_CAPTURE_DIR"):
            folder = Path(capture_dir)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"raw-{size[0]}x{size[1]}.svg").write_text(
                host.export_screenshot()
            )
        editor.text = "#"
        editor.focus()
        editor.move_cursor((0, 1))
        await pilot.press("r")
        await pilot.pause()
        assert host.screen is screen and editor.text == "#r"
        screen.query_one("#settings-advanced-validate-config", Button).focus()
        await pilot.press("enter")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert not screen.query_one("#settings-advanced-save-config", Button).disabled
        await pilot.press("tab")
        assert host.focused.id == "settings-advanced-save-config"
        await pilot.press("enter")
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.ADVANCED_CONFIG
        )
        assert (
            raw_profile.read_text() == ""
        )  # TOML owner normalizes a comment-only table.
        editor.text = "# newer work"
        await pilot.pause()
        screen.query_one("#settings-advanced-validate-config", Button).focus()
        await pilot.press("r")
        assert isinstance(host.screen, ConfirmationDialog)
        await pilot.press("escape")
        await pilot.pause()
        assert editor.text == "# newer work"
        if capture_dir:
            (folder / f"raw-{size[0]}x{size[1]}-draft.svg").write_text(
                host.export_screenshot()
            )


@pytest.mark.asyncio
@private_profile_test
async def test_initial_config_read_does_not_block_ui_thread(
    request, raw_profile, monkeypatch
):
    from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import SettingsConfigAdapter

    main_thread = threading.get_ident()
    original = SettingsConfigAdapter.read_snapshot
    started, release = threading.Event(), threading.Event()
    calls = []

    def read(adapter):
        calls.append(threading.get_ident())
        started.set()
        release.wait(_EVENT_WAIT_SECONDS)
        return original(adapter)

    monkeypatch.setattr(SettingsConfigAdapter, "read_snapshot", read)
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    assert not calls, "Constructing the panel must not read or lock the config file"
    task = asyncio.create_task(model.inspect_current())
    try:
        assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
        assert calls == [calls[0]] and calls[0] != main_thread
        model.edit("# work arriving during initial load")
    finally:
        release.set()
    await task
    assert model.state.snapshot is not None
    assert model.state.text == "# work arriving during initial load"
    assert model.state.is_dirty and not model.state.file_changed


@pytest.mark.asyncio
@private_profile_test
async def test_save_completion_on_another_category_keeps_its_banner(
    request, raw_profile
):
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        model = screen._raw_config_model()
        submitted = '[SearchSettings]\nsearch_provider_default = "brave"\n'
        model.edit(submitted)
        await model.validate()
        original = model.adapter.replace_snapshot
        started, release = threading.Event(), threading.Event()

        def save(text, snapshot):
            started.set()
            release.wait(_EVENT_WAIT_SECONDS)
            return original(text, snapshot)

        model.adapter.replace_snapshot = save
        task = asyncio.create_task(model.save())
        try:
            assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
            screen.query_one("#settings-category-overview").focus()
            await pilot.press("enter")
            await pilot.pause()
            assert screen.active_category == "overview"
            banner = _static_text(screen.query_one(".settings-state-banner"))
        finally:
            release.set()
        await task
        await pilot.pause()
        assert _static_text(screen.query_one(".settings-state-banner")) == banner
        await _click_settings_category(pilot, "advanced-config")
        assert "brave" in screen.query_one(TextArea).text
        assert not screen._category_has_unsaved_changes(
            SettingsCategoryId.ADVANCED_CONFIG
        )


@pytest.mark.asyncio
@private_profile_test
async def test_save_finishes_after_settings_destination_is_recreated(
    request, raw_profile
):
    from textual.screen import Screen

    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    app = _build_test_app()
    host = RawSettingsHarness(app, "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        screen = host.screen
        model = screen._raw_config_model()
        model.edit('[SearchSettings]\nsearch_provider_default = "brave"\n')
        await model.validate()
        original = model.adapter.replace_snapshot
        started, release = threading.Event(), threading.Event()

        def save(text, snapshot):
            started.set()
            release.wait(_EVENT_WAIT_SECONDS)
            return original(text, snapshot)

        model.adapter.replace_snapshot = save
        await pilot.click("#settings-advanced-save-config")
        assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
        state = screen.save_state()
        restored = SettingsScreen(app)
        restored.restore_state(state)
        try:
            await host.switch_screen(Screen())
            await host.switch_screen(restored)
            await pilot.pause()
        finally:
            release.set()
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert app.app_config["SearchSettings"]["search_provider_default"] == "brave"
        assert not restored._category_has_unsaved_changes(
            SettingsCategoryId.ADVANCED_CONFIG
        )
        assert not restored._raw_config_model().state.file_changed


@pytest.mark.asyncio
@private_profile_test
async def test_status_refresh_cannot_erase_a_queued_keystroke(request, raw_profile):
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        model = host.screen._raw_config_model()
        editor = host.screen.query_one(TextArea)
        editor.focus()
        await pilot.pause()
        original = editor.post_message
        armed = True

        def post(message):
            nonlocal armed
            if armed and isinstance(message, TextArea.Changed):
                armed = False
                asyncio.get_running_loop().call_soon(model._emit)
            return original(message)

        editor.post_message = post
        before = editor.text
        await pilot.press("x")
        await pilot.pause()
        assert editor.text == "x" + before
        assert model.state.text == editor.text and model.state.is_dirty


@pytest.mark.asyncio
@private_profile_test
async def test_old_inspect_failure_cannot_invalidate_successful_revert(
    request, raw_profile
):
    model = AdvancedConfigSettings(lambda: None, lambda loaded: None)
    await model.inspect_current()
    original = model.adapter.read_snapshot
    started, release = threading.Event(), threading.Event()

    def read():
        if threading.current_thread().name and not started.is_set():
            started.set()
            release.wait(_EVENT_WAIT_SECONDS)
            raise OSError("old read failure")
        return original()

    model.adapter.read_snapshot = read
    task = asyncio.create_task(model.inspect_current())
    try:
        assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
        await model.replace_draft("revert", model.state.revision)
    finally:
        release.set()
    await task
    assert not model.state.file_changed
    assert "Reloaded current config" in model.status


@pytest.mark.asyncio
@private_profile_test
async def test_backup_actions_serialize_and_repeated_loads_use_current_backup(
    request, raw_profile, monkeypatch
):
    started, release = threading.Event(), threading.Event()
    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(120, 35)) as pilot:
        await _settle_settings(pilot)
        await _click_settings_category(pilot, "advanced-config")
        model = host.screen._raw_config_model()
        original = model.adapter.read_backup_serialized
        calls = []

        def read():
            calls.append(True)
            started.set()
            assert release.wait(_EVENT_WAIT_SECONDS)
            return original()

        monkeypatch.setattr(model.adapter, "read_backup_serialized", read)
        button = host.screen.query_one("#settings-advanced-load-backup")
        button.focus()
        await pilot.press("enter")
        try:
            assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
            assert button.disabled
            await model.replace_draft("backup", model.state.revision)
            assert len(calls) == 1
        finally:
            release.set()
        await host.workers.wait_for_complete()
        assert "brave" in model.state.text
        assert "Backup loaded" in model.result
        raw_profile.with_suffix(".toml.bak").write_text(
            '[SearchSettings]\nsearch_provider_default = "exa"\n'
        )
        await pilot.pause()
        from tldw_chatbook.Widgets.settings_advanced_config_panel import (
            AdvancedConfigPanel,
        )

        assert model.state.is_dirty and not model.busy
        host.screen.query_one(AdvancedConfigPanel).request_replacement("backup")
        assert await _wait_for(
            pilot, lambda: _dialog_button_laid_out(host, "#confirm-button")
        )
        assert await pilot.click("#confirm-button")
        await host.workers.wait_for_complete()
        assert len(calls) == 2
        assert "exa" in model.state.text
        assert "Backup loaded" in model.result
        assert model.state.validated_revision is None


@pytest.mark.asyncio
@private_profile_test
async def test_config_read_finishing_while_the_panel_leaves_paints_nothing(
    request, monkeypatch
):
    """TASK-47106: leaving Advanced Config drops the panel's editor and rows
    before Textual unmounts it, and the panel stays the model's view and
    editor reader until it unmounts. The app-owned initial read that finished
    in between read the dropped editor through ``editor_text``, then painted
    through ``refresh_state``; the worker's ``NoMatches`` ended the app."""
    from textual.widgets import Button
    from textual.worker import WorkerState

    from Tests.UI.removal_window import hold_exit, until
    from tldw_chatbook.UI.Settings_Modules.settings_config_adapter import (
        SettingsConfigAdapter,
    )
    from tldw_chatbook.Widgets.settings_advanced_config_panel import (
        AdvancedConfigPanel,
    )

    original = SettingsConfigAdapter.read_snapshot
    started, release = threading.Event(), threading.Event()

    def read(adapter):
        started.set()
        release.wait(_EVENT_WAIT_SECONDS)
        return original(adapter)

    host = RawSettingsHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle_settings(pilot)
        screen = host.screen
        monkeypatch.setattr(SettingsConfigAdapter, "read_snapshot", read)
        hold = asyncio.Event()
        screen.query_one("#settings-category-advanced-config", Button).press()
        # From here the read thread may be parked: every exit releases it.
        try:
            assert await asyncio.to_thread(started.wait, _EVENT_WAIT_SECONDS)
            (worker,) = [w for w in host.workers if w.group == "raw-config-inspect"]
            panel = screen.query_one(AdvancedConfigPanel)
            # Hold the guide's exit so the window (editor and rows dropped,
            # panel not yet unmounted) stays open until the worker resumed.
            sibling = panel.children[0]
            hold_exit(sibling, hold)
            screen.query_one("#settings-category-overview", Button).press()
            await until(
                lambda: list(panel.children) == [sibling], "the editor never left"
            )
            assert panel.model.view_changed == panel.refresh_state
            assert panel.model.read_editor == panel.editor_text
            release.set()
            await until(lambda: worker.is_finished, "the read never finished")
        finally:
            release.set()
            hold.set()
        await until(lambda: not panel.is_attached, "the panel never unmounted")
        assert worker.state is WorkerState.SUCCESS, repr(worker.error)
        assert host.is_running
        assert screen.active_category == "overview"
        model = screen._raw_config_model()
        assert model.state.snapshot is not None and not model.busy


@pytest.mark.asyncio
async def test_a_panel_mounted_as_the_app_exits_reads_and_paints_nothing():
    """TASK-34100.71's light tier: Settings can mount Advanced Config just as
    the app exits (the wizard's Manual setup route, then quit). Textual refuses
    every mount once ``App._exit`` is set, so the panel composes with no
    editor or rows, but its ``on_mount`` still hooked the model and started
    the app-owned config read. The read then queried the missing editor and
    its ``NoMatches`` failed the exit (``WorkerFailed`` out of ``run_test``)."""
    from types import SimpleNamespace

    from textual.app import App
    from textual.containers import Vertical

    from tldw_chatbook.Widgets.settings_advanced_config_panel import (
        AdvancedConfigPanel,
    )

    class Host(App):
        def compose(self):
            yield Vertical(id="host")

    model = AdvancedConfigSettings(changed=lambda: None, applied=lambda _r: None)
    model.adapter = SimpleNamespace(read_snapshot=lambda: None)  # no config I/O
    host = Host()
    async with host.run_test():
        panel = AdvancedConfigPanel(model, ())
        mounted = host.query_one("#host", Vertical).mount(panel)
        host.exit()
        await mounted
        assert not panel.children
        assert model.view_changed is None and model.read_editor is None
        assert not [w for w in host.workers if w.group == "raw-config-inspect"]
