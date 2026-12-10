"""TASK-32948: Settings > Theme opens on the picker; Clone/New swap in the editor."""

import pytest
from textual.widgets import ContentSwitcher

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_settings_category_sweep import _wait_for
from Tests.UI.test_settings_overview_search_journeys import _category
from Tests.UI.test_settings_speech_tts_panel import _StyledDestinationHarness
from tldw_chatbook.css.Themes.themes import ALL_THEMES


def _host():
    host = _StyledDestinationHarness(_build_test_app(), "settings")
    for theme in ALL_THEMES:
        host.register_theme(theme)
    return host


@pytest.mark.asyncio
@private_profile_test
async def test_theme_category_opens_on_the_picker_without_state_banner(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-picker"
        assert not host.screen.query("#settings-category-state-banner")
        # R6: only the picker has Clone/New (PR 2 removed the editor's).
        for button_id in ("clone", "new"):
            assert len(host.screen.query(f"#settings-theme-{button_id}")) == 0
            assert len(host.screen.query(f"#settings-theme-picker-{button_id}")) == 1


@pytest.mark.asyncio
@private_profile_test
async def test_clone_opens_editor_and_back_returns(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-editor-view"
        editor = host.screen.query_one("#settings-theme-editor")
        assert editor.current_theme_name.endswith("_copy")
        assert not host.screen.query("#settings-theme-set-default")
        editor.is_modified = False
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        assert pane.current == "settings-theme-picker"


@pytest.mark.asyncio
@private_profile_test
async def test_back_with_unsaved_edits_asks_first(request):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        host.screen.query_one("#settings-theme-editor").is_modified = True
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        assert isinstance(host.screen, ThemeLeaveModal)
        await pilot.press("escape")  # Stay
        await pilot.pause(0.2)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-editor-view"


@pytest.mark.asyncio
@private_profile_test
async def test_appearance_shows_read_only_theme_row_and_opens_picker(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Appearance")
        assert not host.screen.query("#settings-appearance-theme")
        summary = str(host.screen.query_one("#settings-appearance-theme-summary").render())
        assert "launch default" in summary and "active" in summary
        host.theme = "nord"  # e.g. from the palette, while Appearance is open
        await pilot.pause(0.2)
        assert "active: Nord" in str(host.screen.query_one("#settings-appearance-theme-summary").render())
        await pilot.click("#settings-appearance-open-theme")
        await pilot.pause(0.3)
        assert host.screen.query_one("#settings-theme-pane").current == "settings-theme-picker"


@pytest.mark.asyncio
@private_profile_test
async def test_open_theme_highlights_the_launch_default(request):
    # Task 5 (TASK-32948 PR 2, spec §8): Open Theme highlights the launch
    # default, not whatever happens to be active right now -- those can
    # differ (e.g. a palette Try/Use elsewhere in the session).
    from tldw_chatbook.Widgets.settings_theme_picker import ThemePicker

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Appearance")
        host.theme = "nord"  # active diverges from the launch default (textual-dark)
        await pilot.pause(0.2)
        await pilot.click("#settings-appearance-open-theme")
        await pilot.pause(0.3)
        picker = host.screen.query_one(ThemePicker)
        assert picker.highlighted_id == "textual-dark"


def test_appearance_save_sections_carry_no_default_theme():
    # Spec §8, structural: Appearance never writes general.default_theme --
    # not even the value it read. The config writer sets keys one by one
    # (config._apply_literal_mutation_unlocked), so an absent key leaves the
    # file's launch default alone.
    from dataclasses import replace

    from tldw_chatbook.UI.Screens import settings_appearance_defaults as sad

    values = replace(sad.SettingsAppearanceDefaults(), default_theme="textual-light")
    sections = sad.build_appearance_save_sections(
        {"general": {"default_theme": "nord", "palette_theme_limit": 3}}, values
    )
    assert "default_theme" not in sections["general"]
    assert "palette_theme_limit" in sections["general"]


async def _save_appearance(host, pilot, saved):
    from textual.widgets import Input

    await _category(host, pilot, "Appearance")
    screen = host.screen
    limit = screen.query_one("#settings-appearance-palette-theme-limit", Input)
    limit.value = "7" if limit.value != "7" else "6"
    screen.handle_appearance_palette_theme_limit_changed(Input.Changed(limit, limit.value))
    await pilot.pause()
    before = len(saved)
    await pilot.click("#settings-save-category")
    for _ in range(40):
        await pilot.pause(0.05)
        if len(saved) > before and "Appearance defaults saved." in str(
            screen.query_one("#settings-appearance-save-result").render()
        ):
            return
    raise AssertionError("Appearance save did not complete")


@pytest.fixture
def appearance_writes(monkeypatch):
    from tldw_chatbook.UI.Screens import settings_screen as settings_screen_module

    saved = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)
    return saved


@pytest.mark.asyncio
@private_profile_test
async def test_appearance_save_round_trip_keeps_launch_default(request, appearance_writes):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        config = host.screen.app_instance.app_config
        config.setdefault("general", {})["default_theme"] = "dracula"
        await _save_appearance(host, pilot, appearance_writes)
        assert "default_theme" not in appearance_writes[-1]["general"]
        assert config["general"]["default_theme"] == "dracula"


@pytest.mark.asyncio
@private_profile_test
async def test_launch_default_changed_survives_a_later_appearance_save(request, appearance_writes):
    # Task 6 review: the editor's Delete -> _fall_back_after_delete path posts
    # LaunchDefaultChanged; a later Appearance Save must not clobber it.
    from tldw_chatbook.Widgets.settings_theme_editor import SettingsThemeEditor

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        host.screen.post_message(SettingsThemeEditor.LaunchDefaultChanged("nord"))
        await pilot.pause()
        config = host.screen.app_instance.app_config
        assert config["general"]["default_theme"] == "nord"
        await _save_appearance(host, pilot, appearance_writes)
        assert "default_theme" not in appearance_writes[-1]["general"]
        assert config["general"]["default_theme"] == "nord"


@pytest.mark.asyncio
@private_profile_test
async def test_revert_chip_survives_a_category_round_trip(request, monkeypatch):
    # R9 / spec §5: the pending Revert lasts for the session.
    from types import SimpleNamespace

    from textual.widgets import Button

    from tldw_chatbook.css.Themes import theme_catalog as tc

    writes = []
    monkeypatch.setattr(
        tc, "_apply_config_mutation",
        lambda m: writes.append(m) or SimpleNamespace(file_replaced=True, caches_reloaded=True),
    )
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        original, launch = host.theme, tc.current_launch_default()
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("down", "enter")  # Use
        await pilot.pause(0.2)
        assert host.theme != original
        await _category(host, pilot, "Appearance")
        await _category(host, pilot, "Theme")
        revert = host.screen.query_one("#settings-theme-revert", Button)
        assert revert.display
        revert.press()
        await pilot.pause(0.2)
        assert host.theme == original
        assert writes[-1] == {"general": {"default_theme": launch}}


async def _dirty_editor_then_back(host, pilot, choice):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    await _category(host, pilot, "Theme")
    host.screen.query_one("#settings-theme-list").focus()
    await pilot.press("c")  # Clone opens clean (TASK-32948 PR 2) ...
    await pilot.pause(0.2)
    await _edit_primary(host, pilot)  # ... so make a real edit
    screen = host.screen
    # custom_themes_path is the private profile's themes dir (the editor's
    # writer refuses paths outside the profile, so no tmp_path override).
    editor = screen.query_one("#settings-theme-editor")
    assert editor.is_modified and screen.theme_editor_modified
    await pilot.click("#settings-theme-back")
    await pilot.pause(0.2)
    assert isinstance(host.screen, ThemeLeaveModal)
    await pilot.click(choice)
    await host.workers.wait_for_complete()
    await pilot.pause(0.2)
    return screen, editor


@pytest.mark.asyncio
@private_profile_test
async def test_back_discard_clears_both_flags_and_shows_picker(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        screen, editor = await _dirty_editor_then_back(host, pilot, "#settings-theme-leave-discard")
        assert editor.is_modified is False and screen.theme_editor_modified is False
        assert screen.query_one("#settings-theme-pane", ContentSwitcher).current == "settings-theme-picker"
        assert not (editor.custom_themes_path / f"{editor.current_theme_name}.toml").exists()


@pytest.mark.asyncio
@private_profile_test
async def test_back_save_writes_the_theme_then_shows_picker(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        screen, editor = await _dirty_editor_then_back(host, pilot, "#settings-theme-leave-save")
        assert (editor.custom_themes_path / f"{editor.current_theme_name}.toml").exists()
        assert editor.is_modified is False
        assert screen.query_one("#settings-theme-pane", ContentSwitcher).current == "settings-theme-picker"


@pytest.mark.asyncio
@private_profile_test
async def test_back_save_refused_stays_in_editor_with_edits(request):
    from textual.widgets import Input

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)  # Clone opens clean; make it dirty
        name = host.screen.query_one("#settings-theme-name", Input)
        name.value = "textual-dark"  # built-in: Save refuses
        await pilot.pause()
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-leave-save")
        await host.workers.wait_for_complete()
        await pilot.pause(0.2)
        screen = host.screen
        assert screen.query_one("#settings-theme-pane", ContentSwitcher).current == "settings-theme-editor-view"
        assert screen.query_one("#settings-theme-editor").is_modified
        assert screen.query_one("#settings-theme-name", Input).value == "textual-dark"
        themes_dir = screen.query_one("#settings-theme-editor").custom_themes_path
        assert not (themes_dir / "textual-dark.toml").exists()


def test_appearance_validation_ignores_theme():
    from dataclasses import replace

    from tldw_chatbook.UI.Screens import settings_appearance_defaults as sad

    values = replace(sad.SettingsAppearanceDefaults(), default_theme="")
    assert sad.validate_appearance_defaults(values).valid


# TASK-32948 Task 7: layout CSS, geometry and contrast at 80x24 and 190x55.
# R6: the picker's Clone/New buttons are `#settings-theme-picker-clone` /
# `#settings-theme-picker-new` (PR 2 removed the editor's own Clone/New).
PICKER_CONTROLS = (
    "#settings-theme-filter",
    "#settings-theme-list",
    "#settings-theme-picker-preview",
    "#settings-theme-use",
    "#settings-theme-try",
    "#settings-theme-picker-clone",
    "#settings-theme-picker-new",
    "#settings-theme-picker-import",
)

# TASK-32948 PR 2 Task 6: the four yours-only file-action buttons, visible
# only once a user theme is highlighted (`_show` gates on origin == "yours").
YOURS_ONLY_CONTROLS = (
    "#settings-theme-picker-edit",
    "#settings-theme-picker-rename",
    "#settings-theme-picker-delete",
    "#settings-theme-picker-export",
)

# The editor view behind Clone/New/Edit: header + Save/Save as replaced the
# tree (PR 2 Task 4).
EDITOR_CONTROLS = (
    "#settings-theme-back",
    "#settings-theme-name",
    "#settings-theme-save",
    "#settings-theme-save-as",
    "#settings-theme-apply",
)


def _visible(host, widget):
    geometry = host.screen._compositor.find_widget(widget)
    return geometry.region.intersection(geometry.clip)


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
# TASK-33064: 120x36 and 150x40 are the own-width stacked layout (list over card).
@pytest.mark.parametrize("size", [(80, 24), (120, 36), (150, 40), (190, 55)])
@private_profile_test
async def test_every_picker_control_is_reachable(request, theme, size):
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=size) as pilot:
        host.theme = theme
        await _highlight(host, pilot, "mine")
        for selector in PICKER_CONTROLS + YOURS_ONLY_CONTROLS:
            widget = host.screen.query_one(selector)
            widget.scroll_visible(animate=False)
            await pilot.pause(0.1)
            region = _visible(host, widget)
            assert region.height > 0 and region.width > 0, f"{selector} unreachable at {size}"
        lst = host.screen.query_one("#settings-theme-list")
        # The yours-only row sits below the list; scrolling to reach it (the
        # last control checked above) can leave the list itself scrolled
        # off-screen, so re-scroll it into view before measuring its rows.
        lst.scroll_visible(animate=False)
        await pilot.pause(0.1)
        assert _visible(host, lst).height >= 5, f"list shows <5 rows at {size}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (190, 55)])
@private_profile_test
async def test_every_editor_control_is_reachable(request, size):
    from Tests.UI.theme_editor_helpers import open_theme_editor

    host = _host()
    async with host.run_test(size=size) as pilot:
        await _category(host, pilot, "Theme")
        await open_theme_editor(host, pilot)
        for selector in EDITOR_CONTROLS:
            widget = host.screen.query_one(selector)
            widget.scroll_visible(animate=False)
            await pilot.pause(0.1)
            region = _visible(host, widget)
            assert region.height > 0 and region.width > 0, f"{selector} unreachable at {size}"


@pytest.mark.asyncio
@private_profile_test
async def test_appearance_summary_recomposes_after_launch_default_changes_elsewhere(
    request,
):
    """Task 6 review ⚠️: after a launch-default change made off-screen (what
    the editor's Delete does when the deleted theme WAS the launch default --
    ``SettingsThemeEditor._fall_back_after_delete`` writes
    ``textual-dark`` through ``_persist_launch_default``), Appearance must show the
    new value on its next visit.

    This changes the launch default the same way Delete's fallback does --
    a real ``apply_settings_mutation_to_cli_config`` write, not an
    ``app.theme`` switch -- so Appearance's ``theme_changed_signal``
    subscription (which only fires on ACTIVE theme changes) cannot be what
    catches it; only recomposing the detail pane on category re-entry can.
    """
    from tldw_chatbook.config import apply_settings_mutation_to_cli_config

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Appearance")
        before = str(host.screen.query_one("#settings-appearance-theme-summary").render())
        assert "Textual Dark" in before or "textual-dark" in before

        result = apply_settings_mutation_to_cli_config({"general": {"default_theme": "nord"}})
        assert result.file_replaced

        await _category(host, pilot, "Theme")
        await _category(host, pilot, "Appearance")
        after = str(host.screen.query_one("#settings-appearance-theme-summary").render())
        assert "Nord" in after
        assert after != before



@pytest.mark.asyncio
@private_profile_test
async def test_search_for_an_editor_field_lands_on_the_picker_list(request):
    # The editor sits hidden behind the picker (ContentSwitcher); a search
    # landing must not put focus -- and keystrokes -- into a hidden Input.
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Primary color")
        await pilot.pause(0.2)
        screen = host.screen
        assert screen.query_one("#settings-theme-pane", ContentSwitcher).current == "settings-theme-picker"
        assert host.focused is not None and host.focused.id == "settings-theme-list"
        await pilot.press("z", "9")
        await pilot.pause(0.2)
        assert screen.query_one("#settings-theme-editor").is_modified is False
        assert screen.theme_editor_modified is False


@pytest.mark.asyncio
@private_profile_test
async def test_theme_help_copy_describes_the_picker(request):
    from textual.widgets import Button

    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Overview")
        screen = host.screen
        notes = " ".join(screen._category_help_notes(SettingsCategoryId.THEME))
        assert "Save contract: Applies immediately." in notes
        assert "Use/Try apply at once; Save in the editor stores a theme file." in notes
        assert "Read-only" not in notes and "Review readiness" not in notes
        summary = screen._category_summary_by_id(SettingsCategoryId.THEME)
        assert "Full theme editor" not in summary.description
        button = screen.query_one("#settings-open-appearance", Button)
        assert "editor" not in str(button.label).lower()
        assert "editor" not in str(button.tooltip).lower()


# TASK-32948 PR 2 Task 3: the picker's file actions route through the
# editor's backup-scoped API; Rename prompts via RagProfileNameModal.
def _loaded(path):
    """The theme the startup loader builds from ``path`` (TASK-33003.6: a bare
    ``Theme()`` lacks the $tldw-boundary every loaded theme carries, so the
    stylesheet fails to parse the moment it is applied)."""
    import tomllib

    from tldw_chatbook.css.Themes.themes import theme_from_file_data

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return theme_from_file_data(data, path.stem, path.name)


def _saved_theme(host, name="mine"):
    """Write ``name`` into the private profile's themes dir and register it
    (the test harness does not run the app's startup theme loader)."""
    from tldw_chatbook import config

    themes = config._get_effective_config_path().parent / "themes"
    themes.mkdir(exist_ok=True)
    path = themes / f"{name}.toml"
    path.write_text(
        f'[theme]\nname = "{name}"\ndark = true\n[colors]\nprimary = "#0099FF"\n',
        encoding="utf-8",
    )
    host.register_theme(_loaded(path))
    return path


async def _highlight(host, pilot, theme_id):
    await _category(host, pilot, "Theme")
    lst = host.screen.query_one("#settings-theme-list")
    lst.highlighted = lst.get_option_index(theme_id)
    lst.focus()
    await pilot.pause(0.1)


def _picker_ids(host):
    return {e.id for e in host.screen.query_one("#settings-theme-picker").entries}


@pytest.mark.asyncio
@private_profile_test
async def test_rename_from_picker_prompts_and_renames(request):
    from textual.widgets import Input

    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    host = _host()
    path = _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("r")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        host.screen.query_one("#settings-rag-profile-name-input", Input).value = "ours"
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.3)
        picker = host.screen.query_one("#settings-theme-picker")
        assert picker.highlighted_id == "ours"
        assert "ours" in _picker_ids(host) and "mine" not in _picker_ids(host)
        assert not path.exists() and (path.parent / "ours.toml").exists()


@pytest.mark.asyncio
@private_profile_test
async def test_delete_from_picker_confirms_and_rebuilds(request):
    host = _host()
    path = _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("delete")
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # "Delete theme"
        await pilot.pause(0.3)
        assert not path.exists()
        assert "mine" not in _picker_ids(host)


@pytest.mark.asyncio
@private_profile_test
async def test_edit_opens_saved_theme_in_editor(request):
    from textual.widgets import Input

    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("e")
        await pilot.pause(0.2)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-editor-view"
        assert host.screen.query_one("#settings-theme-name", Input).value == "mine"
        assert host.screen.query_one("#settings-theme-editor").is_modified is False


@pytest.mark.asyncio
@private_profile_test
async def test_picker_lists_via_editor_scope(request, monkeypatch):
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Widgets.settings_theme_editor import (
        THEMES_UNAVAILABLE_LABEL,
        SettingsThemeEditor,
    )

    def paused(self):
        raise RecoveryRequired("x")

    monkeypatch.setattr(SettingsThemeEditor, "user_theme_listing", paused)
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        picker = host.screen.query_one("#settings-theme-picker")
        assert picker.files_available is False
        lst = host.screen.query_one("#settings-theme-list")
        prompts = [str(lst.get_option_at_index(i).prompt) for i in range(lst.option_count)]
        assert THEMES_UNAVAILABLE_LABEL in prompts


# TASK-32948 PR 2 Task 4: the editor loses its tree and library buttons,
# gains a header and Save as; Save returns to the picker.
async def _edit_primary(host, pilot, colour="#123456"):
    from textual.widgets import Input

    host.screen.query_one("#settings-theme-color-primary", Input).value = colour
    await pilot.pause(0.1)


@pytest.mark.asyncio
@private_profile_test
async def test_category_leave_save_does_not_crash_on_saved_message(request):
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    path = _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("e")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)
        screen = host.screen
        assert screen.theme_editor_modified is True
        screen._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause(0.2)
        assert isinstance(host.screen, ThemeLeaveModal)
        await pilot.click("#settings-theme-leave-save")
        await host.workers.wait_for_complete()
        await pilot.pause(0.3)
        assert screen.active_category == SettingsCategoryId.APPEARANCE.value
        assert "#123456" in path.read_text(encoding="utf-8")
    # run_test re-raises any handler exception on exit; reaching here means
    # the Saved message on the torn-down pane was swallowed.


@pytest.mark.asyncio
@private_profile_test
async def test_save_active_theme_reapplies_and_returns(request):
    from textual.color import Color

    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        host.theme = "mine"
        await _highlight(host, pilot, "mine")
        await pilot.press("e")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot, "#AB1234")
        await pilot.click("#settings-theme-save")
        await pilot.pause(0.3)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-picker"
        assert host.screen.query_one("#settings-theme-picker").highlighted_id == "mine"
        assert host.theme == "mine"
        active = host.available_themes[host.theme]
        assert Color.parse(active.primary).hex.upper() == "#AB1234"
        # What the app actually paints: the stylesheet variables are only
        # refreshed by a re-apply (registration alone leaves them stale).
        # (Compared with Textual's own generation: it rounds #AB1234 to #AA1234.)
        painted = Color.parse(host.stylesheet._variables["primary"])
        expected = Color.parse(active.to_color_system().generate()["primary"])
        assert painted == expected
        assert painted != Color.parse("#0099FF")  # not the pre-save palette


@pytest.mark.asyncio
@private_profile_test
async def test_save_as_keeps_original(request):
    from textual.widgets import Input

    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    host = _host()
    path = _saved_theme(host)
    original = path.read_bytes()
    async with host.run_test(size=(190, 55)) as pilot:
        before = host.theme
        await _highlight(host, pilot, "mine")
        await pilot.press("e")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)
        await pilot.click("#settings-theme-save-as")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        name_input = host.screen.query_one("#settings-rag-profile-name-input", Input)
        assert name_input.value == "mine_copy"
        name_input.value = "mine2"
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.3)
        assert (path.parent / "mine2.toml").exists()
        assert "#123456" in (path.parent / "mine2.toml").read_text(encoding="utf-8")
        assert path.read_bytes() == original
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-picker"
        assert host.screen.query_one("#settings-theme-picker").highlighted_id == "mine2"
        assert host.theme == before  # saving a non-active theme applies nothing


@pytest.mark.asyncio
@private_profile_test
async def test_editor_has_no_tree_or_library_buttons(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        editor = host.screen.query_one("#settings-theme-editor")
        for selector in (
            "#settings-theme-tree",
            "#settings-theme-new",
            "#settings-theme-clone",
            "#settings-theme-delete",
            "#settings-theme-export",
        ):
            assert not editor.query(selector), selector
        for selector in ("#settings-theme-apply", "#settings-theme-save", "#settings-theme-save-as"):
            assert editor.query_one(selector)
        assert str(editor.query_one("#settings-theme-apply").label) == "Try"


@pytest.mark.asyncio
@private_profile_test
async def test_editor_header_names_the_source(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "apricot")
        await pilot.press("c")
        await pilot.pause(0.2)
        header = host.screen.query_one("#settings-theme-editor-header")
        assert str(header.render()) == "Editing apricot_copy · copy of Apricot"


@pytest.mark.asyncio
@private_profile_test
async def test_clone_then_back_without_edits_does_not_prompt(request):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "apricot")
        await pilot.press("c")
        await pilot.pause(0.2)
        assert host.screen.query_one("#settings-theme-editor").is_modified is False
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        assert not isinstance(host.screen, ThemeLeaveModal)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        assert pane.current == "settings-theme-picker"


@pytest.mark.asyncio
@private_profile_test
async def test_save_buttons_disabled_while_theme_files_are_paused(request, monkeypatch):
    """R20 / spec §9: during a backup/recovery pause Save and Save as are
    disabled, with the reason as their tooltip."""
    from textual.widgets import Button

    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Widgets.settings_theme_editor import (
        THEMES_UNAVAILABLE_LABEL,
        SettingsThemeEditor,
    )

    def paused(self):
        raise RecoveryRequired("x")

    monkeypatch.setattr(SettingsThemeEditor, "user_theme_listing", paused)
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "apricot")
        await pilot.press("c")
        await pilot.pause(0.2)
        for button_id in ("#settings-theme-save", "#settings-theme-save-as"):
            button = host.screen.query_one(button_id, Button)
            assert button.disabled, button_id
            assert button.tooltip == THEMES_UNAVAILABLE_LABEL, button_id


# Final-review fixes (TASK-32948).
def _saved_theme_file(host, stem, name, primary="#AB0001"):
    """A saved theme whose ``[theme].name`` differs from its file stem (R12)."""
    from tldw_chatbook import config

    themes = config._get_effective_config_path().parent / "themes"
    themes.mkdir(exist_ok=True)
    path = themes / f"{stem}.toml"
    path.write_text(
        f'[theme]\nname = "{name}"\ndark = true\n[colors]\nprimary = "{primary}"\n',
        encoding="utf-8",
    )
    host.register_theme(_loaded(path))
    return path


def _stateful_launch_default(monkeypatch, launch):
    """Fake config writes that the launch-default reads then see."""
    from types import SimpleNamespace

    from tldw_chatbook.css.Themes import theme_catalog as tc

    state = {"launch": launch}
    writes = []

    def fake_apply(mutation):
        writes.append(mutation)
        state["launch"] = mutation["general"]["default_theme"]
        return SimpleNamespace(file_replaced=True, caches_reloaded=True)

    monkeypatch.setattr(tc, "_apply_config_mutation", fake_apply)
    monkeypatch.setattr(tc, "current_launch_default", lambda: state["launch"])
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.settings_theme_picker.current_launch_default",
        lambda: state["launch"],
    )
    return writes


async def _rename_highlighted(host, pilot, new):
    from textual.widgets import Input

    await pilot.press("r")
    await pilot.pause(0.2)
    host.screen.query_one("#settings-rag-profile-name-input", Input).value = new
    await pilot.click("#settings-rag-profile-name-confirm")
    await pilot.pause(0.3)


@pytest.mark.asyncio
@private_profile_test
async def test_edit_and_save_a_theme_whose_name_differs_from_its_file(request):
    """R12: Edit of a.toml (name "b") loads b; Save rewrites a.toml."""
    from textual.widgets import Input

    host = _host()
    path = _saved_theme_file(host, "a", "b")
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "b")
        await pilot.press("e")
        await pilot.pause(0.2)
        screen = host.screen
        assert screen.query_one("#settings-theme-name", Input).value == "b"
        assert screen.query_one("#settings-theme-color-primary", Input).value == "#AB0001"
        header = screen.query_one("#settings-theme-editor-header")
        assert str(header.render()) == "Editing b · saved theme"
        await _edit_primary(host, pilot)
        await pilot.click("#settings-theme-save")
        await pilot.pause(0.3)
        assert "#123456" in path.read_text(encoding="utf-8")
        assert not (path.parent / "b.toml").exists()


@pytest.mark.asyncio
@private_profile_test
async def test_clone_of_a_theme_whose_name_differs_from_its_file(request):
    from textual.widgets import Input

    host = _host()
    _saved_theme_file(host, "a", "b")
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "b")
        await pilot.press("c")
        await pilot.pause(0.2)
        screen = host.screen
        assert screen.query_one("#settings-theme-name", Input).value == "b_copy"
        assert screen.query_one("#settings-theme-color-primary", Input).value == "#AB0001"


@pytest.mark.asyncio
@private_profile_test
async def test_rename_of_non_active_launch_default_keeps_running_theme(request, monkeypatch):
    """Spec §7 step 4: renaming the launch default only rewrites config."""
    writes = _stateful_launch_default(monkeypatch, "mine")
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "nord")
        await pilot.press("t")  # Try nord
        await pilot.pause(0.2)
        assert host.theme == "nord"
        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("mine")
        await pilot.pause(0.1)
        await _rename_highlighted(host, pilot, "ours")
        assert host.theme == "nord"
        assert writes == [{"general": {"default_theme": "ours"}}]


@pytest.mark.asyncio
@private_profile_test
async def test_revert_follows_a_renamed_theme(request, monkeypatch):
    from textual.widgets import Button

    writes = _stateful_launch_default(monkeypatch, "mine")
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        host.theme = "mine"
        await _highlight(host, pilot, "nord")
        await pilot.press("enter")  # Use nord
        await pilot.pause(0.2)
        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("mine")
        await pilot.pause(0.1)
        await _rename_highlighted(host, pilot, "mine2")
        revert = host.screen.query_one("#settings-theme-revert", Button)
        assert revert.display
        revert.press()
        await pilot.pause(0.2)
        assert host.theme == "mine2"
        assert writes[-1] == {"general": {"default_theme": "mine2"}}


@pytest.mark.asyncio
@private_profile_test
async def test_delete_drops_a_revert_that_names_the_deleted_theme(request, monkeypatch):
    from textual.widgets import Button

    _stateful_launch_default(monkeypatch, "mine")
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        host.theme = "mine"
        await _highlight(host, pilot, "nord")
        await pilot.press("enter")  # Use nord
        await pilot.pause(0.2)
        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("mine")
        await pilot.pause(0.1)
        await pilot.press("delete")
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")
        await pilot.pause(0.3)
        assert getattr(host, "theme_revert_change", None) is None
        assert not host.screen.query_one("#settings-theme-revert", Button).display


@pytest.mark.asyncio
@private_profile_test
async def test_escape_with_nothing_focused_leaves_the_editor(request):
    """R26: the first Esc releases field focus (task-1560), the second is Back."""
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "apricot")
        await pilot.press("c")
        await pilot.pause(0.2)
        pane = host.screen.query_one("#settings-theme-pane", ContentSwitcher)
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert host.focused is None
        assert pane.current == "settings-theme-editor-view"
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert pane.current == "settings-theme-picker"


@pytest.mark.asyncio
@private_profile_test
async def test_escape_with_unsaved_edits_asks_first(request):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "apricot")
        await pilot.press("c")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)
        await pilot.press("escape", "escape")
        await pilot.pause(0.2)
        assert isinstance(host.screen, ThemeLeaveModal)


@pytest.mark.asyncio
@private_profile_test
async def test_rename_prompt_escapes_markup_in_theme_name(request):
    """R27 (7): a hand-edited [theme].name like ``x[/]`` must not raise
    MarkupError in the Rename prompt's title."""
    from textual.widgets import Static

    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    host = _host()
    _saved_theme_file(host, "odd", "x[/]")
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "x[/]")
        await pilot.press("r")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        title = host.screen.query_one(".destination-section", Static)
        assert "Rename theme 'X[/]' (odd.toml)" in str(title.render())  # TASK-33073 label


@pytest.mark.asyncio
@private_profile_test
async def test_delete_of_an_unreadable_file_removes_it(request):
    """PR 3 Task 1: an unreadable file is listed under Yours and deletable."""
    from tldw_chatbook import config

    themes = config._get_effective_config_path().parent / "themes"
    themes.mkdir(exist_ok=True)
    # R40(a): nord.toml shares its stem with the Textual built-in nord.
    path = themes / "nord.toml"
    path.write_text("garbage [[ not toml", encoding="utf-8")
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "unreadable:nord")
        picker = host.screen.query_one("#settings-theme-picker")
        entry = next(e for e in picker.entries if e.id == "unreadable:nord")
        assert entry.origin == "yours" and entry.error == "not valid TOML (line 1, column 9)"
        assert entry.display_name == "Nord (unreadable)"
        # R40(b): the pane lists through ONE scan per refresh.
        editor = host.screen.query_one("#settings-theme-editor")
        scans = []
        real_scan = editor._scan_theme_files
        editor._scan_theme_files = lambda: scans.append(1) or real_scan()
        picker.refresh_catalog()
        await host.workers.wait_for_complete()  # TASK-32957: the scan is a worker
        assert len(scans) == 1
        await pilot.press("delete")
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # "Delete theme"
        await pilot.pause(0.3)
        assert not path.exists()
        assert "unreadable:nord" not in _picker_ids(host)
        assert "nord" in _picker_ids(host)


@pytest.mark.asyncio
@private_profile_test
async def test_import_from_picker_prompts_imports_and_highlights(request, tmp_path_factory):
    """TASK-32948 PR 3 Task 2: `i` -> path prompt -> file lands in the
    profile's themes dir, registered and highlighted."""
    from textual.widgets import Input

    from tldw_chatbook import config
    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    source = tmp_path_factory.mktemp("import-src") / "drop.toml"
    source.write_text(
        '[theme]\nname = "dropped"\ndark = true\n[colors]\nprimary = "#22AA88"\n',
        encoding="utf-8",
    )
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        picker = host.screen.query_one("#settings-theme-picker")
        highlights: list[str | None] = []
        real_refresh = picker.refresh_catalog

        def spy(highlight=None):
            highlights.append(highlight)
            real_refresh(highlight=highlight)

        picker.refresh_catalog = spy
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("i")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        # R40(f): the prompt says what it wants.
        assert host.screen._modal_title == "Import theme — full path to a .toml file"
        host.screen.query_one("#settings-rag-profile-name-input", Input).value = f"'{source}'"
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.3)
        await host.workers.wait_for_complete()  # TASK-32957: the rescan is a worker
        await pilot.pause()
        themes = config._get_effective_config_path().parent / "themes"
        assert (themes / "dropped.toml").exists()
        assert "dropped" in host.available_themes
        picker = host.screen.query_one("#settings-theme-picker")
        assert picker.highlighted_id == "dropped"
        assert "dropped" in _picker_ids(host)
        # R37: one refresh (ThemesChanged(highlight=)), not a second from the screen.
        assert highlights.count("dropped") == 1


# TASK-32948 PR 3 Task 3: launch-default-missing notice, and Export's Copy path.
@pytest.mark.asyncio
@private_profile_test
async def test_launch_default_missing_notice_pins_picker_and_appearance(request, monkeypatch):
    """Spec §9: a launch default that no theme is registered under shows in
    both the picker (above the list) and Appearance's read-only summary;
    a Use of a real theme clears the picker's notice."""
    writes = _stateful_launch_default(monkeypatch, "deleted_one")
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Appearance")
        summary = str(host.screen.query_one("#settings-appearance-theme-summary").render())
        assert "launch default missing: deleted_one" in summary

        await _category(host, pilot, "Theme")
        notice = host.screen.query_one("#settings-theme-launch-missing")
        assert notice.display
        assert "Launch default missing: deleted_one" in str(notice.render())

        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("nord")
        lst.focus()
        await pilot.pause(0.1)
        await pilot.press("enter")  # Use nord
        await pilot.pause(0.2)
        assert writes[-1] == {"general": {"default_theme": "nord"}}
        assert not host.screen.query_one("#settings-theme-launch-missing").display


@pytest.mark.asyncio
@private_profile_test
async def test_export_shows_full_path_and_copy_path_copies_it(request, monkeypatch, tmp_path_factory):
    """Spec §7: after Export, the picker card shows the full export path
    (the §7 exception to R16's truncated paths) with a Copy path button;
    a fresh highlight clears the row."""
    from pathlib import Path

    downloads_home = tmp_path_factory.mktemp("export-home")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: downloads_home))
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        assert not host.screen.query_one("#settings-theme-export-result").display
        await pilot.click("#settings-theme-picker-export")
        await pilot.pause(0.2)
        # TASK-33076: the destination prompt, prefilled with Downloads.
        from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

        assert isinstance(host.screen, RagProfileNameModal)
        assert "'Mine' (mine.toml)" in host.screen._modal_title
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.3)
        export_path = downloads_home / "Downloads" / "mine_theme.toml"
        assert export_path.exists()
        result = host.screen.query_one("#settings-theme-export-path")
        assert str(export_path) in str(result.render())
        assert host.screen.query_one("#settings-theme-export-result").display

        copied = []
        monkeypatch.setattr(host, "copy_to_clipboard", lambda text: copied.append(text))
        await pilot.click("#settings-theme-copy-path")
        await pilot.pause(0.1)
        assert copied == [str(export_path)]

        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("nord")
        await pilot.pause(0.1)
        assert not host.screen.query_one("#settings-theme-export-result").display


# TASK-32948 PR 3 Task 4 (R28): a theme name is untrusted file text.
def _record_toasts(host):
    """Each notify message as a Toast renders it (markup parsed), so a name
    that is broken markup raises here just as it would on screen."""
    from textual.content import Content

    shown = []
    original = host.notify

    def notify(message, *args, **kwargs):
        shown.append(Content.from_markup(message).plain)
        return original(message, *args, **kwargs)

    host.notify = notify
    return shown


@pytest.mark.asyncio
@private_profile_test
async def test_theme_names_with_markup_render_literally_everywhere(request, monkeypatch):
    """R28: ``x[/]`` from a hand-edited file shows literally in the Use/Try
    toasts, the Revert chip, the Rename title and toast, and the Delete
    dialog and toast; nothing raises."""
    from textual.widgets import Button, Label

    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    _stateful_launch_default(monkeypatch, "textual-dark")
    host = _host()
    _saved_theme_file(host, "odd", "x[/]")
    _saved_theme_file(host, "odd2", "z[/]")
    toasts = _record_toasts(host)
    async with host.run_test(size=(190, 55)) as pilot:
        host.theme = "x[/]"
        await _highlight(host, pilot, "nord")
        await pilot.press("enter")  # Use nord
        await pilot.pause(0.2)
        assert "Nord is now your theme (was: X[/])" in toasts
        revert = host.screen.query_one("#settings-theme-revert", Button)
        assert revert.label.plain.startswith("Revert to X[/]")
        revert.press()
        await pilot.pause(0.2)
        assert host.theme == "x[/]"

        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("x[/]")
        await pilot.pause(0.1)
        await pilot.press("t")
        await pilot.pause(0.2)
        assert "Trying X[/] for this session" in toasts
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert "X[/] is now your theme (was: X[/])" in toasts

        await _rename_highlighted(host, pilot, "y")
        assert "Renamed 'x[/]' to 'y'" in toasts
        assert host.screen.query_one("#settings-theme-picker").highlighted_id == "y"

        lst = host.screen.query_one("#settings-theme-list")
        lst.highlighted = lst.get_option_index("z[/]")
        await pilot.pause(0.1)
        await pilot.press("delete")
        await pilot.pause(0.2)
        assert isinstance(host.screen, ConfirmationDialog)
        # The dialog renders with markup off: no escape backslash shows.
        message = str(host.screen.query_one(".dialog-message", Label).render())
        assert message.startswith("Delete the saved theme 'Z[/]' (odd2.toml)?")  # TASK-33073
        await pilot.click("#confirm-button")
        await pilot.pause(0.3)
        assert "Deleted theme 'z[/]'" in toasts


@pytest.mark.asyncio
@private_profile_test
async def test_reset_reloads_a_theme_whose_name_differs_from_its_file(request):
    """R28: Reset resolves the file by [theme].name, like every file op (R12)."""
    from textual.widgets import Input

    host = _host()
    _saved_theme_file(host, "a", "b")
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "b")
        await pilot.press("e")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)
        await pilot.click("#settings-theme-reset")
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # "Discard changes"
        await pilot.pause(0.2)
        assert host.screen.query_one("#settings-theme-color-primary", Input).value == "#AB0001"
        assert host.screen.query_one("#settings-theme-editor").is_modified is False


@pytest.mark.asyncio
@private_profile_test
async def test_rename_confirmed_after_the_pane_is_gone_does_not_crash(request):
    """R38: the Rename prompt's callback may run after the theme pane was
    torn down (a category switch); it must not raise QueryError."""
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    path = _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        screen = host.screen
        screen._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause(0.3)
        assert len(screen.query("#settings-theme-pane")) == 0
        screen._handle_theme_rename_result("mine", "ours")
        await pilot.pause(0.1)
        assert path.exists()


# -- TASK-32949: leaving the Settings screen with unsaved theme edits ---------


async def _dirty_theme_editor(host, pilot, name="leave_test"):
    from textual.widgets import Input

    await _category(host, pilot, "Theme")
    settings = host.screen
    settings.query_one("#settings-theme-list").focus()
    await pilot.press("c")
    await pilot.pause(0.2)
    editor = settings.query_one("#settings-theme-editor")
    editor.query_one("#settings-theme-name", Input).value = name  # a real edit
    await pilot.pause(0.2)
    assert editor.is_modified
    return settings, editor


async def _leave(host, pilot, settings, button_id):
    """Run the app's navigation hook and answer its prompt with ``button_id``."""
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    decision = settings.run_worker(settings.confirm_navigation(), exit_on_error=False)
    await pilot.pause(0.2)
    assert isinstance(host.screen, ThemeLeaveModal)
    await pilot.click(f"#{button_id}")
    await pilot.pause(0.2)
    await decision.wait()
    return decision.result


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_settings_without_theme_edits_does_not_ask(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        assert await host.screen.confirm_navigation() is True
        await _category(host, pilot, "Appearance")
        assert await host.screen.confirm_navigation() is True


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_settings_stay_keeps_the_theme_edit(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        assert await _leave(host, pilot, settings, "settings-theme-leave-stay") is False
        assert host.screen is settings
        assert settings.query_one("#settings-theme-pane").current == "settings-theme-editor-view"
        assert editor.is_modified and editor.current_theme_name == "leave_test"


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_settings_discard_leaves_without_saving(request):
    from tldw_chatbook.config import get_user_themes_dir

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, _editor = await _dirty_theme_editor(host, pilot)
        assert await _leave(host, pilot, settings, "settings-theme-leave-discard") is True
        assert not (get_user_themes_dir() / "leave_test.toml").exists()


@pytest.mark.asyncio
@private_profile_test
async def test_a_leave_prompt_closed_without_an_answer_stays(request):
    """TASK-33622.10 review: only an explicit Discard discards (fail closed).

    A ``ThemeLeaveModal`` dismissed with no answer -- a generic pop, or a
    third party's bare ``dismiss()`` -- used to fall through to Discard, and
    on the quit path that silently dropped the theme edits.
    """
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        decision = settings.run_worker(settings.confirm_navigation(), exit_on_error=False)
        await pilot.pause(0.2)
        assert isinstance(host.screen, ThemeLeaveModal)
        host.screen.dismiss(None)
        await pilot.pause(0.2)
        await decision.wait()
        assert decision.result is False
        assert host.screen is settings
        assert editor.is_modified and editor.current_theme_name == "leave_test"


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_settings_save_writes_then_leaves(request):
    from tldw_chatbook.config import get_user_themes_dir

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        assert await _leave(host, pilot, settings, "settings-theme-leave-save") is True
        assert (get_user_themes_dir() / "leave_test.toml").exists()
        assert not editor.is_modified


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_settings_refused_or_pending_save_stays(request):
    from tldw_chatbook.config import get_user_themes_dir
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        # Refused: the reserved prefix.
        settings, editor = await _dirty_theme_editor(host, pilot, name="custom_x")
        assert await _leave(host, pilot, settings, "settings-theme-leave-save") is False
        assert host.screen is settings and editor.is_modified
        # Pending: saving over another theme's file asks first.
        (get_user_themes_dir() / "taken.toml").write_text(
            '[theme]\nname = "taken"\n[colors]\nprimary = "#112233"\n', encoding="utf-8"
        )
        from textual.widgets import Input

        editor.query_one("#settings-theme-name", Input).value = "taken"
        await pilot.pause(0.2)
        assert await _leave(host, pilot, settings, "settings-theme-leave-save") is False
        assert isinstance(host.screen, ConfirmationDialog)


@pytest.mark.asyncio
@private_profile_test
async def test_appearance_summary_strips_control_characters(request, monkeypatch):
    """Qodo 4109320405: the launch default comes from a hand-editable config."""
    from tldw_chatbook.css.Themes import theme_catalog

    monkeypatch.setattr(theme_catalog, "current_launch_default", lambda: "gone\x1b]52;c;eA==\x07")
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Appearance")
        text = str(host.screen.query_one("#settings-appearance-theme-summary").render())
        assert "launch default missing: gone?]52;c;eA==?" in text
        assert text.isprintable(), repr(text)


@pytest.mark.asyncio
@private_profile_test
async def test_edit_of_a_vanished_file_stays_on_the_picker(request):
    """Qodo 4104047302: a failed load never opens the editor on the previous
    palette under the previous name."""
    from tldw_chatbook.config import get_user_themes_dir

    themes = get_user_themes_dir()
    themes.mkdir(parents=True, exist_ok=True)
    path = themes / "mine.toml"
    path.write_text('[theme]\nname = "mine"\n[colors]\nprimary = "#112233"\n', encoding="utf-8")
    from tldw_chatbook.css.Themes.themes import load_user_themes

    host = _host()
    for theme in load_user_themes(themes):  # what startup registers
        host.register_theme(theme)
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        picker = host.screen.query_one("#settings-theme-picker")
        picker.refresh_catalog(highlight="mine")
        await host.workers.wait_for_complete()  # TASK-32957: lands with the scan
        await pilot.pause()
        assert picker.highlighted_id == "mine"
        path.unlink()
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("e")
        await pilot.pause(0.2)
        assert host.screen.query_one("#settings-theme-pane").current == "settings-theme-picker"


# -- Review follow-up: quit, no stacked prompts, a real NavigateToScreen -------


def _leave_modals(host):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    return [s for s in host.screen_stack if isinstance(s, ThemeLeaveModal)]


@pytest.mark.asyncio
@private_profile_test
async def test_leave_prompts_never_stack(request):
    """Review follow-up 2: while one theme leave prompt is open, neither a
    screen navigation nor a category switch opens a second one."""
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        # Category prompt open -> a navigation vetoes at once, no second modal.
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause(0.3)
        assert len(_leave_modals(host)) == 1
        assert await settings.confirm_navigation() is False
        await pilot.pause(0.2)
        assert len(_leave_modals(host)) == 1
        await pilot.click("#settings-theme-leave-stay")
        await pilot.pause(0.3)
        assert _leave_modals(host) == [] and settings.active_category == SettingsCategoryId.THEME.value

        # Navigation prompt open -> a category switch does nothing.
        nav = settings.run_worker(settings.confirm_navigation(), exit_on_error=False)
        await pilot.pause(0.3)
        assert len(_leave_modals(host)) == 1
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause(0.3)
        assert len(_leave_modals(host)) == 1
        await pilot.click("#settings-theme-leave-stay")
        await pilot.pause(0.3)
        await nav.wait()
        assert nav.result is False
        assert _leave_modals(host) == []
        assert settings.active_category == SettingsCategoryId.THEME.value and editor.is_modified


def _real_app_on(host, settings, monkeypatch):
    """The harness's real TldwCli, looking at the live Settings screen.

    The TldwCli is not itself running, so its ``screen`` is pointed at the
    harness's Settings screen and the final ``switch_screen`` is recorded --
    the same seams test_screen_navigation's real-handler tests patch.
    """
    tldw = host.app_instance
    tldw._initial_screen_pushed = True
    monkeypatch.setattr(type(tldw), "screen", property(lambda self: settings))
    switched = []

    async def fake_switch_screen(screen):
        switched.append(screen)

    class _Target:
        screen_name = "chat"

        def __init__(self, app_instance):
            self.app_instance = app_instance

    monkeypatch.setattr(tldw, "_resolve_screen_navigation_target", lambda target: ("chat", "chat", _Target))
    monkeypatch.setattr(tldw, "switch_screen", fake_switch_screen)
    return tldw, switched


@pytest.mark.asyncio
@private_profile_test
async def test_quit_with_theme_edits_prompts_and_stay_keeps_the_app(request, monkeypatch):
    """Review follow-up 1: ``action_quit``'s worker (``_confirm_and_quit``)
    asks the screen's ``confirm_quit``; Settings now answers with the theme
    leave prompt, and Stay stops the quit before any cleanup."""
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False  # stop the real quit flow right after the screen's answer

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        tldw._quit_in_progress = True
        quit_flow = host.run_worker(tldw._confirm_and_quit(), exit_on_error=False)
        await pilot.pause(0.3)
        assert isinstance(host.screen, ThemeLeaveModal)
        await pilot.click("#settings-theme-leave-stay")
        await pilot.pause(0.2)
        await quit_flow.wait()
        assert past_screen_check == [] and tldw._quit_in_progress is False
        assert host.is_running and host.screen is settings and editor.is_modified


@pytest.mark.asyncio
@private_profile_test
async def test_quit_without_theme_edits_does_not_prompt(request, monkeypatch):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        tldw._quit_in_progress = True
        await tldw._confirm_and_quit()
        assert past_screen_check == [True]  # the screen let the quit through
        assert _leave_modals(host) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("button", "quits"), [("#cancel-button", False), ("#confirm-button", True)]
)
@private_profile_test
async def test_quit_with_a_staged_settings_change_asks_first(
    request, monkeypatch, button, quits
):
    """Capture finding 22 (TASK-33007): Ctrl+Q with "1 unsaved" in Providers &
    Models quit at once and the staged change was lost. Quitting now asks;
    Keep editing stops the quit before any cleanup, Discard and quit goes on."""
    from tldw_chatbook.state.settings_config_models import (
        SettingsCategoryId,
        SettingsDraft,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Overview")
        settings = host.screen
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("provider", "openai", "anthropic")
        settings._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        tldw._quit_in_progress = True
        quit_flow = host.run_worker(tldw._confirm_and_quit(), exit_on_error=False)
        await pilot.pause(0.3)
        prompt = host.screen
        assert isinstance(prompt, ConfirmationDialog)
        assert "Providers & Models" in prompt.message
        await pilot.click(button)
        await pilot.pause(0.2)
        await quit_flow.wait()
        assert past_screen_check == ([True] if quits else [])
        assert tldw._quit_in_progress is False
        assert host.screen is settings and draft.is_dirty


@pytest.mark.asyncio
@private_profile_test
async def test_quit_asks_once_about_staged_changes_and_the_theme(request, monkeypatch):
    """Capture fix 2, finding 4: the theme prompt asked first, and its Discard
    undid the Try preview before the staged-change prompt asked; Keep editing
    there then cancelled the quit with the preview already gone. TASK-43118:
    one prompt now names both. Keep editing changes nothing, the Try included;
    Discard and quit undoes the Try once and goes on."""
    from tldw_chatbook.state.settings_config_models import (
        SettingsCategoryId,
        SettingsDraft,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("provider", "openai", "anthropic")
        settings._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft
        undone = []
        monkeypatch.setattr(editor, "discard_try", lambda: undone.append(True))
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        for button in ("#cancel-button", "#confirm-button"):
            tldw._quit_in_progress = True
            quit_flow = host.run_worker(tldw._confirm_and_quit(), exit_on_error=False)
            await pilot.pause(0.3)
            prompt = host.screen
            assert isinstance(prompt, ConfirmationDialog), prompt
            assert "Providers & Models" in prompt.message, prompt.message
            assert "Theme (theme edits not saved)" in prompt.message, prompt.message
            await pilot.click(button)
            await pilot.pause(0.2)
            await quit_flow.wait()
            assert _leave_modals(host) == []  # the one prompt, never a second
            if button == "#cancel-button":
                assert past_screen_check == [] and undone == []
                assert editor.is_modified and draft.is_dirty
                assert host.screen is settings
        assert past_screen_check == [True] and undone == [True]


@pytest.mark.asyncio
@private_profile_test
async def test_quit_with_staged_changes_never_stacks_on_the_theme_prompt(
    request, monkeypatch
):
    """Capture fix 2 round 2, finding 1: with the theme leave prompt open,
    Ctrl+Q pushed the staged-change prompt on top of it, and its Discard and
    quit then hit the theme prompt's one-at-a-time guard and cancelled the
    quit silently. One prompt at a time: the quit stays put, nothing stacks."""
    from tldw_chatbook.state.settings_config_models import (
        SettingsCategoryId,
        SettingsDraft,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        draft = SettingsDraft(category=SettingsCategoryId.PROVIDERS_MODELS)
        draft.set_value("provider", "openai", "anthropic")
        settings._settings_drafts[SettingsCategoryId.PROVIDERS_MODELS] = draft
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await pilot.pause(0.3)
        assert len(_leave_modals(host)) == 1
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        tldw._quit_in_progress = True
        quit_flow = host.run_worker(tldw._confirm_and_quit(), exit_on_error=False)
        await pilot.pause(0.3)
        assert not any(isinstance(s, ConfirmationDialog) for s in host.screen_stack)
        await quit_flow.wait()
        assert past_screen_check == [] and len(_leave_modals(host)) == 1
        await pilot.click("#settings-theme-leave-stay")
        await pilot.pause(0.3)
        assert _leave_modals(host) == [] and editor.is_modified and draft.is_dirty


@pytest.mark.asyncio
@private_profile_test
async def test_real_navigate_to_screen_prompts_and_stay_keeps_settings(request, monkeypatch):
    """Review follow-up 7: a real ``NavigateToScreen`` through the real
    ``TldwCli.handle_screen_navigation`` asks, and Stay vetoes the switch."""
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, editor = await _dirty_theme_editor(host, pilot)
        tldw, switched = _real_app_on(host, settings, monkeypatch)
        nav = host.run_worker(tldw.handle_screen_navigation(NavigateToScreen("console")), exit_on_error=False)
        await pilot.pause(0.3)
        assert isinstance(host.screen, ThemeLeaveModal)
        await pilot.click("#settings-theme-leave-stay")
        await pilot.pause(0.2)
        await nav.wait()
        assert switched == []
        assert host.screen is settings and editor.is_modified


# -- TASK-33060: Discard undoes the editor's Try on every leave path ---------


async def _try_edited_clone(host, pilot):
    """Clone, edit Primary, press the editor's Try; return (settings, original)."""
    await _category(host, pilot, "Theme")
    settings = host.screen
    original = host.theme
    settings.query_one("#settings-theme-list").focus()
    await pilot.press("c")
    await pilot.pause(0.2)
    await _edit_primary(host, pilot, "#FF0000")
    await pilot.click("#settings-theme-apply")  # Try
    await pilot.pause(0.2)
    assert host.theme.startswith("custom_") and host.theme != original
    return settings, original


def _active_ids(settings):
    return [e.id for e in settings.query_one("#settings-theme-picker").entries if e.is_active]


async def _discard_prompt(host, pilot):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    await pilot.pause(0.2)
    assert isinstance(host.screen, ThemeLeaveModal)
    await pilot.click("#settings-theme-leave-discard")
    await host.workers.wait_for_complete()
    await pilot.pause(0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["back", "escape"])
@private_profile_test
async def test_try_then_discard_on_back_restores_the_pre_editor_theme(request, how):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, original = await _try_edited_clone(host, pilot)
        if how == "back":
            await pilot.click("#settings-theme-back")
        else:
            settings.set_focus(None)
            await pilot.press("escape")
        await _discard_prompt(host, pilot)
        assert host.theme == original
        assert settings.query_one("#settings-theme-pane").current == "settings-theme-picker"
        assert _active_ids(settings) == [original]


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_discard_on_category_switch_restores_the_pre_editor_theme(request):
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, original = await _try_edited_clone(host, pilot)
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        await _discard_prompt(host, pilot)
        assert settings.active_category == SettingsCategoryId.APPEARANCE.value
        assert host.theme == original
        await _category(host, pilot, "Theme")
        assert _active_ids(settings) == [original]


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_discard_on_navigation_restores_the_pre_editor_theme(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, original = await _try_edited_clone(host, pilot)
        assert await _leave(host, pilot, settings, "settings-theme-leave-discard") is True
        assert host.theme == original


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_discard_on_quit_restores_the_pre_editor_theme(request, monkeypatch):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, original = await _try_edited_clone(host, pilot)
        tldw, _switched = _real_app_on(host, settings, monkeypatch)
        past_screen_check = []

        async def next_quit_step():
            past_screen_check.append(True)
            return False  # stop the real quit flow right after the screen's answer

        monkeypatch.setattr(tldw, "_confirm_console_runtime_quit", next_quit_step)
        tldw._quit_in_progress = True
        quit_flow = host.run_worker(tldw._confirm_and_quit(), exit_on_error=False)
        await _discard_prompt(host, pilot)
        await quit_flow.wait()
        assert past_screen_check == [True]
        assert host.theme == original


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_save_keeps_the_saved_theme(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, _original = await _try_edited_clone(host, pilot)
        editor = settings.query_one("#settings-theme-editor")
        name = editor.current_theme_name
        await pilot.click("#settings-theme-save")
        await pilot.pause(0.3)
        assert host.theme == name
        assert _active_ids(settings) == [name]
        # A later clean Back has nothing to undo.
        assert settings.query_one("#settings-theme-pane").current == "settings-theme-picker"


# -- Fix round (review I-1): a Try never outlives the editor session ---------
# Try is not an edit, so the prompt-free exits (nothing unsaved) used to
# leave the tried custom_* palette running with no picker row active.


def _no_leave_prompt(host):
    from tldw_chatbook.Widgets.settings_theme_editor import ThemeLeaveModal

    return not isinstance(host.screen, ThemeLeaveModal)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["c", "n"])
@private_profile_test
async def test_try_then_clean_back_restores_the_pre_editor_theme(request, key):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        original = host.theme
        settings.query_one("#settings-theme-list").focus()
        await pilot.press(key)  # Clone / New, no edit
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-apply")  # Try
        await pilot.pause(0.2)
        assert host.theme.startswith("custom_")
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        assert _no_leave_prompt(host)
        assert settings.query_one("#settings-theme-pane").current == "settings-theme-picker"
        assert host.theme == original
        assert _active_ids(settings) == [original]


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_reset_then_back_restores_the_pre_editor_theme(request):
    host = _host()
    _saved_theme(host)
    async with host.run_test(size=(190, 55)) as pilot:
        original = host.theme
        await _highlight(host, pilot, "mine")
        await pilot.press("e")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot, "#FF0000")
        await pilot.click("#settings-theme-apply")  # Try
        await pilot.pause(0.2)
        assert host.theme == "custom_mine"
        await pilot.click("#settings-theme-reset")
        await pilot.pause(0.2)
        await pilot.click("#confirm-button")  # "Discard changes"
        await pilot.pause(0.2)
        settings = host.screen
        assert settings.query_one("#settings-theme-editor").is_modified is False
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        assert _no_leave_prompt(host)
        assert host.theme == original
        assert _active_ids(settings) == [original]


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_clean_category_switch_restores_the_pre_editor_theme(request):
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        original = host.theme
        settings.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-apply")
        await pilot.pause(0.2)
        settings._select_category(SettingsCategoryId.APPEARANCE.value)
        # TASK-39171: the switch rebuilds the panes in a worker. Leaving
        # run_test while it still mounts the Appearance Selects prunes them
        # mid-Mount, and Textual's Select then raises NoMatches ('#label',
        # 'SelectOverlay') at teardown.
        assert await _wait_for(
            pilot,
            lambda: (
                settings.active_category == SettingsCategoryId.APPEARANCE.value
                and not settings._category_pane_swap_pending
            ),
        ), "the Appearance category swap (_swap_category_panes) never finished"
        assert _no_leave_prompt(host)
        assert settings.active_category == SettingsCategoryId.APPEARANCE.value
        assert host.theme == original


@pytest.mark.asyncio
@private_profile_test
async def test_try_then_clean_navigation_restores_when_the_editor_goes(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        original = host.theme
        settings.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-apply")
        await pilot.pause(0.2)
        assert await settings.confirm_navigation() is True  # nothing unsaved: no prompt
        # Leaving Settings removes the (non-reusable) screen, editor and all.
        await settings.query_one("#settings-theme-pane").remove()
        await pilot.pause(0.1)
        assert host.theme == original


@pytest.mark.asyncio
@private_profile_test
async def test_revert_after_try_back_and_picker_try_targets_the_listed_theme(request):
    from textual.widgets import Button

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        original = host.theme
        settings.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-apply")
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        await _highlight(host, pilot, "nord")
        await pilot.press("t")
        await pilot.pause(0.2)
        revert = settings.query_one("#settings-theme-revert", Button)
        assert "Custom" not in revert.label.plain
        revert.press()
        await pilot.pause(0.2)
        assert host.theme == original
        assert _active_ids(settings) == [original]


@pytest.mark.asyncio
@private_profile_test
async def test_picker_revert_never_targets_an_unlisted_custom_theme(request):
    """Defence in depth: a custom_* registration is never a picker row, so a
    Try from one records the listed theme behind it (or the launch default)."""
    from textual.widgets import Button

    from tldw_chatbook.css.Themes.themes import create_theme_from_dict

    host = _host()
    _saved_theme(host)
    # Built the way the editor's Apply builds a custom_* theme (TASK-33003.6).
    host.register_theme(create_theme_from_dict("custom_mine", {"primary": "#FF0000", "dark": True}))
    host.register_theme(create_theme_from_dict("custom_ghost", {"primary": "#00FF00", "dark": True}))
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        revert = settings.query_one("#settings-theme-revert", Button)
        for running, expected in (("custom_mine", "mine"), ("custom_ghost", "textual-dark")):
            host.theme_revert_change = None
            host.theme = running
            await _highlight(host, pilot, "nord")
            await pilot.press("t")
            await pilot.pause(0.2)
            assert host.theme_revert_change.previous_active == expected
            assert "Custom" not in revert.label.plain


# -- Fix round (review I-2): Save / Save as after a Try keeps the SAVED theme --


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["save_as", "rename_then_save"])
@private_profile_test
async def test_try_then_save_under_a_new_name_applies_the_saved_theme(request, how):
    from textual.color import Color
    from textual.widgets import Input

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, _original = await _try_edited_clone(host, pilot)
        editor = settings.query_one("#settings-theme-editor")
        if how == "save_as":
            await editor.save_as("brandnew")
        else:
            editor.query_one("#settings-theme-name", Input).value = "brandnew"
            await pilot.pause(0.1)
            await pilot.click("#settings-theme-save")
        await pilot.pause(0.3)
        assert host.theme == "brandnew"
        assert _active_ids(settings) == ["brandnew"]
        assert Color.parse(host.get_theme("brandnew").primary).hex == "#FF0000"


# -- Fix round (review M-1): Discard keeps a theme chosen between two Tries ---


@pytest.mark.asyncio
@private_profile_test
async def test_discard_keeps_a_theme_chosen_elsewhere_between_tries(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, _original = await _try_edited_clone(host, pilot)
        host.theme = "nord"  # e.g. the command palette, mid-edit
        await pilot.pause(0.1)
        await _edit_primary(host, pilot, "#00FF00")
        await pilot.click("#settings-theme-apply")  # Try again
        await pilot.pause(0.2)
        await pilot.click("#settings-theme-back")
        await _discard_prompt(host, pilot)
        assert host.theme == "nord"


# -- Fix round (review M-3): the Discard failure toast strips control chars ---


@pytest.mark.asyncio
@private_profile_test
async def test_discard_failure_toast_prints_the_theme_name_safely(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        settings, _original = await _try_edited_clone(host, pilot)
        toasts = _record_toasts(host)
        from loguru import logger as _logger

        logged: list[str] = []
        sink = _logger.add(lambda m: logged.append(str(m)), level="WARNING")
        editor = settings.query_one("#settings-theme-editor")
        editor._try_undo = ("gone\x1b]52;c;x\x07", host.theme)  # unregistered
        try:
            editor.discard_try()
        finally:
            _logger.remove(sink)
        await pilot.pause(0.1)
        assert any("Could not restore" in t for t in toasts)
        assert not any("\x1b" in t or "\x07" in t for t in toasts)
        # Qodo 4116640363: the log line is printable too.
        restore_logs = [m for m in logged if "Could not restore the theme" in m]
        assert restore_logs
        assert not any("\x1b" in m or "\x07" in m for m in restore_logs)


# -- TASK-33063: the Scope Inspector agrees with the editor's unsaved state --


def _theme_dirty_surfaces(settings):
    from textual.widgets import Button, Static

    header = str(settings.query_one("#settings-selected-category-draft-status", Static).render())
    row = str(settings.query_one("#settings-theme-unsaved-note", Static).render())
    rail = str(settings.query_one("#settings-category-theme", Button).label)
    return header, row, rail


@pytest.mark.asyncio
@pytest.mark.parametrize("resolve", ["settings-theme-leave-discard", "settings-theme-leave-save"])
@private_profile_test
async def test_inspector_agrees_with_theme_editor_unsaved_state(request, resolve):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        settings.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.2)
        await _edit_primary(host, pilot)
        await pilot.pause(0.2)
        assert _theme_dirty_surfaces(settings) == (
            "Unsaved changes", "Unsaved theme changes: Yes", "> Theme *",
        )
        await pilot.click("#settings-theme-back")
        await pilot.pause(0.2)
        await pilot.click(f"#{resolve}")
        await host.workers.wait_for_complete()
        await pilot.pause(0.3)
        assert _theme_dirty_surfaces(settings) == (
            "No unsaved changes", "Unsaved theme changes: No", "> Theme",
        )


# -- TASK-33062: the picker's keys are discoverable; no stale "Apply" copy ---


_THEME_KEYS = ("Enter", "t", "c", "n", "i", "e", "r", "Del")


@pytest.mark.asyncio
@private_profile_test
async def test_footer_lists_the_picker_keys_while_the_list_has_focus(request):
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        settings = host.screen
        settings.query_one("#settings-theme-list").focus()
        await pilot.pause(0.1)
        keys = [key for key, _ in settings._footer_shortcut_entries()]
        assert all(key in keys for key in _THEME_KEYS)
        settings.query_one("#settings-theme-filter").focus()  # c/t/... type here
        await pilot.pause(0.1)
        keys = [key for key, _ in settings._footer_shortcut_entries()]
        assert not any(key in keys for key in _THEME_KEYS)


@pytest.mark.asyncio
@private_profile_test
async def test_f1_help_lists_the_picker_keys_and_no_apply_button(request):
    from tldw_chatbook.UI.Screens.settings_screen import SettingsCategoryId

    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        state = host.screen._workbench_help_state(SettingsCategoryId.THEME)
        assert [key for key, _ in state.shortcuts] == list(_THEME_KEYS)
        notes = " ".join(state.notes)
        assert "No shortcut keys" not in notes
        assert "theme list has focus" in notes
        assert "Apply" not in notes
        assert "Use/Try switch themes; the editor's Save stores a theme file" in notes


# TASK-33064 (critique #3 #5): at full-screen sizes the list fills the
# detail pane (it was capped at 24 rows, leaving a 14-19 row band) and the
# card's actions sit in three groups -- switching, creation, your theme --
# each laid out as one horizontal row.
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(211, 44), (235, 52)])
@private_profile_test
async def test_picker_fills_the_full_screen_canvas_and_groups_actions(request, size):
    from textual.widgets import Button

    host = _host()
    _saved_theme(host)
    async with host.run_test(size=size) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("t")  # Try "mine": arms Revert
        await pilot.pause(0.2)
        screen = host.screen
        body = screen.query_one("#settings-detail-pane-body")
        lst = screen.query_one("#settings-theme-list")
        assert lst.region.bottom >= body.content_region.bottom - 1, (
            f"empty band under the list at {size}: list ends {lst.region.bottom}, pane {body.content_region.bottom}"
        )
        groups = (
            ("#settings-theme-use", "#settings-theme-try"),
            ("#settings-theme-picker-clone", "#settings-theme-picker-new", "#settings-theme-picker-import"),
            (
                "#settings-theme-picker-edit",
                "#settings-theme-picker-rename",
                "#settings-theme-picker-export",
                "#settings-theme-picker-delete",
            ),
        )
        rows = []
        for group in groups:
            ys = {screen.query_one(sel, Button).region.y for sel in group}
            assert len(ys) == 1, f"{group} not on one row at {size}: {ys}"
            xs = [screen.query_one(sel, Button).region.x for sel in group]
            assert xs == sorted(xs), group
            rows.append(ys.pop())
        revert = screen.query_one("#settings-theme-revert", Button)
        assert revert.display
        # Revert belongs to the switching group: right under Use/Try, above creation.
        assert rows[0] < revert.region.y < rows[1]
        assert rows == sorted(rows)
        # Every control is on screen without scrolling.
        for selector in PICKER_CONTROLS + YOURS_ONLY_CONTROLS + ("#settings-theme-revert",):
            region = _visible(host, screen.query_one(selector))
            assert region.height > 0 and region.width > 0, f"{selector} clipped at {size}"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(211, 44), (235, 52)])
@private_profile_test
async def test_editor_preview_is_visible_beside_the_palette_at_full_screen(request, size):
    """TASK-33066: editing Primary must show in the preview without scrolling."""
    from Tests.UI.theme_editor_helpers import open_theme_editor

    host = _host()
    async with host.run_test(size=size) as pilot:
        await _category(host, pilot, "Theme")
        await open_theme_editor(host, pilot)
        await pilot.pause(0.1)
        primary = host.screen.query_one("#settings-theme-color-primary")
        preview = host.screen.query_one("#settings-theme-preview")
        assert _visible(host, primary).height > 0, f"Primary off-screen at {size}"
        shown = _visible(host, preview)
        assert shown.height == preview.outer_size.height, (
            f"preview {shown.height}/{preview.outer_size.height} rows visible at {size}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_editor_stacks_the_preview_when_too_narrow_for_two_columns(request):
    """TASK-33066: a 120-col terminal is not compact but gives a ~52-col
    editor; side by side the colour inputs collapsed to 3 cols there."""
    from Tests.UI.theme_editor_helpers import open_theme_editor

    host = _host()
    async with host.run_test(size=(120, 36)) as pilot:
        await _category(host, pilot, "Theme")
        await open_theme_editor(host, pilot)
        await pilot.pause(0.1)
        primary = host.screen.query_one("#settings-theme-color-primary")
        preview = host.screen.query_one("#settings-theme-preview")
        assert primary.region.width >= 10
        assert preview.region.y > primary.region.y  # stacked below, not beside


# -- Fix round (review M-2): picker and editor stack at ONE threshold, measured
# on the detail body so the scrollbar that stacking adds cannot hold the
# stacked layout past it. At 44 rows a 181-col terminal gives a
# 99-col body, 182 a 100-col body (the threshold). Rewritten on purpose for
# TASK-33003.7: the Scope Inspector's 36-column floor takes one column from
# the detail pane at 181 (it was 180/181); the one-threshold intent is kept.
@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "stacked"), [(181, True), (182, False)])
@private_profile_test
async def test_picker_and_editor_stack_together_at_one_threshold(request, width, stacked):
    host = _host()
    async with host.run_test(size=(170, 44)) as pilot:  # start stacked, scrollbar shown
        await _category(host, pilot, "Theme")
        settings = host.screen
        pane = settings.query_one("#settings-theme-pane")
        await pilot.resize_terminal(width, 44)
        await pilot.pause(0.3)
        assert pane.has_class("-stacked") is stacked
        settings.query_one("#settings-theme-list").focus()
        await pilot.press("c")
        await pilot.pause(0.3)
        await pilot.resize_terminal(170, 44)
        await pilot.pause(0.3)
        await pilot.resize_terminal(width, 44)
        await pilot.pause(0.3)
        assert settings.query_one("#settings-theme-editor").has_class("-stacked") is stacked


# -- TASK-32957: the folder scan is off the UI thread ------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_fifty_theme_files_are_scanned_off_the_ui_thread(request, monkeypatch):
    """AC#1: with 50 saved themes, opening the picker, Back from the editor
    and the rescan after a file action run the backup-scoped scan (~250 ms
    at 50 files, measured) on a worker thread; the UI-thread call returns at
    once and the listing lands afterwards."""
    import threading
    import time

    from tldw_chatbook.Widgets.settings_theme_editor import SettingsThemeEditor

    scans = []
    real_scan = SettingsThemeEditor._scan_theme_files

    def recorded_scan(self):
        scans.append(threading.current_thread())
        return real_scan(self)

    monkeypatch.setattr(SettingsThemeEditor, "_scan_theme_files", recorded_scan)
    host = _host()
    for i in range(50):
        _saved_theme(host, f"mine{i:02d}")
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")  # open: the mount scan
        pane = host.screen.query_one("#settings-theme-pane")
        picker = host.screen.query_one("#settings-theme-picker")
        assert picker.files_available is True
        assert len([e for e in picker.entries if e.origin == "yours"]) == 50
        for label, action in (
            ("back", pane.show_picker),
            ("file action", lambda: picker.refresh_catalog(highlight="mine07")),
        ):
            start = time.perf_counter()
            action()
            sync_ms = (time.perf_counter() - start) * 1000
            assert sync_ms < 100, (label, sync_ms)
            await host.workers.wait_for_complete()
            await pilot.pause()
            assert len([e for e in picker.entries if e.origin == "yours"]) == 50
        assert picker.highlighted_id == "mine07"
        assert len(scans) >= 3
        assert all(thread is not threading.main_thread() for thread in scans), scans


# -- Critique #3 P3 wave (lane A) ---------------------------------------------


async def _await_focus(host, pilot, widget_id):
    for _ in range(40):
        if host.focused is not None and host.focused.id == widget_id:
            return
        await pilot.pause(0.05)
    raise AssertionError(f"focus is {getattr(host.focused, 'id', None)!r}, not {widget_id!r}")


# -- TASK-33070: Rename/Import refusals stay inside the dialog ---------------


def _prompt_error(host):
    from textual.widgets import Static

    error = host.screen.query_one("#settings-rag-profile-name-error", Static)
    return str(error.render()) if error.display else ""


@pytest.mark.asyncio
@private_profile_test
async def test_rail_entry_focuses_the_theme_list_and_c_acts(request):
    """TASK-33072 AC1: Enter on the Theme rail row lands in the list, so the
    picker's keys work at once (c used to do nothing until F6/Tab)."""
    from textual.widgets import Button

    host = _host()
    async with host.run_test(size=(211, 44)) as pilot:
        await _category(host, pilot, "Appearance")
        host.screen.query_one("#settings-category-theme", Button).focus()
        await pilot.press("enter")
        await _await_focus(host, pilot, "settings-theme-list")
        lst = host.screen.query_one("#settings-theme-list")
        start = lst.highlighted
        await pilot.press("j")
        await pilot.pause(0.1)
        assert host.focused is lst and lst.highlighted != start
        await pilot.press("c")
        await pilot.pause(0.2)
        assert host.screen.query_one("#settings-theme-pane").current == "settings-theme-editor-view"


@pytest.mark.asyncio
@private_profile_test
async def test_rail_click_and_open_theme_focus_the_theme_list(request):
    """TASK-33072 AC1: a rail click and Appearance > Open Theme both land in
    the list."""
    host = _host()
    async with host.run_test(size=(211, 44)) as pilot:
        await _category(host, pilot, "Appearance")
        await pilot.click("#settings-category-theme")
        await _await_focus(host, pilot, "settings-theme-list")
        await pilot.click("#settings-category-appearance")
        await pilot.pause(0.3)
        await pilot.click("#settings-appearance-open-theme")
        await _await_focus(host, pilot, "settings-theme-list")


@pytest.mark.asyncio
@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
@private_profile_test
async def test_long_theme_names_stay_on_one_row_at_80x24(request, theme):
    """TASK-33074: at 80x24 a long name used to push its colour strip onto a
    second line; the name is truncated with an ellipsis instead."""
    host = _host()
    long_name = "modern_dark_dracula_copy_with_a_name_longer_than_any_list_row_at_this_size"
    _saved_theme(host, long_name)
    async with host.run_test(size=(80, 24)) as pilot:
        host.theme = theme
        await _highlight(host, pilot, long_name)
        lst = host.screen.query_one("#settings-theme-list")
        heights = lst._heights
        for index in range(lst.option_count):
            option = lst.get_option_at_index(index)
            if option.id is not None:
                assert heights[index] == 1, f"{option.id} wraps to {heights[index]} lines"
        prompt = lst.get_option_at_index(lst.get_option_index(long_name)).prompt
        assert prompt.plain.split("  ")[0].endswith("…")
        assert "▮" in prompt.plain and "active" not in prompt.plain.split("  ")[0]


@pytest.mark.asyncio
@private_profile_test
async def test_active_launch_overriding_theme_stays_on_one_row_at_80x24(request, monkeypatch):
    """TASK-33074 (P3 review I2): a saved theme overriding a built-in, active
    and the launch default, used to render as '…  ▮▮▮▮▮▮▮  active · launch ·
    overrides built-in' and wrap. The tail gives way before the name does."""
    from tldw_chatbook.Widgets import settings_theme_picker

    monkeypatch.setattr(settings_theme_picker, "current_launch_default", lambda: "textual-dark")
    host = _host()
    _saved_theme(host, "textual-dark")
    async with host.run_test(size=(80, 24)) as pilot:
        host.theme = "textual-dark"
        await _highlight(host, pilot, "textual-dark")
        lst = host.screen.query_one("#settings-theme-list")
        index = lst.get_option_index("textual-dark")
        prompt = lst.get_option_at_index(index).prompt.plain
        assert lst._heights[index] == 1, prompt
        assert prompt.startswith("Textual D"), prompt
        assert prompt.endswith("active · launch"), prompt


@pytest.mark.asyncio
@private_profile_test
async def test_rename_to_taken_name_shows_error_in_dialog_and_keeps_input(request):
    from textual.widgets import Input

    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    host = _host()
    path = _saved_theme(host)
    _saved_theme(host, "ours")
    async with host.run_test(size=(190, 55)) as pilot:
        await _highlight(host, pilot, "mine")
        await pilot.press("r")
        await pilot.pause(0.2)
        name_input = host.screen.query_one("#settings-rag-profile-name-input", Input)
        name_input.value = "ours"
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        assert "Name taken: 'ours'" in _prompt_error(host)
        assert name_input.value == "ours"
        # Invalid names are refused in place too.
        name_input.value = "../evil"
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        assert "Invalid theme name" in _prompt_error(host)
        # A free name then goes through.
        name_input.value = "fresh"
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.3)
        assert not isinstance(host.screen, RagProfileNameModal)
        assert not path.exists() and (path.parent / "fresh.toml").exists()


@pytest.mark.asyncio
@private_profile_test
async def test_import_refusal_shows_error_in_dialog_and_keeps_path(request, tmp_path_factory):
    from textual.widgets import Input

    from tldw_chatbook import config
    from tldw_chatbook.UI.Screens.settings_screen import RagProfileNameModal

    src = tmp_path_factory.mktemp("import-bad")
    source = src / "bad.toml"
    source.write_text('[colors]\nprimary = "blue"\n', encoding="utf-8")
    host = _host()
    async with host.run_test(size=(190, 55)) as pilot:
        await _category(host, pilot, "Theme")
        host.screen.query_one("#settings-theme-list").focus()
        await pilot.press("i")
        await pilot.pause(0.2)
        path_input = host.screen.query_one("#settings-rag-profile-name-input", Input)
        path_input.value = str(source)
        await pilot.click("#settings-rag-profile-name-confirm")
        await pilot.pause(0.2)
        assert isinstance(host.screen, RagProfileNameModal)
        error = _prompt_error(host)
        assert "primary: 'blue' is not #RGB, #RRGGBB or #RRGGBBAA" in error
        assert str(src) not in error  # R16: never the path
        assert path_input.value == str(source)
        themes = config._get_effective_config_path().parent / "themes"
        assert not (themes / "bad.toml").exists()
        # Fixed on disk, the same typed path now imports.
        source.write_text('[colors]\nprimary = "#0000FF"\n', encoding="utf-8")
        await pilot.press("enter")
        await pilot.pause(0.3)
        await host.workers.wait_for_complete()
        assert not isinstance(host.screen, RagProfileNameModal)
        assert (themes / "bad.toml").exists()



def _painted_lines(host):
    """What the compositor actually painted (post-clip, post-scroll)."""
    return ["".join(seg.text for seg in strip) for strip in host.screen._compositor.render_strips()]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (211, 44), (235, 52)])
@private_profile_test
async def test_highlighted_launch_and_override_status_is_on_screen(request, size):
    """TASK-33122: at 80x24 the row drops "overrides" (and can drop "launch")
    to stay one line, and the card is scrolled off under the list. A line
    under the list then names what the row dropped; when the row shows
    everything, the line stays blank rather than repeat it."""
    host = _host()
    _saved_theme(host, "textual-dark")  # yours, overrides the built-in, launch default
    async with host.run_test(size=size) as pilot:
        await _highlight(host, pilot, "textual-dark")
        await host.workers.wait_for_complete()
        await pilot.pause(0.2)
        lst = host.screen.query_one("#settings-theme-list")
        status = host.screen.query_one("#settings-theme-row-status")
        painted = "\n".join(_painted_lines(host))
        row = str(lst.get_option_at_index(lst.highlighted).prompt)
        assert "\n" not in row and len(row) <= lst.row_width(), row
        assert "launch" in painted and "overrides built-in" in painted, (size, painted)
        text = str(status.render())
        if size == (80, 24):
            assert "overrides built-in" not in row
        if row.endswith("active · launch · overrides built-in"):
            assert text == ""
        else:
            assert text == "launch default · overrides built-in"
            assert _visible(host, status).height == 1
            assert _visible(host, lst).height >= 5
