"""Overlapping Settings rows say what each one owns (TASK-47897).

The 2026-12-19 walkthrough read "Appearance" next to "Theme" and the
"Data & Privacy" rail group next to its "Privacy & Security" category as
duplicates. Nothing is merged or renamed; each row's description states its
own purpose and points at the other.
"""

from types import SimpleNamespace

from textual.widgets import Static

from tldw_chatbook.UI.Screens.settings_screen import (
    SettingsCategoryId,
    SettingsScreen,
)


def _screen() -> SettingsScreen:
    return SettingsScreen(SimpleNamespace(app_config={}))


def _descriptions() -> dict[SettingsCategoryId, str]:
    return {s.category: s.description for s in _screen()._category_summaries()}


def test_appearance_and_theme_state_distinct_purposes() -> None:
    descriptions = _descriptions()
    appearance = descriptions[SettingsCategoryId.APPEARANCE]
    theme = descriptions[SettingsCategoryId.THEME]

    assert appearance and theme and appearance != theme
    assert "Theme" in appearance and "Appearance" in theme


def test_data_privacy_group_and_privacy_security_state_distinct_purposes() -> None:
    privacy = _descriptions()[SettingsCategoryId.PRIVACY_SECURITY]
    headings = {
        str(widget.id): widget
        for widget in _screen()._render_category_buttons()
        if isinstance(widget, Static)
    }
    group = headings["settings-category-group-data-and-privacy"].tooltip

    assert isinstance(group, str) and group and privacy and group != privacy
    assert "Privacy & Security" in group
    assert "Data & Privacy" in privacy
