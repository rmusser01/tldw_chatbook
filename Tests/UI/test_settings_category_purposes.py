"""Overlapping Settings rows say what each one owns (TASK-47897).

The 2026-12-19 walkthrough read "Appearance" next to "Theme" and the
"Data & Privacy" rail group next to its "Privacy & Security" category as
duplicates. Nothing is merged or renamed; each row's description states its
own purpose and points at the other.
"""

from types import SimpleNamespace

from textual.widgets import Button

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
    """The group's purpose rides on its focusable rows' tooltips, which the
    Settings focus-help line shows on Tab (task-2835); a tooltip on the
    heading Static was mouse-only (review r1)."""
    privacy = _descriptions()[SettingsCategoryId.PRIVACY_SECURITY]
    rows = {
        str(widget.id): str(widget.tooltip)
        for widget in _screen()._render_category_buttons()
        if isinstance(widget, Button)
    }
    group = SettingsScreen.GROUP_PURPOSES["Data & Privacy"]

    assert group and privacy and group not in privacy
    assert "Privacy & Security" in group and "Data & Privacy" in privacy
    assert group in rows["settings-category-storage"]
    assert group in rows["settings-category-privacy-security"]
    assert group not in rows["settings-category-appearance"]
