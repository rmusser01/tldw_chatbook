"""Overlapping Settings rows say what each one owns (TASK-47897).

The 2026-12-19 walkthrough read "Appearance" next to "Theme" and the
"Data & Privacy" rail group next to its "Privacy & Security" category as
duplicates. Nothing is merged or renamed; each row's description states its
own purpose and points at the other.
"""

from types import SimpleNamespace

import pytest
from textual.widgets import Button, Static

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _wait_for_selector,
)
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
    # Review r2: Privacy & Security's own description already states the
    # split, and with the purpose too its line was clipped.
    assert group not in rows["settings-category-privacy-security"]
    assert group not in rows["settings-category-appearance"]


@pytest.mark.asyncio
@private_profile_test
async def test_every_category_tooltip_fits_the_focus_help_line(request):
    """Review r2: Tab shows a row's tooltip on the one-row focus-help line,
    which clipped the 236-character Privacy & Security tooltip. At the
    211x44 full-screen size, every category's tooltip fits on it."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(211, 44)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-focus-help", timeout=30.0)
        width = screen.query_one("#settings-focus-help", Static).content_region.width
        tips = {
            str(button.id): str(button.tooltip or "")
            for button in screen.query(".settings-category-button").results(Button)
        }

        assert width > 0 and "settings-category-privacy-security" in tips
        assert {key: len(tip) for key, tip in tips.items() if len(tip) > width} == {}
