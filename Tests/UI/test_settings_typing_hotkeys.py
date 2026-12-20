"""Settings keys must not steal typing (TASK-47891).

The 2026-12-19 walkthrough typed into Providers, pressed Esc, and Tab then
landed on the rail's Overview row ("Focused setting: None") instead of back
in the form, so the next letters fired s/r/t and '/' opened the filter.
"""

import pytest
from textual.widgets import Input

from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _wait_for_selector,
)
from tldw_chatbook.state.settings_config_models import SettingsCategoryId

_FIELD = "settings-provider-endpoint-value"


async def _providers_field(pilot, host) -> tuple[object, Input]:
    screen = _active_destination_screen(host)
    screen._select_category(SettingsCategoryId.PROVIDERS_MODELS.value)
    await _wait_for_selector(screen, pilot, f"#{_FIELD}", timeout=30.0)
    field = screen.query_one(f"#{_FIELD}", Input)
    screen.set_focus(field)
    await pilot.pause()
    assert pilot.app.focused is field, "precondition: the field holds focus"
    return screen, field


@pytest.mark.asyncio
@private_profile_test
async def test_slash_and_letter_keys_type_into_a_focused_field(request):
    """AC1/AC2: '/', 't' and 's' are text while a value is being edited."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen, field = await _providers_field(pilot, host)
        field.value = ""
        await pilot.press("/", "t", "s", "/")
        await pilot.pause()

        assert pilot.app.focused is field
        assert field.value == "/ts/"
        assert not screen._category_search_has_focus()


@pytest.mark.asyncio
@private_profile_test
async def test_tab_after_escape_returns_to_the_released_field(request):
    """AC2: Esc releases the field (so Esc, s saves); Tab goes back to it."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen, field = await _providers_field(pilot, host)
        await pilot.press("escape")
        await pilot.pause()
        assert pilot.app.focused is None, "precondition: Esc released the field"

        await pilot.press("tab")
        await pilot.pause()

        assert pilot.app.focused is field


@pytest.mark.asyncio
@private_profile_test
async def test_tab_with_nothing_released_still_starts_at_the_rail(request):
    """The landing Tab (no field released by Esc) keeps its rail target."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen, field = await _providers_field(pilot, host)
        await pilot.press("escape")
        await pilot.pause()
        screen._select_category(SettingsCategoryId.APPEARANCE.value)
        await _wait_for_selector(screen, pilot, "#settings-appearance-reduce-motion")
        screen.set_focus(None)
        await pilot.pause()

        await pilot.press("tab")
        await pilot.pause()

        focused_id = str(getattr(pilot.app.focused, "id", "") or "")
        assert focused_id == "settings-category-overview"


@pytest.mark.asyncio
@private_profile_test
async def test_the_released_field_is_returned_to_once(request):
    """Review r1: the released id outlived its Tab, so any later Tab with
    nothing focused jumped back into that field instead of the rail."""
    host = DestinationHarness(_build_test_app(), "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen, field = await _providers_field(pilot, host)
        await pilot.press("escape", "tab")
        await pilot.pause()
        assert pilot.app.focused is field, "precondition: Tab went back once"
        screen.set_focus(None)
        await pilot.pause()

        await pilot.press("tab")
        await pilot.pause()

        focused_id = str(getattr(pilot.app.focused, "id", "") or "")
        assert focused_id == "settings-category-overview"
