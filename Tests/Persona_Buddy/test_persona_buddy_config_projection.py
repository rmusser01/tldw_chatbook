"""Persisted Persona Buddy settings must reach app-owned runtime state."""

from __future__ import annotations

from dataclasses import replace

import pytest

import tldw_chatbook.config as app_config
from Tests.private_profile import private_profile_test
from tldw_chatbook.Persona_Buddy import (
    PersonaBuddyController,
    PersonaBuddyGeometry,
    PersonaBuddyPreferences,
    PersonaBuddySelection,
    parse_persona_buddy_preferences,
)

_BUDDY_TOML = """\
[persona_buddy]
enabled = true
source = "local"
local_persona_id = "persona-uat"
open = true
collapsed = true
x = 7
y = 5
width = 31
height = 14

[private_probe]
token = "must-not-project"
"""


def _load_preferences() -> PersonaBuddyPreferences:
    settings = app_config.load_settings(force_reload=True)
    return parse_persona_buddy_preferences(settings["persona_buddy"])


@pytest.mark.asyncio
@private_profile_test
async def test_real_toml_persona_buddy_table_reaches_controller_startup(request) -> None:
    config_path = app_config.get_cli_config_path()
    config_path.write_text(_BUDDY_TOML, encoding="utf-8")
    before = config_path.read_bytes()
    controller = PersonaBuddyController(preferences=_load_preferences())

    assert controller.current_preferences() == PersonaBuddyPreferences(
        enabled=True,
        selection=PersonaBuddySelection("local", "persona-uat"),
        open=True,
        collapsed=True,
        geometry=PersonaBuddyGeometry(7, 5, 31, 14),
    )
    assert config_path.read_bytes() == before


@pytest.mark.asyncio
@private_profile_test
async def test_projected_malformed_fields_keep_independent_safe_defaults(request) -> None:
    malformed = _BUDDY_TOML.replace("enabled = true", 'enabled = "yes"').replace(
        "x = 7", "x = true"
    )
    config_path = app_config.get_cli_config_path()
    config_path.write_text(malformed, encoding="utf-8")
    preferences = _load_preferences()

    assert preferences.enabled is False
    assert preferences.selection == PersonaBuddySelection("local", "persona-uat")
    assert preferences.open is True
    assert preferences.collapsed is True
    assert preferences.geometry == PersonaBuddyGeometry(1_000_000, 5, 31, 14)


@pytest.mark.asyncio
@private_profile_test
async def test_first_persist_after_restart_preserves_loaded_geometry(request) -> None:
    saved: list[PersonaBuddyPreferences] = []

    def writer(preferences: PersonaBuddyPreferences) -> bool:
        saved.append(preferences)
        return True

    config_path = app_config.get_cli_config_path()
    config_path.write_text(_BUDDY_TOML, encoding="utf-8")
    controller = PersonaBuddyController(
        preferences=_load_preferences(),
        preference_writer=writer,
    )
    updated = replace(controller.current_preferences(), open=False)

    snapshot = await controller.update_preferences(updated)
    await controller.shutdown()

    assert snapshot.open is False
    assert saved == [updated]
    assert saved[0].geometry == PersonaBuddyGeometry(7, 5, 31, 14)


@pytest.mark.asyncio
@private_profile_test
async def test_projection_adds_only_the_buddy_top_level_table(request) -> None:
    config_path = app_config.get_cli_config_path()
    config_path.write_text(_BUDDY_TOML, encoding="utf-8")
    settings = app_config.load_settings(force_reload=True)

    assert "persona_buddy" in settings
    assert "private_probe" not in settings
    assert settings["persona_buddy"] == {
        "enabled": True,
        "source": "local",
        "local_persona_id": "persona-uat",
        "open": True,
        "collapsed": True,
        "x": 7,
        "y": 5,
        "width": 31,
        "height": 14,
    }


@pytest.mark.asyncio
@private_profile_test
async def test_real_toml_independent_selection_survives_restart(request):
    from tldw_chatbook.Persona_Buddy.preferences import BuddySelection

    independent = _BUDDY_TOML.replace('source = "local"', 'source = "buddy"').replace(
        'local_persona_id = "persona-uat"', 'buddy_id = "independent-one"'
    )
    app_config.get_cli_config_path().write_text(independent, encoding="utf-8")
    controller = PersonaBuddyController(preferences=_load_preferences())
    assert controller.current_preferences().selection == BuddySelection(
        "independent-one"
    )
    assert controller.current_preferences().geometry == PersonaBuddyGeometry(
        7, 5, 31, 14
    )
