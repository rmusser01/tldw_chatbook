"""A local-only profile's sync state is neutral, with a next step (TASK-47896).

The 2026-12-19 walkthrough's fresh local profile showed "Sync: blocked" on
Overview. Nothing was wrong: no server is bound, so there is nothing to sync.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen


def test_local_only_profile_reads_sync_off_and_names_the_next_step() -> None:
    control = SimpleNamespace(preview=MagicMock())
    screen = SettingsScreen(
        SimpleNamespace(app_config={}, manual_sync_control_service=control)
    )

    rows = screen._manual_sync_rows()

    assert dict(rows)["Manual sync status"] == "local only"
    assert "Switch Source / Server" in dict(rows)["Manual sync preview"]
    control.preview.assert_not_called()
    summary = SettingsScreen._overview_sync_summary(
        SimpleNamespace(manual_sync_rows=rows)
    )
    assert summary == (
        "off (local only) · to sync: Advanced / Diagnostics ▸ Switch Source / Server"
    )
    assert SettingsScreen._manual_sync_action(
        SimpleNamespace(manual_sync_rows=rows)
    ) == ("Run manual sync", False)


def test_a_missing_sync_service_still_reads_blocked() -> None:
    """Only the no-server case is neutral; a broken seam stays a problem."""
    screen = SettingsScreen(SimpleNamespace(app_config={}))

    assert dict(screen._manual_sync_rows())["Manual sync status"] == "blocked"
