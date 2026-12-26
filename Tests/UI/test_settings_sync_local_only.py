"""A local-only profile's sync state is neutral, with a next step (TASK-47896).

The 2026-12-19 walkthrough's fresh local profile showed "Sync: blocked" on
Overview. Nothing was wrong: no server is bound, so there is nothing to sync.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen


def _screen(source: str | None, **app) -> SettingsScreen:
    if source is not None:
        state = SimpleNamespace(active_source=source, active_server_id=None)
        app["runtime_policy"] = SimpleNamespace(state=state)
    return SettingsScreen(SimpleNamespace(app_config={}, **app))


def test_local_only_profile_reads_sync_off_and_names_the_next_step() -> None:
    control = SimpleNamespace(preview=MagicMock())
    screen = _screen("local", manual_sync_control_service=control)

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


@pytest.mark.parametrize(
    "source, service",
    [
        ("server", True),  # review r1: Server chosen, but no server id bound
        (None, True),  # no runtime policy: the source is unknown
        ("local", False),  # no sync service at all
    ],
)
def test_only_a_healthy_local_source_reads_local_only(source, service) -> None:
    """Guards against "local only" spreading to real faults. The pre-review
    version returned it for every missing server id, so the first two cases
    fail against it; the third pins the missing-service branch the same way.
    """
    app = {"manual_sync_control_service": SimpleNamespace(preview=MagicMock())}
    screen = _screen(source, **(app if service else {}))

    rows = dict(screen._manual_sync_rows())

    assert rows["Manual sync status"] == "blocked"
