"""TASK-76419: Settings panels survive being removed before their children exist.

Leaving Settings can remove a panel that has only just been mounted.
Textual's ``Widget.mount`` adds no children to a widget that is being removed,
but the widget still gets ``Mount``, so an ``on_mount`` that looks up its own
children raised ``NoMatches``. The real app catches that and shows an error
notice (TASK-32533); under ``run_test`` it ends the app and fails the test.
"""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widget import Widget

from tldw_chatbook.Widgets.Settings_Widgets.project_index_binding_card import (
    ProjectIndexBindingCard,
)
from tldw_chatbook.Widgets.Settings_Widgets.workspace_change_review import (
    WorkspaceChangeReviewPanel,
)

pytestmark = pytest.mark.unit


class _HostApp(App[None]):
    def compose(self) -> ComposeResult:
        yield Vertical(id="host")


def _change_review() -> Widget:
    return WorkspaceChangeReviewPanel(
        read_status=lambda: None,
        toggle=lambda expected, enabled: None,
        retry=lambda: 0,
        git_available=True,
    )


def _project_index() -> Widget:
    return ProjectIndexBindingCard("binding", workspace_id="ws", root="/unused")


@pytest.mark.parametrize("build", [_change_review, _project_index])
async def test_panel_removed_before_its_children_mount_does_not_raise(build):
    app = _HostApp()
    # Leaving the block re-raises whatever ended the app.
    async with app.run_test() as pilot:
        host = app.query_one("#host", Vertical)
        panel = build()
        host.mount(panel)  # In the DOM now; its Compose and Mount are still queued.
        removal = panel.remove()
        # The order this test is about: going away, and Compose has not run.
        assert panel._pruning and not panel.is_mounted and not panel.children
        await removal
        await pilot.pause()
        assert not host.children
        assert app.is_running


async def test_index_card_ignores_a_queued_reload_after_it_is_removed():
    """``on_mount`` queues ``reload_status`` on the screen, which can outlive the card."""
    app = _HostApp()
    async with app.run_test():
        card = _project_index()
        await app.query_one("#host", Vertical).mount(card)
        await card.remove()
        requests = card._request
        card.reload_status()
        assert card._request == requests  # No load was started.
