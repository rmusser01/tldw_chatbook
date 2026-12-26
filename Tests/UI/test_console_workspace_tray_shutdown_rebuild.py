"""Workspace tray rebuilds after the app stopped keep one set of children.

TASK-39072.1. `test_console_workspace_lifecycle.py` failed now and then with
``DuplicateIds: 'console-active-workspace'`` from the tray's recompose. An
archive leaves its receipt open over the Console and starts the post-archive
syncs, each of which can rebuild the Workspaces tray. ``run_test`` teardown
then stops the app by calling ``App._shutdown`` directly: ``App.is_running``
goes False without the ``_exit`` fence that ``App.exit()`` and
``TldwCli._shutdown`` set (it makes ``is_attached`` False, so Textual's own
recompose returns; the shipped app is fenced). Textual prunes the top screen
first, and the Console screen below it keeps running its queued rebuilds.
Textual starts no message pump for a widget mounted once the app stopped, so
a rebuild there left children that never start, and the next rebuild could
not remove them (a never-started widget never handles its prune) and mounted
another set beside them. Textual runs one widget's rebuilds one after
another, so this was the only way two of them collided. The tray now does not
rebuild once the app has stopped running.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace

import pytest
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from Tests.UI.console_fixture_ownership import owned_console_apps  # noqa: F401
from Tests.UI.pump_probe import until
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.Console import ConsoleWorkspaceSwitcherModal
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceContextTray,
    ConsoleWorkspaceStatusPair,
)
from tldw_chatbook.Widgets.Console.console_workspace_switcher_modal import (
    WorkspaceArchiveReceiptModal,
)
from tldw_chatbook.Workspaces import DEFAULT_WORKSPACE_ID

pytestmark = pytest.mark.bootstrap_profile

APP_SIZE = (160, 44)
WORKSPACES_TRAY = "#console-workspaces-context"
#: Bound on worker-driven UI landing: generous for a loaded runner, short
#: enough that something that never lands fails in seconds.
SETTLE_SECONDS = 10.0


class _ExitRebuilds(ModalScreen[None]):
    """A modal over the Console that rebuilds a tray while it is unmounted.

    ``run_test`` teardown prunes the top screen first, so this modal's unmount
    runs in the window the archive receipt left open: the app has stopped,
    the Console screen below has not been pruned yet.
    """

    def __init__(self, during_exit) -> None:
        super().__init__()
        self._during_exit = during_exit

    def compose(self):
        yield Static("Archived Workspace 1.")

    async def on_unmount(self) -> None:
        await self._during_exit()


async def _rebuild_settled(tray: ConsoleWorkspaceContextTray) -> bool:
    """Wait, bounded, until the tray has no rebuild queued or running."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while tray._recompose_required or tray.recompose_in_flight:
        if loop.time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
async def test_back_to_back_rebuilds_while_the_app_exits_keep_one_set_of_children():
    """Two state syncs under a closing modal leave one set of live children.

    On the old code the first rebuild left children that never started and
    the second raised ``DuplicateIds: 'console-active-workspace'``.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)
    seen: list[dict] = []

    async with host.run_test(size=APP_SIZE) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, WORKSPACES_TRAY)
        for _ in range(3):
            await pilot.pause()
        tray = console.query_one(WORKSPACES_TRAY, ConsoleWorkspaceContextTray)
        assert tray.query("#console-active-workspace")

        async def two_rebuilds() -> None:
            seen.append(
                {
                    "app_running": host.is_running,
                    "console_pruning": console._pruning,
                }
            )
            # Two syncs back to back, each changing what the tray shows, as
            # the post-archive syncs do.
            for name in ("Workspace 2", "Workspace 3"):
                tray.sync_state(replace(tray.state, workspace_name=name))
                settled = await _rebuild_settled(tray)
                seen.append(
                    {
                        "settled": settled,
                        "ids": Counter(child.id for child in tray.children),
                        "live": [child.is_running for child in tray.children],
                    }
                )

        await host.push_screen(_ExitRebuilds(two_rebuilds))
        await pilot.pause()
        assert isinstance(host.screen_stack[-1], _ExitRebuilds)
    # Leaving `run_test` exits the app; on the old code it re-raised the
    # tray's DuplicateIds here.

    assert seen, "the modal's unmount never ran"
    assert seen[0] == {"app_running": False, "console_pruning": False}, (
        "the rebuilds must run after the app stopped and before the Console "
        f"screen was pruned: {seen[0]}"
    )
    assert len(seen) == 3, seen
    for after in seen[1:]:
        assert after["settled"], f"a tray rebuild never settled: {after}"
        assert after["ids"]["console-active-workspace"] == 1, after
        assert all(count == 1 for count in after["ids"].values()), after
        # A child that never started can never be removed by a later rebuild.
        assert all(after["live"]), f"the tray holds never-started children: {after}"


@pytest.mark.asyncio
async def test_archive_confirmed_at_once_shows_default_and_exits_cleanly():
    """Confirming the archive as soon as it opens lands on Default, no crash.

    The test then ends with the archive receipt still open, the window in
    which the old tray rebuilds collided (here as the Conversations tray's
    ``DuplicateIds: 'console-workspace-conversations'``).
    """
    app = _build_test_app()
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="ws-a", name="Workspace 1")
    registry.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=APP_SIZE) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, WORKSPACES_TRAY)
        pair = console.query_one(
            "#console-active-workspace", ConsoleWorkspaceStatusPair
        )
        assert pair.value == "Workspace 1"

        await pilot.press("alt+w")
        assert await until(
            lambda: (
                isinstance(host.screen_stack[-1], ConsoleWorkspaceSwitcherModal)
                and host.screen_stack[-1].is_mounted
                and bool(host.screen_stack[-1].query(".console-workspace-switcher-row"))
            ),
            SETTLE_SECONDS,
        ), "the workspace switcher never opened"
        switcher = host.screen_stack[-1]
        next(
            button
            for button in switcher.query(".console-workspace-switcher-lifecycle")
            if str(button.label) == "Archive"
        ).press()
        assert await until(
            lambda: (
                isinstance(host.screen_stack[-1], ConfirmationDialog)
                and bool(host.screen_stack[-1].query("#confirm-button"))
            ),
            SETTLE_SECONDS,
        ), "the archive confirmation never opened"
        # No pause: answer the dialog the moment it can be answered.
        host.screen_stack[-1].query_one("#confirm-button", Button).press()

        def shows_default() -> bool:
            if not registry.get_workspace("ws-a").archived:
                return False
            tray = console.query_one(WORKSPACES_TRAY, ConsoleWorkspaceContextTray)
            pairs = tray.query("#console-active-workspace")
            return len(pairs) == 1 and pairs.first().value == "Default"

        assert await until(shows_default, SETTLE_SECONDS), (
            "the Workspaces tray never showed the Default workspace after the archive"
        )
        assert registry.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID
        assert await until(
            lambda: isinstance(host.screen_stack[-1], WorkspaceArchiveReceiptModal),
            SETTLE_SECONDS,
        ), "the archive receipt never opened"
        assert shows_default(), "the tray must show Default behind the receipt"
    # Leaving `run_test` exits the app with the receipt open; a DuplicateIds
    # from a tray rebuild in that window would be re-raised here.
