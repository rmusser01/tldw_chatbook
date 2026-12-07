"""Keyboard and palette access to workspace switching (TASK-722)."""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.Widgets.Console import ConsoleWorkspaceSwitcherModal


@pytest.mark.asyncio
async def test_alt_w_opens_workspace_switcher() -> None:
    """The switcher must be reachable without the mouse."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("alt+w")
        await pilot.pause(0.2)
        assert isinstance(host.screen_stack[-1], ConsoleWorkspaceSwitcherModal)
        await pilot.press("escape")
        await pilot.pause(0.1)
        assert not isinstance(host.screen_stack[-1], ConsoleWorkspaceSwitcherModal)


@pytest.mark.asyncio
async def test_palette_exposes_workspace_commands() -> None:
    """Command palette parity: switch + create must be listed for Console."""
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        console = host.screen_stack[-1]
        from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

        provider = ConsoleCommandProvider(host.screen_stack[-1])
        labels = [label for label, _, _ in provider._commands(console)]
        assert any("Switch workspace" in label for label in labels), labels
        assert any("New workspace" in label for label in labels), labels


@pytest.mark.asyncio
async def test_switcher_modal_is_keyboard_operable() -> None:
    """With a second workspace present: open via key, pick via key only."""
    app = _build_test_app()
    registry_service = app.workspace_registry_service
    registry_service.create_workspace(
        workspace_id="workspace-local-7", name="Workspace 7"
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 44)) as pilot:
        await pilot.pause(0.2)
        await pilot.press("alt+w")
        await pilot.pause(0.2)
        modal = host.screen_stack[-1]
        assert isinstance(modal, ConsoleWorkspaceSwitcherModal)

        # Focus must land on an actionable option without any pointer help.
        focused = modal.focused
        assert isinstance(focused, Button), (
            f"expected an option Button focused on mount, got {focused!r}"
        )
        assert "console-workspace-switcher-option" in " ".join(focused.classes)

        await pilot.press("enter")
        await pilot.pause(0.3)
        assert not isinstance(host.screen_stack[-1], ConsoleWorkspaceSwitcherModal)
        active = registry_service.get_active_workspace()
        assert active is not None
        assert active.workspace_id == "workspace-local-7"


@pytest.mark.asyncio
async def test_switcher_arrows_navigate_row_wise_and_left_right_move_in_row() -> None:
    """F-32: Up/Down step across workspace rows; Left/Right step across row actions."""
    from textual.app import App

    from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID, WorkspaceRecord

    workspaces = (
        WorkspaceRecord(workspace_id=DEFAULT_WORKSPACE_ID, name="Default"),
        WorkspaceRecord(workspace_id="ws-one", name="Alpha"),
        WorkspaceRecord(workspace_id="ws-two", name="Beta"),
    )
    app = App()
    async with app.run_test(size=(100, 32)) as pilot:
        modal = ConsoleWorkspaceSwitcherModal(
            workspaces=workspaces,
            active_workspace_id=DEFAULT_WORKSPACE_ID,
        )
        await app.push_screen(modal)
        await pilot.pause()

        first = modal.focused
        assert isinstance(first, Button)
        assert "Alpha" in str(first.label)

        # Down jumps directly to the next workspace row (Beta), NOT Alpha's Rename button.
        await pilot.press("down")
        await pilot.pause()
        second = modal.focused
        assert isinstance(second, Button)
        assert "Beta" in str(second.label)

        # Right moves within Beta's row to Rename, then Archive.
        await pilot.press("right")
        await pilot.pause()
        assert str(modal.focused.label) == "Rename"
        await pilot.press("right")
        await pilot.pause()
        assert str(modal.focused.label) == "Archive"

        # Up from Archive moves back to Alpha's primary button.
        await pilot.press("up")
        await pilot.pause()
        assert modal.focused is first


@pytest.mark.asyncio
async def test_workspace_rename_blank_shows_inline_validation() -> None:
    """F-32: submitting a blank rename shows an inline error instead of failing silently."""
    from textual.app import App
    from textual.widgets import Input, Static

    from tldw_chatbook.Widgets.Console.console_workspace_switcher_modal import (
        ConsoleWorkspaceRenameModal,
    )

    results: list[str | None] = []
    app = App()
    async with app.run_test(size=(80, 24)) as pilot:
        modal = ConsoleWorkspaceRenameModal(current_name="Alpha")
        await app.push_screen(modal, callback=results.append)
        await pilot.pause()

        name_input = modal.query_one("#console-workspace-rename-input", Input)
        name_input.value = "   "
        await pilot.press("enter")
        await pilot.pause()

        assert results == []
        assert app.screen is modal
        error = modal.query_one("#console-workspace-rename-error", Static)
        assert error.display is True
        assert "blank" in str(error.render()).lower()
        assert error.styles.color.hex.lower() == app.get_css_variables()["text-error"].lower()

        name_input.value = "Renamed"
        await pilot.pause()
        assert error.display is False
        await pilot.press("enter")
        await pilot.pause()
        assert results == ["Renamed"]
