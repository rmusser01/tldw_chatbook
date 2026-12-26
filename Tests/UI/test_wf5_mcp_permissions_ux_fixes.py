"""Focused UI/UX regression tests for Tier 1 Workflow #5 (Tools & MCP fixes)."""

from __future__ import annotations

import time

import pytest
from textual.widgets import Button, DataTable, Input, Select, Static
from textual.widgets._tooltip import Tooltip

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_mcp_audit_mode import AuditModeAppWithBundledCSS
from Tests.UI.test_mcp_profile_form import FormApp
from Tests.UI.test_mcp_servers_mode import CanvasApp, _snap
from Tests.UI.test_mcp_tools_mode import ToolsModeApp
from Tests.UI.test_mcp_workbench import PermissionsHubService
from Tests.UI.test_settings_configuration_hub import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
)
from tldw_chatbook.app_command_providers import TabNavigationProvider
from tldw_chatbook.Constants import TAB_MCP
from tldw_chatbook.MCP.readiness import ReadinessState, ReasonCode, builtin_readiness
from tldw_chatbook.state.settings_config_models import SettingsCategoryId
from tldw_chatbook.UI.MCP_Modules.mcp_audit_mode import MCPAuditMode
from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import MCPPermissionsMode
from tldw_chatbook.UI.MCP_Modules.mcp_servers_mode import (
    MCPServersMode,
    _callout_tooltip,
)
from tldw_chatbook.UI.MCP_Modules.mcp_tools_mode import MCPToolsMode
from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench
from tldw_chatbook.UI.Screens.settings_screen import (
    SETTINGS_SINGLE_PANE_MAX_WIDTH,
    SETTINGS_TOOLS_SINGLE_PANE_MAX_WIDTH,
)
from tldw_chatbook.UI.Screens.settings_tools_hub import ToolsHubPanel


class _StyledSettingsHarness(DestinationHarness):
    """DestinationHarness with the real application stylesheet bundle loaded."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


async def _wait_for_workbench(pilot, workbench: MCPWorkbench) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and (
        workbench.is_loading
        or workbench._reloading
        or not workbench.query("#mcp-perm-table")
    ):
        await pilot.pause(0.05)
    await pilot.pause()


def test_command_palette_copy_uses_history_not_audit():
    """F13: palette help copy matches the History mode chip label."""
    help_text = TabNavigationProvider.TAB_HELP_TEXT[TAB_MCP]
    assert "for servers, tools, permissions, and history" in help_text
    assert "and audit" not in help_text
    folded = [
        text
        for route, _cmd, text in TabNavigationProvider.FOLDED_ROUTE_COMMANDS
        if route == TAB_MCP
    ]
    assert folded == [help_text]


@pytest.mark.asyncio
async def test_profile_form_shows_http_sse_guidance_in_add_mode_only():
    """F9: Add local server (stdio) explains how to reach HTTP/SSE servers."""
    add_app = FormApp()
    async with add_app.run_test():
        note = str(add_app.query_one("#mcp-form-transport-note", Static).render())
        assert "Local profiles run stdio commands." in note
        assert "HTTP/SSE" in note
        assert "switch Source to Server" in note

    edit_app = FormApp(
        profile={
            "profile_id": "docs",
            "command": "npx",
            "args": [],
            "env_placeholders": {},
            "env_literals": {},
        }
    )
    async with edit_app.run_test():
        assert not list(edit_app.query("#mcp-form-transport-note"))


@pytest.mark.asyncio
async def test_tooltips_render_brackets_without_backslash_leak_or_markup_error():
    """F7: [mcp].enabled = false renders cleanly in both Tooltip and focus-help."""
    app = CanvasApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPServersMode)
        off_builtin = builtin_readiness(enabled=False)
        evil_snap = _snap(
            "local:evil",
            "[/bold]evil",
            state=ReadinessState.NEEDS_SETUP,
            reasons=(ReasonCode.AUTH_MISSING,),
            message="Needs setup.",
        )
        await canvas.update_overview([off_builtin, evil_snap])
        await pilot.pause()

        enable_btn = app.query_one("#mcp-builtin-enable", Button)
        callout_btn = app.query_one("#mcp-callout-0", Button)

        # SettingsScreen mirrors str(widget.tooltip) into markup=False Static.
        assert r"\[mcp]" not in str(enable_btn.tooltip)
        assert "[mcp].enabled = false" in str(enable_btn.tooltip)
        assert r"\[/bold]" not in str(callout_btn.tooltip)
        assert "[/bold]evil" in str(callout_btn.tooltip)

        # Textual hover Tooltip must also render literally without MarkupError.
        hover = Tooltip()
        await app.screen.mount(hover)
        hover.update(enable_btn.tooltip)
        assert "[mcp].enabled = false" in str(hover.render())
        hover.update(callout_btn.tooltip)
        assert "[/bold]evil" in str(hover.render())

        # Plain bracket-free tooltips stay plain str.
        plain = _callout_tooltip(_snap("local:web", "web"))
        assert plain == "Open web."


@pytest.mark.asyncio
async def test_audit_filter_bar_places_selects_side_by_side_when_wide():
    """F8: Audit filter bar uses a compact horizontal selects row when wide."""
    app = AuditModeAppWithBundledCSS()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        text_input = app.query_one("#mcp-audit-filter-text", Input)
        decision = app.query_one("#mcp-audit-filter-decision", Select)
        initiator = app.query_one("#mcp-audit-filter-initiator", Select)
        empty = app.query_one("#mcp-audit-empty")
        view = app.query_one("#mcp-audit-executions-view")

        assert text_input.region.bottom <= decision.region.y
        assert decision.region.y == initiator.region.y
        assert decision.region.right <= initiator.region.x
        assert empty.region.height > 0
        assert empty.region.y < view.region.bottom


@pytest.mark.asyncio
async def test_tools_mode_hides_empty_statuses_and_mentions_full_agent_tools():
    """F8/WF2-01: Tools mode reclaims empty status rows and surfaces Full agent tools."""
    app = ToolsModeApp()
    async with app.run_test(size=(120, 40)) as pilot:
        canvas = app.query_one(MCPToolsMode)
        canvas.update_local_config(enabled=True, workspace_root="", visible=True)
        await pilot.pause()

        assert canvas.query_one("#mcp-tools-local-config-status").display is False
        assert canvas.query_one("#mcp-tools-workspace-status").display is False
        help_text = str(canvas.query_one("#mcp-tools-local-config-help", Static).render())
        assert "Full agent tools" in help_text
        assert "Ask" in help_text

        canvas.set_local_config_status("Saved.", error=False)
        assert canvas.query_one("#mcp-tools-local-config-status").display is True
        canvas.set_local_config_status("", error=False)
        assert canvas.query_one("#mcp-tools-local-config-status").display is False


@pytest.mark.asyncio
@private_profile_test
async def test_settings_tools_layout_focus_shortcuts_and_permissions_scroll(
    request, tmp_path
):
    """F1, F3, F4, F8: Responsive layout at 120x40 & 80x24, 1-4 forwarding, focus, scroll."""
    assert SETTINGS_SINGLE_PANE_MAX_WIDTH == 70
    assert SETTINGS_TOOLS_SINGLE_PANE_MAX_WIDTH == 84

    app = _build_test_app()
    app.unified_mcp_service = PermissionsHubService(tmp_path / "mcp_permissions.json")
    host = _StyledSettingsHarness(app, "settings")

    async with host.run_test(size=(120, 40)) as pilot:
        settings = _active_destination_screen(host)
        await pilot.pause()

        # Overview keeps .settings-detail-holds at 120 cols.
        assert settings.active_category == SettingsCategoryId.OVERVIEW.value
        assert settings.query_one("#settings-detail-pane").has_class(
            "settings-detail-holds"
        )

        # Deep-link into Tools & MCP (same path as Ctrl+9 / Command Palette).
        settings.apply_navigation_context({"category": "tools"})
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = pane.query_one(MCPWorkbench)
        await _wait_for_workbench(pilot, workbench)

        # F3: Tools & MCP drops .settings-detail-holds immediately on switch.
        detail_pane = settings.query_one("#settings-detail-pane")
        assert not detail_pane.has_class("settings-detail-holds")
        assert detail_pane.region.width > 64

        # Honest purpose copy naming live Full agent tools status.
        purpose = pane.query_one("#tools-hub-purpose", Static)
        purpose_text = str(purpose.render())
        assert purpose_text == pane._purpose_text()
        assert "Full agent tools:" in purpose_text
        assert "Servers ▸ built-in ▸ Tool gates" in purpose_text
        assert "most people never need to change anything here" not in purpose_text

        # F4: Focus moved into ToolsHubPanel (not trapped on #nav-home).
        assert host.focused is not None
        assert getattr(host.focused, "id", None) != "nav-home"
        assert pane in host.focused.ancestors_with_self

        # F4: 1-4 mode keys work on SettingsScreen even when focus is outside the pane.
        settings.query_one("#settings-category-tools", Button).focus()
        await pilot.pause()
        await pilot.press("2")
        await pilot.pause()
        assert workbench.active_mode == "tools"

        await pilot.press("3")
        await pilot.pause()
        assert workbench.active_mode == "permissions"
        perm_mode = workbench.query_one(MCPPermissionsMode)
        assert perm_mode.scroll_y == 0

        await pilot.press("4")
        await pilot.pause()
        assert workbench.active_mode == "audit"
        audit_mode = workbench.query_one(MCPAuditMode)
        audit_empty = audit_mode.query_one("#mcp-audit-empty")
        assert audit_empty.region.height > 0
        assert audit_empty.region.y < audit_mode.query_one(
            "#mcp-audit-executions-view"
        ).region.bottom

        await pilot.press("1")
        await pilot.pause()
        assert workbench.active_mode == "servers"

        # F1: At 80x24 Tools & MCP uses single-pane width, hides purpose prose,
        # fits History chip inside 80 cols, and gives every table height > 0.
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        await pilot.wait_for_scheduled_animations()
        await pilot.pause()

        assert settings.query_one("#settings-workbench").has_class(
            "settings-workbench-single"
        )
        assert settings.query_one("#settings-detail-pane").region.width >= 76
        assert pane.query_one("#mcp-mode-audit", Button).region.right <= 80
        assert pane.query_one("#tools-hub-purpose").display is False
        assert settings.query_one("#settings-category-state-banner").region.height == 1

        servers_mode = workbench.query_one(MCPServersMode)
        if servers_mode.query_one("#mcp-servers-detail").display:
            servers_mode.query_one("#mcp-detail-back", Button).press()
            await pilot.pause()
        assert servers_mode.query_one("#mcp-add-server").region.height > 0
        assert servers_mode.query_one("#mcp-import-server").region.height > 0
        assert servers_mode.query_one("#mcp-servers-table", DataTable).region.height > 0

        await pilot.press("2")
        await pilot.pause()
        assert workbench.query_one("#mcp-tools-table", DataTable).region.height > 0

        await pilot.press("3")
        await pilot.pause()
        assert workbench.query_one("#mcp-perm-table", DataTable).region.height > 0

        # Switching back to Overview at 80x24 restores two-pane (threshold=70).
        settings._select_category(SettingsCategoryId.OVERVIEW.value)
        await host.workers.wait_for_complete()
        await pilot.pause()
        assert not settings.query_one("#settings-workbench").has_class(
            "settings-workbench-single"
        )


@pytest.mark.asyncio
async def test_audit_filter_bar_stacks_selects_below_narrow_threshold():
    """Narrow width (< 52) applies .mcp-audit-filters-stacked so selects stack cleanly."""
    app = AuditModeAppWithBundledCSS()
    async with app.run_test(size=(48, 40)) as pilot:
        await pilot.pause()
        selects_row = app.query_one("#mcp-audit-filter-selects")
        decision = app.query_one("#mcp-audit-filter-decision", Select)
        initiator = app.query_one("#mcp-audit-filter-initiator", Select)

        assert selects_row.has_class("mcp-audit-filters-stacked")
        assert decision.region.bottom <= initiator.region.y


@pytest.mark.asyncio
@private_profile_test
async def test_permissions_user_scroll_not_overridden_by_deferred_scroll_home(
    request, tmp_path
):
    """Deferred scroll_home respects user interaction instead of snapping back to y=0."""
    app = _build_test_app()
    app.unified_mcp_service = PermissionsHubService(tmp_path / "mcp_permissions.json")
    host = _StyledSettingsHarness(app, "settings")

    async with host.run_test(size=(120, 24)) as pilot:
        settings = _active_destination_screen(host)
        settings.apply_navigation_context({"category": "tools", "mode": "permissions"})
        await host.workers.wait_for_complete()
        await pilot.pause()
        pane = settings.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = pane.query_one(MCPWorkbench)
        await _wait_for_workbench(pilot, workbench)
        perm_mode = workbench.query_one(MCPPermissionsMode)

        # Schedule a pinned top focus, then simulate user scrolling/interacting before refresh.
        perm_mode.focus_matrix_keeping_top()
        perm_mode._release_top_pin()
        perm_mode.scroll_to(y=5, animate=False, immediate=True)
        await pilot.pause()

        assert perm_mode.scroll_y > 0
        # Direct call to the deferred helper is also a no-op once unpinned.
        perm_mode._scroll_home_if_pinned()
        assert perm_mode.scroll_y > 0

