"""TASK-48847: a Tools & MCP panel going away while it mounts must not raise.

Textual creates no children in a widget that is being removed, or in any widget
once the app is exiting, but still sends it ``Mount``. The panels' own mount
handlers and their stock ``Select`` controls then looked those children up, and
``NoMatches`` ended the app. Leaving the category quickly was enough.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widget import Widget

from Tests.UI.removal_window import hold_exit, until
from Tests.UI.test_mcp_workbench import FakeHubService
from tldw_chatbook.UI.MCP_Modules import mcp_inspector
from tldw_chatbook.UI.MCP_Modules.mcp_audit_mode import MCPAuditMode
from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import MCPPermissionsMode
from tldw_chatbook.UI.MCP_Modules.mcp_profile_form import (
    MCPImportPanel,
    MCPProfileForm,
)
from tldw_chatbook.UI.MCP_Modules.mcp_rail import MCPRail
from tldw_chatbook.UI.MCP_Modules.mcp_schema_form import MCPSchemaForm
from tldw_chatbook.UI.MCP_Modules.mcp_server_mutations import MCPServerMutationsPanel
from tldw_chatbook.UI.MCP_Modules.mcp_servers_mode import MCPServersMode
from tldw_chatbook.UI.MCP_Modules.mcp_tools_mode import MCPToolsMode
from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench

pytestmark = pytest.mark.bootstrap_profile

_ENUM_SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
}
_PANELS = {
    "rail": lambda: MCPRail(
        source="server",
        snapshots=[],
        selected_server_key=None,
        scope_options=[("Personal", "personal")],
        scope_value="personal",
        scope_ref_options=[],
        scope_ref_value=None,
    ),
    "servers": MCPServersMode,
    "tools": MCPToolsMode,
    "permissions": MCPPermissionsMode,
    "audit": MCPAuditMode,
    "inspector": mcp_inspector.MCPInspector,
    "profile_form": MCPProfileForm,
    "plugin_profile_form": lambda: MCPProfileForm(
        profile={"plugin_owner": {"name": "a-plugin"}}
    ),
    "import": MCPImportPanel,
    "server_mutations": MCPServerMutationsPanel,
    "schema_form": lambda: MCPSchemaForm(schema=_ENUM_SCHEMA),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("leaving", ("removed", "exiting"))
@pytest.mark.parametrize("name", _PANELS)
async def test_an_mcp_panel_leaving_while_it_mounts_does_not_raise(
    monkeypatch, name, leaving
):
    """Start the departure as each widget in the panel, in turn, first composes."""
    real_compose = Widget._compose
    panel: Widget | None = None
    composed = leave_at = 0

    async def compose_as_the_panel_leaves(widget):
        nonlocal composed
        if panel is not None and (widget is panel or widget in panel.query("*")):
            if composed == leave_at:
                if leaving == "removed":
                    panel.remove()
                else:
                    widget.app._exit = True  # What App.exit and TldwCli._shutdown set.
            composed += 1
        await real_compose(widget)

    # Its two Selects are in the Advanced section, which a fresh profile hides.
    monkeypatch.setattr(mcp_inspector, "get_cli_setting", lambda *_args: True)
    monkeypatch.setattr(Widget, "_compose", compose_as_the_panel_leaves)
    app = App()
    async with app.run_test() as pilot:
        while composed >= leave_at:
            panel, composed = _PANELS[name](), 0
            await app.screen.mount(panel)  # Until its Mount has been handled.
            await pilot.pause()
            assert app._exception is None, (leave_at, app._exception)
            app._exit = False  # Let the next round, and the teardown, run as usual.
            await panel.remove()
            leave_at += 1
    assert leave_at > 2, "no child of the panel composed"


@pytest.mark.asyncio
@pytest.mark.parametrize("leaving", ("removed", "exiting"))
@pytest.mark.parametrize("shown", (False, True), ids=("reveal", "hide"))
async def test_leaving_while_the_advanced_choice_saves_does_not_raise(
    monkeypatch, shown, leaving
):
    """The Advanced toggle finds its panel going away once the save returns."""
    saving, release = threading.Event(), threading.Event()

    def held_save(*_args):
        saving.set()
        release.wait(60)
        return True

    monkeypatch.setattr(mcp_inspector, "get_cli_setting", lambda *_args: shown)
    monkeypatch.setattr(mcp_inspector, "save_setting_to_cli_config", held_save)
    app, gone = App(), asyncio.Event()
    async with app.run_test():
        panel = mcp_inspector.MCPInspector()
        await app.screen.mount(panel)
        worker = panel.run_worker(panel._toggle_advanced(), exit_on_error=False)
        try:
            await until(saving.is_set, timeout=60)
            if leaving == "removed":
                hold_exit(panel.children[0], gone)
                panel.remove()
            else:
                app._exit = True
            release.set()
            await until(lambda: worker.is_finished, timeout=60)
            assert worker.error is None
        finally:
            release.set()
            gone.set()
            app._exit = False


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ("before", "during"))
async def test_quitting_as_the_test_tool_form_mounts_does_not_raise(monkeypatch, when):
    """The form's worker finds the app exiting before, or as, the form composes."""
    real_compose = Widget._compose

    async def compose_as_the_app_exits(widget):
        if widget.id == "mcp-inspector-test-panel":
            app._exit = True
        await real_compose(widget)

    app = App()
    async with app.run_test():
        panel = mcp_inspector.MCPInspector()
        await app.screen.mount(panel)
        panel._current_tool = SimpleNamespace(
            input_schema=_ENUM_SCHEMA, server_key="local:x", name="t", executable=True
        )
        monkeypatch.setattr(Widget, "_compose", compose_as_the_app_exits)
        app._exit = when == "before"
        worker = panel.run_worker(panel._mount_test_tool_panel(), exit_on_error=False)
        try:
            await until(lambda: worker.is_finished, timeout=60)
            assert app._exit and worker.error is None
        finally:
            app._exit = False


@pytest.mark.asyncio
@pytest.mark.parametrize("exiting", (True, False))
async def test_quitting_during_the_first_load_reports_no_failure(monkeypatch, exiting):
    """A load the app's exit cut short is not a failure to tell the user about."""
    app = App()
    app.unified_mcp_service = FakeHubService()
    notices = []
    async with app.run_test() as pilot:
        panel = MCPWorkbench(app_instance=app)
        await app.screen.mount(panel)
        await app.workers.wait_for_complete()
        await pilot.pause()

        async def cut_short():
            app._exit = exiting
            raise RuntimeError("no children")

        monkeypatch.setattr(panel, "_mount_deferred_canvases", cut_short)
        monkeypatch.setattr(app, "notify", lambda text, **_kw: notices.append(text))
        await panel._reload_guarded()
        app._exit = False
    assert bool(notices) is not exiting
