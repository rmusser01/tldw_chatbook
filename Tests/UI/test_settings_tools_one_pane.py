"""Settings ▸ Tools & MCP shows one pane at a time where its split does not fit.

TASK-47118 (ADR-240 amendment, owner decision 2026-12-17): at 100 columns and
below Settings shows the Tools & MCP category alone (TASK-38953's one-pane
mode), and when that still leaves the workbench under 12 rows its rail, canvas
and inspector show one at a time behind a pane strip. Every check reads the
real app's compositor: what is painted, not what the CSS says.
"""

import pytest
from textual.widgets import Button, DataTable, Select, Static, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_mcp_compact_readability import (
    _hub_workbench,
    _open,
    _paint,
    _settle,
)
from Tests.UI.test_mcp_workbench import (
    AuditFindingsHubService,
    AuditHubService,
    ToolTestHubService,
    _audit_record,
)
from Tests.UI.test_tool_profile_review_lifetime import _wait
from tldw_chatbook.config import save_setting_to_cli_config
from tldw_chatbook.UI.MCP_Modules.mcp_audit_mode import MCPAuditMode
from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector
from tldw_chatbook.UI.MCP_Modules.mcp_tools_mode import MCPToolsMode
from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCP_HUB_MODES

_PANES = ("rail", "canvas", "inspector")


def _painted_whole(app, widget):
    painted = app.screen._compositor.visible_widgets.get(widget)
    assert painted is not None, f"{widget.id} is not painted at {app.size}"
    region, clip = painted
    assert region.intersection(clip) == region, (widget.id, region, clip)
    return region


def _label_painted(app, button):
    region = _painted_whole(app, button)
    assert str(button.label) in _paint(app.screen, region), (button.id, region)


def _shown_panes(app, workbench):
    painted = app.screen._compositor.visible_widgets
    return [p for p in _PANES if workbench.query_one(f"#mcp-hub-{p}") in painted]


def _focus_is_painted(app):
    assert app.focused in app.screen._compositor.visible_widgets, app.focused


@pytest.mark.parametrize("size", [(80, 24), (100, 30)], ids=["80x24", "100x30"])
@private_profile_test
async def test_tools_opens_alone_with_whole_mode_chips_source_and_canvas(
    request, tmp_path, size
):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=size) as pilot:
        workbench = await _open(pilot, tmp_path / "permissions.json")
        screen = app.screen
        # Settings shows the category alone, with its way back to the list.
        assert screen.query_one("#settings-category-pane") not in (
            screen._compositor.visible_widgets
        )
        _label_painted(app, screen.query_one("#settings-single-pane-back", Button))
        for spec in MCP_HUB_MODES.values():
            chip = screen.query_one(f"#{spec['button_id']}", Button)
            chip.focus()
            await _settle(pilot)
            _label_painted(app, chip)
        table = workbench.query_one("#mcp-perm-table", DataTable)
        table.focus()
        await _settle(pilot)
        _painted_whole(app, table)
        # The canvas is not cut off at its right edge.
        _painted_whole(app, workbench.query_one("#mcp-hub-canvas"))
        source = workbench.query_one("#mcp-rail-source", Select)
        source.focus()
        await _settle(pilot)
        _painted_whole(app, source)
        # 80x24 leaves the workbench under 12 rows: one pane at a time.
        one = size == (80, 24)
        grid = workbench.query_one("#mcp-hub-grid")
        assert grid.has_class("mcp-one-pane") is one
        assert not grid.has_class("mcp-stacked")
        assert screen.query_one("#tools-hub-pane-strip").display is one
        assert _shown_panes(app, workbench) == (["rail"] if one else list(_PANES))
        if one:
            for pane in _PANES:
                _label_painted(app, screen.query_one(f"#tools-hub-pane-{pane}", Button))


@private_profile_test
async def test_one_pane_workbench_moves_between_panes_by_mouse_and_keyboard(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=(80, 24)) as pilot:
        await _wait(pilot, lambda: getattr(app, "_initial_screen_pushed", False))
        app.unified_mcp_service = ToolTestHubService()
        workbench = await _hub_workbench(pilot)
        await _wait(
            pilot,
            lambda: (
                not workbench.is_loading
                and not workbench._reloading
                and bool(workbench.query("#mcp-tools-table"))
            ),
        )
        await _settle(pilot)
        screen = app.screen
        assert _shown_panes(app, workbench) == ["canvas"]

        # Mouse: each pane chip shows its pane, and focus stays painted.
        for pane in ("rail", "inspector", "canvas"):
            await pilot.click(f"#tools-hub-pane-{pane}")
            await _settle(pilot)
            assert _shown_panes(app, workbench) == [pane]
            _focus_is_painted(app)

        # Keyboard: 2 opens Tools mode's list; Enter on a tool opens the
        # inspector with focus inside it, as choosing a category opens it.
        await pilot.press("2")
        await _settle(pilot)
        table = workbench.query_one("#mcp-tools-table", DataTable)
        await _wait(pilot, lambda: table.row_count > 0)
        table.focus()
        await _settle(pilot)
        assert _shown_panes(app, workbench) == ["canvas"]
        assert str(screen.query_one("#tools-hub-pane-canvas", Button).label) == "Tools"
        await pilot.press("enter")
        await _settle(pilot)
        inspector = workbench.query_one("#mcp-hub-inspector")
        assert _shown_panes(app, workbench) == ["inspector"]
        assert inspector in app.focused.ancestors_with_self
        _focus_is_painted(app)

        # Shift+Tab walks back through painted controls only, to the pane
        # strip; Enter on its Sources chip shows the rail.
        rail_chip = screen.query_one("#tools-hub-pane-rail", Button)
        for _ in range(40):
            if app.focused is rail_chip:
                break
            await pilot.press("shift+tab")
            await _settle(pilot)
            _focus_is_painted(app)
        assert app.focused is rail_chip
        await pilot.press("enter")
        await _settle(pilot)
        assert _shown_panes(app, workbench) == ["rail"]
        await pilot.press("tab", "tab", "tab")
        await _settle(pilot)
        assert workbench.query_one("#mcp-hub-rail") in app.focused.ancestors_with_self
        _focus_is_painted(app)

        # The category list is always one press away, and Tools reopens.
        back = screen.query_one("#settings-single-pane-back", Button)
        back.focus()
        await _settle(pilot)
        await pilot.press("enter")
        await _settle(pilot)
        assert app.focused is screen.query_one("#settings-category-tools", Button)
        _focus_is_painted(app)
        await pilot.press("enter")
        await _settle(pilot)
        assert app.focused is back
        _focus_is_painted(app)

        # Widening ends one pane at a time; focus on a pane chip moves to the
        # open mode's chip rather than staying on a hidden control.
        await pilot.click("#tools-hub-pane-inspector")
        await _settle(pilot)
        assert app.focused is screen.query_one("#tools-hub-pane-inspector")
        await pilot.resize_terminal(170, 48)
        await _settle(pilot)
        assert not workbench.query_one("#mcp-hub-grid").has_class("mcp-one-pane")
        assert _shown_panes(app, workbench) == list(_PANES)
        assert app.focused is screen.query_one("#mcp-mode-tools", Button)
        _focus_is_painted(app)


async def _open_hub(pilot, service):
    app = pilot.app
    await _wait(pilot, lambda: getattr(app, "_initial_screen_pushed", False))
    app.unified_mcp_service = service
    workbench = await _hub_workbench(pilot)
    await _wait(
        pilot,
        lambda: (
            not workbench.is_loading
            and not workbench._reloading
            and bool(workbench.query("#mcp-tools-table"))
        ),
    )
    await _settle(pilot)
    return workbench


async def _arrow_through(pilot, workbench, table):
    """Down walks the rows with the list still shown; returns the last row."""
    app = pilot.app
    table.focus()
    await _settle(pilot)
    assert table.row_count >= 3
    start = table.cursor_row
    for step in (1, 2):
        await pilot.press("down")
        await _settle(pilot)
        assert table.cursor_row == start + step
        assert app.focused is table
        assert _shown_panes(app, workbench) == ["canvas"]
        _focus_is_painted(app)
    return table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value


def _rendered(widget):
    return str(widget.render())


# TASK-47118 review I1: while one pane shows, a cursor move in a list must not
# open the inspector over that list; Enter (or a second click) opens the row.


@private_profile_test
async def test_one_pane_arrows_walk_the_tools_list_and_enter_opens_the_tool(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = await _open_hub(pilot, ToolTestHubService())
        await pilot.click("#mcp-mode-tools")
        await _settle(pilot)
        table = workbench.query_one("#mcp-tools-table", DataTable)
        await _wait(pilot, lambda: table.row_count >= 3)
        tool_id = await _arrow_through(pilot, workbench, table)
        await pilot.press("enter")
        await _settle(pilot)
        assert _shown_panes(app, workbench) == ["inspector"]
        inspector = workbench.query_one(MCPInspector)
        assert inspector._current_tool.name == str(tool_id).rsplit("::", 1)[-1]


@private_profile_test
async def test_one_pane_arrows_walk_history_and_enter_opens_the_execution(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    records = [
        _audit_record(tool_name=name) for name in ("fetch", "search", "list_notes")
    ]
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = await _open_hub(pilot, AuditHubService(records))
        await pilot.click("#mcp-mode-audit")
        await _settle(pilot)
        table = workbench.query_one("#mcp-audit-table", DataTable)
        await _wait(pilot, lambda: table.row_count >= 3)
        await _arrow_through(pilot, workbench, table)
        expected = table.get_row_at(table.cursor_row)[1].plain.rsplit("::", 1)[-1]
        await pilot.press("enter")
        await _settle(pilot)
        assert _shown_panes(app, workbench) == ["inspector"]
        name = workbench.query_one("#mcp-inspector-audit-name", Static)
        assert expected in _rendered(name)


@private_profile_test
async def test_one_pane_arrows_walk_findings_and_enter_opens_the_finding(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    findings = [
        {
            "severity": "high",
            "finding_type": f"finding_{n}",
            "object_kind": "path_scope",
            "object_id": str(n),
            "message": f"Needs review {n}",
            "remediation": "Remove it.",
        }
        for n in range(3)
    ]
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = await _open_hub(
            pilot, AuditFindingsHubService(findings_items=findings)
        )
        await pilot.click("#mcp-mode-audit")
        await _settle(pilot)
        await pilot.click("#mcp-audit-subview-findings")
        await _settle(pilot)
        table = workbench.query_one("#mcp-audit-findings-table", DataTable)
        await _wait(pilot, lambda: table.row_count >= 3)
        await _arrow_through(pilot, workbench, table)
        expected = table.get_row_at(table.cursor_row)[1].plain
        await pilot.press("enter")
        await _settle(pilot)
        assert _shown_panes(app, workbench) == ["inspector"]
        detail = workbench.query_one("#mcp-inspector-finding-type", Static)
        assert expected in _rendered(detail)


@private_profile_test
async def test_three_columns_still_select_the_highlighted_row(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=(100, 30)) as pilot:
        workbench = await _open_hub(pilot, ToolTestHubService())
        await pilot.click("#mcp-mode-tools")
        await _settle(pilot)
        table = workbench.query_one("#mcp-tools-table", DataTable)
        await _wait(pilot, lambda: table.row_count >= 3)
        assert _shown_panes(app, workbench) == list(_PANES)
        table.focus()
        await _settle(pilot)
        await pilot.press("down")
        await _settle(pilot)
        tool_id = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value
        inspector = workbench.query_one(MCPInspector)
        assert inspector._current_tool.name == str(tool_id).rsplit("::", 1)[-1]
        assert app.focused is table


# Review round 2: leaving one-pane mode gives the tables back their
# select-on-highlight, so the inspector follows the cursor again.


@private_profile_test
async def test_leaving_one_pane_restores_select_on_highlight(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = await _open_hub(pilot, ToolTestHubService())
        await pilot.click("#mcp-mode-tools")
        await _settle(pilot)
        table = workbench.query_one("#mcp-tools-table", DataTable)
        await _wait(pilot, lambda: table.row_count >= 3)
        assert _shown_panes(app, workbench) != list(_PANES)
        await pilot.resize_terminal(100, 30)
        await _settle(pilot)
        assert _shown_panes(app, workbench) == list(_PANES)
        table.focus()
        await _settle(pilot)
        await pilot.press("down")
        await _settle(pilot)
        tool_id = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value
        inspector = workbench.query_one(MCPInspector)
        assert inspector._current_tool is not None
        assert inspector._current_tool.name == str(tool_id).rsplit("::", 1)[-1]
        assert app.focused is table


# Review N1: only a selection the workbench showed changes the pane.


@private_profile_test
async def test_one_pane_ignores_selections_the_workbench_did_not_show(request):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    records = [_audit_record(tool_name="fetch")]
    async with app.run_test(size=(80, 24)) as pilot:
        workbench = await _open_hub(pilot, AuditHubService(records))
        await pilot.click("#mcp-mode-audit")
        await _settle(pilot)
        audit = workbench.query_one(MCPAuditMode)
        tools = workbench.query_one(MCPToolsMode)
        for owner, message in (
            (audit, MCPAuditMode.EntrySelected(0, _audit_record(tool_name="gone"))),
            (audit, MCPAuditMode.FindingSelected(99)),
            (tools, MCPToolsMode.ToolSelected("local:docs::gone")),
        ):
            owner.post_message(message)
            await _settle(pilot)
            assert _shown_panes(app, workbench) == ["canvas"], message


# Review I2, M2 and M4: wherever the inspector would be too short for the Test
# form's raw JSON editor, the panes show one at a time instead, and the editor
# and the raw result fit the one pane down to 80x22.


@private_profile_test
async def test_test_form_editor_run_and_result_paint_whole_from_80x22_to_120x50(
    request,
):
    save_setting_to_cli_config("splash_screen", "enabled", False)
    app = _build_test_app("home")
    async with app.run_test(size=(170, 48)) as pilot:
        service = ToolTestHubService()
        service.gate_state = "ask"
        workbench = await _open_hub(pilot, service)
        workbench.set_mode("tools")
        await _settle(pilot)
        table = workbench.query_one("#mcp-tools-table", DataTable)
        table.focus()
        table.move_cursor(row=table.get_row_index("local:docs::fetch"))
        await pilot.press("enter")
        await _settle(pilot)
        inspector = workbench.query_one(MCPInspector)
        inspector.query_one("#mcp-inspector-test-tool", Button).press()
        await _wait(pilot, lambda: bool(inspector.query("#mcp-inspector-test-form")))
        raw = inspector.query_one("#mcp-schema-raw", TextArea)
        run = inspector.query_one("#mcp-inspector-test-run", Button)
        grid = workbench.query_one("#mcp-hub-grid")
        # Every size is checked and every miss reported, so a control that
        # breaks one rule names exactly the sizes it breaks.
        misses = []

        async def check(size, controls):
            for control in controls:
                control.focus()
                await _settle(pilot)
                try:
                    assert app.focused is control
                    _painted_whole(app, control)
                except AssertionError as error:
                    misses.append((size, control.id, str(error)[:160]))

        for size, layout in (
            ((120, 30), "one"),
            ((127, 30), "one"),
            ((127, 46), "one"),
            ((127, 47), "stacked"),
            ((120, 50), "stacked"),
            ((100, 30), "columns"),
            ((80, 22), "one"),
        ):
            await pilot.resize_terminal(*size)
            await _settle(pilot)
            shown = (grid.has_class("mcp-one-pane"), grid.has_class("mcp-stacked"))
            if shown != (layout == "one", layout == "stacked"):
                misses.append((size, "layout", shown))
            await check(size, (raw, run))
        await pilot.resize_terminal(80, 24)
        await _settle(pilot)
        run.focus()
        await pilot.press("enter")
        await _wait(pilot, lambda: bool(service.test_calls))
        title = inspector.query_one("#mcp-inspector-test-result-raw CollapsibleTitle")
        title.focus()
        await pilot.press("enter")
        await _settle(pilot)
        result = inspector.query_one("#mcp-inspector-test-result-raw-scroll")
        for size in ((80, 24), (80, 22)):
            await pilot.resize_terminal(*size)
            await _settle(pilot)
            await check(size, (run, result))
        assert not misses, "\n".join(map(repr, misses))
