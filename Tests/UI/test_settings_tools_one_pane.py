"""Settings ▸ Tools & MCP shows one pane at a time where its split does not fit.

TASK-47118 (ADR-240 amendment, owner decision 2026-12-17): at 100 columns and
below Settings shows the Tools & MCP category alone (TASK-38953's one-pane
mode), and when that still leaves the workbench under 12 rows its rail, canvas
and inspector show one at a time behind a pane strip. Every check reads the
real app's compositor: what is painted, not what the CSS says.
"""

import pytest
from textual.widgets import Button, DataTable, Select

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_mcp_compact_readability import (
    _hub_workbench,
    _open,
    _paint,
    _settle,
)
from Tests.UI.test_mcp_workbench import ToolTestHubService
from Tests.UI.test_tool_profile_review_lifetime import _wait
from tldw_chatbook.config import save_setting_to_cli_config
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
