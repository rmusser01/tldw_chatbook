# Tests/UI/test_mcp_permissions_mode.py
from __future__ import annotations

from pathlib import Path

import pytest
from rich.text import Text
from textual.app import ComposeResult

from Tests.private_profile import private_profile_test

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, DataTable, Input, Select, Static

import tldw_chatbook
from tldw_chatbook.MCP.permission_store import EffectiveToolState
from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import (
    MCPPermissionsMode,
    PermissionProfileContext,
    PermRow,
    ToolPolicyProfileOption,
    _GATE_VS_PERMISSION_EXPLAINER,
    format_tool_state_label,
    state_text,
    tool_state_kind,
)

_CSS_ROOT = Path(tldw_chatbook.__file__).parent / "css"
_AGENTIC_TERMINAL_TCSS = _CSS_ROOT / "components" / "_agentic_terminal.tcss"
_BUNDLED_STYLESHEET = _CSS_ROOT / "tldw_cli_modular.tcss"


@pytest.mark.asyncio
@private_profile_test
async def test_matrix_events_capture_exact_profile_context(request):
    app = PermissionsModeApp()
    context = PermissionProfileContext("research", 4, "a" * 64, 2)
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="",
            profile_context=context,
        )
        await pilot.pause()
        messages: list[MCPPermissionsMode.StateCycleRequested] = []
        original_post_message = canvas.post_message
        canvas.post_message = messages.append
        try:
            canvas.action_cycle_state()
        finally:
            canvas.post_message = original_post_message
        assert messages[0].profile_context == context


@pytest.mark.asyncio
@private_profile_test
async def test_tool_policy_selector_marks_unavailable_profile_and_hides_no_rows(
    request,
):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        canvas.update_tool_policy_profiles(
            [
                ToolPolicyProfileOption("default", "local"),
                ToolPolicyProfileOption("broken", "local", False),
            ],
            selected_id="default",
        )
        await pilot.pause()
        selector = app.query_one("#mcp-perm-tool-profile", Select)
        labels = [str(label) for label, _value in selector._options]
        assert any("broken" in label and "unavailable" in label for label in labels)


@pytest.mark.asyncio
@private_profile_test
async def test_tool_policy_selector_renders_untrusted_profile_ids_as_plain_text(
    request,
):
    app = PermissionsModeApp()
    profile_id = "[bold]not markup[/bold]"
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        canvas.update_tool_policy_profiles(
            [ToolPolicyProfileOption(profile_id, "local")],
            selected_id=profile_id,
        )
        await pilot.pause()
        selector = app.query_one("#mcp-perm-tool-profile", Select)
        label, value = selector._options[0]
        assert isinstance(label, Text)
        assert label.plain == f"{profile_id} · local"
        assert value == profile_id


def _row(
    *,
    kind: str,
    server_key: str = "",
    server_label: str = "",
    tool_name: str | None = None,
    state_label: str = "Ask",
    tags_label: str = "—",
    cycle_current: str | None = None,
) -> PermRow:
    return PermRow(
        kind=kind,
        server_key=server_key,
        server_label=server_label,
        tool_name=tool_name,
        state_label=state_label,
        tags_label=tags_label,
        cycle_current=cycle_current,
    )


def _global_row(
    *, state_label: str = "Ask", cycle_current: str | None = "ask"
) -> PermRow:
    return _row(kind="global", state_label=state_label, cycle_current=cycle_current)


def _server_row(
    *,
    server_key: str,
    server_label: str,
    state_label: str = "Ask",
    cycle_current: str | None = None,
) -> PermRow:
    return _row(
        kind="server",
        server_key=server_key,
        server_label=server_label,
        state_label=state_label,
        cycle_current=cycle_current,
    )


def _tool_row(
    *,
    server_key: str,
    server_label: str,
    tool_name: str,
    state_label: str = "Ask",
    tags_label: str = "—",
    cycle_current: str | None = None,
) -> PermRow:
    return _row(
        kind="tool",
        server_key=server_key,
        server_label=server_label,
        tool_name=tool_name,
        state_label=state_label,
        tags_label=tags_label,
        cycle_current=cycle_current,
    )


class PermissionsModeApp(ConsolidatedCSSApp):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[object] = []

    def compose(self) -> ComposeResult:
        yield MCPPermissionsMode(id="mcp-mode-canvas-permissions")

    def on_mcp_permissions_mode_state_cycle_requested(self, event) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_kill_switch_toggled(self, event) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_suggestion_accept_requested(self, event) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_suggestion_dismiss_requested(self, event) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_suggestion_restore_requested(self, event) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_suggestion_dismissals_clear_requested(
        self, event
    ) -> None:
        self.events.append(event)

    def on_mcp_permissions_mode_row_selected(self, event) -> None:
        self.events.append(event)


def _row_texts(table: DataTable, row_index: int) -> list[str]:
    row = table.get_row_at(row_index)
    return [cell.plain if hasattr(cell, "plain") else str(cell) for cell in row]


# -- rendering ----------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_rows_render_in_given_order_with_pinned_row_keys(request):
    """The widget is render-only: it renders `PermRow`s in the exact order
    given (grouping/sorting is the workbench's job) but the ROW KEYS it
    assigns must follow the spec-verbatim formats: `__global__`,
    `__server__::<server_key>`, and a tool's `tool_id`
    (`<server_key>::<name>`).
    """
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(state_label="Ask", cycle_current="ask"),
            _server_row(
                server_key="local:docs", server_label="docs", state_label="Ask"
            ),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="fetch",
                state_label="Ask",
                tags_label="—",
            ),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                state_label="Allow •",
                tags_label="network",
            ),
            _server_row(
                server_key="local:notes", server_label="notes", state_label="Off •"
            ),
            _tool_row(
                server_key="local:notes",
                server_label="notes",
                tool_name="list_notes",
                state_label="Off •",
            ),
        ]
        await canvas.update_matrix(
            rows, kill_switch=False, preview="Global default: Ask."
        )
        await pilot.pause()

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 6

        # UX batch item 10: tool-row labels get a two-space indent under
        # their "Server default — X" row; the pinned global/server rows
        # themselves are never indented.
        assert _row_texts(table, 0) == ["Global default", "Ask", "—"]
        assert _row_texts(table, 1) == ["Server default — docs", "Ask", "—"]
        assert _row_texts(table, 2) == ["  fetch", "Ask", "—"]
        assert _row_texts(table, 3) == ["  search", "Allow •", "network"]
        assert _row_texts(table, 4) == ["Server default — notes", "Off •", "—"]
        assert _row_texts(table, 5) == ["  list_notes", "Off •", "—"]

        expected_keys = [
            "__global__",
            "__server__::local:docs",
            "local:docs::fetch",
            "local:docs::search",
            "__server__::local:notes",
            "local:notes::list_notes",
        ]
        for index, expected_key in enumerate(expected_keys):
            row_key, _ = table.coordinate_to_cell_key((index, 0))
            assert row_key.value == expected_key

        assert (
            str(app.query_one("#mcp-perm-preview", Static).renderable)
            == "Global default: Ask."
        )


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_skips_duplicate_row_keys_instead_of_crashing(request):
    """Minor 7 (DuplicateKey guard parity): two `PermRow`s sharing the same
    identity (same `_row_key()` -- here, two `tool` rows for the same
    `(server_key, tool_name)`) would raise Textual's `DuplicateKey` out of
    `table.add_row()` and crash every future resync of this canvas --
    `MCPToolsMode._apply_filter()` already guards the same crash-loop class
    with its own `seen_keys` skip. `update_matrix()` must render the FIRST
    occurrence and silently skip the rest, not raise.
    """
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                state_label="Ask",
            ),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                state_label="Allow •",
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 2
        # No row in this batch carries a tag -- Tags column omitted (item
        # 11); the surviving tool row is indented (item 10).
        assert _row_texts(table, 1) == ["  search", "Ask"]


@pytest.mark.asyncio
@private_profile_test
async def test_state_label_renders_verbatim_and_markup_safe(request):
    """`state_label` may embed a bullet/warning/flag marker already baked in
    by the workbench -- the widget must render it literally as plain `Text`,
    not parse it as Rich markup (a server label a user typed could otherwise
    inject styling)."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(
                server_key="local:[bold red]x",
                server_label="[bold red]x",
                state_label="Ask ⚠",
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        # No row in this batch carries a tag -- Tags column omitted (item 11).
        assert _row_texts(table, 1) == ["Server default — [bold red]x", "Ask ⚠"]


# -- kill switch ----------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_mount_alone_posts_no_kill_switch_event(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.events == []


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_sets_kill_switch_label_without_posting_a_toggle(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix([_global_row()], kill_switch=True, preview="")
        await pilot.pause()
        button = app.query_one("#mcp-perm-kill-switch", Button)
        assert str(button.label) == "Block all tool calls in chat: On ▸"
        assert app.events == []


@pytest.mark.asyncio
@private_profile_test
async def test_kill_switch_button_default_label_reads_off(request):
    app = PermissionsModeApp()
    async with app.run_test():
        button = app.query_one("#mcp-perm-kill-switch", Button)
        assert str(button.label) == "Block all tool calls in chat: Off ▸"


@pytest.mark.asyncio
@private_profile_test
async def test_kill_switch_scope_hint_states_built_in_blast_radius(request):
    """task-2242/task-32285: the kill switch's blast radius (it also
    disables the built-in tools, not just MCP-sourced ones) is stated
    persistently on a hint line under the toggle -- not hidden in a
    tooltip. Pinned exactly (task-32285): the old copy named only
    "calculator, date/time" -- the switch's real reach is every chat tool
    call, including the file/note built-ins and local workspace tools
    (`BuiltinToolGate._kill_switch()` and `LocalToolProvider`'s own kill-
    switch check share the same `service.get_kill_switch()` read this
    button drives), so the hint now names that too."""
    app = PermissionsModeApp()
    async with app.run_test():
        hint = app.query_one("#mcp-perm-kill-switch-hint", Static)
        text = str(hint.renderable)
        assert text == (
            "Also blocks the app's own built-in tools (calculator, "
            "date/time, file and note tools)."
        )


@pytest.mark.asyncio
@private_profile_test
async def test_gate_vs_permission_explainer_renders_at_top_of_mode(request):
    """task-35154 (spec amendment A7 item 2): users flip a tool gate in
    Servers, watch this matrix not change, and conclude it is broken --
    because the two layers do different jobs. The mode must open with ONE
    plain-language sentence stating the split: a tool whose Servers gate is
    off does not exist for Console agents, so its Allow/Ask/Off here
    governs nothing. Pinned verbatim (same discipline as the kill-switch
    hint above); it renders as the canvas's FIRST child, above the
    profile selector, so it is read before the matrix."""
    app = PermissionsModeApp()
    async with app.run_test():
        canvas = app.query_one(MCPPermissionsMode)
        explainer = app.query_one("#mcp-perm-explainer", Static)
        assert str(explainer.renderable) == _GATE_VS_PERMISSION_EXPLAINER
        assert canvas.children[0] is explainer


@pytest.mark.asyncio
@private_profile_test
async def test_user_press_posts_kill_switch_toggled_exactly_once(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix([_global_row()], kill_switch=False, preview="")
        await pilot.pause()
        await pilot.click("#mcp-perm-kill-switch")
        await pilot.pause()
        assert len(app.events) == 1
        event = app.events[0]
        assert isinstance(event, MCPPermissionsMode.KillSwitchToggled)
        assert event.value is True


@pytest.mark.asyncio
@private_profile_test
async def test_user_press_toggles_off_when_currently_on(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix([_global_row()], kill_switch=True, preview="")
        await pilot.pause()
        await pilot.click("#mcp-perm-kill-switch")
        await pilot.pause()
        assert len(app.events) == 1
        event = app.events[0]
        assert isinstance(event, MCPPermissionsMode.KillSwitchToggled)
        assert event.value is False


# -- Space cycling ----------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_space_on_tool_row_posts_next_state_per_cycle_helper(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(server_key="local:docs", server_label="docs"),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                cycle_current=None,
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=2)
        await pilot.press("space")
        await pilot.pause()

        assert len(app.events) == 1
        event = app.events[0]
        assert isinstance(event, MCPPermissionsMode.StateCycleRequested)
        assert event.row_kind == "tool"
        assert event.server_key == "local:docs"
        assert event.tool_name == "search"
        # Wave B: cycle_ui_state(None) == "ask" (Allow is a deliberate
        # second press, never the first stop from Inherit)
        assert event.new_state == "ask"


@pytest.mark.asyncio
@private_profile_test
async def test_space_on_server_row_allows_cycling_back_to_inherit(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(
                server_key="local:docs", server_label="docs", cycle_current="deny"
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=1)
        await pilot.press("space")
        await pilot.pause()

        assert len(app.events) == 1
        event = app.events[0]
        assert event.row_kind == "server"
        assert event.server_key == "local:docs"
        assert event.tool_name is None
        # cycle_ui_state("deny") == None (Inherit)
        assert event.new_state is None


@pytest.mark.asyncio
@private_profile_test
async def test_space_on_global_row_never_posts_none(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row(state_label="Off", cycle_current="deny")],
            kill_switch=False,
            preview="",
        )
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=0)
        await pilot.press("space")
        await pilot.pause()

        assert len(app.events) == 1
        event = app.events[0]
        assert event.row_kind == "global"
        assert event.new_state is not None
        # cycle_global("deny") == "allow"
        assert event.new_state == "allow"


@pytest.mark.asyncio
@private_profile_test
async def test_space_with_no_rows_is_a_noop(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        await pilot.press("space")
        await pilot.pause()
        assert app.events == []


# -- Task 7: row selection ----------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_enter_on_tool_row_posts_row_selected_with_tool_fields(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(server_key="local:docs", server_label="docs"),
            _tool_row(server_key="local:docs", server_label="docs", tool_name="search"),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=2)
        await pilot.press("enter")
        await pilot.pause()

        events = [
            e for e in app.events if isinstance(e, MCPPermissionsMode.RowSelected)
        ]
        assert len(events) == 1
        assert events[0].row_kind == "tool"
        assert events[0].server_key == "local:docs"
        assert events[0].tool_name == "search"


@pytest.mark.asyncio
@private_profile_test
async def test_enter_on_global_row_posts_row_selected_with_no_tool_name(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix([_global_row()], kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=0)
        await pilot.press("enter")
        await pilot.pause()

        events = [
            e for e in app.events if isinstance(e, MCPPermissionsMode.RowSelected)
        ]
        assert len(events) == 1
        assert events[0].row_kind == "global"
        assert events[0].tool_name is None


@pytest.mark.asyncio
@private_profile_test
async def test_enter_on_server_row_posts_row_selected_with_no_tool_name(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(server_key="local:docs", server_label="docs"),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=1)
        await pilot.press("enter")
        await pilot.pause()

        events = [
            e for e in app.events if isinstance(e, MCPPermissionsMode.RowSelected)
        ]
        assert len(events) == 1
        assert events[0].row_kind == "server"
        assert events[0].server_key == "local:docs"
        assert events[0].tool_name is None


# -- T7 (MCP Hub Phase 5): select_tool_row() external-drill entry point -----


@pytest.mark.asyncio
@private_profile_test
async def test_select_tool_row_moves_cursor_to_matching_tool_row(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(server_key="local:docs", server_label="docs"),
            _tool_row(server_key="local:docs", server_label="docs", tool_name="fetch"),
            _tool_row(server_key="local:docs", server_label="docs", tool_name="search"),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()

        found = canvas.select_tool_row("local:docs", "search")
        await pilot.pause()
        assert found is True
        table = app.query_one("#mcp-perm-table", DataTable)
        row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
        assert row_key.value == "local:docs::search"


@pytest.mark.asyncio
@private_profile_test
async def test_select_tool_row_returns_false_for_tool_not_in_matrix(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix([_global_row()], kill_switch=False, preview="")
        await pilot.pause()
        found = canvas.select_tool_row("local:docs", "gone")
        assert found is False


# -- preview ----------------------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_preview_text_renders_verbatim(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        preview = "docs-server: 2 allow · 1 ask · 1 off — global default: ask"
        await canvas.update_matrix([_global_row()], kill_switch=False, preview=preview)
        await pilot.pause()
        assert str(app.query_one("#mcp-perm-preview", Static).renderable) == preview


# -- Task 3 (MCP Hub Phase 6): mutation echo ---------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_without_echo_renders_preview_unprefixed(request):
    """`echo` defaults to `None` -- every pre-Task-3 `update_matrix()` call
    site (every full `_sync_children()` pass) must render the preview
    unchanged, exactly as before this parameter existed."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        preview = "global default: ask"
        await canvas.update_matrix([_global_row()], kill_switch=False, preview=preview)
        await pilot.pause()
        assert str(app.query_one("#mcp-perm-preview", Static).renderable) == preview


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_with_echo_prefixes_preview(request):
    """A standalone mutation resync (Space-cycle/kill-switch/re-allow) passes
    `echo` -- the workbench's own transient "{tool_name} → {ui_label} · "
    (or kill-switch) copy -- and it is prepended verbatim to the preview
    sentence, with no separator of its own (the echo string already carries
    its trailing " · ")."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        preview = "global default: ask"
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview=preview,
            echo="search → Allow · ",
        )
        await pilot.pause()
        assert (
            str(app.query_one("#mcp-perm-preview", Static).renderable)
            == "search → Allow · global default: ask"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_echo_none_clears_a_previously_shown_echo(request):
    """The NEXT `update_matrix()` call that passes `echo=None` (a full
    resync that isn't itself a standalone mutation resync) must clear
    whatever transient echo a previous call rendered -- no separate "clear"
    call, just the natural next render."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="global default: ask",
            echo="search → Allow · ",
        )
        await pilot.pause()
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="global default: ask",
            echo=None,
        )
        await pilot.pause()
        assert (
            str(app.query_one("#mcp-perm-preview", Static).renderable)
            == "global default: ask"
        )


# -- UX batch item 4: marker legend ------------------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_legend_line_renders_fixed_marker_key(request):
    """The legend is a fixed, dimmed hint line -- not derived from any
    `PermRow`/preview text -- explaining the matrix's own State-column
    glyphs and giving Space-cycling minimal discoverability."""
    app = PermissionsModeApp()
    async with app.run_test():
        legend = str(app.query_one("#mcp-perm-legend", Static).renderable)
        assert legend == (
            "• override · ⚠ definition changed · ⚑ high-risk floor · "
            "⛨ one-way door · "
            "≡ exact-input allows · "
            "(session) approved until Chatbook exits · "
            "Space cycles Inherit → Ask → Allow → Off"
        )


# -- task-3240: gate-off breadcrumb appended to the legend -------------------


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_appends_gate_breadcrumb_to_the_legend(request):
    """PRIMARY discoverability breadcrumb (task-3240): when the workbench
    passes a non-None `gate_breadcrumb`, it renders as a second line under
    the fixed `_LEGEND_TEXT` -- the legend itself must stay intact so the
    marker key it already teaches is never lost."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="",
            gate_breadcrumb="3 tool gate(s) are off — enable them in the "
            "built-in server's detail (Servers mode).",
        )
        await pilot.pause()
        legend = str(app.query_one("#mcp-perm-legend", Static).renderable)
        assert "• override" in legend  # base legend text survives
        assert "3 tool gate(s) are off" in legend


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_with_no_gate_breadcrumb_shows_bare_legend(request):
    """`gate_breadcrumb=None` (the default -- every gate is on) must render
    exactly the bare legend, and a later call must be how a previously
    shown breadcrumb clears (mirrors `echo`'s own "next render clears"
    contract)."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row()], kill_switch=False, preview="", gate_breadcrumb="2 off"
        )
        await pilot.pause()
        await canvas.update_matrix([_global_row()], kill_switch=False, preview="")
        await pilot.pause()
        legend = str(app.query_one("#mcp-perm-legend", Static).renderable)
        assert legend == (
            "• override · ⚠ definition changed · ⚑ high-risk floor · "
            "⛨ one-way door · "
            "≡ exact-input allows · "
            "(session) approved until Chatbook exits · "
            "Space cycles Inherit → Ask → Allow → Off"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_legend_and_breadcrumb_are_fully_readable_at_100_columns(request):
    """task-32285: live evidence at 250x50 showed the legend + gate
    breadcrumb clipping mid-sentence ("... in Tools mode; other" then the
    pane border). Both `#mcp-perm-legend` and `#mcp-perm-kill-switch-hint`
    are `height: auto` (mcp_permissions_mode.py's own `BUNDLED_CSS`) --
    this exercises that under the REAL bundled stylesheet
    (`PermissionsModeAppWithBundledCSS`, mirrors
    `test_matrix_and_kill_switch_have_nonzero_geometry_with_bundled_css`
    just above), so a bundle-tier rule that outranks the widget's own
    DEFAULT_CSS regardless of specificity (see that test's own docstring
    for why the two tiers must both be checked) cannot silently re-cap
    either Static back to one line."""
    app = PermissionsModeAppWithBundledCSS()
    async with app.run_test(size=(100, 50)) as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        breadcrumb = (
            "3 tool gate(s) are off. Configure the workspace, web, and "
            "Watchlists master switch in Tools mode; other registration "
            "gates are under Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ "
            "Tool gates."
        )
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="global default: ask",
            gate_breadcrumb=breadcrumb,
        )
        await pilot.pause()

        legend = app.query_one("#mcp-perm-legend", Static)
        # At 100 columns each line (161 and 194 chars) needs its own wrap,
        # so a correctly-sized Static is at least 2 lines tall -- a
        # height-1 cap would silently truncate mid-sentence instead.
        assert legend.size.height >= 2, (
            f"legend collapsed to height {legend.size.height} at 100 columns "
            "-- text is being clipped, not wrapped"
        )
        rendered = str(legend.renderable)
        # TASK-36387, rewritten on purpose: MCP is a Settings category.
        assert rendered.endswith(
            "are under Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates."
        )


# -- UX batch item 11: adaptive Tags column ----------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_tags_column_omitted_when_no_row_has_tags(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _tool_row(server_key="local:docs", server_label="docs", tool_name="search"),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        columns = [str(col.label) for col in table.ordered_columns]
        assert columns == ["Tool", "State"]


@pytest.mark.asyncio
@private_profile_test
async def test_tags_column_shown_when_any_row_has_tags(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                tags_label="network",
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        columns = [str(col.label) for col in table.ordered_columns]
        assert columns == ["Tool", "State", "Tags"]


# -- T8: shared state-label rendering helper -----------------------------


@private_profile_test
def test_format_tool_state_label_marker_precedence(request):
    """Module-level helper (imported by `MCPWorkbench._tool_state_label` in
    mcp_workbench.py and by `MCPToolsMode`'s own State column) -- pinned
    directly here, independent of how a real `EffectiveToolState` gets
    constructed. Mirrors `test_tool_state_label_marker_precedence` in
    test_mcp_workbench.py, which pins the same behavior through the
    workbench's delegating staticmethod."""
    from tldw_chatbook.MCP.permission_store import EffectiveToolState

    assert (
        format_tool_state_label(
            EffectiveToolState(state="allow", origin="tool_override")
        )
        == "Allow •"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="ask", origin="server_default")
        )
        == "Ask"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="ask", origin="global_default")
        )
        == "Ask"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="ask", origin="tool_override", config_changed=True)
        )
        == "Ask ⚠"
    )
    assert (
        format_tool_state_label(
            EffectiveToolState(state="ask", origin="server_default", risk_floored=True)
        )
        == "Ask ⚑"
    )


@private_profile_test
def test_format_tool_state_label_gate_error_reads_unknown_not_off(request):
    """task-2870: a gate_error row (resolver raised; fail-closed deny) must
    render "Unknown" in the matrix/State column, never "Off" -- and bare,
    with no origin marker (gate_error is synthesized, never an explicit
    override). The severity treatment is unchanged on purpose:
    `tool_state_kind()` still buckets the fail-closed deny as "error",
    because the EFFECT (blocked, don't trust it) is true -- only the
    causal label lied."""
    from tldw_chatbook.MCP.permission_store import EffectiveToolState

    gate_error = EffectiveToolState(state="deny", origin="gate_error")
    assert format_tool_state_label(gate_error) == "Unknown"
    assert tool_state_kind(gate_error) == "error"
    # A genuine deny keeps its honest "Off" on the same surface.
    assert (
        format_tool_state_label(
            EffectiveToolState(state="deny", origin="tool_override")
        )
        == "Off •"
    )


# -- T8: server-source governance listing (read-only) ---------------------


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_renders_pointer_and_profile_names(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles(
            [
                {"name": "Docs writers", "id": "prof-1"},
                {"label": "Analysts", "profile_id": "prof-2"},
            ]
        )
        await pilot.pause()

        section = app.query_one("#mcp-perm-server-profiles")
        assert section.display is True

        pointer = str(
            app.query_one("#mcp-perm-server-profiles-pointer", Static).renderable
        )
        assert pointer == (
            "Server-side profiles are managed in the tldw_server webui. The "
            "matrix above is chatbook's client-side gate and still applies."
        )

        rows = [str(s.renderable) for s in app.query(".mcp-perm-server-profile-row")]
        assert rows == ["Docs writers (prof-1)", "Analysts (prof-2)"]


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_none_leaves_section_absent(request):
    """Local/builtin sources (or a guarded fetch failure) pass `None` --
    the section is entirely absent, not merely hidden."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles(None)
        await pilot.pause()
        assert len(app.query("#mcp-perm-server-profiles")) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_empty_list_still_shows_pointer_with_no_rows(
    request,
):
    """Server source, fetch succeeded, zero profiles configured -- a
    distinct case from `None`: the section (and its pointer text) still
    renders, just with no profile rows."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles([])
        await pilot.pause()
        assert len(app.query("#mcp-perm-server-profiles")) == 1
        assert len(app.query(".mcp-perm-server-profile-row")) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_defensive_reads_handle_missing_and_malformed_entries(
    request,
):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles(
            [
                {"name": "Only a name"},
                {"id": "prof-only-id"},
                {},
                "not-a-dict",
                42,
            ]
        )
        await pilot.pause()
        rows = [str(s.renderable) for s in app.query(".mcp-perm-server-profile-row")]
        # Non-dict entries are skipped entirely, mirroring
        # `server_tools_from_inventory()`'s own defensive style.
        assert rows == ["Only a name", "prof-only-id", "Unnamed profile"]


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_transitions_from_present_to_absent(request):
    """A source switch (server -> local) must tear the whole section back
    down, not just clear its rows -- `update_server_profiles(None)` after a
    populated call removes the section entirely."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles([{"name": "Docs writers", "id": "prof-1"}])
        await pilot.pause()
        assert len(app.query("#mcp-perm-server-profiles")) == 1

        await canvas.update_server_profiles(None)
        await pilot.pause()
        assert len(app.query("#mcp-perm-server-profiles")) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_update_server_profiles_markup_safe(request):
    """Raw profile name/id text must render literally, not parsed as Rich
    markup -- same rationale as `test_state_label_renders_verbatim_and_
    markup_safe` above (a server-supplied name could otherwise inject
    styling)."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_server_profiles([{"name": "[bold red]x", "id": "p1"}])
        await pilot.pause()
        rows = [str(s.renderable) for s in app.query(".mcp-perm-server-profile-row")]
        assert rows == ["[bold red]x (p1)"]


# -- T9: bundle-parity (dual-layer CSS) -----------------------------------


@private_profile_test
def test_perm_table_height_rule_pinned_in_bundle_source_and_bundle(request) -> None:
    """`MCPPermissionsMode.BUNDLED_CSS` gives `#mcp-perm-table` the same
    `height: auto; max-height: 70%;` discipline T7 (P3 UX batch) gave
    `#mcp-tools-table`/`#mcp-servers-table` -- so it hugs its own row count
    instead of ballooning to fill the canvas and stranding the
    policy-preview strip below it. Pins the matching token-backed bundle copy
    (added in lockstep, T9) in both the bundle-source file and the
    generated bundle (`tldw_cli_modular.tcss`) -- the latter also proves
    `build_css.py` was re-run after the source edit, mirroring
    `test_tools_table_height_rule_pinned_in_bundle_source_and_bundle` in
    test_mcp_tools_mode.py and `test_servers_table_height_rule_pinned_in_
    bundle_source_and_bundle` in test_mcp_servers_mode.py."""
    agentic_terminal = _AGENTIC_TERMINAL_TCSS.read_text(encoding="utf-8")
    bundled_stylesheet = _BUNDLED_STYLESHEET.read_text(encoding="utf-8")
    variables = (_CSS_ROOT / "core" / "_variables.tcss").read_text(encoding="utf-8")
    table_cap = "$ds-agentic-mcp-table-cap: 70%;"
    assert table_cap in variables
    assert table_cap in bundled_stylesheet

    for text, label in (
        (agentic_terminal, "_agentic_terminal.tcss"),
        (bundled_stylesheet, "tldw_cli_modular.tcss"),
    ):
        selector = "#mcp-perm-table {"
        start = text.find(selector)
        assert start != -1, f"{label} is missing {selector!r}"
        end = text.find("}", start)
        block = text[start:end]
        assert "height: auto;" in block, (
            f"{label}'s {selector!r} block is missing 'height: auto;'"
        )
        assert "max-height: $ds-agentic-mcp-table-cap;" in block, (
            f"{label}'s {selector!r} block is missing its table-cap token"
        )


@private_profile_test
def test_perm_preview_height_rule_pinned_in_bundle_source_and_bundle(request) -> None:
    """`MCPPermissionsMode.BUNDLED_CSS` gives `#mcp-perm-preview`
    `height: auto;` so the policy-preview Static hugs its own (one- or
    two-sentence) content instead of competing with the matrix table above
    for the canvas's remaining space. Pins the matching bundle-layer copy
    (T9) in both layers -- same rationale as `test_perm_table_height_rule_
    pinned_in_bundle_source_and_bundle` above."""
    agentic_terminal = _AGENTIC_TERMINAL_TCSS.read_text(encoding="utf-8")
    bundled_stylesheet = _BUNDLED_STYLESHEET.read_text(encoding="utf-8")

    for text, label in (
        (agentic_terminal, "_agentic_terminal.tcss"),
        (bundled_stylesheet, "tldw_cli_modular.tcss"),
    ):
        selector = "#mcp-perm-preview {"
        start = text.find(selector)
        assert start != -1, f"{label} is missing {selector!r}"
        end = text.find("}", start)
        block = text[start:end]
        assert "height: auto;" in block, (
            f"{label}'s {selector!r} block is missing 'height: auto;'"
        )


# UX batch items 2+3: the kill-switch Checkbox is gone -- the whole
# defensive-bundle-rule class `test_kill_switch_height_rule_pinned_in_
# bundle_source_and_bundle` existed for (a bare, unscoped `Checkbox {
# height: 2; }` rule elsewhere in the bundle clobbering a compact
# Checkbox's own focus-border DEFAULT_CSS) is moot for a Button, which
# needs no such floor -- the rule itself was removed from
# `_agentic_terminal.tcss`, so this pinned-bundle test is retired along
# with it rather than repointed at a Button that doesn't need the guard.


# -- real bundled CSS (Phase 3 lesson: DEFAULT_CSS alone can still collapse
# to 0x0 under the real app stylesheet's global widget rules) ---------------


class PermissionsModeAppWithBundledCSS(ConsolidatedCSSApp):
    """Mirrors `ToolsModeAppWithBundledCSS` (test_mcp_tools_mode.py) --
    loads the real generated bundle as CSS_PATH so the matrix table and
    kill-switch row contest their actual CSS priority battle exactly as
    they do in the live app."""

    CSS_PATH = str(_BUNDLED_STYLESHEET)

    def compose(self) -> ComposeResult:
        yield MCPPermissionsMode(id="mcp-mode-canvas-permissions")


@pytest.mark.asyncio
@private_profile_test
async def test_matrix_and_kill_switch_have_nonzero_geometry_with_bundled_css(request):
    app = PermissionsModeAppWithBundledCSS()
    async with app.run_test(size=(120, 40)) as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(),
            _server_row(server_key="local:docs", server_label="docs"),
            _tool_row(server_key="local:docs", server_label="docs", tool_name="search"),
        ]
        await canvas.update_matrix(
            rows, kill_switch=True, preview="Global default: Ask."
        )
        await pilot.pause()

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.size.width > 0, (
            "matrix table collapsed to zero width under bundled CSS"
        )
        assert table.size.height > 0, (
            "matrix table collapsed to zero height under bundled CSS"
        )

        # UX batch items 2+3: the kill switch is now a Button, not a
        # Checkbox -- it needs no `min-height: 3` floor (the defect class
        # T6/T9 defended against was specific to a compact Checkbox's own
        # focus-border redraw), so this only checks ordinary non-zero
        # geometry, same shape as every other Button check in this suite.
        kill_button = app.query_one("#mcp-perm-kill-switch", Button)
        assert kill_button.size.width > 0, (
            "kill-switch button collapsed to zero width under bundled CSS"
        )
        assert kill_button.size.height > 0, (
            "kill-switch button collapsed to zero height under bundled CSS"
        )

        # T8's server-source governance listing is its own dedicated slot
        # (`#mcp-perm-server-profiles-slot`, `height: auto; min-height: 0;`)
        # -- exercise it under the real bundle too, same rationale as the
        # matrix table/kill-switch checks above (Phase 3 lesson: DEFAULT_CSS
        # alone can still collapse to 0x0 once the bundle's global widget
        # rules are also in play).
        await canvas.update_server_profiles([{"name": "Docs writers", "id": "prof-1"}])
        await pilot.pause()

        section = app.query_one("#mcp-perm-server-profiles")
        assert section.size.width > 0, (
            "server-profiles section collapsed to zero width under bundled CSS"
        )
        assert section.size.height > 0, (
            "server-profiles section collapsed to zero height under bundled CSS"
        )

        pointer = app.query_one("#mcp-perm-server-profiles-pointer", Static)
        assert pointer.size.width > 0, (
            "server-profiles pointer collapsed to zero width under bundled CSS"
        )
        assert pointer.size.height > 0, (
            "server-profiles pointer collapsed to zero height under bundled CSS"
        )
        # Re-check after the server-profiles mount above.
        assert kill_button.size.height > 0, (
            "kill-switch button collapsed to zero height under bundled CSS after the "
            "server-profiles mount"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_filter_text_input_has_nonzero_geometry_with_bundled_css(request):
    """Task 6 (MCP Hub Phase 6) dual-layer CSS audit: `#mcp-perm-filter-
    text`'s own DEFAULT_CSS comment (Task 4) explicitly deferred verifying
    it against the REAL bundled stylesheet to this task ("T6 note") rather
    than assuming Input's own sane defaults survive the bundle's global
    widget rules -- same Phase 3 lesson as the matrix table/kill-switch
    checks above. No bare `Input { width/height: ... }` rule exists
    anywhere in the bundle (grepped) to contest it, and this test confirms
    that empirically rather than by inspection: a non-zero, single-line-
    bordered (height 3) box, not a 0x0 collapse. No bundle-layer rule was
    added for it -- this test is the verification T4 asked for, not a fix."""
    app = PermissionsModeAppWithBundledCSS()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        filter_input = app.query_one("#mcp-perm-filter-text", Input)
        assert filter_input.size.width > 0, (
            "filter Input collapsed to zero width under bundled CSS"
        )
        assert filter_input.size.height > 0, (
            "filter Input collapsed to zero height under bundled CSS"
        )
        # The single-line bordered box Input's own DEFAULT_CSS/comment
        # promises (region includes the border, hence 3 not 1).
        assert filter_input.region.height == 3, (
            f"expected the bordered single-line Input's 3-row region, got "
            f"{filter_input.region.height}"
        )


# -- Task 1 (MCP Hub Phase 6): semantic state colors ------------------------


@private_profile_test
def test_state_text_styles_each_kind_and_falls_back_safely(request):
    """`state_text()`'s own contract: a concrete, kind-specific Rich style,
    verbatim label text (no markup parsing), and a safe fallback (no style
    at all, not a crash) for an unrecognized kind."""
    assert state_text("Allow", "ready").style == "green"
    assert state_text("Ask", "warning").style == "yellow"
    assert state_text("Off", "error").style == "red"
    assert state_text("Checking", "info").style == "cyan"
    assert state_text("—", "muted").style == "dim"
    assert state_text("Allow", "not-a-real-kind").style == ""
    # Markup-unsafe input must render literally, exactly like every other
    # `Text(...)` cell in this canvas family (see
    # `test_state_label_renders_verbatim_and_markup_safe` above) -- the
    # style parameter does not change that discipline.
    unsafe = state_text("[bold red]x[/bold red]", "ready")
    assert unsafe.plain == "[bold red]x[/bold red]"


@private_profile_test
def test_tool_state_kind_maps_allow_ask_deny_to_ready_warning_error(request):
    """`tool_state_kind()` keys purely off `EffectiveToolState.state` --
    `config_changed`/`risk_floored` both already resolve `state` to `"ask"`
    themselves (see `permission_store.resolve_effective_state()`), so a
    downgraded verdict still lands on `warning`, matching its `ui_label`
    ("Ask ⚠"/"Ask ⚑")."""
    assert (
        tool_state_kind(EffectiveToolState(state="allow", origin="tool_override"))
        == "ready"
    )
    assert (
        tool_state_kind(EffectiveToolState(state="ask", origin="global_default"))
        == "warning"
    )
    assert (
        tool_state_kind(EffectiveToolState(state="deny", origin="tool_override"))
        == "error"
    )
    assert (
        tool_state_kind(
            EffectiveToolState(state="ask", origin="tool_override", config_changed=True)
        )
        == "warning"
    )
    assert (
        tool_state_kind(
            EffectiveToolState(state="ask", origin="server_default", risk_floored=True)
        )
        == "warning"
    )


@pytest.mark.asyncio
@private_profile_test
async def test_state_column_cells_carry_semantic_color_by_resolved_word(request):
    """The matrix's State cell is now colored by the resolved verdict its
    own leading word names -- Allow -> ready/green, Ask -> warning/amber,
    Off -> error/red -- regardless of row kind (global/server/tool) or
    whatever origin marker (·/⚠/⚑) trails it. A DataTable cell can't carry a
    CSS class, so `state_text()`'s Rich `Text.style` is the only per-cell
    coloring mechanism available here (see that helper's own docstring)."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        rows = [
            _global_row(state_label="Allow", cycle_current="allow"),
            _server_row(
                server_key="local:docs", server_label="docs", state_label="Ask"
            ),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="search",
                state_label="Off •",
            ),
            _tool_row(
                server_key="local:docs",
                server_label="docs",
                tool_name="rug_pulled",
                state_label="Ask ⚠",
            ),
        ]
        await canvas.update_matrix(rows, kill_switch=False, preview="")
        await pilot.pause()

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.get_cell_at((0, 1)).style == state_text("Allow", "ready").style
        assert table.get_cell_at((1, 1)).style == state_text("Ask", "warning").style
        assert table.get_cell_at((2, 1)).style == state_text("Off •", "error").style
        assert table.get_cell_at((3, 1)).style == state_text("Ask ⚠", "warning").style
        # The marker glyph is still part of the SAME plain text -- coloring
        # never strips or re-derives it.
        assert str(table.get_cell_at((2, 1))) == "Off •"
        assert str(table.get_cell_at((3, 1))) == "Ask ⚠"


# -- Task 4 (MCP Hub Phase 6): permissions matrix text filter ---------------


def _two_server_rows() -> list[PermRow]:
    """Fixture matrix shared by the filter tests below: two servers, each
    with two tools, one of which is named "beta" so a "beta" filter spans
    both servers."""
    return [
        _global_row(state_label="Ask", cycle_current="ask"),
        _server_row(server_key="local:docs", server_label="docs", state_label="Ask"),
        _tool_row(
            server_key="local:docs",
            server_label="docs",
            tool_name="alpha_tool",
            state_label="Ask",
        ),
        _tool_row(
            server_key="local:docs",
            server_label="docs",
            tool_name="beta_tool",
            state_label="Allow •",
        ),
        _server_row(
            server_key="local:notes", server_label="notes", state_label="Off •"
        ),
        _tool_row(
            server_key="local:notes",
            server_label="notes",
            tool_name="beta_other",
            state_label="Off •",
        ),
        _tool_row(
            server_key="local:notes",
            server_label="notes",
            tool_name="gamma_tool",
            state_label="Off •",
        ),
    ]


async def _type_filter(pilot, text: str) -> None:
    filter_input = pilot.app.query_one("#mcp-perm-filter-text", Input)
    filter_input.value = text
    await pilot.pause()


@pytest.mark.asyncio
@private_profile_test
async def test_filter_input_is_present_above_the_matrix_with_placeholder(request):
    app = PermissionsModeApp()
    async with app.run_test():
        filter_input = app.query_one("#mcp-perm-filter-text", Input)
        assert filter_input.placeholder == "Filter tool or server…"


@pytest.mark.asyncio
@private_profile_test
async def test_empty_filter_shows_every_row(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 7


@pytest.mark.asyncio
@private_profile_test
async def test_filter_narrows_to_matching_tool_rows_and_hides_unrelated_pinned_rows(
    request,
):
    """Task 4: a filter matching exactly one tool must still show the
    global row and that tool's OWN server-default row (its server has >=1
    visible tool row), but hides the OTHER server's default row and tools
    entirely -- none of them match and that server has zero visible tools
    left."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "alpha")

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 3
        # No row in this fixture carries a tag -- Tags column omitted (UX
        # batch item 11), same as every other tagless-batch test above.
        assert _row_texts(table, 0) == ["Global default", "Ask"]
        assert _row_texts(table, 1) == ["Server default — docs", "Ask"]
        assert _row_texts(table, 2) == ["  alpha_tool", "Ask"]

        rendered_keys = {
            table.coordinate_to_cell_key((i, 0))[0].value
            for i in range(table.row_count)
        }
        assert "__server__::local:notes" not in rendered_keys
        assert "local:notes::beta_other" not in rendered_keys
        assert "local:notes::gamma_tool" not in rendered_keys
        assert "local:docs::beta_tool" not in rendered_keys


@pytest.mark.asyncio
@private_profile_test
async def test_filter_matches_server_label_reveals_every_tool_under_that_server(
    request,
):
    """Filter text matching a TOOL row's `server_label` field (not just its
    own name) is a match too -- so a filter equal to a server's label
    reveals every tool under that server, per the spec's "name +
    server_label" match fields."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "docs")

        table = app.query_one("#mcp-perm-table", DataTable)
        # global + docs server-default + alpha_tool + beta_tool
        assert table.row_count == 4
        rendered_keys = [
            table.coordinate_to_cell_key((i, 0))[0].value
            for i in range(table.row_count)
        ]
        assert rendered_keys == [
            "__global__",
            "__server__::local:docs",
            "local:docs::alpha_tool",
            "local:docs::beta_tool",
        ]


@pytest.mark.asyncio
@private_profile_test
async def test_filter_is_case_insensitive(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "ALPHA")
        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 3


@pytest.mark.asyncio
@private_profile_test
async def test_filter_matching_across_two_servers_keeps_both_pinned_server_rows(
    request,
):
    """A filter that matches a tool in EACH server keeps both servers'
    pinned default rows (plus global) and both matching tools -- the
    non-matching third tool ("gamma_tool") is dropped."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "beta")

        table = app.query_one("#mcp-perm-table", DataTable)
        rendered_keys = [
            table.coordinate_to_cell_key((i, 0))[0].value
            for i in range(table.row_count)
        ]
        assert rendered_keys == [
            "__global__",
            "__server__::local:docs",
            "local:docs::beta_tool",
            "__server__::local:notes",
            "local:notes::beta_other",
        ]


@pytest.mark.asyncio
@private_profile_test
async def test_clearing_the_filter_after_narrowing_restores_every_row(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "alpha")
        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 3
        await _type_filter(pilot, "")
        assert table.row_count == 7


@pytest.mark.asyncio
@private_profile_test
async def test_cursor_row_key_survives_a_refilter_that_still_shows_it(request):
    """Task 4: typing into the filter re-renders the table (`DataTable.
    clear()` unconditionally resets the cursor to (0, 0)) -- the cursor's
    ROW KEY, not its numeric position, must survive that rebuild exactly
    like an ordinary `update_matrix()` resync already preserves it (Minor
    7 precedent). Before the filter, "beta_tool" sits at unfiltered index
    3; after filtering to "beta", it moves to index 2 -- proving the
    restore is key-based, not a stale index carried over.
    """
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=3)  # "  beta_tool" in the unfiltered matrix
        row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
        assert row_key.value == "local:docs::beta_tool"

        await _type_filter(pilot, "beta")

        assert table.cursor_row == 2
        row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
        assert row_key.value == "local:docs::beta_tool"


@pytest.mark.asyncio
@private_profile_test
async def test_cursor_falls_back_to_row_zero_when_its_row_is_filtered_out(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        table = app.query_one("#mcp-perm-table", DataTable)
        table.focus()
        table.move_cursor(row=6)  # "  gamma_tool" -- will be filtered out below
        await _type_filter(pilot, "alpha")
        assert table.cursor_row == 0


@pytest.mark.asyncio
@private_profile_test
async def test_space_after_filter_cycles_the_row_actually_under_the_cursor(request):
    """Task 4: Space must resolve whatever row is ACTUALLY rendered at the
    cursor's current table position post-filter, not some row that would
    have been there before filtering narrowed the table. Filtering to
    "beta" renders (global, docs-default, beta_tool, notes-default,
    beta_other) -- moving the cursor to the filtered table's row 4 must
    cycle "beta_other" (server "local:notes"), which sat at unfiltered
    index 5, not whatever row 4 held in the ORIGINAL unfiltered matrix
    (there, index 4 was the notes server-default row).
    """
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "beta")

        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 5
        table.focus()
        table.move_cursor(row=4)
        await pilot.press("space")
        await pilot.pause()

        assert len(app.events) == 1
        event = app.events[0]
        assert isinstance(event, MCPPermissionsMode.StateCycleRequested)
        assert event.row_kind == "tool"
        assert event.server_key == "local:notes"
        assert event.tool_name == "beta_other"


@pytest.mark.asyncio
@private_profile_test
async def test_echo_prefixed_preview_survives_a_refilter(request):
    """T3's mutation echo is part of the preview Static's own text --
    typing into the filter only re-renders the TABLE, never touches
    `#mcp-perm-preview`, so a previously shown echo must still read
    verbatim after the user narrows the matrix with a filter."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            _two_server_rows(),
            kill_switch=False,
            preview="global default: ask",
            echo="beta_tool → Allow · ",
        )
        await pilot.pause()
        await _type_filter(pilot, "alpha")

        preview = str(app.query_one("#mcp-perm-preview", Static).renderable)
        assert preview == "beta_tool → Allow · global default: ask"


@pytest.mark.asyncio
@private_profile_test
async def test_filter_persists_across_a_full_matrix_resync(request):
    """A background `update_matrix()` resync (e.g. after a Space-cycle
    elsewhere resolves a fresh matrix) must not silently clear whatever
    filter text the user was mid-typing -- mirrors `MCPToolsMode`'s own
    cached-filter-survives-`update_tools()` contract."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "alpha")
        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 3

        # A second update_matrix() call (a fresh resync) with the SAME
        # rows -- the filter Input's own value is untouched by this call.
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        assert table.row_count == 3
        filter_input = app.query_one("#mcp-perm-filter-text", Input)
        assert filter_input.value == "alpha"


@pytest.mark.asyncio
@private_profile_test
async def test_select_tool_row_clears_an_active_filter_to_reveal_a_hidden_target(
    request,
):
    """T7's external-drill entry point must not be silently defeated by an
    active filter typed by the user in the meantime -- mirrors
    `MCPToolsMode.select_tool_row()`'s own "an external drill's target row
    must never be swallowed by an active filter" discipline."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()
        await _type_filter(pilot, "alpha")
        table = app.query_one("#mcp-perm-table", DataTable)
        assert table.row_count == 3

        found = canvas.select_tool_row("local:notes", "gamma_tool")
        await pilot.pause()

        assert found is True
        assert table.row_count == 7
        row_key, _ = table.coordinate_to_cell_key((table.cursor_row, 0))
        assert row_key.value == "local:notes::gamma_tool"
        filter_input = app.query_one("#mcp-perm-filter-text", Input)
        assert filter_input.value == ""


# -- real bundled CSS: filter Input geometry ---------------------------------


@pytest.mark.asyncio
@private_profile_test
async def test_filter_input_has_nonzero_geometry_with_bundled_css(request):
    app = PermissionsModeAppWithBundledCSS()
    async with app.run_test(size=(120, 40)) as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(_two_server_rows(), kill_switch=False, preview="")
        await pilot.pause()

        filter_input = app.query_one("#mcp-perm-filter-text", Input)
        assert filter_input.outer_size.width > 0, (
            "filter Input collapsed to zero width under bundled CSS"
        )
        assert filter_input.outer_size.height > 0, (
            "filter Input collapsed to zero height under bundled CSS"
        )


# -- Wave C (2026-09-11 MCP Hub UX program): flow fixes ---------------------


@private_profile_test
def test_undiscovered_servers_hint_names_zero_tool_servers(request):
    """C2/F3: local servers that are KNOWN but have no discovered tools are
    invisible in the matrix (registration/discovery precedes permission) --
    the hint line names them so "where is docs?" has an answer at the point
    of confusion. Discovered servers and the built-in row are never named."""
    from tldw_chatbook.MCP.readiness import ReadinessState, ReadinessSnapshot
    from tldw_chatbook.UI.MCP_Modules.mcp_permissions_mode import (
        _undiscovered_servers_hint,
    )

    def _snap(key, label, source, tool_count):
        return ReadinessSnapshot(
            server_key=key,
            label=label,
            source=source,
            state=ReadinessState.READY,
            reasons=(),
            message="",
            tool_count=tool_count,
        )

    snapshots = [
        _snap("local:docs", "docs", "local", None),
        _snap("local:web", "web", "local", 0),
        _snap("local:ok", "ok", "local", 3),
        _snap("builtin:tldw_chatbook", "tldw_chatbook (built-in)", "builtin", None),
    ]
    hint = _undiscovered_servers_hint(snapshots)
    assert hint is not None
    assert "docs" in hint and "web" in hint
    assert "ok" not in hint
    assert "built-in" not in hint
    assert "Servers" in hint

    # Everything discovered (or nothing known): no hint at all.
    assert _undiscovered_servers_hint(snapshots[2:]) is None
    assert _undiscovered_servers_hint([]) is None


@pytest.mark.asyncio
@private_profile_test
async def test_update_matrix_renders_discovery_hint_line(request):
    """C2/F3: the discovery hint renders as its own dim line under the
    legend (same slot family as the gate breadcrumb), and clears on the
    next ordinary render that passes no hint."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        await canvas.update_matrix(
            [_global_row()],
            kill_switch=False,
            preview="global default: ask",
            discovery_hint="docs · web: no tools yet — connect in Servers mode.",
        )
        await pilot.pause()
        legend = str(app.query_one("#mcp-perm-legend", Static).renderable)
        assert "no tools yet" in legend

        await canvas.update_matrix(
            [_global_row()], kill_switch=False, preview="global default: ask"
        )
        await pilot.pause()
        legend = str(app.query_one("#mcp-perm-legend", Static).renderable)
        assert "no tools yet" not in legend


def _recommendation(
    server_key: str = "local:docs",
    tool_name: str = "search",
    approved_count: int = 3,
) -> object:
    from tldw_chatbook.MCP.permission_prompt_reducer import (
        PermissionPromptRecommendation,
    )

    return PermissionPromptRecommendation(
        server_key=server_key,
        server_label=server_key.removeprefix("local:"),
        tool_name=tool_name,
        approved_count=approved_count,
        first_seen="2026-08-01T20:00:00+00:00",
        last_seen="2026-08-01T20:05:00+00:00",
        current_state="ask",
        reason="Repeatedly approved while still ask-gated.",
    )


async def _mounted_suggestions_canvas(pilot, app):
    canvas = app.query_one(MCPPermissionsMode)
    canvas.populate_suggestions(
        [_recommendation(), _recommendation(tool_name="purge", approved_count=2)],
        {"local:docs::erase": "2026-08-02T10:00:00Z"},
    )
    await pilot.pause()
    return canvas


@pytest.mark.asyncio
@private_profile_test
async def test_suggestions_section_lists_recommendations_and_dismissed(request):
    from textual.widgets import DataTable as _DT

    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        await _mounted_suggestions_canvas(pilot, app)
        table = app.query_one("#mcp-perm-suggestions-table", _DT)
        assert table.display
        row_keys = [str(key.value) for key in table.rows]
        assert row_keys == [
            "sugg:local:docs::search",
            "sugg:local:docs::purge",
            "dismissed:local:docs::erase",
        ]


@pytest.mark.asyncio
@private_profile_test
async def test_suggestions_section_hides_when_nothing_to_review(request):
    from textual.widgets import DataTable as _DT

    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        canvas.populate_suggestions([], {})
        await pilot.pause()
        assert not app.query_one("#mcp-perm-suggestions-table", _DT).display


@pytest.mark.asyncio
@private_profile_test
async def test_accept_and_dismiss_keys_post_requests_for_focused_suggestion(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = await _mounted_suggestions_canvas(pilot, app)
        table = app.query_one("#mcp-perm-suggestions-table", DataTable)
        table.focus()
        await pilot.pause()
        messages: list[object] = []
        original_post_message = canvas.post_message
        canvas.post_message = messages.append
        try:
            canvas.action_accept_suggestion()
            canvas.action_dismiss_suggestion()
        finally:
            canvas.post_message = original_post_message
        assert [
            (type(m).__name__, m.server_key, m.tool_name) for m in messages
        ] == [
            ("SuggestionAcceptRequested", "local:docs", "search"),
            ("SuggestionDismissRequested", "local:docs", "search"),
        ]


@pytest.mark.asyncio
@private_profile_test
async def test_restore_key_only_acts_on_a_dismissed_row(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = await _mounted_suggestions_canvas(pilot, app)
        table = app.query_one("#mcp-perm-suggestions-table", DataTable)
        table.focus()
        table.move_cursor(row=0)  # a live suggestion, not a dismissed row
        await pilot.pause()
        messages: list[object] = []
        original_post_message = canvas.post_message
        canvas.post_message = messages.append
        try:
            canvas.action_restore_suggestion()
            table.move_cursor(row=2)  # the dismissed row
            canvas.action_restore_suggestion()
            canvas.action_clear_suggestion_dismissals()
        finally:
            canvas.post_message = original_post_message
        assert [type(m).__name__ for m in messages] == [
            "SuggestionRestoreRequested",
            "SuggestionDismissalsClearRequested",
        ]
        assert messages[0].server_key == "local:docs"
        assert messages[0].tool_name == "erase"


@pytest.mark.asyncio
@private_profile_test
async def test_suggestion_keys_do_not_fire_from_the_matrix_and_vice_versa(request):
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = await _mounted_suggestions_canvas(pilot, app)
        matrix = app.query_one("#mcp-perm-table", DataTable)
        matrix.focus()
        await pilot.pause()
        messages: list[object] = []
        original_post_message = canvas.post_message
        canvas.post_message = messages.append
        try:
            canvas.action_accept_suggestion()
            canvas.action_restore_suggestion()
            canvas.action_clear_suggestion_dismissals()
        finally:
            canvas.post_message = original_post_message
        assert messages == []


@pytest.mark.asyncio
@private_profile_test
async def test_real_keypresses_route_suggestion_actions_by_focus(request):
    """The a/d/r/c bindings fire only from the suggestions table's focus,
    and Space never cycles the matrix while it holds focus -- proven with
    real key presses, not direct action calls."""
    app = PermissionsModeApp()
    async with app.run_test() as pilot:
        canvas = app.query_one(MCPPermissionsMode)
        canvas.populate_suggestions(
            [_recommendation(), _recommendation(tool_name="purge", approved_count=2)],
            {"local:docs::erase": "2026-08-02T10:00:00Z"},
        )
        # Seed the matrix with one tool row so a stray Space cycle would be
        # observable (it would post StateCycleRequested).
        await canvas.update_matrix(
            [
                _row(
                    kind="tool",
                    server_key="local:docs",
                    server_label="docs",
                    tool_name="search",
                    state_label="Ask",
                    cycle_current="ask",
                )
            ],
            kill_switch=False,
            preview="",
        )
        await pilot.pause()
        events: list[object] = []
        app.events = events

        # Focus the suggestions table: a posts accept for the cursor row.
        table = app.query_one("#mcp-perm-suggestions-table", DataTable)
        table.focus()
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert [type(e).__name__ for e in events] == ["SuggestionAcceptRequested"]
        assert events[0].server_key == "local:docs"
        assert events[0].tool_name == "search"

        # Focus the MATRIX instead: the same key is inert (no suggestion
        # event fires), and Space posts the matrix's own cycle instead of
        # touching suggestions.
        events.clear()
        matrix = app.query_one("#mcp-perm-table", DataTable)
        matrix.focus()
        await pilot.pause()
        await pilot.press("a")
        await pilot.pause()
        assert events == []
        await pilot.press("space")
        await pilot.pause()
        assert [type(e).__name__ for e in events] == ["StateCycleRequested"]
