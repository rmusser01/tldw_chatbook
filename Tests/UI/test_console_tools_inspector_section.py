from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Collapsible, Input, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_tool_inventory import (
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
    apply_overrides_to_snapshot,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    CONSOLE_RAIL_COLLAPSED,
)
from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
    MAX_SCHEMA_JSON_BYTES,
    ORTHOGONAL_OVERRIDE_NOTICE,
    ConsoleToolDetailsModal,
    ToolDetailsModalResult,
    format_bounded_schema_json,
)
from tldw_chatbook.Widgets.Console.console_tools_inspector_section import (
    ConsoleToolsInspectorSection,
)
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode


def _make_item(
    canonical_id: str,
    *,
    display_name: str | None = None,
    group_id: str = "local",
    source_label: str = "Local",
    session_disabled: bool = False,
    lock_reason: ToolLockReason | None = None,
    lock_detail: str | None = None,
    settings_editable: bool = True,
    is_plumbing: bool = False,
    permission_verdict: str = "allow",
    permission_origin: str = "default",
    risk_tags: tuple[str, ...] = (),
    admitted_roots: tuple[str, ...] = ("repo",),
    description: str = "Tool description",
    input_schema: dict | None = None,
) -> ConsoleToolItem:
    return ConsoleToolItem(
        canonical_id=canonical_id,
        display_name=display_name or canonical_id.split(":", 1)[-1],
        group_id=group_id,
        source_label=source_label,
        session_disabled=session_disabled,
        lock_reason=lock_reason,
        lock_detail=lock_detail,
        settings_editable=settings_editable,
        is_plumbing=is_plumbing,
        permission_verdict=permission_verdict,  # type: ignore[arg-type]
        permission_origin=permission_origin,
        risk_tags=risk_tags,
        admitted_roots=admitted_roots,
        description=description,
        input_schema=input_schema
        if input_schema is not None
        else {"type": "object", "properties": {"path": {"type": "string"}}},
    )


def _sample_snapshot() -> ConsoleToolInventorySnapshot:
    items = (
        _make_item(
            "local:fs_read",
            display_name="fs_read",
            description="Read a file",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path"}},
                "required": ["path"],
            },
        ),
        _make_item(
            "local:fs_write",
            display_name="fs_write",
            lock_reason=ToolLockReason.READ_ONLY_BINDING,
            lock_detail="Workspace binding is read-only.",
            settings_editable=False,
            permission_verdict="ask",
            risk_tags=("mutates",),
            description="Write a file",
            input_schema={"type": "object", "properties": {}},
        ),
    )
    return ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Full",
        groups=(ConsoleToolGroup(group_id="local", title="Workspace / Local", items=items),),
        active_count=1,
        toggleable_count=1,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )


def _large_snapshot(count: int = 16) -> ConsoleToolInventorySnapshot:
    local_items = tuple(
        _make_item(
            f"local:tool_{idx}",
            display_name=f"tool_{idx}",
            group_id="local",
            lock_reason=ToolLockReason.READ_ONLY_BINDING if idx % 5 == 0 else None,
            lock_detail="Read-only" if idx % 5 == 0 else None,
            session_disabled=(idx == 1),
        )
        for idx in range(count - 2)
    )
    runtime_items = (
        _make_item(
            "runtime:find_tools",
            display_name="find_tools",
            group_id="runtime",
            source_label="Runtime",
            is_plumbing=True,
        ),
        _make_item(
            "runtime:spawn_subagent",
            display_name="spawn_subagent",
            group_id="runtime",
            source_label="Runtime",
        ),
    )
    groups = (
        ConsoleToolGroup(group_id="local", title="Workspace / Local", items=local_items),
        ConsoleToolGroup(group_id="runtime", title="Agent / Runtime", items=runtime_items),
    )
    toggleable = sum(
        1
        for g in groups
        for it in g.items
        if not it.is_plumbing and it.lock_reason is None
    )
    active = sum(
        1
        for g in groups
        for it in g.items
        if not it.is_plumbing and it.lock_reason is None and not it.session_disabled
    )
    return ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (rw) · Full",
        groups=groups,
        active_count=active,
        toggleable_count=toggleable,
        override_count=1,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.VALID,
    )


def test_bounded_schema_json_truncates_at_16_kib():
    huge = {"type": "object", "description": "x" * (MAX_SCHEMA_JSON_BYTES + 2000)}
    rendered = format_bounded_schema_json(huge)
    assert len(rendered.encode("utf-8")) <= MAX_SCHEMA_JSON_BYTES + 128
    assert "truncated" in rendered

    # Multi-byte UTF-8 payloads never break encoding on truncation.
    multibyte = {"type": "object", "description": "é" * (MAX_SCHEMA_JSON_BYTES + 500)}
    rendered_utf8 = format_bounded_schema_json(multibyte)
    assert len(rendered_utf8.encode("utf-8")) <= MAX_SCHEMA_JSON_BYTES + 128
    assert "truncated" in rendered_utf8


@pytest.mark.asyncio
async def test_inspector_section_in_place_toggle_preserves_roving_focus():
    events: list[str] = []

    class Harness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                _sample_snapshot(),
                open=True,
                id="console-tools-section",
            )

        def on_console_tools_inspector_section_tool_toggle_requested(self, msg):
            events.append(f"toggle:{msg.canonical_id}")

        def on_console_tools_inspector_section_tool_details_requested(self, msg):
            events.append(f"details:{msg.canonical_id}")

    async with Harness().run_test(size=(34, 30)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        rows = list(section.query(".console-tools-row"))
        assert len(rows) == 2
        # Only one roving Tab stop across the list
        assert (
            sum(1 for r in section.query(".console-tools-roving-target") if r.can_focus)
            == 1
        )
        rows[0].focus()
        await pilot.press("space")
        await pilot.press("d")
        assert events == ["toggle:local:fs_read", "details:local:fs_read"]

        # In-place sync must keep the same row focused
        updated = apply_overrides_to_snapshot(
            _sample_snapshot(),
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_read"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        section.sync_state(updated)
        assert pilot.app.focused is rows[0]


@pytest.mark.asyncio
async def test_tool_details_modal_open_settings_dismiss_result():
    results: list[ToolDetailsModalResult | None] = []

    class Harness(App):
        def on_mount(self) -> None:
            item = _sample_snapshot().groups[0].items[0]
            self.push_screen(
                ConsoleToolDetailsModal(item),
                callback=results.append,
            )

    async with Harness().run_test(size=(90, 32)) as pilot:
        await pilot.click("#console-tool-details-settings")
        await pilot.pause()
        assert len(results) == 1
        assert results[0] is not None
        assert results[0].action == "open_settings"
        assert results[0].canonical_id == "local:fs_read"


@pytest.mark.asyncio
async def test_tool_details_modal_toggle_clear_override_escape_and_markup_safety():
    # 1. Unlocked toggle -> action="toggle"
    results: list[ToolDetailsModalResult | None] = []
    evil_item = _make_item(
        "mcp:srv::[bold]danger[/bold]",
        display_name="[red]danger_tool[/red]",
        source_label="MCP [srv]",
        description="Runs [underline]dangerous[/underline] task",
        permission_verdict="ask",
        permission_origin="[policy]",
        risk_tags=("mutates", "process"),
        admitted_roots=("repo[1]",),
        input_schema={
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Path [a/b]"},
            },
            "required": ["target"],
        },
    )

    class ToggleHarness(App):
        def on_mount(self) -> None:
            self.push_screen(
                ConsoleToolDetailsModal(
                    evil_item,
                    active_subagents_warning="Active [subagents] running",
                    tokenizer_fn=lambda payload: len(payload) // 3,
                ),
                callback=results.append,
            )

    async with ToggleHarness().run_test(size=(90, 34)) as pilot:
        modal = pilot.app.screen
        assert isinstance(modal, ConsoleToolDetailsModal)
        # Collapsible schema present and collapsed initially
        collapsible = modal.query_one("#console-tool-details-schema-collapsible", Collapsible)
        assert collapsible.collapsed is True
        # Tokenizer result rendered without "est."
        cost_text = str(modal.query_one("#console-tool-details-cost", Static).content)
        assert "est." not in cost_text
        assert "tokens" in cost_text
        assert modal.query_one("#console-tool-details-subagents-warning") is not None
        await pilot.click("#console-tool-details-toggle")
        await pilot.pause()
        assert results == [
            ToolDetailsModalResult(
                action="toggle", canonical_id="mcp:srv::[bold]danger[/bold]"
            )
        ]

    # 2. Orthogonal locked + session_disabled -> notice + #console-tool-details-clear-override
    ortho_results: list[ToolDetailsModalResult | None] = []
    locked_disabled = _make_item(
        "local:fs_write",
        session_disabled=True,
        lock_reason=ToolLockReason.READ_ONLY_BINDING,
        lock_detail="Workspace binding is read-only.",
        settings_editable=False,
    )

    class OrthoHarness(App):
        def on_mount(self) -> None:
            self.push_screen(
                ConsoleToolDetailsModal(locked_disabled),
                callback=ortho_results.append,
            )

    async with OrthoHarness().run_test(size=(90, 34)) as pilot:
        modal = pilot.app.screen
        assert list(modal.query("#console-tool-details-toggle")) == []
        notice = modal.query_one("#console-tool-details-orthogonal-notice", Static)
        assert ORTHOGONAL_OVERRIDE_NOTICE in str(notice.content)
        # TASK-47862: a folder lock's Settings button names where it goes.
        settings_button = modal.query_one("#console-tool-details-settings", Button)
        assert str(settings_button.label) == "Settings → Workspaces"
        await pilot.click("#console-tool-details-clear-override")
        await pilot.pause()
        assert ortho_results == [
            ToolDetailsModalResult(action="clear_override", canonical_id="local:fs_write")
        ]

    # 3. Escape dismisses with None
    esc_results: list[ToolDetailsModalResult | None] = []

    class EscHarness(App):
        def on_mount(self) -> None:
            self.push_screen(
                ConsoleToolDetailsModal(_sample_snapshot().groups[0].items[1]),
                callback=esc_results.append,
            )

    async with EscHarness().run_test(size=(90, 34)) as pilot:
        await pilot.press("escape")
        await pilot.pause()
        assert esc_results == [None]


@pytest.mark.asyncio
async def test_inspector_section_roving_navigation_bulk_toggle_width_and_ascii():
    events: list[tuple] = []

    class Harness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                _sample_snapshot(),
                open=True,
                id="console-tools-section",
            )

        def on_console_tools_inspector_section_section_toggled(self, msg):
            events.append(("section", msg.open))

        def on_console_tools_inspector_section_tool_toggle_requested(self, msg):
            events.append(("toggle", msg.canonical_id))

        def on_console_tools_inspector_section_group_toggle_requested(self, msg):
            events.append(("group", msg.group_id, msg.canonical_ids, msg.disabled))

        def on_console_tools_inspector_section_tool_details_requested(self, msg):
            events.append(("details", msg.canonical_id))

    try:
        async with Harness().run_test(size=(34, 30)) as pilot:
            section = pilot.app.query_one(ConsoleToolsInspectorSection)
            # Narrow (< 46 cols) renders […]
            details_widgets = list(section.query(".console-tools-row-details"))
            assert str(details_widgets[0].content) == "[…]"

            # Initial single roving Tab stop on first visible target (group header)
            roving = list(section.query(".console-tools-roving-target"))
            assert len(roving) == 3  # 1 group header + 2 rows
            assert sum(1 for r in roving if r.can_focus) == 1
            roving[0].focus()
            await pilot.pause()

            # Down moves to row 0, Down moves to row 1 (locked)
            await pilot.press("down")
            await pilot.pause()
            assert pilot.app.focused is roving[1]
            assert sum(1 for r in roving if r.can_focus) == 1

            await pilot.press("down")
            await pilot.pause()
            assert pilot.app.focused is roving[2]
            # Space on locked row opens Details rather than toggling
            await pilot.press("space")
            await pilot.pause()
            assert events[-1] == ("details", "local:fs_write")

            # Shift+Space bulk toggles unlocked tools in group (only local:fs_read is unlocked!)
            await pilot.press("shift+space")
            await pilot.pause()
            assert events[-1] == ("group", "local", ("local:fs_read",), True)

            # Up back to group header, Space collapses group synchronously
            await pilot.press("up")
            await pilot.press("up")
            await pilot.pause()
            assert pilot.app.focused is roving[0]
            await pilot.press("space")
            await pilot.pause()
            assert not roving[1].display
            assert not roving[2].display
            # Re-expand
            await pilot.press("space")
            await pilot.pause()
            assert roving[1].display

            # Tab leaves the roving list in 1 step
            await pilot.press("tab")
            await pilot.pause()
            assert pilot.app.focused not in roving

            # Click trailing […] opens Details; click on row body toggles unlocked row
            await pilot.click(details_widgets[0])
            await pilot.pause()
            assert events[-1] == ("details", "local:fs_read")

            name_widgets = list(section.query(".console-tools-row-name"))
            await pilot.click(name_widgets[0])
            await pilot.pause()
            assert events[-1] == ("toggle", "local:fs_read")

            # Wide resize (>= 46 cols) widens […] -> details
            await pilot.resize_terminal(52, 30)
            await pilot.pause()
            assert str(details_widgets[0].content) == "details"

            # ASCII mode fallback renders [*], [ ], [L]
            set_ascii_glyph_mode(True)
            updated = apply_overrides_to_snapshot(
                _sample_snapshot(),
                ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_read"}),
                    revision=1,
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            section.sync_state(updated)
            glyphs = [str(w.content) for w in section.query(".console-tools-row-glyph")]
            assert glyphs == ["[ ]", "[L]"]
    finally:
        set_ascii_glyph_mode(False)


@pytest.mark.asyncio
async def test_inspector_section_filter_hide_locked_warnings_reset_and_deferral():
    events: list[str] = []

    class Harness(App):
        def compose(self) -> ComposeResult:
            with Vertical(id="rail") as rail:
                setattr(rail, CONSOLE_RAIL_COLLAPSED, False)
                yield ConsoleToolsInspectorSection(
                    _large_snapshot(16),
                    open=True,
                    active_subagents_warning="Active subagents running",
                    id="console-tools-section",
                )

        def on_console_tools_inspector_section_refresh_requested(self, _msg):
            events.append("refresh")

        def on_console_tools_inspector_section_reset_overrides_requested(self, _msg):
            events.append("reset")

        def on_console_tools_inspector_section_retry_save_requested(self, _msg):
            events.append("retry_save")

    async with Harness().run_test(size=(48, 36)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        filter_input = section.query_one("#console-tools-filter", Input)
        assert filter_input.display is True

        # Typing in filter narrows locally without RefreshRequested and keeps focus
        filter_input.focus()
        await pilot.pause()
        filter_input.value = "spawn"
        await pilot.pause()
        await pilot.pause()
        assert pilot.app.focused is filter_input
        assert "refresh" not in events
        visible_rows = [r for r in section.query(".console-tools-row") if r.display]
        assert len(visible_rows) == 1
        assert visible_rows[0].canonical_id == "runtime:spawn_subagent"

        # Clear filter, test Hide locked
        filter_input.value = ""
        await pilot.pause()
        await pilot.pause()
        all_rows = list(section.query(".console-tools-row"))
        assert len(all_rows) == 16

        await pilot.click("#console-tools-hide-locked")
        await pilot.pause()
        unlocked_only = list(section.query(".console-tools-row"))
        assert len(unlocked_only) == 13  # 3 locked items hidden

        # Refresh & Reset buttons
        await pilot.click("#console-tools-refresh")
        await pilot.click("#console-tools-reset")
        await pilot.pause()
        assert events == ["refresh", "reset"]

        # CORRUPT + save_error recovery strip
        corrupt_snap = ConsoleToolInventorySnapshot(
            status="ready",
            surface_banner="Local: repo (rw) · Full",
            groups=_sample_snapshot().groups,
            active_count=1,
            toggleable_count=1,
            override_count=2,
            stale_override_count=1,
            override_read_status=ToolOverrideReadStatus.CORRUPT,
            save_error="disk full",
        )
        section.sync_state(corrupt_snap)
        await pilot.pause()
        assert "inactive" in str(section.query_one("#console-tools-reset").tooltip)
        await pilot.click("#console-tools-recover-reset")
        await pilot.click("#console-tools-retry-save")
        await pilot.pause()
        assert events[-2:] == ["reset", "retry_save"]

        # Collapsed rail defers structural rebuilds until rebuild_if_deferred()
        rail = pilot.app.query_one("#rail", Vertical)
        setattr(rail, CONSOLE_RAIL_COLLAPSED, True)
        section.sync_state(_large_snapshot(16))
        assert section._rail_rebuild_deferred is True
        setattr(rail, CONSOLE_RAIL_COLLAPSED, False)
        assert section.rebuild_if_deferred() is True
        await pilot.pause()
        assert section._rail_rebuild_deferred is False
        assert len(list(section.query(".console-tools-row"))) == 13


@pytest.mark.asyncio
async def test_inspector_section_in_place_sync_preserves_scroll_offset():
    snap = _large_snapshot(20)

    class StyledHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            section = ConsoleToolsInspectorSection(
                snap,
                open=True,
                id="console-tools-section",
            )
            section.add_class("w-full")
            yield section

    async with StyledHarness().run_test(size=(34, 30)) as pilot:
        await pilot.pause()
        await pilot.pause()
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        bounded = section.query_one("#console-bounded-section-tools")
        viewport = bounded.viewport
        assert viewport.max_scroll_y > 0
        viewport.scroll_to(y=3, animate=False, immediate=True)
        await pilot.pause()
        scrolled_y = viewport.scroll_y
        assert scrolled_y > 0
        prior_recompose_count = section.recompose_count

        updated = apply_overrides_to_snapshot(
            snap,
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:tool_2"}),
                revision=2,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        section.sync_state(updated)
        await pilot.pause()
        assert section.recompose_count == prior_recompose_count
        assert viewport.scroll_y == scrolled_y


@pytest.mark.asyncio
async def test_inspector_section_renders_visible_focus_under_app_css():
    class StyledHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            section = ConsoleToolsInspectorSection(
                _sample_snapshot(),
                open=True,
                id="console-tools-section",
            )
            section.add_class("w-full")
            yield section

    async with StyledHarness().run_test(size=(34, 24)) as pilot:
        await pilot.pause()
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        rows = list(section.query(".console-tools-row"))
        assert len(rows) == 2

        strips_before = pilot.app.screen._compositor.render_strips()
        r = rows[0].region
        before = [
            "".join(seg.text for seg in strips_before[y])[r.x : r.right]
            for y in range(r.y, r.bottom)
        ]

        rows[0].focus()
        await pilot.pause()
        await pilot.pause()

        strips_after = pilot.app.screen._compositor.render_strips()
        after = [
            "".join(seg.text for seg in strips_after[y])[r.x : r.right]
            for y in range(r.y, r.bottom)
        ]
        assert before != after
        assert "fs_read" in after[0]
        assert "[…]" in after[0]

        hide_btn = section.query_one("#console-tools-hide-locked")
        btn_region = hide_btn.region
        btn_before = "".join(
            seg.text for seg in pilot.app.screen._compositor.render_strips()[btn_region.y]
        )[btn_region.x : btn_region.right]
        hide_btn.focus()
        await pilot.pause()
        btn_after = "".join(
            seg.text for seg in pilot.app.screen._compositor.render_strips()[btn_region.y]
        )[btn_region.x : btn_region.right]
        assert btn_before[0] == " "
        assert btn_after[0] == "█"
        assert "Hide locked" in btn_after


@pytest.mark.asyncio
async def test_tool_details_modal_renders_body_under_app_css():
    class StyledModalHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def on_mount(self) -> None:
            item = _make_item(
                "local:fs_write",
                session_disabled=True,
                lock_reason=ToolLockReason.READ_ONLY_BINDING,
                lock_detail="Workspace binding is read-only.",
                description="Write a file cleanly.",
                input_schema={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Target path"}},
                    "required": ["path"],
                },
            )
            self.push_screen(ConsoleToolDetailsModal(item))

    async with StyledModalHarness().run_test(size=(90, 34)) as pilot:
        await pilot.pause()
        modal = pilot.app.screen
        assert isinstance(modal, ConsoleToolDetailsModal)
        body = modal.query_one("#console-tool-details-body")
        assert body.region.height > 8
        assert modal.query_one("#console-tool-details-clear-override").region.y < 34


@pytest.mark.asyncio
async def test_inspector_filter_input_focus_and_controls_padding_under_app_css():
    class StyledHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            section = ConsoleToolsInspectorSection(
                _large_snapshot(16),
                open=True,
                id="console-tools-section",
            )
            section.add_class("w-full")
            yield section

    async with StyledHarness().run_test(size=(34, 30)) as pilot:
        await pilot.pause()
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        body = section.query_one("#console-tools-section-body")
        controls = section.query_one("#console-tools-controls")
        assert controls.styles.padding.left == 0
        assert body.styles.padding.left == 1
        assert controls.region.x == body.region.x + 1

        filter_input = section.query_one("#console-tools-filter", Input)
        filter_input.focus()
        await pilot.pause()
        assert pilot.app.focused is filter_input
        assert filter_input.content_region.height >= 1
        assert filter_input.region.height == 1


@pytest.mark.asyncio
async def test_tool_details_modal_actions_remain_in_bounds_at_80x24_and_expanded_schema():
    huge_props = {
        f"field_{idx}": {"type": "string", "description": f"Field {idx}"}
        for idx in range(40)
    }

    class ModalHarness(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def on_mount(self) -> None:
            item = _make_item(
                "mcp:srv::big_tool",
                display_name="big_tool",
                description="Line\n" * 12,
                input_schema={"type": "object", "properties": huge_props},
            )
            self.push_screen(ConsoleToolDetailsModal(item))

    for size in ((80, 24), (90, 34)):
        async with ModalHarness().run_test(size=size) as pilot:
            await pilot.pause()
            modal = pilot.app.screen
            assert isinstance(modal, ConsoleToolDetailsModal)
            modal_box = modal.query_one("#console-tool-details-modal")
            close_btn = modal.query_one("#console-tool-details-close")
            settings_btn = modal.query_one("#console-tool-details-settings")
            screen_h = pilot.app.screen.size.height
            assert modal_box.region.bottom <= screen_h
            assert close_btn.region.bottom <= modal_box.region.bottom <= screen_h
            assert settings_btn.region.bottom <= modal_box.region.bottom <= screen_h

            collapsible = modal.query_one("#console-tool-details-schema-collapsible", Collapsible)
            collapsible.collapsed = False
            await pilot.pause()
            await pilot.pause()
            assert close_btn.region.bottom <= modal_box.region.bottom <= screen_h
            assert settings_btn.region.bottom <= modal_box.region.bottom <= screen_h


@pytest.mark.asyncio
async def test_inspector_section_filter_clear_and_concurrent_sync_during_rebuild():
    snap_many = _large_snapshot(16)
    snap_two = _sample_snapshot()
    snap_three = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (rw) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(
                    _make_item("local:alpha"),
                    _make_item("local:beta"),
                    _make_item("local:gamma"),
                ),
            ),
        ),
        active_count=3,
        toggleable_count=3,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )

    class Harness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                snap_many,
                open=True,
                id="console-tools-section",
            )

    async with Harness().run_test(size=(48, 36)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        filter_input = section.query_one("#console-tools-filter", Input)
        filter_input.value = "spawn"
        await pilot.pause()
        await pilot.pause()
        assert [r.canonical_id for r in section.query(".console-tools-row")] == [
            "runtime:spawn_subagent"
        ]

        # Syncing to <= 12 tools clears filter before structural comparison
        section.sync_state(snap_two)
        assert section._filter_query == ""
        assert filter_input.value == ""
        await pilot.pause()
        await pilot.pause()
        assert [r.canonical_id for r in section.query(".console-tools-row")] == [
            "local:fs_read",
            "local:fs_write",
        ]

        # Concurrent sync_state arriving while viewport.mount_all awaits settles cleanly
        viewport = section.query_one("#console-bounded-section-tools").viewport
        orig_mount_all = viewport.mount_all
        injected = False

        async def racing_mount_all(widgets):
            nonlocal injected
            res = await orig_mount_all(widgets)
            if not injected:
                injected = True
                section.sync_state(snap_three)
            return res

        viewport.mount_all = racing_mount_all  # type: ignore[method-assign]
        section.sync_state(snap_many)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()
        assert [r.canonical_id for r in section.query(".console-tools-row")] == [
            "local:alpha",
            "local:beta",
            "local:gamma",
        ]


@pytest.mark.asyncio
async def test_inspector_section_in_place_lock_flip_updates_row_item_and_space_action():
    events: list[str] = []

    unlocked_snap = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (rw) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(_make_item("local:fs_write", lock_reason=None),),
            ),
        ),
        active_count=1,
        toggleable_count=1,
    )
    locked_snap = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(
                    _make_item(
                        "local:fs_write",
                        lock_reason=ToolLockReason.READ_ONLY_BINDING,
                        lock_detail="Read-only binding.",
                    ),
                ),
            ),
        ),
        active_count=0,
        toggleable_count=0,
    )

    class Harness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                unlocked_snap,
                open=True,
                id="console-tools-section",
            )

        def on_console_tools_inspector_section_tool_toggle_requested(self, msg):
            events.append(f"toggle:{msg.canonical_id}")

        def on_console_tools_inspector_section_tool_details_requested(self, msg):
            events.append(f"details:{msg.canonical_id}")

    async with Harness().run_test(size=(40, 24)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        row = section.query_one(".console-tools-row")
        assert row.item.lock_reason is None
        row.focus()
        await pilot.press("space")
        assert events == ["toggle:local:fs_write"]

        # Flip unlocked -> locked in place
        section.sync_state(locked_snap)
        assert section.recompose_count == 0
        assert section.query_one(".console-tools-row") is row
        assert row.item.lock_reason is ToolLockReason.READ_ONLY_BINDING
        await pilot.press("space")
        assert events == ["toggle:local:fs_write", "details:local:fs_write"]

        # Flip locked -> unlocked in place
        section.sync_state(unlocked_snap)
        assert section.recompose_count == 0
        assert row.item.lock_reason is None
        await pilot.press("space")
        assert events == [
            "toggle:local:fs_write",
            "details:local:fs_write",
            "toggle:local:fs_write",
        ]
