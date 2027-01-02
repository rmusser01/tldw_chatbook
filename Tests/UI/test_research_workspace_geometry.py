"""Production-CSS geometry evidence for the Research Workspace shell."""

from __future__ import annotations

from html import unescape
import re
from types import SimpleNamespace

import pytest
from textual.widgets import Button, Input, Select, Static
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from Tests.UI.library_quit_guard_support import _settings_without_splash, _until
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from Tests.app_module_patches import patch_app_global


# The real footer reads configuration registered during application bootstrap.
pytestmark = pytest.mark.bootstrap_profile


class _ProductionWorkspaceHarness(ConsolidatedCSSApp):
    CSS_PATH = list(APP_STYLESHEETS)

    async def on_mount(self) -> None:
        from tldw_chatbook.UI.Screens.research_workspace_screen import (
            ResearchWorkspaceScreen,
        )

        await self.push_screen(ResearchWorkspaceScreen(SimpleNamespace()))


class _ProductionRunsHarness(ConsolidatedCSSApp):
    CSS_PATH = list(APP_STYLESHEETS)

    async def on_mount(self) -> None:
        from tldw_chatbook.UI.Screens.research_screen import ResearchScreen

        await self.push_screen(ResearchScreen(SimpleNamespace()))


def _painted_text(svg: str) -> str:
    """Flatten the screenshot's encoded SVG text nodes for frame assertions."""
    plain = unescape(re.sub(r"<[^>]+>", " ", svg)).replace("\N{NO-BREAK SPACE}", " ")
    return " ".join(plain.split())


@pytest.mark.asyncio
async def test_mounted_chat_controls_remain_reachable_through_all_supported_widths(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(160, 40)) as pilot:
            screen, composer = await open_chat(app, pilot)
            composer.load_text("Persistent geometry draft")
            controls = screen.query_one("#research-chat-mode", Select)
            controls.value = "rag"
            send = screen.query_one("#research-chat-send", Button)
            send.press()
            status = screen.query_one("#research-chat-status", Static)
            await _until(
                pilot,
                lambda: "selected ready source" in str(status.render()),
                "grounded blocker",
            )
            for width, height in (
                (160, 40),
                (120, 30),
                (100, 30),
                (84, 24),
                (80, 24),
                (60, 20),
            ):
                await pilot.resize_terminal(width, height)
                composer.focus()
                await pilot.pause()
                composer.scroll_visible(animate=False, top=True, immediate=True)
                await pilot.pause()
                assert app.focused is composer
                assert composer.text == "Persistent geometry draft"
                assert controls.value == "rag"
                pane = screen.query_one("#research-chat-scroll")
                painted = _painted_text(app.export_screenshot(simplify=True))
                assert "geometry draft" in painted, (
                    f"{width}x{height}: composer {composer.region}, pane {pane.region}, "
                    f"scroll {pane.scroll_y}/{pane.max_scroll_y}\n{painted[-3000:]}"
                )
                assert "selected ready" in painted

            screen.query_one("#research-chat-model", Input).value = "model"
            screen.query_one("#research-chat-provider", Input).value = "fixture"
            controls.value = "auto"
            send.press()
            await _until(
                pilot, lambda: "Answer saved" in str(status.render()), "saved answer"
            )
            citation = screen.query_one("#research-chat-citations", Button)
            await _until(pilot, lambda: not citation.disabled, "saved message selected")
            citation.focus()
            await pilot.press("enter")
            await _until(
                pilot,
                lambda: (
                    app.screen is not screen
                    and bool(list(app.screen.query("#research-chat-citations-close")))
                ),
                "citation modal",
            )
            assert "No citations" in _painted_text(app.export_screenshot(simplify=True))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "visible_panes"),
    [
        ((160, 40), ("sources", "chat", "studio")),
        ((120, 30), ("sources", "chat")),
        ((100, 30), ("sources", "chat")),
        ((84, 24), ("chat",)),
        ((80, 24), ("chat",)),
        ((60, 20), ("chat",)),
    ],
)
async def test_production_hierarchy_paints_contained_workspace_frames(
    size: tuple[int, int], visible_panes: tuple[str, ...]
) -> None:
    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        grid = screen.query_one("#research-workspace-grid")
        painted = _painted_text(app.export_screenshot(simplify=True))

        assert "Research Workspace" in painted
        assert "Workspace data:" in painted
        assert "Processing:" in painted
        assert "Local selected · Recovery required" in painted
        assert "Setup required" not in painted
        assert "Restart after local storage is available." in painted
        for pane_id in visible_panes:
            pane = screen.query_one(f"#research-{pane_id}-pane")
            assert pane.display
            assert pane.region.width > 0 and pane.region.height > 0
            assert grid.content_region.contains_region(pane.region), (size, pane_id)
            assert screen.region.contains_region(pane.region), (size, pane_id)

        for pane_id in {"sources", "chat", "studio"} - set(visible_panes):
            assert not screen.query_one(f"#research-{pane_id}-pane").display


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", [(160, 40), (120, 30), (100, 30), (84, 24), (80, 24), (60, 20)]
)
async def test_active_sources_keeps_essential_controls_painted_and_reachable(
    size: tuple[int, int],
) -> None:
    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        sources = screen.query_one("#research-sources-pane")
        if not sources.display:
            screen.query_one("#research-pane-mode-sources", Button).press()
            await pilot.pause()
        painted = _painted_text(app.export_screenshot(simplify=True))

        assert sources.display
        assert screen.region.contains_region(sources.region)
        for selector in (
            "#research-sources-heading",
            "#research-source-add",
            "#research-source-refresh",
        ):
            widget = screen.query_one(selector)
            label = str(getattr(widget, "label", "Sources"))
            assert widget.content_size.width >= len(label), (size, selector)
            assert sources.region.contains_region(widget.region), (size, selector)
        for text in (
            "Add Sources",
            "Quick add URL",
            "Filter current page",
            "Select all",
            "No workspace selected",
        ):
            assert text in painted, (size, text, painted)
        for widget_id in (
            "research-source-add",
            "research-source-search",
            "research-source-select-all",
            "research-source-recovery",
        ):
            widget = screen.query_one(f"#{widget_id}")
            assert (
                widget.display and widget.region.width > 0 and widget.region.height > 0
            )
            assert sources.region.overlaps(widget.region), (
                size,
                widget_id,
                widget.region,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", [(160, 40), (120, 30), (100, 30), (84, 24), (80, 24), (60, 20)]
)
async def test_active_studio_quick_note_actions_reflow_and_focus_into_view(
    size: tuple[int, int],
) -> None:
    from tldw_chatbook.Research_Workspace import (
        QualifiedWorkspaceRef,
        ResearchCapability,
        ResearchQuickNote,
        WorkspaceDataSource,
    )
    from tldw_chatbook.UI.Research_Workspace_Modules.quick_notes_section import (
        ResearchQuickNotesSection,
    )

    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        studio = screen.query_one("#research-studio-pane")
        if not studio.display:
            screen.query_one("#research-pane-mode-studio", Button).press()
            await pilot.pause()
        section = studio.query_one(ResearchQuickNotesSection)
        ref = QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "geometry")
        available = ResearchCapability(True, "available", "Available.", "notes")
        section.sync_workspace(ref)
        section.sync_capabilities(
            {
                name: available
                for name in ("list_notes", "get_note", "save_note", "delete_note")
            }
        )
        section.sync_note(
            ResearchQuickNote(
                ref=ref,
                note_id="geometry-note",
                title="Geometry",
                content="Body",
                version=1,
            )
        )
        section.query_one("#research-quick-note-clear", Button).press()
        await pilot.pause()

        for widget_id in (
            "research-quick-note-save",
            "research-quick-note-delete",
            "research-quick-note-download",
            "research-quick-note-clear",
            "research-quick-note-undo",
        ):
            action = section.query_one(f"#{widget_id}", Button)
            assert not action.disabled, (size, widget_id)
            assert (
                action.display and action.region.width > 0 and action.region.height > 0
            )
            action.focus()
            await pilot.pause()
            assert app.focused is action, (size, widget_id)
            assert studio.region.overlaps(action.region), (
                size,
                widget_id,
                studio.region,
                action.region,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(160, 40), (60, 20)])
async def test_production_runs_window_stays_inside_remaining_screen_content(
    size: tuple[int, int],
) -> None:
    """The shared mode strip must not make the legacy 100%-high Runs window clip."""
    app = _ProductionRunsHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        content = screen.query_one("#screen-content")
        mode_strip = screen.query_one("#research-mode-strip")
        window = screen.query_one("#research-window")

        assert window.region.y >= mode_strip.region.bottom
        assert content.content_region.contains_region(window.region), (
            size,
            content.content_region,
            window.region,
        )


@pytest.mark.asyncio
async def test_wide_chat_uses_grid_except_two_fixed_reveal_handles() -> None:
    from textual.widgets import Button

    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]

        def painted_handle(widget_id):
            bounds = screen.query_one(f"#{widget_id}", Button).region
            strips = screen._compositor.render_strips()
            return [strips[y].crop(bounds.x, bounds.right).text for y in range(bounds.y, bounds.bottom)]

        assert "<---" in painted_handle("research-sources-collapse")
        assert "--->" in painted_handle("research-studio-collapse")
        screen.query_one("#research-sources-collapse", Button).focus()
        await pilot.pause()
        assert "<---" in painted_handle("research-sources-collapse")
        screen.query_one("#research-sources-collapse", Button).press()
        screen.query_one("#research-studio-collapse", Button).press()
        await pilot.pause()

        grid = screen.query_one("#research-workspace-grid")
        chat = screen.query_one("#research-chat-pane")
        sources_handle = screen.query_one("#research-sources-handle")
        studio_handle = screen.query_one("#research-studio-handle")

        assert not screen.query_one("#research-sources-pane").display
        assert chat.display
        assert not screen.query_one("#research-studio-pane").display
        assert sources_handle.region.width == 4
        assert studio_handle.region.width == 4
        assert chat.region.width == grid.content_region.width - 8
        assert "--->" in painted_handle("research-sources-reveal")
        assert "<---" in painted_handle("research-studio-reveal")
        screen.query_one("#research-sources-reveal", Button).focus()
        await pilot.pause()
        assert "--->" in painted_handle("research-sources-reveal")


@pytest.mark.asyncio
async def test_control_inventory_and_keyboard_reach_across_terminal_sizes():
    from Tests.UI.test_task_25822_disabled_button_contrast import _contrast, _painted
    from tldw_chatbook.Research_Workspace.action_registry import RESEARCH_ACTIONS
    from tldw_chatbook.Research_Workspace.contracts import (
        QualifiedWorkspaceRef, ResearchCapability, WorkspaceDataSource,
    )
    from tldw_chatbook.UI.Research_Workspace_Modules.copy_dialog import ResearchWorkspaceActions
    from tldw_chatbook.UI.Research_Workspace_Modules.help_menu import ResearchHelpMenu
    from tldw_chatbook.UI.Research_Workspace_Modules.more_outputs_dialog import ResearchMoreOutputs
    from textual.content import Content

    server = QualifiedWorkspaceRef(WorkspaceDataSource.SERVER, "study", "lab", "account")
    ready = ResearchCapability(True, "available", "Ready [now] [/b].", "Server")
    workspace = ResearchWorkspaceActions(
        server, authority=WorkspaceDataSource.SERVER, catalog_ready=True,
        capabilities={key: ready for key in ("create", "update", "archive")},
        can_copy=True, can_share=True, presentation_available=True, pinned=False,
    )
    help_menu = ResearchHelpMenu(QualifiedWorkspaceRef(WorkspaceDataSource.LOCAL, "study"))
    outputs = ResearchMoreOutputs(server, dict.fromkeys(RESEARCH_ACTIONS, ready))
    expected = (
        (workspace, "research-action-", {
            "new", "archived", "templates", "settings-workspaces", "rename", "duplicate", "archive", "delete-server",
            "recent", "pinned", "pin", "banner", "split", "console", "collections", "bibtex",
            "import", "export", "copy-local", "share", "receipts", "close",
        }),
        (help_menu, "research-help-", {
            "tour", "keyboard", "status", "console", "agent-task", "acp-history", "sandbox",
            "mcp", "provider", "library", "artifacts", "study", "settings-workspaces", "speech", "runs", "close",
        }),
        (outputs, "research-more-", {
            "mind-map", "timeline", "data-table", "slides", "audio-summary", "executive-brief",
            "literature-matrix", "corpus-gap-finder", "evidence-bound-hypotheses", "research-proposal-pack", "close",
        }),
    )
    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=(160, 40)) as pilot:
        await pilot.pause()
        for modal, prefix, actions in expected:
            await app.push_screen(modal)
            buttons = list(modal.query(Button))
            actual = [button.id.removeprefix(prefix) for button in buttons]
            assert len(actual) == len(actions) and set(actual) == actions
            if modal is outputs:
                slides = modal.query_one("#research-more-slides", Button)
                assert "Ready [now] [/b]." in Content.from_markup(slides.tooltip).plain
            for width, height in ((160, 40), (120, 30), (100, 30), (84, 24), (80, 24), (60, 20)):
                await pilot.resize_terminal(width, height)
                enabled = [button for button in buttons if not button.disabled]
                visited = set()
                for _ in modal.focus_chain:
                    await pilot.press("tab")
                    button = app.focused
                    if not isinstance(button, Button):
                        assert button.name
                        continue
                    assert button in enabled and str(button.label).strip()
                    assert 0 <= button.region.y < button.region.bottom <= height, ((width, height), button.id)
                    visited.add(button)
                assert visited == set(enabled), ((width, height), prefix)
            if modal is workspace:
                duplicate = modal.query_one("#research-action-duplicate", Button)
                duplicate.scroll_visible(animate=False, top=True, immediate=True, force=True)
                await pilot.pause()
                assert duplicate.disabled and _contrast(*_painted(app, duplicate)) >= 3
                assert "Server Workspaces has no verified duplicate." in _painted_text(
                    app.export_screenshot(simplify=True)
                )
            await pilot.press("escape")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(220, 50), (120, 30), (80, 24)])
async def test_production_runs_view_lays_out_vertically_with_usable_regions(
    size: tuple[int, int],
) -> None:
    """TASK-31795 regression: the global ``.window`` rule forces
    ``layout: horizontal``, which crushed the (Vertical-subclassing)
    ResearchWindow's five sections into one squashed row -- toolbar and
    create-row at width 1, ``#research-body`` pushed off-screen entirely.
    The Runs view must stack vertically and give the run list + detail
    body the remaining height."""
    app = _ProductionRunsHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        content = screen.query_one("#screen-content")
        window = screen.query_one("#research-window")
        toolbar = screen.query_one("#research-toolbar")
        create_row = screen.query_one("#research-create-row")
        body = screen.query_one("#research-body")
        run_list = screen.query_one("#research-run-list")
        detail = screen.query_one("#research-detail-panel")

        # Vertical stacking: each section starts below the previous one.
        assert create_row.region.y >= toolbar.region.bottom, (size, create_row.region)
        assert body.region.y >= create_row.region.bottom, (size, body.region)

        # Full-width rows with usable heights -- the bug left them 1 cell wide.
        for section in (toolbar, create_row, body):
            assert section.region.width == window.content_region.width, (
                size,
                section.region,
            )
            assert section.region.height > 0, (size, section.region)
        assert content.content_region.contains_region(body.region), (
            size,
            content.content_region,
            body.region,
        )

        # The list/detail split owns the remaining height and stays on screen
        # (the bug parked #research-body at x=239 on a 220-column terminal).
        assert body.region.height >= 5, (size, body.region)
        assert run_list.region.width > 0 and detail.region.width > 0, (
            size,
            run_list.region,
            detail.region,
        )
        assert detail.region.x >= run_list.region.right, (
            size,
            run_list.region,
            detail.region,
        )


@pytest.mark.asyncio
async def test_production_runs_view_paints_create_and_detail_controls() -> None:
    """TASK-31795 regression: with the collapsed layout nothing was
    reachable. Assert the create-run controls and the detail-panel action
    rows paint on screen with clickable regions at a roomy size."""
    app = _ProductionRunsHarness()
    async with app.run_test(size=(220, 50)) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        painted = _painted_text(app.export_screenshot(simplify=True))
        for text in (
            "Research Sessions",
            "Refresh",
            "Research question",
            "Create Run",
            "No research run selected",
            "Resume",
            "Approve Checkpoint",
        ):
            assert text in painted, (text, painted)

        content_region = screen.query_one("#screen-content").content_region
        for widget_id in (
            "research-source-select",
            "research-refresh-runs",
            "research-query-input",
            "research-create-run",
            "research-run-list",
            "research-run-detail",
            "research-resume-run",
            "research-followup-input",
        ):
            widget = screen.query_one(f"#{widget_id}")
            assert widget.region.width > 0 and widget.region.height > 0, (
                widget_id,
                widget.region,
            )
            assert content_region.contains_region(widget.region), (
                widget_id,
                content_region,
                widget.region,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(160, 40), (80, 24)])
async def test_saved_output_and_message_sections_are_as_tall_as_their_controls(
    size: tuple[int, int],
) -> None:
    from textual.widgets import Collapsible

    app = _ProductionWorkspaceHarness()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        screen = app.screen_stack[-1]
        for pane, section_name in (
            ("studio", "ResearchSavedOutputsSection"),
            ("chat", "ResearchSavedMessagesSection"),
        ):
            if not screen.query_one(f"#research-{pane}-pane").display:
                screen.query_one(f"#research-pane-mode-{pane}", Button).press()
            section = screen.query_one(section_name)
            for ancestor in section.ancestors:
                if isinstance(ancestor, Collapsible):
                    ancestor.collapsed = False
            await pilot.pause()
            shown = [child for child in section.children if child.display]
            assert len(shown) > 2, (size, section_name)
            for child in shown:
                assert section.region.contains_region(child.region), (size, child)
            # Nothing but a row of margin may follow the last control.
            assert section.region.bottom - shown[-1].region.bottom <= 2, (size, section)
