"""Regression tests for PR 1 Library UX audit P0 fixes (TASK-45400.1..7).

Covers:
- LIB-01 (TASK-45400.1): Mix-in delete confirmation modal & receipt formatting.
- LIB-02 (TASK-45400.2): 80x24 empty adaptive reader shows Items list full-stage.
- LIB-03 (TASK-45400.3): paper_light footer >=4.5:1, disabled Start Import >=3.0:1,
  high_contrast_yellow_black focused inputs >=4.5:1, resting/focused placeholders.
- LIB-04 (TASK-45400.4): F6 / Shift+F6 pane cycling across collapsed grips,
  New prompt, and Landing.
- LIB-05 (TASK-45400.5): Quit guard for active/queued local ingest jobs.
- LIB-06 (TASK-45400.6): Export omits inert media quality knob and shows honest note.
- LIB-07 (TASK-45400.7): Unified .is-active mode tabs and .is-selected Prompts/Skills
  rows plus Legible Disabled / non-colour focus CSS rules.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.app import App, ComposeResult
from textual.color import Color
from textual.containers import Horizontal
from textual.theme import BUILTIN_THEMES
from textual.widgets import Button, Input, Static

from tldw_chatbook.Library.library_conversation_reader_state import (
    ConversationReaderState,
)
from tldw_chatbook.Library.library_export_state import media_quality_helper_copy
from tldw_chatbook.Library.library_prompts_state import (
    PromptEditorState,
    PromptListRow,
    PromptsListState,
)
from tldw_chatbook.Library.library_skills_state import build_skill_editor_state
from tldw_chatbook.Utils.adaptive_reader_state import (
    AdaptiveReaderEffectiveLayout,
    AdaptiveReaderLayoutPreferences,
    AdaptiveReaderLayoutProfile,
    resolve_adaptive_reader_layout,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    LibraryAdaptiveReaderShell,
    resolve_adaptive_workbench_focus_targets,
    resolve_library_workbench_focus_targets,
)
from tldw_chatbook.Widgets.Library.library_conversation_reader import (
    LibraryConversationReader,
)
from tldw_chatbook.Widgets.Library.library_prompts_canvas import (
    LibraryPromptsListCanvas,
)
from tldw_chatbook.Widgets.Library.library_skill_work_pane import (
    LibrarySkillWorkPane,
)
from tldw_chatbook.Widgets.workbench_focus import (
    WorkbenchPaneTarget,
    focus_relative_workbench_pane,
)
from tldw_chatbook.css.Themes.themes import ALL_THEMES, _contrast_ratio, _ink, _parse

REPO_ROOT = Path(__file__).resolve().parents[2]
THEMES_BY_NAME = {theme.name: theme for theme in ALL_THEMES} | dict(BUILTIN_THEMES)


def test_lib03_footer_and_high_contrast_focus_fill_clear_wcag_aa() -> None:
    """LIB-03: AppFooterStatus on $panel and high_contrast_yellow_black focus fill."""
    for name in (
        "textual-dark",
        "textual-light",
        "paper_light",
        "high_contrast_yellow_black",
    ):
        theme = THEMES_BY_NAME[name]
        resolved = {**theme.to_color_system().generate(), **(theme.variables or {})}
        panel = Color.parse(resolved["panel"])
        surface = Color.parse(resolved["surface"])
        footer_fg = _ink(resolved["text-muted"], panel)
        assert _contrast_ratio(footer_fg, panel) >= 4.5, (name, footer_fg, panel)

        placeholder_fg = _ink(resolved["text-muted"], surface)
        assert _contrast_ratio(placeholder_fg, surface) >= 4.5, (
            name,
            placeholder_fg,
            surface,
        )

        focus_fill = _parse(resolved["tldw-focus-fill"])
        on_surface = surface + focus_fill
        focus_fg = _ink(resolved["text"], on_surface)
        assert _contrast_ratio(focus_fg, on_surface) >= 4.5, (
            name,
            focus_fg,
            on_surface,
        )

    # High-contrast theme's focus fill must be opaque so nested inputs cannot
    # double-composite it into a low-contrast mid-grey.
    hc = THEMES_BY_NAME["high_contrast_yellow_black"]
    hc_resolved = {**hc.to_color_system().generate(), **(hc.variables or {})}
    hc_fill = _parse(hc_resolved["tldw-focus-fill"])
    assert hc_fill.a == 1.0
    assert _contrast_ratio(Color.parse("#FFFF00"), hc_fill) >= 7.0


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_lib03_paper_light_footer_renders_readable_cells_in_compositor() -> None:
    """LIB-03: live rendered compositor cells for AppFooterStatus in paper_light."""
    widgets_css = (REPO_ROOT / "tldw_chatbook/css/components/_widgets.tcss").read_text(
        encoding="utf-8"
    )
    assert "background: $panel;" in widgets_css
    assert "background: $panel;" in AppFooterStatus.BUNDLED_CSS

    class _FooterApp(App[None]):
        DEFAULT_CSS = AppFooterStatus.BUNDLED_CSS

        def on_mount(self) -> None:
            for theme in ALL_THEMES:
                self.register_theme(theme)
            self.theme = "paper_light"

        def compose(self) -> ComposeResult:
            yield Static("Body")
            yield AppFooterStatus(show_token_count=False)

    app = _FooterApp()
    async with app.run_test(size=(100, 24)) as pilot:
        await pilot.pause()
        footer = app.query_one(AppFooterStatus)
        y = footer.region.y
        ratios: list[float] = []
        for segment in app.screen._compositor.render_strips()[y]:
            if any(ch.isalnum() for ch in segment.text) and segment.style:
                fg = segment.style.color
                bg = segment.style.bgcolor
                if fg and bg and fg.triplet and bg.triplet:
                    c_fg = Color(fg.triplet.red, fg.triplet.green, fg.triplet.blue)
                    c_bg = Color(bg.triplet.red, bg.triplet.green, bg.triplet.blue)
                    ratios.append(_contrast_ratio(c_fg, c_bg))
        assert ratios, "Expected rendered alphanumeric footer cells"
        assert min(ratios) >= 4.5, f"paper_light footer contrast dipped to {min(ratios):.2f}:1"


@pytest.mark.asyncio
async def test_lib04_f6_cycles_through_collapsed_grips_at_80x24() -> None:
    """LIB-04: resolve_adaptive_workbench_focus_targets substitutes collapsed grips."""

    class _ShellApp(App[None]):
        def __init__(self) -> None:
            super().__init__()
            self.layout = resolve_adaptive_reader_layout(
                80,
                AdaptiveReaderLayoutPreferences(),
                AdaptiveReaderLayoutProfile(
                    work_min_width=46,
                    list_grows=True,
                    list_first_when_empty=True,
                    list_stage_over_starved_work=True,
                ),
                reader_has_item=False,
            )

        def compose(self) -> ComposeResult:
            rail = Horizontal(Button("Rail item", id="library-rail-item"), id="library-rail")
            items = Horizontal(Input(id="library-media-filter"), id="library-canvas")
            work = Horizontal(Static("Select an item"), id="library-media-viewer")
            yield LibraryAdaptiveReaderShell(
                rail,
                items,
                work,
                self.layout,
                id_prefix="library-browse",
                library_label="Library",
                items_label="Items",
                id="test-adaptive-shell",
            )

    app = _ShellApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        shell = app.query_one("#test-adaptive-shell", LibraryAdaptiveReaderShell)
        # LIB-02 check: at 80x24 with nothing open, rail is collapsed and Items owns the stage.
        assert not shell.library.display
        assert shell.items.display
        assert shell.effective_layout.items_width == 70
        assert shell.effective_layout.reader_width == 0

        base = (
            WorkbenchPaneTarget("library-rail", ("library-rail-item",)),
            WorkbenchPaneTarget("library-canvas", ("library-media-filter",)),
            WorkbenchPaneTarget("library-media-viewer", ("library-media-back",)),
        )
        targets = resolve_adaptive_workbench_focus_targets(app.screen, base)
        assert targets[0].pane_id == "library-browse-library-grip"
        assert targets[1].pane_id == "library-canvas"

        # F6 moves between filter and collapsed library grip instead of sticking on one target.
        app.query_one("#library-media-filter", Input).focus()
        await pilot.pause()
        first = focus_relative_workbench_pane(app.screen, targets, direction=1)
        await pilot.pause()
        assert first is shell.library_grip
        second = focus_relative_workbench_pane(app.screen, targets, direction=1)
        await pilot.pause()
        assert second is app.query_one("#library-media-filter", Input)

        # Now collapse items (reader open at 80x24): F6 includes items_grip too.
        shell.sync_layout(
            AdaptiveReaderEffectiveLayout(
                library_open=False,
                items_open=False,
                library_width=0,
                items_width=0,
                reader_width=70,
                priority_pane=None,
            )
        )
        await pilot.pause()
        targets_open = resolve_adaptive_workbench_focus_targets(app.screen, base)
        assert targets_open[0].pane_id == "library-browse-library-grip"
        assert targets_open[1].pane_id == "library-browse-items-grip"


@pytest.mark.asyncio
async def test_lib07_mode_tabs_and_selected_prompt_row_expose_unified_active_state() -> None:
    """LIB-07: Conversations, Skills, and Prompts expose .is-active + non-colour cues."""

    class _ModeTabHarness(App[None]):
        def compose(self) -> ComposeResult:
            yield LibraryConversationReader(
                state=ConversationReaderState(mode="info")
            )
            yield LibrarySkillWorkPane(
                reader_mode="trust",
                mode="editor",
                editor_state=build_skill_editor_state(
                    {"name": "demo-skill", "description": "Demo", "body": "Body"}
                ),
            )
            yield LibraryPromptsListCanvas(
                state=PromptsListState(
                    rows=(
                        PromptListRow(
                            prompt_id=7,
                            name="Active Prompt",
                            secondary="Summary",
                            artifact_type="prompt",
                        ),
                    ),
                    count=1,
                    sort="newest",
                ),
                editor_state=PromptEditorState(
                    prompt_id=7,
                    name="Active Prompt",
                    author="",
                    details="Desc",
                    system_prompt="Sys",
                    user_prompt="User",
                    keywords_csv="",
                    version=1,
                    created="",
                    modified="",
                    artifact_type="prompt",
                ),
                editor_mode="advanced",
                mode="editor",
                id="prompts-editor-probe",
            )
            yield LibraryPromptsListCanvas(
                state=PromptsListState(
                    rows=(
                        PromptListRow(
                            prompt_id=7,
                            name="Active Prompt",
                            secondary="Summary",
                            artifact_type="prompt",
                        ),
                    ),
                    count=1,
                    sort="newest",
                ),
                editor_state=None,
                selected_prompt_id=7,
                mode="list",
                id="prompts-list-probe",
            )

    app = _ModeTabHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        conv_read = app.query_one("#library-conversation-reader-read", Button)
        conv_info = app.query_one("#library-conversation-reader-info", Button)
        assert conv_info.has_class("is-active")
        assert not conv_read.has_class("is-active")
        assert str(conv_info.label).startswith("✓ ")
        assert not str(conv_read.label).startswith("✓ ")

        skill_trust = app.query_one("#library-skill-mode-trust", Button)
        skill_overview = app.query_one("#library-skill-mode-overview", Button)
        assert skill_trust.has_class("is-active")
        assert not skill_overview.has_class("is-active")
        assert str(skill_trust.label).startswith("✓ ")

        prompt_editor = app.query_one("#prompts-editor-probe", LibraryPromptsListCanvas)
        prompt_adv = app.query_one("#library-prompt-mode-advanced", Button)
        prompt_basic = app.query_one("#library-prompt-mode-basic", Button)
        prompt_info = app.query_one("#library-prompt-mode-info", Button)
        assert prompt_adv.has_class("is-active")
        assert not prompt_basic.has_class("is-active")
        assert str(prompt_adv.label).startswith("✓ ")

        # In-place set_editor_mode updates both .is-active and "✓ " tab labels.
        await prompt_editor.set_editor_mode("info")
        await pilot.pause()
        assert prompt_info.has_class("is-active")
        assert not prompt_adv.has_class("is-active")
        assert str(prompt_info.label).startswith("✓ ")
        assert not str(prompt_adv.label).startswith("✓ ")

        await prompt_editor.set_editor_mode("basic")
        await pilot.pause()
        assert prompt_basic.has_class("is-active")
        assert not prompt_info.has_class("is-active")
        assert str(prompt_basic.label).startswith("✓ ")
        assert not str(prompt_info.label).startswith("✓ ")

        # List canvas with editor_state=None highlights via selected_prompt_id.
        prompt_row = app.query_one("#library-prompt-row-7", Button)
        assert prompt_row.has_class("is-selected")
        assert str(prompt_row.label).startswith("› ")


def test_lib04_resolve_library_workbench_focus_targets_covers_create_note() -> None:
    """LIB-04: New note route resolves through the Notes adaptive target tuple."""
    from types import SimpleNamespace

    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_CREATE_NOTE

    notes_targets = (
        WorkbenchPaneTarget("library-rail", ("library-rail-item",)),
        WorkbenchPaneTarget("library-notes-list", ("library-notes-filter",)),
        WorkbenchPaneTarget("library-notes-editor", ("note-title-input",)),
    )
    fallback = (WorkbenchPaneTarget("library-rail", ("library-rail-item",)),)
    screen = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_CREATE_NOTE,
        _artifacts_controller=None,
        _MEDIA_WORKBENCH_FOCUS_TARGETS=fallback,
        _COLLECTIONS_WORKBENCH_FOCUS_TARGETS=fallback,
        _CONVERSATION_WORKBENCH_FOCUS_TARGETS=fallback,
        _NOTES_WORKBENCH_FOCUS_TARGETS=notes_targets,
        _PROMPTS_WORKBENCH_FOCUS_TARGETS=fallback,
        _SKILLS_WORKBENCH_FOCUS_TARGETS=fallback,
        _WORKBENCH_FOCUS_TARGETS=fallback,
        query=lambda *_a, **_kw: (),
    )
    assert resolve_library_workbench_focus_targets(screen) == notes_targets


def test_lib06_export_media_quality_helper_never_promises_binary_files() -> None:
    """LIB-06: media_quality_helper_copy honestly states text + keywords only."""
    for quality in ("thumbnail", "compressed", "original", "unknown"):
        note = media_quality_helper_copy(quality)
        assert "text and keywords only" in note.lower()
        assert "not included" in note.lower()


def test_collections_filters_open_respects_user_collapse_and_narrow_capture_pick() -> None:
    """PR #4023 review: filter-open promotion never overrides grip collapse or narrow pick."""
    import dataclasses
    from types import SimpleNamespace

    from tldw_chatbook.UI.Library_Modules.library_collections_controller import (
        LIBRARY_COLLECTIONS_READER_PROFILE,
        LibraryCollectionsController,
    )
    from tldw_chatbook.Utils.adaptive_reader_state import (
        AdaptiveReaderLayoutPreferences,
        resolve_adaptive_reader_layout,
    )

    prefs = AdaptiveReaderLayoutPreferences(library_open=True, items_open=True)
    capture_ctrl = SimpleNamespace(state=SimpleNamespace(selected_identity="cap-1"))
    stub = SimpleNamespace(
        _library_collections_capture_controller=capture_ctrl,
        _library_collections_filters_open=True,
        _library_collections_reader_preferences=prefs,
    )
    resolve = LibraryCollectionsController._resolve_library_collections_reader_layout

    # 1. Explicit user collapse via grip (items_open=False) must be respected even with Filters open.
    wide_prev = resolve_adaptive_reader_layout(
        160, prefs, LIBRARY_COLLECTIONS_READER_PROFILE, reader_has_item=True
    )
    assert wide_prev.items_open and wide_prev.reader_width > 0
    stub._library_collections_reader_preferences = AdaptiveReaderLayoutPreferences(
        library_open=True, items_open=False
    )
    collapsed = resolve(stub, 160, previous=wide_prev, priority=None)
    assert not collapsed.items_open

    # 2. Narrow viewport (80 cols) with Items holding the stage:
    #    - Refresh/Clear while Filters open (keep_filters=True) keeps Items on stage.
    stub._library_collections_reader_preferences = AdaptiveReaderLayoutPreferences(
        library_open=True, items_open=True
    )
    narrow_items = resolve_adaptive_reader_layout(
        80,
        stub._library_collections_reader_preferences,
        LIBRARY_COLLECTIONS_READER_PROFILE,
        priority="items",
        reader_has_item=True,
    )
    assert narrow_items.items_open and narrow_items.reader_width == 0
    kept = resolve(stub, 80, previous=narrow_items, priority=None)
    assert kept.items_open and kept.reader_width == 0

    #    - Picking a capture clears priority_pane=None and passes keep_filters=False; reader takes stage.
    after_pick_prev = dataclasses.replace(narrow_items, priority_pane=None)
    picked = resolve(
        stub, 80, previous=after_pick_prev, priority=None, keep_filters=False
    )
    assert not picked.items_open and picked.reader_width > 0


def test_lib04_resolve_library_workbench_focus_targets_matches_file_notes_shell() -> None:
    """PR #4023 review: Folder files matches #library-file-notes-reader-shell's items pane."""
    from types import SimpleNamespace

    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
    from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
        LibraryAdaptiveReaderShell,
    )

    notes_targets = (
        WorkbenchPaneTarget("library-rail", ("library-rail-item",)),
        WorkbenchPaneTarget("library-canvas", ("library-notes-filter",)),
        WorkbenchPaneTarget("library-note-work-pane", ("library-note-save",)),
    )
    fallback = (WorkbenchPaneTarget("library-rail", ("library-rail-item",)),)
    fake_shell = SimpleNamespace(
        is_mounted=True,
        display=True,
        library=SimpleNamespace(display=False),
        library_grip=SimpleNamespace(display=True, id="file-notes-library-grip"),
        items=SimpleNamespace(id="file-notes-navigator", display=False),
        items_grip=SimpleNamespace(display=True, id="file-notes-items-grip"),
    )
    screen = SimpleNamespace(
        _library_selected_row_id=LIBRARY_ROW_BROWSE_NOTES,
        _artifacts_controller=None,
        _file_notes_active=lambda: True,
        _notes_state=SimpleNamespace(
            file_notes_reader_preferences=SimpleNamespace(
                library_open=True, items_open=True
            )
        ),
        _MEDIA_WORKBENCH_FOCUS_TARGETS=fallback,
        _COLLECTIONS_WORKBENCH_FOCUS_TARGETS=fallback,
        _CONVERSATION_WORKBENCH_FOCUS_TARGETS=fallback,
        _NOTES_WORKBENCH_FOCUS_TARGETS=notes_targets,
        _PROMPTS_WORKBENCH_FOCUS_TARGETS=fallback,
        _SKILLS_WORKBENCH_FOCUS_TARGETS=fallback,
        _WORKBENCH_FOCUS_TARGETS=fallback,
        query=lambda cls: (fake_shell,) if cls is LibraryAdaptiveReaderShell else (),
    )
    resolved = resolve_library_workbench_focus_targets(screen)
    assert resolved[0].pane_id == "file-notes-library-grip"
    assert resolved[1].pane_id == "file-notes-items-grip"


def test_skill_work_pane_restore_workflow_focus_covers_overview_mode() -> None:
    """PR #4023 review: overview/edit/files editor modes restore focus instead of None."""
    from types import SimpleNamespace

    from tldw_chatbook.Widgets.Library.library_skill_work_pane import (
        LibrarySkillWorkPane,
    )

    focused_targets: list[str] = []

    class _FakeBtn:
        disabled = False

        def __init__(self, selector: str) -> None:
            self._selector = selector

        def focus(self) -> None:
            focused_targets.append(self._selector)

    class _FakeQuery(list):
        def first(self):
            return self[0]

    # TASK-34000.36: the restore focuses through ``screen.set_focus`` (at
    # once, so a second recompose's restore sees it), or ``focus()``.
    screen_stub = SimpleNamespace(
        set_focus=lambda widget: focused_targets.append(widget._selector)
    )
    pane = SimpleNamespace(
        is_attached=True,
        is_on_screen=True,
        _recompose_required=False,
        app=SimpleNamespace(focused=None, screen=screen_stub),
        screen=screen_stub,
        import_open=False,
        import_in_flight=False,
        import_review_name="",
        mode="editor",
        reader_mode="overview",
        query=lambda sel: _FakeQuery([_FakeBtn(sel)])
        if sel == "#library-skill-mode-overview"
        else _FakeQuery(),
    )
    LibrarySkillWorkPane.restore_workflow_focus(pane)
    assert focused_targets == ["#library-skill-mode-overview"]


@pytest.mark.asyncio
async def test_lib07_collections_and_conversations_mounted_focus_and_disabled_css() -> (
    None
):
    """LIB-07: Collections and Conversations cascade keeps non-colour focus & legible disabled."""
    from textual.containers import Vertical

    class _LibraryCascadeApp(App[None]):
        CSS_PATH = [
            str(REPO_ROOT / "tldw_chatbook/css/tldw_cli_modular.tcss"),
            str(REPO_ROOT / "tldw_chatbook/css/screen_agentic_library.tcss"),
        ]

        def compose(self) -> ComposeResult:
            with Vertical(id="library-collections-scopes"):
                yield Button(
                    "All items",
                    id="scope-btn",
                    classes="library-collections-scope-row",
                )
                yield Button(
                    "Disabled scope",
                    id="scope-disabled",
                    classes="library-collections-scope-row",
                    disabled=True,
                )
            with Vertical(id="library-collections-items"):
                with Horizontal(id="library-collections-items-toolbar"):
                    yield Button("Filters", id="collections-items-action")
                    yield Button(
                        "Disabled filter",
                        id="collections-items-disabled",
                        disabled=True,
                    )
                yield Button(
                    "Saved article",
                    id="collections-item-row",
                    classes="library-collections-item-row",
                )
            with Vertical(id="library-collections-work"):
                with Horizontal(id="library-collections-primary-toolbar"):
                    yield Button("Summarize", id="collections-work-action")
            with Vertical(id="library-conversations-canvas"):
                yield Button(
                    "Archive selected",
                    id="library-conversations-archive-selected",
                )
                yield Button(
                    "Restore selected",
                    id="library-conversations-restore-selected",
                    disabled=True,
                )

    app = _LibraryCascadeApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        for btn_id in (
            "#collections-items-action",
            "#collections-work-action",
            "#library-conversations-archive-selected",
        ):
            btn = app.query_one(btn_id, Button)
            btn.focus()
            await pilot.pause()
            assert btn.styles.outline_left[0] == "heavy", (
                btn_id,
                btn.styles.outline_left,
            )
            assert btn.styles.outline_right[0] == "heavy", (
                btn_id,
                btn.styles.outline_right,
            )

        for row_id in ("#scope-btn", "#collections-item-row"):
            row = app.query_one(row_id, Button)
            row.focus()
            await pilot.pause()
            assert row.styles.border_left[0] == "thick", (
                row_id,
                row.styles.border_left,
            )

        for disabled_id in (
            "#scope-disabled",
            "#collections-items-disabled",
            "#library-conversations-restore-selected",
        ):
            btn = app.query_one(disabled_id, Button)
            assert btn.styles.opacity == 1.0, (disabled_id, btn.styles.opacity)
            assert btn.styles.text_opacity == 1.0, (
                disabled_id,
                btn.styles.text_opacity,
            )
