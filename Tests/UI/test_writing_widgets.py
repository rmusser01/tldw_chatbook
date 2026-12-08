from __future__ import annotations

from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import Button, Input, Static
from textual.widgets.text_area import Selection

from Tests.UI.consolidated_css import APP_STYLESHEETS
from tldw_chatbook.Widgets.Writing.writing_leader_popup import WritingLeaderPopup
from tldw_chatbook.Widgets.Writing.writing_outline_rail import WritingOutlineRail
from tldw_chatbook.Widgets.Writing.writing_prose_editor import WritingProseEditor
from tldw_chatbook.Widgets.detach_safe_text_area import DetachSafeTextArea
from tldw_chatbook.Writing_Interop.writing_normalizers import (
    normalize_writing_structure,
)


class _EditorHarness(App[None]):
    BINDINGS = [
        Binding("f6", "app_f6", "Next Pane", show=False),
        Binding("f7", "app_f7", "Meetings", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.edited_events: list[int] = []
        self.save_events: int = 0
        self.leader_actions: list[str] = []
        self.leader_dismissed: int = 0
        self.app_keys: list[str] = []

    def compose(self) -> ComposeResult:
        yield WritingProseEditor(id="ed")
        yield Button("Other", id="other")
        yield WritingLeaderPopup(id="leader")

    def action_app_f6(self) -> None:
        self.app_keys.append("f6")

    def action_app_f7(self) -> None:
        self.app_keys.append("f7")

    def on_writing_prose_editor_prose_edited(
        self, event: WritingProseEditor.ProseEdited
    ) -> None:
        self.edited_events.append(event.word_count)

    def on_writing_prose_editor_save_requested(
        self, _: WritingProseEditor.SaveRequested
    ) -> None:
        self.save_events += 1

    def on_writing_leader_popup_leader_action_selected(
        self, event: WritingLeaderPopup.LeaderActionSelected
    ) -> None:
        self.leader_actions.append(event.action_id)

    def on_writing_leader_popup_leader_dismissed(
        self, _: WritingLeaderPopup.LeaderDismissed
    ) -> None:
        self.leader_dismissed += 1


class _OutlineHarness(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.opened_scenes: list[str] = []
        self.metadata_edits: list[dict[str, Any]] = []
        self.create_children: list[dict[str, Any]] = []
        self.renames: list[dict[str, Any]] = []
        self.deletes: list[dict[str, Any]] = []
        self.reorders: list[tuple[dict[str, Any], int]] = []
        self.return_to_editor_count: int = 0

    def compose(self) -> ComposeResult:
        yield WritingOutlineRail(id="rail")

    def on_writing_outline_rail_scene_open_requested(
        self, event: WritingOutlineRail.SceneOpenRequested
    ) -> None:
        self.opened_scenes.append(event.scene_id)

    def on_writing_outline_rail_metadata_edit_requested(
        self, event: WritingOutlineRail.MetadataEditRequested
    ) -> None:
        self.metadata_edits.append(event.node)

    def on_writing_outline_rail_create_child_requested(
        self, event: WritingOutlineRail.CreateChildRequested
    ) -> None:
        self.create_children.append(event.parent_node)

    def on_writing_outline_rail_rename_requested(
        self, event: WritingOutlineRail.RenameRequested
    ) -> None:
        self.renames.append(event.node)

    def on_writing_outline_rail_delete_requested(
        self, event: WritingOutlineRail.DeleteRequested
    ) -> None:
        self.deletes.append(event.node)

    def on_writing_outline_rail_reorder_requested(
        self, event: WritingOutlineRail.ReorderRequested
    ) -> None:
        self.reorders.append((event.node, event.direction))

    def on_writing_outline_rail_return_to_editor_requested(
        self, _: WritingOutlineRail.ReturnToEditorRequested
    ) -> None:
        self.return_to_editor_count += 1


def _sample_outline() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    projects = [
        {"id": "proj-1", "title": "Novel [Draft]", "version": 1, "source": "local"},
        {"id": "proj-2", "title": "Short Stories", "version": 1, "source": "local"},
    ]
    structure: dict[str, Any] = {
        "source": "local",
        "project_id": "proj-1",
        "project": projects[0],
        "manuscripts": [
            {
                "manuscript": {
                    "id": "ms-1",
                    "title": "Book One",
                    "version": 2,
                    "sort_order": 0,
                },
                "chapters": [
                    {
                        "chapter": {
                            "id": "ch-1",
                            "title": "Chapter 1 [Intro]",
                            "version": 1,
                            "sort_order": 0,
                        },
                        "scenes": [
                            {
                                "id": "sc-1",
                                "title": "Opening Scene",
                                "version": 3,
                                "sort_order": 0,
                            },
                            {
                                "id": "sc-2",
                                "title": "Second Scene",
                                "version": 1,
                                "sort_order": 1,
                            },
                        ],
                    }
                ],
                "direct_scenes": [
                    {
                        "id": "sc-direct",
                        "title": "Prologue [Direct]",
                        "version": 1,
                        "sort_order": 0,
                    }
                ],
            }
        ],
        "unassigned_chapters": [
            {
                "chapter": {
                    "id": "ch-unassigned",
                    "title": "Loose Chapter",
                    "version": 1,
                    "sort_order": 0,
                },
                "scenes": [
                    {
                        "id": "sc-loose",
                        "title": "Loose Scene",
                        "version": 1,
                        "sort_order": 0,
                    }
                ],
            }
        ],
    }
    return projects, structure


@pytest.mark.asyncio
async def test_prose_editor_hydration_does_not_mark_dirty_and_does_not_bind_f6_f7() -> (
    None
):
    app = _EditorHarness()
    async with app.run_test() as pilot:
        ed = app.query_one("#ed", WritingProseEditor)
        bound_keys = {b.key for b in ed.BINDINGS}
        assert "f6" not in bound_keys
        assert "f7" not in bound_keys
        ed.load_scene_text("One two three.")
        await pilot.pause()
        assert app.edited_events == []
        ed.focus()
        await pilot.press("a")
        await pilot.pause()
        assert len(app.edited_events) >= 1
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.save_events == 1


@pytest.mark.asyncio
async def test_prose_editor_releases_f6_and_f7_at_runtime_and_ctrl_s_is_focus_scoped() -> (
    None
):
    app = _EditorHarness()
    async with app.run_test() as pilot:
        ed = app.query_one("#ed", WritingProseEditor)
        other = app.query_one("#other", Button)
        assert isinstance(ed, DetachSafeTextArea)
        assert ed.soft_wrap is True
        assert ed.show_line_numbers is False
        assert ed.language in (None, "markdown")

        ed.load_scene_text("First line\nSecond line")
        ed.focus()
        await pilot.pause()

        # Pressing f6/f7 while editor has focus must reach the App, not select text
        await pilot.press("f6")
        await pilot.press("f7")
        await pilot.pause()
        assert app.app_keys == ["f6", "f7"]
        assert not ed.has_selection()

        # ctrl+s outside editor must not trigger editor save
        other.focus()
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.save_events == 0


@pytest.mark.asyncio
async def test_prose_editor_selection_and_cursor_offset_helpers() -> None:
    app = _EditorHarness()
    async with app.run_test() as pilot:
        ed = app.query_one("#ed", WritingProseEditor)
        ed.load_scene_text("Alpha\nBeta gamma\nDelta")
        await pilot.pause()

        assert not ed.has_selection()
        assert ed.selected_passage() == ""

        ed.move_cursor((1, 4))
        assert ed.cursor_character_offset() == len("Alpha\nBeta")

        ed.selection = Selection((1, 0), (1, 4))
        assert ed.has_selection()
        assert ed.selected_passage() == "Beta"
        cursor_before = ed.cursor_location

        ed.clear_selection_keep_cursor()
        assert not ed.has_selection()
        assert ed.selected_passage() == ""
        assert ed.cursor_location == cursor_before


@pytest.mark.asyncio
async def test_outline_rail_structure_navigation_and_enter_behavior() -> None:
    app = _OutlineHarness()
    projects, structure = _sample_outline()
    async with app.run_test() as pilot:
        rail = app.query_one("#rail", WritingOutlineRail)
        rail.set_structure(
            projects,
            active_project_id="proj-1",
            structure=structure,
            active_scene_id="sc-1",
        )
        rail.focus()
        await pilot.pause()

        # Locate chapter node and move cursor to it
        chapter_node = rail.find_node("chapter", "ch-1")
        assert chapter_node is not None
        assert chapter_node.is_expanded is True
        rail.move_cursor(chapter_node)
        await pilot.pause()

        # Pressing Enter on chapter collapses it without emitting SceneOpenRequested
        await pilot.press("enter")
        await pilot.pause()
        assert chapter_node.is_expanded is False
        assert app.opened_scenes == []

        # Pressing Enter again expands it again without emitting SceneOpenRequested
        await pilot.press("enter")
        await pilot.pause()
        assert chapter_node.is_expanded is True
        assert app.opened_scenes == []

        # Pressing j moves cursor down onto first scene (sc-1), then k moves back up
        await pilot.press("j")
        await pilot.pause()
        assert rail.cursor_node is not None
        assert rail.cursor_node.data is not None
        assert rail.cursor_node.data["kind"] == "scene"
        assert rail.cursor_node.data["id"] == "sc-1"

        await pilot.press("k")
        await pilot.pause()
        assert rail.cursor_node == chapter_node

        # Move back down to sc-1 and press Enter -> emits SceneOpenRequested
        await pilot.press("j")
        await pilot.press("enter")
        await pilot.pause()
        assert app.opened_scenes == ["sc-1"]


@pytest.mark.asyncio
async def test_outline_rail_renders_normalized_flat_structure_with_direct_manuscript_scenes() -> (
    None
):
    app = _OutlineHarness()
    projects = [{"id": "proj-1", "title": "Normalized Novel", "version": 1}]
    normalized_structure = normalize_writing_structure(
        "local",
        {
            "project_id": "proj-1",
            "manuscripts": [
                {
                    "id": "ms-1",
                    "project_id": "proj-1",
                    "title": "Book One",
                    "version": 1,
                    "chapters": [
                        {
                            "id": "ch-1",
                            "project_id": "proj-1",
                            "manuscript_id": "ms-1",
                            "title": "Chapter 1",
                            "version": 1,
                            "scenes": [
                                {
                                    "id": "sc-1",
                                    "chapter_id": "ch-1",
                                    "title": "Chapter Scene",
                                    "version": 2,
                                }
                            ],
                        }
                    ],
                    "scenes": [
                        {
                            "id": "sc-direct",
                            "manuscript_id": "ms-1",
                            "chapter_id": None,
                            "title": "Direct Manuscript Prologue",
                            "version": 1,
                        }
                    ],
                }
            ],
            "unassigned_chapters": [
                {
                    "id": "ch-loose",
                    "project_id": "proj-1",
                    "title": "Loose Chapter",
                    "version": 1,
                    "scenes": [
                        {
                            "id": "sc-loose",
                            "chapter_id": "ch-loose",
                            "title": "Loose Scene",
                            "version": 1,
                        }
                    ],
                }
            ],
        },
    )

    async with app.run_test() as pilot:
        rail = app.query_one("#rail", WritingOutlineRail)
        rail.set_structure(
            projects,
            active_project_id="proj-1",
            structure=normalized_structure,
            active_scene_id="sc-1",
        )
        rail.focus()
        await pilot.pause()

        assert rail.find_node("project", "proj-1") is not None
        assert rail.find_node("manuscript", "ms-1") is not None
        assert rail.find_node("chapter", "ch-1") is not None
        assert rail.find_node("scene", "sc-1") is not None
        assert rail.find_node("chapter", "ch-loose") is not None
        assert rail.find_node("scene", "sc-loose") is not None

        direct_node = rail.find_node("scene", "sc-direct")
        assert direct_node is not None
        assert direct_node.data is not None
        assert direct_node.data["kind"] == "scene"
        assert direct_node.data["manuscript_id"] == "ms-1"
        assert direct_node.data["chapter_id"] is None

        rail.move_cursor(direct_node)
        await pilot.press("enter")
        await pilot.pause()
        assert app.opened_scenes == ["sc-direct"]


@pytest.mark.asyncio
async def test_outline_rail_announced_list_keys_emit_expected_messages() -> None:
    app = _OutlineHarness()
    projects, structure = _sample_outline()
    async with app.run_test() as pilot:
        rail = app.query_one("#rail", WritingOutlineRail)
        rail.set_structure(
            projects,
            active_project_id="proj-1",
            structure=structure,
            active_scene_id="sc-1",
        )
        rail.focus()
        await pilot.pause()

        scene_node = rail.find_node("scene", "sc-2")
        assert scene_node is not None
        rail.move_cursor(scene_node)
        await pilot.pause()

        await pilot.press("e")
        await pilot.press("n")
        await pilot.press("r")
        await pilot.press("d")
        await pilot.press("shift+up")
        await pilot.press("shift+down")
        await pilot.press("escape")
        await pilot.pause()

        assert [n["id"] for n in app.metadata_edits] == ["sc-2"]
        assert [n["id"] for n in app.create_children] == ["sc-2"]
        assert [n["id"] for n in app.renames] == ["sc-2"]
        assert [n["id"] for n in app.deletes] == ["sc-2"]
        assert [(n["id"], d) for n, d in app.reorders] == [("sc-2", -1), ("sc-2", 1)]
        assert app.return_to_editor_count == 1

        # Project node supports metadata/create/rename/delete, but ignores reorder
        project_node = rail.find_node("project", "proj-1")
        assert project_node is not None
        rail.move_cursor(project_node)
        await pilot.pause()
        await pilot.press("shift+up")
        await pilot.press("shift+down")
        await pilot.pause()
        assert len(app.reorders) == 2

        # Refreshing structure while focused preserves cursor on focused node
        rail.move_cursor(scene_node)
        await pilot.pause()
        rail.set_structure(
            projects,
            active_project_id="proj-1",
            structure=structure,
            active_scene_id="sc-1",
        )
        await pilot.pause()
        assert rail.cursor_node is not None
        assert rail.cursor_node.data is not None
        assert rail.cursor_node.data["id"] == "sc-2"

        # Empty structure handles keys cleanly without raising
        rail.set_structure([], active_project_id=None, structure=None, active_scene_id=None)
        await pilot.pause()
        await pilot.press("e")
        await pilot.press("n")
        await pilot.press("shift+up")
        await pilot.press("escape")
        await pilot.pause()
        assert app.return_to_editor_count == 2


@pytest.mark.asyncio
async def test_leader_popup_gates_unsupported_actions_and_handles_submenu() -> None:
    app = _EditorHarness()
    async with app.run_test() as pilot:
        popup = app.query_one("#leader", WritingLeaderPopup)
        popup.open_root(
            {"trash": False, "versions": True, "direct_manuscript_scene": False},
            has_active_scene=True,
        )
        await pilot.pause()
        assert popup.is_open
        # Pressing disabled 't' must not emit trash action
        await pilot.press("t")
        await pilot.pause()
        assert app.leader_actions == []
        # Pressing 'v' then 'c' emits version_create
        await pilot.press("v")
        await pilot.press("c")
        await pilot.pause()
        assert app.leader_actions == ["version_create"]
        assert not popup.is_open


@pytest.mark.asyncio
async def test_leader_popup_root_actions_submenus_escape_and_scene_gating() -> None:
    app = _EditorHarness()
    async with app.run_test() as pilot:
        popup = app.query_one("#leader", WritingLeaderPopup)
        full_caps = {"trash": True, "versions": True, "direct_manuscript_scene": True}

        # Verify direct root actions
        expected_root = [
            ("w", "toggle_workbench"),
            ("o", "toggle_outline"),
            ("a", "toggle_agent"),
            ("p", "quick_jump"),
            ("t", "open_trash"),
            ("m", "cycle_measure"),
            ("r", "reload_scene"),
            ("s", "switch_source"),
        ]
        for key, expected_action in expected_root:
            app.leader_actions.clear()
            popup.open_root(full_caps, has_active_scene=True)
            await pilot.pause()
            await pilot.press(key)
            await pilot.pause()
            assert app.leader_actions == [expected_action]
            assert not popup.is_open

        # Verify 'n' submenu actions + backspace returning to root
        for sub_key, expected_action in [
            ("s", "new_scene"),
            ("c", "new_chapter"),
            ("m", "new_manuscript"),
            ("p", "new_project"),
        ]:
            app.leader_actions.clear()
            popup.open_root(full_caps, has_active_scene=True)
            await pilot.pause()
            await pilot.press("n")
            await pilot.press(sub_key)
            await pilot.pause()
            assert app.leader_actions == [expected_action]
            assert not popup.is_open

        # Verify 'n' -> Backspace returns to root menu where 'w' works
        app.leader_actions.clear()
        popup.open_root(full_caps, has_active_scene=True)
        await pilot.pause()
        await pilot.press("n")
        await pilot.press("backspace")
        await pilot.press("w")
        await pilot.pause()
        assert app.leader_actions == ["toggle_workbench"]
        assert not popup.is_open

        # Verify versions=False gates 'v' even when a scene is active
        app.leader_actions.clear()
        popup.open_root({"trash": True, "versions": False}, has_active_scene=True)
        await pilot.pause()
        assert "v" not in popup.available_keys()
        await pilot.press("v")
        await pilot.press("c")
        await pilot.pause()
        assert app.leader_actions == []
        assert popup.is_open
        popup.close()

        # Verify 'v' -> 'h' version_history
        app.leader_actions.clear()
        popup.open_root(full_caps, has_active_scene=True)
        await pilot.pause()
        await pilot.press("v")
        await pilot.press("h")
        await pilot.pause()
        assert app.leader_actions == ["version_history"]
        assert not popup.is_open

        # Verify scene-dependent actions ('r', 'v') are gated off when no scene is active
        app.leader_actions.clear()
        popup.open_root(full_caps, has_active_scene=False)
        await pilot.pause()
        assert "r" not in popup.available_keys()
        assert "v" not in popup.available_keys()
        await pilot.press("r")
        await pilot.press("v")
        await pilot.press("c")
        await pilot.pause()
        assert app.leader_actions == []
        assert popup.is_open

        # App-global f6/f7 still pass through while popup is open (ADR-299)
        app.app_keys.clear()
        await pilot.press("f6")
        await pilot.press("f7")
        await pilot.pause()
        assert app.app_keys == ["f6", "f7"]

        # Escape dismisses popup and emits LeaderDismissed
        await pilot.press("escape")
        await pilot.pause()
        assert not popup.is_open
        assert app.leader_dismissed == 1


@pytest.mark.asyncio
async def test_agent_panel_submit_stream_copy_and_handoff() -> None:
    from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel

    events: list[tuple[str, str]] = []

    class _PanelApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield WritingAgentPanel(id="agent")

        def on_writing_agent_panel_prompt_submitted(
            self, e: WritingAgentPanel.PromptSubmitted
        ) -> None:
            events.append(("submit", e.prompt))

        def on_writing_agent_panel_copy_last_reply_requested(
            self, e: WritingAgentPanel.CopyLastReplyRequested
        ) -> None:
            events.append(("copy", e.text))

        def on_writing_agent_panel_open_in_console_requested(
            self, _: WritingAgentPanel.OpenInConsoleRequested
        ) -> None:
            events.append(("handoff", ""))

    app = _PanelApp()
    async with app.run_test() as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        panel.set_provider_status("Claude · Sonnet", None)
        panel.focus_composer()
        await pilot.press("h", "i", "enter")
        await pilot.pause()
        assert ("submit", "hi") in events
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Hello writer.")
        panel.finish_assistant_stream()
        assert panel.last_assistant_reply() == "Hello writer."
        await pilot.click("#writing-agent-copy")
        await pilot.click("#writing-agent-handoff")
        await pilot.pause()
        assert ("copy", "Hello writer.") in events
        assert ("handoff", "") in events


@pytest.mark.asyncio
async def test_agent_panel_provider_block_clear_render_thread_error_and_escape() -> None:
    from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
        WritingChatTurn,
    )
    from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel

    events: list[tuple[str, str]] = []

    class _PanelApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield WritingAgentPanel(id="agent")

        def on_writing_agent_panel_prompt_submitted(
            self, e: WritingAgentPanel.PromptSubmitted
        ) -> None:
            events.append(("submit", e.prompt))

        def on_writing_agent_panel_clear_requested(
            self, _: WritingAgentPanel.ClearRequested
        ) -> None:
            events.append(("clear", ""))

        def on_writing_agent_panel_copy_last_reply_requested(
            self, e: WritingAgentPanel.CopyLastReplyRequested
        ) -> None:
            events.append(("copy", e.text))

        def on_writing_agent_panel_return_to_editor_requested(
            self, _: WritingAgentPanel.ReturnToEditorRequested
        ) -> None:
            events.append(("return", ""))

    app = _PanelApp()
    async with app.run_test() as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        copy_btn = panel.query_one("#writing-agent-copy", Button)

        # Copy button is disabled with no assistant reply yet
        assert copy_btn.disabled is True
        assert panel.last_assistant_reply() == ""

        # Blank submit is ignored
        panel.focus_composer()
        await pilot.press("space", "enter")
        await pilot.pause()
        assert events == []

        # Esc in composer emits ReturnToEditorRequested
        await pilot.press("escape")
        await pilot.pause()
        assert ("return", "") in events

        # render_thread populates transcript & updates last_assistant_reply
        panel.render_thread(
            [
                WritingChatTurn(role="user", content="Tighten [opening]"),
                WritingChatTurn(role="assistant", content="Cut the first line."),
            ]
        )
        await pilot.pause()
        assert panel.last_assistant_reply() == "Cut the first line."
        assert copy_btn.disabled is False

        # Stream error keeps previous completed reply intact
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Partial")
        panel.finish_assistant_stream(error="Network timeout")
        await pilot.pause()
        assert panel.last_assistant_reply() == "Cut the first line."

        # Submitting a new prompt mid-stream clears stale partial chunks and _streaming
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Stale partial ")
        assert panel._streaming is True
        panel.focus_composer()
        await pilot.press("n", "e", "w", "enter")
        await pilot.pause()
        assert panel._streaming is False
        assert panel._stream_chunks == []
        assert ("submit", "new") in events

        # Clear button emits ClearRequested
        await pilot.click("#writing-agent-clear")
        await pilot.pause()
        assert ("clear", "") in events

        # Clearing thread disables Copy reply again
        panel.render_thread([])
        await pilot.pause()
        assert panel.last_assistant_reply() == ""
        assert copy_btn.disabled is True

        # Blocked provider displays notice and disables composer
        panel.set_provider_status(
            "Unconfigured", "No ready provider configured — open Settings (f4)"
        )
        await pilot.pause()
        composer = panel.query_one("#writing-agent-composer", Input)
        assert composer.disabled is True


@pytest.mark.asyncio
async def test_quick_jump_modal_escape_returns_none() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingQuickJumpModal

    results: list[object] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test() as pilot:
        app.push_screen(
            WritingQuickJumpModal(
                projects=[{"id": "p1", "title": "Novel"}], structure_nodes=[]
            ),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert results == [None]


@pytest.mark.asyncio
async def test_quick_jump_modal_filters_selects_and_backdrop_cancels() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingQuickJumpModal

    results: list[object] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    projects = [{"id": "p1", "title": "Novel [Draft]"}]
    nodes = [
        {
            "kind": "scene",
            "id": "sc-1",
            "title": "Harbor Dawn",
            "breadcrumb": "Novel [Draft] / Chapter 1 / Harbor Dawn",
        },
        {
            "kind": "scene",
            "id": "sc-2",
            "title": "Lighthouse Storm",
            "breadcrumb": "Novel [Draft] / Chapter 2 / Lighthouse Storm",
        },
    ]

    app = _ModalApp()
    async with app.run_test() as pilot:
        app.push_screen(
            WritingQuickJumpModal(projects=projects, structure_nodes=nodes),
            callback=results.append,
        )
        await pilot.pause()
        # Type filter query and press Enter to pick matching scene
        await pilot.press("l", "i", "g", "h", "t", "enter")
        await pilot.pause()
        assert len(results) == 1
        assert isinstance(results[0], dict)
        assert results[0]["id"] == "sc-2"
        assert results[0]["kind"] == "scene"

        # Backdrop click at top-left corner dismisses with None
        app.push_screen(
            WritingQuickJumpModal(projects=projects, structure_nodes=nodes),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.click(offset=(0, 0))
        await pilot.pause()
        assert results[-1] is None


@pytest.mark.asyncio
async def test_metadata_modal_scene_and_manuscript_payloads_and_dirty_guards() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingMetadataModal

    results: list[object] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test() as pilot:
        # 1. Scene modal includes title, synopsis, and status
        app.push_screen(
            WritingMetadataModal("scene", "Opening", "Rainy docks", "draft"),
            callback=results.append,
        )
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WritingMetadataModal)
        modal.query_one("#writing-metadata-title", Input).value = "Revised Opening"
        modal.query_one("#writing-metadata-status", Input).value = "revised"
        await pilot.click("#writing-metadata-save")
        await pilot.pause()
        assert results[-1] == {
            "title": "Revised Opening",
            "synopsis": "Rainy docks",
            "status": "revised",
        }

        # 2. Manuscript modal hides status and omits status key from result
        app.push_screen(
            WritingMetadataModal("manuscript", "Book One", "Part I", "draft"),
            callback=results.append,
        )
        await pilot.pause()
        ms_modal = app.screen
        assert isinstance(ms_modal, WritingMetadataModal)
        assert len(ms_modal.query("#writing-metadata-status")) == 0
        await pilot.click("#writing-metadata-save")
        await pilot.pause()
        assert results[-1] == {"title": "Book One", "synopsis": "Part I"}
        assert "status" not in results[-1]  # type: ignore[operator]

        # 3. Clean modal: Escape returns None immediately and confirm_quit returns True
        app.push_screen(
            WritingMetadataModal("chapter", "Ch 1", "Summary", "draft"),
            callback=results.append,
        )
        await pilot.pause()
        clean_modal = app.screen
        assert isinstance(clean_modal, WritingMetadataModal)
        assert await clean_modal.confirm_quit() is True
        await pilot.press("escape")
        await pilot.pause()
        assert results[-1] is None

        # 4. Dirty modal: Escape asks confirmation; Cancel keeps editing, Confirm discards
        app.push_screen(
            WritingMetadataModal("chapter", "Ch 1", "Summary", "draft"),
            callback=results.append,
        )
        await pilot.pause()
        dirty_modal = app.screen
        assert isinstance(dirty_modal, WritingMetadataModal)
        dirty_modal.query_one("#writing-metadata-title", Input).value = "Ch 1 Edited"
        await pilot.press("escape")
        await pilot.pause()
        # ConfirmationDialog is now top screen; press Escape to keep editing
        assert app.screen is not dirty_modal
        await pilot.press("escape")
        await pilot.pause()
        assert app.screen is dirty_modal

        # Press Escape again and click Confirm to discard
        await pilot.press("escape")
        await pilot.pause()
        await pilot.click("#confirm-button")
        await pilot.pause()
        assert results[-1] is None


@pytest.mark.asyncio
async def test_metadata_modal_confirm_quit_prompts_via_await_quit_prompt_when_dirty() -> (
    None
):
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingMetadataModal

    decisions: list[bool] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test() as pilot:
        app.push_screen(WritingMetadataModal("scene", "Scene A", "Syn", "draft"))
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, WritingMetadataModal)
        modal.query_one("#writing-metadata-title", Input).value = "Scene A Edited"

        worker = app.run_worker(modal.confirm_quit(), exclusive=False)
        await pilot.pause()
        # Keep editing (cancel-button) -> returns False
        await pilot.click("#cancel-button")
        decisions.append(await worker.wait())
        assert decisions == [False]

        # Confirm discard -> returns True
        worker2 = app.run_worker(modal.confirm_quit(), exclusive=False)
        await pilot.pause()
        await pilot.click("#confirm-button")
        decisions.append(await worker2.wait())
        assert decisions == [False, True]


@pytest.mark.asyncio
async def test_versions_and_trash_and_name_input_modals() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import (
        WritingNameInputModal,
        WritingTrashModal,
        WritingVersionsModal,
    )

    results: list[object] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test() as pilot:
        # Versions modal: restore enabled returns version_number int
        versions = [
            {"version_number": 3, "label": "Draft [v3]", "created_at": "2026-12-04"},
            {"version_number": 2, "label": "Earlier", "created_at": "2026-12-03"},
        ]
        app.push_screen(
            WritingVersionsModal("Opening Scene", versions, can_restore=True),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.click("#writing-versions-restore")
        await pilot.pause()
        assert results[-1] == 3

        # Versions modal: can_restore=False disables restore button, Escape returns None
        app.push_screen(
            WritingVersionsModal("Opening Scene", versions, can_restore=False),
            callback=results.append,
        )
        await pilot.pause()
        assert app.screen.query_one("#writing-versions-restore", Button).disabled is True
        await pilot.press("escape")
        await pilot.pause()
        assert results[-1] is None

        # Trash modal: restore enabled returns selected entry dict
        trash_entries = [
            {
                "id": "sc-deleted",
                "record_type": "writing_scene",
                "title": "Cut [Scene]",
                "version": 4,
            }
        ]
        app.push_screen(
            WritingTrashModal(trash_entries, can_restore=True),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.click("#writing-trash-restore")
        await pilot.pause()
        assert isinstance(results[-1], dict)
        assert results[-1]["id"] == "sc-deleted"

        # Trash modal: can_restore=False disables restore, Escape returns None
        app.push_screen(
            WritingTrashModal(trash_entries, can_restore=False),
            callback=results.append,
        )
        await pilot.pause()
        assert app.screen.query_one("#writing-trash-restore", Button).disabled is True
        await pilot.press("escape")
        await pilot.pause()
        assert results[-1] is None

        # Name input modal: blank stays open, valid submits trimmed string, Esc cancels
        app.push_screen(
            WritingNameInputModal("New Scene", initial_value=""),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, WritingNameInputModal)
        app.screen.query_one("#writing-name-input", Input).value = "  Prologue  "
        await pilot.press("enter")
        await pilot.pause()
        assert results[-1] == "Prologue"

        app.push_screen(
            WritingNameInputModal("Rename Scene", initial_value="Old"),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert results[-1] is None


def test_writing_widgets_package_exports_active_symbols() -> None:
    import tldw_chatbook.Widgets.Writing as writing_widgets

    expected = {
        "WritingProseEditor",
        "WritingOutlineRail",
        "WritingLeaderPopup",
        "WritingAgentPanel",
        "WritingQuickJumpModal",
        "WritingMetadataModal",
        "WritingVersionsModal",
        "WritingTrashModal",
        "WritingNameInputModal",
    }
    retired = {
        "WritingDetailPanel",
        "WritingOutlineTree",
        "WritingSourcePanel",
    }
    for name in expected:
        assert hasattr(writing_widgets, name), f"Missing export: {name}"
        assert name in writing_widgets.__all__
    for name in retired:
        assert not hasattr(writing_widgets, name), f"Retired export remains: {name}"
        assert name not in writing_widgets.__all__


@pytest.mark.asyncio
async def test_agent_panel_transcript_keyboard_focus_and_slim_rail_actions() -> None:
    from textual.containers import VerticalScroll

    from tldw_chatbook.Widgets.Writing.writing_agent_panel import WritingAgentPanel

    events: list[tuple[str, str]] = []

    class _SlimPanelApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield WritingAgentPanel(id="agent")

        def on_writing_agent_panel_copy_last_reply_requested(
            self, e: WritingAgentPanel.CopyLastReplyRequested
        ) -> None:
            events.append(("copy", e.text))

        def on_writing_agent_panel_clear_requested(
            self, _: WritingAgentPanel.ClearRequested
        ) -> None:
            events.append(("clear", ""))

        def on_writing_agent_panel_open_in_console_requested(
            self, _: WritingAgentPanel.OpenInConsoleRequested
        ) -> None:
            events.append(("handoff", ""))

        def on_writing_agent_panel_return_to_editor_requested(
            self, _: WritingAgentPanel.ReturnToEditorRequested
        ) -> None:
            events.append(("return", ""))

    app = _SlimPanelApp()
    async with app.run_test(size=(32, 24)) as pilot:
        panel = app.query_one("#agent", WritingAgentPanel)
        transcript = panel.query_one("#writing-agent-transcript", VerticalScroll)

        # Transcript must be keyboard-focusable so keyboard users can scroll long replies
        assert transcript.can_focus is True
        transcript.focus()
        await pilot.pause()
        assert app.focused is transcript

        # Escape from focused transcript bubbles to ReturnToEditorRequested
        await pilot.press("escape")
        await pilot.pause()
        assert ("return", "") in events

        # Populate a reply so Copy reply is enabled, then verify all 3 action buttons
        # fit within a slim 32-column rail without clipping and respond to clicks
        panel.begin_assistant_stream()
        panel.append_stream_chunk("Tighten the opening sentence.\n" * 12)
        panel.finish_assistant_stream()
        await pilot.pause()

        for btn_id in (
            "#writing-agent-copy",
            "#writing-agent-clear",
            "#writing-agent-handoff",
        ):
            btn = panel.query_one(btn_id, Button)
            assert btn.region.width > 0
            assert btn.region.right <= panel.region.right
            assert btn.region.bottom <= panel.region.bottom

        await pilot.click("#writing-agent-copy")
        await pilot.click("#writing-agent-clear")
        await pilot.click("#writing-agent-handoff")
        await pilot.pause()

        assert any(kind == "copy" and "Tighten" in text for kind, text in events)
        assert ("clear", "") in events
        assert ("handoff", "") in events


@pytest.mark.asyncio
async def test_list_modals_action_buttons_visible_and_clickable_at_80x24() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import (
        WritingQuickJumpModal,
        WritingTrashModal,
        WritingVersionsModal,
    )

    results: list[object] = []

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    async with app.run_test(size=(80, 24)) as pilot:
        # 1. WritingQuickJumpModal: Open and Cancel buttons visible & clickable at 80x24
        projects = [{"id": "p1", "title": "Novel"}]
        nodes = [
            {"kind": "scene", "id": f"sc-{i}", "title": f"Scene {i}"}
            for i in range(1, 15)
        ]
        app.push_screen(
            WritingQuickJumpModal(projects=projects, structure_nodes=nodes),
            callback=results.append,
        )
        await pilot.pause()
        qj_dialog = app.screen.query_one("#writing-quick-jump-dialog")
        qj_open = app.screen.query_one("#writing-quick-jump-open", Button)
        qj_cancel = app.screen.query_one("#writing-quick-jump-cancel", Button)
        assert qj_open.region.bottom <= qj_dialog.content_region.bottom
        assert qj_cancel.region.bottom <= qj_dialog.content_region.bottom
        await pilot.click("#writing-quick-jump-open")
        await pilot.pause()
        assert isinstance(results[-1], dict)
        assert results[-1]["id"] == "sc-1"

        app.push_screen(
            WritingQuickJumpModal(projects=projects, structure_nodes=nodes),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.click("#writing-quick-jump-cancel")
        await pilot.pause()
        assert results[-1] is None

        # 2. WritingVersionsModal with long wrapped payload preview & can_restore=True/False
        long_prose = (
            "The rain fell steadily across the slate rooftops while the harbor bell "
            "tolled through the fog and lantern light shimmered along the wet cobbles. "
        ) * 4
        versions = [
            {
                "version_number": 5,
                "label": "Expanded opening",
                "created_at": "2026-12-04 12:00",
                "payload": {"content_markdown": long_prose},
            },
            {
                "version_number": 4,
                "label": "Earlier draft",
                "created_at": "2026-12-03 10:00",
                "payload": {"content_markdown": "Short draft."},
            },
        ]
        app.push_screen(
            WritingVersionsModal("Harbor Dawn", versions, can_restore=True),
            callback=results.append,
        )
        await pilot.pause()
        v_dialog = app.screen.query_one("#writing-versions-dialog")
        v_restore = app.screen.query_one("#writing-versions-restore", Button)
        v_close = app.screen.query_one("#writing-versions-close", Button)
        assert v_restore.region.bottom <= v_dialog.content_region.bottom
        assert v_close.region.bottom <= v_dialog.content_region.bottom
        await pilot.click("#writing-versions-restore")
        await pilot.pause()
        assert results[-1] == 5

        app.push_screen(
            WritingVersionsModal("Harbor Dawn", versions, can_restore=False),
            callback=results.append,
        )
        await pilot.pause()
        v_dialog_ro = app.screen.query_one("#writing-versions-dialog")
        v_close_ro = app.screen.query_one("#writing-versions-close", Button)
        assert v_close_ro.region.bottom <= v_dialog_ro.content_region.bottom
        await pilot.click("#writing-versions-close")
        await pilot.pause()
        assert results[-1] is None

        # 3. WritingTrashModal with can_restore=False (notice shown) & can_restore=True
        trash_entries = [
            {
                "id": f"sc-del-{i}",
                "record_type": "writing_scene",
                "title": f"Deleted Scene {i}",
                "last_modified": "2026-12-04",
            }
            for i in range(1, 12)
        ]
        app.push_screen(
            WritingTrashModal(trash_entries, can_restore=False),
            callback=results.append,
        )
        await pilot.pause()
        t_dialog_ro = app.screen.query_one("#writing-trash-dialog")
        t_close_ro = app.screen.query_one("#writing-trash-close", Button)
        assert t_close_ro.region.bottom <= t_dialog_ro.content_region.bottom
        await pilot.click("#writing-trash-close")
        await pilot.pause()
        assert results[-1] is None

        app.push_screen(
            WritingTrashModal(trash_entries, can_restore=True),
            callback=results.append,
        )
        await pilot.pause()
        t_dialog = app.screen.query_one("#writing-trash-dialog")
        t_restore = app.screen.query_one("#writing-trash-restore", Button)
        assert t_restore.region.bottom <= t_dialog.content_region.bottom
        await pilot.click("#writing-trash-restore")
        await pilot.pause()
        assert isinstance(results[-1], dict)
        assert results[-1]["id"] == "sc-del-1"


@pytest.mark.asyncio
async def test_metadata_modal_validates_server_statuses_by_entity_kind() -> None:
    from tldw_chatbook.Widgets.Writing.writing_modals import WritingMetadataModal

    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    app = _ModalApp()
    results: list[object] = []
    async with app.run_test(size=(100, 35)) as pilot:
        app.push_screen(
            WritingMetadataModal(
                "project",
                "Novel",
                synopsis="Pitch",
                status="draft",
                source="server",
            ),
            callback=results.append,
        )
        await pilot.pause()
        status_input = app.screen.query_one("#writing-metadata-status", Input)
        assert "outlining" in status_input.placeholder
        assert "in_progress" not in status_input.placeholder

        # "final" is rejected for server projects
        status_input.value = "final"
        await pilot.click("#writing-metadata-save")
        # Wait past Textual's 0.2s Button -active lockout before clicking again.
        await pilot.pause(0.25)
        assert results == []
        err_text = str(app.screen.query_one("#writing-metadata-error", Static).render())
        assert "Unsupported server status" in err_text

        # Accepted server project status succeeds
        status_input.value = "revising"
        await pilot.click("#writing-metadata-save")
        await pilot.pause()
        assert results == [{"title": "Novel", "synopsis": "Pitch", "status": "revising"}]

        # Scene rejects "in_progress" in server mode and accepts "final"
        app.push_screen(
            WritingMetadataModal(
                "scene",
                "Opening",
                synopsis="",
                status="draft",
                source="server",
            ),
            callback=results.append,
        )
        await pilot.pause()
        sc_status = app.screen.query_one("#writing-metadata-status", Input)
        sc_status.value = "in_progress"
        await pilot.click("#writing-metadata-save")
        # Wait past Textual's 0.2s Button -active lockout before clicking again.
        await pilot.pause(0.25)
        assert len(results) == 1
        sc_status.value = "final"
        await pilot.click("#writing-metadata-save")
        await pilot.pause()
        assert results[-1] == {"title": "Opening", "synopsis": "", "status": "final"}
