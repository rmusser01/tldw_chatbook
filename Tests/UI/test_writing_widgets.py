from __future__ import annotations

from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import Button
from textual.widgets.text_area import Selection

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
