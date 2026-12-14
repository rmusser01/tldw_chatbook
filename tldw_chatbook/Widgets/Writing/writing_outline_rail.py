"""Slim keyboard-first outline rail for the Writing harness screen."""

from __future__ import annotations

from typing import Any, Mapping

from rich.text import Text
from textual.binding import Binding
from textual.message import Message
from textual.widgets import Tree
from textual.widgets.tree import TreeNode

_EDITABLE_KINDS: frozenset[str] = frozenset({"project", "manuscript", "chapter", "scene"})
_CREATOR_PARENT_KINDS: frozenset[str] = frozenset(
    {"project", "manuscript", "chapter", "scene", "unassigned_chapters"}
)
_REORDERABLE_KINDS: frozenset[str] = frozenset({"manuscript", "chapter", "scene"})


def _mapping_get(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _record_id(record: Any) -> str:
    value = _mapping_get(record, "id", "")
    return str(value or "")


def _record_title(record: Any, *, fallback: str) -> str:
    value = _mapping_get(record, "title", None)
    return str(value or fallback)


class WritingOutlineRail(Tree[dict[str, Any]]):
    """Zed-like Writing outline tree with announced list-mode keybindings.

    Single-letter list actions apply only while this widget holds focus:
    ``j``/``k`` move cursor, ``Enter`` opens a scene (or toggles expand/collapse
    on containers without changing the active scene), ``e`` edits metadata,
    ``n`` creates a child, ``r`` renames, ``d`` soft-deletes,
    ``shift+up``/``shift+down`` reorders siblings, and ``Esc`` returns focus
    to the prose editor.
    """

    BINDINGS = [
        Binding("j", "cursor_down", "Next", show=False),
        Binding("k", "cursor_up", "Previous", show=False),
        Binding("e", "edit_metadata", "Edit metadata", show=False),
        Binding("n", "create_child", "New child", show=False),
        Binding("r", "rename_node", "Rename", show=False),
        Binding("d", "delete_node", "Delete", show=False),
        Binding("shift+up", "reorder_up", "Move up", show=False),
        Binding("shift+down", "reorder_down", "Move down", show=False),
        Binding("escape", "return_to_editor", "Back to editor", show=False),
    ]

    class SceneOpenRequested(Message):
        """Emitted when the user activates a scene node via ``Enter`` or click."""

        def __init__(self, scene_id: str) -> None:
            super().__init__()
            self.scene_id = scene_id

    class MetadataEditRequested(Message):
        """Emitted when ``e`` is pressed on an editable outline node."""

        def __init__(self, node: dict[str, Any]) -> None:
            super().__init__()
            self.node = node

    class CreateChildRequested(Message):
        """Emitted when ``n`` is pressed on a node in the outline rail."""

        def __init__(self, parent_node: dict[str, Any]) -> None:
            super().__init__()
            self.parent_node = parent_node

    class RenameRequested(Message):
        """Emitted when ``r`` is pressed on a renameable outline node."""

        def __init__(self, node: dict[str, Any]) -> None:
            super().__init__()
            self.node = node

    class DeleteRequested(Message):
        """Emitted when ``d`` is pressed on a deletable outline node."""

        def __init__(self, node: dict[str, Any]) -> None:
            super().__init__()
            self.node = node

    class ReorderRequested(Message):
        """Emitted when ``shift+up`` (``-1``) or ``shift+down`` (``+1``) is pressed."""

        def __init__(self, node: dict[str, Any], direction: int) -> None:
            super().__init__()
            self.node = node
            self.direction = direction

    class ReturnToEditorRequested(Message):
        """Emitted when ``Esc`` is pressed to return focus to the prose editor."""

    def __init__(self, label: str = "Outline", *args: Any, **kwargs: Any) -> None:
        super().__init__(label, *args, **kwargs)
        self.show_root = False
        # Handle container toggling explicitly in on_tree_node_selected so
        # Enter toggles containers cleanly without double-toggling.
        self.auto_expand = False
        self.root.expand()
        self._active_project_id: str | None = None
        self._active_scene_id: str | None = None
        self._node_index: dict[tuple[str, str], TreeNode[dict[str, Any]]] = {}

    def find_node(
        self, kind: str, entity_id: str
    ) -> TreeNode[dict[str, Any]] | None:
        """Look up a rendered tree node by ``(kind, entity_id)``."""
        return self._node_index.get((kind, str(entity_id)))

    def set_structure(
        self,
        projects: list[dict[str, Any]],
        active_project_id: str | None,
        structure: Mapping[str, Any] | None,
        active_scene_id: str | None,
    ) -> None:
        """Populate the outline tree from the project list and active structure.

        Args:
            projects: Available projects in the active source.
            active_project_id: Currently active project ID, if any.
            structure: Expanded hierarchy for the active project, if loaded.
            active_scene_id: Currently open scene ID for visual highlighting.
        """
        structure_map = dict(structure or {}) if structure is not None else {}
        source = str(structure_map.get("source") or "local")
        structure_project = structure_map.get("project")
        resolved_project_id = (
            str(active_project_id)
            if active_project_id
            else _record_id(structure_project)
            or str(structure_map.get("project_id") or "")
            or None
        )

        previous_key: tuple[str, str] | None = None
        if self.has_focus:
            prev_data = self._current_node_data()
            if prev_data and prev_data.get("kind") and prev_data.get("id"):
                previous_key = (str(prev_data["kind"]), str(prev_data["id"]))

        self._active_project_id = resolved_project_id
        self._active_scene_id = str(active_scene_id) if active_scene_id else None
        self._node_index.clear()
        self.clear()
        self.root.expand()

        project_entries: list[Any] = list(projects or [])
        if structure_project is not None:
            struct_proj_id = _record_id(structure_project)
            if struct_proj_id and not any(
                _record_id(item) == struct_proj_id for item in project_entries
            ):
                project_entries.insert(0, structure_project)

        for project in project_entries:
            proj_id = _record_id(project)
            proj_source = str(_mapping_get(project, "source") or source)
            is_active = bool(resolved_project_id and proj_id == resolved_project_id)
            proj_data = self._make_node_data(
                proj_source,
                "project",
                project,
                project_id=proj_id,
            )
            proj_node = self.root.add(
                Text(proj_data["title"]),
                data=proj_data,
                expand=is_active,
            )
            if proj_id:
                self._node_index[("project", proj_id)] = proj_node
            if is_active and structure_map:
                self._populate_project_children(
                    proj_node,
                    structure_map,
                    source=proj_source,
                    project_id=proj_id,
                )

        target_node: TreeNode[dict[str, Any]] | None = None
        if previous_key is not None:
            target_node = self._node_index.get(previous_key)
        if target_node is None and self._active_scene_id:
            target_node = self._node_index.get(("scene", self._active_scene_id))
        if target_node is None and self.root.children:
            target_node = self.root.children[0]
        if target_node is not None:
            # Ensure TreeNode._line indices are materialized before move_cursor.
            self._build()
            self.move_cursor(target_node)

    def _populate_project_children(
        self,
        project_node: TreeNode[dict[str, Any]],
        structure: Mapping[str, Any],
        *,
        source: str,
        project_id: str,
    ) -> None:
        for ms_entry in structure.get("manuscripts") or []:
            manuscript = (
                ms_entry.get("manuscript", ms_entry)
                if isinstance(ms_entry, Mapping)
                else ms_entry
            )
            manuscript_id = _record_id(manuscript)
            ms_data = self._make_node_data(
                source,
                "manuscript",
                manuscript,
                project_id=project_id,
                manuscript_id=manuscript_id or None,
            )
            ms_node = project_node.add(
                Text(ms_data["title"]),
                data=ms_data,
                expand=True,
            )
            if manuscript_id:
                self._node_index[("manuscript", manuscript_id)] = ms_node

            chapters = (
                ms_entry.get("chapters")
                if isinstance(ms_entry, Mapping) and "chapters" in ms_entry
                else _mapping_get(manuscript, "chapters", [])
            )
            for ch_entry in chapters or []:
                self._add_chapter_branch(
                    ms_node,
                    ch_entry,
                    source=source,
                    project_id=project_id,
                    manuscript_id=manuscript_id or None,
                )

            direct_scenes: Any = None
            if isinstance(ms_entry, Mapping):
                if ms_entry.get("scenes"):
                    direct_scenes = ms_entry.get("scenes")
                elif ms_entry.get("direct_scenes"):
                    direct_scenes = ms_entry.get("direct_scenes")
            if direct_scenes is None:
                direct_scenes = _mapping_get(manuscript, "scenes", None)
                if not direct_scenes:
                    direct_scenes = _mapping_get(manuscript, "direct_scenes", [])
            for scene in direct_scenes or []:
                self._add_scene_leaf(
                    ms_node,
                    scene,
                    source=source,
                    project_id=project_id,
                    manuscript_id=manuscript_id or None,
                    chapter_id=None,
                )

        unassigned = structure.get("unassigned_chapters") or []
        if unassigned:
            bucket_data: dict[str, Any] = {
                "kind": "unassigned_chapters",
                "id": None,
                "title": "Unassigned Chapters",
                "project_id": project_id,
                "manuscript_id": None,
                "chapter_id": None,
                "source": source,
                "version": None,
                "synopsis": None,
                "sort_order": None,
            }
            bucket_node = project_node.add(
                Text("Unassigned Chapters"),
                data=bucket_data,
                expand=True,
            )
            for ch_entry in unassigned:
                self._add_chapter_branch(
                    bucket_node,
                    ch_entry,
                    source=source,
                    project_id=project_id,
                    manuscript_id=None,
                )

    def _add_chapter_branch(
        self,
        parent: TreeNode[dict[str, Any]],
        ch_entry: Any,
        *,
        source: str,
        project_id: str,
        manuscript_id: str | None,
    ) -> None:
        chapter = (
            ch_entry.get("chapter", ch_entry)
            if isinstance(ch_entry, Mapping)
            else ch_entry
        )
        chapter_id = _record_id(chapter)
        ch_data = self._make_node_data(
            source,
            "chapter",
            chapter,
            project_id=project_id,
            manuscript_id=manuscript_id,
            chapter_id=chapter_id or None,
        )
        ch_node = parent.add(
            Text(ch_data["title"]),
            data=ch_data,
            expand=True,
        )
        if chapter_id:
            self._node_index[("chapter", chapter_id)] = ch_node

        scenes = (
            ch_entry.get("scenes")
            if isinstance(ch_entry, Mapping) and "scenes" in ch_entry
            else _mapping_get(chapter, "scenes", [])
        )
        for scene in scenes or []:
            self._add_scene_leaf(
                ch_node,
                scene,
                source=source,
                project_id=project_id,
                manuscript_id=manuscript_id,
                chapter_id=chapter_id or None,
            )

    def _add_scene_leaf(
        self,
        parent: TreeNode[dict[str, Any]],
        scene: Any,
        *,
        source: str,
        project_id: str,
        manuscript_id: str | None,
        chapter_id: str | None,
    ) -> None:
        scene_id = _record_id(scene)
        sc_data = self._make_node_data(
            source,
            "scene",
            scene,
            project_id=project_id,
            manuscript_id=manuscript_id,
            chapter_id=chapter_id,
        )
        prefix = "● " if (scene_id and scene_id == self._active_scene_id) else ""
        leaf = parent.add_leaf(Text(f"{prefix}{sc_data['title']}"), data=sc_data)
        if scene_id:
            self._node_index[("scene", scene_id)] = leaf

    @staticmethod
    def _make_node_data(
        source: str,
        kind: str,
        record: Any,
        *,
        project_id: str,
        manuscript_id: str | None = None,
        chapter_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "kind": kind,
            "id": _record_id(record),
            "title": _record_title(record, fallback=f"Untitled {kind.title()}"),
            "project_id": project_id,
            "manuscript_id": manuscript_id,
            "chapter_id": chapter_id,
            "source": source,
            "version": _mapping_get(record, "version"),
            "synopsis": _mapping_get(record, "synopsis"),
            "sort_order": _mapping_get(record, "sort_order"),
        }

    def _current_node_data(self) -> dict[str, Any] | None:
        node = self.cursor_node
        if node is None or not isinstance(node.data, dict):
            return None
        return dict(node.data)

    def on_tree_node_selected(
        self, event: Tree.NodeSelected[dict[str, Any]]
    ) -> None:
        """Open scenes on Enter/click; toggle containers without replacing the open scene."""
        data = event.node.data
        if not isinstance(data, dict):
            return
        if data.get("kind") == "scene" and data.get("id"):
            self.post_message(self.SceneOpenRequested(str(data["id"])))
            return
        event.node.toggle()

    def action_edit_metadata(self) -> None:
        """Request metadata editing for the currently focused outline node."""
        node = self._current_node_data()
        if node and node.get("kind") in _EDITABLE_KINDS:
            self.post_message(self.MetadataEditRequested(node))

    def action_create_child(self) -> None:
        """Request creating a child entity under the currently focused node."""
        node = self._current_node_data()
        if node and node.get("kind") in _CREATOR_PARENT_KINDS:
            self.post_message(self.CreateChildRequested(node))

    def action_rename_node(self) -> None:
        """Request renaming the currently focused outline node."""
        node = self._current_node_data()
        if node and node.get("kind") in _EDITABLE_KINDS:
            self.post_message(self.RenameRequested(node))

    def action_delete_node(self) -> None:
        """Request soft-deleting the currently focused outline node."""
        node = self._current_node_data()
        if node and node.get("kind") in _EDITABLE_KINDS:
            self.post_message(self.DeleteRequested(node))

    def action_reorder_up(self) -> None:
        """Request moving the currently focused sibling up (``-1``)."""
        node = self._current_node_data()
        if node and node.get("kind") in _REORDERABLE_KINDS:
            self.post_message(self.ReorderRequested(node, -1))

    def action_reorder_down(self) -> None:
        """Request moving the currently focused sibling down (``+1``)."""
        node = self._current_node_data()
        if node and node.get("kind") in _REORDERABLE_KINDS:
            self.post_message(self.ReorderRequested(node, 1))

    def action_return_to_editor(self) -> None:
        """Request returning keyboard focus to ``WritingProseEditor``."""
        self.post_message(self.ReturnToEditorRequested())


__all__ = ["WritingOutlineRail"]
