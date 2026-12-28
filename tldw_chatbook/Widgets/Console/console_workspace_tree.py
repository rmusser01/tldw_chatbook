"""Native Textual workspace/conversation tree for the Console left rail."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import chain
from typing import Literal

import textual
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.message import Message
from textual.widgets import Tree
from textual.widgets._tree import TreeNode

from ...Workspaces.workspace_tree_state import WorkspaceTreeWorkspace
from ...Workspaces.conversation_attention import present_conversation_attention
from .conversation_row_presentation import conversation_action_width
from ..glyph_fallback import ascii_glyph_mode, resolve_glyph


_TEXTUAL_PRIVATE_MOVE_VERSION = "8.2.8"

_NodeKind = Literal["workspace", "conversation", "status", "load-more", "retry"]


def _single_physical_row(raw: str) -> str:
    """Return one literal physical row; the full raw value remains in data."""

    rows = str(raw).splitlines()
    return rows[0] if rows else ""


@dataclass(frozen=True, slots=True)
class WorkspaceTreeNodeData:
    """Small immutable payload attached to every native Tree node."""

    kind: _NodeKind
    key: str
    raw_label: str
    workspace_id: str | None = None
    conversation_id: str | None = None
    starred: bool = False
    selected: bool = False
    selectable: bool = False
    star_enabled: bool = False
    action_icon: str = ""
    action_summary: str = ""
    action_class: str = ""
    action_color: str = ""
    hidden_attention: str = ""

    @classmethod
    def workspace(cls, workspace_id: str, label: str) -> "WorkspaceTreeNodeData":
        return cls(
            "workspace",
            f"workspace:{workspace_id}",
            label,
            workspace_id=workspace_id,
            selectable=True,
        )

    @classmethod
    def conversation(
        cls,
        workspace_id: str,
        conversation_id: str,
        label: str,
        *,
        starred: bool,
        selected: bool,
        star_enabled: bool,
        action_icon: str = "",
        action_summary: str = "",
        action_class: str = "",
        action_color: str = "",
    ) -> "WorkspaceTreeNodeData":
        return cls(
            "conversation",
            f"conversation:{conversation_id}",
            label,
            workspace_id=workspace_id,
            conversation_id=conversation_id,
            starred=starred,
            selected=selected,
            selectable=True,
            star_enabled=star_enabled,
            action_icon=action_icon,
            action_summary=action_summary,
            action_class=action_class,
            action_color=action_color,
        )

    @classmethod
    def auxiliary(
        cls,
        kind: Literal["status", "load-more", "retry"],
        workspace_id: str,
        key: str,
        label: str,
    ) -> "WorkspaceTreeNodeData":
        return cls(
            kind,
            key,
            label,
            workspace_id=workspace_id,
            selectable=kind in {"load-more", "retry"},
        )


class WorkspaceTreeWorkspaceSelected(Message):
    """The user selected a workspace row."""

    def __init__(self, workspace_id: str) -> None:
        self.workspace_id = workspace_id
        super().__init__()


class WorkspaceTreeConversationSelected(Message):
    """The user selected a saved conversation row."""

    def __init__(self, workspace_id: str, conversation_id: str) -> None:
        self.workspace_id = workspace_id
        self.conversation_id = conversation_id
        super().__init__()


class WorkspaceTreeStarRequested(Message):
    """The user requested the contextual Star/Unstar action."""

    def __init__(
        self,
        workspace_id: str,
        conversation_id: str,
        *,
        starred: bool,
    ) -> None:
        self.workspace_id = workspace_id
        self.conversation_id = conversation_id
        self.starred = starred
        super().__init__()


class WorkspaceTreeLoadMoreRequested(Message):
    """The user requested the next page for one workspace."""

    def __init__(self, workspace_id: str) -> None:
        self.workspace_id = workspace_id
        super().__init__()


class WorkspaceTreeRetryRequested(Message):
    """The user requested retry for one workspace page."""

    def __init__(self, workspace_id: str) -> None:
        self.workspace_id = workspace_id
        super().__init__()


class WorkspaceTreeExpansionChanged(Message):
    """A non-search workspace disclosure gesture changed."""

    def __init__(self, workspace_id: str, *, expanded: bool) -> None:
        self.workspace_id = workspace_id
        self.expanded = expanded
        super().__init__()


class WorkspaceTreeContextChanged(Message):
    """The Tree cursor changed the visible contextual action target."""

    def __init__(self, data: WorkspaceTreeNodeData | None) -> None:
        self.data = data
        super().__init__()


class WorkspaceTreeFocusRecoveryRequested(Message):
    """A focused Tree lost its row and focus must return to its owning section."""


class WorkspaceTreeMenuRequested(Message):
    """The user asked for the row action menu on one tree node (TASK-25712).

    Posted by a pointer press on a row's right-edge action marker or the
    ``m`` binding on the cursor row. The tree stays display-only: the owning
    ``ChatScreen`` mounts the anchored menu (the workspace action menu for a
    workspace node, the conversation action menu for a chat node).
    """

    KIND_WORKSPACE = "workspace"
    KIND_CONVERSATION = "conversation"

    def __init__(
        self,
        *,
        kind: str,
        workspace_id: str,
        conversation_id: str | None = None,
        title: str = "",
        native_session_id: str = "",
        screen_x: int,
        screen_y: int,
    ) -> None:
        """Create the message.

        Args:
            kind: ``KIND_WORKSPACE`` or ``KIND_CONVERSATION``.
            workspace_id: The workspace the row belongs to.
            conversation_id: The PERSISTED conversation id for chat rows;
                None for workspace rows and for unsaved native rows (whose
                tree identity is a synthetic ``native:<session-id>`` key the
                menu must never hand to persistence APIs).
            title: The row's display title (first physical line), for the
                conversation menu's target.
            native_session_id: The open session id behind an unsaved native
                row (the synthetic key's suffix), so Copy-as-markdown can
                read the live transcript; empty for persisted rows.
            screen_x: Absolute column to anchor the menu at.
            screen_y: Absolute row to anchor the menu at (the screen mounts
                the menu just below this row).
        """
        self.kind = kind
        self.workspace_id = workspace_id
        self.conversation_id = conversation_id
        self.title = title
        self.native_session_id = native_session_id
        self.screen_x = screen_x
        self.screen_y = screen_y
        super().__init__()


def _menu_conversation_payload(
    data: WorkspaceTreeNodeData,
) -> tuple[str | None, str, str]:
    """Return the menu's persisted conversation id and title for one row.

    TASK-25712 review (PR #2255): unsaved native rows carry a synthetic
    ``native:<session-id>`` key as their tree identity. The action menu must
    see ``None`` for those, so the pure model disables persistence-only
    commands ("Send or save this chat first") instead of handing the
    synthetic key to the database. The title is the row's first physical
    line, so rename/delete/confirmations name the chat the user pressed.

    TASK-25886: the synthetic key's suffix IS the open session's id --
    returned separately so Copy-as-markdown can read the live chat-store
    transcript for open tabs instead of the database.
    """

    conversation_id = data.conversation_id
    native_session_id = ""
    if conversation_id is not None and conversation_id.startswith("native:"):
        native_session_id = conversation_id[len("native:") :]
        conversation_id = None
    first_line = str(data.raw_label or "").splitlines()[:1]
    return conversation_id, (first_line[0] if first_line else ""), native_session_id


class ConsoleWorkspaceTree(Tree[WorkspaceTreeNodeData]):
    """Incrementally synchronize the Console Workspace projection into a Tree.

    The hidden synthetic root is structural only. Business node objects survive
    labels, markers, ordering, and membership changes so Textual's cursor and
    local scroll state remain attached to the same objects.
    """

    COMPONENT_CLASSES = Tree.COMPONENT_CLASSES | {
        "conversation-attention-ready",
        "conversation-attention-paused",
        "conversation-attention-approval-required",
        "conversation-attention-blocked",
        "conversation-attention-running",
        "conversation-attention-info",
        "conversation-attention-error",
    }

    BINDINGS = [
        *Tree.BINDINGS,
        Binding("left", "workspace_left", "Collapse", show=False),
        Binding("right", "workspace_right", "Expand", show=False),
        Binding("s", "workspace_star", "Star/Unstar", show=False),
        Binding("m", "workspace_menu", "Row menu", show=False),
    ]

    # TASK-22203: class-level default because ``watch_cursor_line`` (and with
    # it ``_update_tooltip``) can fire inside ``Tree.__init__``, before this
    # subclass's instance attributes are assigned. Only ever reassigned to a
    # fresh immutable tuple, never mutated, so the shared default is safe.
    _tooltip_memo_key: tuple[object, ...] | None = None

    # TASK-48992: the row Textual last marked as hovered (class-level default for
    # the same reason as above).
    _hovered_node: TreeNode[WorkspaceTreeNodeData] | None = None

    # TASK-22202: last completed ``sync_projection`` inputs — (projection,
    # expanded ids, search flag). A value-equal push (the 5 Hz run-tick path
    # while nothing changed) returns before any per-row work. Class-level
    # default for the same hand-built-fixture reason as the tooltip memo.
    _projection_memo: (
        tuple[tuple[WorkspaceTreeWorkspace, ...], frozenset[str], bool] | None
    ) = None

    if ascii_glyph_mode():
        ICON_NODE = "> "
        ICON_NODE_EXPANDED = "v "
        LINES = {
            "default": ("  ", "| ", "`-", "|-"),
            "bold": ("  ", "| ", "`-", "|-"),
            "double": ("  ", "| ", "`-", "|-"),
        }
    else:
        ICON_NODE = f"{resolve_glyph('▸')} "
        ICON_NODE_EXPANDED = f"{resolve_glyph('▾')} "
        LINES = {
            "default": ("  ", "│ ", "└─", "├─"),
            "bold": ("  ", "┃ ", "┗━", "┣━"),
            "double": ("  ", "║ ", "╚═", "╠═"),
        }

    def __init__(self, **kwargs) -> None:
        if ascii_glyph_mode():
            self.ICON_NODE = "> "
            self.ICON_NODE_EXPANDED = "v "
            self.LINES = {
                "default": ("  ", "| ", "`-", "|-"),
                "bold": ("  ", "| ", "`-", "|-"),
                "double": ("  ", "| ", "`-", "|-"),
            }
        super().__init__(
            Text("Workspace tree"),
            data=None,
            id=kwargs.pop("id", "console-workspace-tree"),
            **kwargs,
        )
        self.show_root = False
        self.auto_expand = False
        self.guide_depth = 4
        self.root.expand()
        self.root.allow_expand = False
        self.workspace_nodes: dict[str, TreeNode[WorkspaceTreeNodeData]] = {}
        self.conversation_nodes: dict[str, TreeNode[WorkspaceTreeNodeData]] = {}
        self.auxiliary_nodes: dict[str, TreeNode[WorkspaceTreeNodeData]] = {}
        self._syncing = False
        self._search_active = False
        self._search_expansion_snapshot: frozenset[str] | None = None
        self._search_workspace_ids_snapshot: frozenset[str] | None = None
        self._preferred_expanded_workspace_ids: set[str] = set()
        self.expansion_preferences_changed: Callable[[frozenset[str]], None] | None = (
            None
        )
        self.star_enabled = True
        self.can_focus = False
        self._pressed_node_key: str | None = None
        self._last_pointer_click_key: str | None = None
        # TASK-25712/TASK-27137: x-range (widget content cells, half-open) of
        # the right-edge action marker each menu-bearing row painted in its
        # LAST render pass, keyed by node key. Rebuilt by ``render_label``;
        # cleared at the start of every ``sync_projection`` pass so removed
        # rows can never keep a stale hit zone.
        self._menu_zones: dict[str, tuple[int, int]] = {}
        self._pressed_x: int | None = None
        # TASK-22203: identity+geometry key of the last computed tooltip, so
        # per-cursor-move and per-projection-push calls skip the cell-width
        # measurement and the tooltip write when nothing relevant changed.
        self._tooltip_memo_key: tuple[object, ...] | None = None
        # TASK-22202: see the class-level declaration.
        self._projection_memo = None

    @staticmethod
    def _workspace_label(workspace: WorkspaceTreeWorkspace) -> Text:
        marker = "● " if getattr(workspace, "active", False) else ""
        return Text(f"{marker}{_single_physical_row(workspace.label)}")

    @staticmethod
    def _conversation_label(conversation) -> Text:
        parts = []
        if conversation.starred:
            parts.append("★")
        prefix = f"{' '.join(parts)} " if parts else ""
        progress = (
            f"Progress: {conversation.progress_count} · "
            if conversation.progress_count
            else ""
        )
        urgent = " · ".join(
            dict.fromkeys(
                fact.label
                for fact in conversation.attention
                if fact.kind in {"approval", "blocked", "failed", "paused"}
            )
        )
        activity = f"{urgent} · " if urgent else ""
        return Text(
            f"{prefix}{activity}{progress}{_single_physical_row(conversation.title)}"
        )

    @staticmethod
    def _status_specs(
        workspace: WorkspaceTreeWorkspace,
    ) -> tuple[WorkspaceTreeNodeData, ...]:
        specs: list[WorkspaceTreeNodeData] = []
        workspace_id = workspace.workspace_id
        if workspace.loading:
            specs.append(
                WorkspaceTreeNodeData.auxiliary(
                    "status",
                    workspace_id,
                    f"status:{workspace_id}:loading",
                    "Loading…",
                )
            )
        if workspace.error:
            specs.append(
                WorkspaceTreeNodeData.auxiliary(
                    "status",
                    workspace_id,
                    f"status:{workspace_id}:error",
                    workspace.error,
                )
            )
            specs.append(
                WorkspaceTreeNodeData.auxiliary(
                    "retry",
                    workspace_id,
                    f"action:{workspace_id}:retry",
                    "Retry",
                )
            )
        if (
            not workspace.conversations
            and not workspace.loading
            and not workspace.error
        ):
            specs.append(
                WorkspaceTreeNodeData.auxiliary(
                    "status",
                    workspace_id,
                    f"status:{workspace_id}:empty",
                    "No conversations",
                )
            )
        if (
            workspace.next_cursor is not None
            and not workspace.loading
            and not workspace.error
        ):
            specs.append(
                WorkspaceTreeNodeData.auxiliary(
                    "load-more",
                    workspace_id,
                    f"action:{workspace_id}:load-more",
                    "Load more…",
                )
            )
        return tuple(specs)

    def sync_projection(
        self,
        workspaces: Iterable[WorkspaceTreeWorkspace],
        *,
        expanded_workspace_ids: set[str] | frozenset[str],
    ) -> None:
        """Apply a keyed immutable projection without clearing the native Tree.

        TASK-22202: a push whose projection, expansion preferences, and search
        state all match the last COMPLETED pass returns immediately — zero node
        writes, zero allocations, zero invalidations, no tooltip work. This is
        the 5 Hz run-tick path while nothing visible changed. The memo compares
        by identity first (the TASK-22201 tick build serves one shared state
        object within a tick) and by value across ticks (fresh, value-equal
        tuples of frozen dataclasses). It is cleared before a full pass runs
        (a raising pass can never leave a skippable half-applied tree), on
        every expansion change (gestures, search disclosure), and on unmount.
        """

        projection = tuple(workspaces)
        expanded = frozenset(expanded_workspace_ids)
        memo = self._projection_memo
        if (
            memo is not None
            and memo[2] == self._search_active
            and memo[1] == expanded
            and (memo[0] is projection or memo[0] == projection)
        ):
            self._preferred_expanded_workspace_ids = set(expanded)
            return
        self._projection_memo = None
        # TASK-25712: a full pass rebuilds every label; drop the previous
        # pass's action-marker hit zones so removed rows keep no stale target.
        self._menu_zones.clear()
        hovered_node = (
            self.get_node_at_line(self.hover_line) if self.hover_line >= 0 else None
        )
        hovered_key = (
            hovered_node.data.key
            if hovered_node is not None and hovered_node.data is not None
            else None
        )
        self._preferred_expanded_workspace_ids = set(expanded_workspace_ids)
        self._syncing = True
        try:
            wanted_workspace_ids = {workspace.workspace_id for workspace in projection}
            for workspace_id in tuple(self.workspace_nodes):
                if workspace_id not in wanted_workspace_ids:
                    self._remove_workspace(workspace_id)

            wanted_conversations = {
                conversation.conversation_id
                for workspace in projection
                for conversation in workspace.conversations
            }
            for conversation_id in tuple(self.conversation_nodes):
                if conversation_id not in wanted_conversations:
                    node = self.conversation_nodes.pop(conversation_id)
                    self._remove_node_with_cursor_fallback(node)

            wanted_auxiliary: set[str] = set()
            for workspace_index, workspace in enumerate(projection):
                workspace_node = self.workspace_nodes.get(workspace.workspace_id)
                workspace_data = WorkspaceTreeNodeData.workspace(
                    workspace.workspace_id, workspace.label
                )
                aggregate = present_conversation_attention(
                    tuple(
                        fact
                        for child in workspace.conversations
                        for fact in child.attention
                    ),
                    ascii_mode=ascii_glyph_mode(),
                )
                workspace_data = replace(
                    workspace_data,
                    hidden_attention=f"{aggregate.icon} {aggregate.label}"
                    if aggregate.summary
                    else "",
                )
                workspace_label = self._workspace_label(workspace)
                if workspace_node is None:
                    workspace_node = self.root.add(
                        workspace_label,
                        workspace_data,
                        before=workspace_index,
                        expand=workspace.workspace_id in expanded_workspace_ids,
                    )
                    self.workspace_nodes[workspace.workspace_id] = workspace_node
                else:
                    data_changed = workspace_node.data != workspace_data
                    if data_changed:
                        workspace_node.data = workspace_data
                    if workspace_node.label != workspace_label or (
                        data_changed and workspace_node.is_collapsed
                    ):
                        workspace_node.set_label(workspace_label)
                    if not self._node_is_at_index(
                        workspace_node, self.root, workspace_index
                    ):
                        self._move_node_preserving_identity(
                            workspace_node, self.root, workspace_index
                        )

                if not self._search_active:
                    should_expand = workspace.workspace_id in expanded_workspace_ids
                    if should_expand and workspace_node.is_collapsed:
                        workspace_node.expand()
                    elif not should_expand and workspace_node.is_expanded:
                        workspace_node.collapse()

                for conversation_index, conversation in enumerate(
                    workspace.conversations
                ):
                    presentation = present_conversation_attention(
                        conversation.attention,
                        custom_icon=conversation.icon,
                        ascii_mode=ascii_glyph_mode(),
                    )
                    data = WorkspaceTreeNodeData.conversation(
                        workspace.workspace_id,
                        conversation.conversation_id,
                        conversation.title,
                        starred=conversation.starred,
                        selected=conversation.selected,
                        star_enabled=conversation.star_enabled,
                        action_icon=presentation.icon,
                        action_summary=presentation.summary,
                        action_class=presentation.css_class,
                        action_color=conversation.color
                        if not conversation.attention
                        else "",
                    )
                    conversation_label = self._conversation_label(conversation)
                    node = self.conversation_nodes.get(conversation.conversation_id)
                    if node is None:
                        node = workspace_node.add_leaf(
                            conversation_label,
                            data,
                            before=conversation_index,
                        )
                        self.conversation_nodes[conversation.conversation_id] = node
                    else:
                        changed_data = node.data != data
                        if changed_data:
                            node.data = data
                        if changed_data or node.label != conversation_label:
                            node.set_label(conversation_label)
                        if not self._node_is_at_index(
                            node, workspace_node, conversation_index
                        ):
                            self._move_node_preserving_identity(
                                node, workspace_node, conversation_index
                            )

                specs = self._status_specs(workspace)
                for offset, data in enumerate(specs, len(workspace.conversations)):
                    wanted_auxiliary.add(data.key)
                    auxiliary_label = Text(_single_physical_row(data.raw_label))
                    node = self.auxiliary_nodes.get(data.key)
                    if node is None:
                        node = workspace_node.add_leaf(
                            auxiliary_label,
                            data,
                            before=offset,
                        )
                        self.auxiliary_nodes[data.key] = node
                    else:
                        if node.data != data:
                            node.data = data
                        if node.label != auxiliary_label:
                            node.set_label(auxiliary_label)
                        if not self._node_is_at_index(node, workspace_node, offset):
                            self._move_node_preserving_identity(
                                node, workspace_node, offset
                            )

            for key in tuple(self.auxiliary_nodes):
                if key not in wanted_auxiliary:
                    self._remove_node_with_cursor_fallback(
                        self.auxiliary_nodes.pop(key)
                    )
        finally:
            self._syncing = False
        # TASK-22202: lazy chain instead of materializing the full node set —
        # ``any`` short-circuits at the first selectable node (every workspace
        # node qualifies), so the non-empty case is O(1).
        self.can_focus = any(
            node.data is not None and node.data.selectable
            for node in chain(
                self.workspace_nodes.values(),
                self.conversation_nodes.values(),
                self.auxiliary_nodes.values(),
            )
        )
        if (
            self._pressed_node_key is not None
            and self._node_for_stable_key(self._pressed_node_key) is None
        ):
            self._pressed_node_key = None
            self._last_pointer_click_key = None
            self._request_focus_recovery()
        if hovered_key is not None:
            current_hovered_node = self.get_node_at_line(self.hover_line)
            current_hovered_data = (
                current_hovered_node.data if current_hovered_node is not None else None
            )
            if current_hovered_data is None or current_hovered_data.key != hovered_key:
                self.hover_line = -1
        self._update_tooltip()
        # TASK-22202: stored only after the pass fully completed, so a raising
        # pass leaves the memo empty and the next push reconciles for real.
        self._projection_memo = (projection, expanded, self._search_active)

    def render_label(
        self,
        node: TreeNode[WorkspaceTreeNodeData],
        base_style: Style,
        style: Style,
    ) -> Text:
        """Render one literal row with an end ellipsis inside the Tree width.

        TASK-27137: workspace rows end in ``@`` and conversation rows in their
        state icon (``_action_affordance``), each its menu opener. Content is
        truncated and padded before the marker, and its absolute x-range is
        recorded in ``_menu_zones`` so painted and clickable geometry agree.

        Args:
            node: Tree node whose label is being rendered.
            base_style: Style used for the unfocused row and action marker.
            style: Style used for the focused cursor marker.

        Returns:
            The rendered row label with truncation and any action affordance.
        """

        label = super().render_label(node, base_style, style)
        if node.data is not None and node.data.selected:
            label.stylize("bold")
        toggle = (
            (self.ICON_NODE_EXPANDED if node.is_expanded else self.ICON_NODE)
            if node.allow_expand
            else ""
        )
        toggle_length = len(toggle)
        marker = (
            ("| " if ascii_glyph_mode() else "▌ ") if node is self.cursor_node else "  "
        )
        marker_style = style if node is self.cursor_node else base_style
        label = Text.assemble(
            label[:toggle_length],
            (marker, marker_style),
            label[toggle_length:],
        )
        data = node.data
        if (
            data is not None
            and data.kind == "workspace"
            and node.is_collapsed
            and data.hidden_attention
        ):
            label.append(f" · {data.hidden_attention}")
        affordance = self._action_affordance(data)
        content_budget = self._label_budget(node)
        label.truncate(content_budget, overflow="ellipsis")
        if affordance is not None and data is not None:
            label.append(" " * max(0, content_budget - label.cell_len), base_style)
            action_style = base_style
            if data.action_class:
                # TASK-41648: Tree measures row widths through render_label, and
                # the left rail syncs in compose, before styles are applied.
                # Applying styles calls notify_style_update, which clears the
                # rich-style cache and (Tree) the line cache, so painted rows
                # get the real style.
                action_style = self.get_component_rich_style(
                    data.action_class, default=base_style
                )
            elif data.action_color:
                action_style = Style(color=data.action_color)
            label.append(affordance, action_style)
            end = self._visible_guide_cells(node) + label.cell_len
            self._menu_zones[data.key] = (end - cell_len(affordance), end)
        else:
            if data is not None:
                self._menu_zones.pop(data.key, None)
        return label

    @staticmethod
    def _action_affordance(data) -> str | None:
        if data is None:
            return None
        if data.kind == "conversation":
            icon = data.action_icon or ("[chat]" if ascii_glyph_mode() else "💬")
            return icon + " " * max(
                0,
                conversation_action_width(ascii_mode=ascii_glyph_mode())
                - cell_len(icon),
            )
        return " @" if data.kind == "workspace" else None

    def _label_budget(self, node: TreeNode[WorkspaceTreeNodeData]) -> int:
        """Return the content-cell budget for one row's label.

        TASK-27137: menu-bearing rows reserve their right-edge action marker,
        so content truncates two cells early. Render and the tooltip fit
        decision share this budget.
        """

        budget = self._available_label_cells(node)
        data = node.data
        affordance = self._action_affordance(data)
        if affordance is not None:
            budget -= cell_len(affordance)
        return max(1, budget)

    def _visible_guide_cells(self, node: TreeNode[WorkspaceTreeNodeData]) -> int:
        """Return the native guide cells painted before one node label."""

        guide_cells = 0
        ancestor = node.parent
        while ancestor is not None and (self.show_root or ancestor is not self.root):
            guide_cells += self.guide_depth
            ancestor = ancestor.parent
        return guide_cells

    def _available_label_cells(self, node: TreeNode[WorkspaceTreeNodeData]) -> int:
        """Return the painted label budget after visible native guides."""

        return max(
            1,
            self.scrollable_content_region.width - self._visible_guide_cells(node),
        )

    def _untruncated_visible_label(self, node: TreeNode[WorkspaceTreeNodeData]) -> str:
        """Return the complete literal label measured for truncation."""

        toggle = (
            (self.ICON_NODE_EXPANDED if node.is_expanded else self.ICON_NODE)
            if node.allow_expand
            else ""
        )
        marker = (
            ("| " if ascii_glyph_mode() else "▌ ") if node is self.cursor_node else "  "
        )
        return f"{toggle}{marker}{node.label.plain}"

    @property
    def preferred_expanded_workspace_ids(self) -> frozenset[str]:
        """Return current non-search disclosure preferences."""

        return frozenset(self._preferred_expanded_workspace_ids)

    @property
    def search_active(self) -> bool:
        """Whether disclosure gestures are currently transient search state."""

        return self._search_active

    def on_unmount(self) -> None:
        """Drop owner maps when Textual retires this Tree instance."""

        self.workspace_nodes.clear()
        self.conversation_nodes.clear()
        self.auxiliary_nodes.clear()
        self._projection_memo = None

    def _remove_workspace(self, workspace_id: str) -> None:
        node = self.workspace_nodes.pop(workspace_id)
        for conversation_id, conversation_node in tuple(
            self.conversation_nodes.items()
        ):
            if conversation_node.parent is node:
                self.conversation_nodes.pop(conversation_id)
        for key, auxiliary_node in tuple(self.auxiliary_nodes.items()):
            if auxiliary_node.parent is node:
                self.auxiliary_nodes.pop(key)
        self._remove_node_with_cursor_fallback(node)

    @staticmethod
    def _contains_node(
        ancestor: TreeNode[WorkspaceTreeNodeData],
        node: TreeNode[WorkspaceTreeNodeData] | None,
    ) -> bool:
        while node is not None:
            if node is ancestor:
                return True
            node = node.parent
        return False

    @staticmethod
    def _first_selectable(
        nodes: Iterable[TreeNode[WorkspaceTreeNodeData]],
    ) -> TreeNode[WorkspaceTreeNodeData] | None:
        return next(
            (node for node in nodes if node.data is not None and node.data.selectable),
            None,
        )

    def _remove_node_with_cursor_fallback(
        self, node: TreeNode[WorkspaceTreeNodeData]
    ) -> None:
        """Remove a true deletion after choosing its logical cursor neighbor."""

        if self._contains_node(node, self.cursor_node):
            # TASK-48992: earlier changes in this push leave line numbers stale. A
            # rebuild also moves the cursor out of a workspace that just collapsed.
            _ = self._tree_lines
        if self._contains_node(node, self.cursor_node):
            parent = node.parent
            siblings = tuple(parent.children) if parent is not None else ()
            index = siblings.index(node)
            target = self._first_selectable(siblings[index + 1 :])
            if target is None:
                target = self._first_selectable(reversed(siblings[:index]))
            if target is None and parent is not None and parent is not self.root:
                parent_data = parent.data
                if parent_data is not None and parent_data.selectable:
                    target = parent
            if target is None:
                owner = (
                    parent if parent is not None and parent is not self.root else node
                )
                top_level = tuple(self.root.children)
                if owner in top_level:
                    owner_index = top_level.index(owner)
                    target = self._first_selectable(top_level[owner_index + 1 :])
                    if target is None:
                        target = self._first_selectable(
                            reversed(top_level[:owner_index])
                        )
            if target is None:
                self._request_focus_recovery()
            else:
                self.move_cursor(target)
        node.remove()

    def _request_focus_recovery(self) -> None:
        """Ask the rail to rehome focus, but only focus this tree holds.

        TASK-49220: a search empties the tree while the user types in the box.
        Checked here because focus can move before the rail handles the message.
        """
        if not self.is_attached:
            return
        focused = self.screen.focused
        if focused is None:
            # In a background terminal window, Textual parks the focus here.
            focused = getattr(self.app, "_last_focused_on_app_blur", None)
        if focused is self:
            self.post_message(WorkspaceTreeFocusRecoveryRequested())

    def _node_for_stable_key(
        self, key: str | None
    ) -> TreeNode[WorkspaceTreeNodeData] | None:
        """Resolve a current node from the three existing keyed registries."""

        if key is None:
            return None
        if key.startswith("workspace:"):
            return self.workspace_nodes.get(key.removeprefix("workspace:"))
        if key.startswith("conversation:"):
            return self.conversation_nodes.get(key.removeprefix("conversation:"))
        return self.auxiliary_nodes.get(key)

    def _select_node(self, node: TreeNode[WorkspaceTreeNodeData]) -> None:
        """Move the cursor and expand a collapsed workspace label."""

        self.move_cursor(node)
        data = node.data
        if data is not None and data.kind == "workspace" and node.is_collapsed:
            node.expand()

    def _activate_node(self, node: TreeNode[WorkspaceTreeNodeData] | None) -> None:
        """Post activation for a business row or an immediate auxiliary action."""

        data = node.data if node is not None else None
        if data is None or not data.selectable:
            return
        if data.kind == "workspace" and data.workspace_id is not None:
            self.post_message(WorkspaceTreeWorkspaceSelected(data.workspace_id))
        elif (
            data.kind == "conversation"
            and data.workspace_id is not None
            and data.conversation_id is not None
        ):
            self.post_message(
                WorkspaceTreeConversationSelected(
                    data.workspace_id, data.conversation_id
                )
            )
        elif data.kind == "load-more" and data.workspace_id is not None:
            self.post_message(WorkspaceTreeLoadMoreRequested(data.workspace_id))
        elif data.kind == "retry" and data.workspace_id is not None:
            self.post_message(WorkspaceTreeRetryRequested(data.workspace_id))

    def _move_node_preserving_identity(
        self,
        node: TreeNode[WorkspaceTreeNodeData],
        parent: TreeNode[WorkspaceTreeNodeData],
        index: int,
    ) -> None:
        """Version-pinned Textual 8.2.8 reparent/reorder primitive.

        Textual has no public move API. Public remove/add unregisters the old
        object and loses cursor identity, so ADR-083 permits this one isolated
        private-shape operation. Any version or shape mismatch fails closed.
        """

        required = (
            textual.__version__ == _TEXTUAL_PRIVATE_MOVE_VERSION
            and hasattr(self, "_tree_nodes")
            and hasattr(self, "_invalidate")
            and hasattr(node, "_parent")
            and hasattr(node, "_children")
            and hasattr(parent, "_children")
            and node.id in self._tree_nodes
            and self._tree_nodes[node.id] is node
        )
        if not required:
            raise RuntimeError(
                "Console workspace Tree move requires exact Textual 8.2.8 private shape"
            )
        old_parent = node._parent
        if old_parent is None or not hasattr(old_parent, "_children"):
            raise RuntimeError(
                "Console workspace Tree move requires exact Textual 8.2.8 private shape"
            )
        old_index = old_parent._children.index(node)
        bounded_index = max(0, min(index, len(parent._children)))
        if old_parent is parent and old_index == bounded_index:
            return
        old_parent._children.pop(old_index)
        parent._children.insert(bounded_index, node)
        node._parent = parent
        self._invalidate()

    @staticmethod
    def _node_is_at_index(
        node: TreeNode[WorkspaceTreeNodeData],
        parent: TreeNode[WorkspaceTreeNodeData],
        index: int,
    ) -> bool:
        """Return whether a keyed node already occupies its projected slot."""

        children = parent.children
        return (
            node.parent is parent
            and 0 <= index < len(children)
            and children[index] is node
        )

    def set_search_active(
        self,
        active: bool,
        *,
        forced_workspace_ids: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Enter/leave transient search disclosure without writing preferences."""

        if active and not self._search_active:
            self._search_expansion_snapshot = frozenset(
                workspace_id
                for workspace_id, node in self.workspace_nodes.items()
                if node.is_expanded
            )
            self._search_workspace_ids_snapshot = frozenset(self.workspace_nodes)
            # TASK-22202: search-state flips change what sync_projection would
            # do with the same inputs; never serve a cross-flip skip. (The
            # memo key carries the flag too — this is the explicit belt.)
            self._projection_memo = None
        if active:
            self._search_active = True
            for workspace_id in forced_workspace_ids:
                node = self.workspace_nodes.get(workspace_id)
                if node is not None and node.is_collapsed:
                    node.expand()
            return
        if not self._search_active:
            return
        self._projection_memo = None
        snapshot = self._search_expansion_snapshot or frozenset()
        original_workspace_ids = self._search_workspace_ids_snapshot or frozenset()
        self._search_active = False
        self._syncing = True
        try:
            for workspace_id, node in self.workspace_nodes.items():
                is_new_workspace = workspace_id not in original_workspace_ids
                should_expand = workspace_id in snapshot or is_new_workspace
                if is_new_workspace:
                    self._preferred_expanded_workspace_ids.add(workspace_id)
                if should_expand and node.is_collapsed:
                    node.expand()
                elif not should_expand and node.is_expanded:
                    node.collapse()
        finally:
            self._syncing = False
        self._search_expansion_snapshot = None
        self._search_workspace_ids_snapshot = None

    def _on_mouse_down(self, event: events.MouseDown) -> None:
        """Capture the pressed node before an owning rail may reflow."""

        # Keep MouseDown bubbling so the owning rail may reveal this section.
        # Native Tree MouseDown only brokers metadata; Click remains suppressed
        # below because this widget owns selection and activation semantics.
        self._pressed_node_key = None
        self._pressed_x = event.x
        meta = event.style.meta
        line = meta.get("line")
        node = self.get_node_at_line(line) if isinstance(line, int) else None
        data = node.data if node is not None else None
        if data is not None:
            self._pressed_node_key = data.key
        if node is not None and meta.get("toggle", False):
            self._toggle_node(node)
            self._pressed_node_key = None
            self._last_pointer_click_key = None
            self._update_tooltip()

    def _pressed_menu_affordance(
        self,
        data: WorkspaceTreeNodeData,
    ) -> bool:
        """Whether the pressed cell was the row's right-edge action marker.

        TASK-25712: the zone comes from the row's own last ``render_label``
        pass, so the hit-test matches what is painted without duplicating
        the indent/guide math. A missing zone (auxiliary rows, stale
        geometry) is simply not an affordance press.
        """

        if self._pressed_x is None:
            return False
        zone = self._menu_zones.get(data.key)
        if zone is None:
            return False
        start, end = zone
        return start <= self._pressed_x < end

    async def _on_click(self, event: events.Click) -> None:
        """Resolve the complete pointer gesture only through its pressed key."""

        event.prevent_default()
        async with self.lock:
            pressed_key = self._pressed_node_key
            self._pressed_node_key = None
            node = self._node_for_stable_key(pressed_key)
            if node is None:
                self._last_pointer_click_key = None
                if pressed_key is not None:
                    self._request_focus_recovery()
                return
            data = node.data
            if data is None or not data.selectable:
                self._last_pointer_click_key = None
                return
            if data.kind in {"workspace", "conversation"} and (
                self._pressed_menu_affordance(data)
            ):
                # TASK-25712/TASK-27137: the edge marker opens the row's
                # action menu instead of selecting or activating it.
                self._last_pointer_click_key = None
                conversation_id, title, native_sid = _menu_conversation_payload(data)
                self.post_message(
                    WorkspaceTreeMenuRequested(
                        kind=(
                            WorkspaceTreeMenuRequested.KIND_WORKSPACE
                            if data.kind == "workspace"
                            else WorkspaceTreeMenuRequested.KIND_CONVERSATION
                        ),
                        workspace_id=str(data.workspace_id or ""),
                        conversation_id=conversation_id,
                        title=title,
                        native_session_id=native_sid,
                        screen_x=event.screen_x,
                        screen_y=event.screen_y + 1,
                    )
                )
                return
            selected = self.cursor_node
            selected_key = (
                selected.data.key if selected is not None and selected.data else None
            )
            activate_double_click = (
                event.chain == 2
                and data.key == self._last_pointer_click_key == selected_key
            )
            self._select_node(node)
            if data.kind in {"load-more", "retry"}:
                self._activate_node(node)
                self._last_pointer_click_key = None
                return
            if activate_double_click:
                self._activate_node(node)
            self._last_pointer_click_key = data.key

    def action_workspace_menu(self) -> None:
        """Open the row action menu for the cursor row (``m`` binding)."""

        node = self.cursor_node
        data = node.data if node is not None else None
        if data is None or data.kind not in {"workspace", "conversation"}:
            return
        region = self.region
        if not region:
            return
        line = self.cursor_line
        zone = self._menu_zones.get(data.key)
        anchor_x = (
            region.x + min(zone[1], region.width - 1)
            if zone is not None
            else region.right - 1
        )
        anchor_y = region.y + max(0, line - int(self.scroll_offset.y)) + 1
        conversation_id, title, native_sid = _menu_conversation_payload(data)
        self.post_message(
            WorkspaceTreeMenuRequested(
                kind=(
                    WorkspaceTreeMenuRequested.KIND_WORKSPACE
                    if data.kind == "workspace"
                    else WorkspaceTreeMenuRequested.KIND_CONVERSATION
                ),
                workspace_id=str(data.workspace_id or ""),
                conversation_id=conversation_id,
                title=title,
                native_session_id=native_sid,
                screen_x=anchor_x,
                screen_y=anchor_y,
            )
        )

    def action_toggle_node(self) -> None:
        """Toggle the cursor's branch; Textual reads "no cursor" as the last row."""

        if self.cursor_node is not None:
            super().action_toggle_node()

    def action_select_cursor(self) -> None:
        """Activate the current row from the keyboard Enter binding."""

        self._activate_node(self.cursor_node)

    def on_tree_node_selected(
        self, event: Tree.NodeSelected[WorkspaceTreeNodeData]
    ) -> None:
        """Keep externally posted native selection messages non-business.

        Args:
            event: The native Tree selection message to consume.
        """

        event.stop()

    def on_tree_node_expanded(
        self, event: Tree.NodeExpanded[WorkspaceTreeNodeData]
    ) -> None:
        self.hover_line = -1
        # TASK-22202: disclosure changed outside sync_projection — the next
        # push must reconcile for real, not skip on the last pass's memo.
        self._projection_memo = None
        self._record_expansion_gesture(event.node)
        self._update_tooltip()

    def on_tree_node_collapsed(
        self, event: Tree.NodeCollapsed[WorkspaceTreeNodeData]
    ) -> None:
        self.hover_line = -1
        # TASK-22202: see on_tree_node_expanded.
        self._projection_memo = None
        self._record_expansion_gesture(event.node)
        self._update_tooltip()
        # The rebuild above moves a hidden cursor here, but it never scrolls.
        if self.cursor_node is event.node:
            self.scroll_to_node(event.node, animate=False)

    def _record_expansion_gesture(self, node: TreeNode[WorkspaceTreeNodeData]) -> None:
        data = node.data
        if (
            self._syncing
            or self._search_active
            or data is None
            or data.kind != "workspace"
            or data.workspace_id is None
        ):
            return
        if node.is_expanded:
            self._preferred_expanded_workspace_ids.add(data.workspace_id)
        else:
            self._preferred_expanded_workspace_ids.discard(data.workspace_id)
        callback = self.expansion_preferences_changed
        if callback is not None:
            callback(frozenset(self._preferred_expanded_workspace_ids))
        self.post_message(
            WorkspaceTreeExpansionChanged(
                data.workspace_id,
                expanded=node.is_expanded,
            )
        )

    def action_workspace_left(self) -> None:
        node = self.cursor_node
        if node is None or node is self.root:
            return
        data = node.data
        if data is not None and data.kind == "workspace":
            if node.is_expanded:
                node.collapse()
            return
        parent = node.parent
        if parent is not None and parent is not self.root:
            self.move_cursor(parent)

    def action_workspace_right(self) -> None:
        node = self.cursor_node
        if node is None or node is self.root or not node.allow_expand:
            return
        if node.is_collapsed:
            node.expand()
            return
        target = self._first_selectable(node.children)
        if target is not None:
            self.move_cursor(target)

    def action_workspace_star(self) -> None:
        node = self.cursor_node
        data = node.data if node is not None else None
        if (
            data is None
            or data.kind != "conversation"
            or not self.star_enabled
            or not data.star_enabled
            or data.workspace_id is None
            or data.conversation_id is None
        ):
            return
        self.post_message(
            WorkspaceTreeStarRequested(
                data.workspace_id,
                data.conversation_id,
                starred=data.starred,
            )
        )

    def action_cursor_parent(self) -> None:
        node = self.cursor_node
        if node is None or node.parent is None or node.parent is self.root:
            return
        super().action_cursor_parent()

    def action_cursor_parent_next_sibling(self) -> None:
        node = self.cursor_node
        if node is None or node.parent is None:
            return
        target = node.parent.next_sibling
        if target is not None and target is not self.root:
            self.move_cursor(target, animate=True)

    def action_cursor_previous_sibling(self) -> None:
        node = self.cursor_node
        if node is None or node is self.root:
            return
        target = node.previous_sibling
        if target is None:
            parent = node.parent
            if parent is None or parent is self.root:
                return
            target = parent
        self.move_cursor(target, animate=True)

    def action_cursor_next_sibling(self) -> None:
        node = self.cursor_node
        if node is None or node is self.root:
            return
        target = node.next_sibling
        if target is None and node.parent is not None:
            target = node.parent.next_sibling
        if target is not None and target is not self.root:
            self.move_cursor(target, animate=True)

    def validate_cursor_line(self, value: int) -> int:
        """Keep the cursor off lines that belong to no row, or to another one.

        TASK-48992: Textual allows line 0 in an empty tree. After a refill the
        cursor then sat on a line with no node, where Enter and ``m`` did nothing.

        Textual also re-assigns the cursor's line on every row rebuild, and a row
        a collapse has hidden keeps its old line, which another row may own now.
        The cursor goes to the collapsed row instead. Once rows are built, only
        that re-assignment can see a hidden cursor row.

        Args:
            value: The proposed cursor line.

        Returns:
            The collapsed ancestor's line when the cursor row is hidden, else the
            clamped line, or -1 when the tree has no rows.
        """

        if not self._tree_lines:
            return -1
        if self.cursor_line >= 0 and self.cursor_node is not None:
            ancestor = self.cursor_node.parent
            while ancestor is not None:
                if ancestor.is_collapsed:
                    value = ancestor.line  # The topmost one wins: it is visible.
                ancestor = ancestor.parent
        return super().validate_cursor_line(value)

    def watch_cursor_line(self, old_value: int, new_value: int) -> None:
        super().watch_cursor_line(old_value, new_value)
        self._update_tooltip()
        self._post_context_changed()

    def watch_hover_line(self, old_value: int, new_value: int) -> None:
        super().watch_hover_line(old_value, new_value)
        # TASK-48992: Textual unmarks whatever row is at the old line now. If rows
        # moved, that is another row, and the one hovered before stays highlighted.
        node = self.get_node_at_line(new_value) if new_value >= 0 else None
        if self._hovered_node is not None and self._hovered_node is not node:
            self._hovered_node._hover = False
        self._hovered_node = node
        self._update_tooltip()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Clear hover identity when local Tree scrolling moves rows.

        Args:
            old_value: The previous vertical scroll offset.
            new_value: The replacement vertical scroll offset.
        """

        super().watch_scroll_y(old_value, new_value)
        if round(old_value) != round(new_value) and self.hover_line >= 0:
            self.hover_line = -1

    def on_resize(self, _event: events.Resize) -> None:
        """Recompute truncation after Tree or outer-rail width changes.

        Args:
            _event: The Textual resize event.
        """

        self.call_after_refresh(self._update_tooltip)

    def _update_tooltip(self) -> None:
        """Expose a truncated row's full label, or a chat's title and state.

        Only the cursor row's help offers ``m``, because that key opens the
        cursor row's menu whatever row the pointer is on.

        TASK-22203: memoized on the target's identity and geometry (node key,
        raw label, visible label, expansion, content width, cursor) — this runs on
        every cursor move, hover change, and projection push (the 5 Hz tick
        path while streaming), and only a changed target or width should pay
        the ``cell_len`` measurement and the tooltip write.
        """

        # TASK-48992: build pending rows first; the build can move the cursor line.
        _ = self._tree_lines
        line = self.hover_line if self.hover_line >= 0 else self.cursor_line
        node = self.get_node_at_line(line) if line >= 0 else None
        data = node.data if node is not None else None
        label = node.label if node is not None else ""
        memo_key = (
            data.key if data is not None else None,
            (data.raw_label, data.action_summary) if data is not None else "",
            getattr(label, "plain", str(label)),
            bool(node is not None and node.is_expanded),
            self.scrollable_content_region.width,
            node is self.cursor_node,
        )
        if memo_key == self._tooltip_memo_key:
            return
        self._tooltip_memo_key = memo_key
        self.tooltip = (
            Text(
                " · ".join(
                    part
                    for part in (
                        data.raw_label,
                        data.action_summary,
                        "m: conversation actions" if node is self.cursor_node else "",
                    )
                    if part
                )
            )
            if data is not None and data.kind == "conversation"
            else Text(data.raw_label)
            if data is not None
            and cell_len(self._untruncated_visible_label(node))
            > self._label_budget(node)
            else None
        )

    def _post_context_changed(self) -> None:
        if not self.is_mounted:
            return
        node = self.cursor_node
        data = node.data if node is not None and node is not self.root else None
        self.post_message(WorkspaceTreeContextChanged(data))


__all__ = [
    "ConsoleWorkspaceTree",
    "WorkspaceTreeConversationSelected",
    "WorkspaceTreeContextChanged",
    "WorkspaceTreeExpansionChanged",
    "WorkspaceTreeFocusRecoveryRequested",
    "WorkspaceTreeLoadMoreRequested",
    "WorkspaceTreeNodeData",
    "WorkspaceTreeRetryRequested",
    "WorkspaceTreeStarRequested",
    "WorkspaceTreeWorkspaceSelected",
]
