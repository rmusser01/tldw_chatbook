"""Native Textual Tree contracts for the Console Workspaces section."""

from __future__ import annotations

from dataclasses import replace

import pytest
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.events import Click
from textual.widgets import Input, Tree
from textual.widgets._tooltip import Tooltip

import tldw_chatbook.Widgets.Console.console_workspace_tree as tree_module
from tldw_chatbook.Widgets.Console.console_workspace_tree import (
    ConsoleWorkspaceTree,
    WorkspaceTreeConversationSelected,
    WorkspaceTreeFocusRecoveryRequested,
    WorkspaceTreeLoadMoreRequested,
    WorkspaceTreeMenuRequested,
    WorkspaceTreeNodeData,
    WorkspaceTreeRetryRequested,
    WorkspaceTreeStarRequested,
    WorkspaceTreeWorkspaceSelected,
)
from tldw_chatbook.Workspaces.conversation_attention import ConversationAttentionFact
from tldw_chatbook.Workspaces.workspace_tree_state import (
    WorkspaceTreeConversation,
    WorkspaceTreeWorkspace,
)


def _workspace(
    workspace_id: str,
    label: str,
    *conversations: tuple[str, str],
    loading: bool = False,
    error: str = "",
    next_cursor: str | None = None,
) -> WorkspaceTreeWorkspace:
    return WorkspaceTreeWorkspace(
        workspace_id=workspace_id,
        label=label,
        conversations=tuple(
            WorkspaceTreeConversation(
                conversation_id=conversation_id,
                title=title,
                starred=False,
                updated_sort=index,
                selected=False,
                run_marker="",
            )
            for index, (conversation_id, title) in enumerate(conversations)
        ),
        loading=loading,
        error=error,
        next_cursor=next_cursor,
    )


class _TreeHarness(App[None]):
    CSS = """
    Screen { layout: vertical; }
    ConsoleWorkspaceTree { height: 8; width: 32; }
    Input { height: 1; }
    """

    def __init__(self, tree: ConsoleWorkspaceTree) -> None:
        super().__init__()
        self.workspace_tree = tree
        self.messages: list[object] = []

    def compose(self) -> ComposeResult:
        yield Input(id="workspace-search")
        yield self.workspace_tree

    def on_workspace_tree_workspace_selected(
        self, event: WorkspaceTreeWorkspaceSelected
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_conversation_selected(
        self, event: WorkspaceTreeConversationSelected
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_star_requested(
        self, event: WorkspaceTreeStarRequested
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_focus_recovery_requested(
        self, event: WorkspaceTreeFocusRecoveryRequested
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_load_more_requested(
        self, event: WorkspaceTreeLoadMoreRequested
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_retry_requested(
        self, event: WorkspaceTreeRetryRequested
    ) -> None:
        self.messages.append(event)

    def on_workspace_tree_menu_requested(
        self, event: WorkspaceTreeMenuRequested
    ) -> None:
        self.messages.append(event)


def _tree() -> ConsoleWorkspaceTree:
    tree = ConsoleWorkspaceTree(id="console-workspace-tree")
    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1"},
    )
    return tree


def test_native_configuration_and_literal_unicode_labels() -> None:
    tree = ConsoleWorkspaceTree()
    raw_workspace = "[bold]研究 👩🏽‍💻\nignored"
    raw_conversation = "[red]会話 🧪\nignored"
    tree.sync_projection(
        (_workspace("w", raw_workspace, ("c", raw_conversation)),),
        expanded_workspace_ids={"w"},
    )

    assert isinstance(tree, Tree)
    assert tree.show_root is False
    assert tree.auto_expand is False
    assert tree.guide_depth == 4
    assert tree.root.is_expanded is True
    assert tree.root.allow_expand is False
    assert tree.ICON_NODE and tree.ICON_NODE_EXPANDED
    assert all(len(glyphs) == 4 for glyphs in tree.LINES.values())
    assert tree.workspace_nodes["w"].label.plain == "[bold]研究 👩🏽‍💻"
    assert tree.conversation_nodes["c"].label.plain.endswith("[red]会話 🧪")
    assert isinstance(tree.workspace_nodes["w"].label, Text)
    assert tree.workspace_nodes["w"].data.raw_label == raw_workspace


@pytest.mark.asyncio
async def test_workspace_and_chat_action_markers_share_the_right_edge() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        edge = tree.scrollable_content_region.width
        workspace = tree.workspace_nodes["w1"]
        conversation = tree.conversation_nodes["c1"]

        assert tree._menu_zones[workspace.data.key] == (edge - 2, edge)
        assert tree._menu_zones[conversation.data.key] == (edge - 4, edge)
        assert tree.render_line(int(workspace._line)).text[edge - 1] == "@"
        assert (
            "💬" in tree.render_line(int(conversation._line)).crop(edge - 4, edge).text
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("line", "kind"),
    [
        (0, WorkspaceTreeMenuRequested.KIND_WORKSPACE),
        (1, WorkspaceTreeMenuRequested.KIND_CONVERSATION),
    ],
)
async def test_right_edge_marker_opens_the_matching_row_menu(
    line: int,
    kind: str,
) -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        edge = tree.scrollable_content_region.width - 1

        assert await pilot.click(tree, offset=(edge, line))
        await pilot.pause()

        requests = [
            message
            for message in app.messages
            if isinstance(message, WorkspaceTreeMenuRequested)
        ]
        assert [request.kind for request in requests] == [kind]


def test_failed_page_offers_retry_without_a_competing_load_more_action() -> None:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace(
                "w",
                "Workspace",
                ("c", "Settled"),
                error="Couldn't load conversations.",
                next_cursor=75,
            ),
        ),
        expanded_workspace_ids={"w"},
    )

    kinds = tuple(
        child.data.kind
        for child in tree.workspace_nodes["w"].children
        if child.data is not None
    )
    assert "retry" in kinds
    assert "load-more" not in kinds


def test_ascii_mode_uses_only_ascii_tree_icons_and_guides(monkeypatch) -> None:
    monkeypatch.setattr(tree_module, "ascii_glyph_mode", lambda: True)
    tree = ConsoleWorkspaceTree()

    assert tree.ICON_NODE == "> "
    assert tree.ICON_NODE_EXPANDED == "v "
    assert all(
        glyph.isascii() for guide_set in tree.LINES.values() for glyph in guide_set
    )


@pytest.mark.asyncio
async def test_enter_activates_and_space_left_right_only_change_disclosure() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w2"]
        tree.move_cursor(workspace)
        tree.focus()
        await pilot.press("enter")
        await pilot.pause()

        assert workspace.is_collapsed
        assert isinstance(app.messages[-1], WorkspaceTreeWorkspaceSelected)
        assert app.messages[-1].workspace_id == "w2"

        message_count = len(app.messages)
        await pilot.press("space")
        await pilot.pause()
        assert workspace.is_expanded
        await pilot.press("left", "right")
        await pilot.pause()
        assert len(app.messages) == message_count


@pytest.mark.asyncio
async def test_single_label_click_selects_and_expands_without_activation() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w2"]

        assert workspace.is_collapsed
        assert await pilot.click(tree, offset=(4, 3))
        await pilot.pause()
        assert workspace.is_expanded
        assert tree.cursor_node is workspace
        assert not any(
            isinstance(message, WorkspaceTreeWorkspaceSelected)
            for message in app.messages
        )


@pytest.mark.asyncio
async def test_disclosure_glyph_click_toggles_without_activation() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w2"]

        assert workspace.is_collapsed
        assert await pilot.click(tree, offset=(0, 3))
        await pilot.pause()
        assert workspace.is_expanded
        assert not any(
            isinstance(message, WorkspaceTreeWorkspaceSelected)
            for message in app.messages
        )


@pytest.mark.asyncio
async def test_double_click_activates_only_the_same_selected_stable_key() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w2"]

        assert await pilot.click(tree, offset=(4, 3), times=2)
        await pilot.pause()

        assert tree.cursor_node is workspace
        assert [
            message.workspace_id
            for message in app.messages
            if isinstance(message, WorkspaceTreeWorkspaceSelected)
        ] == ["w2"]


@pytest.mark.asyncio
async def test_double_click_cancels_if_the_row_stopped_being_selected() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w2"]
        tree._last_pointer_click_key = workspace.data.key
        tree._pressed_node_key = workspace.data.key
        tree.move_cursor(tree.workspace_nodes["w1"])

        await tree._on_click(
            Click(
                tree,
                4,
                int(workspace._line),
                0,
                0,
                1,
                False,
                False,
                False,
                chain=2,
            )
        )
        await pilot.pause()

        assert tree.cursor_node is workspace
        assert not any(
            isinstance(message, WorkspaceTreeWorkspaceSelected)
            for message in app.messages
        )


@pytest.mark.asyncio
async def test_conversation_single_click_selects_and_double_click_activates_once() -> (
    None
):
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        conversation = tree.conversation_nodes["c1"]

        assert await pilot.click(tree, offset=(7, 1))
        await pilot.pause()
        assert tree.cursor_node is conversation
        assert not any(
            isinstance(message, WorkspaceTreeConversationSelected)
            for message in app.messages
        )

        assert await pilot.click(tree, offset=(7, 1), times=2)
        await pilot.pause()
        assert [
            message.conversation_id
            for message in app.messages
            if isinstance(message, WorkspaceTreeConversationSelected)
        ] == ["c1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workspace", "message_type"),
    [
        (
            _workspace("w", "Workspace", next_cursor="p2"),
            WorkspaceTreeLoadMoreRequested,
        ),
        (
            _workspace("w", "Workspace", error="offline"),
            WorkspaceTreeRetryRequested,
        ),
    ],
)
async def test_auxiliary_pointer_actions_remain_immediate(
    workspace: WorkspaceTreeWorkspace,
    message_type: type[object],
) -> None:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection((workspace,), expanded_workspace_ids={"w"})
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        action = next(
            node
            for node in tree.auxiliary_nodes.values()
            if node.data is not None and node.data.selectable
        )

        assert await pilot.click(tree, offset=(8, int(action._line)))
        await pilot.pause()
        assert tree.cursor_node is action
        assert sum(isinstance(item, message_type) for item in app.messages) == 1


@pytest.mark.asyncio
async def test_selected_and_active_markers_are_independently_legible() -> None:
    active_workspace = replace(_workspace("w1", "One"), active=True)
    active_conversation = replace(
        _workspace("w2", "Two", ("c2", "Chat")).conversations[0],
        selected=True,
    )
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            active_workspace,
            WorkspaceTreeWorkspace(
                workspace_id="w2",
                label="Two",
                conversations=(active_conversation,),
                next_cursor=None,
            ),
        ),
        expanded_workspace_ids={"w2"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        neither = tree.workspace_nodes["w2"]
        active_only = tree.workspace_nodes["w1"]
        selected_active = tree.conversation_nodes["c2"]

        tree.move_cursor(neither)
        await pilot.pause()
        selected_only_text = tree.render_label(neither, Style(), Style()).plain
        active_only_text = tree.render_label(active_only, Style(), Style()).plain
        tree.move_cursor(selected_active)
        await pilot.pause()
        selected_active_text = tree.render_label(
            selected_active, Style(), Style()
        ).plain
        neither_text = tree.render_label(neither, Style(), Style()).plain

        assert "▌" not in neither_text
        assert "▌" in selected_only_text
        assert "●" in active_only_text
        assert selected_active.data.selected
        assert "›" not in selected_active_text
        assert "▌" in selected_active_text
        assert "▌" not in active_only_text


@pytest.mark.asyncio
async def test_truncation_tooltip_uses_cell_width_and_clears_after_growth() -> None:
    short = "Research Lab"
    raw_long = "界🙂" * 20
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace("short", short),
            _workspace("long", raw_long),
        ),
        expanded_workspace_ids=set(),
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(100, 20)) as pilot:
        tree.styles.width = 24
        await pilot.pause()

        tree.move_cursor(tree.workspace_nodes["short"])
        await pilot.pause()
        assert tree.tooltip is None

        tree.move_cursor(tree.workspace_nodes["long"])
        await pilot.pause()
        assert isinstance(tree.tooltip, Text)
        assert tree.tooltip.plain == raw_long

        tree.styles.width = 96
        await pilot.pause()
        assert tree.tooltip is None


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("scrolling", [False, True])
async def test_tooltip_boundary_matches_compositor_painted_viewport(
    nested: bool,
    scrolling: bool,
) -> None:
    filler_count = 8 if scrolling else 0
    if nested:
        conversations = (("target", "x"),) + tuple(
            (f"filler-{index}", "filler") for index in range(filler_count)
        )
        projection = (_workspace("w", "Parent", *conversations),)
        expanded = {"w"}
    else:
        projection = (_workspace("target", "x"),) + tuple(
            _workspace(f"filler-{index}", "filler") for index in range(filler_count)
        )
        expanded = set()

    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection, expanded_workspace_ids=expanded)
    app = _TreeHarness(tree)
    async with app.run_test(size=(40, 12)) as pilot:
        tree.styles.width = 20
        tree.styles.height = 4 if scrolling else 8
        tree.styles.overflow_x = "hidden"
        tree.styles.overflow_y = "auto"
        tree.styles.scrollbar_gutter = "auto"
        tree.styles.scrollbar_size_vertical = 1
        await pilot.pause()

        assert tree.show_vertical_scrollbar is scrolling
        viewport_cells = tree.scrollable_content_region.width
        guide_cells = tree.guide_depth if nested else 0
        disclosure_cells = 0 if nested else 2
        marker_cells = 2
        action_cells = 4 if nested else 2
        exact_raw = "x" * (
            viewport_cells
            - guide_cells
            - disclosure_cells
            - marker_cells
            - action_cells
        )
        over_raw = exact_raw + "x"

        if nested:
            exact_projection = (_workspace("w", "Parent", ("target", exact_raw)),)
            target = tree.conversation_nodes["target"]
        else:
            exact_projection = (_workspace("target", exact_raw),)
            target = tree.workspace_nodes["target"]
        if scrolling:
            exact_projection += projection[1:] if not nested else ()
            if nested:
                exact_projection = (
                    _workspace(
                        "w", "Parent", ("target", exact_raw), *conversations[1:]
                    ),
                )
        tree.sync_projection(exact_projection, expanded_workspace_ids=expanded)
        tree.move_cursor(target)
        await pilot.pause()

        painted_row_index = tree.region.y + target.line - int(tree.scroll_offset.y)
        painted_row = app.screen._compositor.render_strips()[painted_row_index].text[
            tree.region.x : tree.region.right
        ]
        assert "…" not in painted_row
        assert (str(tree.tooltip) if tree.tooltip is not None else None) == (
            f"{exact_raw} · m: conversation actions" if nested else None
        )

        if nested:
            over_projection = (
                _workspace("w", "Parent", ("target", over_raw), *conversations[1:]),
            )
        else:
            over_projection = (_workspace("target", over_raw),) + projection[1:]
        tree.sync_projection(over_projection, expanded_workspace_ids=expanded)
        await pilot.pause()

        painted_row_index = tree.region.y + target.line - int(tree.scroll_offset.y)
        painted_row = app.screen._compositor.render_strips()[painted_row_index].text[
            tree.region.x : tree.region.right
        ]
        assert "…" in painted_row
        assert isinstance(tree.tooltip, Text)
        assert tree.tooltip.plain == (
            f"{over_raw} · m: conversation actions" if nested else over_raw
        )


@pytest.mark.asyncio
async def test_fitting_collapsed_workspace_disclosure_has_no_tooltip() -> None:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (_workspace("w", "abcde"),),
        expanded_workspace_ids=set(),
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(40, 12)) as pilot:
        tree.styles.width = 12
        await pilot.pause()
        tree.move_cursor(tree.workspace_nodes["w"])
        await pilot.pause()

        assert "…" not in tree.render_line(0).text
        assert tree.tooltip is None


@pytest.mark.asyncio
async def test_tree_tooltip_renders_markup_looking_label_literally() -> None:
    raw = "[bold]abc"
    tree = ConsoleWorkspaceTree()
    tree.sync_projection((_workspace("w", raw),), expanded_workspace_ids=set())
    app = _TreeHarness(tree)
    app.TOOLTIP_DELAY = 0.01

    async with app.run_test(size=(40, 12), tooltips=True) as pilot:
        tree.styles.width = 10
        await pilot.pause()
        assert await pilot.hover(tree, offset=(4, 0))
        await pilot.pause(0.05)

        tooltip = app.screen.get_child_by_type(Tooltip)
        assert tooltip.display is True
        assert raw in str(tooltip.render())


@pytest.mark.asyncio
async def test_hover_tooltip_clears_when_projection_reflows_hovered_line() -> None:
    old_raw = "Old " + "界🙂" * 20
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace("first", "First"),
            _workspace("old", old_raw),
        ),
        expanded_workspace_ids=set(),
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.styles.width = 24
        await pilot.pause()
        old = tree.workspace_nodes["old"]
        tree.hover_line = int(old._line)
        await pilot.pause()
        assert isinstance(tree.tooltip, Text)
        assert tree.tooltip.plain == old_raw

        tree.sync_projection(
            (_workspace("replacement", "Fits"),),
            expanded_workspace_ids=set(),
        )
        await pilot.pause()

        assert tree.tooltip != old_raw


@pytest.mark.asyncio
async def test_pointer_hover_reaches_other_rows_while_the_cursor_is_on_a_chat() -> None:
    """TASK-48992: the tooltip of one row must not cancel hover on the next."""
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace("ws", "Work", ("a", "Chat A"), ("b", "Chat B")),
            _workspace("other", "Other"),
        ),
        expanded_workspace_ids={"ws"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["a"])
        await pilot.pause()
        assert str(tree.tooltip) == "Chat A · m: conversation actions"

        for node, tooltip in (
            # `m` opens the cursor row's menu, so only that row's help offers it.
            (tree.conversation_nodes["b"], "Chat B"),
            (tree.workspace_nodes["other"], "None"),
            (tree.conversation_nodes["a"], "Chat A · m: conversation actions"),
        ):
            assert await pilot.hover(tree, offset=(6, node.line))
            await pilot.pause()
            assert tree.hover_line == node.line
            assert str(tree.tooltip) == tooltip

        # The key is offered as soon as the cursor reaches the hovered row.
        assert await pilot.hover(tree, offset=(6, tree.conversation_nodes["b"].line))
        await pilot.pause()
        assert str(tree.tooltip) == "Chat B"
        tree.move_cursor(tree.conversation_nodes["b"])
        await pilot.pause()
        assert str(tree.tooltip) == "Chat B · m: conversation actions"


@pytest.mark.asyncio
async def test_a_row_that_moved_under_the_pointer_does_not_stay_highlighted() -> None:
    """TASK-48992: only the row under the pointer is highlighted after a reorder."""

    def projection(order: str):
        chats = [(key, f"Chat {key.upper()}") for key in order]
        return (_workspace("ws", "Work", *chats),)

    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection("abcd"), expanded_workspace_ids={"ws"})
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        rows = tree.conversation_nodes

        def background(key: str):
            label = f"Chat {key.upper()}"
            return next(
                segment.style.bgcolor
                for segment in tree.render_line(rows[key].line)
                if label in segment.text
            )

        tree.move_cursor(rows["a"])
        assert await pilot.hover(tree, offset=(6, rows["b"].line))
        await pilot.pause()
        assert background("b") != background("c")

        tree.sync_projection(projection("cabd"), expanded_workspace_ids={"ws"})
        await pilot.pause()
        assert tree.hover_line == -1
        assert tree.cursor_node is rows["a"]
        assert str(tree.tooltip) == "Chat A · m: conversation actions"

        assert await pilot.hover(tree, offset=(6, rows["d"].line))
        await pilot.pause()
        assert background("d") != background("c")
        assert background("b") == background("c")
        assert str(tree.tooltip) == "Chat D"


@pytest.mark.asyncio
async def test_tooltip_follows_the_cursor_row_when_a_reorder_moves_it() -> None:
    """TASK-48992: with nothing hovered, the tooltip describes the cursor's chat."""

    def projection(order: str):
        chats = [(key, f"Chat {key.upper()}") for key in order]
        return (_workspace("ws", "Work", *chats),)

    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection("abcd"), expanded_workspace_ids={"ws"})
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["a"])
        await pilot.pause()

        tree.sync_projection(projection("dcba"), expanded_workspace_ids={"ws"})
        await pilot.pause()

        assert tree.cursor_node is tree.conversation_nodes["a"]
        assert str(tree.tooltip) == "Chat A · m: conversation actions"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["down", "home"])
async def test_a_key_pressed_while_a_search_loads_does_not_strand_the_cursor(
    key: str,
) -> None:
    """TASK-48992: a search empties the tree, then fills it again under focus."""

    projection = (_workspace("ws", "Work", ("a", "Chat A")),)
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection, expanded_workspace_ids={"ws"})
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.focus()
        await pilot.pause()

        # With no row selected, the emptied tree keeps the focus.
        tree.sync_projection((), expanded_workspace_ids={"ws"})
        await pilot.press(key)
        await pilot.pause()
        assert tree.has_focus
        tree.sync_projection(projection, expanded_workspace_ids={"ws"})
        await pilot.pause()

        assert tree.cursor_line == -1
        await pilot.press("down")
        await pilot.pause()
        assert tree.cursor_node is tree.workspace_nodes["ws"]


@pytest.mark.asyncio
async def test_hover_clears_when_same_label_line_gets_a_different_stable_key() -> None:
    raw = "Same " + "界🙂" * 20
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace("cursor", "Fits"),
            _workspace("old", raw),
        ),
        expanded_workspace_ids=set(),
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.styles.width = 24
        await pilot.pause()
        tree.move_cursor(tree.workspace_nodes["cursor"])
        old = tree.workspace_nodes["old"]
        old_line = int(old._line)
        tree.hover_line = old_line
        await pilot.pause()
        assert isinstance(tree.tooltip, Text)
        assert tree.tooltip.plain == raw

        tree.sync_projection(
            (
                _workspace("cursor", "Fits"),
                _workspace("replacement", raw),
            ),
            expanded_workspace_ids=set(),
        )
        await pilot.pause()

        replacement = tree.workspace_nodes["replacement"]
        assert int(replacement._line) == old_line
        assert tree.hover_line == -1
        assert tree.tooltip is None


@pytest.mark.asyncio
async def test_collapse_does_not_transfer_fitting_child_hover_to_long_row() -> None:
    long_raw = "Replacement " + "界🙂" * 20
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (
            _workspace("parent", "Parent", ("child", "Fits")),
            _workspace("replacement", long_raw),
        ),
        expanded_workspace_ids={"parent"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.styles.width = 24
        await pilot.pause()
        parent = tree.workspace_nodes["parent"]
        child = tree.conversation_nodes["child"]
        tree.move_cursor(parent)
        child_line = child.line
        tree.hover_line = child_line
        await pilot.pause()
        assert str(tree.tooltip) == "Fits"

        parent.collapse()
        await pilot.pause()

        assert tree.workspace_nodes["replacement"].line == child_line
        assert tree.hover_line == -1
        assert tree.tooltip is None


@pytest.mark.asyncio
async def test_local_scroll_clears_stationary_pointer_hover_ownership() -> None:
    labels = tuple(f"Workspace {index} " + "界🙂" * 20 for index in range(8))
    projection = (_workspace("cursor", "Fits"),) + tuple(
        _workspace(f"w{index}", label) for index, label in enumerate(labels)
    )
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection, expanded_workspace_ids=set())
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.styles.width = 24
        tree.styles.height = 4
        await pilot.pause()
        tree.move_cursor(tree.workspace_nodes["cursor"])
        hovered = tree.workspace_nodes["w0"]
        assert await pilot.hover(tree, offset=(6, hovered.line))
        await pilot.pause()
        assert tree.hover_line == hovered.line
        assert isinstance(tree.tooltip, Text)
        assert tree.tooltip.plain == labels[0]

        tree.scroll_relative(y=3, animate=False)
        await pilot.pause()

        assert tree.scroll_y == 3
        pointer_line = int(tree.scroll_y) + hovered.line
        assert tree.get_node_at_line(pointer_line) is tree.workspace_nodes["w3"]
        assert tree.hover_line == -1
        assert tree.tooltip is None


@pytest.mark.asyncio
async def test_long_literal_label_renders_on_one_ellipsized_physical_row() -> None:
    tree = ConsoleWorkspaceTree()
    raw = "[bold]" + "界🙂" * 30 + "\nsecond physical row"
    tree.sync_projection(
        (_workspace("w", raw),),
        expanded_workspace_ids=set(),
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(24, 12)) as pilot:
        await pilot.pause()
        rendered = tree.render_line(0).text

        assert "[bold]" in rendered
        assert "second physical row" not in rendered
        assert "…" in rendered


@pytest.mark.asyncio
async def test_status_nodes_are_inert_and_tree_tabs_when_not_overflowing() -> None:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (_workspace("w", "One", loading=True, error="offline", next_cursor="p2"),),
        expanded_workspace_ids={"w"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        assert tree.max_scroll_y == 0
        assert tree.can_focus is True
        tree.focus()
        status = next(iter(tree.auxiliary_nodes.values()))
        tree.move_cursor(status)
        await pilot.press("enter", "space", "s")
        await pilot.pause()
        assert app.messages == []


@pytest.mark.asyncio
async def test_plain_and_shift_navigation_never_reaches_hidden_root_or_none(
    monkeypatch,
) -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        first = tree.workspace_nodes["w1"]
        leaf = tree.conversation_nodes["c1"]
        tree.move_cursor(first)
        tree.focus()
        await pilot.press("left", "shift+left", "shift+up")
        assert tree.cursor_node is first
        requested_nodes = []
        original_move_cursor = tree.move_cursor

        def record_move(node, *args, **kwargs):
            requested_nodes.append(node)
            return original_move_cursor(node, *args, **kwargs)

        monkeypatch.setattr(tree, "move_cursor", record_move)
        tree.action_cursor_parent()
        tree.action_cursor_previous_sibling()
        assert tree.cursor_node is first
        assert tree.root not in requested_nodes

        first.expand()
        await pilot.pause()
        tree.move_cursor(leaf)
        await pilot.press("right")
        assert tree.cursor_node is leaf

        last = tree.workspace_nodes["w2"]
        tree.move_cursor(last)
        await pilot.press("shift+right", "shift+down")
        assert tree.cursor_node is last


@pytest.mark.asyncio
async def test_right_on_expanded_workspace_moves_to_first_selectable_child() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        workspace = tree.workspace_nodes["w1"]
        tree.move_cursor(workspace)
        tree.focus()

        await pilot.press("right")

        assert tree.cursor_node is tree.conversation_nodes["c1"]


@pytest.mark.asyncio
async def test_removal_cursor_fallback_uses_logical_neighbors_before_hidden_root() -> (
    None
):
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["c1"])

        tree.sync_projection(
            (
                _workspace("w1", "One", ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        assert tree.cursor_node is tree.conversation_nodes["c2"]

        tree.sync_projection(
            (
                _workspace("w1", "One"),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        assert tree.cursor_node is tree.workspace_nodes["w1"]

        tree.sync_projection(
            (_workspace("w2", "Two", ("c3", "Third")),),
            expanded_workspace_ids=set(),
        )
        assert tree.cursor_node is tree.workspace_nodes["w2"]
        assert tree.cursor_node is not tree.root


@pytest.mark.asyncio
async def test_removing_the_row_above_too_keeps_the_cursor_on_its_neighbor() -> None:
    """TASK-48992: the first removal leaves the neighbor's line number stale."""

    chats = tuple((name, f"Chat {name}") for name in "abcde")
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (_workspace("w1", "One", *chats),), expanded_workspace_ids={"w1"}
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["b"])

        tree.sync_projection(
            (_workspace("w1", "One", *chats[2:]),), expanded_workspace_ids={"w1"}
        )
        await pilot.pause()

        assert tree.cursor_node is tree.conversation_nodes["c"]


@pytest.mark.asyncio
async def test_a_push_that_collapses_and_removes_the_cursor_row_keeps_its_workspace() -> (
    None
):
    """TASK-48992: the removed row's neighbors are hidden, so none may be picked."""

    others = (_workspace("w2", "Two"), _workspace("w3", "Three"))
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(
        (_workspace("w1", "One", ("c1", "First"), next_cursor="more"), *others),
        expanded_workspace_ids={"w1"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.auxiliary_nodes["action:w1:load-more"])

        tree.sync_projection(
            (_workspace("w1", "One", ("c1", "First")), *others),
            expanded_workspace_ids=set(),
        )
        await pilot.pause()

        assert tree.cursor_node is tree.workspace_nodes["w1"]


@pytest.mark.asyncio
async def test_collapsing_workspace_moves_descendant_cursor_to_workspace() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["c2"])
        tree.focus()
        tree.workspace_nodes["w1"].collapse()
        await pilot.pause()
        assert tree.cursor_node is tree.workspace_nodes["w1"]
        assert tree.workspace_nodes["w1"].is_collapsed


@pytest.mark.asyncio
@pytest.mark.parametrize("collapse", ["click", "hover", "push"])
async def test_a_hidden_cursor_moves_to_its_own_collapsed_workspace(
    collapse: str,
) -> None:
    """TASK-48992: the rows can be rebuilt before NodeCollapsed is handled."""

    projection = (
        _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
        _workspace("w2", "Two"),
        _workspace("w3", "Three"),
    )
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection, expanded_workspace_ids={"w1"})
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["c1"])
        await pilot.pause()

        if collapse == "click":
            assert await pilot.click(tree, offset=(0, 0))
        elif collapse == "hover":
            assert await pilot.hover(tree, offset=(6, 2))
            assert tree.hover_line == 2
            tree.workspace_nodes["w1"].collapse()
        else:
            tree.sync_projection(projection, expanded_workspace_ids=set())
        await pilot.pause()

        assert tree.workspace_nodes["w1"].is_collapsed
        assert tree.cursor_node is tree.workspace_nodes["w1"]
        assert tree.cursor_line == tree.workspace_nodes["w1"].line


@pytest.mark.asyncio
async def test_clearing_a_search_scrolls_to_the_workspace_it_collapses() -> None:
    """TASK-48992: the cursor leaves a hidden chat, so the view must follow."""

    chats = tuple((f"c{index}", f"Chat {index}") for index in range(30))
    projection = (_workspace("w0", "Zero"), _workspace("w1", "One", *chats)) + tuple(
        _workspace(f"x{index}", f"Other {index}") for index in range(12)
    )
    tree = ConsoleWorkspaceTree()
    tree.sync_projection(projection, expanded_workspace_ids=set())
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.set_search_active(True, forced_workspace_ids={"w1"})
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["c29"])
        await pilot.pause()
        assert tree.scroll_y > 20

        # The rail's order: the full projection first, then the search ends.
        tree.sync_projection(projection, expanded_workspace_ids=set())
        tree.set_search_active(False)
        await pilot.pause()

        workspace = tree.workspace_nodes["w1"]
        assert tree.cursor_node is workspace
        assert tree.scroll_y <= workspace.line < tree.scroll_y + tree.size.height


@pytest.mark.asyncio
async def test_contextual_star_only_posts_for_focused_conversation() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["c1"])
        tree.focus()
        await pilot.press("s")
        await pilot.pause()
        assert isinstance(app.messages[-1], WorkspaceTreeStarRequested)
        assert app.messages[-1].conversation_id == "c1"

        message_count = len(app.messages)
        app.query_one("#workspace-search", Input).focus()
        await pilot.press("s")
        await pilot.pause()
        assert len(app.messages) == message_count


@pytest.mark.asyncio
async def test_contextual_star_ignores_unmarkable_native_conversation() -> None:
    tree = ConsoleWorkspaceTree()
    conversation = WorkspaceTreeConversation(
        conversation_id="native:session-7",
        title="Unsaved roleplay",
        starred=False,
        updated_sort="",
        selected=False,
        run_marker="",
        star_enabled=False,
    )
    tree.sync_projection(
        (
            WorkspaceTreeWorkspace(
                workspace_id="w1",
                label="One",
                conversations=(conversation,),
                next_cursor=None,
            ),
        ),
        expanded_workspace_ids={"w1"},
    )
    app = _TreeHarness(tree)

    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.conversation_nodes["native:session-7"])
        tree.focus()
        await pilot.press("s")
        await pilot.pause()

        assert not any(
            isinstance(message, WorkspaceTreeStarRequested) for message in app.messages
        )


@pytest.mark.asyncio
async def test_keyed_sync_preserves_identity_cursor_and_registration_across_move() -> (
    None
):
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        node = tree.conversation_nodes["c1"]
        node_id = node.id
        tree.move_cursor(node)

        tree.sync_projection(
            (
                _workspace("w2", "Two", ("c1", "Renamed"), ("c3", "Third")),
                _workspace("w1", "One", ("c2", "Second")),
            ),
            expanded_workspace_ids={"w1", "w2"},
        )
        await pilot.pause()

        assert tree.conversation_nodes["c1"] is node
        assert node.parent is tree.workspace_nodes["w2"]
        assert node.label.plain.endswith("Renamed")
        assert tree.get_node_by_id(node_id) is node
        assert tree.cursor_node is node


def test_private_move_fails_closed_when_textual_shape_is_not_exact(monkeypatch) -> None:
    tree = _tree()
    node = tree.conversation_nodes["c1"]
    monkeypatch.delattr(tree, "_tree_nodes")

    with pytest.raises(RuntimeError, match="Textual 8.2.8"):
        tree._move_node_preserving_identity(
            node,
            tree.workspace_nodes["w2"],
            0,
        )


def test_private_move_fails_closed_on_textual_version_mismatch_without_mutation(
    monkeypatch,
) -> None:
    tree = _tree()
    node = tree.conversation_nodes["c1"]
    original_parent = node.parent
    original_children = tuple(original_parent.children)
    invalidations: list[None] = []
    monkeypatch.setattr(tree_module.textual, "__version__", "8.2.9")
    monkeypatch.setattr(tree, "_invalidate", lambda: invalidations.append(None))

    with pytest.raises(RuntimeError, match="Textual 8.2.8"):
        tree._move_node_preserving_identity(node, tree.workspace_nodes["w2"], 0)

    assert node.parent is original_parent
    assert tuple(original_parent.children) == original_children
    assert tree.get_node_by_id(node.id) is node
    assert invalidations == []


def test_private_cross_parent_move_preserves_identity_with_one_invalidation(
    monkeypatch,
) -> None:
    tree = _tree()
    node = tree.conversation_nodes["c1"]
    node_id = node.id
    invalidations: list[None] = []
    monkeypatch.setattr(tree, "_invalidate", lambda: invalidations.append(None))

    tree._move_node_preserving_identity(node, tree.workspace_nodes["w2"], 0)

    assert node is tree.conversation_nodes["c1"]
    assert node.parent is tree.workspace_nodes["w2"]
    assert tree.get_node_by_id(node_id) is node
    assert invalidations == [None]


def test_private_same_parent_move_treats_index_as_final_position(monkeypatch) -> None:
    tree = _tree()
    parent = tree.workspace_nodes["w1"]
    first = tree.conversation_nodes["c1"]
    second = parent.children[1]
    invalidations: list[None] = []
    monkeypatch.setattr(tree, "_invalidate", lambda: invalidations.append(None))

    tree._move_node_preserving_identity(first, parent, 1)

    assert tuple(parent.children[:2]) == (second, first)
    assert invalidations == [None]


def test_identical_keyed_sync_does_not_invalidate_native_tree(monkeypatch) -> None:
    """A passive refresh leaves every unchanged native node untouched."""

    tree = _tree()
    nodes = {
        data.key: node
        for node in (
            *tree.workspace_nodes.values(),
            *tree.conversation_nodes.values(),
            *tree.auxiliary_nodes.values(),
        )
        if (data := node.data) is not None
    }
    update_counts = {key: node._updates for key, node in nodes.items()}
    invalidations: list[None] = []
    move_requests: list[tuple[str, str, int]] = []
    original_move = tree._move_node_preserving_identity

    def record_move(node, parent, index) -> None:
        parent_key = parent.data.key if parent.data is not None else "root"
        move_requests.append((node.data.key, parent_key, index))
        original_move(node, parent, index)

    monkeypatch.setattr(tree, "_invalidate", lambda: invalidations.append(None))
    monkeypatch.setattr(tree, "_move_node_preserving_identity", record_move)

    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1"},
    )

    assert invalidations == []
    assert move_requests == []
    assert {key: node._updates for key, node in nodes.items()} == update_counts


def _arm_zero_work_probes(monkeypatch, tree: ConsoleWorkspaceTree) -> list[str]:
    """Record every reconcile leg a skipped push must never execute."""

    events: list[str] = []
    original_workspace = WorkspaceTreeNodeData.workspace.__func__
    original_conversation = WorkspaceTreeNodeData.conversation.__func__

    def recording_workspace(cls, *args, **kwargs):
        events.append("node-data")
        return original_workspace(cls, *args, **kwargs)

    def recording_conversation(cls, *args, **kwargs):
        events.append("node-data")
        return original_conversation(cls, *args, **kwargs)

    monkeypatch.setattr(
        WorkspaceTreeNodeData, "workspace", classmethod(recording_workspace)
    )
    monkeypatch.setattr(
        WorkspaceTreeNodeData, "conversation", classmethod(recording_conversation)
    )
    monkeypatch.setattr(tree, "_invalidate", lambda: events.append("invalidate"))
    original_get_node = tree.get_node_at_line

    def recording_get_node(line):
        events.append("get-node-at-line")
        return original_get_node(line)

    monkeypatch.setattr(tree, "get_node_at_line", recording_get_node)
    monkeypatch.setattr(
        tree, "_update_tooltip", lambda: events.append("update-tooltip")
    )
    return events


def test_value_equal_projection_push_is_a_zero_work_skip(monkeypatch) -> None:
    """TASK-22202: the 5 Hz unchanged-tick push does no per-row work at all."""

    tree = _tree()
    update_counts = {
        node.data.key: node._updates
        for node in (
            *tree.workspace_nodes.values(),
            *tree.conversation_nodes.values(),
            *tree.auxiliary_nodes.values(),
        )
    }
    events = _arm_zero_work_probes(monkeypatch, tree)

    # A fresh, value-equal tuple — exactly what a new tick build produces.
    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1"},
    )
    assert events == []

    # The identical object — the shared TASK-22201 within-tick build.
    projection = (
        _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
        _workspace("w2", "Two", ("c3", "Third")),
    )
    tree.sync_projection(projection, expanded_workspace_ids={"w1"})
    tree.sync_projection(projection, expanded_workspace_ids={"w1"})
    assert events == []
    assert {
        node.data.key: node._updates
        for node in (
            *tree.workspace_nodes.values(),
            *tree.conversation_nodes.values(),
            *tree.auxiliary_nodes.values(),
        )
    } == update_counts
    assert tree.preferred_expanded_workspace_ids == frozenset({"w1"})


def test_changed_projection_push_still_reconciles_after_skips(monkeypatch) -> None:
    """A real change after any number of skips must reach the native nodes."""

    tree = _tree()
    for _ in range(3):
        tree.sync_projection(
            (
                _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )

    changed = replace(
        _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
        conversations=(
            replace(
                _workspace("w1", "One", ("c1", "First")).conversations[0],
                run_marker="●",
                attention=(ConversationAttentionFact("running", "Running"),),
            ),
            _workspace("w1", "One", ("c2", "Second")).conversations[0],
        ),
    )
    tree.sync_projection(
        (changed, _workspace("w2", "Two", ("c3", "Third"))),
        expanded_workspace_ids={"w1"},
    )
    assert tree.conversation_nodes["c1"].data.action_icon == "⟳"

    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1"},
    )
    assert not tree.conversation_nodes["c1"].label.plain.startswith("●")


def test_single_conversation_change_invalidates_no_tree_wide_cache(monkeypatch) -> None:
    """TASK-22202 AC2: a marker change is already bounded, not whole-cache.

    Textual 8.2.8 keys ``Tree._line_cache`` on ``(y, hover, width,
    self._updates, pseudo_classes, tuple(node._updates for node in
    line.path))``. ``TreeNode.set_label`` bumps only the NODE's ``_updates``;
    only structural edits (add/remove/move/expand) reach ``Tree._invalidate``
    and its tree-wide ``self._updates``. So one changed conversation evicts
    exactly the lines whose path contains it, and the review's
    "one changed node blows EVERY cached tree line" premise does not hold for
    the run-marker/selection updates the 5 Hz tick actually produces.
    """

    tree = _tree()
    invalidations: list[None] = []
    monkeypatch.setattr(tree, "_invalidate", lambda: invalidations.append(None))
    tree_updates_before = tree._updates
    untouched_before = {
        key: node._updates
        for key, node in (
            ("workspace:w1", tree.workspace_nodes["w1"]),
            ("workspace:w2", tree.workspace_nodes["w2"]),
            ("conversation:c2", tree.conversation_nodes["c2"]),
            ("conversation:c3", tree.conversation_nodes["c3"]),
        )
    }
    changed = replace(
        _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
        conversations=(
            replace(
                _workspace("w1", "One", ("c1", "First")).conversations[0],
                run_marker="●",
                attention=(ConversationAttentionFact("running", "Running"),),
            ),
            _workspace("w1", "One", ("c2", "Second")).conversations[0],
        ),
    )

    tree.sync_projection(
        (changed, _workspace("w2", "Two", ("c3", "Third"))),
        expanded_workspace_ids={"w1"},
    )

    assert invalidations == []
    assert tree._updates == tree_updates_before
    assert {
        key: node._updates
        for key, node in (
            ("workspace:w1", tree.workspace_nodes["w1"]),
            ("workspace:w2", tree.workspace_nodes["w2"]),
            ("conversation:c2", tree.conversation_nodes["c2"]),
            ("conversation:c3", tree.conversation_nodes["c3"]),
        )
    } == untouched_before


def test_expanded_ids_change_alone_defeats_the_projection_skip() -> None:
    """Same projection, different disclosure preferences: must reconcile."""

    tree = _tree()
    assert tree.workspace_nodes["w2"].is_collapsed
    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1", "w2"},
    )
    assert tree.workspace_nodes["w2"].is_expanded


def test_search_flip_defeats_the_projection_skip(monkeypatch) -> None:
    """A search flip changes what a pass does; a stale skip must not survive."""

    tree = _tree()
    events = _arm_zero_work_probes(monkeypatch, tree)
    tree.set_search_active(True, forced_workspace_ids={"w2"})

    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
            _workspace("w2", "Two", ("c3", "Third")),
        ),
        expanded_workspace_ids={"w1"},
    )
    assert "node-data" in events


@pytest.mark.asyncio
async def test_disclosure_gesture_invalidates_the_projection_skip() -> None:
    """A user collapse between equal pushes must not be frozen by the memo.

    The pre-TASK-22202 reconcile re-applied ``expanded_workspace_ids`` on
    every push, so a stale push carrying the old preferences re-expanded a
    just-collapsed workspace. The memo must preserve exactly that behavior
    by refusing to skip once a disclosure gesture happened.
    """

    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.sync_projection(
            (
                _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        tree.workspace_nodes["w1"].collapse()
        await pilot.pause()
        assert tree.workspace_nodes["w1"].is_collapsed

        tree.sync_projection(
            (
                _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        assert tree.workspace_nodes["w1"].is_expanded


@pytest.mark.asyncio
async def test_projection_push_after_removal_is_safe_and_reconciles() -> None:
    """A stale push landing after Textual retired the Tree must not skip or
    crash on the cleared owner maps."""

    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.sync_projection(
            (
                _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        await tree.remove()
        await pilot.pause()
        assert tree.workspace_nodes == {}

        tree.sync_projection(
            (
                _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
                _workspace("w2", "Two", ("c3", "Third")),
            ),
            expanded_workspace_ids={"w1"},
        )
        assert set(tree.workspace_nodes) == {"w1", "w2"}


def test_keyed_sync_refreshes_only_the_changed_native_label() -> None:
    """A marker/title update does not schedule refreshes for passive siblings."""

    tree = _tree()
    nodes = {
        data.key: node
        for node in (
            *tree.workspace_nodes.values(),
            *tree.conversation_nodes.values(),
            *tree.auxiliary_nodes.values(),
        )
        if (data := node.data) is not None
    }
    update_counts = {key: node._updates for key, node in nodes.items()}
    changed = replace(
        _workspace("w1", "One", ("c1", "First"), ("c2", "Second")),
        conversations=(
            replace(
                _workspace("w1", "One", ("c1", "First")).conversations[0],
                run_marker="●",
                attention=(ConversationAttentionFact("running", "Running"),),
            ),
            _workspace("w1", "One", ("c2", "Second")).conversations[0],
        ),
    )

    tree.sync_projection(
        (changed, _workspace("w2", "Two", ("c3", "Third"))),
        expanded_workspace_ids={"w1"},
    )

    assert (
        tree.conversation_nodes["c1"]._updates == update_counts["conversation:c1"] + 1
    )
    assert {
        key: node._updates for key, node in nodes.items() if key != "conversation:c1"
    } == {
        key: count for key, count in update_counts.items() if key != "conversation:c1"
    }


@pytest.mark.asyncio
async def test_removing_final_selectable_node_requests_owning_section_recovery() -> (
    None
):
    tree = ConsoleWorkspaceTree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.sync_projection((_workspace("w1", "One"),), expanded_workspace_ids=set())
        await pilot.pause()
        tree.move_cursor(tree.workspace_nodes["w1"])
        tree.focus()
        await pilot.pause()

        tree.sync_projection((), expanded_workspace_ids=set())
        await pilot.pause()

        assert any(
            isinstance(message, WorkspaceTreeFocusRecoveryRequested)
            for message in app.messages
        )
        assert tree.can_focus is False


@pytest.mark.asyncio
async def test_space_without_a_cursor_row_toggles_nothing() -> None:
    """TASK-49220: line -1 made Textual toggle the last workspace."""
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.focus()
        await pilot.pause()
        assert tree.cursor_node is None
        before = {key: n.is_expanded for key, n in tree.workspace_nodes.items()}

        await pilot.press("space")
        await pilot.pause()
        assert {
            key: node.is_expanded for key, node in tree.workspace_nodes.items()
        } == before

        tree.move_cursor(tree.workspace_nodes["w1"])
        await pilot.press("space")
        await pilot.pause()
        assert tree.workspace_nodes["w1"].is_expanded is not before["w1"]


@pytest.mark.asyncio
async def test_disappearing_pressed_key_requests_keyed_focus_recovery() -> None:
    tree = _tree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        tree.move_cursor(tree.workspace_nodes["w1"])
        tree.focus()
        await pilot.pause()
        tree._pressed_node_key = "workspace:w2"
        tree._last_pointer_click_key = "workspace:w2"

        tree.sync_projection(
            (_workspace("w1", "One", ("c1", "First")),),
            expanded_workspace_ids={"w1"},
        )
        await pilot.pause()

        assert tree._pressed_node_key is None
        assert tree._last_pointer_click_key is None
        assert (
            sum(
                isinstance(message, WorkspaceTreeFocusRecoveryRequested)
                for message in app.messages
            )
            == 1
        )
        assert not any(
            isinstance(
                message,
                (WorkspaceTreeWorkspaceSelected, WorkspaceTreeConversationSelected),
            )
            for message in app.messages
        )

        tree._pressed_node_key = "workspace:gone"
        tree._last_pointer_click_key = "workspace:gone"
        await tree._on_click(Click(tree, 4, 0, 0, 0, 1, False, False, False, chain=1))
        await pilot.pause()
        assert (
            sum(
                isinstance(message, WorkspaceTreeFocusRecoveryRequested)
                for message in app.messages
            )
            == 2
        )


def test_search_expansion_snapshot_restores_exactly_without_persistence_messages() -> (
    None
):
    tree = _tree()
    persisted: list[frozenset[str]] = []
    tree.expansion_preferences_changed = persisted.append

    tree.set_search_active(True, forced_workspace_ids={"w2"})
    tree.workspace_nodes["w1"].collapse()
    tree.workspace_nodes["w2"].expand()
    tree._record_expansion_gesture(tree.workspace_nodes["w1"])
    tree.set_search_active(False)

    assert tree.workspace_nodes["w1"].is_expanded
    assert tree.workspace_nodes["w2"].is_collapsed
    assert persisted == []


def test_search_clear_restores_old_snapshot_and_seeds_new_workspaces_expanded() -> None:
    tree = _tree()
    tree.set_search_active(True, forced_workspace_ids={"w2"})
    tree.sync_projection(
        (
            _workspace("w1", "One", ("c1", "First")),
            _workspace("w2", "Two", ("c3", "Third")),
            _workspace("w3", "New", ("c4", "Fourth")),
        ),
        expanded_workspace_ids={"w1"},
    )

    tree.set_search_active(False)

    assert tree.workspace_nodes["w1"].is_expanded
    assert tree.workspace_nodes["w2"].is_collapsed
    assert tree.workspace_nodes["w3"].is_expanded
    assert "w3" in tree.preferred_expanded_workspace_ids


@pytest.mark.asyncio
async def test_passive_keyed_sync_preserves_local_scroll_offset_and_active_marker() -> (
    None
):
    tree = ConsoleWorkspaceTree()
    conversations = tuple((f"c{index}", f"Conversation {index}") for index in range(30))
    tree.sync_projection(
        (_workspace("w", "Workspace", *conversations),),
        expanded_workspace_ids={"w"},
    )
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        tree.scroll_y = 8
        await pilot.pause()
        offset = tree.scroll_y
        active = _workspace("w", "Renamed", *reversed(conversations))
        active = replace(active, active=True)
        tree.sync_projection((active,), expanded_workspace_ids={"w"})
        await pilot.pause()

        assert tree.scroll_y == offset
        assert tree.workspace_nodes["w"].label.plain.startswith("● ")


def test_true_deletion_uses_public_removal_and_drops_registration() -> None:
    tree = _tree()
    node = tree.conversation_nodes["c1"]
    node_id = node.id
    tree.sync_projection(
        (_workspace("w1", "One", ("c2", "Second")),),
        expanded_workspace_ids={"w1"},
    )

    assert "c1" not in tree.conversation_nodes
    with pytest.raises(Exception):
        tree.get_node_by_id(node_id)


def test_tree_disables_focus_only_when_it_has_no_actionable_nodes() -> None:
    tree = ConsoleWorkspaceTree()
    tree.sync_projection((), expanded_workspace_ids=set())
    assert tree.can_focus is False
    tree.sync_projection(
        (_workspace("w", "One"),),
        expanded_workspace_ids=set(),
    )
    assert tree.can_focus is True


def test_cursor_and_hover_publish_full_raw_tooltip() -> None:
    tree = ConsoleWorkspaceTree()
    raw = "A very long [bold] literal workspace identity"
    tree.sync_projection(
        (_workspace("w", raw),),
        expanded_workspace_ids=set(),
    )
    node = tree.workspace_nodes["w"]
    node._line = 0
    tree.cursor_line = 0
    tree.watch_cursor_line(-1, 0)
    assert isinstance(tree.tooltip, Text)
    assert tree.tooltip.plain == raw


def test_node_data_kinds_are_explicit() -> None:
    data = WorkspaceTreeNodeData.workspace("w", "Work")
    assert data.kind == "workspace"
    assert data.workspace_id == "w"
    assert data.selectable is True


@pytest.mark.parametrize(
    "ascii_mode,icon",
    [(False, "✉"), (False, "💬"), (True, "[approve]"), (True, "[chat]")],
)
def test_conversation_action_affordance_fits_shared_cell_budget(
    monkeypatch, ascii_mode, icon
):
    from types import SimpleNamespace

    from rich.cells import cell_len

    from tldw_chatbook.Widgets.Console import console_workspace_tree as tree_module
    from tldw_chatbook.Widgets.Console.conversation_row_presentation import (
        conversation_action_width,
    )

    monkeypatch.setattr(tree_module, "ascii_glyph_mode", lambda: ascii_mode)
    data = SimpleNamespace(kind="conversation", action_icon=icon)
    affordance = ConsoleWorkspaceTree._action_affordance(data)
    assert icon in affordance
    assert cell_len(affordance) == conversation_action_width(ascii_mode=ascii_mode)


@pytest.mark.asyncio
async def test_collapsed_workspace_explains_hidden_attention_without_duplicate_marker():
    from dataclasses import replace

    from tldw_chatbook.Workspaces.conversation_attention import (
        ConversationAttentionFact,
    )

    workspace = _workspace("w", "Work", ("c", "Reminder"))
    workspace = replace(
        workspace,
        conversations=(
            replace(
                workspace.conversations[0],
                attention=(ConversationAttentionFact("unread", "Unread"),),
            ),
        ),
    )
    tree = ConsoleWorkspaceTree()
    app = _TreeHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        tree.sync_projection((workspace,), expanded_workspace_ids=())
        await pilot.pause()
        node = tree.workspace_nodes["w"]
        assert "Unread" in tree.render_line(node.line).text
        node.expand()
        await pilot.pause()
        assert "Unread" not in tree.render_line(node.line).text
        assert "✉" in tree.render_line(tree.conversation_nodes["c"].line).text


class _RunningStyleHarness(_TreeHarness):
    CSS = (
        _TreeHarness.CSS
        + "ConsoleWorkspaceTree .conversation-attention-running { color: #00ff00; }"
    )


async def test_running_chat_synced_before_mount_gets_running_style_once_styled() -> (
    None
):
    """TASK-41648: the left rail syncs the tree in ``compose``, before Textual
    applies its styles. A running chat's row then asked for its component style
    while the row widths were measured and raised ``KeyError: No
    'conversation-attention-running' key in COMPONENT_CLASSES``, so the Console
    failed to compose while a chat held a run."""

    workspace = _workspace("w", "Work", ("c", "Busy"))
    workspace = replace(
        workspace,
        conversations=(
            replace(
                workspace.conversations[0],
                attention=(ConversationAttentionFact("running", "Running"),),
            ),
        ),
    )
    tree = ConsoleWorkspaceTree()
    tree.sync_projection((workspace,), expanded_workspace_ids={"w"})
    app = _RunningStyleHarness(tree)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        node = tree.conversation_nodes["c"]
        icon = node.data.action_icon
        painted = [
            segment
            for segment in tree.render_line(node.line)
            if icon in segment.text
        ]
        assert painted, f"no {icon!r} segment in the running row"
        assert painted[0].style.color.triplet == (0, 255, 0)
