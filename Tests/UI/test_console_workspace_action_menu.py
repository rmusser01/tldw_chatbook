"""The Workspaces-tree row action menus, driven through the real Console.

TASK-25712. TASK-23200 gave the grouped browser's conversation rows an
asterisk menu and TASK-25709 made it dismissable everywhere; this suite pins
the same pattern on the Workspaces tree: workspace rows open the workspace
action menu through ``@``, chat rows open the shared conversation menu through
their state icon (💬 at rest), both pointer affordances end at the right edge,
and the ``m`` binding is the keyboard equivalent.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from textual.color import Color
from textual.widgets import Button

from Tests.UI.test_console_dictation import (
    FakeDictationSession,
    _wait_for_mic_label,
)
from Tests.UI.test_console_left_rail import (
    _click_rail_toggle,
    make_console_pilot,
)
from Tests.UI.test_console_workspace_context_rail import _hold_workspace_state
from Tests.UI.test_console_workspace_tree_cursor_layout import (
    _console_with_probe_tree,
    _probe_workspace_state,
)
from tldw_chatbook.Chat import console_voice_input as voice_module
from tldw_chatbook.UI.Console_Modules import dictation as dictation_module
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console import (
    console_conversation_action_menu as conversation_action_menu_module,
)
from tldw_chatbook.Widgets.Console import (
    console_workspace_action_menu as workspace_action_menu_module,
)
from tldw_chatbook.Widgets.Console.console_conversation_action_menu import (
    ConsoleConversationActionMenu,
)
from tldw_chatbook.Widgets.Console.console_workspace_action_menu import (
    ConsoleWorkspaceActionMenu,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import (
    WorkspaceTreeMenuRequested,
)

pytestmark = pytest.mark.bootstrap_profile

_MENU_SETTLE_SECONDS = 0.4


def _stub_registry():
    """A registry resolving the two synthetic seeded workspaces."""

    records = {
        "ws-alpha": SimpleNamespace(
            workspace_id="ws-alpha", name="Workspace Alpha", active=True
        ),
        "ws-beta": SimpleNamespace(
            workspace_id="ws-beta", name="Workspace Beta", active=False
        ),
    }
    return SimpleNamespace(get_workspace=lambda ws_id: records.get(ws_id))


def _request_menu(console, *, kind: str, **kwargs) -> None:
    """Drive the screen's tree-menu seam the way the tree's message would."""
    payload = {
        "kind": kind,
        "workspace_id": "ws-beta",
        "screen_x": 4,
        "screen_y": 8,
    }
    payload.update(kwargs)
    console.on_workspace_tree_menu_requested(WorkspaceTreeMenuRequested(**payload))


async def _click_tree_marker(pilot, tree, node) -> None:
    """Click one rendered row marker through the mounted production tree."""
    edge = tree.scrollable_content_region.width
    line = int(node._line) - int(tree.scroll_offset.y)
    assert await pilot.click(tree, offset=(edge - 1, line))
    await pilot.pause(_MENU_SETTLE_SECONDS)


@pytest.mark.parametrize(
    ("conversation_menus", "workspace_menus", "expected"),
    [
        ([], [], False),
        ([SimpleNamespace(_pruning=False)], [], True),
        ([], [SimpleNamespace(_pruning=False)], True),
        (
            [SimpleNamespace(_pruning=True)],
            [SimpleNamespace(_pruning=True)],
            False,
        ),
    ],
)
def test_row_action_menu_open_tracks_only_live_unpruned_menus(
    monkeypatch,
    conversation_menus: list[SimpleNamespace],
    workspace_menus: list[SimpleNamespace],
    expected: bool,
) -> None:
    """The Escape gate ignores empty and already-pruning registries."""
    monkeypatch.setattr(
        conversation_action_menu_module,
        "conversation_action_menus_on_screen",
        lambda _screen: conversation_menus,
    )
    monkeypatch.setattr(
        workspace_action_menu_module,
        "workspace_action_menus_on_screen",
        lambda _screen: workspace_menus,
    )

    screen = ChatScreen.__new__(ChatScreen)
    assert screen._console_row_action_menu_open() is expected


@pytest.mark.asyncio
async def test_tree_rows_paint_distinct_right_edge_affordances() -> None:
    """Workspace and chat rows carry distinct openers that end at the edge."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        host = pilot.app
        console, _rail, tree = await _console_with_probe_tree(host, pilot)

        await _click_rail_toggle(pilot, "workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert tree.region, "workspace section stayed collapsed"

        workspace_key = tree.workspace_nodes["ws-alpha"].data.key
        conversation_key = tree.conversation_nodes["conv-a0"].data.key
        assert workspace_key in tree._menu_zones, "workspace row lost its @"
        assert conversation_key in tree._menu_zones, "chat row lost its icon"

        edge = tree.scrollable_content_region.width
        workspace_zone = tree._menu_zones[workspace_key]
        conversation_zone = tree._menu_zones[conversation_key]
        # The chat opener is a state icon in a fixed four-cell slot (PR #2725).
        assert workspace_zone == (edge - 2, edge)
        assert conversation_zone == (edge - 4, edge)
        workspace = tree.workspace_nodes["ws-alpha"]
        conversation = tree.conversation_nodes["conv-a0"]
        assert tree.render_line(int(workspace._line)).text[edge - 1] == "@"
        chat_line = tree.render_line(int(conversation._line))
        assert "💬" in chat_line.crop(edge - 4, edge).text

        start, end = conversation_zone
        # The affordance press is recognized inside the zone and not outside.
        tree._pressed_x = start
        assert tree._pressed_menu_affordance(tree.conversation_nodes["conv-a0"].data)
        tree._pressed_x = end
        assert not tree._pressed_menu_affordance(
            tree.conversation_nodes["conv-a0"].data
        )


@pytest.mark.asyncio
async def test_marker_menus_claim_escape_before_hands_free_exit(monkeypatch) -> None:
    """A row popup owns Escape before the priority hands-free binding.

    Removing the row-menu gate from ``check_action`` makes the first Escape
    exit hands-free while leaving the popup stranded. This drives both real
    marker paths and pins the approved submenu-back, root-close, then
    hands-free-exit order.
    """
    fake = FakeDictationSession()
    monkeypatch.setattr(
        dictation_module.ConsoleDictationController,
        "_create_console_dictation_session",
        lambda self: fake,
    )
    # Hands-free refuses to start without a capture backend, which a CI runner
    # does not have. The fake session above stands in for the microphone.
    monkeypatch.setattr(
        voice_module, "probe", lambda: voice_module.Availability(ok=True)
    )

    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        host = pilot.app
        console, _rail, tree = await _console_with_probe_tree(host, pilot)
        console.app_instance.workspace_registry_service = _stub_registry()
        await _click_rail_toggle(pilot, "workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        console._hands_free.action_toggle_console_hands_free()
        await _wait_for_mic_label(composer, pilot, "Dictating")

        await _click_tree_marker(pilot, tree, tree.workspace_nodes["ws-alpha"])
        workspace_menu = console.query_one(ConsoleWorkspaceActionMenu)
        next(
            button
            for button in workspace_menu.query(Button)
            if getattr(button, "workspace_action_id", "") == "page:more"
        ).press()
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert workspace_menu.page == "more"

        await pilot.press("escape")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert workspace_menu.page == "root"
        assert console._console_hands_free is not None

        await pilot.press("escape")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert not console.query(ConsoleWorkspaceActionMenu)
        assert console._console_hands_free is not None

        await _click_tree_marker(pilot, tree, tree.conversation_nodes["conv-a0"])
        assert console.query(ConsoleConversationActionMenu)
        console.set_focus(composer)
        await pilot.pause()

        await pilot.press("escape")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert not console.query(ConsoleConversationActionMenu)
        assert console._console_hands_free is not None

        await pilot.press("escape")
        await _wait_for_mic_label(composer, pilot, "Dictate")
        assert console._console_hands_free is None
        assert fake.stop_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("node_key", "menu_type", "handler_name"),
    [
        (
            "ws-alpha",
            ConsoleWorkspaceActionMenu,
            "on_workspace_action_chosen",
        ),
        (
            "conv-a0",
            ConsoleConversationActionMenu,
            "on_conversation_action_chosen",
        ),
    ],
)
async def test_real_marker_menu_dismisses_on_outside_click(
    monkeypatch,
    node_key: str,
    menu_type: type[ConsoleWorkspaceActionMenu] | type[ConsoleConversationActionMenu],
    handler_name: str,
) -> None:
    """The production marker path closes without acting or stealing focus."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        host = pilot.app
        console, _rail, tree = await _console_with_probe_tree(host, pilot)
        console.app_instance.workspace_registry_service = _stub_registry()
        await _click_rail_toggle(pilot, "workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        node = (
            tree.workspace_nodes[node_key]
            if node_key.startswith("ws-")
            else tree.conversation_nodes[node_key]
        )
        await _click_tree_marker(pilot, tree, node)
        assert console.query(menu_type)

        dispatched: list[object] = []
        monkeypatch.setattr(
            console,
            handler_name,
            lambda event: dispatched.append(event),
        )
        composer = console.query_one("#console-native-composer")
        assert await pilot.click(composer)
        await pilot.pause(0.3)
        assert not console.query(menu_type)
        assert dispatched == []
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_escape_focus_restore_keeps_two_row_workspace_tree_visible() -> None:
    """The restored focus cue remains visible without overpainting rows."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        host = pilot.app
        console, rail, tree = await _console_with_probe_tree(host, pilot)
        console.app_instance.workspace_registry_service = _stub_registry()
        # Two rows of content, not a height override: the rail sizes the tree
        # from its rows and overwrites any height set on it from outside.
        state = _probe_workspace_state()
        alpha = state.workspace_tree[0]
        two_rows = replace(
            state,
            workspace_tree=(replace(alpha, conversations=alpha.conversations[:1]),),
        )
        rail.sync_workspace_context(_hold_workspace_state(console, two_rows))
        await _click_rail_toggle(pilot, "workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert tree.region.height == 2

        await _click_tree_marker(pilot, tree, tree.workspace_nodes["ws-alpha"])
        assert console.query(ConsoleWorkspaceActionMenu)
        await pilot.press("escape")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        assert tree.has_focus
        assert not tree.styles.outline, (
            "the global focus outline consumes both rows of the compact tree"
        )
        focused_cursor = tree.get_component_styles("tree--cursor").background
        # task-31264: $ds-focus-bg is the polarity-aware generated focus tint
        # (block-cursor-blurred-background), no longer the #51677e literal.
        expected = Color.parse(host.theme_variables["block-cursor-blurred-background"])
        assert focused_cursor == expected
        rendered = "\n".join(
            tree.render_line(row).text for row in range(tree.region.height)
        )
        assert "@" in rendered and "💬" in rendered

        composer = console.query_one("#console-native-composer")
        console.set_focus(composer)
        await pilot.pause()
        blurred_cursor = tree.get_component_styles("tree--cursor").background
        assert focused_cursor != blurred_cursor, (
            "the focused tree cursor is indistinguishable from its blurred state"
        )


@pytest.mark.asyncio
async def test_workspace_menu_opens_with_the_six_approved_entries(
    monkeypatch,
) -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        console.app_instance.workspace_registry_service = _stub_registry()

        _request_menu(console, kind="workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        menu = console.query_one(ConsoleWorkspaceActionMenu)
        labels = [str(button.label).strip() for button in menu.query(Button)]
        assert labels == [
            "Activate",
            "New chat",
            "Show files",
            "Rename…",
            "RAG scope…",
            "More ▸",
        ]
        # The stub registry reports ws-beta inactive, so Activate is live and
        # RAG scope states its precondition instead of being silently dead.
        actions = {getattr(b, "workspace_action_id", ""): b for b in menu.query(Button)}
        assert actions["activate"].disabled is False
        assert actions["rag-scope"].disabled is True
        assert actions["rag-scope"].tooltip


@pytest.mark.asyncio
async def test_workspace_menu_pages_and_escapes_like_the_conversation_menu(
    monkeypatch,
) -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        console.app_instance.workspace_registry_service = _stub_registry()

        _request_menu(console, kind="workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        more = next(
            b
            for b in console.query_one(ConsoleWorkspaceActionMenu).query(Button)
            if getattr(b, "workspace_action_id", "") == "page:more"
        )
        more.press()
        await pilot.pause(0.5)
        menu = console.query_one(ConsoleWorkspaceActionMenu)
        assert menu.page == "more"
        assert [getattr(b, "workspace_action_id", "") for b in menu.query(Button)] == [
            "page:root",
            "archive",
        ]

        await pilot.press("escape")
        await pilot.pause(0.5)
        assert console.query_one(ConsoleWorkspaceActionMenu).page == "root"
        await pilot.press("escape")
        await pilot.pause(0.5)
        assert not console.query(ConsoleWorkspaceActionMenu)


@pytest.mark.asyncio
async def test_unsaved_native_rows_get_none_and_gate_saved_only_actions() -> None:
    """A synthetic `native:` tree identity must not reach persistence.

    Review, PR #2255: unsaved rows carry ``native:<session-id>`` as their
    tree identity; the menu must see ``conversation_id=None`` so the pure
    model disables Favourite/status/archive/rename with the "send or save"
    reason instead of handing the synthetic key to the database.
    """
    from tldw_chatbook.Widgets.Console.console_workspace_tree import (
        WorkspaceTreeNodeData,
        _menu_conversation_payload,
    )

    unsaved = WorkspaceTreeNodeData.conversation(
        "ws-alpha",
        "native:session-7",
        "Untitled",
        starred=False,
        selected=True,
        star_enabled=False,
    )
    conversation_id, title, native_sid = _menu_conversation_payload(unsaved)
    assert conversation_id is None, "native: identity leaked to the menu"
    assert title == "Untitled"

    saved = WorkspaceTreeNodeData.conversation(
        "ws-alpha",
        "conv-123",
        "Real chat",
        starred=False,
        selected=False,
        star_enabled=True,
    )
    conversation_id, title, native_sid = _menu_conversation_payload(saved)
    assert conversation_id == "conv-123"
    assert title == "Real chat"
    assert native_sid == ""

    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        _request_menu(
            console, kind="conversation", conversation_id=None, title="Untitled"
        )
        await pilot.pause(_MENU_SETTLE_SECONDS)
        menu = console.query_one(ConsoleConversationActionMenu)
        assert menu.target.conversation_id is None
        # Rename carries the unsaved reason regardless of whether the marks
        # service exists (Favourite's reason folds in availability too).
        rename = menu.query_one("#console-conversation-action-rename", Button)
        assert rename.disabled is True
        assert rename.tooltip == "Send or save this chat first."


@pytest.mark.asyncio
async def test_tree_menu_target_carries_the_row_title() -> None:
    """The row's title reaches the menu target (rename/delete copy)."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        _request_menu(
            console,
            kind="conversation",
            conversation_id="conv-a0",
            title="Alpha conversation 0",
        )
        await pilot.pause(_MENU_SETTLE_SECONDS)
        menu = console.query_one(ConsoleConversationActionMenu)
        assert menu.target.title == "Alpha conversation 0"


@pytest.mark.asyncio
async def test_new_chat_does_not_create_when_activation_cannot_land(
    monkeypatch,
) -> None:
    """A vanished workspace or a failed switch must not create a chat.

    Review, PR #2255: the activation wrapper discards the switch result, so
    the composite verifies the registry state afterwards; a new chat must
    only appear in the workspace the user actually picked.
    """
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        calls: list[str] = []

        async def _fake_create(*, workspace_id):
            assert workspace_id == "ws-beta"
            calls.append("created")

        monkeypatch.setattr(
            console._session,
            "_create_native_console_session_from_active_context",
            _fake_create,
        )
        monkeypatch.setattr(
            console._workspace,
            "activate_workspace_id",
            lambda ws_id: calls.append("activated"),
        )

        # Workspace vanished between open and choose: no create.
        console.app_instance.workspace_registry_service = SimpleNamespace(
            get_workspace=lambda ws_id: None
        )
        from tldw_chatbook.Chat.console_workspace_actions import (
            ACTION_NEW_CHAT,
            WorkspaceMenuTarget,
        )
        from tldw_chatbook.Widgets.Console.console_workspace_action_menu import (
            WorkspaceActionChosen,
        )

        console.on_workspace_action_chosen(
            WorkspaceActionChosen(
                ACTION_NEW_CHAT,
                WorkspaceMenuTarget(workspace_id="ws-beta", name="Beta"),
            )
        )
        await pilot.pause(0.8)
        assert calls == [], "created a chat for a vanished workspace"

        # Workspace exists but the switch cannot land (still inactive): no create.
        record = SimpleNamespace(workspace_id="ws-beta", name="Beta", active=False)
        console.app_instance.workspace_registry_service = SimpleNamespace(
            get_workspace=lambda ws_id: record
        )
        console.on_workspace_action_chosen(
            WorkspaceActionChosen(
                ACTION_NEW_CHAT,
                WorkspaceMenuTarget(workspace_id="ws-beta", name="Beta"),
            )
        )
        await pilot.pause(0.8)
        assert "activated" in calls
        assert "created" not in calls, "created a chat after a failed switch"

        # Already active: straight to creation.
        record.active = True
        console.on_workspace_action_chosen(
            WorkspaceActionChosen(
                ACTION_NEW_CHAT,
                WorkspaceMenuTarget(workspace_id="ws-beta", name="Beta"),
            )
        )
        await pilot.pause(0.8)
        assert calls[-1] == "created"


@pytest.mark.asyncio
async def test_tree_chat_row_opens_the_shared_conversation_menu() -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen

        _request_menu(console, kind="conversation", conversation_id="conv-a0")
        await pilot.pause(_MENU_SETTLE_SECONDS)

        menu = console.query_one(ConsoleConversationActionMenu)
        labels = [str(button.label).strip() for button in menu.query(Button)]
        assert labels[:3] == ["Favourite", "Mark as unread", "Change status ▸"]
        assert menu.target.conversation_id == "conv-a0"


@pytest.mark.asyncio
async def test_m_binding_opens_the_menu_for_the_cursor_workspace_row(
    monkeypatch,
) -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        host = pilot.app
        console, rail, tree = await _console_with_probe_tree(host, pilot)
        console.app_instance.workspace_registry_service = _stub_registry()

        # The default rail state collapses the Workspaces section, which
        # leaves the tree a 0x0 region and the keyboard anchor meaningless
        # (the section-header click a real user made first is what opens
        # it); click that toggle exactly as the rail suite's helper does.
        await _click_rail_toggle(pilot, "workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert tree.region, "workspace section stayed collapsed"

        # Walk the cursor onto a workspace row.
        tree.focus()
        for _ in range(12):
            node = tree.cursor_node
            if node is not None and node.data and node.data.kind == "workspace":
                break
            tree.action_cursor_up()
        node = tree.cursor_node
        assert node is not None and node.data.kind == "workspace"

        await pilot.press("m")
        await pilot.pause(0.5)
        assert console.query(ConsoleWorkspaceActionMenu), (
            "the m binding did not open the workspace menu"
        )


@pytest.mark.asyncio
async def test_workspace_menu_dismisses_on_outside_click_and_stranded_escape(
    monkeypatch,
) -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        console.app_instance.workspace_registry_service = _stub_registry()

        _request_menu(console, kind="workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        assert console.query(ConsoleWorkspaceActionMenu)

        await pilot.click("#console-native-composer")
        await pilot.pause(0.3)
        assert not console.query(ConsoleWorkspaceActionMenu), (
            "an outside click left the workspace menu open"
        )

        _request_menu(console, kind="workspace")
        await pilot.pause(_MENU_SETTLE_SECONDS)
        composer = console.query_one("#console-native-composer")
        console.set_focus(composer)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert not console.query(ConsoleWorkspaceActionMenu), (
            "stranded Escape left the workspace menu open"
        )
        assert pilot.app.focused is composer


@pytest.mark.asyncio
async def test_workspace_actions_route_through_the_existing_seams(
    monkeypatch,
) -> None:
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        calls: list[tuple] = []
        monkeypatch.setattr(
            console._workspace,
            "activate_workspace_id",
            lambda ws_id: calls.append(("activate", ws_id)),
        )
        monkeypatch.setattr(
            console._workspace,
            "_open_console_workspace_rename",
            lambda ws_id: calls.append(("rename", ws_id)),
        )
        monkeypatch.setattr(
            console._workspace,
            "_confirm_console_workspace_archive",
            lambda ws_id: calls.append(("archive", ws_id)),
        )

        async def _fake_scope_picker():
            calls.append(("rag-scope", None))

        monkeypatch.setattr(
            console._workspace,
            "_open_console_workspace_scope_picker",
            _fake_scope_picker,
        )

        async def _fake_files(workspace_id, *, expected_available=False):
            assert expected_available is True
            calls.append(("show-files", workspace_id))

        monkeypatch.setattr(
            console._workspace,
            "request_workspace_files",
            _fake_files,
        )

        async def _fake_create(*, workspace_id):
            assert workspace_id == "ws-beta"
            calls.append(("new-chat", None))

        monkeypatch.setattr(
            console._session,
            "_create_native_console_session_from_active_context",
            _fake_create,
        )
        # The guard verifies activation against the registry afterwards, so
        # the stub's record must actually flip to active when "activated".
        beta = SimpleNamespace(
            workspace_id="ws-beta", name="Workspace Beta", active=True
        )
        console.app_instance.workspace_registry_service = SimpleNamespace(
            get_workspace=lambda ws_id: beta if ws_id == "ws-beta" else None
        )

        from tldw_chatbook.Chat.console_workspace_actions import (
            ACTION_ACTIVATE,
            ACTION_ARCHIVE,
            ACTION_NEW_CHAT,
            ACTION_RAG_SCOPE,
            ACTION_RENAME,
            ACTION_SHOW_FILES,
            WorkspaceMenuTarget,
        )
        from tldw_chatbook.Widgets.Console.console_workspace_action_menu import (
            WorkspaceActionChosen,
        )

        target = WorkspaceMenuTarget(
            workspace_id="ws-beta",
            name="Workspace Beta",
            is_active=False,
            files_available=True,
        )
        for action in (
            ACTION_ACTIVATE,
            ACTION_NEW_CHAT,
            ACTION_SHOW_FILES,
            ACTION_RENAME,
            ACTION_RAG_SCOPE,
            ACTION_ARCHIVE,
        ):
            console.on_workspace_action_chosen(WorkspaceActionChosen(action, target))
        await pilot.pause(0.8)

        routed = {name for name, _ in calls}
        assert routed == {
            "activate",
            "new-chat",
            "show-files",
            "rename",
            "rag-scope",
            "archive",
        }
        assert ("activate", "ws-beta") in calls
        assert ("rename", "ws-beta") in calls
        assert ("archive", "ws-beta") in calls
        assert ("show-files", "ws-beta") in calls


@pytest.mark.asyncio
async def test_contextual_star_button_and_selection_line_are_retired() -> None:
    """The single Star control is gone; row menus own the actions now."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        await _console_with_probe_tree(pilot.app, pilot)

        assert not console.query("#console-workspace-tree-star")
        assert not console.query("#console-workspace-tree-selection-context")
        assert not console.query("#console-workspace-context-action-row")


@pytest.mark.asyncio
async def test_transcript_press_folds_the_workspace_menu() -> None:
    """ADR-068 parity: transcript presses fold the workspace menu too."""
    async with make_console_pilot(size=(160, 44), production_styles=True) as pilot:
        console = pilot.app.screen
        console.app_instance.workspace_registry_service = _stub_registry()

        _request_menu(console, kind="workspace")
        await pilot.pause(0.4)
        assert console.query(ConsoleWorkspaceActionMenu)

        assert await pilot.click("#console-native-transcript")
        await pilot.pause(0.3)
        assert not console.query(ConsoleWorkspaceActionMenu), (
            "a transcript press left the workspace menu mounted"
        )
