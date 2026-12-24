"""Native Console chat flow: workspace rail, conversation browser and tabs.

Split by area from ``test_console_native_chat_flow.py``, which keeps the
shared harness helpers this file imports; the tests moved unchanged.
"""

import asyncio
import inspect
import re
from unittest.mock import Mock
import pytest
from textual.widgets import Button, Input, Static
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _build_test_app
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Workspaces import ConsoleConversationBrowserInputRow
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_GLOBAL_WORKSPACE_ID,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController
from tldw_chatbook.Widgets.Console import (
    ConsoleComposerBar,
    ConsoleWorkspaceContextTray,
    ConsoleWorkspaceTree,
    WorkspaceTreeWorkspaceSelected,
)
from tldw_chatbook.Widgets.Console.console_workspace_details import (
    ConsoleWorkspaceDetailsTray,
)
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    FailingSearchConversationService,
    FakeConversationLocalMarksService,
    NoModeSyncSearchableConversationService,
    RestoredConsoleHarness,
    SearchableConversationService,
    SlowFirstSearchableConversationService,
    SyncSearchableConversationService,
    _InputChangedEvent,
    _build_console_send_test_app,
    _click_console_workspace_conversation_for_id,
    _click_console_workspace_conversation_for_session,
    _configure_grouped_browser_workspaces,
    _configure_native_ready_console,
    _console_conversation_browser_rows,
    _console_workspace_conversation_texts,
    _expand_console_workspace_tree,
    _open_console_context_rail,
    _resume_generation_variant_meta,
    _row_is_selected,
    _select_llamacpp_console,
    _selected_workspace_conversation_texts,
    _set_console_conversation_browser_search,
    _staged_image_attachment,
    _static_plain_text,
    _visible_text,
    _wait_for_active_session,
    _wait_for_active_session_change,
    _wait_for_console_rename_modal,
    _wait_for_console_screen,
    _wait_for_focus,
    _wait_for_reply,
    _wait_for_selector,
    _wait_for_text,
    _wait_for_workspace_conversation_text,
    _wait_for_workspace_switcher_modal,
    _wait_for_modal,
    _wait_until,
    _widget_text,
    _workspace_conversation_row_by_id,
    wait_for_background_signal,
)

# The real-app tests read and save config through admission, which refuses the
# per-test redirect (RecoveryRequired: raw_source_selection_changed).
pytestmark = pytest.mark.bootstrap_profile


def test_console_workspace_conversation_titles_wrap_instead_of_truncating():
    """Long workspace conversation titles wrap at the rail budget."""
    from tldw_chatbook.Widgets.Console.console_workspace_context import (
        wrap_console_conversation_title,
    )

    assert wrap_console_conversation_title("Console UAT Workspace Chat", 20) == (
        "Console UAT",
        "Workspace Chat",
    )


def test_console_workspace_conversation_title_preserves_duplicate_suffix():
    """Duplicate-title disambiguators should remain visible in rail labels."""
    from tldw_chatbook.Widgets.Console.console_workspace_context import (
        wrap_console_conversation_title,
    )

    title = "Chat [deadbeef]"
    assert ConsoleWorkspaceContextTray._conversation_title(title) == title
    assert wrap_console_conversation_title(title, 20) == (title,)


def test_console_workspace_status_row_empty_value_uses_unavailable():
    """Status labels ending in a colon should not repeat the label as the value."""
    assert ConsoleWorkspaceDetailsTray._split_status_row(
        "Authority: ", "Authority"
    ) == (
        "Authority",
        "unavailable",
    )


def test_console_flat_conversation_search_worker_uses_dedicated_group():
    # TASK-15454 moved the `run_worker` call out of the `Input.Changed`
    # handler and into the debounced callback the handler now arms -- the
    # DB work in front of the timer was running once per keystroke. The
    # contract this test pins (the search runs in its own exclusive worker
    # group, so a newer search cancels an in-flight one) is unchanged; only
    # the function that expresses it moved.
    source = inspect.getsource(
        ConsoleWorkspaceController._start_console_conversation_browser_search
    )

    assert 'group="console-flat-conversation-search"' in source
    assert "exclusive=True" in source

    transition = inspect.getsource(ConsoleWorkspaceController.transition_browser_search)
    assert "_start_console_conversation_browser_search" in transition
    assert "_schedule_console_browser_timer(" in transition


@pytest.mark.asyncio
async def test_console_workspace_conversation_search_clear_button_stops_pending_timer():
    app = _build_test_app()
    console = ChatScreen(app)
    timer = Mock()
    sync_calls: list[None] = []
    focus_calls: list[None] = []
    console._sync_console_workspace_context = lambda: sync_calls.append(None)
    console._focus_console_workspace_conversation_search = lambda: focus_calls.append(
        None
    )
    console.call_after_refresh = lambda callback: callback()
    console._console_conversation_browser_query = "alpha"
    console._console_conversation_browser_search_token = 6
    console._console_conversation_browser_search_timer = timer
    console._console_conversation_browser_rows = (
        ConsoleConversationBrowserInputRow(
            row_key="conv-alpha",
            conversation_id="conv-alpha",
            native_session_id=None,
            title="Alpha",
            scope_type="workspace",
            workspace_id=DEFAULT_WORKSPACE_ID,
            workspace_label="Chats",
            status="saved",
            selected=False,
            source_kind="persisted",
        ),
    )
    console._console_conversation_browser_total = 3
    console._console_conversation_browser_error = "old"
    event = Button.Pressed(Button(id="console-workspace-conversation-search-clear"))

    await console.on_button_pressed(event)

    timer.stop.assert_called_once_with()
    assert console._console_conversation_browser_search_timer is None
    assert console._console_conversation_browser_search_token == 7
    assert console._console_conversation_browser_query == ""
    assert console._console_conversation_browser_rows == ()
    assert console._console_conversation_browser_total is None
    assert console._console_conversation_browser_error == ""
    assert sync_calls == [None]
    assert focus_calls == [None]


def test_console_workspace_conversation_search_selection_refresh_invalidates_token():
    source = inspect.getsource(
        ConsoleWorkspaceController._refresh_console_conversation_browser_after_selection
    )
    active_query_branch = source.split("if not query.strip():", 1)[1]
    before_refresh = active_query_branch.split(
        "await self._refresh_console_conversation_browser_search",
        1,
    )[0]

    assert "_console_conversation_browser_search_token += 1" in before_refresh


@pytest.mark.asyncio
async def test_console_send_refreshes_workspace_conversation_rail_after_persistence():
    app = _build_console_send_test_app()
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("accepted",)
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        row_texts = _console_workspace_conversation_texts(console)
        assert any("Chat 1" in text for text in row_texts)
        assert len(console.query("#console-workspace-empty-conversations")) == 0
        # TASK-21590: the hand-rolled WorkspaceLinkingPersistence double that
        # used to be installed here predates durable turn acceptance and has no
        # `commit_durable_turn`, so production refused the send outright. The
        # real `ChatPersistenceService` the store already built links workspace
        # membership through this same registry, so the double is both stale and
        # redundant -- assert against production's own linking instead.
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello")

        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)
        await _wait_for_selector(console, pilot, "#console-workspace-conversation-0")

        row = console.query_one("#console-workspace-conversation-0")
        row_text = _widget_text(row)
        assert _row_is_selected(row)
        # Once the first message is accepted, the default "Chat 1" title is
        # replaced by an auto-title derived from the message (see
        # _maybe_auto_title_session in console_chat_controller.py).
        assert "hello" in row_text
        assert "Chat 1" not in row_text
        # TASK-32827 (ADR-171, d6e2a46384): a resting row is one line; the
        # routine status/age subtitle left the row, so check the status on the
        # exact row that supplied the label.
        assert "\n" not in row_text
        state_row = next(
            item
            for item in _console_conversation_browser_rows(console)
            if item.row_key == row.row_key
        )
        assert state_row.status == "active session"
        assert "workspace-thread" not in row_text
        assert not re.search(r"\[[0-9a-f]{8}\]", row_text)
        # The row metadata also carries a relative age label appended after
        # persistence (e.g. "now", "2m", "1h"...). The rendered metadata line
        # cell-truncates at the rail budget, so assert the age at the
        # normalized browser-state seam that feeds the row label instead.
        assert any(
            "now" in str(getattr(state_row, "updated_label", ""))
            for state_row in _console_conversation_browser_rows(console)
        )
        assert len(console.query("#console-workspace-empty-conversations")) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_console_send_after_workspace_switch_persists_to_selected_workspace(
    request,
):
    app = _build_console_send_test_app()
    _configure_native_ready_console(app, model="test-model")
    app.console_provider_gateway_factory = lambda: CapturingGateway(
        chunks=("accepted",)
    )
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_selector(console, pilot, "#console-change-workspace")
        store = console._ensure_console_chat_store()
        # TASK-21590: the hand-rolled WorkspaceLinkingPersistence double that
        # used to be installed here predates durable turn acceptance and has no
        # `commit_durable_turn`, so production refused the send outright. The
        # real `ChatPersistenceService` the store already built links workspace
        # membership through this same registry, so the double is both stale and
        # redundant -- assert against production's own linking instead.
        await _select_llamacpp_console(console)
        first_session = store.ensure_session()
        store.replace_session_settings(
            first_session.id,
            ConsoleSessionSettings(provider="llama_cpp", model="test-model"),
        )
        assert first_session.workspace_id == "ws-a"

        console.query_one("#console-change-workspace", Button).press()
        modal_screen = await _wait_for_workspace_switcher_modal(host, pilot)
        switch_button = next(
            button
            for button in modal_screen.query(Button)
            if str(button.label) == "Workspace B"
        )
        switch_button.press()
        await _wait_for_console_screen(host, console, pilot)
        assert service.get_active_workspace().workspace_id == "ws-b"

        active_session = store.switch_session(store.active_session_id)
        assert active_session.workspace_id == "ws-b"
        assert active_session.title == "Workspace B Chat"
        assert active_session.settings.provider == "llama_cpp"
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hello from b")
        console.query_one("#console-send-message", Button).press()
        await _wait_for_reply(console, pilot)

        workspace_a_conversations = service.list_workspace_conversations("ws-a")
        workspace_b_conversations = service.list_workspace_conversations("ws-b")
        assert workspace_a_conversations == ()
        assert [row.title for row in workspace_b_conversations] == [
            active_session.title
        ]


@pytest.mark.asyncio
async def test_tree_workspace_selection_switches_session_and_visible_transcript():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Workspace A Chat", workspace_id="ws-a")
        store.append_message(
            first.id,
            role=ConsoleMessageRole.USER,
            content="Workspace A transcript",
        )
        second = store.create_session(title="Workspace B Chat", workspace_id="ws-b")
        store.append_message(
            second.id,
            role=ConsoleMessageRole.USER,
            content="Workspace B transcript",
        )
        store.switch_session(first.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_text(console, pilot, "Workspace A transcript")

        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        tree.post_message(WorkspaceTreeWorkspaceSelected("ws-b"))
        await _wait_for_active_session(store, pilot, second.id)
        await _wait_for_text(console, pilot, "Workspace B transcript")

        assert service.get_active_workspace().workspace_id == "ws-b"
        assert store.workspace_context.active_workspace_id == "ws-b"
        assert store.active_session_id == second.id
        # Since 95ca4bf47b the previous session's viewport stays mounted and
        # hidden (it may keep this id); the surface holds the live one.
        transcript = console.query_one("#console-transcript-surface").transcript
        assert "Workspace B transcript" in _visible_text(transcript)
        assert "Workspace A transcript" not in _visible_text(transcript)


@pytest.mark.asyncio
async def test_console_workspace_switch_refreshes_visible_session_tabs():
    app = _build_test_app()
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_selector(console, pilot, "#console-change-workspace")
        store = console._ensure_console_chat_store()
        first_session = store.ensure_session()
        assert first_session.workspace_id == "ws-a"

        console.query_one("#console-change-workspace", Button).press()
        modal_screen = await _wait_for_workspace_switcher_modal(host, pilot)
        switch_button = next(
            button
            for button in modal_screen.query(Button)
            if str(button.label) == "Workspace B"
        )
        switch_button.press()
        await _wait_for_console_screen(host, console, pilot)

        active_session = store.switch_session(store.active_session_id)
        assert active_session.workspace_id == "ws-b"
        await _wait_for_selector(
            console, pilot, f"#console-session-tab-{active_session.id}"
        )
        assert "Workspace B Chat" in _visible_text(console)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_workspace_switch_refresh_is_not_dropped_during_inflight_sync():
    app = _build_test_app()
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_selector(console, pilot, "#console-change-workspace")
        store = console._ensure_console_chat_store()
        first_session = store.ensure_session()
        assert first_session.workspace_id == "ws-a"

        first_sync_blocked = asyncio.Event()
        release_first_sync = asyncio.Event()
        original_sync_tabs = console._sync_console_native_session_tabs
        blocked_once = False

        first_sync_task = None

        async def blocking_sync_tabs():
            nonlocal blocked_once
            await original_sync_tabs()
            # TASK-33620.15.1: only the test's own sync is held. A sync the
            # screen started itself (its timer, a coalesced replay) passes.
            if blocked_once or asyncio.current_task() is not first_sync_task:
                return
            blocked_once = True
            first_sync_blocked.set()
            await release_first_sync.wait()

        console._sync_console_native_session_tabs = blocking_sync_tabs
        # A sync that finds one in flight, or a whole-sync replay pending after
        # busy config locks (TASK-34415), returns before the tabs by design;
        # start the test's own sync again once the screen's has finished.
        for _attempt in range(20):
            first_sync_task = asyncio.create_task(console._sync_native_console_chat_ui())
            for _ in range(250):
                if first_sync_blocked.is_set() or first_sync_task.done():
                    break
                await pilot.pause(0.02)
            if first_sync_blocked.is_set():
                break
            await pilot.pause(0.25)
        await wait_for_background_signal(
            first_sync_blocked,
            first_sync_task,
            what="the first native-console UI sync",
        )

        console.query_one("#console-change-workspace", Button).press()
        modal_screen = await _wait_for_workspace_switcher_modal(host, pilot)
        switch_button = next(
            button
            for button in modal_screen.query(Button)
            if str(button.label) == "Workspace B"
        )
        switch_button.press()
        await _wait_for_console_screen(host, console, pilot)

        active_session = store.switch_session(store.active_session_id)
        assert active_session.workspace_id == "ws-b"
        release_first_sync.set()
        await first_sync_task

        await _wait_for_selector(
            console, pilot, f"#console-session-tab-{active_session.id}"
        )
        assert "Workspace B Chat" in _visible_text(console)


@pytest.mark.asyncio
async def test_console_mount_uses_active_workspace_title_for_initial_session():
    app = _build_test_app()
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_text(console, pilot, "Workspace A Chat")
        assert "Workspace A" in _visible_text(console)


@pytest.mark.asyncio
async def test_console_tab_switch_aligns_active_workspace_context():
    app = _build_test_app()
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Workspace A Chat", workspace_id="ws-a")
        second = store.create_session(title="Workspace B Chat", workspace_id="ws-b")
        service.set_active_workspace("ws-b")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{first.id}")
        assert store.active_session_id == second.id
        assert service.get_active_workspace().workspace_id == "ws-b"

        console.query_one(f"#console-session-tab-{first.id}", Button).press()

        await _wait_for_active_session(store, pilot, first.id)
        assert store.active_session_id == first.id
        assert service.get_active_workspace().workspace_id == "ws-a"
        await _wait_for_text(console, pilot, "Workspace A")


@pytest.mark.asyncio
async def test_console_workspace_authority_rows_are_structured_for_scanning():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(180, 54)) as pilot:
        console = host.screen_stack[-1]
        await _open_console_context_rail(console, pilot)

        assert (
            _static_plain_text(
                console.query_one("#console-workspace-authority-label", Static)
            )
            == "Storage"
        )
        assert "local" in _static_plain_text(
            console.query_one("#console-workspace-authority-value", Static)
        )
        assert (
            _static_plain_text(
                console.query_one("#console-workspace-runtime-label", Static)
            )
            == "Local files"
        )
        assert "Private scratch" in _static_plain_text(
            console.query_one("#console-workspace-runtime-value", Static)
        )
        # TASK-715: factory-default sync/server/ACP rows collapse into one line.
        assert (
            "not configured"
            in _static_plain_text(
                console.query_one(
                    "#console-workspace-server-features-collapsed", Static
                )
            ).lower()
        )


@pytest.mark.asyncio
async def test_console_native_tab_strip_creates_and_switches_sessions():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        # The click's handler creates and activates the tab after it returns.
        await _wait_until(
            pilot,
            lambda: store.active_session_id != first.id,
            lambda: "the new-chat click never activated a new session",
        )
        second = store.active_session_id
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")
        assert "Chat 2" in _visible_text(console)

        await pilot.click(f"#console-session-tab-{first.id}")
        await _wait_for_active_session(store, pilot, first.id)
        await _wait_for_text(console, pilot, "Chat 1")

        assert store.active_session_id == first.id
        assert "Chat 1" in _visible_text(console)


@pytest.mark.asyncio
async def test_console_native_tab_switch_restores_transcript_messages():
    """Verify native tab switching restores the prior session transcript."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        store.append_message(
            first.id,
            role=ConsoleMessageRole.USER,
            content="first tab user prompt",
        )
        store.append_message(
            first.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="first tab assistant reply",
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_text(console, pilot, "first tab assistant reply")

        previous = store.active_session_id
        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, previous)
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")
        await _wait_for_text(
            console, pilot, "Ready · not tested — type a message to begin."
        )
        assert "first tab assistant reply" not in _visible_text(console)

        await pilot.click(f"#console-session-tab-{first.id}")

        await _wait_for_active_session(store, pilot, first.id)
        await _wait_for_text(console, pilot, "first tab user prompt")
        await _wait_for_text(console, pilot, "first tab assistant reply")


@pytest.mark.asyncio
async def test_console_workspace_conversation_switch_restores_transcript_messages():
    """Verify workspace conversation switching restores the prior transcript."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        store.append_message(
            first.id,
            role=ConsoleMessageRole.USER,
            content="workspace row user prompt",
        )
        store.append_message(
            first.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="workspace row assistant reply",
        )
        await console._sync_native_console_chat_ui()
        await _wait_for_text(console, pilot, "workspace row assistant reply")

        await _wait_for_selector(console, pilot, "#console-new-chat-tab")
        previous = store.active_session_id
        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, previous)
        assert second != first.id
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 2",
            selected=True,
        )
        # Ready console: the fresh empty tab shows the ready line, not the
        # blocking setup modal (which only appears when setup is incomplete).
        await _wait_for_text(
            console, pilot, "Ready · not tested — type a message to begin."
        )
        assert "workspace row assistant reply" not in _visible_text(console)

        await _click_console_workspace_conversation_for_session(
            console,
            pilot,
            store,
            first.id,
        )

        await _wait_for_active_session(store, pilot, first.id)
        await _wait_for_text(console, pilot, "workspace row user prompt")
        await _wait_for_text(console, pilot, "workspace row assistant reply")


@pytest.mark.asyncio
async def test_console_browser_selecting_non_default_workspace_native_session_switches_active_workspace():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    service.set_active_workspace("ws-a")
    app.app_config["console"]["conversation_browser"]["collapsed_groups"][
        "workspace:ws-b"
    ] = False
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Workspace A Chat", workspace_id="ws-a")
        second = store.create_session(title="Workspace B Chat", workspace_id="ws-b")
        store.append_message(
            second.id,
            role=ConsoleMessageRole.USER,
            content="Workspace B prompt",
        )
        store.switch_session(first.id)
        await console._sync_native_console_chat_ui()

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            f"native:{second.id}",
        )
        await _wait_for_active_session(store, pilot, second.id)
        await _wait_for_text(console, pilot, "Workspace B prompt")

        active = service.get_active_workspace()
        assert active is not None
        assert active.workspace_id == "ws-b"
        assert store.workspace_context.active_workspace_id == "ws-b"


@pytest.mark.asyncio
async def test_console_browser_selecting_non_default_workspace_persisted_row_switches_active_workspace_before_resume():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    service.set_active_workspace("ws-a")
    app.app_config["console"]["conversation_browser"]["collapsed_groups"][
        "workspace:ws-b"
    ] = False
    service.link_membership(
        "ws-b",
        item_type="conversation",
        item_id="persisted-ws-b",
        role="workspace-thread",
        title="Workspace B saved",
    )
    app.chat_conversation_scope_service = SearchableConversationService(
        {
            "persisted-ws-b": {
                "conversation": {
                    "id": "persisted-ws-b",
                    "title": "Workspace B saved",
                    "workspace_id": "ws-b",
                },
                "root_threads": [
                    {
                        "id": "message-ws-b",
                        "role": "user",
                        "content": "Workspace B prompt",
                    }
                ],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "persisted-ws-b",
        )
        await _wait_for_text(console, pilot, "Workspace B prompt")
        session = next(
            session
            for session in store.sessions()
            if session.persisted_conversation_id == "persisted-ws-b"
        )

        active = service.get_active_workspace()
        assert active is not None
        assert active.workspace_id == "ws-b"
        assert store.workspace_context.active_workspace_id == "ws-b"
        assert session.workspace_id == "ws-b"
        assert not any(
            candidate.workspace_id == "ws-b"
            and candidate.persisted_conversation_id is None
            for candidate in store.sessions()
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        search = console.query_one("#console-workspace-conversation-search", Input)
        assert console.app.focused is composer
        assert console.app.focused is not search


@pytest.mark.asyncio
async def test_console_browser_selecting_default_native_session_uses_private_scratch():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Workspace A Chat", workspace_id="ws-a")
        second = store.create_session(
            title="Default Chat",
            workspace_id=DEFAULT_WORKSPACE_ID,
        )
        store.append_message(
            second.id,
            role=ConsoleMessageRole.USER,
            content="Default prompt",
        )
        store.switch_session(first.id)
        await console._sync_native_console_chat_ui()

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            f"native:{second.id}",
        )
        await _wait_for_active_session(store, pilot, second.id)
        await _wait_for_text(console, pilot, "Default prompt")

        active = service.get_active_workspace()
        assert active is not None
        assert active.workspace_id == DEFAULT_WORKSPACE_ID
        assert store.workspace_context.active_workspace_id == DEFAULT_WORKSPACE_ID
        assert (
            _static_plain_text(
                console.query_one("#console-workspace-runtime-label", Static)
            )
            == "Local files"
        )
        assert "Private scratch" in _static_plain_text(
            console.query_one("#console-workspace-runtime-value", Static)
        )


@pytest.mark.asyncio
async def test_console_browser_selecting_default_persisted_row_uses_private_scratch():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    service.set_active_workspace("ws-a")
    service.link_membership(
        DEFAULT_WORKSPACE_ID,
        item_type="conversation",
        item_id="persisted-default",
        role="workspace-thread",
        title="Default saved",
    )
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "persisted-default": {
                "conversation": {
                    "id": "persisted-default",
                    "title": "Default saved",
                    "scope_type": "workspace",
                    "workspace_id": DEFAULT_WORKSPACE_ID,
                },
                "root_threads": [
                    {
                        "id": "message-default",
                        "role": "user",
                        "content": "Default persisted prompt",
                    }
                ],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "persisted-default",
        )
        await _wait_for_text(console, pilot, "Default persisted prompt")
        session = next(
            session
            for session in store.sessions()
            if session.persisted_conversation_id == "persisted-default"
        )

        active = service.get_active_workspace()
        assert active is not None
        assert active.workspace_id == DEFAULT_WORKSPACE_ID
        assert store.workspace_context.active_workspace_id == DEFAULT_WORKSPACE_ID
        assert session.workspace_id == DEFAULT_WORKSPACE_ID
        assert (
            _static_plain_text(
                console.query_one("#console-workspace-runtime-label", Static)
            )
            == "Local files"
        )
        assert "Private scratch" in _static_plain_text(
            console.query_one("#console-workspace-runtime-value", Static)
        )


@pytest.mark.asyncio
async def test_console_browser_selecting_global_persisted_row_switches_context_to_global():
    """task-15120 (owner ruling): the workspace context FOLLOWS the conversation.

    A user keeps conversations open across multiple workspaces at once, and
    selecting one switches the context to that conversation's workspace -- for
    a global-scoped conversation, the global scope, on BOTH layers. The
    registry's stable representation of "no explicit workspace" is the
    built-in Default workspace (`ensure_default_workspace` floors every
    context read to it -- capability-less by design), so a global
    conversation lands the registry on Default while the store's context
    reads "global". What can no longer happen is what task-15120 measured:
    the PREVIOUS workspace (ws-a) staying active, its capabilities bleeding
    into a global conversation.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    service.set_active_workspace("ws-a")
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "global-persisted": {
                "conversation": {
                    "id": "global-persisted",
                    "title": "Global saved",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [
                    {
                        "id": "message-global",
                        "role": "user",
                        "content": "Global persisted prompt",
                    }
                ],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()
        before = service.get_active_workspace()
        assert before is not None
        assert before.workspace_id == "ws-a"

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "global-persisted",
        )
        await _wait_for_text(console, pilot, "Global persisted prompt")
        session = next(
            session
            for session in store.sessions()
            if session.persisted_conversation_id == "global-persisted"
        )

        after = service.get_active_workspace()
        assert after is not None and after.workspace_id == DEFAULT_WORKSPACE_ID, (
            "opening a global conversation must land the registry on the "
            "capability-less Default workspace, not stay on "
            f"{getattr(after, 'workspace_id', None)!r}"
        )
        assert (
            store.workspace_context.active_workspace_id == CONSOLE_GLOBAL_WORKSPACE_ID
        )
        assert session.workspace_id == CONSOLE_GLOBAL_WORKSPACE_ID


@pytest.mark.asyncio
async def test_flat_conversations_default_loads_global_and_default_history():
    app = _build_test_app()
    app.conversation_local_marks_service = None
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "global-default": {
                "conversation": {
                    "id": "global-default",
                    "title": "Global persisted default",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [],
            },
            "workspace-default": {
                "conversation": {
                    "id": "workspace-default",
                    "title": "Default workspace persisted",
                    "scope_type": "workspace",
                    "workspace_id": DEFAULT_WORKSPACE_ID,
                },
                "root_threads": [],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_workspace_conversation_text(
            console, pilot, "Global persisted default"
        )
        await _wait_for_workspace_conversation_text(
            console, pilot, "Default workspace persisted"
        )

        calls = app.chat_conversation_scope_service.list_calls
        assert any(call.get("scope_type") == "global" for call in calls)
        assert any(
            call.get("scope_type") == "workspace"
            and call.get("workspace_id") == DEFAULT_WORKSPACE_ID
            for call in calls
        )


@pytest.mark.asyncio
async def test_flat_conversations_prefers_sync_local_service():
    app = _build_test_app()
    app.conversation_local_marks_service = None
    app.chat_conversation_scope_service = SearchableConversationService(
        {
            "async-fallback": {
                "conversation": {
                    "id": "async-fallback",
                    "title": "Async fallback",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [],
            }
        }
    )
    app.local_chat_conversation_service = SyncSearchableConversationService(
        {
            "local-global": {
                "conversation": {
                    "id": "local-global",
                    "title": "Local global default",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [],
            },
            "local-default": {
                "conversation": {
                    "id": "local-default",
                    "title": "Local workspace default",
                    "scope_type": "workspace",
                    "workspace_id": DEFAULT_WORKSPACE_ID,
                },
                "root_threads": [],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_workspace_conversation_text(
            console, pilot, "Local global default"
        )
        await _wait_for_workspace_conversation_text(
            console, pilot, "Local workspace default"
        )

        assert app.local_chat_conversation_service.list_calls
        assert app.chat_conversation_scope_service.list_calls == []


@pytest.mark.asyncio
async def test_flat_conversations_omits_mode_for_local_service():
    app = _build_test_app()
    app.conversation_local_marks_service = None
    app.chat_conversation_scope_service = None
    app.local_chat_conversation_service = NoModeSyncSearchableConversationService(
        {
            "local-no-mode-global": {
                "conversation": {
                    "id": "local-no-mode-global",
                    "title": "No mode local global",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [],
            },
            "local-no-mode-default": {
                "conversation": {
                    "id": "local-no-mode-default",
                    "title": "No mode local default",
                    "scope_type": "workspace",
                    "workspace_id": DEFAULT_WORKSPACE_ID,
                },
                "root_threads": [],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_workspace_conversation_text(
            console, pilot, "No mode local global"
        )
        await _wait_for_workspace_conversation_text(
            console, pilot, "No mode local default"
        )

        assert app.local_chat_conversation_service.list_calls
        assert all(
            "mode" not in call
            for call in app.local_chat_conversation_service.list_calls
        )


@pytest.mark.asyncio
async def test_flat_conversations_search_omits_mode_for_local_service():
    app = _build_test_app()
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    app.chat_conversation_scope_service = None
    app.local_chat_conversation_service = NoModeSyncSearchableConversationService(
        {
            "local-search-global": {
                "conversation": {
                    "id": "local-search-global",
                    "title": "Needle local global",
                    "scope_type": "global",
                    "workspace_id": None,
                },
                "root_threads": [],
            },
            "local-search-default": {
                "conversation": {
                    "id": "local-search-default",
                    "title": "Needle local default",
                    "scope_type": "workspace",
                    "workspace_id": DEFAULT_WORKSPACE_ID,
                },
                "root_threads": [],
            },
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        await _set_console_conversation_browser_search(console, pilot, "needle")
        await _wait_for_workspace_conversation_text(
            console, pilot, "Needle local global"
        )
        await _wait_for_workspace_conversation_text(
            console, pilot, "Needle local default"
        )

        assert console._console_conversation_browser_error == ""
        assert all(
            "mode" not in call
            for call in app.local_chat_conversation_service.list_calls
        )


@pytest.mark.asyncio
async def test_console_conversation_browser_long_list_keeps_readiness_rows_reachable():
    app = _build_test_app()
    app.conversation_local_marks_service = FakeConversationLocalMarksService()
    service = _configure_grouped_browser_workspaces(app)
    for index in range(30):
        service.link_membership(
            "ws-a",
            item_type="conversation",
            item_id=f"long-chat-{index}",
            role="workspace-thread",
            title=f"Long Chat {index:02d}",
        )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        # Storage/Server-handoff readiness rows now live in the collapsible
        # Details section beneath the conversation browser; expand it.
        if not console._current_console_rail_state().details_open:
            console._toggle_console_rail_section("details")
        await pilot.pause()
        conversation_list = console.query_one("#console-workspace-conversations")
        # TASK-715: default server features collapse to one line; it and the
        # Handoff section title are the lower-rail reachability anchors now.
        server_line = console.query_one("#console-workspace-server-features-collapsed")
        handoff_title = console.query_one("#console-workspace-handoff-title")

        assert conversation_list.region.height > 0
        assert server_line.region.y > conversation_list.region.y
        assert handoff_title.region.y >= server_line.region.y
        visible_text = _visible_text(console)
        assert "Storage" in visible_text
        assert "Server features" in visible_text


@pytest.mark.asyncio
async def test_console_new_chat_tab_appears_in_workspace_conversation_rail():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    service.link_membership(
        active_workspace.workspace_id,
        item_type="conversation",
        item_id="persisted-chat-1",
        role="workspace-thread",
        title="Chat 1",
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        first.persisted_conversation_id = "persisted-chat-1"
        await console._sync_native_console_chat_ui()

        await _wait_for_workspace_conversation_text(console, pilot, "Chat 1")

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")

        row_texts = await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 2",
            selected=True,
        )
        assert any("Chat 1" in text for text in row_texts)


@pytest.mark.asyncio
async def test_console_workspace_conversation_search_selection_keeps_query_active():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    app.chat_conversation_scope_service = SearchableConversationService(
        {
            "select-alpha": {
                "conversation": {
                    "id": "select-alpha",
                    "title": "Select Alpha",
                    "workspace_id": active_workspace.workspace_id,
                },
                "root_threads": [
                    {
                        "id": "select-alpha-message",
                        "conversation_id": "select-alpha",
                        "role": "user",
                        "sender": "user",
                        "content": "selected alpha prompt",
                        "children": [],
                    }
                ],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        await _set_console_conversation_browser_search(console, pilot, "alpha")
        await _wait_for_workspace_conversation_text(
            console, pilot, "Select Alpha", selected=False
        )

        await _click_console_workspace_conversation_for_id(
            console, pilot, "select-alpha"
        )

        await _wait_for_text(console, pilot, "selected alpha prompt")
        search = console.query_one("#console-workspace-conversation-search", Input)
        assert search.value == "alpha"
        assert "Select Alpha" in _static_plain_text(
            console.query_one("#console-workspace-selected-conversation", Static)
        )


@pytest.mark.asyncio
async def test_console_workspace_conversation_search_selection_invalidates_pending_worker():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.chat_conversation_scope_service = SlowFirstSearchableConversationService({})
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Slow Alpha")
        first.title = "Slow Alpha"
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")
        second_session = store.switch_session(second)
        first.workspace_id = second_session.workspace_id
        await console._sync_native_console_chat_ui()

        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        await _set_console_conversation_browser_search(console, pilot, "alpha")
        await _wait_for_workspace_conversation_text(
            console, pilot, "Slow Alpha", selected=False
        )
        await _wait_until(
            pilot,
            app.chat_conversation_scope_service.started.is_set,
            lambda: "the scope search worker never started",
        )
        stale_token = console._console_workspace_conversation_search_token

        await _click_console_workspace_conversation_for_session(
            console,
            pilot,
            store,
            first.id,
        )

        await _wait_until(
            pilot,
            lambda: console._console_workspace_conversation_search_token > stale_token,
            lambda: "selecting a row never invalidated the pending search",
        )
        app.chat_conversation_scope_service.release.set()
        await pilot.pause(0.5)
        assert "Slow Alpha" in _static_plain_text(
            console.query_one("#console-workspace-selected-conversation", Static)
        )
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Slow Alpha",
            selected=True,
        )
        assert any(
            "Slow Alpha" in text
            for text in _selected_workspace_conversation_texts(console)
        )


@pytest.mark.asyncio
async def test_console_flat_conversation_search_blank_query_clears_error_cache():
    app = _build_test_app()
    app.chat_conversation_scope_service = FailingSearchConversationService()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console,
            pilot,
            "#console-workspace-conversation-search",
        )

        await _set_console_conversation_browser_search(console, pilot, "fail")
        await _wait_for_text(
            console,
            pilot,
            "Conversation search is unavailable.",
        )

        search = console.query_one("#console-workspace-conversation-search", Input)
        search.value = ""
        console.on_console_workspace_conversation_search_changed(_InputChangedEvent(""))

        assert console._console_workspace_conversation_search_rows == ()
        assert console._console_workspace_conversation_search_total is None
        assert console._console_workspace_conversation_search_error == ""
        await pilot.pause(0.3)


@pytest.mark.asyncio
async def test_console_workspace_conversation_search_uses_current_workspace_context():
    app = _build_test_app()
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-search-a", name="Search A")
    service.create_workspace(workspace_id="ws-search-b", name="Search B")
    service.set_active_workspace("ws-search-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        store = console._ensure_console_chat_store()
        assert store.workspace_context.active_workspace_id == "ws-search-a"

        service.set_active_workspace("ws-search-b")

        assert (
            console._workspace._active_console_workspace_id_for_conversation_search()
            == "ws-search-b"
        )


@pytest.mark.asyncio
async def test_console_workspace_tree_restores_and_persists_disclosure_preferences():
    app = _build_test_app()
    app.workspace_registry_service.create_workspace(
        workspace_id="ws-disclosure", name="Disclosure"
    )
    console_config = app.app_config.setdefault("console", {})
    browser_config = console_config.setdefault("conversation_browser", {})
    browser_config["expanded_workspace_ids"] = []
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workspace-tree")
        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        for _ in range(40):
            if "ws-disclosure" in tree.workspace_nodes:
                break
            await pilot.pause(0.05)

        node = tree.workspace_nodes["ws-disclosure"]
        assert node.is_collapsed

        node.expand()
        await pilot.pause()

        assert browser_config["expanded_workspace_ids"] == ["ws-disclosure"]


@pytest.mark.asyncio
async def test_console_new_chat_tab_promotes_active_native_session_in_workspace_rail():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    for index in range(5):
        service.link_membership(
            active_workspace.workspace_id,
            item_type="conversation",
            item_id=f"persisted-chat-{index}",
            role="workspace-thread",
            title=f"Older chat {index + 1}",
        )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")

        row_texts = await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 2",
            selected=True,
        )
        assert "Chat 2" in row_texts[0]
        first_row = next(iter(console.query(".console-workspace-conversation-row")))
        assert _row_is_selected(first_row)


@pytest.mark.asyncio
async def test_console_workspace_new_conversation_button_is_not_under_composer():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-new-chat-tab")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()
        # The strip settles once the session's tab paints, not after one pause.
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        button = console.query_one("#console-new-chat-tab", Button)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        hit_x = button.region.x + max(0, button.region.width // 2)
        hit_y = button.region.y + max(0, button.region.height // 2)
        hit_widget, _region = console.get_widget_at(hit_x, hit_y)

        assert button.region.y + button.region.height <= composer.region.y
        assert hit_widget is button


@pytest.mark.asyncio
async def test_console_workspace_new_conversation_button_is_hit_target_in_named_workspace():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-new-chat-tab")
        await pilot.pause(0.1)

        button = console.query_one("#console-new-chat-tab", Button)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        hit_x = button.region.x + max(0, button.region.width // 2)
        hit_y = button.region.y + max(0, button.region.height // 2)
        hit_widget, _region = console.get_widget_at(hit_x, hit_y)

        assert button.region.y + button.region.height <= composer.region.y
        assert hit_widget is button


@pytest.mark.asyncio
async def test_console_workspace_rail_new_conversation_creates_default_workspace_session():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    assert active_workspace is not None
    assert active_workspace.workspace_id == DEFAULT_WORKSPACE_ID
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-new-chat-tab")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        assert host.screen_stack[-1] is console

        active_session = next(
            session for session in store.sessions() if session.id == second
        )
        assert active_session.workspace_id == DEFAULT_WORKSPACE_ID
        scratch = console._console_runtime().scratch_spaces.snapshot(second)
        assert scratch.root.is_dir()
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 2",
            selected=True,
        )
        assert any(
            "Chat 2" in text for text in _selected_workspace_conversation_texts(console)
        )
        assert (
            _static_plain_text(
                console.query_one("#console-workspace-runtime-label", Static)
            )
            == "Local files"
        )
        assert "Private scratch" in _static_plain_text(
            console.query_one("#console-workspace-runtime-value", Static)
        )
        # TASK-715: factory-default sync/server/ACP rows collapse into one line.
        assert (
            "not configured"
            in _static_plain_text(
                console.query_one(
                    "#console-workspace-server-features-collapsed", Static
                )
            ).lower()
        )
        visible_text = _visible_text(console)
        assert (
            "Workspace conversation creation lands in a later slice" not in visible_text
        )


@pytest.mark.asyncio
async def test_console_workspace_rail_new_conversation_stays_scoped_to_active_workspace():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-new-chat-tab")
        store = console._ensure_console_chat_store()
        first_session_id = store.active_session_id

        await pilot.click("#console-new-chat-tab")
        session_id = await _wait_for_active_session_change(store, pilot, first_session_id)
        assert session_id is not None
        assert session_id != first_session_id
        active_session = next(
            session for session in store.sessions() if session.id == session_id
        )
        assert active_session.workspace_id == "ws-a"
        active_title = active_session.title

        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            active_title,
            selected=True,
        )
        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        active_node = tree.conversation_nodes[f"native:{session_id}"]
        assert active_node.data is not None
        assert active_node.data.selected

        console.query_one("#console-change-workspace", Button).press()
        modal_screen = await _wait_for_workspace_switcher_modal(host, pilot)
        switch_button = next(
            button
            for button in modal_screen.query(Button)
            if str(button.label) == "Workspace B"
        )
        switch_button.press()
        await _wait_for_console_screen(host, console, pilot)
        await _wait_for_selector(console, pilot, "#console-workspace-context")

        assert service.get_active_workspace().workspace_id == "ws-b"
        active_node = tree.conversation_nodes[f"native:{session_id}"]
        assert active_title in active_node.label.plain
        assert active_node.data is not None
        assert not active_node.data.selected


@pytest.mark.asyncio
async def test_console_workspace_conversation_row_switches_native_session():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 1",
            selected=False,
        )
        await _click_console_workspace_conversation_for_session(
            console, pilot, store, first.id
        )

        assert store.active_session_id == first.id
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 1",
            selected=True,
        )
        assert any(
            "Chat 1" in text for text in _selected_workspace_conversation_texts(console)
        )


@pytest.mark.asyncio
async def test_console_workspace_conversation_row_resumes_persisted_conversation():
    """Resume a saved workspace conversation directly from the Console rail."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    service.link_membership(
        active_workspace.workspace_id,
        item_type="conversation",
        item_id="persisted-chat-1",
        role="workspace-thread",
        title="Saved research chat",
    )
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "persisted-chat-1": {
                "conversation": {
                    "id": "persisted-chat-1",
                    "title": "Saved research chat",
                    "scope_type": "workspace",
                    "workspace_id": active_workspace.workspace_id,
                },
                "root_threads": [
                    {
                        "id": "persisted-message-1",
                        "conversation_id": "persisted-chat-1",
                        "role": "user",
                        "sender": "user",
                        "content": "resume saved user prompt",
                        "children": [
                            {
                                "id": "persisted-message-2",
                                "conversation_id": "persisted-chat-1",
                                "sender": "Research Bot",
                                "content": "resume saved assistant reply",
                                "children": [],
                            }
                        ],
                    }
                ],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Saved research chat",
            selected=False,
        )

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "persisted-chat-1",
        )

        await _wait_for_text(console, pilot, "resume saved user prompt")
        await _wait_for_text(console, pilot, "resume saved assistant reply")
        store = console._ensure_console_chat_store()
        active_session = store.switch_session(store.active_session_id)
        assert active_session.persisted_conversation_id == "persisted-chat-1"
        assert active_session.title == "Saved research chat"
        assert active_session.workspace_id == active_workspace.workspace_id
        assistant_messages = [
            message
            for message in store.messages_for_session(active_session.id)
            if message.content == "resume saved assistant reply"
        ]
        assert assistant_messages[-1].role is ConsoleMessageRole.ASSISTANT
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Saved research chat",
            selected=True,
        )
        assert any(
            "Saved research chat" in text
            for text in _selected_workspace_conversation_texts(console)
        )
        selected_row = _workspace_conversation_row_by_id(console, "persisted-chat-1")
        assert selected_row is not None
        # TASK-32827: a resting row is one line; its status left the row.
        assert "\n" not in str(selected_row.label)
        state_row = next(
            item
            for item in _console_conversation_browser_rows(console)
            if item.row_key == selected_row.row_key
        )
        assert state_row.status == "active session"
        assert selected_row.has_class("console-workspace-conversation-row-selected")
        console._set_console_rail_preference(right_open=True, notify_on_failure=False)
        await pilot.pause(0.1)
        console.query_one("#console-inspector-more-toggle", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        inspector_text = _visible_text(console.query_one("#console-right-rail"))
        assert "Selected Conversation" in inspector_text
        assert "Where: Default › Saved research chat" in inspector_text
        conversation_source = console.query_one(
            "#console-inspector-conversation-source", Static
        )
        resume_state = console.query_one("#console-inspector-resume-state", Static)
        assert conversation_source.display
        assert resume_state.display
        assert (
            str(conversation_source.renderable)
            == "Conversation source: saved conversation"
        )
        assert (
            str(resume_state.renderable)
            == "Resume state: restored from persisted-chat-1"
        )
        assert app.chat_conversation_scope_service.calls == [
            {
                "conversation_id": "persisted-chat-1",
                "mode": "local",
                # Task 8: resume loads the full tree with raised caps so a long
                # or branchy conversation is not truncated.
                "depth_cap": 10_000,
                "root_limit": 10_000,
            }
        ]


@pytest.mark.asyncio
async def test_console_workspace_conversation_resume_restores_system_prompt():
    """Resuming a saved conversation restores its persisted system prompt.

    Task 0 persistence seam: the resumed session's settings must carry the
    ``system_prompt`` column from the persisted conversation row (read via
    ``get_conversation_by_id``/``get_conversation_tree``), not whatever
    system prompt (if any) the previously active session had.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    service.link_membership(
        active_workspace.workspace_id,
        item_type="conversation",
        item_id="persisted-chat-system-prompt",
        role="workspace-thread",
        title="System prompt chat",
    )
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "persisted-chat-system-prompt": {
                "conversation": {
                    "id": "persisted-chat-system-prompt",
                    "title": "System prompt chat",
                    "scope_type": "workspace",
                    "workspace_id": active_workspace.workspace_id,
                    "system_prompt": "Answer only in French.",
                },
                "root_threads": [],
                "pagination": {"total_root_threads": 0},
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "System prompt chat",
            selected=False,
        )

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "persisted-chat-system-prompt",
        )

        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "System prompt chat",
            selected=True,
        )
        store = console._ensure_console_chat_store()
        active_session = store.switch_session(store.active_session_id)
        assert (
            active_session.persisted_conversation_id == "persisted-chat-system-prompt"
        )
        assert active_session.settings is not None
        assert active_session.settings.system_prompt == "Answer only in French."


@pytest.mark.asyncio
async def test_console_workspace_conversation_resume_uses_persisted_workspace():
    """Resume into the persisted conversation workspace when it differs from active."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    target_workspace = service.create_workspace(
        workspace_id="ws-resume-target",
        name="Resume Target",
    )
    service.link_membership(
        active_workspace.workspace_id,
        item_type="conversation",
        item_id="persisted-cross-workspace-chat",
        role="workspace-thread",
        title="Saved cross workspace",
    )
    app.chat_conversation_scope_service = SyncSearchableConversationService(
        {
            "persisted-cross-workspace-chat": {
                "conversation": {
                    "id": "persisted-cross-workspace-chat",
                    "title": "Saved cross workspace",
                    "scope_type": "workspace",
                    "workspace_id": target_workspace.workspace_id,
                },
                "root_threads": [
                    {
                        "id": "persisted-cross-message-1",
                        "conversation_id": "persisted-cross-workspace-chat",
                        "role": "user",
                        "sender": "user",
                        "content": "cross workspace prompt",
                        "children": [],
                    }
                ],
            }
        }
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _expand_console_workspace_tree(
            console,
            pilot,
            target_workspace.workspace_id,
        )
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Saved cross works",
            selected=False,
        )

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            "persisted-cross-workspace-chat",
        )

        await _wait_for_text(console, pilot, "cross workspace prompt")
        store = console._ensure_console_chat_store()
        active_session = store.switch_session(store.active_session_id)
        assert active_session.workspace_id == target_workspace.workspace_id
        assert (
            store.workspace_context.active_workspace_id == target_workspace.workspace_id
        )
        assert (
            service.get_active_workspace().workspace_id == target_workspace.workspace_id
        )
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Saved cross works",
            selected=True,
        )
        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        selected_node = tree.conversation_nodes["persisted-cross-workspace-chat"]
        assert selected_node.data is not None
        assert selected_node.data.selected


@pytest.mark.asyncio
async def test_console_workspace_conversation_resume_uses_real_local_services(tmp_path):
    """Resume a workspace conversation through real local DB-backed services."""
    workspace_db = WorkspaceDB(tmp_path / "workspaces.db", client_id="test-client")
    chat_db = CharactersRAGDB(tmp_path / "chacha.db", client_id="test-client")
    workspace_service = LocalWorkspaceRegistryService(workspace_db)
    workspace = workspace_service.create_workspace(
        workspace_id="ws-real",
        name="Real Workspace",
    )
    workspace_service.set_active_workspace(workspace.workspace_id)

    chat_service = ChatConversationService(chat_db)
    conversation_id = chat_service.create_conversation(
        id="real-saved-chat-1",
        title="Real saved chat",
        scope_type="workspace",
        workspace_id=workspace.workspace_id,
        state="in-progress",
    )
    user_message_id = chat_db.add_message(
        {
            "id": "real-message-user-1",
            "conversation_id": conversation_id,
            "sender": "user",
            "role": "user",
            "content": "real service user prompt",
        }
    )
    chat_db.add_message(
        {
            "id": "real-message-assistant-1",
            "conversation_id": conversation_id,
            "parent_message_id": user_message_id,
            "sender": "assistant",
            "role": "assistant",
            "content": "real service assistant reply",
        }
    )
    workspace_service.link_membership(
        workspace.workspace_id,
        item_type="conversation",
        item_id=conversation_id,
        role="workspace-thread",
        title="Real saved chat",
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    app.workspace_registry_service = workspace_service
    app.chat_conversation_scope_service = ChatConversationScopeService(
        local_service=chat_service,
        server_service=None,
    )
    host = ConsoleHarness(app)
    saved_state = None

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _expand_console_workspace_tree(console, pilot, workspace.workspace_id)
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Real saved chat",
            selected=False,
        )

        await _click_console_workspace_conversation_for_id(
            console,
            pilot,
            conversation_id,
        )

        await _wait_for_text(console, pilot, "real service user prompt")
        await _wait_for_text(console, pilot, "real service assistant reply")
        store = console._ensure_console_chat_store()
        active_session = store.switch_session(store.active_session_id)
        assert active_session.persisted_conversation_id == conversation_id
        assert active_session.title == "Real saved chat"
        assert active_session.workspace_id == workspace.workspace_id
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Real saved chat",
            selected=True,
        )
        tree = console.query_one("#console-workspace-tree", ConsoleWorkspaceTree)
        selected_node = tree.conversation_nodes[conversation_id]
        assert selected_node.data is not None
        assert selected_node.data.selected
        left_rail_text = _visible_text(console.query_one("#console-left-rail"))
        console._set_console_rail_preference(right_open=True, notify_on_failure=False)
        await pilot.pause(0.1)
        console.query_one("#console-inspector-more-toggle", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        inspector_text = _visible_text(console.query_one("#console-right-rail"))
        assert "Provider:" not in left_rail_text
        assert "Model:" not in left_rail_text
        assert "Chat settings" in inspector_text
        assert "Provider:" in inspector_text
        assert "Where: Real Workspace › Real saved chat" in inspector_text
        conversation_source = console.query_one(
            "#console-inspector-conversation-source", Static
        )
        assert conversation_source.display
        assert (
            str(conversation_source.renderable)
            == "Conversation source: saved conversation"
        )
        saved_state = console.save_state()

    restored_host = RestoredConsoleHarness(app, saved_state)
    async with restored_host.run_test(size=(160, 48)) as pilot:
        console = restored_host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        await _wait_for_text(console, pilot, "real service user prompt")
        await _wait_for_text(console, pilot, "real service assistant reply")
        store = console._ensure_console_chat_store()
        restored_session = store.switch_session(store.active_session_id)
        assert restored_session.persisted_conversation_id == conversation_id
        assert restored_session.workspace_id == workspace.workspace_id


@pytest.mark.asyncio
async def test_console_workspace_conversation_resume_hydrates_generation_metadata(
    tmp_path,
):
    """Resuming a saved conversation rehydrates a generation card (P2a §2).

    Task 9's report flagged a real gap: ``ChatScreen
    ._resume_console_workspace_conversation`` -- the production path a
    saved-conversation click (and, after an app restart, the only way back
    into a persisted conversation) drives -- restores a generation
    message's tree node and its kept-variant bytes, but never calls the
    store's documented hydration seam (``get_generation_metadata_for_messages``
    + ``hydrate_generation_metadata``), so the resumed message's
    ``generation_metadata`` comes back empty and the transcript renders a
    plain image instead of a generation card (losing the ``< >``/keep/
    regenerate actions and the other variant).

    Persists a 2-variant generation message via a real ``ConsoleChatStore``
    bound to a real ``ChatPersistenceService``, keeps variant position 1
    (promoting it to canonical), then resumes the SAME conversation by
    driving the real production coroutine directly against a FRESH app/
    screen/store -- the same "real production coroutine, not a rebuilt
    double" pattern ``test_console_scope_row.py`` uses for this exact
    method. Asserts the resumed message is card-eligible: non-empty
    ``generation_metadata`` in kept-first order, matching the DB, with no
    manual hydrate call in this test.
    """
    db = CharactersRAGDB(tmp_path / "resume_hydrate.sqlite", "test-client")
    try:
        chat_service = ChatConversationService(db)

        setup_store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        setup_session = setup_store.create_session(title="Generation resume")
        setup_store.active_session_id = setup_session.id
        seed_message = setup_store.append_generation_message(
            setup_session.id,
            content="[image] a red dragon",
            variants=[
                (b"variant-a-bytes", "image/png", _resume_generation_variant_meta(1)),
                (b"variant-b-bytes", "image/png", _resume_generation_variant_meta(2)),
            ],
            persist=True,
        )
        setup_store.keep_generation_variant(
            setup_session.id, seed_message.id, position=1
        )
        conversation_id = setup_session.persisted_conversation_id
        assert conversation_id is not None
        persisted_message_id = seed_message.persisted_message_id
        assert persisted_message_id is not None

        app = _build_test_app()
        _configure_native_ready_console(app)
        app.chachanotes_db = db
        app.chat_conversation_scope_service = ChatConversationScopeService(
            local_service=chat_service,
            server_service=None,
        )
        host = ConsoleHarness(app)
        async with host.run_test(size=(160, 48)) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-transcript")

            resumed = await console._workspace._resume_console_workspace_conversation(
                conversation_id
            )
            await pilot.pause()
            assert resumed is True

            store = console._ensure_console_chat_store()
            active_session = store.switch_session(store.active_session_id)
            assert active_session.persisted_conversation_id == conversation_id

            reloaded = store.messages_for_session(active_session.id)
            reloaded_generation_msg = next(
                m for m in reloaded if m.persisted_message_id == persisted_message_id
            )

            # Card-eligible: non-empty generation_metadata survived resume,
            # kept variant (seed 2) first, matching the DB's post-keep order.
            assert len(reloaded_generation_msg.generation_metadata) == 2
            assert [
                variant.seed for variant in reloaded_generation_msg.generation_metadata
            ] == [2, 1]
            # Position-0/canonical bytes are still the kept variant's.
            assert reloaded_generation_msg.image_data == b"variant-b-bytes"
            assert reloaded_generation_msg.attachments[0].data == b"variant-b-bytes"
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_console_workspace_rail_keeps_active_native_session_visible_when_scope_is_global():
    app = _build_test_app()
    service = app.workspace_registry_service
    active_workspace = service.get_active_workspace()
    service.link_membership(
        active_workspace.workspace_id,
        item_type="conversation",
        item_id="persisted-chat-1",
        role="workspace-thread",
        title="Chat 1",
    )
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1", workspace_id="global")
        first.persisted_conversation_id = "persisted-chat-1"
        second = store.create_session(title="Chat 2", workspace_id="global")
        await console._sync_native_console_chat_ui()

        assert store.active_session_id == second.id
        row_texts = await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Chat 2",
            selected=True,
        )
        assert any("Chat 1" in text for text in row_texts), row_texts


@pytest.mark.asyncio
async def test_console_workspace_conversation_search_keeps_selected_global_native_session():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(
            title="Global Search Chat",
            workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID,
        )
        session.title = "Global Search Chat"
        session.workspace_id = CONSOLE_GLOBAL_WORKSPACE_ID
        await console._sync_native_console_chat_ui()

        await _wait_for_selector(
            console, pilot, "#console-workspace-conversation-search"
        )
        console.query_one("#console-workspace-conversation-search", Input).focus()
        await _set_console_conversation_browser_search(console, pilot, "global")
        await _wait_for_text(console, pilot, "1 match")
        await _wait_for_workspace_conversation_text(
            console,
            pilot,
            "Global Search Chat",
            selected=True,
        )

        assert any(
            "Global Search Chat" in text
            for text in _selected_workspace_conversation_texts(console)
        )


@pytest.mark.asyncio
async def test_console_new_chat_focuses_composer_for_immediate_typing():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.press("n")
        await _wait_until(
            pilot,
            lambda: composer.draft_text() == "n",
            lambda: f"the key never reached the composer: {console.app.focused!r}",
        )

        assert console.app.focused is composer
        assert composer.draft_text() == "n"


@pytest.mark.asyncio
async def test_console_tab_switch_focuses_composer_for_immediate_typing():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()
        await pilot.click("#console-new-chat-tab")
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")

        await pilot.click(f"#console-session-tab-{first.id}")
        await _wait_for_active_session(store, pilot, first.id)
        assert store.active_session_id == first.id

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.press("s")
        await _wait_until(
            pilot,
            lambda: composer.draft_text() == "s",
            lambda: f"the key never reached the composer: {console.app.focused!r}",
        )

        assert console.app.focused is composer
        assert composer.draft_text() == "s"


@pytest.mark.asyncio
async def test_console_native_tab_strip_isolates_composer_drafts():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("first tab draft")

        console.query_one("#console-new-chat-tab", Button).press()
        second = await _wait_for_active_session_change(store, pilot, first.id)
        assert second != first.id
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second}")

        assert composer.draft_text() == ""

        composer.load_draft("second tab draft")
        console.query_one(f"#console-session-tab-{first.id}", Button).press()
        await _wait_for_active_session(store, pilot, first.id)
        assert composer.draft_text() == "first tab draft"

        console.query_one(f"#console-session-tab-{second}", Button).press()
        await _wait_for_active_session(store, pilot, second)
        assert composer.draft_text() == "second tab draft"


@pytest.mark.asyncio
async def test_console_collapsed_layout_follows_cross_workspace_tab_state():
    app = _build_test_app()
    _configure_native_ready_console(app)
    service = app.workspace_registry_service
    service.create_workspace(workspace_id="ws-a", name="Workspace A")
    service.create_workspace(workspace_id="ws-b", name="Workspace B")
    service.set_active_workspace("ws-a")
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Workspace A Chat", workspace_id="ws-a")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("workspace A draft")

        second = store.create_session(
            title="Workspace B Chat",
            workspace_id="ws-b",
        )
        store.set_session_draft(second.id, "workspace B draft")
        store.set_pending_attachment(second.id, _staged_image_attachment())
        store.switch_session(first.id)
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{second.id}")

        console._set_console_composer_collapsed(True)
        await pilot.pause()
        await pilot.click(f"#console-session-tab-{second.id}")
        await _wait_for_active_session(store, pilot, second.id)
        expand = composer.query_one("#console-composer-expand", Button)
        await _wait_for_focus(host, pilot, expand)

        status = composer.query_one("#console-composer-collapsed-status", Static)
        await _wait_until(
            pilot,
            lambda: "Attachment retained" in str(status.renderable),
            lambda: f"collapsed status: {str(status.renderable)!r}",
        )
        assert composer.collapsed is True
        assert composer.draft_text() == "workspace B draft"
        assert "Draft retained" in str(status.renderable)
        assert "Attachment retained" in str(status.renderable)
        assert service.get_active_workspace().workspace_id == "ws-b"

        await pilot.click(f"#console-session-tab-{first.id}")
        await _wait_for_active_session(store, pilot, first.id)
        await _wait_for_focus(host, pilot, expand)
        # The collapsed status repaints after the switch lands (TASK-47790).
        await _wait_until(
            pilot,
            lambda: "Attachment retained" not in str(status.renderable),
            lambda: f"collapsed status: {str(status.renderable)!r}",
        )

        assert composer.collapsed is True
        assert composer.draft_text() == "workspace A draft"
        assert "Attachment retained" not in str(status.renderable)
        assert service.get_active_workspace().workspace_id == "ws-a"


@pytest.mark.asyncio
async def test_console_native_tab_strip_keeps_compact_close_x():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        first = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()

        close_selector = f"#console-close-session-tab-{first.id}"
        await _wait_for_selector(console, pilot, close_selector)
        close_button = console.query_one(close_selector, Button)

        assert close_button.label.plain == "✕"
        assert 2 <= close_button.region.width <= 4

        console.query_one("#console-new-chat-tab", Button).press()
        second = await _wait_for_active_session_change(store, pilot, first.id)
        await _wait_for_selector(console, pilot, f"#console-close-session-tab-{second}")
        console.query_one(f"#console-close-session-tab-{second}", Button).press()
        await _wait_for_active_session(store, pilot, first.id)
        for _ in range(40):
            if second not in {session.id for session in store.sessions()}:
                break
            await pilot.pause(0.05)

        assert store.active_session_id == first.id
        assert second not in {session.id for session in store.sessions()}


@pytest.mark.asyncio
async def test_console_native_tab_title_has_stable_visible_label_region():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.rename_session(
            session.id, "Planning session with a long descriptive name"
        )
        await console._sync_native_console_chat_ui()

        tab_selector = f"#console-session-tab-{session.id}"
        await _wait_for_selector(console, pilot, tab_selector)
        # The tab is already mounted under its first title; the rename paints
        # with the replayed sync (TASK-38696), so wait for it.
        await _wait_until(
            pilot,
            lambda: "Planning session" in str(console.query_one(tab_selector, Button).tooltip),
            lambda: f"the tab kept {console.query_one(tab_selector, Button).tooltip!r}",
        )
        tab = console.query_one(tab_selector, Button)

        assert tab.tooltip == (
            "Active Console tab: Planning session with a long descriptive name. "
            "Click again to rename. Middle-click closes the tab."
        )
        # Fleet-UX expert review F7 (task-1234): END-truncated with a
        # single-cell ellipsis, replacing TASK-375's middle-truncation
        # (live UAT: the middle mark landed mid-word and read as garbled).
        assert str(tab.label) == "Planning session w…"
        assert tab.region.width >= 18
        assert "Planning" in _visible_text(console)
        assert "…" in _visible_text(console)


def test_console_tab_label_end_truncates_with_visible_ellipsis():
    """Fleet-UX expert review F7 (task-1234): long tab titles END-truncate
    with a single-cell ellipsis, replacing TASK-375's middle-truncation --
    live UAT found the mark landing mid-word ("What is t…ate an."), judged
    a worse defect than losing TASK-375 AC#2's shared-prefix disambiguation.
    That trade-off is asserted explicitly below (not silently dropped): two
    titles sharing a long common PREFIX can render an identical tab label
    again; the full title is always one hover away in the tab tooltip."""
    from tldw_chatbook.Widgets.Console.console_session_surface import (
        CONSOLE_SESSION_TAB_DISPLAY_CHARS,
        ConsoleSessionSurface,
    )

    display = ConsoleSessionSurface._display_title

    short = display("Chat 1")
    assert short == "Chat 1"  # short titles are untouched

    a = display("Long conversation about embeddings and vector stores in local RAG")
    b = display("Terraform state migration help across every remote backend")
    for label in (a, b):
        assert "…" in label
        assert "..." not in label
        assert len(label) <= CONSOLE_SESSION_TAB_DISPLAY_CHARS
    assert a.startswith("Long conversation")
    assert b.startswith("Terraform state")
    # Titles that diverge early enough stay distinguishable.
    assert a != b

    # Documented trade-off: a long SHARED prefix now collides (TASK-375's
    # AC#2 disambiguation is no longer guaranteed for this case).
    collides_with_a = display(
        "Long conversation about Terraform state migration and remote backends"
    )
    assert collides_with_a == a == "Long conversation…"


@pytest.mark.asyncio
async def test_console_native_active_tab_title_opens_rename_modal():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        assert not list(console.query(f"#console-rename-session-tab-{session.id}"))

        await pilot.click(f"#console-session-tab-{session.id}")
        modal_screen = await _wait_for_console_rename_modal(host, pilot)

        rename_input = modal_screen.query_one("#console-rename-session-title", Input)
        assert rename_input.value == "Chat 1"
        assert getattr(console.app.focused, "id", None) == rename_input.id

        await pilot.press(*"Planning")
        modal_screen.query_one("#console-rename-session-save", Button).press()
        await _wait_for_console_screen(host, console, pilot)
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        assert store.sessions()[0].title == "Planning"
        assert "Planning" in _visible_text(console)
        assert not list(console.query(f"#console-session-rename-input-{session.id}"))


@pytest.mark.asyncio
async def test_console_native_rename_modal_buttons_are_not_clipped():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        await pilot.click(f"#console-session-tab-{session.id}")
        modal_screen = await _wait_for_console_rename_modal(host, pilot)

        action_row = modal_screen.query_one("#console-rename-session-actions")
        cancel_button = modal_screen.query_one("#console-rename-session-cancel", Button)
        save_button = modal_screen.query_one("#console-rename-session-save", Button)

        assert action_row.region.height >= 3
        assert cancel_button.region.height >= 3
        assert save_button.region.height >= 3
        assert str(cancel_button.label) == "Cancel"
        assert str(save_button.label) == "Save"


@pytest.mark.asyncio
async def test_console_native_tab_rename_escape_restores_existing_title():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        await console._sync_native_console_chat_ui()
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        await pilot.click(f"#console-session-tab-{session.id}")

        modal_screen = await _wait_for_console_rename_modal(host, pilot)
        rename_input = modal_screen.query_one("#console-rename-session-title", Input)
        assert rename_input.value == "Chat 1"
        await pilot.press(*"Discarded")
        await pilot.press("escape")
        await _wait_for_console_screen(host, console, pilot)
        await _wait_for_selector(console, pilot, f"#console-session-tab-{session.id}")

        assert store.sessions()[0].title == "Chat 1"
        assert "Chat 1" in _visible_text(console)
        assert not list(console.query(f"#console-session-rename-input-{session.id}"))


@pytest.mark.asyncio
async def test_console_close_tab_with_messages_shows_confirmation():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-transcript")
        store = console._ensure_console_chat_store()
        session = store.ensure_session(title="Chat 1")
        store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
        store.create_session(title="Chat 2")
        await console._sync_native_console_chat_ui()

        close_selector = f"#console-close-session-tab-{session.id}"
        await _wait_for_selector(console, pilot, close_selector)
        await pilot.click(close_selector)

        from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

        for _ in range(20):
            await pilot.pause()
            if any(isinstance(s, ConfirmationDialog) for s in host.screen_stack):
                break

        dialog_screens = [
            s for s in host.screen_stack if isinstance(s, ConfirmationDialog)
        ]
        assert len(dialog_screens) == 1, (
            "confirmation dialog should appear for tab with messages"
        )
        assert session.id in {s.id for s in store.sessions()}, "session not closed yet"

        await pilot.click("#confirm-button")
        for _ in range(10):
            await pilot.pause()

        assert session.id not in {s.id for s in store.sessions()}, (
            "session closed after confirm"
        )


@pytest.mark.asyncio
async def test_ctrl_k_opens_session_switcher_and_activates_native_session():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        # Create a second native session so there is something to switch to.
        store = console._console_chat_store
        first_id = store.active_session_id
        # Pressed, not clicked: the tab strip is re-laid out as tabs land, so
        # a click at the button's old offset can miss (TASK-47790).
        console.query_one("#console-new-chat-tab", Button).press()
        await _wait_for_active_session_change(store, pilot, first_id)
        first_session = store.sessions()[0]
        assert store.active_session_id != first_session.id

        await pilot.press("ctrl+k")
        switcher = await _wait_for_modal(host, pilot, "#console-switcher-query")
        assert switcher.__class__.__name__ == "ConsoleSessionSwitcherModal"
        query = switcher.query_one("#console-switcher-query")
        await _wait_until(
            pilot, lambda: host.focused is query, lambda: f"focus: {host.focused!r}"
        )
        assert host.focused is query
        # First entry is the ACTIVE session; pick the other one by typing its
        # distinguishing token. Default session titles ("Chat 1", "Chat 2")
        # share their first word, so the trailing number is what disambiguates.
        await pilot.press(*first_session.title.split()[-1].lower())
        await _wait_until(
            pilot,
            lambda: bool(switcher._entries)
            and getattr(switcher._entries[0], "native_session_id", None)
            == first_session.id,
            lambda: f"the filter never led with {first_session.title!r}",
        )
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: store.active_session_id == first_session.id,
            lambda: f"Enter never activated it: {store.active_session_id!r}",
        )
        assert store.active_session_id == first_session.id


@pytest.mark.asyncio
async def test_ctrl_k_blank_enter_activates_most_recent_other_native_session():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        store = console._console_chat_store
        for _ in range(2):
            # Pressed, not clicked: the tab strip is re-laid out as tabs land,
            # so a click at the button's old offset can miss (TASK-47790).
            previous = store.active_session_id
            console.query_one("#console-new-chat-tab", Button).press()
            await _wait_for_active_session_change(store, pilot, previous)

        expected_session_id = store.most_recent_other_session_id()
        assert expected_session_id is not None
        assert expected_session_id != store.active_session_id

        await pilot.press("ctrl+k")
        switcher = await _wait_for_modal(host, pilot, "#console-switcher-query")
        assert switcher.__class__.__name__ == "ConsoleSessionSwitcherModal"
        await _wait_until(
            pilot,
            lambda: bool(switcher._entries),
            lambda: "the switcher listed nothing",
        )
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: store.active_session_id == expected_session_id,
            lambda: f"Enter never activated it: {store.active_session_id!r}",
        )

        assert store.active_session_id == expected_session_id


@pytest.mark.asyncio
async def test_ctrl_k_is_inert_while_setup_modal_blocks():
    app = _build_test_app()  # blocked: no provider ready
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-setup-modal")
        await pilot.press("ctrl+k")
        await pilot.pause(0.2)
        assert host.screen_stack[-1] is console


@pytest.mark.asyncio
async def test_switcher_rename_choice_chains_to_rename_modal():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await pilot.press("ctrl+k")
        switcher = await _wait_for_modal(host, pilot, "#console-switcher-query")
        await _wait_until(
            pilot,
            lambda: bool(switcher._entries),
            lambda: "the switcher listed nothing",
        )
        await pilot.press("down")
        await pilot.press("f2")
        await _wait_until(
            pilot,
            lambda: host.screen_stack[-1].__class__.__name__
            == "ConsoleRenameSessionModal",
            lambda: f"top screen: {host.screen_stack[-1]!r}",
        )
        assert host.screen_stack[-1].__class__.__name__ == "ConsoleRenameSessionModal"
        await pilot.press("escape")
