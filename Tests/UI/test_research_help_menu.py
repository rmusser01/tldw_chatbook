import pytest
from textual.widgets import Button, Static

from Tests.UI.library_quit_guard_support import _settings_without_splash, _until
from Tests.UI.test_research_chat_region import build_research_app, open_chat
from Tests.app_module_patches import patch_app_global
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


async def test_research_help_opens_real_bindings_and_qualified_status_at_narrow_width(
    tmp_path, monkeypatch
):
    app, _, _ = build_research_app(tmp_path, monkeypatch)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(60, 20)) as pilot:
            screen, _ = await open_chat(app, pilot)
            help_button = screen.query_one("#research-workspace-help", Button)
            help_button.focus()
            await pilot.press("f1")
            await _until(
                pilot,
                lambda: bool(list(app.screen.query("#research-help-keyboard"))),
                "Help commands",
            )
            assert not list(app.screen.query("#research-help-telemetry"))
            app.screen.query_one("#research-help-keyboard", Button).press()
            await _until(
                pilot,
                lambda: bool(list(app.screen.query("#research-help-detail-body"))),
                "keyboard help",
            )
            shortcuts = str(
                app.screen.query_one("#research-help-detail-body", Static).render()
            )
            assert (
                "/" in shortcuts
                and "Search workspaces" in shortcuts
                and "F1" in shortcuts
            )
            await pilot.press("escape")
            await _until(pilot, lambda: app.screen is screen, "returned from help")
            await _until(pilot, lambda: not help_button.disabled, "Help ready")
            help_button.press()
            await _until(
                pilot,
                lambda: bool(list(app.screen.query("#research-help-status"))),
                "status in Help",
            )
            app.screen.query_one("#research-help-status", Button).press()
            await _until(
                pilot,
                lambda: bool(list(app.screen.query("#research-help-detail-body"))),
                "workspace status",
            )
            status = str(
                app.screen.query_one("#research-help-detail-body", Static).render()
            )
            assert (
                "Local" in status
                and "Study group" in status
                and "No active operations" in status
            )


@pytest.mark.parametrize("action", ["console", "agent-task"])
async def test_help_opens_console_in_the_selected_local_workspace(tmp_path, monkeypatch, action):
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    app.workspace_registry_service.create_workspace(workspace_id="other", name="Other")
    app.workspace_registry_service.set_active_workspace("other")
    created = []
    create_native_chat = ChatScreen._create_console_chat_in_workspace

    async def record_native_chat(screen, workspace_id):
        await create_native_chat(screen, workspace_id)
        session = screen._ensure_console_chat_store().sessions()[-1]
        created.append(session.workspace_id)

    monkeypatch.setattr(ChatScreen, "_create_console_chat_in_workspace", record_native_chat)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            screen, _ = await open_chat(app, pilot)
            assert screen.controller.selected_ref.workspace_id == "study"
            screen.query_one("#research-workspace-help", Button).press()
            selector = f"#research-help-{action}"
            await _until(pilot, lambda: bool(app.screen.query(selector)), "Console owner link")
            app.screen.query_one(selector, Button).press()
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console destination")
            await _until(
                pilot,
                lambda: app.workspace_registry_service.get_workspace("study").active,
                "Console opened the selected Workspace",
            )
            if action == "agent-task":
                await _until(pilot, lambda: bool(created), "Console created an agent task")
                assert created == ["study"]


@pytest.mark.parametrize("action", ["console", "agent-task"])
async def test_retry_opens_the_workspace_when_another_window_had_console(
    tmp_path, monkeypatch, action
):
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionBusy
    from tldw_chatbook.UI.Screens import console_unavailable_screen as stand_in
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    app.workspace_registry_service.create_workspace(workspace_id="other", name="Other")
    app.workspace_registry_service.set_active_workspace("other")
    created = []

    async def record_chat(_screen, workspace_id):
        created.append(workspace_id)

    monkeypatch.setattr(ChatScreen, "_create_console_chat_in_workspace", record_chat)
    claim = stand_in.claim_console
    monkeypatch.setattr(stand_in, "claim_console", lambda _app: ConsoleExecutionBusy())
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            screen, _ = await open_chat(app, pilot)
            screen.query_one("#research-workspace-help", Button).press()
            selector = f"#research-help-{action}"
            await _until(pilot, lambda: bool(app.screen.query(selector)), "Console owner link")
            app.screen.query_one(selector, Button).press()
            await _until(
                pilot,
                lambda: bool(app.screen.query("#console-unavailable-retry")),
                "Console refused",
            )
            assert app.screen.requested_context
            monkeypatch.setattr(stand_in, "claim_console", claim)  # The other window closed.
            app.screen.query_one("#console-unavailable-retry", Button).press()
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console destination")
            if action == "agent-task":
                await _until(pilot, lambda: bool(created), "A chat in the asked workspace")
                assert created == ["study"]
            else:
                await _until(
                    pilot,
                    lambda: app.workspace_registry_service.get_workspace("study").active,
                    "Console opened the asked Workspace",
                )


@pytest.mark.parametrize("action", ["console", "agent-task"])
async def test_a_dialog_over_console_does_not_drop_the_asked_workspace(
    tmp_path, monkeypatch, action
):
    """The request waits for the dialog to close; leaving Console drops it."""
    from textual.screen import ModalScreen

    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    app.workspace_registry_service.create_workspace(workspace_id="other", name="Other")
    app.workspace_registry_service.set_active_workspace("other")
    created = []

    async def record_chat(_screen, workspace_id):
        created.append(workspace_id)

    monkeypatch.setattr(ChatScreen, "_create_console_chat_in_workspace", record_chat)

    def study_active():
        return app.workspace_registry_service.get_workspace("study").active

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.workspace_registry_service.set_active_workspace("other")
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            await _until(pilot, lambda: console._console_attach_reconciled, "Console ready")

            # Not acted on yet when a dialog opens over Console.
            console._pending_research_console_workspace = ("study", action == "agent-task")
            await app.push_screen(ModalScreen())
            await pilot.pause()
            assert created == [] and not study_active()
            await app.pop_screen()
            await _until(
                pilot,
                lambda: created == ["study"] if action == "agent-task" else study_active(),
                "The asked workspace once the dialog closed",
            )

            # Asked for before Console attached, then the user went elsewhere.
            created.clear()
            app.workspace_registry_service.set_active_workspace("other")
            console._pending_research_console_workspace = ("study", action == "agent-task")
            app.post_message(NavigateToScreen("study"))
            await _until(pilot, lambda: app.current_tab == "study", "Another screen")
            await _until(
                pilot,
                lambda: console._pending_research_console_workspace is None,
                "The request dropped",
            )


async def test_a_dialog_during_console_attach_keeps_the_asked_workspace(
    tmp_path, monkeypatch
):
    from textual.screen import ModalScreen

    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    app.workspace_registry_service.create_workspace(workspace_id="other", name="Other")
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.workspace_registry_service.set_active_workspace("other")
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            console._pending_research_console_workspace = ("study", False)
            await app.push_screen(ModalScreen())
            await pilot.pause()
            assert console._pending_research_console_workspace == ("study", False)
            await app.pop_screen()
            await _until(
                pilot,
                lambda: app.workspace_registry_service.get_workspace("study").active,
                "The asked workspace once the dialog closed",
            )


@pytest.mark.parametrize("choice", ["switch", "create"])
async def test_a_workspace_chosen_in_the_dialog_wins_over_the_asked_one(
    tmp_path, monkeypatch, choice
):
    from textual.screen import ModalScreen

    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.workspace_create_modal import WorkspaceCreateResult

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="other", name="Other")
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen

            def chosen(_result):
                if choice == "switch":
                    console._workspace._switch_console_workspace("other")
                else:
                    console._workspace._handle_workspace_create_result(
                        WorkspaceCreateResult(workspace_id="other", name="Other")
                    )

            console._pending_research_console_workspace = ("study", False)
            dialog = ModalScreen()
            await app.push_screen(dialog, chosen)
            await pilot.pause()
            dialog.dismiss(None)
            await _until(
                pilot,
                lambda: app.screen is console
                and console._console_attach_reconciled
                and console._pending_research_console_workspace is None,
                "Console ready again",
            )
            await pilot.pause()
            assert registry.get_workspace("other").active


async def test_a_dialog_opened_as_console_arrives_keeps_the_asked_workspace(
    tmp_path, monkeypatch
):
    from textual.screen import ModalScreen

    from tldw_chatbook.UI.Research_Workspace_Modules import owner_navigation
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    app.workspace_registry_service.create_workspace(workspace_id="other", name="Other")
    dialog = ModalScreen()

    def navigate(route, context):
        return NavigateToScreen(
            route, context, on_completion=lambda _ok: app.push_screen(dialog)
        )

    monkeypatch.setattr(owner_navigation, "NavigateToScreen", navigate)
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            screen, _ = await open_chat(app, pilot)
            ref = screen.controller.selected_ref
            app.workspace_registry_service.set_active_workspace("other")
            owner_navigation.navigate_to_research_owner(screen, "console", ref)
            await _until(pilot, lambda: app.screen is dialog, "The dialog")
            await pilot.pause()
            dialog.dismiss(None)
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            await _until(
                pilot,
                lambda: app.workspace_registry_service.get_workspace("study").active,
                "The asked workspace once the dialog closed",
            )


@pytest.mark.parametrize("action", ["console", "agent-task"])
@pytest.mark.parametrize(
    "older",
    [
        "saved-chat link",
        "character link",
        "Library resume",
        "finished agent",
        "provider setup",
    ],
)
async def test_the_asked_workspace_wins_over_an_older_link(
    tmp_path, monkeypatch, older, action
):
    """The user left Console before the older link's chat had opened."""
    from tldw_chatbook.Chat.console_chat_models import ConsoleFleetCompletionTarget
    from tldw_chatbook.UI.Navigation.conversation_settings_navigation import (
        ConsoleProviderReturnIntent,
        ConversationSettingsReturnOutcome,
    )
    from tldw_chatbook.UI.Navigation.pending_handoff_store import (
        ConsoleConversationResumeIntent,
        HandoffChannel,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="other", name="Other")
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            screen, _ = await open_chat(app, pilot)
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            await _until(pilot, lambda: console._console_attach_reconciled, "Console ready")
            store = console._ensure_console_chat_store()
            console._workspace._switch_console_workspace("other")
            old_chat = store.active_session_id
            console._workspace._switch_console_workspace("study")
            assert store.active_session_id != old_chat
            opened = []

            async def open_old_chat(*_args, **_kwargs):
                opened.append(older)
                console._workspace._switch_console_workspace("other")
                return True

            workspace = type(console._workspace)
            app.post_message(NavigateToScreen("research_workspace"))
            await _until(pilot, lambda: app.screen is not console, "Research again")
            await _until(
                pilot,
                lambda: bool(app.screen.query("#research-workspace-help"))
                and not app.screen.query_one("#research-workspace-help").disabled,
                "Research ready",
            )
            screen = app.screen
            if older == "saved-chat link":
                console._pending_resume_local_conversation_id = f"native:{old_chat}"
            elif older == "character link":
                monkeypatch.setattr(
                    workspace, "open_character_navigation_target", open_old_chat
                )
                console._pending_character_conversation_target = _character_chat("old")
            elif older == "Library resume":
                monkeypatch.setattr(
                    workspace, "_resume_console_workspace_conversation", open_old_chat
                )
                chacha = app.chachanotes_db
                app.pending_handoffs.stage(
                    HandoffChannel.CONSOLE_CONVERSATION_RESUME,
                    ConsoleConversationResumeIntent(
                        chacha.add_conversation({"title": "Old", "character_id": None})
                    ),
                )
            elif older == "finished agent":
                app.pending_handoffs.stage(
                    HandoffChannel.CONSOLE_FLEET_COMPLETION,
                    ConsoleFleetCompletionTarget(old_chat, session_id=old_chat),
                )
            else:  # Back from Settings, which Console had opened for that chat.
                intent = ConsoleProviderReturnIntent(old_chat)
                revision = app.pending_handoffs.stage(
                    HandoffChannel.CONVERSATION_SETTINGS_RETURN, intent
                )
                console._pending_console_provider_return = intent.return_target(
                    revision, ConversationSettingsReturnOutcome.WITHOUT_SAVING
                )
            before = {session.id for session in store.sessions()}
            screen.query_one("#research-workspace-help", Button).press()
            selector = f"#research-help-{action}"
            await _until(pilot, lambda: bool(app.screen.query(selector)), "Console owner link")
            app.screen.query_one(selector, Button).press()
            await _until(pilot, lambda: app.screen is console, "Console destination")
            await _until(
                pilot, lambda: console._console_attach_reconciled, "Console ready again"
            )
            await pilot.pause(1)  # Past the time at which older links open.
            assert not app.pending_handoffs.has_pending(
                HandoffChannel.CONVERSATION_SETTINGS_RETURN
            )
            assert opened == []
            assert registry.get_workspace("study").active
            [front] = [s for s in store.sessions() if s.id == store.active_session_id]
            assert front.workspace_id == "study"
            if action == "agent-task":
                assert front.id not in before


async def test_undoing_a_delete_wins_over_the_asked_workspace(tmp_path, monkeypatch):
    """Undo in the "deleted messages" dialog opens that chat again."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_delete_receipts
    from tldw_chatbook.UI.Console_Modules import message_delete
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="other", name="Other")
    registry.create_workspace(workspace_id="third", name="Third")
    receipts = [
        SimpleNamespace(
            receipt_id="r", conversation_id="saved", title="Saved", tombstones=[("m", 1)]
        )
    ]
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            await _until(pilot, lambda: console._console_attach_reconciled, "Console ready")
            console._workspace._switch_console_workspace("third")
            await pilot.pause()
            monkeypatch.setattr(
                console_delete_receipts,
                "pending_delete_receipt",
                lambda _db: receipts.pop() if receipts else None,
            )

            async def reopen(_workspace, _conversation_id, **_kwargs):
                registry.set_active_workspace("other")
                return True

            monkeypatch.setattr(
                type(console._workspace), "_resume_console_workspace_conversation", reopen
            )
            activated = []
            monkeypatch.setattr(
                console._workspace, "activate_workspace_id", activated.append
            )
            console._delete_receipts_checked = False
            await message_delete.recover_pending_delete(console)
            await _until(pilot, lambda: app.screen is not console, "The Undo dialog")
            console._pending_research_console_workspace = ("study", False)
            app.screen.dismiss("undo")
            await _until(
                pilot,
                lambda: app.screen is console and console._console_attach_reconciled,
                "Console ready again",
            )
            await pilot.pause(0.5)
            assert activated == []
            assert registry.get_workspace("other").active


def _character_chat(conversation_id):
    from tldw_chatbook.Character_Chat.character_conversation_navigation import (
        LocalCharacterConversationTarget,
        ResolvedLocalCharacterKey,
    )

    return LocalCharacterConversationTarget(
        ResolvedLocalCharacterKey("AUTH", 1), conversation_id
    )


@pytest.mark.parametrize("choice", [
        "tab",
        "saved chat",
        "saved chat while a link loads",
        "switcher",
        "new chat",
        "new tab",
        "temporary tab",
        "character chat",
        "character picker",
        "character in the rail",
    ])
async def test_a_chat_opened_in_another_workspace_wins_over_the_asked_one(
    tmp_path, monkeypatch, choice
):
    from types import SimpleNamespace

    from textual.screen import ModalScreen

    from tldw_chatbook.Chat.console_switcher_state import (
        ConsoleSwitcherEntry,
        ConsoleSwitcherTarget,
        SwitcherTargetKind,
    )
    from tldw_chatbook.Chat.console_workspace_actions import ACTION_NEW_CHAT
    from tldw_chatbook.UI.Console_Modules.wiring import _start_character_context_chat
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.Console.console_character_picker_modal import (
        ConsoleCharacterChoice,
    )
    from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
        ConsoleSwitcherChoice,
    )
    from tldw_chatbook.Widgets.Console.console_workspace_action_menu import (
        WorkspaceActionChosen,
    )

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    registry = app.workspace_registry_service
    registry.create_workspace(workspace_id="other", name="Other")
    registry.create_workspace(workspace_id="third", name="Third")

    def asked():
        return console._pending_research_console_workspace

    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            await _until(pilot, lambda: console._console_attach_reconciled, "Console ready")
            workspace, session = console._workspace, console._session
            workspace._switch_console_workspace("other")
            chat = console._ensure_console_chat_store().active_session_id
            if choice not in {"new chat", "new tab", "temporary tab"}:
                workspace._switch_console_workspace("third")
            await pilot.pause()

            console._pending_research_console_workspace = ("study", False)
            await app.push_screen(ModalScreen())  # holds the request back
            await pilot.pause()
            assert asked() is not None
            # The fixture has no provider, so the first-run card would refuse a new tab.
            monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
            if choice == "tab":
                await session._activate_native_console_session(chat)
            elif choice.startswith("saved chat"):
                # As a saved-chat link sets it until its chat is open.
                console._resume_navigation_startup_in_progress = "loads" in choice
                await workspace.open_console_workspace_conversation(f"native:{chat}")
            elif choice == "switcher":
                profile, token = session._switcher_authority_accessor()
                target = ConsoleSwitcherTarget(
                    kind=SwitcherTargetKind.PERSISTED_CONVERSATION,
                    profile_authority=profile,
                    authority_token=token,
                    session_id=None,
                    conversation_id="saved",
                    scope_type="workspace",
                    workspace_id="other",
                )

                async def resume(_session, _conversation_id, **_kwargs):
                    registry.set_active_workspace("other")
                    return True

                monkeypatch.setattr(
                    type(session), "_resume_workspace_conversation", resume
                )
                entry = ConsoleSwitcherEntry(
                    row_key="saved",
                    title="Saved",
                    subtitle="",
                    native_session_id=None,
                    conversation_id="saved",
                    scope_type="workspace",
                    workspace_id="other",
                    is_active=False,
                    target=target,
                )
                await session._apply_console_switcher_choice(
                    ConsoleSwitcherChoice(kind="activate", entry=entry)
                )
            elif choice == "new tab":
                console.action_new_console_tab()
            elif choice == "temporary tab":
                console.action_new_temporary_console_tab()
            elif choice == "character chat":

                async def valid(_target):
                    return None

                async def opened(_conversation_id, **_kwargs):
                    registry.set_active_workspace("other")

                monkeypatch.setattr(
                    workspace, "_revalidate_character_conversation_target", valid
                )
                monkeypatch.setattr(
                    workspace, "open_console_workspace_conversation", opened
                )
                await workspace.activate_character_conversation(
                    _character_chat("saved")
                )
            elif choice.startswith("character"):

                async def started(_choice, **_kwargs):
                    registry.set_active_workspace("other")

                monkeypatch.setattr(
                    console._character, "_apply_console_character_choice_async", started
                )
                if choice == "character picker":
                    console._apply_console_character_choice(
                        ConsoleCharacterChoice(1, "Ada", "new")
                    )
                else:
                    await _start_character_context_chat(
                        console,
                        SimpleNamespace(character_id=1),
                        None,
                        "Ada",
                        lambda: True,
                    )
            else:
                console.on_workspace_action_chosen(
                    WorkspaceActionChosen(
                        ACTION_NEW_CHAT, SimpleNamespace(workspace_id="other")
                    )
                )
            await _until(pilot, lambda: asked() is None, "The request dropped")
            console._resume_navigation_startup_in_progress = False
            await app.pop_screen()
            await _until(
                pilot,
                lambda: app.screen is console and console._console_attach_reconciled,
                "Console ready again",
            )
            await pilot.pause()
            # The stand-in character chat does not finish opening: the one before stays.
            kept = "third" if choice == "character chat" else "other"
            assert registry.get_workspace(kept).active


@pytest.mark.parametrize(
    "route",
    [
        "tab",
        "saved chat",
        "stale switcher row",
        "stale character chat",
        "missing workspace",
    ],
)
async def test_what_is_not_a_newer_choice_keeps_the_asked_workspace(
    tmp_path, monkeypatch, route
):
    """A guarded activation is not the user's; a stale row opens nothing."""
    from types import SimpleNamespace

    from textual.screen import ModalScreen

    from tldw_chatbook.Chat.console_conversation_activation import (
        ConsoleActivationResultKind,
    )
    from tldw_chatbook.Chat.console_switcher_state import (
        ConsoleSwitcherEntry,
        ConsoleSwitcherTarget,
        SwitcherTargetKind,
    )
    from tldw_chatbook.Chat.console_workspace_actions import ACTION_NEW_CHAT
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
        ConsoleSwitcherChoice,
    )
    from tldw_chatbook.Widgets.Console.console_workspace_action_menu import (
        WorkspaceActionChosen,
    )

    app, _, provider = build_research_app(tmp_path, monkeypatch)
    provider.cached_context_window = lambda settings: None
    with patch_app_global("get_cli_setting", side_effect=_settings_without_splash):
        async with app.run_test(size=(110, 32)) as pilot:
            await open_chat(app, pilot)
            app.post_message(NavigateToScreen("chat"))
            await _until(pilot, lambda: isinstance(app.screen, ChatScreen), "Console")
            console = app.screen
            await _until(pilot, lambda: console._console_attach_reconciled, "Console ready")
            chat = console._ensure_console_chat_store().active_session_id
            console._pending_research_console_workspace = ("study", False)
            await app.push_screen(ModalScreen())  # holds the request back
            await pilot.pause()
            if route == "tab":
                await console._session._activate_native_console_session(
                    chat, activate_if=lambda: True
                )
            elif route == "saved chat":
                await console._workspace.open_console_workspace_conversation(
                    f"native:{chat}", resume_if=lambda: True
                )
            elif route == "stale character chat":

                async def gone(_target):
                    return ConsoleActivationResultKind.NOT_FOUND

                monkeypatch.setattr(
                    console._workspace, "_revalidate_character_conversation_target", gone
                )
                await console._workspace.activate_character_conversation(
                    _character_chat("gone")
                )
            elif route == "missing workspace":
                console.on_workspace_action_chosen(
                    WorkspaceActionChosen(
                        ACTION_NEW_CHAT, SimpleNamespace(workspace_id="gone")
                    )
                )
                await pilot.pause()
            else:
                profile, token = console._session._switcher_authority_accessor()
                target = ConsoleSwitcherTarget(
                    kind=SwitcherTargetKind.NATIVE_SESSION,
                    profile_authority=profile,
                    authority_token=token,
                    session_id="closed",
                    conversation_id=None,
                    scope_type="workspace",
                    workspace_id="other",
                )
                entry = ConsoleSwitcherEntry(
                    row_key="closed",
                    title="Closed",
                    subtitle="",
                    native_session_id="closed",
                    conversation_id=None,
                    scope_type="workspace",
                    workspace_id="other",
                    is_active=False,
                    target=target,
                )
                await console._session._apply_console_switcher_choice(
                    ConsoleSwitcherChoice(kind="activate", entry=entry)
                )
            assert console._pending_research_console_workspace == ("study", False)
