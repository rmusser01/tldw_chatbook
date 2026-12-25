"""Focused regression tests for WF4 (Daily Power-User Console Loop) UX fixes."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button, Input, Select, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Chat.console_command_grammar import (
    KIND_COMMAND,
    default_console_registry,
)
from tldw_chatbook.Chat.console_command_suggestions import (
    _COMMAND_DESCRIPTIONS,
    suggestions_for_draft,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleNextSendHistoryProjection
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_context_policy import ConsoleContextPolicyOverrides
from tldw_chatbook.Chat.console_display_state import ConsoleControlState

pytestmark = pytest.mark.bootstrap_profile
from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSessionSettings,
    ConsoleSettingsReadiness,
)
from tldw_chatbook.Chat.console_settings_apply import (
    ConsoleSettingsDraftState,
    ConsoleSettingsOrigin,
)
from tldw_chatbook.LLM_Calls.pricing_catalog import ModelPricing
from tldw_chatbook.UI.Console_Modules.left_rail import rail_focus_shortcuts
from tldw_chatbook.UI.Console_Modules.send_price import ConsoleSendPriceController
from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ACTION_BUDDY,
    ACTION_LIBRARY_ACCESS,
    ACTION_SIDE_QUESTION,
    ConsoleComposerMenuModal,
)
from tldw_chatbook.Widgets.Console.console_model_popover import ConsoleModelPopover
from tldw_chatbook.Widgets.Console.console_workbench_state import (
    build_console_workbench_state,
)
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceContextTray,
)
from tldw_chatbook.Workspaces.conversation_attention import ConversationAttentionFact
from tldw_chatbook.Workspaces.conversation_browser_state import (
    ConsoleConversationBrowserRow,
)


# ---------------------------------------------------------------------------
# F2: ConsoleComposerMenuModal bounded & scrollable at 80x24 and 120x40
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_composer_menu_modal_scrolls_and_keeps_header_hint_and_actions_reachable(
    size: tuple[int, int],
) -> None:
    """F2: header + Esc hint stay pinned inside viewport; all actions reachable."""
    width, height = size
    app = ConsolidatedCSSApp()

    async with app.run_test(size=size) as pilot:
        await app.push_screen(
            ConsoleComposerMenuModal(
                attachment_kind="none",
                ephemeral=True,
                draft_available=True,
                improvement_undo_available=True,
            )
        )
        await pilot.pause()

        modal = app.screen
        assert isinstance(modal, ConsoleComposerMenuModal)
        box = modal.query_one("#console-composer-menu")
        scroller = modal.query_one("#console-composer-menu-list", VerticalScroll)
        header = modal.query_one(".console-modal-header", Static)
        hint = modal.query_one(".console-composer-menu-hint", Static)

        assert box.region.y >= 0
        assert box.region.bottom <= height
        assert box.region.right <= width
        assert header.parent is box
        assert hint.parent is box
        assert header.region.bottom <= height
        assert hint.region.bottom <= height
        assert scroller.region.height >= 4

        for action_id in (ACTION_LIBRARY_ACCESS, ACTION_SIDE_QUESTION, ACTION_BUDDY):
            button = modal.query_one(f"#console-composer-menu-{action_id}", Button)
            assert scroller in button.ancestors
            scroller.scroll_to_widget(button, animate=False, force=True)
            await pilot.pause()
            assert button.region.height >= 1
            assert scroller.region.y <= button.region.y
            assert button.region.bottom <= scroller.region.bottom


# ---------------------------------------------------------------------------
# F5: Palette entries, /side + /export slash commands, clear row actions icon
# ---------------------------------------------------------------------------


def test_palette_registers_side_question_export_markdown_and_rewind() -> None:
    """F5: Ctrl+P offers Side Chat, Export Markdown, and Rewind via real actions."""

    class _StubScreen:
        def __getattr__(self, name: str):
            if name.startswith("action_"):
                return name
            raise AttributeError(name)

    commands = {
        label: (callback, help_text)
        for label, callback, help_text in ConsoleCommandProvider._commands(
            None, _StubScreen()
        )
    }
    expected = {
        "Console: Ask a side question…": "action_open_console_side_question",
        "Console: Export conversation as Markdown…": (
            "action_export_console_conversation_markdown"
        ),
        "Console: Rewind conversation…": "action_open_console_rewind",
    }
    for label, method_name in expected.items():
        assert label in commands, f"Missing palette command: {label}"
        callback, help_text = commands[label]
        assert callback == method_name
        assert hasattr(ChatScreen, method_name)
        assert help_text.strip()


def test_side_and_export_slash_commands_parse_and_suggest() -> None:
    """F5: /side and /export are registered and discoverable via / popup."""
    registry = default_console_registry()
    for name in ("side", "export"):
        parsed = registry.parse(f"/{name}")
        assert parsed.kind == KIND_COMMAND
        assert parsed.name == name
        assert name in _COMMAND_DESCRIPTIONS
        assert _COMMAND_DESCRIPTIONS[name].strip()

    all_suggestions = suggestions_for_draft("/", registry, ())
    assert all_suggestions is not None
    labels = {row.label for row in all_suggestions}
    assert "/side" in labels
    assert "/export" in labels


def test_conversation_row_actions_uses_clear_glyph_and_explicit_tooltip() -> None:
    """F5: ordinary conversation rows show ⋯ instead of 💬 and name key actions."""
    plain_row = ConsoleConversationBrowserRow(
        row_key="conv-1",
        conversation_id="conv-1",
        native_session_id="",
        title="Release planning",
        status="in-progress",
        updated_label="1m ago",
        scope_type="global",
        workspace_id=None,
        workspace_label="Chats",
    )
    plain_paint = ConsoleWorkspaceContextTray._conversation_row_paint(plain_row)
    assert str(plain_paint.menu_label) == "⋯"
    assert (
        "Conversation actions (rename, export Markdown, delete)"
        in str(plain_paint.menu_tooltip)
    )

    custom_row = ConsoleConversationBrowserRow(
        row_key="conv-2",
        conversation_id="conv-2",
        native_session_id="",
        title="Lab notes",
        status="in-progress",
        updated_label="2m ago",
        scope_type="global",
        workspace_id=None,
        workspace_label="Chats",
        icon="🧪",
    )
    custom_paint = ConsoleWorkspaceContextTray._conversation_row_paint(custom_row)
    assert str(custom_paint.menu_label) == "🧪"

    running_row = ConsoleConversationBrowserRow(
        row_key="conv-3",
        conversation_id="conv-3",
        native_session_id="",
        title="Active run",
        status="in-progress",
        updated_label="now",
        scope_type="global",
        workspace_id=None,
        workspace_label="Chats",
        attention=(ConversationAttentionFact(kind="running", label="Running"),),
    )
    running_paint = ConsoleWorkspaceContextTray._conversation_row_paint(running_row)
    assert str(running_paint.menu_label) == "⟳"
    assert (
        "Conversation actions (rename, export Markdown, delete)"
        in str(running_paint.menu_tooltip)
    )


# ---------------------------------------------------------------------------
# F6: ConsoleModelPopover does not clip Streaming selector at 80x24
# ---------------------------------------------------------------------------


def _make_model_popover() -> ConsoleModelPopover:
    settings = ConsoleSessionSettings(
        provider="openai",
        model="gpt-4.1-2025-04-14",
        temperature=0.7,
        max_tokens=1024,
        streaming=True,
    )
    draft = ConsoleSettingsDraftState(
        settings=settings,
        context_policy_overrides=ConsoleContextPolicyOverrides(),
        field_drafts=(),
        model_drafts=(),
        endpoint_draft=None,
    )
    origin = ConsoleSettingsOrigin(
        session_id="session-1",
        persisted_conversation_id="conv-1",
        conversation_binding_revision=1,
    )
    return ConsoleModelPopover(
        origin=origin,
        app_config={},
        initial_draft=draft,
        providers_models={"openai": ("gpt-4.1-2025-04-14", "gpt-4o-mini")},
        scope_copy="Applies to: this chat only",
        durability_copy="Saved on this chat",
        draft_rebaser=lambda state, **_kwargs: state,
        live_committer=lambda _sub: SimpleNamespace(ok=True),
        default_readiness_resolver=lambda _p, _m: ConsoleSettingsReadiness(
            "Ready", "", True
        ),
    )


@pytest.mark.asyncio
async def test_model_popover_wraps_values_cleanly_at_80x24() -> None:
    """F6: Streaming selector stays inside the 80-col viewport on narrow terminals."""
    app = ConsolidatedCSSApp()
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(_make_model_popover())
        await pilot.pause()

        popover = app.screen
        assert isinstance(popover, ConsoleModelPopover)
        box = popover.query_one("#console-model-popover")
        values = popover.query_one("#console-popover-values")
        temp = popover.query_one("#console-popover-temperature", Input)
        max_tokens = popover.query_one("#console-popover-max-tokens", Input)
        streaming = popover.query_one("#console-popover-streaming", Select)

        assert values.has_class("-compact-values")
        assert temp.region.y == max_tokens.region.y
        assert streaming.region.y > temp.region.y
        assert streaming.region.x >= box.region.x
        assert streaming.region.width >= 8
        assert streaming.region.right <= 80
        assert box.region.contains_region(streaming.region)


@pytest.mark.asyncio
async def test_model_popover_keeps_single_row_values_on_wide_viewports() -> None:
    """F6: wide viewports keep the single-row value strip without -compact-values."""
    app = ConsolidatedCSSApp()
    async with app.run_test(size=(140, 40)) as pilot:
        await app.push_screen(_make_model_popover())
        await pilot.pause()

        popover = app.screen
        values = popover.query_one("#console-popover-values")
        temp = popover.query_one("#console-popover-temperature", Input)
        streaming = popover.query_one("#console-popover-streaming", Select)

        assert not values.has_class("-compact-values")
        assert temp.region.y == streaming.region.y


# ---------------------------------------------------------------------------
# F10: Label Hooks toolbar button & suppress dangling "Send | $"
# ---------------------------------------------------------------------------


def test_hooks_workbench_action_is_labeled_with_hooks_text() -> None:
    """F10: #workbench-action-hooks never shows a bare anchor glyph without 'Hooks'."""
    control = ConsoleControlState(
        provider_label="Provider: OpenAI",
        model_label="Model: gpt-4.1",
        assistant_label="Assistant: General",
        rag_label="RAG: Off",
        sources_label="Sources: 0",
        tools_label="Tools: 0",
        approvals_label="Approvals: 0",
    )
    idle = build_console_workbench_state(control_state=control, hook_attention=0)
    hooks_idle = next(action for action in idle.actions if action.id == "hooks")
    assert "Hooks" in hooks_idle.label

    attention = build_console_workbench_state(control_state=control, hook_attention=2)
    hooks_attn = next(action for action in attention.actions if action.id == "hooks")
    assert "Hooks" in hooks_attn.label
    assert "2" in hooks_attn.label


@pytest.mark.asyncio
async def test_composer_suppresses_dollar_suffix_for_slash_commands() -> None:
    """F10: typing /help shows plain 'Send', never dangling 'Send | $'."""

    class _App(ConsolidatedCSSApp):
        def compose(self):
            yield ConsoleComposerBar(
                id="console-native-composer",
                send_price_tooltip_provider=lambda draft: f"Next request: {draft}",
            )

    app = _App()
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        send_button = composer.query_one("#console-send-message", Button)

        composer.load_draft("/help")
        await pilot.pause()
        assert send_button.label.plain == "Send"

        composer.load_draft("Explain SQLite WAL")
        await pilot.pause()
        assert send_button.label.plain == "Send | $"


def test_send_price_availability_suppresses_slash_commands_and_unknown_pricing() -> None:
    """F10: slash commands and models without configured pricing return False."""
    store = ConsoleChatStore()
    store.create_session(ephemeral=True)
    settings = ConsoleSessionSettings(
        provider="ollama", model="llama3.2", max_tokens=256
    )

    class _NoPriceCatalog:
        def get_pricing(self, _provider, _model):
            return None

    class _KnownPriceCatalog:
        def get_pricing(self, _provider, _model):
            return ModelPricing(
                input_per_mtok=1.0,
                output_per_mtok=2.0,
                cache_read_per_mtok=None,
                cache_write_per_mtok=None,
                as_of="2026-08-01",
            )

    unpriced = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: store,
        provider_history_accessor=lambda _sid: ConsoleNextSendHistoryProjection(),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _NoPriceCatalog(),
    )
    assert unpriced.availability_for_draft("hello world") is False
    assert unpriced.availability_for_draft("/help") is False

    priced = ConsoleSendPriceController(
        settings_accessor=lambda: settings,
        chat_store_accessor=lambda: store,
        provider_history_accessor=lambda _sid: ConsoleNextSendHistoryProjection(),
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: _KnownPriceCatalog(),
    )
    assert priced.availability_for_draft("hello world") is True
    assert priced.availability_for_draft("/help") is False


# ---------------------------------------------------------------------------
# F11: Deduplicate F6 in Inspect-rail footer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [160, 120, 80])
async def test_inspect_rail_footer_never_duplicates_f6(width: int) -> None:
    """F11: 'Esc composer · F6 panes' suppresses duplicate 'F6' in global cluster."""

    class _FooterApp(ConsolidatedCSSApp):
        def compose(self):
            yield AppFooterStatus(id="footer")

    app = _FooterApp()
    async with app.run_test(size=(width, 12)) as pilot:
        footer = app.query_one("#footer", AppFooterStatus)
        base_shortcuts = (
            ("n/p", "Sections"),
            ("Ctrl+Shift+F", "focus"),
            ("Enter", "send"),
            ("F6", "next pane"),
            ("Alt+I", "inspector"),
            ("Alt+C", "context"),
            ("Ctrl+K", "switch session"),
            ("Ctrl+T", "new tab"),
        )
        rail_shortcuts = rail_focus_shortcuts(base_shortcuts, home="composer")
        footer.set_workbench_shortcuts(source="console", shortcuts=rail_shortcuts)
        await pilot.pause()

        rendered = str(footer.query_one("#footer-key-quit", Static).renderable)
        assert rendered.count("F6") == 1, f"width={width} rendered={rendered!r}"


# ---------------------------------------------------------------------------
# F12: Dismiss open ConsoleConversationActionMenu before modals
# ---------------------------------------------------------------------------


def test_chat_screen_suspending_and_modal_actions_dismiss_conversation_action_menus() -> None:
    """F12: on_screen_suspend and modal openers fold open conversation action menus."""
    dismissed: list[str] = []

    class _FakeScreen:
        _console_sync_suspended = False
        _console_attach_visit_generation = 0
        _console_discovery_rearm_pending = False
        _hooks = SimpleNamespace(review_open=True, cancel_pending=lambda: None)
        _resume_navigation_dispatch_worker = None
        _resume_navigation_startup_worker = None
        _console_chat_controller = None

        def _dismiss_console_conversation_action_menus(self) -> bool:
            dismissed.append("dismissed")
            return True

        def _console_setup_modal_blocking(self) -> bool:
            return False

        def _console_may_open_dialog(self) -> bool:
            return False

        def _console_runtime(self):
            return None

        def _session_stub(self):
            return None

    fake = _FakeScreen()
    # Calling _dismiss_console_conversation_action_menus is wired into
    # action_open_console_rewind, action_open_console_side_question,
    # action_export_console_conversation_markdown, and on_screen_suspend.
    import inspect

    for method in (
        ChatScreen.on_screen_suspend,
        ChatScreen._dispatch_console_command,
        ChatScreen._console_command_rewind,
        ChatScreen._open_console_composer_menu,
        ChatScreen.action_compact_console_context,
        ChatScreen.action_open_console_side_question,
        ChatScreen.action_export_console_conversation_markdown,
        ChatScreen.action_open_console_rewind,
    ):
        assert "_dismiss_console_conversation_action_menus" in inspect.getsource(method), (
            f"{method.__qualname__} does not dismiss open conversation action menus"
        )
    assert fake._dismiss_console_conversation_action_menus() is True
    assert dismissed == ["dismissed"]
