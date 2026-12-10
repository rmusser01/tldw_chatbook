"""Unit tests for the Console status strip (TASK-35160: one clickable text line).

Formerly the chip-widget strip (TASK-2154.x): the same segment set, emphasis
and visibility contracts, pinned against the single ``ConsoleStatusText``
line -- plain text content, segment presence/order, activation posting the
same typed messages, and markup-safety for user-data labels.
"""

import pytest
from types import SimpleNamespace
from Tests.UI.consolidated_css import APP_STYLESHEETS, BUNDLED_STYLESHEET
from Tests.UI.test_console_cost_chip_screen import _configure_anthropic_ready_console
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from textual.app import App, ComposeResult
from textual.widgets import Button

from tldw_chatbook.Chat.console_display_state import ConsoleControlState
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_action_popover import ConsoleActionPopover
from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray
from tldw_chatbook.Widgets.Console.console_library_access_modal import (
    ConsoleLibraryAccessModal,
)
from tldw_chatbook.Widgets.Console.console_status_chips import (
    ConsoleStatusChips,
    ConsoleStatusText,
)

# The strip mount imports real config getters (consolidated_css -> app
# import chain); per-test env redirect trips the config-participant
# admission. Same opt-in as the cost-chip screen tests.
pytestmark = pytest.mark.bootstrap_profile


class _CssConsoleHarness(ConsoleHarness):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


async def _settled_console(host: ConsoleHarness, pilot):
    console = await _mounted_console(host, pilot)
    for _ in range(40):
        if getattr(console, "_console_attach_sync_complete", False) and not getattr(
            console, "_console_sync_in_progress", False
        ):
            break
        await pilot.pause(0.05)
    await pilot.pause(0.1)
    return console


def _state(**overrides) -> ConsoleControlState:
    base = dict(
        provider_label="Provider: Anthropic",
        model_label="Model: claude-3-haiku",
        assistant_label="Assistant: General",
        rag_label="Library · Auto off · Agent access off",
        sources_label="Sources: 0 staged",
        tools_label="Tools: 0 ready",
        approvals_label="Approvals: 0 pending",
        sources_active=False,
        tools_active=False,
        approvals_active=False,
    )
    base.update(overrides)
    return ConsoleControlState(**base)


class _ChipsApp(App):
    CSS_PATH = str(BUNDLED_STYLESHEET)
    CSS = ".console-status-text { width: auto; }"

    def __init__(self, state: ConsoleControlState, *, cost_state=None) -> None:
        super().__init__()
        self._state = state
        self._cost_state = cost_state

    def compose(self) -> ComposeResult:
        yield ConsoleStatusChips(
            self._state,
            cost_state=self._cost_state,
            id="console-status-chips",
        )


def _line_text(strip: ConsoleStatusChips) -> str:
    """The strip's plain line text (what a user reads)."""
    return strip.rendered_plain_text()


def _segment_span(strip: ConsoleStatusChips, name: str) -> tuple[int, int]:
    line = strip.query_one("#console-status-text", ConsoleStatusText)
    for segment_name, start, end in line.segment_spans:
        if segment_name == name:
            return start, end
    raise AssertionError(f"segment {name!r} not on the line")


def _segment_names(strip: ConsoleStatusChips) -> list[str]:
    line = strip.query_one("#console-status-text", ConsoleStatusText)
    return [name for name, _start, _end in line.segment_spans]


@pytest.mark.asyncio
async def test_status_segments_render_4_slots_without_zero_default_noise():
    app = _ChipsApp(_state())
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        text = _line_text(chips)
        assert "Anthropic/claude-3-haiku" in text
        assert "Library: Auto off" in text
        # Zero/default noise MUST be omitted.
        for noise in (
            "Provider:",
            "Model:",
            "System Prompt: off",
            "Assistant: General",
            "Sources: 0",
            "Approvals: 0 pending",
            "Tools: —",
            "Tools: 0",
            "Scope:",
            "tok/s",
        ):
            assert noise not in text, f"unexpected zero-noise {noise!r} in {text!r}"


@pytest.mark.asyncio
async def test_status_sync_updates_labels_and_emphasis():
    app = _ChipsApp(_state())
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        chips.sync_state(
            _state(
                model_label="Model: gpt-4o",
                sources_label="Sources: 3 staged",
                sources_active=True,
            )
        )
        await pilot.pause()
        text = _line_text(chips)
        assert "Anthropic/gpt-4o" in text
        assert "Sources: 3 staged" in text


@pytest.mark.asyncio
async def test_tools_segment_hides_at_zero_count_and_shows_when_ready():
    """TX-04 (TASK-2154.12): the tools segment disappears at zero and appears once counted."""
    app = _ChipsApp(_state(tools_label="Tools: —", tools_active=False))
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        assert "tools" not in _segment_names(chips)

        chips.sync_state(_state(tools_label="Tools: 3 ready", tools_active=True))
        await pilot.pause()
        assert "tools" in _segment_names(chips)
        assert "Tools: 3 ready" in _line_text(chips)

        chips.sync_state(_state(tools_label="Tools: —", tools_active=False))
        await pilot.pause()
        assert "tools" not in _segment_names(chips)


@pytest.mark.asyncio
async def test_tools_segment_shown_at_compose_when_tools_ready():
    app = _ChipsApp(_state(tools_label="Tools: 10 ready", tools_active=True))
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        assert "tools" in _segment_names(
            app.query_one("#console-status-chips", ConsoleStatusChips)
        )


@pytest.mark.asyncio
async def test_approvals_segment_click_runs_the_review_flow_when_active():
    """Clicking the active approvals segment reaches the strip's review handler."""
    app = _ChipsApp(_state(approvals_label="Approvals: 2 pending", approvals_active=True))
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        strip = app.query_one("#console-status-chips", ConsoleStatusChips)
        start, _end = _segment_span(strip, "approvals")
        notes: list[tuple] = []
        app.notify = lambda *args, **kwargs: notes.append(args)  # type: ignore[assignment]
        await pilot.click("#console-status-text", offset=(start + 2, 0))
        await pilot.pause()
        assert notes, "approvals click never reached the review handler"


@pytest.mark.asyncio
async def test_status_sync_updates_assistant_identity_segment():
    """The assistant segment must refresh on sync, not stay at its compose
    value (live repro kept from the chip era: a character picked after mount
    never showed because the label was painted once)."""
    app = _ChipsApp(_state())
    async with app.run_test(size=(160, 6)) as pilot:
        await pilot.pause()
        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        chips.sync_state(
            ConsoleControlState.from_values(
                provider="llama_cpp", model="m", character="Seraphina"
            )
        )
        await pilot.pause()
        assert "Seraphina" in _line_text(chips)


@pytest.mark.asyncio
async def test_status_line_does_not_parse_markup_in_assistant_names():
    """A character or Persona name must never be parsed as Rich markup.

    Names are user data (imported cards included). Rendering them through a
    markup-enabled line lets `[red]...[/]` restyle the strip, or raise
    MarkupError on an unbalanced tag, from nothing more than a character name.
    """
    app = _ChipsApp(
        ConsoleControlState.from_values(
            provider="llama_cpp",
            model="m",
            assistant_kind="persona",
            assistant_name="[bold]Guide[/]",
            assistant_id="persona-7",
        )
    )
    async with app.run_test(size=(200, 6)) as pilot:
        await pilot.pause()
        text = _line_text(app.query_one("#console-status-chips", ConsoleStatusChips))
        assert "[bold]Guide[/]" in text
        assert "Persona:" in text


@pytest.mark.parametrize(
    "size",
    [(80, 24), (100, 30), (120, 40), (160, 45)],
    ids=lambda s: f"{s[0]}x{s[1]}",
)
@pytest.mark.asyncio
async def test_idle_4_slot_status_zero_overflow_zero_noise_library_and_cost(
    size: tuple[int, int],
) -> None:
    """Task 8: idle Console status fits every standard viewport with max_scroll_x == 0,
    no zero-default noise, persistent Library authority, and keyboard-accessible cost."""
    from Tests.UI.app_factory import attach_chachanotes_db

    _app, host = _ready_host()
    attach_chachanotes_db(host.app_instance)
    _configure_anthropic_ready_console(host.app_instance)
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)
        await pilot.pause(0.1)

        assert chips.max_scroll_x == 0, f"{size} overflowed: {chips.rendered_plain_text()!r}"
        assert chips.query_one("#console-status-scroll-left", Button).display is False
        assert chips.query_one("#console-status-scroll-right", Button).display is False

        rendered = chips.rendered_plain_text()
        for noise in (
            "System Prompt: off",
            "Assistant: General",
            "Sources: 0",
            "Approvals: 0 pending",
            "Tools: —",
        ):
            assert noise not in rendered, f"{size} still shows noise {noise!r}: {rendered!r}"

        assert "Library:" in rendered, rendered
        assert "Library:" in console.persistent_authority_text()
        assert "~$" in rendered or "next" in rendered, rendered
        assert chips.segment_visible("cost") is True
        assert chips.segment_visible("library") is True


@pytest.mark.asyncio
async def test_focus_mode_pins_library_and_hooks_and_promotes_exit_focus_only_when_focused() -> None:
    """ADR-071 + Spec §8.4: Focus mode keeps Library and pending Hooks visible on the strip
    and promotes Ctrl+Shift+F exit focus ONLY while focus_mode=True."""
    _app, host = _ready_host()
    host.app_instance.focus_mode = False
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)

        # Normal mode: Ctrl+Shift+F exit focus is absent and Library is visible.
        normal_footer = console.rendered_footer_text()
        assert "Ctrl+Shift+F exit focus" not in normal_footer
        assert not normal_footer.startswith("Ctrl+Shift+F")
        assert "Library:" in console.persistent_authority_text()

        # Focus mode with pending hooks: Library + Hooks pin on the strip & never fold.
        host.app_instance.focus_mode = True
        console._apply_focus_chrome()
        chips.sync_focus_mode(True, pending_hooks=2)
        await pilot.pause(0.1)

        assert "Library:" in console.persistent_authority_text()
        assert "Hooks: 2" in chips.rendered_plain_text()
        assert chips.segment_visible("library")
        focus_footer = console.rendered_footer_text()
        assert focus_footer.startswith("Ctrl+Shift+F exit focus"), focus_footer


@pytest.mark.asyncio
async def test_non_default_flags_appear_and_fold_into_overflow_popover_at_80_cols() -> None:
    """Non-default Slot 4 flags appear when active, fold cleanly into focusable +N ▾
    under narrow width without folding Library, and open #console-status-overflow-popover."""
    from tldw_chatbook.Widgets.Console.console_system_prompt_modal import (
        ConsoleSystemPromptModal,
    )

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _settled_console(css_host, pilot)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)

        # Push non-default state + voice flags + dense model/cost.
        chips.sync_voice_flags(
            auto_speak_enabled=True,
            auto_speak_paused=False,
            hands_free_active=True,
            hands_free_starting=False,
        )
        chips.sync_state(
            ConsoleControlState.from_values(
                provider="anthropic",
                model="claude-sonnet-4-6",
                character="Research Guide",
                staged_source_count=3,
                tool_count=5,
                system_prompt_set=True,
            )
        )
        await pilot.pause(0.1)

        rendered = chips.rendered_plain_text()
        assert chips.max_scroll_x == 0, f"80x24 overflowed with folded flags: {rendered!r}"
        assert "Library:" in rendered, rendered
        assert "flags-overflow" in _segment_names(chips), rendered
        overflow_label = chips.segment_text("flags-overflow")
        assert overflow_label.startswith("+") and "▾" in overflow_label, overflow_label

        # Activate +N ▾ via keyboard cursor -> opens anchored overflow popover.
        line = chips.query_one("#console-status-text", ConsoleStatusText)
        line.focus()
        await pilot.pause()
        for _ in range(len(line.segment_spans)):
            if line.segment_spans[line._cursor][0] == "flags-overflow":
                break
            await pilot.press("right")
        assert line.segment_spans[line._cursor][0] == "flags-overflow"
        await pilot.press("enter")
        await pilot.pause(0.1)

        popover = console.query_one("#console-status-overflow-popover", ConsoleActionPopover)
        assert popover.is_open is True

        # Trigger System prompt item inside popover -> opens System Prompt modal.
        sys_btn = popover.query_one("#console-overflow-flag-system-prompt", Button)
        sys_btn.press()
        await pilot.pause(0.1)
        assert popover.is_open is False
        assert isinstance(css_host.screen_stack[-1], ConsoleSystemPromptModal)


@pytest.mark.asyncio
async def test_library_segment_and_palette_twin_open_library_access() -> None:
    """Clicking / activating the Library segment or invoking Console: Library access…
    opens ConsoleLibraryAccessModal."""
    from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        line = console.query_one("#console-status-text", ConsoleStatusText)
        line.focus()
        await pilot.pause()
        for _ in range(len(line.segment_spans)):
            if line.segment_spans[line._cursor][0] == "library":
                break
            await pilot.press("right")
        assert line.segment_spans[line._cursor][0] == "library"
        await pilot.press("enter")
        await pilot.pause(0.1)

        assert isinstance(css_host.screen_stack[-1], ConsoleLibraryAccessModal)
        await pilot.press("escape")
        await pilot.pause(0.1)

        # Command palette twin.
        commands = {
            label: callback
            for label, callback, _help in ConsoleCommandProvider._commands(None, console)
        }
        assert "Console: Library access…" in commands
        commands["Console: Library access…"]()
        await pilot.pause(0.1)
        assert isinstance(css_host.screen_stack[-1], ConsoleLibraryAccessModal)


@pytest.mark.parametrize("size", [(80, 24), (120, 40)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.asyncio
async def test_ranked_footer_and_updated_placeholder_at_80_and_120(
    size: tuple[int, int],
) -> None:
    """Spec §8.4 & F-16: Enter, Ctrl+J, and F1 are ALL visible at 80x24 and 120x40;
    Ctrl+G leads during active run; Tab deck appears when #console-deck-tray is visible;
    DRAFT_PLACEHOLDER matches new copy."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause(0.1)

        assert (
            ConsoleComposerBar.DRAFT_PLACEHOLDER
            == "Ask, / commands, ! shell, or Ctrl+J newline…"
        )
        assert (
            composer._draft_renderable("", focused=False).plain
            == "Ask, / commands, ! shell, or Ctrl+J newline…"
        )

        footer = console.rendered_footer_text()
        assert "Enter" in footer, footer
        assert "Ctrl+J" in footer, footer
        assert "F1" in footer, footer

        # Show #console-deck-tray -> Tab deck appears in footer.
        from tldw_chatbook.Chat.attachment_core import PendingAttachment

        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        store.add_pending_attachment(
            session_id,
            PendingAttachment(
                file_path="/tmp/notes.png",
                display_name="notes.png",
                file_type="image",
                insert_mode="attachment",
                data=b"png",
                mime_type="image/png",
                original_size=3,
                processed_size=3,
            ),
        )
        await console._sync_native_console_chat_ui()
        await pilot.pause(0.1)
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert tray.display is True
        tray_footer = console.rendered_footer_text()
        assert "Tab deck" in tray_footer, tray_footer
        store.clear_pending_attachments(session_id)
        await console._sync_native_console_chat_ui()

        # Simulate active stoppable run -> Ctrl+G stop run leads.
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        console._register_console_footer_shortcuts()
        await pilot.pause(0.1)
        run_footer = console.rendered_footer_text()
        assert run_footer.startswith("Ctrl+G stop run"), run_footer


def test_next_send_chip_estimate_derives_live_cost_state_and_rejects_none_zero() -> None:
    """Important 1: None input_tokens never produces fake ~$0.00, and _next_send_chip_estimate
    uses live cost_state rather than stale _last_console_context_control_state."""
    from types import SimpleNamespace
    from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
    from tldw_chatbook.LLM_Calls.pricing_catalog import PricingCatalog
    from tldw_chatbook.UI.Console_Modules.context_spend import (
        ConsoleContextSpendController,
    )
    from tldw_chatbook.UI.Console_Modules.send_price import ConsoleSendPriceController

    catalog = PricingCatalog(config={})
    send_price = ConsoleSendPriceController(
        settings_accessor=lambda: SimpleNamespace(provider="anthropic", model="claude-sonnet-4-6"),
        chat_store_accessor=lambda: None,
        pending_launch_accessor=lambda: None,
        pricing_catalog_accessor=lambda: catalog,
        token_counter=lambda *_a, **_k: 100,
        provider_history_accessor=lambda _sid: SimpleNamespace(
            rows=(), historical_media_count=0
        ),
    )
    assert not hasattr(send_price, "estimate_chip_label")
    assert (
        send_price.chip_estimate_from_tokens(
            provider="anthropic",
            model="claude-sonnet-4-6",
            input_tokens=None,
        )
        == "est. n/a"
    )

    spend_ctrl = SimpleNamespace(
        _screen=SimpleNamespace(_send_price=send_price),
        _active_console_provider_model_display=lambda: (
            "anthropic",
            "claude-sonnet-4-6",
            None,
        ),
        # Stale value must be ignored!
        _last_console_context_control_state=SimpleNamespace(request_tokens=999999),
    )
    live_cost = ConsoleCostState(
        label="Context 2% · Current $0.00 · On next send ~+$0.03",
        compact_label="Ctx 2% · Now $0.00 · Next ~+$0.03",
        tooltip="cost",
        alert=False,
        cold=False,
    )
    assert (
        ConsoleContextSpendController._next_send_chip_estimate(spend_ctrl, live_cost)
        == "~$0.03"
    )

    cold_cost = ConsoleCostState(
        label="$18.00 ●",
        compact_label="$18.00 ●",
        tooltip="cost",
        alert=False,
        cold=True,
    )
    assert (
        ConsoleContextSpendController._next_send_chip_estimate(spend_ctrl, cold_cost)
        == "est. n/a"
    )


@pytest.mark.asyncio
async def test_first_frame_compose_includes_model_warning_and_active_voice_flags() -> None:
    """Important 3: ConsoleStatusChips renders persistence model_warning and active voice flags
    on frame 1 of ChatScreen.compose() without needing post-mount sync."""
    from tldw_chatbook.Chat.console_chat_store import (
        ConsoleSettingsComponent,
        ConsoleSettingsPersistenceFailure,
    )
    from tldw_chatbook.Chat.console_generation_settings_metadata import (
        ConsoleGenerationSettingsSnapshot,
    )
    from tldw_chatbook.Chat.console_speech_preferences import ConsoleSpeechPreferences
    from tldw_chatbook.UI.Console_Modules.hands_free import ConsoleHandsFreeSession
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    _app, host = _ready_host()
    screen = ChatScreen(host.app_instance)
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    session.settings_persistence_failures[
        ConsoleSettingsComponent.GENERATION_SETTINGS
    ] = ConsoleSettingsPersistenceFailure(
        component=ConsoleSettingsComponent.GENERATION_SETTINGS,
        revision=1,
        persisted_conversation_id="conv-1",
        conversation_binding_revision=1,
        policy_failure_label=None,
        generation_snapshot=ConsoleGenerationSettingsSnapshot(
            provider="anthropic",
            model="claude-sonnet-4-6",
            temperature=0.6,
            top_p=None,
            min_p=None,
            top_k=None,
            max_tokens=1024,
            seed=None,
            presence_penalty=None,
            frequency_penalty=None,
            reasoning_effort=None,
            reasoning_summary=None,
            verbosity=None,
            thinking_effort=None,
            thinking_budget_tokens=None,
            streaming=True,
        ),
    )
    session.speech_preferences = ConsoleSpeechPreferences(
        auto_speak=True,
        paused=False,
    )
    screen._hands_free._console_hands_free = object.__new__(ConsoleHandsFreeSession)
    screen._hands_free._dictation_state_accessor = lambda: "starting"
    screen._hands_free.console_hands_free_exit_available = lambda: True
    # Disable post-mount timers/syncs from repainting chips after compose so frame 1 is isolated:
    screen._sync_console_settings_recovery_surfaces = lambda: None
    screen._console_auto_speak.sync_controls = lambda: None
    screen._hands_free.sync_console_hands_free_presentation = lambda: None

    class _MountedScreenHarness(_CssConsoleHarness):
        async def on_mount(self) -> None:
            await self.push_screen(screen)

    async with _MountedScreenHarness(host.app_instance).run_test(size=(220, 45)) as pilot:
        await pilot.pause(0.1)
        chips = screen.query_one("#console-status-chips", ConsoleStatusChips)
        rendered = chips.rendered_plain_text()
        assert "⚠" in chips.segment_text("model"), rendered
        assert "Hands-free starting…" in rendered, rendered
        assert "Speaking replies" in rendered, rendered


def test_setup_blocked_footer_shortcuts_key_order_without_positional_slice() -> None:
    """Important 2: setup-blocked footer preserves Enter, Ctrl+P, focus, F1 keys, and disabled F6."""
    from types import SimpleNamespace
    from tldw_chatbook.UI.Console_Modules.focus_ring import (
        build_console_footer_shortcuts,
    )

    normal_screen = SimpleNamespace(
        app_instance=SimpleNamespace(focus_mode=False),
        _console_setup_modal_blocking=lambda: True,
    )
    normal_screen.app = SimpleNamespace(screen_stack=[normal_screen])
    normal = build_console_footer_shortcuts(normal_screen)
    assert normal == (
        ("Enter", "continue setup"),
        ("Ctrl+P", "palette"),
        ("Ctrl+Shift+F", "focus"),
        ("F1", "keys"),
        ("F6", "pane", False),
    )

    focused_screen = SimpleNamespace(
        app_instance=SimpleNamespace(focus_mode=True),
        _console_setup_modal_blocking=lambda: True,
    )
    focused_screen.app = SimpleNamespace(screen_stack=[focused_screen])
    focused = build_console_footer_shortcuts(focused_screen)
    assert focused[0] == ("Ctrl+Shift+F", "exit focus")
    assert ("F1", "keys") in focused
    assert ("F6", "pane", False) in focused


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_overflow_popover_traps_tab_and_shift_tab_focus() -> None:
    """Important 1: Tab and Shift+Tab remain trapped inside #console-status-overflow-popover."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _settled_console(css_host, pilot)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)
        chips.sync_voice_flags(
            auto_speak_enabled=True,
            auto_speak_paused=False,
            hands_free_active=True,
            hands_free_starting=False,
        )
        chips.sync_state(
            ConsoleControlState.from_values(
                provider="anthropic",
                model="claude-sonnet-4-6",
                character="Research Guide",
                staged_source_count=3,
                tool_count=5,
                system_prompt_set=True,
            )
        )
        await pilot.pause(0.1)

        from tldw_chatbook.UI.Console_Modules.action_popovers import (
            toggle_status_overflow_popover,
        )

        toggle_status_overflow_popover(console)
        await pilot.pause(0.1)
        popover = console.query_one("#console-status-overflow-popover", ConsoleActionPopover)
        assert popover.is_open is True
        buttons = [b for b in popover.query(Button) if not b.disabled]
        assert len(buttons) >= 2
        assert css_host.focused in buttons

        first_focus = css_host.focused
        seen_ids: set[str | None] = {getattr(first_focus, "id", None)}
        for _ in range(len(buttons) + 1):
            await pilot.press("tab")
            await pilot.pause(0.02)
            assert css_host.focused in buttons, f"Tab escaped overflow popover to {css_host.focused!r}"
            seen_ids.add(getattr(css_host.focused, "id", None))
        assert len(seen_ids) >= 2

        for _ in range(len(buttons) + 1):
            await pilot.press("shift+tab")
            await pilot.pause(0.02)
            assert css_host.focused in buttons, f"Shift+Tab escaped overflow popover to {css_host.focused!r}"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_voice_popover_anchors_cleanly_at_idle_and_when_dictate_hidden_at_80x24() -> None:
    """Important 2: Voice popover anchors cleanly at (220, 50) idle AND when Dictate ▾ is hidden at 80x24."""
    from tldw_chatbook.UI.Console_Modules.action_popovers import (
        open_voice_popover_from_status,
        toggle_status_overflow_popover,
    )

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    # 1) Idle status at (220, 50): activating Slot 4 voice flag anchors right and restores cleanly
    async with css_host.run_test(size=(220, 50)) as pilot:
        console = await _settled_console(css_host, pilot)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)
        chips.sync_voice_flags(
            auto_speak_enabled=True,
            auto_speak_paused=False,
            hands_free_active=False,
            hands_free_starting=False,
        )
        await pilot.pause(0.1)

        line = chips.query_one("#console-status-text", ConsoleStatusText)
        open_voice_popover_from_status(console)
        await pilot.pause(0.1)

        voice_pop = console.query_one("#console-voice-popover", ConsoleActionPopover)
        assert voice_pop.is_open is True
        assert voice_pop.region.x > 0, voice_pop.region
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert voice_pop.is_open is False
        assert css_host.focused is line

    # 2) Narrow (80, 24) with Dictate ▾ hidden (e.g. active run) and flags folded into +N ▾
    _app2, host2 = _ready_host()
    css_host2 = _CssConsoleHarness(host2.app_instance)
    async with css_host2.run_test(size=(80, 24)) as pilot:
        console = await _settled_console(css_host2, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        chips = console.query_one("#console-status-chips", ConsoleStatusChips)
        # Raw CLI at 80x24 hides Dictate ▾ while folded Slot 4 voice flag sits in +N ▾
        for key, char in (
            ("exclamation_mark", "!"),
            ("space", " "),
            ("g", "g"),
            ("i", "i"),
            ("t", "t"),
        ):
            composer.handle_console_key(
                SimpleNamespace(
                    key=key,
                    character=char,
                    is_printable=True,
                    stop=lambda: None,
                    prevent_default=lambda: None,
                )
            )
        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
            send_label="Send",
        )
        await pilot.pause(0.1)
        chips.sync_voice_flags(
            auto_speak_enabled=True,
            auto_speak_paused=False,
            hands_free_active=True,
            hands_free_starting=False,
        )
        chips.sync_state(
            ConsoleControlState.from_values(
                provider="anthropic",
                model="claude-sonnet-4-6",
                character="Research Guide",
                staged_source_count=3,
                tool_count=5,
                system_prompt_set=True,
            )
        )
        await pilot.pause(0.05)
        dict_trig = composer.query_one("#console-dictation-menu-trigger", Button)
        assert dict_trig.styles.display == "none"

        toggle_status_overflow_popover(console)
        await pilot.pause(0.1)
        overflow = console.query_one("#console-status-overflow-popover", ConsoleActionPopover)
        assert overflow.is_open is True
        voice_btn = overflow.query_one("#console-overflow-flag-voice-auto-speak", Button)
        voice_btn.press()
        await pilot.pause(0.1)

        voice_pop = console.query_one("#console-voice-popover", ConsoleActionPopover)
        line = chips.query_one("#console-status-text", ConsoleStatusText)
        assert voice_pop.is_open is True
        assert voice_pop.region.x > 0, f"Anchored at left edge {voice_pop.region}"
        assert voice_pop.region.right == line.region.right or voice_pop.region.x == 80 - voice_pop.region.width, (
            voice_pop.region,
            line.region,
        )
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert voice_pop.is_open is False
        assert css_host2.focused is line


@pytest.mark.asyncio
async def test_status_cost_unavailable_never_falsifies_zero_and_overflow_escapes_markup() -> None:
    """Qodo thread 3 & Must-fix 8: unavailable spend never renders '$0.00' and overflow flag buttons keep literal markup."""
    from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
    from tldw_chatbook.UI.Console_Modules.status_row import build_four_slot_status_segments
    from tldw_chatbook.Widgets.Console.console_action_popover import (
        ConsoleStatusOverflowPopover,
    )

    state = ConsoleControlState(
        provider_label="Provider: OpenAI",
        model_label="Model: gpt-4.1",
        rag_label="Library: Auto off · Agent blocked",
        system_prompt_label="System: default",
        assistant_label="Assistant: General",
        sources_label="Sources: 0",
        tools_label="Tools: —",
        approvals_label="Approvals: 0 pending",
        sources_active=False,
        tools_active=False,
        approvals_active=False,
    )
    unavailable_cost = ConsoleCostState(
        label="Cost: unavailable",
        compact_label="Cost: unavailable",
        tooltip="Pricing unavailable",
        cold=False,
        alert=False,
    )
    res = build_four_slot_status_segments(
        state,
        usable_width=130,
        cost_state=unavailable_cost,
        next_send_estimate="—",
    )
    cost_seg = next(seg for seg in res.segments if seg.name == "cost")
    assert "$0.00" not in cost_seg.label
    assert "unavailable" in cost_seg.label

    class _OverflowHost(App):
        def compose(self):
            yield ConsoleStatusOverflowPopover()

    app = _OverflowHost()
    async with app.run_test(size=(80, 24)) as pilot:
        pop = app.query_one(ConsoleStatusOverflowPopover)
        pop.sync_flags([("assistant", "Assistant: [bold red]evil[/]")])
        await pilot.pause()
        btn = pop.query_one("#console-overflow-flag-assistant", Button)
        assert "[bold red]evil[/]" in str(btn.label)
        # Re-syncing flags via refresh(recompose=True) must not raise DuplicateIds
        pop.sync_flags([("assistant", "Assistant: [green]safe[/]"), ("scope", "Scope: 2")])
        await pilot.pause()
        btn2 = pop.query_one("#console-overflow-flag-assistant", Button)
        assert "[green]safe[/]" in str(btn2.label)
