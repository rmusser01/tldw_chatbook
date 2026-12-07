import pytest

# The harness mounts the real ChatScreen/config chain; per-test env redirect
# trips the config-participant admission (sibling strip suites' opt-in).
pytestmark = pytest.mark.bootstrap_profile
import time
from unittest.mock import AsyncMock, Mock
from textual.app import ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from textual.containers import Vertical
from textual.widgets import Static

from Tests.UI.app_factory import persist_seeded_config, run_on_host
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.console_rail_section_helpers import _wait_for_console_quiet
from Tests.UI.test_console_internals_decomposition import (
    _build_bound_mcp_test_app,
    _open_console_inspector,
)
from Tests.UI.test_console_native_chat_flow import (
    ConsoleNavigationHarness,
    _ReadyResolutionGateway,
    _sync_console_control_bar_now,
)

from tldw_chatbook.Chat.console_chat_models import ConsoleRunState, ConsoleRunStatus
from tldw_chatbook.Chat.console_display_state import (
    CONSOLE_INSPECTOR_NO_APPROVAL_REASON,
    ConsoleBlockedReason,
    ConsoleControlState,
    build_console_disabled_reason,
)
from tldw_chatbook.Chat.console_onboarding_state import (
    ConsoleSetupCardState,
    ConsoleSetupStep,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Screens.chat_screen import (
    CONSOLE_FOCUS_TARGETS_BY_PANE,
    CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL,
    ChatScreen,
)
from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState
from tldw_chatbook.UI.Workbench.workbench_widgets import WorkbenchActionRequested
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ApprovalSummary
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    build_composer_menu_entries,
)
from tldw_chatbook.Widgets.Console.console_control_bar import _summary_line
from tldw_chatbook.Widgets.Console.console_setup_modal import ConsoleSetupModal
from tldw_chatbook.Widgets.Console.console_status_chips import (
    ConsoleStatusChips,
    ConsoleStatusText,
)
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript
from tldw_chatbook.Widgets.Console.console_workbench_state import (
    build_console_workbench_state,
)


class ConsoleHarness(ConsolidatedCSSApp):
    def __init__(self, app_instance):
        super().__init__()
        self.app_instance = app_instance

    async def on_mount(self) -> None:
        run_on_host(self.app_instance, self)
        await self.push_screen(ChatScreen(self.app_instance))


class _CountingReadyResolutionGateway(_ReadyResolutionGateway):
    def __init__(self) -> None:
        self.resolve_calls = 0

    async def resolve_for_send(self, selection):
        self.resolve_calls += 1
        return await super().resolve_for_send(selection)


class _UnavailableResolutionGateway(_ReadyResolutionGateway):
    # 3e618d7119: the mounted Console reads the gateway's cached context
    # window while composing; only the send resolution is unavailable here.
    async def resolve_for_send(self, _selection):
        raise RuntimeError("provider unavailable")


class ConsoleFooterHarness(ConsolidatedCSSApp):
    """Composes an `AppFooterStatus` directly on the App's own default
    screen, exactly like `TldwCli._create_main_ui_widgets` does in the real
    app (id="app-footer-status"). Task-264: `ChatScreen` (via
    `BaseAppScreen.compose()`) now mounts its OWN `AppFooterStatus` too, and
    `ChatScreen._register_console_footer_shortcuts()` resolves that
    screen-owned instance via `self.query_one(AppFooterStatus)` -- so this
    harness's default-screen widget is only kept around to prove the
    registration does NOT land there (see the assertions below)."""

    def __init__(self, app_instance):
        super().__init__()
        self.app_instance = app_instance

    def compose(self) -> ComposeResult:
        yield AppFooterStatus(id="app-footer-status")

    async def on_mount(self) -> None:
        run_on_host(self.app_instance, self)
        await self.push_screen(ChatScreen(self.app_instance))


class EmptyTranscriptActionHarness(ConsolidatedCSSApp):
    def __init__(self):
        super().__init__()
        self.workbench_actions: list[str] = []

    def compose(self) -> ComposeResult:
        yield ConsoleTranscript(id="console-native-transcript")

    def on_workbench_action_requested(self, event: WorkbenchActionRequested) -> None:
        event.stop()
        self.workbench_actions.append(event.action_id)


class SetupModalActionHarness(ConsolidatedCSSApp):
    def __init__(self, state: ConsoleSetupCardState):
        super().__init__()
        self._state = state
        self.workbench_actions: list[str] = []

    def compose(self) -> ComposeResult:
        yield ConsoleSetupModal(id="console-setup-modal")

    async def on_mount(self) -> None:
        self.query_one("#console-setup-modal", ConsoleSetupModal).sync_card_state(
            self._state,
            action_label="Configure API",
            action_tooltip="Open provider settings.",
        )

    def on_workbench_action_requested(self, event: WorkbenchActionRequested) -> None:
        event.stop()
        self.workbench_actions.append(event.action_id)


def _configure_native_ready_console(app, model: str = "local-model") -> None:
    app.app_config = {
        "chat_defaults": {"provider": "llama_cpp", "model": model},
        "api_settings": {
            "llama_cpp": {
                "api_url": "http://127.0.0.1:9099",
                "model": model,
            },
        },
    }
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = model


async def _wait_until(pilot, predicate, what: str, timeout: float = 10.0) -> None:
    """Poll ``predicate`` between pauses; fail naming ``what`` after ``timeout``."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {what}")
        await pilot.pause(0.02)


def _approval_card_displayed(console) -> bool:
    return any(_is_displayed(card) for card in console.query("#chat-approval-card"))


async def _stage_pending_tool_card(console, pilot) -> None:
    """Stage one legacy tool-approval card once Console startup is quiet.

    Staged while startup work is still owed (attach reconcile, control-bar
    replay, credential poll), the card was wiped: the runtime's attach
    projects its empty decision head through `_set_console_pending_decision`,
    which writes `pending_approval=None` (TASK-41959 review).
    """
    await _wait_for_console_quiet(pilot, console)
    console.set_task_resume_state(
        TaskResumeState(
            pending_approval={
                "calls": [
                    {
                        "llm_name": "mcp__srv__auth",
                        "server_label": "Srv",
                        "tool_name": "auth",
                        "arguments": {},
                    }
                ],
                "timeout_seconds": 30.0,
            }
        )
    )
    await _wait_until(
        pilot, lambda: _approval_card_displayed(console), "the approval card to display"
    )


def _is_displayed(widget) -> bool:
    current = widget
    while current is not None:
        if current.display is False or current.styles.display == "none":
            return False
        current = getattr(current, "parent", None)
    return True


def _visible_workbench_focus_ids(console: ChatScreen) -> set[str]:
    visible: set[str] = set()
    for pane_id, target_ids in CONSOLE_FOCUS_TARGETS_BY_PANE.items():
        pane = console.query_one(f"#{pane_id}")
        if not _is_displayed(pane):
            continue
        for widget_id in target_ids:
            widget = console.query_one(f"#{widget_id}")
            if _is_displayed(widget):
                visible.add(widget_id)
                break
    return visible


def _widget_text(widget) -> str:
    label = getattr(widget, "label", None)
    if label is not None:
        plain_label = getattr(label, "plain", None)
        return str(plain_label if plain_label is not None else label)
    if getattr(widget, "id", "") == "console-transcript-empty-state":
        child_text = [
            _widget_text(child)
            for child in widget.walk_children()
            if _is_displayed(child)
        ]
        return " ".join(part for part in child_text if part)
    renderable = getattr(widget, "renderable", "")
    plain = getattr(renderable, "plain", None)
    text = str(plain if plain is not None else renderable)
    if text:
        return text
    return ""


def _children_in_display_order(widget) -> list[str]:
    ids: list[str] = []
    for child in widget.walk_children():
        child_id = getattr(child, "id", None)
        if child_id:
            ids.append(child_id)
    return ids


def _style_scalar_value(value) -> float:
    return float(getattr(value, "value", value))


def _control_state() -> ConsoleControlState:
    return ConsoleControlState(
        provider_label="Provider: llama.cpp",
        model_label="Model: local-model",
        assistant_label="Assistant: General",
        rag_label="RAG: off",
        sources_label="Sources: 0",
        tools_label="Tools: 0",
        approvals_label="Approvals: 0",
    )


def test_prompt_improvement_has_no_top_bar_or_always_visible_composer_entry() -> None:
    import inspect

    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar
    from tldw_chatbook.Widgets.Console.console_control_bar import ConsoleControlBar

    control_source = inspect.getsource(ConsoleControlBar.compose)
    composer_source = inspect.getsource(ConsoleComposerBar.compose)
    assert "Prompt" not in control_source
    assert "Improve current draft" not in composer_source
    assert "console-prompts-improve" not in composer_source
    assert "console-prompt-improvement-recovery" in composer_source


def test_console_control_summary_contains_one_persona_assistant_identity() -> None:
    state = ConsoleControlState.from_values(
        provider="llama_cpp",
        model="local-model",
        assistant_kind="persona",
        assistant_name="Guide",
        assistant_id="persona-7",
    )

    summary = _summary_line(state)

    assert "Persona: Guide" in summary
    assert summary.count("Persona: Guide") == 1
    assert "As:" not in summary


@pytest.mark.asyncio
async def test_console_workbench_header_is_the_visible_destination_identity():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        # The DestinationHeader is the visible Console identity header; the
        # mode strip and command strip remain hidden parity seams, and the
        # legacy #console-title/#console-purpose compat statics stay hidden.
        header = console.query_one("#console-workbench-header")
        assert _is_displayed(header)
        assert "Console" in _widget_text(
            console.query_one("#workbench-header-title", Static)
        )
        assert _widget_text(console.query_one("#workbench-header-subtitle", Static))
        assert _widget_text(console.query_one("#workbench-header-status", Static))
        assert not _is_displayed(console.query_one("#console-workbench-mode-strip"))
        assert not _is_displayed(console.query_one("#console-workbench-command-strip"))
        assert not _is_displayed(console.query_one("#console-title"))
        assert _is_displayed(console.query_one("#console-control-bar"))


@pytest.mark.asyncio
async def test_console_has_one_canonical_visible_state_action_strip():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        assert not _is_displayed(console.query_one("#console-workbench-mode-strip"))
        assert not _is_displayed(console.query_one("#console-workbench-command-strip"))
        control_bar = console.query_one("#console-control-bar")
        assert _is_displayed(control_bar)

        action_text = " ".join(
            _widget_text(child)
            for child in control_bar.walk_children()
            if _is_displayed(child)
        )
        assert action_text.count("Chat settings…") == 1
        assert action_text.count("Hooks") == 1
        assert "⚓" not in action_text
        assert action_text.count("Search Library") == 1
        # Pills moved out of the control bar into their own strip.
        assert "Provider:" not in action_text
        chips = console.query_one("#console-status-chips")
        chip_text = " ".join(
            _widget_text(child)
            for child in chips.walk_children()
            if _is_displayed(child)
        )
        assert chip_text.count("Provider:") == 1
        assert chip_text.count("Model:") == 1


@pytest.mark.asyncio
async def test_console_status_chips_sit_above_composer_by_default():
    """task-17652 owner ruling: the status row tops the composer cluster.

    Default position "above": the chips render directly under the workspace
    grid and ABOVE the staged-evidence/prompt-queue/composer cluster, which
    stays contiguous down to the footer (the shelf-adjacency pin in
    test_console_prompt_queue still holds against the composer).
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(150, 44)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-chips")
        chips = console.query_one("#console-status-chips")
        grid = console.query_one("#console-workspace-grid")
        composer = console.query_one("#console-native-composer")
        assert chips.region.y >= grid.region.y + grid.region.height
        assert chips.region.y + chips.region.height <= composer.region.y
        assert _is_displayed(chips)


@pytest.mark.asyncio
async def test_console_status_chips_position_below_setting():
    """`[console] status_chips_position = "below"` restores the bottom row.

    The pre-task-17652 order (TASK-15704): chips close the shell below the
    composer, annotating the whole surface from underneath.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.app_config.setdefault("console", {})["status_chips_position"] = "below"
    host = ConsoleHarness(app)
    async with host.run_test(size=(150, 44)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-chips")
        chips = console.query_one("#console-status-chips")
        grid = console.query_one("#console-workspace-grid")
        composer = console.query_one("#console-native-composer")
        assert chips.region.y >= grid.region.y + grid.region.height
        assert composer.region.y + composer.region.height <= chips.region.y
        assert _is_displayed(chips)


@pytest.mark.asyncio
async def test_apply_status_chips_position_moves_mounted_strip():
    """task-17652: a cached Console applies a changed position without recompose.

    ChatScreen survives navigation, so a Settings change must move the
    mounted strip in place (this is what on_screen_resume calls).
    """
    from tldw_chatbook.UI.Console_Modules.status_row import (
        apply_status_chips_position,
    )

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(150, 44)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-chips")
        chips = console.query_one("#console-status-chips")
        composer = console.query_one("#console-native-composer")
        assert chips.region.y + chips.region.height <= composer.region.y

        app.app_config.setdefault("console", {})["status_chips_position"] = "below"
        assert apply_status_chips_position(console) is True
        await pilot.pause()
        assert composer.region.y + composer.region.height <= chips.region.y

        app.app_config["console"]["status_chips_position"] = "above"
        assert apply_status_chips_position(console) is True
        await pilot.pause()
        assert chips.region.y + chips.region.height <= composer.region.y


@pytest.mark.asyncio
async def test_console_control_bar_renders_visible_state_chips():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        control_bar = console.query_one("#console-control-bar")
        assert _is_displayed(control_bar)

        # TASK-35160: the readiness chips are segments of one text line now;
        # the per-chip selector list becomes the segment contract.
        strip = console.query_one("#console-status-chips", ConsoleStatusChips)
        line = strip.query_one("#console-status-text", ConsoleStatusText)
        for name in ("provider", "model", "assistant", "sources", "approvals"):
            assert strip.segment_visible(name), name
        assert _is_displayed(line)

        # TX-04 (TASK-2154.12): the tools segment HIDES at a zero tool count
        # instead of showing the "not loaded" lazy-loading placeholder.
        assert not strip.segment_visible("tools")

        # ConsoleStatusText.update() takes a markup string (c5ceca1247), so
        # read the rendered line.
        line_text = str(line.render())
        assert line_text.count("Provider:") == 1
        assert line_text.count("Model:") == 1
        assert line_text.count("Assistant:") == 1
        assert strip.segment_text("assistant") == "Assistant: General"
        assert not console.query("#console-character-chip")
        assert not console.query("#console-persona-chip")
        # TASK-35160 follow-up: the Library policy readout LEFT the line --
        # it lives behind the composer menu's "Library access..." entry,
        # which opens the same policy editor the segment click used to.
        assert "Library" not in line_text
        assert "Library access…" in [
            entry.label for entry in build_composer_menu_entries()
        ]
        assert line_text.count("Sources:") == 1
        assert line_text.count("Approvals:") == 1


@pytest.mark.asyncio
async def test_console_counter_chips_dim_when_zero():
    app = _build_test_app()
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")
        # TASK-35160: the counter chips' dim/alert classes are the segments'
        # dim/alert fields now; the zero-count tools segment is OFF the line
        # (TX-04) and its segment state carries the same low emphasis.
        strip = console.query_one("#console-status-chips", ConsoleStatusChips)
        segments = {segment.name: segment for segment in strip._build_segments()}
        for name in ("sources", "tools", "approvals"):
            assert segments[name].dim is True, name
            assert segments[name].alert is False, name
        assert segments["provider"].dim is False


@pytest.mark.asyncio
async def test_console_status_line_is_focusable_and_never_caps_the_model_label():
    """TASK-35160 successor of the chips' focus/ellipsis contract: the strip
    is one focusable line, and the full model label renders uncapped -- the
    chip era's 22-cell cap with a focus reveal is gone (overflow scrolls).
    """
    long_model = "very-long-local-model-name-for-ellipsis"
    app = _build_test_app()
    _configure_native_ready_console(app, model=long_model)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-status-text")

        strip = console.query_one("#console-status-chips", ConsoleStatusChips)
        line = strip.query_one("#console-status-text", ConsoleStatusText)
        assert line.can_focus
        line.focus()
        await pilot.pause()
        assert line.has_focus
        # No ellipsis cap to lift: the full label is on the line.
        assert long_model in strip.segment_text("model")
        # Per-chip tooltips (which carried the full label) are gone; the one
        # line tooltip teaches the strip interaction.
        assert str(line.tooltip)


@pytest.mark.asyncio
async def test_console_approvals_chip_activation_focuses_the_decision_not_submit():
    """TASK-1845: the chip must NOT land the keyboard on the commit control.

    This test previously asserted focus on `#approval-submit`, which made the
    documented keyboard route jump-to-card + Enter -- one keystroke from
    granting a tool access to a call the user had not read. Rows are pre-armed
    to `approve_once` (correct: a blank Select breaks `allow_blank=False`), so
    the fix was to move the FOCUS target, not the default.

    TASK-41959: a2fcbe61bc (#3036) moved that target again, from the row's
    decision Select (now hidden behind More options) to the card's neutral
    request summary, `ChatApprovalCard.first_focus_widget_id`'s
    ``approval-request-summary``, where Enter does nothing.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-control-bar")

        # Bounded waits, not fixed pauses: in a whole-file `-n 4` run the
        # 0.1 s pauses left focus on the status line (TASK-41959).
        await _stage_pending_tool_card(console, pilot)

        # TASK-35160: focus the status line, walk its segment cursor to the
        # approvals segment, activate with Space (the chip's focus+Space).
        line = console.query_one("#console-status-text", ConsoleStatusText)
        line.focus()
        await pilot.pause()
        for _ in range(len(line.segment_spans)):
            if line.segment_spans[line._cursor][0] == "approvals":
                break
            await pilot.press("right")
        assert line.segment_spans[line._cursor][0] == "approvals"
        await pilot.press("space")
        await _wait_until(
            pilot, lambda: host.focused is not line, "focus to leave the status line"
        )

        focused = host.focused
        assert getattr(focused, "id", None) != "approval-submit", (
            "focus landed on the commit control: Enter would approve an unread call"
        )
        assert isinstance(focused, ApprovalSummary), (
            f"expected the card's neutral request summary, got {focused!r}"
        )
        assert focused.id == "approval-request-summary"


@pytest.mark.asyncio
async def test_console_approvals_chip_activation_without_pending_approval_notifies():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-control-bar")

        host.notify = Mock()
        # TASK-35160: focus the line, walk the cursor to the approvals
        # segment, activate with Enter (the chip's focus+Enter).
        line = console.query_one("#console-status-text", ConsoleStatusText)
        line.focus()
        await pilot.pause()
        for _ in range(len(line.segment_spans)):
            if line.segment_spans[line._cursor][0] == "approvals":
                break
            await pilot.press("right")
        assert line.segment_spans[line._cursor][0] == "approvals"
        await pilot.press("enter")
        await pilot.pause(0.1)

        host.notify.assert_called_once()
        assert CONSOLE_INSPECTOR_NO_APPROVAL_REASON in host.notify.call_args.args[0]
        assert getattr(host.focused, "id", None) != "approval-submit"


@pytest.mark.asyncio
async def test_console_control_bar_exposes_compact_visible_actions():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        for selector in (
            "#console-control-new-tab",
            "#console-control-settings",
            "#console-control-attach-context",
            "#console-control-run-library-rag",
            "#console-control-help",
        ):
            action = console.query_one(selector)
            assert _is_displayed(action), selector
        # Save Chatbook left the top strip (user request 2026-08-01): it was
        # disabled at rest for most sessions, spending an always-visible
        # slot on an almost-always-inert control. The ☰ composer menu and
        # the Inspector's Artifacts row are the surviving surfaces.
        assert not list(console.query("#console-control-save-chatbook"))
        assert console.query_one("#console-control-settings").disabled is False
        assert console.query_one("#console-control-attach-context").disabled is False
        assert console.query_one("#console-control-run-library-rag").disabled is False
        assert console.query_one("#console-control-help").disabled is False
        assert not console.query("#console-control-prompts")


def test_prompts_does_not_add_a_standalone_composer_or_top_action() -> None:
    """Prompts belongs only to the existing composer hamburger menu."""
    import inspect

    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar

    source = inspect.getsource(ConsoleComposerBar.compose)
    assert 'id="console-prompts"' not in source
    assert 'id="console-composer-prompts"' not in source

    state = build_console_workbench_state(control_state=_control_state())
    assert "prompts" not in {action.id for action in state.actions}


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 40), (100, 30), (80, 24)])
async def test_composer_menu_opens_current_draft_directly_in_recommended_review(
    size: tuple[int, int],
) -> None:
    """A draft reaches Improve without crossing the Prompt Library first.

    This catches a regression that collapses the two destinations back into
    one generic Prompts row, reintroduces Browse as the initial modal mode, or
    leaves keyboard users on an equally weighted Auto action.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    gateway = _CountingReadyResolutionGateway()
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=size) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        composer = console.query_one("#console-native-composer")
        composer.load_draft("Explain the trade-off clearly.")

        await console._open_console_composer_menu()
        await pilot.pause()
        menu = host.screen_stack[-1]
        direct = list(menu.query("#console-composer-menu-improve-current-draft"))
        browse = list(menu.query("#console-composer-menu-prompts"))

        assert len(direct) == 1
        assert str(direct[0].label) == "Improve current draft…"
        assert len(browse) == 1
        # 7970fbcada: the Prompts row also manages this chat's mix-ins and
        # names their count.
        assert str(browse[0].label) == "Prompts · 0 mix-ins…"

        direct[0].press()
        await pilot.pause()
        await pilot.pause()

        modal = host.screen_stack[-1]
        assert modal.state.mode == "improve"
        assert (
            modal.query_one("#console-prompts-current-user").text
            == "Explain the trade-off clearly."
        )
        review = modal.query_one("#console-prompts-review-improve")
        assert str(review.label) == "Analyze and user review (Recommended)"
        assert review.disabled is False
        assert host.focused is review
        assert gateway.resolve_calls == 0
        scroll = modal.query_one("#console-prompts-improve-scroll")
        assert scroll.region.contains_region(review.region)
        auto = modal.query_one("#console-prompts-auto-improve")
        structured = modal.query_one("#console-prompts-structured-recipe")
        for action in (auto, review, structured):
            assert action.region.width > 0 and action.region.height > 0
            assert scroll.region.contains_region(action.region)
        assert auto.region.bottom <= review.region.y
        assert review.region.bottom <= structured.region.y


@pytest.mark.asyncio
async def test_direct_improve_keeps_provider_recovery_when_review_is_unavailable() -> (
    None
):
    """Direct entry must not strand users beside disabled model actions."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = _UnavailableResolutionGateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        console.query_one("#console-native-composer").load_draft("Improve me.")
        recovery = AsyncMock()
        console._open_console_provider_recovery = recovery

        await console._open_console_composer_menu()
        await pilot.pause()
        host.screen_stack[-1].query_one(
            "#console-composer-menu-improve-current-draft"
        ).press()
        await pilot.pause()
        await pilot.pause()

        modal = host.screen_stack[-1]
        review = modal.query_one("#console-prompts-review-improve")
        assert review.disabled is False
        review.press()
        for _ in range(10):
            await pilot.pause()
            if list(modal.query("#console-prompts-configure-provider")):
                break
        review = modal.query_one("#console-prompts-review-improve")
        assert review.disabled is True
        configure = list(modal.query("#console-prompts-configure-provider"))
        assert len(configure) == 1
        assert configure[0].disabled is False
        assert host.focused is configure[0]

        configure[0].press()
        await pilot.pause()
        recovery.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_prompts_provider_recovery_uses_existing_console_settings_seam() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        recovery = AsyncMock()
        console._open_console_provider_recovery = recovery
        console._console_provider_blocker_copy = lambda *, settings_readiness=None: (
            "No active provider or model is configured."
        )

        console._open_console_prompts_modal()
        await pilot.pause()
        modal = host.screen_stack[-1]
        configure = modal.query_one("#console-prompts-configure-provider")
        configure.focus()
        await pilot.pause()
        assert host.focused is configure

        configure.press()
        await pilot.pause()

        recovery.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_saved_recipe_open_library_uses_existing_prompt_deep_link() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        opened = console._prompts._open_saved_console_recipe_in_library("local", "77")
        await pilot.pause()

    assert opened is True
    assert len(host.navigation_messages) == 1
    navigation = host.navigation_messages[0]
    assert navigation.screen_name == "library"
    assert navigation.screen_context == {
        "mode": "prompts",
        "open_source_type": "prompt",
        "open_source_id": "77",
    }


@pytest.mark.asyncio
async def test_saved_recipe_open_library_rejects_unsupported_identity() -> None:
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        opened = console._prompts._open_saved_console_recipe_in_library(
            "server", "recipe-server-77"
        )
        await pilot.pause()

    assert opened is False
    assert host.navigation_messages == []


@pytest.mark.asyncio
async def test_console_left_rail_keeps_session_and_moves_staged_context_out():
    """Task-400: staged sources render in the Inspector, not the left rail.

    task-16480: widened from 120x40 to 140x42 -- 6476d84f0 (compact rail
    focus) made the width-aware rail reveal deliberately close the left
    rail at 120 columns (its own resize-reflow tests encode that), so the
    rail-contract assertions now run at a width where the rail is present.
    The contract itself (rail keeps Conversations; staged context lives in
    the Inspector) is unchanged.
    """
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        rail = console.query_one("#console-left-rail")
        visible_text = " ".join(
            _widget_text(child)
            for child in rail.walk_children()
            if _is_displayed(child)
        )

        assert "Conversations" in visible_text
        assert "Chat 1" in visible_text
        assert "Stage sources from Library" not in visible_text
        assert not list(rail.query("#console-staged-context-tray"))

        # Project-instruction status is the one-line Inspector preamble;
        # staged context starts the scroll body below pinned authority and
        # the task-9 Environment/Tasks sections.
        tray = console.query_one("#console-staged-context-tray")
        project_status = console.query_one("#console-project-instruction-status")
        inspector_rail = console.query_one("#console-right-rail")
        rail_body = console.query_one("#console-inspector-rail-body")
        assert tuple(child.id for child in inspector_rail.children) == (
            "console-inspector-rail-header",
            "console-project-instruction-status",
            "console-send-authority-summary",
            "console-inspector-rail-body",
            "console-inspector-outer-scroll-hint",
        )
        assert project_status.parent is inspector_rail
        assert tray.parent is rail_body
        children = list(rail_body.children)
        # task-9: Environment and Tasks sections are mounted first now,
        # ahead of the staged-context tray.
        assert children[0].id == "console-environment-section"
        assert children[1].id == "console-tasks-section"
        assert children[2] is tray
        readiness = console.query_one("#console-live-work-source-readiness")
        live_work_section = console.query_one("#console-live-work-section")
        assert live_work_section in readiness.ancestors
        assert children.index(tray) < children.index(live_work_section)


@pytest.mark.asyncio
async def test_console_inspector_prioritizes_actionable_status_before_secondary_groups():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.console_tool_count = 1
    app.console_chatbook_artifact_available = True
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        # TASK-41959: since 55f86c9538 (#2953) a mounted Console counts the
        # controller's pending rounds plus a legacy tool card;
        # `app.console_pending_approval_count` is only the no-controller
        # fallback. So stage a real pending card, and open the Inspector:
        # TASK-37000 holds a closed rail's rebuild for its opening.
        await _stage_pending_tool_card(console, pilot)
        await _open_console_inspector(console, pilot)
        await _wait_until(
            pilot,
            lambda: _approval_card_displayed(console),
            "the approval card to survive the rail opening",
        )
        # Staging a card refreshes only the task cards; nothing re-projects
        # the Inspector from it. Without this sync, Review approval never
        # enabled within 10 s, on head or on dev.
        console._sync_console_rail_and_controls()
        await _wait_until(
            pilot,
            lambda: (
                not console.query_one("#console-inspector-review-approval").disabled
            ),
            "Review approval to enable",
        )

        inspector = console.query_one("#console-run-inspector-state")
        ordered_ids = _children_in_display_order(inspector)

        run_recipe_index = ordered_ids.index("console-inspector-run-recipe")
        approval_action_index = ordered_ids.index("console-inspector-review-approval")
        save_action_index = ordered_ids.index("console-inspector-save-chatbook")
        first_secondary_heading_index = ordered_ids.index(
            "console-inspector-selected-conversation-heading"
        )

        assert run_recipe_index < approval_action_index < first_secondary_heading_index
        # TASK-1843 removed `console-inspector-review-tool-call`: it gated on
        # a counter nothing ever assigned, so it was permanently disabled
        # while permanently claiming a reason, and its handler was a notify()
        # stub. It must stay gone rather than be re-added as a stub.
        assert "console-inspector-review-tool-call" not in ordered_ids
        assert run_recipe_index < save_action_index < first_secondary_heading_index
        assert "console-inspector-run-status-summary" not in ordered_ids
        assert console.query_one("#console-inspector-review-approval").disabled is False
        assert console.query_one("#console-inspector-save-chatbook").disabled is False


@pytest.mark.asyncio
async def test_console_blocked_inspector_explains_impact_and_next_action():
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        # TASK-41959: d5e1a26ab3 (TASK-23197, #2233) stopped the 118-128
        # column auto-open while the Context rail is open, so at 120 columns
        # the Inspector stays closed until the user opens it.
        await _open_console_inspector(console, pilot)

        inspector = console.query_one("#console-run-inspector-state")
        visible_text = " ".join(
            _widget_text(child)
            for child in inspector.walk_children()
            if _is_displayed(child)
        )
        assert "Blocked" in visible_text
        assert "Send is blocked" in visible_text
        # TASK-2154.7 (FR-05): the provider blocker (missing API key) is the
        # first incomplete step now, so the next action is the provider fix.
        assert "Set up provider" in visible_text


@pytest.mark.asyncio
async def test_console_ready_inspector_shows_run_recipe_and_operational_groups():
    # TASK-41308: a ready Console has a bound MCP store; the factory's own data
    # folder leaves it unbound, and its "MCP: off" row would lift Tools above
    # More. The Inspector rail opens on request, so open it before reading.
    app = _build_bound_mcp_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        await _open_console_inspector(console, pilot)

        inspector = console.query_one("#console-run-inspector-state")
        text = " ".join(
            _widget_text(child)
            for child in inspector.walk_children()
            if _is_displayed(child)
        )
        assert "Run recipe" in text
        # TASK-24610: the run inspector's retrieval-status row is "Retrieval".
        # "Sources" is the staged-context tray, the pinned authority row and
        # the status chip -- none of which live inside this widget.
        assert "Retrieval" in text
        assert "More" in text
        assert "Tools" not in text
        assert "Approvals" not in text
        assert "Artifacts" not in text

        more_body = inspector.query_one("#console-inspector-more-body")
        for owner in ("tools", "approvals", "artifacts"):
            heading = inspector.query_one(f"#console-inspector-{owner}-heading")
            assert more_body in heading.ancestors

        more_toggle = inspector.query_one("#console-inspector-more-toggle")
        more_toggle.focus()
        await pilot.press("enter")
        text = " ".join(
            _widget_text(child)
            for child in inspector.walk_children()
            if _is_displayed(child)
        )
        assert "Tools" in text
        assert "Approvals" in text
        assert "Artifacts" in text


@pytest.mark.asyncio
async def test_console_composer_keeps_primary_actions_and_setup_card_recovery_visible():
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        composer = console.query_one("#console-native-composer")
        assert _is_displayed(composer)
        assert _is_displayed(console.query_one("#console-send-message"))
        assert not _is_displayed(console.query_one("#console-stop-generation"))
        # Attach and Save Chatbook moved behind the ☰ menu; the menu
        # button is what must be reachable from the composer now.
        assert _is_displayed(console.query_one("#console-composer-menu"))
        assert not _is_displayed(console.query_one("#console-composer-recovery"))
        # The shared Workbench recovery banner must stay hidden — the blocking
        # setup modal owns first-run recovery guidance now.
        assert not _is_displayed(console.query_one("#workbench-recovery-callout"))
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert _is_displayed(modal)
        card_action = console.query_one("#console-setup-modal-action")
        assert _is_displayed(card_action)
        # TASK-2154.7 (FR-05): the action matches the first incomplete step —
        # with the provider missing an API key that is the provider fix.
        assert "Set up provider" in _widget_text(card_action)
        visible_draft = console.query_one("#console-command-visible-text")
        assert visible_draft.region.width >= 32


@pytest.mark.asyncio
async def test_console_composer_keeps_disabled_reason_outside_input_row():
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        reason = console.query_one("#console-send-disabled-reason")
        visible_draft = console.query_one("#console-command-visible-text")
        actions = console.query_one("#console-composer-actions")
        send = console.query_one("#console-send-message")

        # TASK-2154.6 (FR-04): the reason strip now RENDERS while setup
        # blocks -- but still outside the input row's budget: it sits on the
        # same single row between the 1fr draft (which yields the cells) and
        # the fixed-width actions row, never adding height or overlapping
        # either neighbor.
        # TASK-2154.12: with an empty OpenAI key the real blocker is the
        # missing API key, and the strip now says so (it used to mis-name
        # "choose a model" by matching "model" inside "Providers & Models").
        assert _is_displayed(reason)
        assert reason.renderable.plain == (
            "Send blocked — add an API key to continue ›"
        )
        assert reason.region.height <= 1
        assert reason.region.y == send.region.y
        assert visible_draft.region.width >= 20
        assert actions.region.y == send.region.y
        assert visible_draft.region.x < actions.region.x
        assert visible_draft.region.x + visible_draft.region.width <= reason.region.x
        assert reason.region.x + reason.region.width <= actions.region.x + 1
        assert "api key" in (send.tooltip or "").lower()
        assert "nowrap" in str(reason.styles.text_wrap)


@pytest.mark.asyncio
async def test_console_empty_transcript_exposes_beginner_activation_actions():
    app = _build_test_app()
    # Arrange "no provider selected at all" -- the state this test names.
    # It used to come free from the old empty test config; the real one
    # (task-15270) ships `[chat_defaults] provider = "OpenAI"`, which is a
    # DIFFERENT branch of `_console_provider_recovery_action` ("Set up
    # provider": chosen provider, missing key).
    app.app_config.setdefault("chat_defaults", {})["provider"] = ""
    # TASK-33001.5: an untouched chat follows the SAVED defaults, so the seed
    # must be on disk too, not only in the in-memory snapshot.
    persist_seeded_config(app, "chat_defaults")
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        # Setup-incomplete consoles show the numbered setup card on the blocking
        # modal, not in the transcript. Attach/Run-RAG stay reachable on the
        # control bar (never on the modal).
        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert _is_displayed(modal)
        assert (
            _widget_text(console.query_one("#console-setup-modal-title"))
            == "Get started"
        )
        assert "Pick a model" in _widget_text(
            console.query_one("#console-setup-step-2")
        )
        assert "Send your first message" in _widget_text(
            console.query_one("#console-setup-step-3")
        )
        # TASK-2154.7 (FR-05): with no provider selected at all, the action is
        # the provider step, not the model step.
        assert "Choose provider" in _widget_text(
            console.query_one("#console-setup-modal-action")
        )
        # The modal carries no attach/RAG affordances; those stay on the control bar.
        assert not list(console.query("#console-empty-attach-context"))
        assert not list(console.query("#console-empty-run-library-rag"))
        assert _is_displayed(console.query_one("#console-control-attach-context"))
        assert _is_displayed(console.query_one("#console-control-run-library-rag"))


@pytest.mark.asyncio
async def test_console_ready_empty_transcript_exposes_activation_panel_copy():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        empty_panel = console.query_one("#console-transcript-empty-state")
        assert isinstance(empty_panel, Vertical)
        assert _is_displayed(empty_panel)
        # Ready state shows one ready line and hides the setup card + action row.
        assert _widget_text(console.query_one("#console-empty-body")) == (
            # TASK-34100.5 AC#11: the arrival line names what setup connected.
            "Setup complete — llama.cpp · local-model. "
            "Ready · not tested — type a message to begin."
        )
        assert not list(console.query("#console-empty-title"))
        assert not list(console.query("#console-empty-action-row"))


@pytest.mark.asyncio
async def test_console_empty_transcript_setup_action_opens_settings():
    # TASK-2154.7 (FR-05): with the provider missing an API key, the card's
    # action is the provider fix and routes to the app Settings screen.
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        await _wait_for_selector(console, pilot, "#console-setup-modal-action")

        await pilot.click("#console-setup-modal-action")
        await pilot.pause()

    assert [
        message.screen_name
        for message in host.navigation_messages
        if isinstance(message, NavigateToScreen)
    ] == ["settings"]


@pytest.mark.asyncio
async def test_console_ready_empty_transcript_omits_setup_action_row():
    # A ready Console no longer surfaces the empty-state choose-model action;
    # the spec routes ready users straight to typing (no setup action row).
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        await _wait_for_selector(console, pilot, "#console-transcript-empty-state")

        assert not list(console.query("#console-empty-action-row"))
        assert not list(console.query("#console-empty-choose-model"))
        assert _widget_text(console.query_one("#console-empty-body")) == (
            # TASK-34100.5 AC#11: the arrival line names what setup connected.
            "Setup complete — llama.cpp · local-model. "
            "Ready · not tested — type a message to begin."
        )


@pytest.mark.asyncio
async def test_console_setup_modal_action_posts_provider_recovery_message():
    app = SetupModalActionHarness(
        ConsoleSetupCardState(
            mode="card",
            steps=(ConsoleSetupStep(state="active", label="Add an API key"),),
        )
    )

    async with app.run_test(size=(80, 24)) as pilot:
        modal = app.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.display is True
        await pilot.click("#console-setup-modal-action")
        await pilot.pause()

        assert app.workbench_actions == ["provider-recovery"]


@pytest.mark.asyncio
async def test_console_transcript_empty_state_renders_ready_activation_copy():
    app = EmptyTranscriptActionHarness()

    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one("#console-native-transcript", ConsoleTranscript)

        transcript.sync_empty_state(
            ConsoleSetupCardState(
                mode="ready_line",
                body_copy="Type in Composer, attach sources, or run Library RAG before sending.",
            )
        )
        await pilot.pause()

        assert _widget_text(app.query_one("#console-empty-body")) == (
            "Type in Composer, attach sources, or run Library RAG before sending."
        )


# NOTE: The static ``_console_empty_transcript_copy`` / blocked-copy adapters were
# removed with the setup-card rewire; their setup-blocker mapping now lives in
# ``build_console_setup_card_state`` and is covered by
# ``Tests/Chat/test_console_onboarding_state.py``.


# 939dee8dc2 (#2365): the label no longer parses the blocker sentence. A
# provider-specific label arrives as ``provider_action_label`` from readiness
# (see the next tests); the sentence alone only chooses between these two.
@pytest.mark.parametrize(
    ("blocker_copy", "expected_label", "expected_tooltip"),
    (
        *(
            (
                blocker,
                "Review settings",
                "Review Console provider settings before sending",
            )
            for blocker in (
                "Provider setup needed: choose a model",
                "Provider setup needed: choose a provider",
                "Provider setup needed: API key missing for OpenAI",
                "Provider setup needed: save the endpoint in settings",
                "Provider setup needed: verify local runtime",
            )
        ),
        (
            "",
            "Choose model",
            "Choose the provider and model for this Console session.",
        ),
    ),
)
def test_console_empty_recovery_action_copy_matches_setup_blocker(
    blocker_copy: str,
    expected_label: str,
    expected_tooltip: str,
):
    assert ChatScreen._console_empty_recovery_action_copy(blocker_copy) == (
        expected_label,
        expected_tooltip,
    )


@pytest.mark.asyncio
async def test_console_empty_transcript_provider_recovery_label_matches_setup_blocker(
    monkeypatch,
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": "gpt-4.1-2025-04-14"},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = "gpt-4.1-2025-04-14"
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        action = console.query_one("#console-setup-modal-action")
        assert _widget_text(action) == CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL
        assert (
            str(action.tooltip or "") == "Configure OpenAI API and API key in Settings"
        )


def test_console_empty_recovery_action_keeps_provider_label_with_empty_tooltip():
    assert ChatScreen._console_empty_recovery_action_copy(
        "Provider setup needed: API key missing for OpenAI",
        provider_action_label="Localized recovery label",
        provider_action_tooltip="",
    ) == ("Localized recovery label", "")


def test_console_workbench_state_exposes_core_actions_visibly():
    state = build_console_workbench_state(
        control_state=_control_state(),
        provider_blocker_copy="",
        can_send=True,
        can_stop=False,
    )

    actions = {action.id: action for action in state.actions}
    action_labels = {action.label for action in state.actions}

    assert {
        "Chat settings…",
        "Hooks",
        "Context rail",
        "Search Library",
        "Help",
    } <= action_labels
    assert "Settings" not in action_labels
    assert "⚓" not in "".join(action_labels)
    # Save as Chatbook is deliberately absent: it left the top strip for the
    # ☰ composer menu and the Inspector's Artifacts row.
    assert "Save as Chatbook" not in action_labels
    assert tuple(actions) == (
        "new-tab",
        "settings",
        "hooks",
        "attach-context",
        "run-library-rag",
        "send",
        "stop",
        "help",
    )
    assert actions["send"].disabled is False
    assert actions["send"].primary is True
    assert actions["stop"].disabled is True
    assert state.route_id == "chat"
    assert state.density == "normal"
    assert state.header.title == "Console"
    assert tuple(mode.id for mode in state.modes) == (
        "provider",
        "model",
        "assistant",
        "rag",
        "sources",
        "tools",
        "approvals",
    )
    assert tuple(mode.label for mode in state.modes).count("Assistant: General") == 1
    assert tuple(pane.id for pane in state.panes) == (
        "context",
        "transcript",
        "inspector",
        "composer",
    )
    assert state.recovery is None


def test_console_workbench_state_hooks_count_and_workspace_header_subtitle():
    """TASK-45500.9 (F-03/F-24): Hooks uses readable text and header surfaces workspace posture."""
    state = build_console_workbench_state(
        control_state=_control_state(),
        hook_attention=3,
        workspace_label="Workspace: Alpha",
        authority_label="Authority: local",
    )
    actions = {action.id: action for action in state.actions}
    assert actions["settings"].label == "Chat settings…"
    assert actions["hooks"].label == "Hooks 3"
    assert "⚓" not in actions["hooks"].label
    assert state.header.subtitle == "— Workspace: Alpha · Authority: local"


def test_console_workbench_state_hides_recovery_banner_when_provider_blocked():
    """The setup card + composer own first-run guidance now (Phase 2 spec
    section 2); the shared Workbench recovery banner must stay absent even
    while a provider blocker keeps Send disabled."""
    state = build_console_workbench_state(
        control_state=ConsoleControlState(
            provider_label="Provider: OpenAI",
            model_label="Model: --",
            assistant_label="Assistant: General",
            rag_label="RAG: off",
            sources_label="Sources: 0",
            tools_label="Tools: 0",
            approvals_label="Approvals: 0",
        ),
        provider_blocker_copy="Provider setup needed: choose a model",
        provider_action_label="Choose model",
        can_send=False,
        can_stop=False,
    )

    assert state.recovery is None
    assert state.header.status == "blocked"

    modes = {mode.id: mode for mode in state.modes}
    assert modes["provider"].status == "blocked"
    assert modes["model"].status == "blocked"


def test_console_workbench_state_never_resurfaces_recovery_for_named_setup_action():
    """A blocker copy that names a specific recovery action (e.g. "Choose
    model") must still not leak into a duplicate workbench recovery banner;
    that copy belongs to the setup card and composer disabled-reason only."""
    state = build_console_workbench_state(
        control_state=_control_state(),
        provider_blocker_copy="Provider setup needed: choose a model",
        provider_action_label="Choose model",
        can_send=False,
    )

    assert state.recovery is None
    assert state.header.status == "blocked"


def test_console_disabled_reason_copy_prefers_setup_blocker():
    reason = build_console_disabled_reason(
        action_id="send",
        has_draft=False,
        send_blocked=True,
        setup_blocked_reason=ConsoleBlockedReason(
            "Choose a model in Chat settings before sending.", code="model_missing"
        ),
    )

    assert reason == "Send blocked — choose a model to continue"


#: TASK-33621.11: the strip follows the blocker CODE the reason carries (the
#: sentence each code ships with is ``console_setup_blocked_reason``'s). The
#: substring table this replaced named the wrong blocker whenever a sentence
#: changed (TASK-2154.12: "model" in "Providers & Models" read "choose a
#: model"); Tests/Chat/test_console_readiness_codes.py drives each real
#: readiness blocker through it.
@pytest.mark.parametrize(
    ("setup_blocked_reason", "expected_reason"),
    (
        (
            ConsoleBlockedReason(
                "Choose a provider in Chat settings before sending.",
                code="provider_missing",
            ),
            "Send blocked — choose a provider to continue",
        ),
        (
            ConsoleBlockedReason(
                "Add API key in Settings > Providers & Models before sending.",
                code="credential_missing",
            ),
            "Send blocked — add an API key to continue",
        ),
        (
            ConsoleBlockedReason(
                "Save provider endpoint in Chat settings before sending.",
                code="endpoint_not_saved",
            ),
            "Send blocked — save the endpoint to continue",
        ),
        (
            ConsoleBlockedReason(
                "Finish provider setup before sending.", code="endpoint_invalid"
            ),
            "Send blocked — finish provider setup to continue",
        ),
        # TASK-33005.7: a rejected key is never "add an API key".
        (
            ConsoleBlockedReason(
                "API key rejected. Update it in Settings > Providers & Models.",
                code="credential_rejected",
            ),
            "Send blocked — key rejected; update the API key",
        ),
        # An uncoded sentence names no blocker, whatever its words say.
        (
            "Add API key in Settings > Providers & Models before sending.",
            "Send blocked — finish provider setup to continue",
        ),
    ),
)
def test_console_disabled_reason_copy_maps_setup_blockers(
    setup_blocked_reason, expected_reason
):
    for has_draft in (False, True):
        reason = build_console_disabled_reason(
            action_id="send",
            has_draft=has_draft,
            send_blocked=True,
            setup_blocked_reason=setup_blocked_reason,
        )

        assert reason == expected_reason


def test_console_disabled_reason_names_queue_state_never_provider_setup():
    """TASK-33620.4: the prompt queue's Preparing / Queue-full refusal has its
    own slot. It used to ride ``setup_blocked_reason`` and fall through to
    "finish provider setup" -- mid-run, as the setup-wizard link."""
    for queue_copy in (
        "Queue opens once this turn is accepted",
        "Wait for the current run to finish",
        "Queue full — manage it to make room",
    ):
        for has_draft in (False, True):
            reason = build_console_disabled_reason(
                action_id="send",
                has_draft=has_draft,
                send_blocked=True,
                queue_blocked_reason=queue_copy,
            )
            assert reason == queue_copy
            assert "provider setup" not in reason.lower()
    # A genuine setup blocker still outranks the queue's wait.
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            setup_blocked_reason=ConsoleBlockedReason(
                "Add API key in Settings > Providers & Models before sending.",
                code="credential_missing",
            ),
            queue_blocked_reason="Queue opens once this turn is accepted",
        )
        == "Send blocked — add an API key to continue"
    )
    # And a sub-agent wake still names itself over the queue's Preparing.
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=False,
            send_blocked=True,
            wake_turn_active=True,
            queue_blocked_reason="Queue opens once this turn is accepted",
        )
        == "Send blocked — delivering a sub-agent result"
    )


def test_console_disabled_reason_keeps_the_run_hold_under_the_preparing_label():
    """TASK-33620.4 on top of TASK-33625.1's label-keyed copy: a regenerate /
    continue / agent wake holds the slot labelled "Preparing..." with no
    prompt chain, so the strip names the run it waits on -- never the queue
    that only opens for a pre-acceptance prompt turn."""
    from tldw_chatbook.Chat.console_display_state import (
        QUEUE_REASON_PREPARING,
        QUEUE_REASON_RUN_HOLD,
        SEND_LABEL_PREPARING,
    )

    def preparing(queue_copy: str) -> str:
        return build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            queue_blocked_reason=queue_copy,
            send_label=SEND_LABEL_PREPARING,
        )

    assert preparing(QUEUE_REASON_RUN_HOLD) == "Wait for the current run to finish"
    assert preparing(QUEUE_REASON_PREPARING) == "Queue opens once this turn is accepted"
    # Any other Preparing tooltip keeps TASK-33625.1's queue-state copy.
    assert preparing("Wait for this turn to be accepted.") == QUEUE_REASON_PREPARING


def test_console_disabled_reason_copy_handles_draft_and_ready_states():
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=False,
            send_blocked=False,
        )
        == "Send disabled: type a message"
    )
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=False,
        )
        == ""
    )


def test_console_workbench_state_disables_send_when_provider_is_blocked():
    state = build_console_workbench_state(
        control_state=_control_state(),
        provider_blocker_copy="Provider setup needed: choose a model",
        can_send=True,
        can_stop=True,
        density="compact",
    )

    actions = {action.id: action for action in state.actions}

    assert state.density == "compact"
    assert state.header.status == "blocked"
    assert actions["send"].disabled is True
    assert actions["send"].primary is False
    assert actions["stop"].disabled is False


@pytest.mark.asyncio
async def test_console_core_controls_are_visible_without_command_palette():
    app = _build_test_app()
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        assert not _is_displayed(console.query_one("#console-workbench-command-strip"))
        for selector in (
            "#console-control-settings",
            "#console-control-attach-context",
            "#console-control-run-library-rag",
            "#console-control-help",
            "#console-native-composer",
        ):
            widget = console.query_one(selector)
            assert _is_displayed(widget), selector


@pytest.mark.asyncio
async def test_console_setup_card_carries_blocked_send_guidance_instead_of_banner():
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        # The shared Workbench recovery banner must stay hidden while the
        # setup card and the composer's Send tooltip carry the "blocked"
        # guidance instead (Phase 2 spec, section 2).
        recovery = console.query_one("#workbench-recovery-callout")
        assert not _is_displayed(recovery)
        setup_card = console.query_one("#console-transcript-empty-state")
        assert _is_displayed(setup_card)
        send_button = console.query_one("#console-send-message")
        assert "model" in (send_button.tooltip or "").lower()


@pytest.mark.asyncio
async def test_console_setup_card_provider_action_is_visible_and_primary_recovery():
    # TASK-2154.7 (FR-05): with the provider missing an API key, the primary
    # recovery action is the provider fix, not the model picker.
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        recovery = console.query_one("#workbench-recovery-callout")
        assert not _is_displayed(recovery)
        action = console.query_one("#console-setup-modal-action")
        assert _is_displayed(action)
        assert str(action.label) == CONSOLE_PROVIDER_CONFIGURE_API_KEY_LABEL
        assert action.disabled is False


@pytest.mark.asyncio
async def test_console_setup_card_recovery_action_button_is_visible_and_actionable():
    # TASK-2154.7 (FR-05): the action now resolves the provider blocker first,
    # so clicking it routes to the app Settings screen.
    app = _build_test_app()
    app.app_config = {
        "chat_defaults": {"provider": "OpenAI", "model": ""},
        "api_settings": {"openai": {"api_key": ""}},
    }
    app.chat_api_provider_value = "OpenAI"
    app.chat_api_model_value = ""
    host = ConsoleNavigationHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        await _wait_for_selector(console, pilot, "#console-setup-modal-action")

        assert not _is_displayed(console.query_one("#workbench-recovery-callout"))
        action = console.query_one("#console-setup-modal-action")
        assert _is_displayed(action)
        assert not action.disabled
        await pilot.click("#console-setup-modal-action")
        await pilot.pause()

    assert [
        message.screen_name
        for message in host.navigation_messages
        if isinstance(message, NavigateToScreen)
    ] == ["settings"]


@pytest.mark.asyncio
async def test_console_workbench_send_action_enables_after_typing_draft():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-send-message")

        assert not _is_displayed(console.query_one("#console-workbench-command-strip"))
        send_action = console.query_one("#console-send-message")
        assert _is_displayed(send_action)
        assert send_action.has_class("console-send-ready") is False

        await pilot.press("h")
        await pilot.pause()

        send_action = console.query_one("#console-send-message")
        assert _is_displayed(send_action)
        assert send_action.has_class("console-send-ready") is True


@pytest.mark.asyncio
async def test_console_workbench_send_action_disables_during_active_run():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-send-message")
        await _wait_for_selector(console, pilot, "#console-stop-generation")

        await pilot.press("h")
        await pilot.pause()

        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(
                ConsoleRunStatus.STREAMING,
                "Streaming response.",
            )
        )
        await _sync_console_control_bar_now(console)
        await pilot.pause()

        assert not _is_displayed(console.query_one("#console-workbench-command-strip"))
        send_action = console.query_one("#console-send-message")
        stop_action = console.query_one("#console-stop-generation")
        assert _is_displayed(send_action)
        assert _is_displayed(stop_action)
        assert send_action.has_class("console-send-ready") is False
        assert send_action.has_class("console-send-blocked") is True
        assert stop_action.has_class("console-stop-active") is True


@pytest.mark.asyncio
async def test_console_workbench_state_provider_ready_but_send_still_blocked_mid_run():
    """task-32345: `_console_provider_blocker_copy`'s active-run narrowing
    changes `provider_status` (now "ready" for a healthy active run, not a
    misleading "blocked") but must NOT change `send_available` -- that stays
    gated by `run_allows_send` (`run_state.is_send_allowed`), independent of
    the blocker copy, exactly as the sibling test above (real CSS classes)
    already pins for the Send button.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-send-message")

        await pilot.press("h")
        await pilot.pause()

        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
        )

        control_state = console._build_console_control_state(None)
        workbench = console._build_console_workbench_state(control_state)

        provider_mode = next(m for m in workbench.modes if m.id == "provider")
        send_action = next(a for a in workbench.actions if a.id == "send")

        # Ready, not "blocked" -- a run in flight is not a provider gap.
        assert provider_mode.status == "ready"
        # Still unavailable -- gated by run state, not by the (now empty)
        # blocker copy.
        assert send_action.disabled is True
        assert send_action.primary is False


@pytest.mark.asyncio
async def test_setup_modal_stays_non_blocking_mid_run_regardless_of_blocker_copy():
    """task-32345: `_sync_console_transcript_guidance`'s use of the blocker
    copy is confirmed a non-issue mid-run -- `ConsoleSetupModal.is_blocking`
    reads only `card_state.mode`, which `build_console_setup_card_state`
    forces to "quiet" once the transcript has a message (`has_messages`),
    and a run cannot become active before its own turn's user message is
    persisted. The modal was never blocking here before this task's change
    either; this pins that it still isn't.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-send-message")

        await pilot.press("h")
        await pilot.pause()
        console.query_one("#console-send-message").press()
        await pilot.pause()

        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
        )
        console._sync_console_transcript_guidance()
        await pilot.pause()

        modal = console.query_one("#console-setup-modal", ConsoleSetupModal)
        assert modal.is_blocking is False


@pytest.mark.asyncio
async def test_console_active_stream_sync_skips_unchanged_chrome_and_inspector(
    monkeypatch,
):
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        controller = console._ensure_console_chat_controller()
        controller._set_run_state(
            ConsoleRunState(
                ConsoleRunStatus.STREAMING,
                "Streaming response.",
            )
        )
        control_state = console._build_console_control_state(
            console._pending_console_launch_context
        )
        console._last_console_control_state = control_state
        console._last_console_workbench_state = console._build_console_workbench_state(
            control_state
        )
        console._last_console_rail_state = console._current_console_rail_state()

        workbench_syncs = 0
        inspector_refreshes = 0

        def count_workbench_sync(*_args, **_kwargs):
            nonlocal workbench_syncs
            workbench_syncs += 1

        inspector = console.query_one("#console-run-inspector-state")

        def count_inspector_refresh(*_args, **_kwargs):
            nonlocal inspector_refreshes
            inspector_refreshes += 1

        monkeypatch.setattr(
            console, "_sync_console_workbench_state", count_workbench_sync
        )
        monkeypatch.setattr(inspector, "refresh", count_inspector_refresh)

        for _ in range(5):
            await _sync_console_control_bar_now(console)
        await pilot.pause()

        assert workbench_syncs == 0
        assert inspector_refreshes == 0


@pytest.mark.asyncio
async def test_console_f6_cycles_visible_workbench_panes():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        visible_focus_ids = _visible_workbench_focus_ids(console)
        assert "console-native-transcript" in visible_focus_ids
        assert "console-native-composer" in visible_focus_ids

        await pilot.press("f6")
        await pilot.pause()
        first_focus = pilot.app.focused
        assert first_focus is not None
        assert first_focus.id in visible_focus_ids

        await pilot.press("f6")
        await pilot.pause()
        second_focus = pilot.app.focused
        assert second_focus is not None
        assert second_focus.id in visible_focus_ids
        assert second_focus.id != first_focus.id


@pytest.mark.asyncio
async def test_console_f6_from_session_tab_strip_advances_from_transcript_pane():
    """F6 / Shift+F6 from the session tab strip continue from the transcript.

    TASK-44917: the strip sits in the transcript's Tab region
    (``#console-transcript-region``) but outside every F6 pane, so the pane
    lookup answered "not in a pane" and both keys restarted the cycle -- F6
    at the context rail, Shift+F6 at the composer -- instead of moving on
    from the pane the strip belongs to. The expected landings are measured
    from the transcript itself, so the test does not hard-code which rails
    happen to be open at this size.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        await _wait_for_console_quiet(pilot, console)

        strip = console.query_one("#console-native-tab-strip")
        strip_stops = [
            widget
            for widget in console.focus_chain
            if console._is_descendant_or_self(widget, strip)
        ]
        assert strip_stops, "the session tab strip has no focusable widget"
        transcript = console.query_one("#console-native-transcript")

        async def landing(start, key: str):
            start.focus()
            await pilot.pause()
            assert pilot.app.focused is start
            await pilot.press(key)
            await pilot.pause()
            focused = pilot.app.focused
            assert focused is not None
            return focused.id, console._console_workbench_focus_id_for_widget(focused)

        after_transcript = await landing(transcript, "f6")
        before_transcript = await landing(transcript, "shift+f6")
        # Guard the guard: from the transcript both keys must land somewhere
        # a restart would not, or this test could not see the defect.
        assert after_transcript[1] not in (None, "console-left-rail")
        assert before_transcript[1] not in (None, "console-native-composer")

        landings = {
            repr(stop): (await landing(stop, "f6"), await landing(stop, "shift+f6"))
            for stop in strip_stops
        }
        assert landings == {
            repr(stop): (after_transcript, before_transcript) for stop in strip_stops
        }, "F6 / Shift+F6 from the tab strip did not move on from the transcript"
        for stop in strip_stops:
            assert (
                console._console_workbench_focus_id_for_widget(stop)
                == "console-transcript-surface"
            ), f"{stop!r} is not in the transcript pane"


@pytest.mark.asyncio
async def test_console_route_switch_restores_workbench_focus():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        console.query_one("#console-native-composer").focus()
        await pilot.pause()
        assert pilot.app.focused is not None
        assert pilot.app.focused.id == "console-native-composer"

        await console.remove()
        await pilot.pause()
        await host.push_screen(ChatScreen(app))
        await pilot.pause()

        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        visible_focus_ids = _visible_workbench_focus_ids(console)
        assert pilot.app.focused is not None
        assert pilot.app.focused.id in visible_focus_ids


@pytest.mark.asyncio
async def test_console_f1_help_lists_visible_actions():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        await pilot.press("f1")
        await pilot.pause()

        panel = host.screen.query_one("#workbench-help-panel")
        assert _is_displayed(panel)
        body = str(host.screen.query_one("#workbench-help-body").renderable)
        assert "Settings" in body
        assert "Context rail" in body
        assert "Search Library" in body
        assert "F6" in body
        assert "next pane" in body
        assert "Ctrl+P" in body


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_console_registers_footer_workbench_shortcuts():
    # TASK-15512: the real-app mount reads config through the guarded loader;
    # under the per-test sandbox that trips the config-participant admission
    # (RecoveryRequired("raw_source_selection_changed")). Keep the
    # collection-time profile (TASK-32873 per-node enrollment).
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleFooterHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        # task-264: the registration lands on the SCREEN's own footer, not
        # the harness's default-screen stand-in.
        footer = console.query_one(AppFooterStatus)

        # task-2860: CONSOLE_WORKBENCH_SHORTCUTS advertises F6/F1/Ctrl+P
        # itself (with Console-specific labels -- "next pane", "help",
        # "palette"), so those now render verbatim instead of being
        # silently dropped in favour of the generic global copies; the one
        # reserved key Console does NOT cover (Ctrl+Q) still gets its
        # generic global hint.
        assert footer.shortcut_text == (
            # task-15512: "/ queue" was added by 14cc326e4 (visible prompt
            # queue); the shortcut genuinely does both now.
            # Trace is the canonical Console label; `y` launches the ledger.
            # TASK-45500.9 (F-11): prepend Ctrl+Shift+F only while Focus Mode
            # is active (so it never pushes primary shortcuts off narrow
            # footers when Focus Mode is off); append it when off.
            "F6 next pane | F1 help | "
            # TASK-33004.7: the two model surfaces follow F1, as in mockup (a).
            "Alt+M switch model | Ctrl+O chat settings | "
            # TASK-24604: Alt+I sits before the palette hint. The Inspect
            # rail ships CLOSED and F6 could not reach it, so the footer is
            # where its accelerator has to be taught -- an accelerator only
            # the source mentions is not a discoverable one.
            # task-32277: Alt+A follows immediately after, same reasoning --
            # the approval card had no key binding at all before this.
            "Ctrl+K switch session | Ctrl+T new "
            # TASK-32320's Alt+C was missing here (red on dev before 33004.7).
            "tab | Alt+I inspect | Alt+A approval | Alt+C context rail | "
            # Y trace belongs only to the transcript's active footer.
            "Ctrl+P palette | Enter send / queue | "
            # Review reports, like Trace, is advertised in transcript mode.
            "Shift+F6 previous pane | Ctrl+Shift+F focus | Ctrl+Q quit"
        )
        app.focus_mode = True
        console._apply_focus_chrome()
        assert footer.shortcut_text.startswith("Ctrl+Shift+F exit focus | ")
        app.focus_mode = False
        console._apply_focus_chrome()

        await console.remove()
        await pilot.pause()

        # task-264: the context dies WITH the screen -- its footer is
        # detached from the DOM along with it (Textual's `is_mounted` flag
        # is stale after removal; `parent is None` is the reliable signal),
        # so no stale console hints can leak to another surface. The
        # harness's default-screen stand-in (never registered against)
        # keeps the default shortcuts.
        assert footer.parent is None
        assert (
            host.query_one(AppFooterStatus).shortcut_text
            == AppFooterStatus.DEFAULT_SHORTCUT_TEXT
        )


@pytest.mark.asyncio
async def test_console_shell_uses_configured_workbench_density():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.app_config.setdefault("appearance", {})["ui_density"] = "compact"
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        shell = console.query_one("#console-shell")
        assert shell.has_class("density-compact")
        assert not shell.has_class("density-normal")


@pytest.mark.asyncio
async def test_console_shell_uses_normal_workbench_density_by_default():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        shell = console.query_one("#console-shell")
        assert shell.has_class("density-normal")
        assert not shell.has_class("density-compact")


@pytest.mark.asyncio
async def test_console_shell_uses_legacy_density_setting_fallback():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.app_config.setdefault("appearance", {})["density"] = "compact"
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        shell = console.query_one("#console-shell")
        assert shell.has_class("density-compact")
        assert not shell.has_class("density-normal")


@pytest.mark.asyncio
async def test_console_shell_invalid_workbench_density_falls_back_to_normal():
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.app_config.setdefault("appearance", {})["ui_density"] = "spacious"
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")

        shell = console.query_one("#console-shell")
        assert shell.has_class("density-normal")
        assert not shell.has_class("density-compact")


@pytest.mark.asyncio
async def test_console_header_carries_inline_class_and_dash_subtitle():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workbench-header")
        header = console.query_one("#console-workbench-header")
        assert header.has_class("console-header-inline")
        assert (
            _widget_text(console.query_one("#workbench-header-title")).strip()
            == "Console"
        )
        subtitle = _widget_text(console.query_one("#workbench-header-subtitle"))
        assert subtitle.lstrip().startswith("—")
        assert "Workspace: Default" in subtitle
        assert "Local file tools: Private scratch" in subtitle


@pytest.mark.asyncio
async def test_console_header_inline_css_renders_single_row():
    from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader
    from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchHeaderState

    class _HeaderApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield DestinationHeader(
                WorkbenchHeaderState(
                    title="Console",
                    subtitle="— Chat, source handoffs, live runs, and control actions.",
                    status="ready",
                ),
                id="console-workbench-header",
                classes="workbench-header console-header-inline",
            )

    app = _HeaderApp()
    async with app.run_test(size=(120, 10)) as pilot:
        await pilot.pause()
        await pilot.pause()
        header = app.query_one("#console-workbench-header")
        assert header.region.height == 1
        subtitle = app.query_one("#workbench-header-subtitle")
        status = app.query_one("#workbench-header-status")
        assert status.region.y == subtitle.region.y
        assert status.region.x >= subtitle.region.x + subtitle.region.width


@pytest.mark.asyncio
async def test_console_header_inline_subtitle_ellipsizes_when_narrow():
    from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader
    from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchHeaderState

    class _NarrowHeaderApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield DestinationHeader(
                WorkbenchHeaderState(
                    title="Console",
                    subtitle="— Chat, source handoffs, live runs, and control actions.",
                    status="ready",
                ),
                id="console-workbench-header",
                classes="workbench-header console-header-inline",
            )

    widths = {}
    for label, cols in (("wide", 120), ("narrow", 60)):
        app = _NarrowHeaderApp()
        async with app.run_test(size=(cols, 10)) as pilot:
            await pilot.pause()
            await pilot.pause()
            header = app.query_one("#console-workbench-header")
            subtitle = app.query_one("#workbench-header-subtitle")
            status = app.query_one("#workbench-header-status")
            assert header.region.height == 1, label
            widths[label] = subtitle.region.width
            # Ready badge stays flush to the header's right padding edge
            # (padding: 0 1) at every width.
            assert status.region.x + status.region.width == cols - 1, label
    # The subtitle genuinely shrinks as the terminal narrows.
    assert widths["narrow"] < widths["wide"]


@pytest.mark.asyncio
async def test_console_header_inline_subtitle_visible_in_compact_density():
    """The inline header stays one row at any density AND keeps the subtitle:
    the shared `.density-compact .workbench-header-subtitle { display: none }`
    hid it to save a row in the old stacked header, but the inline header is a
    single row regardless, so the id+class rule restores the subtitle to use
    the horizontal space."""
    from tldw_chatbook.UI.Workbench.workbench_widgets import DestinationHeader
    from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchHeaderState

    class _CompactHeaderApp(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            # The density class is applied to an ancestor (#console-shell); mirror
            # that so `.density-compact .workbench-header-subtitle` would match.
            with Vertical(classes="density-compact"):
                yield DestinationHeader(
                    WorkbenchHeaderState(
                        title="Console",
                        subtitle="— Chat, source handoffs, live runs, and control actions.",
                        status="ready",
                    ),
                    id="console-workbench-header",
                    classes="workbench-header console-header-inline",
                )

    app = _CompactHeaderApp()
    async with app.run_test(size=(120, 10)) as pilot:
        await pilot.pause()
        await pilot.pause()
        header = app.query_one("#console-workbench-header")
        subtitle = app.query_one("#workbench-header-subtitle")
        assert header.region.height == 1
        assert subtitle.display is True
        assert subtitle.region.width > 0


@pytest.mark.asyncio
async def test_console_f6_reaches_collapsed_left_rail_handle_task_45500_2():
    """TASK-45500.2 (F-04): collapsing the left rail keeps it reachable via F6."""
    from textual.widgets import Button

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        console.query_one("#console-context-rail-collapse", Button).press()
        await pilot.pause()
        await pilot.pause()

        left_handle = console.query_one("#console-context-rail-handle")
        assert left_handle.display is True
        assert left_handle.can_focus is True

        seen_ids: list[str | None] = []
        for _ in range(6):
            await pilot.press("f6")
            await pilot.pause()
            seen_ids.append(getattr(pilot.app.focused, "id", None))
        assert "console-context-rail-handle" in seen_ids


@pytest.mark.asyncio
async def test_console_alt_a_routes_to_background_tab_approval_task_45500_1():
    """TASK-45500.1 (F-13): Alt+A switches to a background tab awaiting approval."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        store = console._ensure_console_chat_store()
        controller = console._ensure_console_chat_controller()
        bg_session = store.create_session(title="Waiting tab", activate=False)
        assert store.active_session_id != bg_session.id

        activated: list[str] = []

        async def _fake_activate(session_id: str) -> None:
            activated.append(session_id)
            store.switch_session(session_id)

        controller.has_pending_approval_round = (  # type: ignore[method-assign]
            lambda sid: sid == bg_session.id
        )
        console._session._activate_native_console_session = _fake_activate  # type: ignore[method-assign]

        # Default (allow_background_switch=False, used by tab clicks) must NOT
        # hijack focus away to another tab.
        assert console._route_console_pending_approval_focus(notify_missing=False) is False
        await pilot.pause()
        assert activated == []

        # Alt+A explicitly enables background-tab switching.
        console.action_review_pending_approval()
        await pilot.pause()
        await pilot.pause()

        assert activated == [bg_session.id]


@pytest.mark.asyncio
async def test_console_approval_background_switch_does_not_recurse_without_card():
    """Post-switch routing with no displayed card must not recurse or re-spawn workers."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-shell")
        store = console._ensure_console_chat_store()
        controller = console._ensure_console_chat_controller()
        bg_one = store.create_session(title="Waiting 1", activate=False)
        bg_two = store.create_session(title="Waiting 2", activate=False)

        activated: list[str] = []
        worker_calls: list[dict[str, object]] = []
        route_calls: list[tuple[bool, bool]] = []
        original_run_worker = console.run_worker
        original_route = console._route_console_pending_approval_focus

        async def _fake_activate(session_id: str) -> None:
            activated.append(session_id)
            store.switch_session(session_id)

        def _spy_run_worker(work, **kwargs):
            worker_calls.append(kwargs)
            return original_run_worker(work, **kwargs)

        def _spy_route(
            *, notify_missing: bool = True, allow_background_switch: bool = False
        ) -> bool:
            route_calls.append((notify_missing, allow_background_switch))
            return original_route(
                notify_missing=notify_missing,
                allow_background_switch=allow_background_switch,
            )

        controller.has_pending_approval_round = (  # type: ignore[method-assign]
            lambda sid: sid in {bg_one.id, bg_two.id}
        )
        console._session._activate_native_console_session = _fake_activate  # type: ignore[method-assign]
        console.run_worker = _spy_run_worker  # type: ignore[method-assign]
        console._route_console_pending_approval_focus = _spy_route  # type: ignore[method-assign]

        routed = console._route_console_pending_approval_focus(
            notify_missing=False, allow_background_switch=True
        )
        await pilot.pause()
        await pilot.pause()

        assert routed is True
        assert activated == [bg_one.id]
        approval_workers = [
            kw for kw in worker_calls if kw.get("group") == "console-approval-route"
        ]
        assert approval_workers == [
            {"exclusive": True, "group": "console-approval-route"}
        ]
        assert route_calls == [(False, True), (False, False)]


def test_console_terminal_esc_after_release_focuses_return_not_pty_task_45500_3():
    """TASK-45500.3 (F-05): Esc after Ctrl+] focuses Return instead of re-trapping PTY."""
    from types import SimpleNamespace

    focused_ids: list[str] = []

    class _FakeReturn:
        def focus(self) -> None:
            focused_ids.append("console-terminal-return")

    retrap_calls: list[bool] = []
    screen = ChatScreen.__new__(ChatScreen)
    screen._console_terminal_open = True
    screen._console_setup_modal_blocking = lambda: False  # type: ignore[method-assign]
    screen._dismiss_console_command_popup = lambda: False  # type: ignore[method-assign]
    screen._dismiss_console_conversation_action_menus = lambda: False  # type: ignore[method-assign]
    screen._focus_open_console_terminal = lambda: retrap_calls.append(True)  # type: ignore[method-assign]
    screen.query_one = lambda selector, *_a, **_kw: (  # type: ignore[method-assign]
        _FakeReturn() if selector == "#console-terminal-return" else None
    )
    fake_app = SimpleNamespace(
        focused=SimpleNamespace(id="console-terminal-viewport", input_focused=False)
    )
    object.__setattr__(screen, "_app", fake_app)
    type(screen).app = property(lambda self: self._app)  # type: ignore[assignment]
    try:
        ChatScreen.action_focus_console_composer_home(screen)
    finally:
        delattr(type(screen), "app")

    assert focused_ids == ["console-terminal-return"]
    assert retrap_calls == []


@pytest.mark.asyncio
async def test_focus_mode_collapses_open_rails_and_restores_on_exit():
    """PR #4030 review C2: Focus Mode collapses open rails/handles via inline display and restores on exit."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.focus_mode = False
    host = ConsoleHarness(app)
    async with host.run_test(size=(180, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-left-rail")
        await _wait_for_console_quiet(pilot, console)
        console._set_console_rail_preference(left_open=True, right_open=True)
        await pilot.pause(0.05)

        left_rail = console.query_one("#console-left-rail")
        right_rail = console.query_one("#console-right-rail")
        left_handle = console.query_one("#console-context-rail-handle")
        right_handle = console.query_one("#console-inspector-rail-handle")
        assert left_rail.display is True and left_rail.styles.display == "block"
        assert right_rail.display is True and right_rail.styles.display == "block"

        left_rail.focus()
        await pilot.pause(0.02)

        app.focus_mode = True
        console._apply_focus_chrome()
        await pilot.pause(0.05)
        assert left_rail.display is False and left_rail.styles.display == "none"
        assert right_rail.display is False and right_rail.styles.display == "none"
        assert left_handle.display is False and left_handle.styles.display == "none"
        assert right_handle.display is False and right_handle.styles.display == "none"
        assert getattr(host.focused, "id", None) == "console-native-composer"

        app.focus_mode = False
        console._apply_focus_chrome()
        await pilot.pause(0.05)
        assert left_rail.display is True and left_rail.styles.display == "block"
        assert right_rail.display is True and right_rail.styles.display == "block"


@pytest.mark.asyncio
async def test_focus_mode_moves_focus_off_rail_handle_button_and_nav_bar():
    """PR #4030 re-review I3: entering Focus Mode from #console-context-rail-open or nav bar moves focus to composer."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.focus_mode = False
    host = ConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-context-rail-open")
        await _wait_for_console_quiet(pilot, console)
        console._set_console_rail_preference(left_open=False, right_open=False)
        await pilot.pause(0.05)

        handle_btn = console.query_one("#console-context-rail-open")
        handle_btn.focus()
        await pilot.pause(0.02)
        assert host.focused is handle_btn

        app.focus_mode = True
        console._apply_focus_chrome()
        await pilot.pause(0.05)
        assert getattr(host.focused, "id", None) == "console-native-composer"

        app.focus_mode = False
        console._apply_focus_chrome()
        await pilot.pause(0.05)

        nav_btn = console.query_one("#nav-console")
        nav_btn.focus()
        await pilot.pause(0.02)
        assert host.focused is nav_btn

        app.focus_mode = True
        console._apply_focus_chrome()
        await pilot.pause(0.05)
        assert getattr(host.focused, "id", None) == "console-native-composer"


@pytest.mark.asyncio
async def test_focus_mode_esc_exits_only_when_composer_empty_and_idle():
    """PR #4030 review C1: Esc in Focus Mode calls composer.draft_text() and requires idle empty composer."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.focus_mode = True
    toggled: list[bool] = []
    host = ConsoleHarness(app)

    def _toggle_focus():
        app.focus_mode = not app.focus_mode
        toggled.append(app.focus_mode)
        host.screen_stack[-1]._apply_focus_chrome()

    app.action_toggle_focus_mode = _toggle_focus
    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        await _wait_for_console_quiet(pilot, console)
        composer = console.query_one("#console-native-composer")
        composer.focus()
        await pilot.pause(0.02)

        # Non-empty draft stays in Focus Mode (no AttributeError on method draft_text).
        composer.load_draft("unsent draft")
        await pilot.pause(0.02)
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert app.focus_mode is True
        assert console.has_class("-focus")
        assert toggled == []

        # Empty draft while a run is active stays in Focus Mode.
        composer.load_draft("")
        orig_run_active = console._console_run_active
        console._console_run_active = lambda: True  # type: ignore[method-assign]
        try:
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert app.focus_mode is True
            assert toggled == []
        finally:
            console._console_run_active = orig_run_active  # type: ignore[method-assign]

        # Empty draft + idle composer exits Focus Mode cleanly.
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert app.focus_mode is False
        assert not console.has_class("-focus")
        assert toggled == [False]


@pytest.mark.asyncio
async def test_console_header_displays_named_workspace_and_folder_authority_posture(tmp_path):
    """PR #4030 review I4: DestinationHeader surfaces active named workspace + ready folder posture."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    ws = app.workspace_registry_service.create_workspace(
        workspace_id="ws-alpha", name="Alpha"
    )
    folder = tmp_path / "bound_project"
    folder.mkdir()
    app.workspace_registry_service.add_folder_binding(ws.workspace_id, folder)
    app.workspace_registry_service.set_active_workspace(ws.workspace_id)
    host = ConsoleHarness(app)
    async with host.run_test(size=(140, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-workbench-header")
        await _wait_until(
            pilot,
            lambda: bool(
                console._workspace._workspace_files_runtime_bindings_by_id.get(
                    ws.workspace_id
                )
            ),
            "workspace folder binding availability snapshot",
        )
        await _wait_until(
            pilot,
            lambda: "Local file tools: Private scratch + 1 folder"
            in _widget_text(console.query_one("#workbench-header-subtitle")),
            "workbench header subtitle to refresh automatically from folder snapshot",
        )
        subtitle = _widget_text(console.query_one("#workbench-header-subtitle"))
        assert "Workspace: Alpha" in subtitle
        assert "Local file tools: Private scratch + 1 folder" in subtitle
