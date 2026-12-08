"""ConsoleCommandPopup widget behavior; ChatScreen integration (Tasks 3-4)."""

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from textual.app import ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Button, Static

import tldw_chatbook
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_command_grammar import default_console_registry
from tldw_chatbook.Chat.console_command_suggestions import CommandSuggestion
from tldw_chatbook.Chat.console_skill_resolver import SkillCommandCandidate
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_command_popup import ConsoleCommandPopup

# TASK-40323: the mounted cases build `_build_test_app`, which loads config
# (`build_test_app_config` -> `load_settings`); the per-test sandbox refuses
# that with RecoveryRequired, so the whole file keeps the bootstrap profile.
pytestmark = pytest.mark.bootstrap_profile

SUGGESTIONS = [
    CommandSuggestion(insert_text="/a ", label="/a", description="first"),
    CommandSuggestion(insert_text="/b ", label="/b", description="second"),
]


class _PopupApp(ConsolidatedCSSApp):
    def compose(self) -> ComposeResult:
        # The popup repositions against whatever carries this id; a Static
        # suffices for widget-level tests.
        yield Static("anchor", id="console-native-composer")
        yield ConsoleCommandPopup()


@pytest.mark.asyncio
async def test_popup_show_highlight_accept_hide():
    app = _PopupApp()
    async with app.run_test(size=(80, 24)) as pilot:
        popup = app.screen.query_one(ConsoleCommandPopup)
        assert not popup.is_open

        popup.show_suggestions(SUGGESTIONS)
        await pilot.pause()
        assert popup.is_open
        assert popup.accept_selected().label == "/a"

        popup.move_highlight(1)
        assert popup.accept_selected().label == "/b"

        popup.move_highlight(1)  # wraps
        assert popup.accept_selected().label == "/a"

        popup.hide()
        await pilot.pause()
        assert not popup.is_open
        assert popup.accept_selected() is None


def _popup_labels(popup) -> list[str]:
    return [s.label for s in popup._suggestions]


@pytest.mark.asyncio
async def test_slash_opens_popup_and_typing_filters():
    app = _build_test_app()
    # Keep registry-order assertions independent of persisted command usage.
    app.console_prompt_history_factory = lambda: _seeded_history()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        assert not popup.is_open

        await pilot.press("/")
        await pilot.pause()
        assert popup.is_open
        # The offered rows ARE the registered commands, in registry order.
        # Pinning the list literally is what broke this test: /generate-video
        # (task-3401.5) and /stream-video (task-3401.11) registered two more
        # built-ins and the six-item literal here sat red until something ran
        # the file whole. The claim was never "there are six" -- it was "the
        # popup offers the registered commands" -- so assert that, plus the
        # six this test was written for, and let honest additions through.
        labels = _popup_labels(popup)
        commands = [f"/{name}" for name in default_console_registry().available_names()]
        # 0520df15ac (TASK-32954) ships the built-in Character Creator skill,
        # so the trusted skills' `/skills <name>` rows follow the commands.
        assert labels[: len(commands)] == commands
        assert all(label.startswith("/skills ") for label in labels[len(commands) :])
        assert {
            "/prompt",
            "/system",
            "/skills",
            "/prefill",
            "/generate-image",
            "/rewind",
        } <= set(labels)

        await pilot.press("s", "y", "s")
        await pilot.pause()
        assert _popup_labels(popup) == ["/system"]


@pytest.mark.asyncio
async def test_enter_accepts_and_inserts_without_sending():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/", "s", "k")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert composer.draft_text() == "/skills "
        # Arg mode lists the trusted skills, hidden when there are none;
        # 0520df15ac (TASK-32954) ships a built-in one.
        names = [skill.name for skill in console._skill._console_skill_candidates]
        assert popup.is_open == bool(names)
        assert (_popup_labels(popup) if popup.is_open else []) == names


@pytest.mark.asyncio
async def test_down_up_navigates_and_tab_accepts():
    app = _build_test_app()
    # These ordinal key presses start from the unranked registry order.
    app.console_prompt_history_factory = lambda: _seeded_history()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)

        await pilot.press("/")
        await pilot.pause()
        await pilot.press("down")  # -> "/system"
        await pilot.press("down")  # -> "/skills"
        await pilot.press("up")  # back to "/system"
        await pilot.press("tab")
        await pilot.pause()
        assert composer.draft_text() == "/system "


@pytest.mark.asyncio
async def test_escape_closes_popup_and_keeps_draft():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await pilot.pause()
        assert popup.is_open
        await pilot.press("escape")
        await pilot.pause()
        assert not popup.is_open
        assert composer.draft_text() == "/"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_skill_entries_and_skills_arg_mode():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        console._focus_console_composer_if_needed(force=True)
        await pilot.press("/", "w", "e", "b")
        await pilot.pause()
        assert composer.draft_text() == "/web"
        # Publish this fixture's candidate after the actual draft change, just as skill discovery does.
        await pilot.app.workers.wait_for_complete()
        console._console_skill_candidates = (
            SkillCommandCandidate(name="web-search", description="Search the web"),
        )
        console._sync_console_command_popup()
        await pilot.pause()
        # Bare `/skill-name` is not dispatchable on dev (fallback resolver
        # removed), so the entry completes to the `/skills <name> ` form.
        assert _popup_labels(popup) == ["/skills web-search"]
        await pilot.press("enter")
        await pilot.pause()
        assert composer.draft_text() == "/skills web-search "

        composer.load_draft("/skills w")
        console._sync_console_command_popup()
        await pilot.pause()
        assert popup.is_open
        assert _popup_labels(popup) == ["web-search"]
        await pilot.press("enter")
        await pilot.pause()
        assert composer.draft_text() == "/skills web-search "


async def _spy_submit_draft(console) -> AsyncMock:
    """Wrap the active controller's ``submit_draft`` so real sends still work."""
    controller = console._ensure_console_chat_controller()
    spy = AsyncMock(wraps=controller.submit_draft)
    controller.submit_draft = spy
    return spy


class _StyledConsoleHarness(ConsoleHarness):
    """ConsoleHarness with the real bundled stylesheet loaded.

    The bare harness App has no CSS_PATH, so the popup's TCSS rules never
    apply in the other tests — fine for behavior assertions, but positioning
    must be verified with real CSS.
    """

    CSS_PATH = str(
        Path(tldw_chatbook.__file__).parent / "css" / "tldw_cli_modular.tcss"
    )


@pytest.mark.asyncio
async def test_popup_does_not_reclaim_workspace_grid_rows():
    """Opening the popup must not shrink the workspace grid.

    Regression (Textual 8.x vertical layout): a ``position: absolute``
    child still has its height deducted from the container's fr pool during
    box-model resolution, so opening the popup used to shrink the workspace
    grid by the popup's 8 rows — the transcript jumped up, a dead band
    opened under the status row, and on short terminals the anchor clamped
    to the shell top. The popup now places itself via ``overlay: screen``,
    which is exempt from that deduction: the grid must hold its height while
    autocomplete is open, and the popup must still clear the composer.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(150, 44)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        grid = console.query_one("#console-workspace-grid")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        closed_grid_height = grid.region.height
        closed_composer_y = composer.region.y

        await pilot.press("/")
        await pilot.pause()
        await pilot.pause(0.2)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        assert popup.is_open
        # The transcript neither jumps nor yields rows to the open popup.
        assert grid.region.height == closed_grid_height
        assert composer.region.y == closed_composer_y
        popup_bottom = popup.region.y + popup.region.height
        assert popup_bottom <= composer.region.y, (
            f"popup {popup.region} overlaps composer {composer.region}"
        )


async def _wait_for_anchored_popup(pilot, popup, *, timeout: float = 5.0) -> None:
    """Wait until the open popup is laid out at the anchor it last computed.

    TASK-42629: a fixed 0.2 s pause failed on a loaded runner, which read the
    popup at y=-12 before it had settled.
    """
    deadline = time.monotonic() + timeout
    while not (
        popup.is_open
        and popup.region.height > 0
        and popup.region.offset == popup.absolute_offset
    ):
        assert time.monotonic() < deadline, (
            f"popup never settled at its anchor: {popup.region} "
            f"vs {popup.absolute_offset}"
        )
        await pilot.pause(0.02)


@pytest.mark.asyncio
async def test_popup_anchors_above_composer_with_real_css():
    """The popup's bottom edge sits at the composer's top edge, no overlap."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await _wait_for_anchored_popup(pilot, popup)
        popup_bottom = popup.region.y + popup.region.height
        assert popup_bottom <= composer.region.y, (
            f"popup {popup.region} overlaps composer {composer.region}"
        )
        assert popup.region.y >= 0


@pytest.mark.asyncio
async def test_a_paint_hold_across_the_first_show_still_anchors_the_popup():
    """TASK-42629: under a held batch, every re-anchor of the first show ran
    before the popup had a layout, and the popup stayed in its flow slot under
    the composer (y=82 here) until the next keystroke."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        async def hold_paints() -> None:
            with host.batch_update():
                await asyncio.sleep(0.15)

        hold = asyncio.get_running_loop().create_task(hold_paints())
        await pilot.press("/")
        await hold
        await _wait_for_anchored_popup(pilot, popup)
        assert popup.region.y + popup.region.height <= composer.region.y, (
            f"popup {popup.region} overlaps composer {composer.region}"
        )
        assert popup.region.y >= 0


@pytest.mark.asyncio
async def test_enter_with_popup_closed_sends_normally():
    """Popup-hidden Enter must reach the normal send path (spec contract)."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        composer.load_draft("hello")
        await pilot.pause()
        assert not popup.is_open
        submit_spy = await _spy_submit_draft(console)

        console.query_one("#console-send-message", Button).press()
        # 3e618d7119 receives a stock Send into runtime custody: submit_draft
        # runs on the runtime's task, not a Textual worker (TASK-41139).
        for _ in range(300):
            if submit_spy.await_count:
                break
            await pilot.pause(0.1)
        submit_spy.assert_awaited()


@pytest.mark.asyncio
async def test_popup_anchor_clears_chips_above_composer_by_default():
    """task-17652: the chips top the composer cluster by default, so the
    popup's clearance loop must treat the strip like the staged-evidence
    and prompt-queue strips — bottoming out above it instead of painting
    over the status row on every `/`."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        chips = console.query_one("#console-status-chips")
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await _wait_for_anchored_popup(pilot, popup)
        assert chips.display and chips.region.height > 0
        # The chips top the cluster, above the composer.
        assert chips.region.y + chips.region.height <= composer.region.y
        popup_bottom = popup.region.y + popup.region.height
        assert popup_bottom <= chips.region.y, (
            f"popup {popup.region} overlaps status chips {chips.region}"
        )
        assert popup_bottom <= composer.region.y, (
            f"popup {popup.region} overlaps composer {composer.region}"
        )


@pytest.mark.asyncio
async def test_popup_anchor_clears_composer_with_chips_below():
    """DS-09 (TASK-2154.15), now behind `status_chips_position = "below"`:
    with the strip as the shell's bottom row, an anchor that chases the
    chips would drop the popup over the input row. The popup's bottom edge
    must clear the composer's top edge, which also keeps the chips
    (further down) out of the popup's reach."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    app.app_config.setdefault("console", {})["status_chips_position"] = "below"
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        chips = console.query_one("#console-status-chips")
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await _wait_for_anchored_popup(pilot, popup)
        assert chips.display and chips.region.height > 0
        # The chips are the bottom row, below the composer.
        assert composer.region.y + composer.region.height <= chips.region.y
        popup_bottom = popup.region.y + popup.region.height
        assert popup_bottom <= composer.region.y, (
            f"popup {popup.region} overlaps composer {composer.region}"
        )
        assert popup_bottom <= chips.region.y, (
            f"popup {popup.region} overlaps status chips {chips.region}"
        )


# ---------------------------------------------------------------------------
# TASK-18921: usage-ranked suggestions (display-only; filtering unchanged)
# ---------------------------------------------------------------------------

from tldw_chatbook.Chat.console_command_grammar import (
    KIND_COMMAND,
    CommandParse,
)
from tldw_chatbook.Chat.console_command_suggestions import suggestions_for_draft
from tldw_chatbook.Chat.prompt_history import PromptHistory


def _seeded_history(*inputs: str) -> PromptHistory:
    """Build a history store with in-memory entries only (no file IO)."""
    history = PromptHistory("/nonexistent/t18921_prompt_history.jsonl")
    history._entries = [{"input": text, "timestamp": 0.0} for text in inputs]
    history._loaded = True
    return history


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_popup_orders_most_used_command_first():
    app = _build_test_app()
    history = _seeded_history(
        "/model",
        "/model",
        "/help",
        "an ordinary prompt",
    )
    app.console_prompt_history_factory = lambda: history
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await pilot.pause()
        labels = _popup_labels(popup)
        # Most-used first, then alphabetical ties: /model (2 uses) leads,
        # /help (1) follows, everything else stays alphabetical within the
        # zero tier.
        assert labels[0] == "/model"
        assert labels[1] == "/help"
        assert labels[2:] == sorted(labels[2:], key=str.lower)
        # The full registered set is still offered — ranking reorders, it
        # never drops or adds rows. The live screen's registry (which
        # registers the console-action commands on top of the defaults) and
        # its skill candidates are the source of truth, not a fresh
        # default registry.
        expected_labels = [
            s.label
            for s in suggestions_for_draft(
                "/",
                console._console_command_registry,
                console._console_skill_candidates,
            )
        ]
        assert sorted(labels) == sorted(expected_labels)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_popup_order_is_registry_order_with_no_usage_data():
    # AC#3 at the UI seam: zero usage data (a fresh install's history) keeps
    # today's ordering byte-identical.
    app = _build_test_app()
    app.console_prompt_history_factory = lambda: _seeded_history("hello world")
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)

        await pilot.press("/")
        await pilot.pause()
        # Expected order is what the unranked provider yields for the live
        # screen's own registry + skill candidates (the harness profile
        # carries an installed skill), so the claim is "no reordering",
        # not a hardcoded list.
        expected = [
            s.label
            for s in suggestions_for_draft(
                "/",
                console._console_command_registry,
                console._console_skill_candidates,
            )
        ]
        assert _popup_labels(popup) == expected


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_command_dispatch_records_usage_token(tmp_path):
    app = _build_test_app()
    history = PromptHistory(tmp_path / "prompt_history.jsonl")
    app.console_prompt_history_factory = lambda: history
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        # A dispatched command records its minimal token fire-and-forget;
        # give the loop a beat to land the append.
        await console._dispatch_console_command(
            CommandParse(kind=KIND_COMMAND, name="help")
        )
        for _ in range(5):
            await pilot.pause()
        assert "/help" in history.entry_texts()

        # The /skills form keeps the invoked skill's name; free-form args
        # beyond it are never recorded.
        await console._dispatch_console_command(
            CommandParse(kind=KIND_COMMAND, name="skills", args="web-search and more")
        )
        for _ in range(5):
            await pilot.pause()
        assert "/skills web-search" in history.entry_texts()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_unknown_command_dispatch_records_nothing(tmp_path):
    app = _build_test_app()
    history = PromptHistory(tmp_path / "prompt_history.jsonl")
    app.console_prompt_history_factory = lambda: history
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        await console._dispatch_console_command(
            CommandParse(kind=KIND_COMMAND, name="not-a-command")
        )
        for _ in range(5):
            await pilot.pause()
        assert history.entry_texts() == ()


# ---------------------------------------------------------------------------
# ADR-376 Task 4 (F-05, F-19): Click selection, deck occlusion & focus races
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_popup_option_click_accepts_suggestion_and_refocuses_composer():
    from textual.widgets import OptionList

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _StyledConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        option_list = popup.query_one("#console-command-popup-options", OptionList)
        composer.focus()
        await pilot.pause()

        # Part 1: real pointer click on a non-zero row accepts & closes popup.
        await pilot.press("/", "p")
        await pilot.pause(0.2)
        assert popup.is_open
        labels = _popup_labels(popup)
        assert len(labels) >= 2
        target_index = 1
        expected_insert = popup._suggestions[target_index].insert_text

        await pilot.click("#console-command-popup-options", offset=(4, target_index))
        await pilot.pause()
        assert not popup.is_open
        assert composer.draft_text() == expected_insert
        assert host.focused is composer

        # Part 2: OptionList.action_select() emits SuggestionSelected and accepts.
        composer.load_draft("")
        await pilot.press("/", "s")
        await pilot.pause(0.2)
        assert popup.is_open
        sys_index = _popup_labels(popup).index("/system")
        option_list.highlighted = sys_index
        option_list.action_select()
        await pilot.pause()
        assert not popup.is_open
        assert composer.draft_text() == "/system "
        assert host.focused is composer


@pytest.mark.asyncio
async def test_popup_never_occludes_attachment_block_or_dispatch_recovery():
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleDispatchRecoveryAction,
        ConsoleDispatchRecoveryActionId,
        ConsoleDispatchRecoveryKind,
        ConsoleDispatchRecoveryState,
    )
    from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray

    for viewport in ((120, 40), (80, 24)):
        app = _build_test_app()
        _configure_native_ready_console(app)
        host = _StyledConsoleHarness(app)

        async with host.run_test(size=viewport) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-composer")
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
            tray = console.query_one("#console-deck-tray", ConsoleDeckTray)

            controller = console._ensure_console_chat_controller()
            recovery_state = ConsoleDispatchRecoveryState(
                kind=ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
                assistant_message_id="assistant-1",
                conversation_id="conversation-1",
                visible_copy="Interrupted turn waiting for recovery.",
                warning="Choose Retry response or Discard.",
                actions=(
                    ConsoleDispatchRecoveryAction(
                        action_id=ConsoleDispatchRecoveryActionId.RETRY_ANYWAY,
                        label="Retry anyway",
                        enabled=True,
                    ),
                    ConsoleDispatchRecoveryAction(
                        action_id=ConsoleDispatchRecoveryActionId.DISCARD,
                        label="Discard",
                        enabled=True,
                    ),
                ),
            )
            controller.store.dispatch_recovery_for_presentation = (
                lambda _sid: recovery_state
            )
            console._console_attachment_blocked_reason = (
                lambda: "Selected model cannot inspect images."
            )
            console._sync_console_control_bar()
            await pilot.pause(0.1)

            composer.focus()
            await pilot.press("/")
            await pilot.pause(0.25)

            assert popup.is_open
            assert tray.display and tray.region.height > 0
            assert popup.region.bottom <= tray.region.y, (
                f"viewport={viewport} popup={popup.region} occluded "
                f"tray={tray.region}"
            )
            assert popup.region.y >= 3, (
                f"viewport={viewport} popup={popup.region} clipped past top nav bar"
            )

            # Expanded tray (Alt+D) also keeps popup anchored cleanly above it
            await pilot.press("alt+d")
            await pilot.pause(0.15)
            popup.reposition()
            await pilot.pause(0.05)
            assert tray.state.expanded is True
            assert popup.region.bottom <= tray.region.y, (
                f"viewport={viewport} popup={popup.region} occluded expanded "
                f"tray={tray.region}"
            )


@pytest.mark.asyncio
async def test_shift_tab_dismisses_open_command_popup():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        composer.focus()
        await pilot.pause()

        await pilot.press("/")
        await pilot.pause(0.15)
        assert popup.is_open

        await pilot.press("shift+tab")
        await pilot.pause(0.05)
        assert not popup.is_open
        assert host.focused is not composer

        # Shift+Tab hides without latching Escape dismissal: returning and typing re-opens.
        composer.focus()
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause(0.1)
        assert composer.draft_text() == "/p"
        assert popup.is_open


@pytest.mark.asyncio
async def test_tab_refreshes_popup_before_accepting():
    from textual import events

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        composer.focus()
        await pilot.pause()

        await pilot.press("/")
        await pilot.pause(0.15)
        assert popup.is_open
        assert popup.accept_selected().label != "/system"

        # Trigger synchronous draft edits whose deferred DraftChanged messages
        # have not drained yet, then immediately run Tab (`action_focus_next`).
        assert composer.handle_console_key(events.Key("s", "s")) is True
        assert composer.handle_console_key(events.Key("y", "y")) is True
        assert composer.draft_text() == "/sy"
        console.action_focus_next()
        await pilot.pause()
        assert composer.draft_text() == "/system "


@pytest.mark.asyncio
async def test_composer_blur_dismisses_open_command_popup():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(160, 48)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        transcript = console.query_one("#console-native-transcript")
        composer.focus()
        await pilot.pause()

        await pilot.press("/")
        await pilot.pause(0.15)
        assert popup.is_open
        assert host.focused is composer

        transcript.focus()
        await pilot.pause(0.05)
        assert host.focused is not composer
        assert not popup.is_open
