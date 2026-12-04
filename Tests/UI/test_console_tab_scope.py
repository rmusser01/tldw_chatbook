"""TASK-2154.11 (AC-02): Console Tab/Shift+Tab cycle within the focused pane.

The app-level focus chain drags a Console Tab tour through all 15 nav buttons
between the composer cluster and the Console control bar, stranding keyboard
users in app chrome (``p5-focus-tour.txt``). Tab is now scoped to the focused
widget's Console region (``CONSOLE_TAB_REGIONS``); F6/Shift+F6 remain the way
to move between panes. These tests pin the new contract end to end: a scripted
tour reaches the transcript, the status chips, and the Inspector pane within a
handful of stops, and no stop ever lands on a ``nav-*`` button.
"""

from __future__ import annotations

import pytest

import tldw_chatbook.app as app_module
from Tests.app_module_patches import set_app_global
from Tests.private_profile import private_profile_test
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from tldw_chatbook.UI.Screens.chat_screen import CONSOLE_TAB_REGIONS


@pytest.fixture(autouse=True)
def _disable_full_app_splash(monkeypatch: pytest.MonkeyPatch) -> None:
    real_get_cli_setting = app_module.get_cli_setting

    def get_cli_setting_without_splash(section, key=None, default=None):
        if section == "splash_screen" and key == "enabled":
            return False
        return real_get_cli_setting(section, key, default)

    set_app_global(monkeypatch, "get_cli_setting", get_cli_setting_without_splash)


def _mark_console_onboarding_complete(app) -> None:
    app.app_config = getattr(app, "app_config", {}) or {}
    console_config = app.app_config.setdefault("console", {})
    onboarding = console_config.setdefault("onboarding", {})
    onboarding["first_send_completed"] = True


async def _wait_for_focused_id(app, pilot, widget_id: str) -> None:
    for _ in range(40):
        if getattr(app.focused, "id", None) == widget_id:
            return
        await pilot.pause(0.05)
    raise AssertionError(
        f"Expected focus on {widget_id!r}, found {getattr(app.focused, 'id', None)!r}"
    )


def _focused_region_roots(widget) -> tuple[str, ...] | None:
    """Return the CONSOLE_TAB_REGIONS roots owning ``widget`` (or None)."""
    current = widget
    while current is not None:
        current_id = getattr(current, "id", None)
        for roots in CONSOLE_TAB_REGIONS:
            if current_id in roots:
                return roots
        current = getattr(current, "parent", None)
    return None


def _focus_chain_ids_within(screen, roots: tuple[str, ...]) -> list[str]:
    """Ids of focus-chain widgets owned (nearest-ancestor) by ``roots``."""
    return [
        getattr(widget, "id", None) or type(widget).__name__
        for widget in screen.focus_chain
        if _focused_region_roots(widget) == roots
    ]


async def _ready_console(app, pilot):
    console = app.screen
    await _wait_for_selector(console, pilot, "#console-native-composer")
    console._set_console_rail_preference(
        left_open=True,
        right_open=True,
        notify_on_failure=False,
    )
    await pilot.pause()
    console.query_one("#console-native-composer").focus()
    await _wait_for_focused_id(app, pilot, "console-native-composer")
    return console


@pytest.mark.asyncio
@private_profile_test
async def test_console_tab_from_composer_stays_in_region_and_wraps(request):
    """ADR-375: Tab inside Control Deck and Top Bar each wrap within their own region -- never nav-*."""
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        console = await _ready_console(app, pilot)
        top_bar_region = (
            "console-workbench-header",
            "console-control-bar",
            "console-native-tab-strip",
        )
        composer_region = (
            "console-staged-evidence-strip",
            "console-dispatch-recovery",
            "console-prompt-queue",
            "console-attachment-block",
            "console-status-chips",
            "console-native-composer",
        )
        assert CONSOLE_TAB_REGIONS[0] == top_bar_region
        assert CONSOLE_TAB_REGIONS[4] == composer_region
        expected_cycle = _focus_chain_ids_within(console, composer_region)
        assert len(expected_cycle) >= 5, (
            "Control Deck region should hold status chips + composer cluster "
            f"buttons, got {expected_cycle}"
        )

        visited: list[str] = []
        for _ in range(len(expected_cycle) + 2):
            await pilot.press("tab")
            await pilot.pause(0.05)
            focused = app.focused
            focused_id = getattr(focused, "id", None) or "<none>"
            assert not focused_id.startswith("nav-"), (
                f"Tab escaped into app chrome: {focused_id}"
            )
            assert _focused_region_roots(focused) == composer_region, (
                f"Tab left Control Deck region: {focused_id}"
            )
            visited.append(focused_id)

        assert "console-status-text" in visited
        assert "console-auto-speak" not in visited
        assert "console-hands-free-switch" not in visited

        # The cycle wraps: after a full loop the sequence repeats itself.
        cycle_len = len(expected_cycle)
        assert visited[cycle_len] == visited[0], (
            f"Tab did not wrap within Control Deck: {visited}"
        )

        # Top Bar also cycles header switches + control bar + tab strip cleanly,
        # without container stops (#console-workbench-header / #console-control-bar /
        # #console-native-tab-strip).
        console.query_one("#console-auto-speak").focus()
        await _wait_for_focused_id(app, pilot, "console-auto-speak")
        top_expected = _focus_chain_ids_within(console, top_bar_region)
        assert "console-native-tab-strip" not in top_expected
        assert "console-workbench-header" not in top_expected
        assert "console-control-bar" not in top_expected
        top_visited: list[str] = []
        for _ in range(len(top_expected) + 2):
            await pilot.press("tab")
            await pilot.pause(0.05)
            focused = app.focused
            focused_id = getattr(focused, "id", None) or "<none>"
            assert _focused_region_roots(focused) == top_bar_region, (
                f"Tab left Top Bar region: {focused_id}"
            )
            assert focused_id not in {
                "console-workbench-header",
                "console-control-bar",
                "console-native-tab-strip",
            }, f"Tab landed on Top Bar container: {focused_id}"
            top_visited.append(focused_id)
        assert "console-hands-free-switch" in top_visited
        assert "console-control-new-tab" in top_visited
        assert "console-new-chat-tab" in top_visited
        assert top_visited[len(top_expected)] == top_visited[0]


@pytest.mark.asyncio
@private_profile_test
async def test_console_shift_tab_reverses_tab_within_region(request):
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        await _ready_console(app, pilot)

        await pilot.press("tab")
        await pilot.pause(0.05)
        first = getattr(app.focused, "id", None)
        await pilot.press("tab")
        await pilot.pause(0.05)
        second = getattr(app.focused, "id", None)
        assert first != second

        await pilot.press("shift+tab")
        await pilot.pause(0.05)
        assert getattr(app.focused, "id", None) == first

        await pilot.press("shift+tab")
        await pilot.pause(0.05)
        assert getattr(app.focused, "id", None) == "console-native-composer"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "switch_id",
    ["console-auto-speak", "console-hands-free-switch"],
)
@private_profile_test
async def test_console_f6_from_header_switch_advances_from_top_bar_pane(
    request,
    switch_id: str,
) -> None:
    """Header switches belong to the Top Bar pane and F6 advances to Left Rail."""
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        console = await _ready_console(app, pilot)
        console.query_one(f"#{switch_id}").focus()
        await _wait_for_focused_id(app, pilot, switch_id)

        await pilot.press("f6")
        # Reading order: Top Bar -> Left Rail (first CONTENT control).
        await _wait_for_focused_id(app, pilot, "console-terminal-open")


@pytest.mark.asyncio
@private_profile_test
async def test_console_tab_cycles_within_left_rail_region(request):
    """Tab inside the left rail never crosses into nav chrome or other panes."""
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        console = await _ready_console(app, pilot)
        console.query_one("#console-context-rail-collapse").focus()
        await _wait_for_focused_id(app, pilot, "console-context-rail-collapse")
        rail_region = ("console-context-rail-handle", "console-left-rail")

        for _ in range(8):
            await pilot.press("tab")
            await pilot.pause(0.05)
            focused = app.focused
            focused_id = getattr(focused, "id", None) or "<none>"
            assert not focused_id.startswith("nav-"), (
                f"Tab escaped into app chrome: {focused_id}"
            )
            assert _focused_region_roots(focused) == rail_region, (
                f"Tab left the rail region: {focused_id}"
            )


@pytest.mark.asyncio
@private_profile_test
async def test_console_tab_from_nav_button_keeps_default_chain(request):
    """Focus already in app chrome (a clicked nav button) keeps the old chain.

    Scoping applies to the Console workbench regions; once focus IS in the
    nav bar (mouse entry), Tab must remain able to traverse it -- otherwise
    app-level navigation loses keyboard access entirely.
    """
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        console = await _ready_console(app, pilot)
        console.query_one("#nav-home").focus()
        await _wait_for_focused_id(app, pilot, "nav-home")

        await pilot.press("tab")
        await pilot.pause(0.05)
        focused_id = getattr(app.focused, "id", None) or ""
        assert focused_id.startswith("nav-"), (
            f"Tab from a nav button should stay in the app-level chain, got {focused_id}"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_console_focus_tour_reaches_transcript_chips_inspector_under_ten_stops(
    request,
):
    """ADR-375 / AC#5: scripted Tab+F6 tour reaches status chips, transcript, and Inspector fast."""
    app = _build_test_app()
    app.app_config["_first_run"] = False
    app._initial_tab_value = "chat"
    _mark_console_onboarding_complete(app)

    async with app.run_test(size=(160, 48)) as pilot:
        await _ready_console(app, pilot)

        stops: list[tuple[str, str]] = []

        async def tour(key: str) -> None:
            await pilot.press(key)
            await pilot.pause(0.05)
            stops.append((key, getattr(app.focused, "id", None) or "<none>"))

        # Status strip is in Control Deck (Shift+Tab steps right to it or Tab wraps).
        deck_region = CONSOLE_TAB_REGIONS[4]
        for _ in range(7):
            await tour("shift+tab")
            focused = app.focused
            focused_id = getattr(focused, "id", None) or "<none>"
            assert not focused_id.startswith("nav-"), f"tour: {stops}"
            assert _focused_region_roots(focused) == deck_region, (
                f"Shift+Tab left Control Deck: {stops}"
            )
            if focused_id == "console-status-text":
                break
        else:
            pytest.fail(f"expected status strip within Control Deck stop budget: {stops}")

        # F6 moves reading-order: Control Deck -> Top Bar -> Left Rail -> Transcript.
        await tour("f6")
        assert stops[-1][1] == "console-auto-speak", f"tour: {stops}"
        await tour("f6")
        assert stops[-1][1] == "console-terminal-open", f"tour: {stops}"
        await tour("f6")
        assert stops[-1][1] == "console-native-transcript", f"tour: {stops}"

        # Tab inside Transcript stays out of #console-native-tab-strip and nav chrome.
        await tour("tab")
        transcript_region = ("console-transcript-region",)
        assert _focused_region_roots(app.focused) == transcript_region, (
            f"Tab from transcript leaked into tab strip or outside region: {stops}"
        )

        # F6 once more: Inspector pane (first content control, authority summary).
        await tour("f6")
        assert stops[-1][1] == "console-send-authority-summary", f"tour: {stops}"

        assert len(stops) <= 10, f"tour took too long: {stops}"
        assert not any(focused_id.startswith("nav-") for _, focused_id in stops)
