"""TDD tests for anchored, grouped, filterable ConsoleCommandDrawer (ADR-376 Task 9)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App
from textual.containers import VerticalScroll
from textual.widgets import Static

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.console_ephemeral import ACTION_SAVE_CHAT
from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
    ACTION_ATTACH_CONTEXT,
    ACTION_BUDDY,
    ACTION_DICTATE,
    ACTION_GENERATE_CAPTION,
    ACTION_GENERATE_IMAGE,
    ACTION_GENERATE_VIDEO,
    ACTION_IMPERSONATE,
    ACTION_IMPROVE_CURRENT_DRAFT,
    ACTION_LIBRARY_ACCESS,
    ACTION_PASTE_IMAGE,
    ACTION_PROMPTS,
    ACTION_SAVE_CHATBOOK,
    ACTION_SAVE_PROMPT_DRAFT,
    ACTION_SEARCH_LIBRARY,
    ACTION_SIDE_QUESTION,
    ACTION_TOGGLE_AUTO_SPEAK,
    ACTION_TOGGLE_HANDS_FREE,
    ACTION_UNDO_PROMPT_IMPROVEMENT,
    build_composer_menu_entries,
)
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode

pytestmark = pytest.mark.bootstrap_profile


class _CssConsoleHarness(ConsoleHarness):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]
    COMMANDS = App.COMMANDS | {ConsoleCommandProvider}


async def _settled_console(host: ConsoleHarness, pilot: Any):
    console = await _mounted_console(host, pilot)
    for _ in range(40):
        if getattr(console, "_console_attach_sync_complete", False) and not getattr(
            console, "_console_sync_in_progress", False
        ):
            break
        await pilot.pause(0.05)
    await pilot.pause(0.1)
    return console


@pytest.mark.unit
def test_grouped_entry_builder_matches_spec_ia_aliases_and_disabled_reasons() -> None:
    """Spec §6 / ADR-210 Step 7 grouped IA, shortcuts, aliases, and disabled reasons."""
    entries = build_composer_menu_entries()
    by_id = {entry.action_id: entry for entry in entries}

    assert [entry.action_id for entry in entries] == [
        ACTION_ATTACH_CONTEXT,
        ACTION_PASTE_IMAGE,
        ACTION_SEARCH_LIBRARY,
        ACTION_IMPROVE_CURRENT_DRAFT,
        ACTION_PROMPTS,
        ACTION_SAVE_PROMPT_DRAFT,
        ACTION_GENERATE_IMAGE,
        ACTION_GENERATE_CAPTION,
        ACTION_GENERATE_VIDEO,
        ACTION_IMPERSONATE,
        ACTION_BUDDY,
        ACTION_LIBRARY_ACCESS,
        ACTION_SAVE_CHATBOOK,
        ACTION_SIDE_QUESTION,
    ]

    assert [entry.group for entry in entries] == [
        "Add",
        "Add",
        "Add",
        "Draft",
        "Draft",
        "Draft",
        "Create",
        "Create",
        "Create",
        "Roleplay",
        "Roleplay",
        "Chat & Authority",
        "Chat & Authority",
        "Chat & Authority",
    ]

    # New Add/Create shortcuts & aliases
    assert by_id[ACTION_PASTE_IMAGE].label == "Paste image"
    assert by_id[ACTION_PASTE_IMAGE].shortcut == "Alt+V"
    assert "img" in by_id[ACTION_PASTE_IMAGE].search_aliases

    assert by_id[ACTION_SEARCH_LIBRARY].label == "Search Library…"
    assert by_id[ACTION_SEARCH_LIBRARY].shortcut == "/library"
    assert "rag" in by_id[ACTION_SEARCH_LIBRARY].search_aliases

    assert by_id[ACTION_GENERATE_VIDEO].label == "Generate Video…"
    assert by_id[ACTION_GENERATE_VIDEO].shortcut == "/generate-video"
    assert "video" in by_id[ACTION_GENERATE_VIDEO].search_aliases

    # Consistent disabled-with-reason when draft is empty (never vanishes)
    assert by_id[ACTION_IMPROVE_CURRENT_DRAFT].enabled is False
    assert by_id[ACTION_IMPROVE_CURRENT_DRAFT].description == "Type a draft first"
    assert by_id[ACTION_SAVE_PROMPT_DRAFT].enabled is False
    assert by_id[ACTION_SAVE_PROMPT_DRAFT].description == "Type a draft first"

    # When draft is non-empty, both enable
    drafted = {
        e.action_id: e
        for e in build_composer_menu_entries(
            draft_available=True, improvement_undo_available=True
        )
    }
    assert drafted[ACTION_IMPROVE_CURRENT_DRAFT].enabled is True
    assert drafted[ACTION_SAVE_PROMPT_DRAFT].enabled is True
    assert ACTION_UNDO_PROMPT_IMPROVEMENT in drafted
    assert drafted[ACTION_UNDO_PROMPT_IMPROVEMENT].group == "Draft"

    # Ephemeral adds Save chat in Chat & Authority and blocks disk-writing actions
    ephemeral = {e.action_id: e for e in build_composer_menu_entries(ephemeral=True)}
    assert ACTION_SAVE_CHAT in ephemeral
    assert ephemeral[ACTION_SAVE_CHAT].group == "Chat & Authority"
    assert ephemeral[ACTION_GENERATE_IMAGE].enabled is False
    assert ephemeral[ACTION_GENERATE_VIDEO].enabled is False
    assert ephemeral[ACTION_SAVE_CHATBOOK].enabled is False

    # Voice section only when voice_folded=True
    assert ACTION_DICTATE not in by_id
    folded = {
        e.action_id: e
        for e in build_composer_menu_entries(
            voice_folded=True,
            dictation_state="recording",
            auto_speak_enabled=True,
            auto_speak_paused=True,
            hands_free_active=True,
        )
    }
    assert folded[ACTION_DICTATE].group == "Voice"
    assert folded[ACTION_DICTATE].label == "Stop dictating"
    assert folded[ACTION_DICTATE].shortcut == ""
    assert folded[ACTION_TOGGLE_AUTO_SPEAK].group == "Voice"
    assert folded[ACTION_TOGGLE_AUTO_SPEAK].label == "Speak replies: Paused"
    assert folded[ACTION_TOGGLE_HANDS_FREE].group == "Voice"
    assert folded[ACTION_TOGGLE_HANDS_FREE].label == "Hands-free: On"
    assert folded[ACTION_TOGGLE_HANDS_FREE].shortcut == "Ctrl+Shift+H"


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.asyncio
async def test_command_drawer_geometry_scroll_navigation_and_filter(
    size: tuple[int, int],
) -> None:
    """Clicking [+ Menu] or Alt+. opens anchored drawer clearing deck & nav bar."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        # Stage a deck tray attachment so we verify the drawer clears visible deck tray & chips too.
        store = console._ensure_console_chat_store()
        session = store.ensure_session()
        store.set_pending_attachment(
            session.id,
            PendingAttachment(
                file_path="/tmp/spec.txt",
                display_name="spec.txt",
                file_type="text",
                insert_mode="attachment",
                mime_type="text/plain",
                original_size=64,
            ),
        )
        console._sync_console_control_bar()
        await pilot.pause(0.1)

        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)

        drawer = console.query_one("#console-command-drawer")
        assert drawer.is_open is True
        assert type(css_host.screen_stack[-1]).__name__ == "ChatScreen"
        assert drawer.region.y >= 1
        assert drawer.region.bottom <= composer.region.y

        for sibling_id in ("#console-deck-tray", "#console-status-chips"):
            sibling = console.query_one(sibling_id)
            if sibling.display and sibling.region.height > 0:
                assert drawer.region.bottom <= sibling.region.y, (
                    f"Drawer overlapped {sibling_id}: {drawer.region} vs {sibling.region}"
                )

        if size == (80, 24):
            scroll = drawer.query_one("#console-command-drawer-list", VerticalScroll)
            assert scroll.max_scroll_y > 0
            more_text = str(
                drawer.query_one("#console-command-drawer-more", Static).render()
            )
            assert "▼ more" in more_text

        # Arrow / Home / End navigation
        first_id = drawer.highlighted_action_id
        assert first_id == ACTION_ATTACH_CONTEXT
        await pilot.press("down")
        second_id = drawer.highlighted_action_id
        assert second_id == ACTION_PASTE_IMAGE
        await pilot.press("up")
        assert drawer.highlighted_action_id == first_id
        await pilot.press("end")
        last_id = drawer.highlighted_action_id
        assert last_id == drawer.visible_action_ids()[-1]
        assert last_id != first_id
        await pilot.press("home")
        assert drawer.highlighted_action_id == first_id

        # Filter "lib" -> Library actions
        await pilot.press("l", "i", "b")
        await pilot.pause(0.05)
        assert drawer.filter_query == "lib"
        assert drawer.visible_action_ids() == [
            ACTION_SEARCH_LIBRARY,
            ACTION_LIBRARY_ACCESS,
        ]

        # Clear filter, test "img"
        for _ in range(3):
            await pilot.press("backspace")
        await pilot.press("i", "m", "g")
        await pilot.pause(0.05)
        img_ids = set(drawer.visible_action_ids())
        assert {
            ACTION_ATTACH_CONTEXT,
            ACTION_PASTE_IMAGE,
            ACTION_GENERATE_IMAGE,
            ACTION_GENERATE_CAPTION,
        } <= img_ids

        # Unknown filter -> empty state cleanly
        for _ in range(3):
            await pilot.press("backspace")
        await pilot.press("x", "y", "z", "z", "y")
        await pilot.pause(0.05)
        assert drawer.visible_action_ids() == []
        empty = drawer.query_one("#console-command-drawer-empty", Static)
        assert empty.display is True

        # Esc closes and restores focus to composer
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert css_host.focused is composer

        # Alt+. toggles drawer open and closed
        await pilot.press("alt+.")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        await pilot.press("alt+full_stop")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert css_host.focused is composer


@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
@pytest.mark.asyncio
async def test_command_drawer_disabled_row_is_inert_and_surfaces_reason(
    size: tuple[int, int],
) -> None:
    """Pressing Enter or clicking a disabled row stays open and shows the reason."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        drawer = console.query_one("#console-command-drawer")

        await pilot.press("i", "m", "p", "r", "o", "v", "e")
        await pilot.pause(0.05)
        assert drawer.highlighted_action_id == ACTION_IMPROVE_CURRENT_DRAFT

        await pilot.press("enter")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        assert type(css_host.screen_stack[-1]).__name__ == "ChatScreen"
        reason = str(
            drawer.query_one("#console-command-drawer-reason", Static).render()
        )
        assert "Type a draft first" in reason

        # Also check Generate Caption disabled reason when no image is attached
        for _ in range(7):
            await pilot.press("backspace")
        await pilot.press("c", "a", "p", "t", "i", "o", "n")
        await pilot.pause(0.05)
        assert drawer.highlighted_action_id == ACTION_GENERATE_CAPTION
        await pilot.click(f"#console-command-drawer-row-{ACTION_GENERATE_CAPTION}")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        reason = str(
            drawer.query_one("#console-command-drawer-reason", Static).render()
        )
        assert "Attach an image first" in reason


@pytest.mark.asyncio
async def test_command_drawer_invokes_enabled_actions_and_palette_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enter, click, and Ctrl+P Open composer menu drive real Console handlers."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)

        paste_calls: list[bool] = []
        monkeypatch.setattr(
            console, "action_paste_clipboard_image", lambda: paste_calls.append(True)
        )

        # Ctrl+P "Open composer menu" opens ConsoleCommandDrawer
        await pilot.press("ctrl+p")
        await pilot.pause(0.05)
        await pilot.press(*"Open composer menu")
        await pilot.pause(0.1)
        await pilot.press("enter")
        await pilot.pause(0.1)

        drawer = console.query_one("#console-command-drawer")
        assert drawer.is_open is True

        # Click Paste image
        await pilot.click(f"#console-command-drawer-row-{ACTION_PASTE_IMAGE}")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert paste_calls == [True]
        assert css_host.focused is composer

        # Open via Alt+., filter "video", Enter -> seeds /generate-video
        await pilot.press("alt+.")
        await pilot.pause(0.05)
        await pilot.press("v", "i", "d", "e", "o")
        await pilot.pause(0.05)
        assert drawer.highlighted_action_id == ACTION_GENERATE_VIDEO
        await pilot.press("enter")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert composer.draft_text() == "/generate-video "
        assert css_host.focused is composer

        # Open via button, filter "search library", Enter -> opens ConsoleLibrarySearchModal
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        await pilot.press("l", "i", "b")
        await pilot.pause(0.05)
        assert drawer.highlighted_action_id == ACTION_SEARCH_LIBRARY
        await pilot.press("enter")
        await pilot.pause(0.1)
        assert drawer.is_open is False
        assert type(css_host.screen_stack[-1]).__name__ == "ConsoleLibrarySearchModal"


@pytest.mark.asyncio
async def test_command_drawer_esc_and_outside_click_dismiss_including_hands_free() -> None:
    """Esc closes drawer before exiting Hands-free; outside click restores focus."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        drawer = console.query_one("#console-command-drawer")

        # Outside click on blank transcript header/margin closes drawer and restores focus
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        await pilot.click(offset=(2, 6))
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert css_host.focused is composer

        # Active Hands-free: Esc dismisses drawer FIRST without exiting Hands-free
        exit_calls: list[bool] = []
        console._console_hands_free = SimpleNamespace(
            tick_timer=None,
            controller=SimpleNamespace(
                on_exit_request=lambda: exit_calls.append(True),
                on_composer_key=lambda: None,
            ),
            session=SimpleNamespace(state="listening"),
        )
        console._hands_free._active_check = lambda: True
        try:
            await pilot.press("alt+.")
            await pilot.pause(0.05)
            assert drawer.is_open is True
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert drawer.is_open is False
            assert exit_calls == []
            assert css_host.focused is composer
        finally:
            console._console_hands_free = None


@pytest.mark.asyncio
async def test_command_drawer_tab_switch_and_sibling_popover_dismiss() -> None:
    """Switching session tabs or opening a sibling popover closes the drawer."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _settled_console(css_host, pilot)
        store = console._ensure_console_chat_store()
        first = store.ensure_session()
        second = store.create_session(title="Second tab")
        await console._session._activate_native_console_session(first.id)
        await pilot.pause(0.05)

        drawer = console.query_one("#console-command-drawer")
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        assert drawer.is_open is True

        # Opening a sibling popover closes the drawer cleanly.
        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        voice_pop = console.query_one("#console-voice-popover")
        assert voice_pop.is_open is True

        # Re-open drawer, which closes voice popover, then switch tabs -> closes drawer.
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        assert voice_pop.is_open is False

        await console._session._activate_native_console_session(second.id)
        await pilot.pause(0.05)
        assert drawer.is_open is False


@pytest.mark.parametrize(
    "theme_name",
    ["agentic_terminal", "textual-dark", "textual-light", "high_contrast_yellow_black"],
)
@pytest.mark.asyncio
async def test_command_drawer_theme_contrast_meets_accessibility_floor(
    theme_name: str,
) -> None:
    """Highlighted rows, resting rows, disabled rows, and disabled reasons stay legible."""
    from rich.cells import cell_len
    from textual.app import ComposeResult
    from textual.color import Color
    from Tests.UI.consolidated_css import ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Console.console_command_drawer import (
        ConsoleCommandDrawer,
    )
    from tldw_chatbook.css.Themes.themes import ALL_THEMES, _contrast_ratio

    class _DrawerThemeApp(ConsolidatedCSSApp[None]):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def on_mount(self) -> None:
            for theme in ALL_THEMES:
                if theme.name not in self.available_themes:
                    self.register_theme(theme)

        def compose(self) -> ComposeResult:
            yield ConsoleCommandDrawer(id="console-command-drawer")

    def _first_ink(screen, widget) -> tuple[Color, Color]:
        strips = screen._compositor.render_strips()
        region = widget.content_region.intersection(screen.region)
        assert region.area > 0, f"Offscreen widget {widget!r}"
        for y in range(region.y, region.bottom):
            pos = 0
            for seg in strips[y]:
                width = cell_len(seg.text)
                for x in range(max(pos, region.x), min(pos + width, region.right)):
                    ch = seg.text[x - pos] if x - pos < len(seg.text) else " "
                    if ch.strip():
                        style = seg.style
                        fg = Color.from_rich_color(style.color) if style and style.color else None
                        bg = Color.from_rich_color(style.bgcolor) if style and style.bgcolor else None
                        if style is not None and style.reverse:
                            fg, bg = bg, fg
                        assert fg is not None and bg is not None
                        return fg, bg
                pos += width
        raise AssertionError(f"No ink painted in {widget!r}")

    app = _DrawerThemeApp()
    async with app.run_test(size=(90, 32)) as pilot:
        app.theme = theme_name
        await pilot.pause(0.05)
        drawer = app.query_one("#console-command-drawer", ConsoleCommandDrawer)
        drawer.open_with_entries(build_composer_menu_entries(draft_available=False))
        await pilot.pause(0.05)

        enabled_row = drawer.query_one(
            f"#console-command-drawer-row-{ACTION_ATTACH_CONTEXT} .console-command-drawer-label"
        )
        rest_row = drawer.query_one(
            f"#console-command-drawer-row-{ACTION_PASTE_IMAGE} .console-command-drawer-label"
        )
        disabled_row = drawer.query_one(
            f"#console-command-drawer-row-{ACTION_IMPROVE_CURRENT_DRAFT} .console-command-drawer-label"
        )

        hl_fg, hl_bg = _first_ink(app.screen, enabled_row)
        rest_fg, rest_bg = _first_ink(app.screen, rest_row)
        dis_fg, dis_bg = _first_ink(app.screen, disabled_row)
        assert _contrast_ratio(hl_fg, hl_bg) >= 4.5, (theme_name, "highlighted row")
        assert _contrast_ratio(rest_fg, rest_bg) >= 4.5, (theme_name, "resting row")
        assert _contrast_ratio(dis_fg, dis_bg) >= 3.0, (theme_name, "disabled row")

        # Highlight disabled row -> surfaces readable warning reason
        await pilot.press("down", "down", "down")
        await pilot.pause(0.05)
        assert drawer.highlighted_action_id == ACTION_IMPROVE_CURRENT_DRAFT
        reason_fg, reason_bg = _first_ink(
            app.screen, drawer.query_one("#console-command-drawer-reason")
        )
        assert _contrast_ratio(reason_fg, reason_bg) >= 4.5, (theme_name, "disabled reason")


@pytest.mark.asyncio
async def test_command_drawer_ascii_mode_renders_pure_ascii() -> None:
    """F-18: ascii_glyphs=True emits only pure ASCII across drawer chrome."""
    set_ascii_glyph_mode(True)
    try:
        _app, host = _ready_host()
        css_host = _CssConsoleHarness(host.app_instance)
        async with css_host.run_test(size=(80, 24)) as pilot:
            console = await _settled_console(css_host, pilot)
            await pilot.click("#console-composer-menu")
            await pilot.pause(0.05)
            drawer = console.query_one("#console-command-drawer")
            assert drawer.is_open is True
            for static in drawer.query(Static).results(Static):
                rendered = str(static.render())
                assert rendered.isascii(), f"Non-ASCII chrome in drawer: {rendered!r}"
            more_text = str(
                drawer.query_one("#console-command-drawer-more", Static).render()
            )
            assert "v more" in more_text
    finally:
        set_ascii_glyph_mode(False)


@pytest.mark.asyncio
async def test_command_drawer_restores_more_cue_after_empty_filter_clear_and_no_dup_shortcut() -> None:
    """Important 6: Clearing 'xyzzy' restores '▼ more' at 80x24 and shortcut-less disabled rows
    keep empty shortcut badge text instead of duplicating description."""
    from textual.widgets import Input

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)
    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _settled_console(css_host, pilot)
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.1)
        drawer = console.query_one("#console-command-drawer")
        more = drawer.query_one("#console-command-drawer-more", Static)
        assert "▼ more" in str(more.render())

        # Shortcut-less disabled rows keep empty shortcut column
        for disabled_id in (ACTION_IMPROVE_CURRENT_DRAFT, ACTION_GENERATE_CAPTION, ACTION_SAVE_PROMPT_DRAFT):
            row = drawer.query_one(f"#console-command-drawer-row-{disabled_id}")
            badge = row.query_one(".console-command-drawer-shortcut", Static)
            assert badge.display is False
            assert str(badge.render()) == ""

        # Filter to empty ("xyzzy") -> clears back to "" -> "▼ more" restores cleanly
        filter_input = drawer.query_one("#console-command-drawer-filter", Input)
        await pilot.press("x", "y", "z", "z", "y")
        await pilot.pause(0.05)
        assert drawer.visible_action_ids() == []
        assert "▼ more" not in str(more.render())

        for _ in range(5):
            await pilot.press("backspace")
        await pilot.pause(0.1)
        assert filter_input.value == ""
        assert len(drawer.visible_action_ids()) > 0
        assert "▼ more" in str(more.render()), str(more.render())

        # Highlighting a long-description disabled row widens reason from 1 -> 2 rows and
        # repositions drawer cleanly clear of deck & composer without clipping
        from tldw_chatbook.Widgets.Console.console_command_drawer import ConsoleCommandDrawer

        typed_drawer = console.query_one("#console-command-drawer", ConsoleCommandDrawer)
        long_entry_id = ACTION_SAVE_CHATBOOK
        long_row = typed_drawer._row_widgets[long_entry_id]
        long_row.entry = type(long_row.entry)(
            action_id=long_row.entry.action_id,
            group=long_row.entry.group,
            label=long_row.entry.label,
            description=(
                "Save this chatbook snapshot to disk after configuring all required "
                "workspace metadata fields cleanly"
            ),
            shortcut=long_row.entry.shortcut,
            enabled=False,
            search_aliases=long_row.entry.search_aliases,
        )
        typed_drawer._set_highlighted_action(long_entry_id)
        await pilot.pause(0.05)
        assert typed_drawer._reason_rows(typed_drawer._drawer_width()) == 2
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        assert typed_drawer.region.bottom <= composer.region.y
