"""End-to-end verification matrix for Console Composer Option B (ADR-375 Task 12)."""

from __future__ import annotations

from typing import Any

import pytest
from textual.color import Color
from textual.events import Paste
from textual.theme import BUILTIN_THEMES
from textual.widgets import Button, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from Tests.UI.test_theme_contrast import (
    AA,
    NON_TEXT,
    _assert_ink_readable,
    _painted,
    _painted_variables,
    _ratio,
    _resolve_color,
)
from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
from tldw_chatbook.UI.Console_Modules.draft_controller import ConsoleDraftController
from tldw_chatbook.Widgets.Console import (
    ConsoleComposerBar,
    ConsoleDraftTextArea,
)
from tldw_chatbook.Widgets.Console.console_command_popup import ConsoleCommandPopup
from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode
from tldw_chatbook.css.Themes.themes import ALL_THEMES

pytestmark = pytest.mark.bootstrap_profile

_VIEWPORTS = [(80, 24), (100, 30), (120, 40), (160, 45), (220, 50)]
_MATRIX_THEMES = (
    "agentic_terminal",
    "textual-dark",
    "textual-light",
    "paper_light",
    "high_contrast_yellow_black",
)


class _CssConsoleHarness(ConsoleHarness):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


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


@pytest.mark.asyncio
async def test_option_b_cutover_structural_contract() -> None:
    """Option B uses ConsoleDraftTextArea + ConsoleDraftController with legacy Static retired."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(160, 45)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        overflow = composer.query_one("#console-draft-overflow", Static)

        assert isinstance(editor, ConsoleDraftTextArea)
        assert isinstance(getattr(composer, "_draft_controller", None), ConsoleDraftController)
        assert list(console.query("#console-command-visible-text")) == []
        assert list(console.query("#console-command-input")) == []
        assert list(console.query("#console-composer-collapsed")) == []
        assert composer.can_focus is False
        assert editor.can_focus is True
        assert composer.draft_has_focus is True
        assert css_host.focused is editor
        assert overflow.styles.display == "none"

        for retired_attr in (
            "_draft_renderable",
            "_cell_wrap_line",
            "_visible_draft_line_slices",
            "_toggle_cursor_blink",
            "_refresh_visible_draft",
            "activate_visible_draft_screen_position",
            "suppress_next_draft_click",
        ):
            assert not hasattr(ConsoleComposerBar, retired_attr), retired_attr


@pytest.mark.parametrize("size", _VIEWPORTS, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.asyncio
async def test_option_b_five_viewport_geometry_paste_chips_tab_and_popup(
    size: tuple[int, int],
) -> None:
    """5-viewport geometry floor, PasteChip Ctrl+E / [X] / Ctrl+Z, Tab order, and popup."""
    _app, host = _ready_host()
    runtime = RawCliRuntime(lambda: True)
    runtime.arm()
    host.app_instance.raw_cli_runtime = runtime
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=size) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        chips = console.query_one("#console-status-chips")
        footer = console.query_one("#screen-footer-status")
        transcript = console.query_one("#console-native-transcript")

        row_w = composer.content_region.width
        floor = max(int(row_w * 0.55), 32)
        composer.focus()
        await pilot.pause(0.05)

        # Idle 55%/32c floor & 0-cell first-keystroke snap
        idle_w = composer.draft_viewport_width()
        assert idle_w >= floor, f"{size} idle_w={idle_w} < {floor}"
        await pilot.press("h")
        await pilot.pause(0.05)
        assert composer.draft_viewport_width() == idle_w

        # Armed Raw CLI (`! pwd`) preserves >= 55% / 32c floor
        composer.load_draft("")
        await pilot.press("!", "space", "p", "w", "d")
        await pilot.pause(0.05)
        assert composer.raw_cli_draft_authority() == "armed"
        raw_w = composer.draft_viewport_width()
        assert raw_w >= floor, f"{size} armed raw_w={raw_w} < {floor}"

        # Worst-case 80x24 vertical budget with 6-line draft, plus 1-row PASTE_CHIP tray
        if size == (80, 24):
            composer.load_draft("line 1\nline 2\nline 3\nline 4\nline 5\nline 6")
            await pilot.pause(0.1)
            assert composer.region.bottom <= footer.region.y
            assert transcript.region.height >= 10
            assert editor.region.height <= composer.effective_max_draft_rows()

        # Large paste -> PASTE_CHIP in DeckTray (no blank first line), Ctrl+E expands exact payload
        composer.load_draft("")
        await pilot.pause(0.05)
        large_paste = "\n" + "x" * 860
        css_host.post_message(Paste(large_paste))
        await pilot.pause(0.1)
        assert tray.display is True
        assert tray.region.height == 1
        assert composer.draft_text() == large_paste
        assert editor.text == "", f"Blank line leaked into editor: {editor.text!r}"
        paste_chips = composer.deck_tray_paste_chips()
        assert len(paste_chips) == 1
        if size == (80, 24):
            assert composer.region.bottom <= footer.region.y
            assert transcript.region.height >= 10

        await pilot.press("ctrl+e")
        await pilot.pause(0.1)
        assert editor.text == large_paste
        assert composer.draft_text() == large_paste
        assert composer.deck_tray_paste_chips() == ()

        # Remove PASTE_CHIP via tray [X] then restore via Ctrl+Z
        composer.load_draft("")
        await pilot.pause(0.05)
        undo_paste = "\n" + "y" * 860
        css_host.post_message(Paste(undo_paste))
        await pilot.pause(0.1)
        remove_btn = next(
            btn
            for btn in tray.query(Button)
            if str(btn.id or "").startswith("console-deck-remove-paste-")
        )
        await pilot.click(f"#{remove_btn.id}")
        await pilot.pause(0.1)
        assert composer.deck_tray_paste_chips() == ()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+z")
        await pilot.pause(0.1)
        assert len(composer.deck_tray_paste_chips()) == 1
        assert composer.draft_text() == undo_paste

        # Simultaneous worst-case at 80x24: active PASTE_CHIP tray + 6-line draft buffer
        if size == (80, 24):
            transcript_region = console.query_one("#console-transcript-region")
            composer.insert_text("line 1\nline 2\nline 3\nline 4\nline 5\nline 6")
            await pilot.pause(0.1)
            assert tray.display is True
            assert tray.region.height == 1
            assert len(composer.deck_tray_paste_chips()) == 1
            assert composer.region.bottom <= footer.region.y
            assert transcript_region.region.height >= 10
            assert transcript.region.height >= 9
            assert editor.region.height <= composer.effective_max_draft_rows()

        # Control Deck Tab walk: leaf controls only, zero container stops
        composer.focus()
        await pilot.pause(0.05)
        visited: list[str] = []
        start_focus = css_host.focused
        assert start_focus is editor
        for _ in range(12):
            await pilot.press("tab")
            await pilot.pause(0.02)
            cur = css_host.focused
            assert cur is not None
            assert cur is not composer
            assert cur is not tray
            assert cur.id != "console-composer-expanded"
            if cur is start_focus:
                break
            if cur.id:
                visited.append(cur.id)
        assert "console-composer-menu" in visited
        assert any(cid.startswith("console-deck-") for cid in visited)

        # Clickable slash command popup without tray/chips occlusion (with visible tray item)
        from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch

        composer.load_draft("")
        console._pending_console_launch_context = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Staged Doc",
            payload={"source_id": "n-1"},
            status="staged",
        )
        console._sync_console_pending_launch_surfaces()
        console._sync_console_control_bar()
        await pilot.pause(0.05)
        assert tray.display is True
        composer.focus()
        await pilot.pause(0.05)
        await pilot.press("slash")
        await pilot.pause(0.15)
        popup = console.query_one("#console-command-popup", ConsoleCommandPopup)
        assert popup.is_open is True
        assert popup.region.bottom <= tray.region.y
        assert popup.region.bottom <= chips.region.y
        # Click first popup OptionList row and verify focus returns to #console-draft-input
        await pilot.click("#console-command-popup-options", offset=(2, 0))
        await pilot.pause(0.1)
        assert css_host.focused is editor
        assert composer.draft_text().startswith("/")


@pytest.mark.asyncio
async def test_option_b_five_theme_contrast_no_color_and_ascii_chrome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 5 matrix themes + NO_COLOR=1 + ascii_glyphs=True across Option B chrome."""
    for theme_name in _MATRIX_THEMES:
        theme = next(
            t for t in (*ALL_THEMES, *BUILTIN_THEMES.values()) if t.name == theme_name
        )
        table = _painted_variables(theme)
        for surface_key in ("surface", "panel"):
            bg = Color.parse(table[surface_key])
            for token, floor in (
                ("ds-text-primary", AA),
                ("ds-status-ready-readable", AA),
                ("ds-status-warning-readable", AA),
                ("ds-status-error-readable", AA),
                ("ds-text-muted", NON_TEXT),
                ("ds-text-placeholder", NON_TEXT),
                ("ds-active-fg", NON_TEXT),
            ):
                if floor == AA:
                    _assert_ink_readable(theme, table, token, bg, token)
                else:
                    fg = _resolve_color(_painted(table, token), bg)
                    ratio = _ratio(fg.hex, bg.hex)
                    assert ratio >= floor, (
                        f"{theme_name} {token} on {surface_key}: {ratio:.2f}:1 < {floor}:1"
                    )

    set_ascii_glyph_mode(True)
    try:
        _app, host = _ready_host()
        runtime = RawCliRuntime(lambda: True)
        runtime.arm()
        host.app_instance.raw_cli_runtime = runtime
        css_host = _CssConsoleHarness(host.app_instance)

        async with css_host.run_test(size=(100, 30)) as pilot:
            for theme in ALL_THEMES:
                css_host.register_theme(theme)
            console = await _settled_console(css_host, pilot)
            composer = console.query_one("#console-native-composer", ConsoleComposerBar)
            editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
            tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
            chips = console.query_one("#console-status-chips")

            # Live theme switching across all 5 named themes
            for theme_name in _MATRIX_THEMES:
                css_host.theme = theme_name
                await pilot.pause(0.05)
                assert editor.visible is True

            # Stage multiline + overflow + PASTE_CHIP + Raw CLI under pure ASCII
            composer.load_draft("line 1\nline 2\nline 3\nline 4\nline 5")
            await pilot.pause(0.1)
            overflow = composer.query_one("#console-draft-overflow", Static)
            if overflow.display:
                overflow_plain = str(getattr(overflow.content, "plain", overflow.content))
                assert all(ord(ch) < 128 for ch in overflow_plain), overflow_plain

            composer.load_draft("")
            css_host.post_message(Paste("\n" + "z" * 860))
            await pilot.pause(0.1)
            for label_node in tray.query(Static):
                txt = str(getattr(label_node.content, "plain", label_node.content))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII tray text: {txt!r}"
            for btn in tray.query(Button):
                txt = str(getattr(btn.label, "plain", btn.label))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII tray btn: {txt!r}"
            for chip_node in chips.query(Static):
                txt = str(getattr(chip_node.content, "plain", chip_node.content))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII chip: {txt!r}"

            composer.load_draft("")
            await pilot.press("!", "space", "i", "d")
            await pilot.pause(0.05)
            for label_node in tray.query(Static):
                txt = str(getattr(label_node.content, "plain", label_node.content))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII Raw CLI tray: {txt!r}"

            # Active-run composer actions stay pure ASCII under ascii_glyphs=True
            composer.load_draft("queued turn")
            composer.sync_action_state(
                has_draft=True,
                run_active=True,
                can_save_chatbook=False,
                stop_available=True,
                queue_count=1,
                queue_owned=True,
            )
            await pilot.pause(0.05)
            for btn in composer.query(Button):
                txt = str(getattr(btn.label, "plain", btn.label))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII action btn: {txt!r}"

            # Command drawer (+ Menu) entries & hints stay pure ASCII
            await pilot.click("#console-composer-menu")
            await pilot.pause(0.05)
            drawer = console.query_one("#console-command-drawer")
            for node in drawer.query(Static):
                txt = str(getattr(node.content, "plain", node.content))
                assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII drawer text: {txt!r}"
            await pilot.press("escape")
            await pilot.pause(0.05)

        # NO_COLOR=1 pass
        monkeypatch.setenv("NO_COLOR", "1")
        _app2, host2 = _ready_host()
        css_host2 = _CssConsoleHarness(host2.app_instance)
        async with css_host2.run_test(size=(100, 30)) as pilot2:
            console2 = await _settled_console(css_host2, pilot2)
            composer2 = console2.query_one("#console-native-composer", ConsoleComposerBar)
            ed2 = composer2.query_one("#console-draft-input", ConsoleDraftTextArea)
            await pilot2.press("o", "k")
            await pilot2.pause(0.05)
            assert ed2.text == "ok"
    finally:
        set_ascii_glyph_mode(False)
