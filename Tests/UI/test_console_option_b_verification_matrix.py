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
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.UI.Console_Modules.draft_controller import (
    ComposerTransactionValidationError,
    ConsoleDraftController,
    classify_console_raw_draft,
)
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
        elif size == (100, 30):
            # 7-line draft at (100, 30) (max_rows=3) scrolled to middle row shows both ↑ and ↓ cues
            composer.load_draft("\n".join(f"line {i}" for i in range(1, 8)))
            editor.move_cursor((3, 0))
            await pilot.pause(0.1)
            overflow = composer.query_one("#console-draft-overflow", Static)
            assert overflow.display is True
            overflow_plain = str(getattr(overflow.content, "plain", overflow.content))
            assert "↑ +" in overflow_plain and "↓ +" in overflow_plain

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

        # Control Deck Tab & Shift+Tab walk: leaf controls only, zero container stops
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
        assert any(cid in {"console-send-message", "console-dictation"} for cid in visited)
        assert any(cid.startswith("console-deck-") for cid in visited)

        visited_back: list[str] = []
        for _ in range(12):
            await pilot.press("shift+tab")
            await pilot.pause(0.02)
            cur = css_host.focused
            assert cur is not None
            assert cur is not composer
            assert cur is not tray
            assert cur.id != "console-composer-expanded"
            if cur is start_focus:
                break
            if cur.id:
                visited_back.append(cur.id)
        assert "console-composer-menu" in visited_back
        assert any(cid in {"console-send-message", "console-dictation"} for cid in visited_back)
        assert any(cid.startswith("console-deck-") for cid in visited_back)

        # F6 / Shift+F6 pane walk + auto-dismissal of open command drawer
        await pilot.press("f6")
        await pilot.pause(0.05)
        assert console._console_workbench_focus_id_for_widget(css_host.focused) == "console-top-bar"
        await pilot.press("shift+f6")
        await pilot.pause(0.05)
        assert css_host.focused is editor

        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        drawer = console.query_one("#console-command-drawer")
        assert drawer.is_open is True
        await pilot.press("f6")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert console._console_workbench_focus_id_for_widget(css_host.focused) == "console-top-bar"
        await pilot.press("shift+f6")
        await pilot.pause(0.05)
        assert css_host.focused is editor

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

            # Stage 7-line multiline overflow at (100, 30) (max_rows=3) scrolled to middle row under pure ASCII
            composer.load_draft("\n".join(f"line {i}" for i in range(1, 8)))
            editor.move_cursor((3, 0))
            await pilot.pause(0.1)
            overflow = composer.query_one("#console-draft-overflow", Static)
            assert overflow.display is True
            overflow_plain = str(getattr(overflow.content, "plain", overflow.content))
            assert "^ +" in overflow_plain and "v +" in overflow_plain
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

        set_ascii_glyph_mode(False)

        # NO_COLOR=1 pass covering draft, DeckTray, StatusChips, and CommandDrawer
        monkeypatch.setenv("NO_COLOR", "1")
        _app2, host2 = _ready_host()
        css_host2 = _CssConsoleHarness(host2.app_instance)
        async with css_host2.run_test(size=(100, 30)) as pilot2:
            console2 = await _settled_console(css_host2, pilot2)
            composer2 = console2.query_one("#console-native-composer", ConsoleComposerBar)
            ed2 = composer2.query_one("#console-draft-input", ConsoleDraftTextArea)
            tray2 = console2.query_one("#console-deck-tray", ConsoleDeckTray)
            chips2 = console2.query_one("#console-status-chips")

            assert "nocolor" in css_host2.pseudo_classes
            await pilot2.press("o", "k")
            await pilot2.pause(0.05)
            assert ed2.text == "ok"

            css_host2.post_message(Paste("NO_COLOR_" + "n" * 600))
            await pilot2.pause(0.1)
            assert tray2.display is True
            assert len(composer2.deck_tray_paste_chips()) == 1
            tray2_text = " ".join(
                str(getattr(node.content, "plain", node.content))
                for node in tray2.query(Static)
            )
            assert "Pasted text" in tray2_text

            assert chips2.display is True
            assert chips2.rendered_plain_text().strip()

            await pilot2.click("#console-composer-menu")
            await pilot2.pause(0.05)
            drawer2 = console2.query_one("#console-command-drawer")
            assert drawer2.is_open is True
            assert drawer2.visible_action_ids()
            drawer2_labels = [
                str(getattr(node.content, "plain", node.content))
                for node in drawer2.query(Static)
                if node.display
            ]
            assert any(label.strip() for label in drawer2_labels)
            await pilot2.press("escape")
            await pilot2.pause(0.05)
            assert drawer2.is_open is False
    finally:
        set_ascii_glyph_mode(False)


@pytest.mark.asyncio
async def test_option_b_raw_cli_selection_large_paste_clear_undo_and_mid_draft_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix Round 1 regressions: selection-replacing large paste ADR-094 disarm,
    DraftCleared.cleared_text undo/idempotency, and mid-draft large-paste cursor math.
    """
    _app, host = _ready_host()
    runtime = RawCliRuntime(lambda: True)
    runtime.arm()
    host.app_instance.raw_cli_runtime = runtime
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 42)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        await pilot.pause(0.05)

        # 1. Critical 2: ADR-094 disarm when large paste replaces a selection
        await pilot.press("!", "space", "l", "s", "space", "f", "o", "o")
        await pilot.pause(0.05)
        assert composer.raw_cli_prefix_typed is True
        assert str(composer.query_one("#console-send-message", Button).label) == "Run (Host)"

        await pilot.press("shift+left", "shift+left", "shift+left")
        assert editor.selected_text == "foo"
        large_bad = "line1\n" + ("x" * 600)
        css_host.post_message(Paste(large_bad))
        await pilot.pause(0.1)

        assert composer.raw_cli_prefix_typed is False
        assert composer.draft_text() == "! ls " + large_bad
        stash = composer.capture_draft_stash()
        assert stash is not None
        assert classify_console_raw_draft(stash).kind == "chat"
        assert str(composer.query_one("#console-send-message", Button).label) == "Send"

        # 2. Important 1a: clear-text -> large-paste -> DraftCleared -> Ctrl+Z restores chip
        composer.load_draft("")
        await pilot.press("h", "e", "l", "l", "o")
        editor.action_clear_draft()
        await pilot.pause(0.05)
        assert composer.draft_text() == ""

        chip_payload = "chunk\n" + ("p" * 600)
        css_host.post_message(Paste(chip_payload))
        await pilot.pause(0.1)
        assert len(composer.deck_tray_paste_chips()) == 1
        assert composer.draft_text() == chip_payload

        editor.action_clear_draft()
        await pilot.pause(0.05)
        assert composer.draft_text() == ""
        assert composer.deck_tray_paste_chips() == ()

        await pilot.press("ctrl+z")
        await pilot.pause(0.05)
        assert len(composer.deck_tray_paste_chips()) == 1
        assert composer.draft_text() == chip_payload

        # 3. Important 1b: double clear (both Ctrl+Shift+Backspace and DraftCleared) emits no second toast/DraftChanged
        notifications: list[str] = []
        draft_changed_events: list[bool] = []
        monkeypatch.setattr(
            composer,
            "notify",
            lambda message, **_kwargs: notifications.append(str(message)),
        )
        orig_post_draft = composer._post_draft_changed

        def _spy_post_draft(*, is_insertion: bool) -> None:
            draft_changed_events.append(is_insertion)
            orig_post_draft(is_insertion=is_insertion)

        monkeypatch.setattr(composer, "_post_draft_changed", _spy_post_draft)
        composer.load_draft("x")
        await pilot.pause(0.05)
        notifications.clear()
        draft_changed_events.clear()

        await pilot.press("ctrl+shift+backspace")
        await pilot.pause(0.05)
        first_notices = len(notifications)
        first_events = len(draft_changed_events)
        assert first_notices == 1
        assert first_events == 1

        await pilot.press("ctrl+shift+backspace")
        await pilot.pause(0.05)
        assert len(notifications) == first_notices
        assert len(draft_changed_events) == first_events

        composer.load_draft("y")
        await pilot.pause(0.05)
        notifications.clear()
        draft_changed_events.clear()
        editor.action_clear_draft()
        await pilot.pause(0.05)
        clear_notices = len(notifications)
        clear_events = len(draft_changed_events)
        assert clear_notices == 1
        assert clear_events == 2  # TextArea.Changed clear + DraftCleared(cleared_text=True)

        editor.action_clear_draft()
        await pilot.pause(0.05)
        assert len(notifications) == clear_notices
        assert len(draft_changed_events) == clear_events

        # 4. Important 2: mid-draft large paste & multi-chip same-anchor insert cursor_index
        monkeypatch.undo()
        composer.load_draft("hello world")
        composer.set_cursor_index(6)
        await pilot.pause(0.05)

        first_big = "FIRST_" + ("A" * 600)
        css_host.post_message(Paste(first_big))
        await pilot.pause(0.1)
        assert composer.draft_text() == f"hello {first_big}world"
        assert composer.cursor_index == 6 + len(first_big)

        await pilot.press("left")
        await pilot.pause(0.05)
        assert composer.cursor_index == 6

        second_big = "SECOND_" + ("B" * 600)
        css_host.post_message(Paste(second_big))
        await pilot.pause(0.1)
        assert composer.draft_text() == f"hello {second_big}{first_big}world"
        assert [c.char_count for c in composer.deck_tray_paste_chips()] == [
            len(second_big),
            len(first_big),
        ]
        assert composer.cursor_index == 6 + len(second_big)

        # Selection replacement mid-draft also leaves exact cursor_index after chip
        composer.load_draft("hello foo world")
        editor.move_cursor((0, 6))
        await pilot.press("shift+right", "shift+right", "shift+right")
        assert editor.selected_text == "foo"
        mid_big = "MID_" + ("C" * 600)
        css_host.post_message(Paste(mid_big))
        await pilot.pause(0.1)
        assert composer.draft_text() == f"hello {mid_big} world"
        assert composer.cursor_index == 6 + len(mid_big)


@pytest.mark.asyncio
async def test_option_b_voice_barge_in_before_consumption_and_escape_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix Round 1 Critical 1: focused #console-draft-input notifies hands-free & realtime
    before key consumption (including Enter once-only) while preserving Escape priority."""
    from types import SimpleNamespace

    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 42)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        assert css_host.focused is editor

        hf_keys = 0
        hf_exits = 0
        rt_keys: list[str] = []

        class _HandsFreeCtrl:
            def on_composer_key(self) -> None:
                nonlocal hf_keys
                hf_keys += 1

            def on_exit_request(self) -> None:
                nonlocal hf_exits
                hf_exits += 1

        fake_hf = SimpleNamespace(controller=_HandsFreeCtrl(), tick_timer=None)
        monkeypatch.setattr(console._hands_free, "_console_hands_free", fake_hf)

        def _fake_rt_handle_key(key: str) -> bool:
            rt_keys.append(key)
            return key == "escape"

        monkeypatch.setattr(console._realtime, "handle_key", _fake_rt_handle_key)

        await pilot.press("x", "backspace")
        await pilot.pause(0.05)
        assert editor.text == ""
        assert hf_keys == 2
        assert rt_keys == ["x", "backspace"]

        await pilot.press("enter")
        await pilot.pause(0.05)
        assert hf_keys == 3
        assert rt_keys == ["x", "backspace", "enter"]

        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: True)
        await pilot.press("z")
        await pilot.pause(0.05)
        assert hf_keys == 3
        assert rt_keys == ["x", "backspace", "enter"]

        monkeypatch.setattr(console, "_console_setup_modal_blocking", lambda: False)
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert hf_exits == 1
        assert hf_keys == 3
        assert rt_keys == ["x", "backspace", "enter"]
        assert editor.has_focus is True


@pytest.mark.asyncio
async def test_option_b_mounted_anchor_cursor_side_snapshot_staleness_and_restore() -> None:
    """Important 1: mounted caret left of anchored PasteChip stays exact across snapshot/staleness/restore."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 42)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        await pilot.pause(0.05)

        composer.load_draft("hello world")
        composer.set_cursor_index(6)
        payload = "ANCHORED_" + ("A" * 600)
        css_host.post_message(Paste(payload))
        await pilot.pause(0.1)
        assert composer.cursor_index == 6 + len(payload)

        # Step left across chip boundary -> caret sits left of chip (index 6)
        await pilot.press("left")
        await pilot.pause(0.05)
        assert composer.cursor_index == 6
        assert composer._cursor_canon_override == 6

        left_snap = composer.capture_draft_snapshot()
        assert left_snap.cursor_index == composer.cursor_index == 6

        # Stepping right across chip boundary invalidates staleness on validate, apply & replace
        await pilot.press("right")
        await pilot.pause(0.05)
        assert composer.cursor_index == 6 + len(payload)
        proj = composer.project_snapshot_for_model(left_snap, request_nonce="mounted-side-1")
        rewritten = proj.text.replace("hello", "hi")

        with pytest.raises(ComposerTransactionValidationError, match="stale"):
            composer.validate_improvement(left_snap, rewritten)
        with pytest.raises(ComposerTransactionValidationError, match="stale"):
            composer.apply_improvement(left_snap, rewritten)
        with pytest.raises(ComposerTransactionValidationError, match="stale"):
            composer.replace_snapshot_as_paste(left_snap, "replacement")

        # restore_snapshot restores exact left caret side on mounted composer & editor
        composer.restore_snapshot(left_snap)
        await pilot.pause(0.05)
        assert composer.cursor_index == 6
        assert composer._cursor_canon_override == 6
        assert editor.cursor_location == (0, 6)
        restored = composer.capture_draft_snapshot()
        assert (
            restored.segments,
            restored.cursor_index,
            restored.selection,
            restored.edit_serial,
        ) == (
            left_snap.segments,
            left_snap.cursor_index,
            left_snap.selection,
            left_snap.edit_serial,
        )


@pytest.mark.asyncio
async def test_option_b_mounted_paste_chip_suppresses_ghost_completion_and_right_key() -> None:
    """Important 2: staging a PasteChip clears ghost_text and Right never accepts false completion."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 42)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        history = PromptHistory("/nonexistent/prompt_history.jsonl")
        history._entries = [{"input": "fix the tests", "timestamp": 0.0}]
        history._loaded = True
        composer.set_prompt_history(history)
        composer.focus()
        await pilot.pause(0.05)

        await pilot.press("f", "i")
        await pilot.pause(0.05)
        assert editor.ghost_text == "x the tests"

        payload = "LARGE_PASTE_" + ("G" * 600)
        css_host.post_message(Paste(payload))
        await pilot.pause(0.1)
        assert len(composer.deck_tray_paste_chips()) == 1
        assert editor.ghost_text == ""
        assert composer.accept_ghost_text() is False

        await pilot.press("right")
        await pilot.pause(0.05)
        assert "x the tests" not in composer.draft_text()
        assert composer.draft_text() == "fi" + payload

        # Moving left then right steps cleanly across the chip without ghost completion
        await pilot.press("left")
        await pilot.pause(0.05)
        assert composer.cursor_index == 2
        assert editor.ghost_text == ""
        await pilot.press("right")
        await pilot.pause(0.05)
        assert composer.cursor_index == 2 + len(payload)
        assert composer.draft_text() == "fi" + payload


@pytest.mark.asyncio
async def test_option_b_f6_and_shift_f6_dismiss_open_drawer_and_voice_popover() -> None:
    """Important 3: F6 / Shift+F6 dismiss open CommandDrawer and ActionPopover while moving pane focus."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 42)) as pilot:
        console = await _settled_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        drawer = console.query_one("#console-command-drawer")
        voice_pop = console.query_one("#console-voice-popover")

        # 1. CommandDrawer + F6 -> dismisses drawer and moves focus to top bar
        await pilot.click("#console-composer-menu")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        await pilot.press("f6")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert console._console_workbench_focus_id_for_widget(css_host.focused) == "console-top-bar"

        # 2. CommandDrawer + Shift+F6 -> dismisses drawer and returns focus cleanly to workbench
        composer.focus()
        await pilot.pause(0.05)
        await pilot.press("alt+.")
        await pilot.pause(0.05)
        assert drawer.is_open is True
        await pilot.press("shift+f6")
        await pilot.pause(0.05)
        assert drawer.is_open is False
        assert css_host.focused is editor

        # 3. ConsoleVoicePopover + F6 -> dismisses popover and moves focus to top bar
        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.05)
        assert voice_pop.is_open is True
        await pilot.press("f6")
        await pilot.pause(0.05)
        assert voice_pop.is_open is False
        assert console._console_workbench_focus_id_for_widget(css_host.focused) == "console-top-bar"

        # 4. ConsoleVoicePopover + Shift+F6 -> dismisses popover and focuses composer
        composer.focus()
        await pilot.pause(0.05)
        await pilot.click("#console-dictation-menu-trigger")
        await pilot.pause(0.05)
        assert voice_pop.is_open is True
        await pilot.press("shift+f6")
        await pilot.pause(0.05)
        assert voice_pop.is_open is False
        assert css_host.focused is editor
