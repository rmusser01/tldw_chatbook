"""Unit and Pilot tests for ConsoleDraftTextArea (ADR-375 Phase 3, Task 11)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Literal

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Button

from tldw_chatbook.config import DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD
from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
    resolve_placeholder_color,
)
from tldw_chatbook.UI.Console_Modules.draft_controller import ConsoleDraftController
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode


@pytest.fixture(autouse=True)
def _reset_ascii_glyph_mode():
    """Keep process-wide ASCII glyph toggle clean around each test."""
    set_ascii_glyph_mode(False)
    yield
    set_ascii_glyph_mode(False)


def test_lazy_export_and_css_source_consolidation():
    """ConsoleDraftTextArea must load lazily from Widgets.Console without DEFAULT_CSS."""
    module_name = "tldw_chatbook.Widgets.Console.console_draft_text_area"
    import tldw_chatbook.Widgets.Console as console_widgets

    prev_mod = sys.modules.pop(module_name, None)
    prev_attr = console_widgets.__dict__.pop("ConsoleDraftTextArea", None)
    try:
        assert "ConsoleDraftTextArea" in console_widgets.__all__
        assert module_name not in sys.modules

        cls = console_widgets.ConsoleDraftTextArea
        assert module_name in sys.modules
        assert "DEFAULT_CSS" not in cls.__dict__
        assert "CSS" not in cls.__dict__

        src = Path(inspect.getfile(cls)).read_text(encoding="utf-8")
        assert "bright_black" not in src
    finally:
        if prev_mod is not None:
            sys.modules[module_name] = prev_mod
        if prev_attr is not None:
            setattr(console_widgets, "ConsoleDraftTextArea", prev_attr)


def test_defaults_and_clean_bindings_exclude_textual_traps():
    """ConsoleDraftTextArea must drop f6/f7/ctrl+k/pageup/pagedown traps."""
    from tldw_chatbook.Widgets.Console.console_draft_text_area import (
        ConsoleDraftTextArea,
    )

    editor = ConsoleDraftTextArea()
    assert editor.soft_wrap is True
    assert editor.show_line_numbers is False
    assert editor.tab_behavior == "focus"
    assert editor.show_cursor is True
    assert editor.highlight_cursor_line is False
    assert editor.compact is True
    assert editor.max_rows == 6
    assert editor.collapse_large_pastes is True
    assert editor.paste_collapse_threshold == DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD
    assert editor.show_vertical_scrollbar is False

    bound_keys = set(editor._bindings.key_to_bindings.keys())
    for forbidden in ("f6", "f7", "ctrl+k", "pageup", "pagedown"):
        assert forbidden not in bound_keys
    assert editor._bindings.key_to_bindings["ctrl+a"][0].action == "select_all"
    assert editor._bindings.key_to_bindings["ctrl+e"][0].action == "expand_paste_chip"


class _DraftHarnessApp(App):
    """Minimal mounted host app capturing ConsoleDraftTextArea events and chords."""

    BINDINGS = [
        Binding("f6", "record_chord('f6')", show=False),
        Binding("ctrl+k", "record_chord('ctrl+k')", show=False),
        Binding("pageup", "record_chord('pageup')", show=False),
        Binding("pagedown", "record_chord('pagedown')", show=False),
        Binding("alt+m", "record_chord('alt+m')", show=False),
        Binding("ctrl+g", "record_chord('ctrl+g')", show=False),
        Binding("escape", "record_chord('escape')", show=False),
    ]

    def __init__(
        self,
        *,
        text: str = "",
        placeholder: str = "",
        max_rows: int = 6,
        controller: ConsoleDraftController | None = None,
        with_neighbor: bool = False,
        screen_selection: str | None = None,
        before_key_callback=None,
    ) -> None:
        super().__init__()
        self._init_text = text
        self._init_placeholder = placeholder
        self._init_max_rows = max_rows
        self._init_controller = controller
        self._with_neighbor = with_neighbor
        self._screen_selection = screen_selection
        self._before_key_callback = before_key_callback

        self.submits: int = 0
        self.submit_voice_flags: list[bool] = []
        self.captured_pastes: list[tuple[str, int]] = []
        self.expand_requests: int = 0
        self.history_requests: list[tuple[Literal[-1, 1], bool]] = []
        self.ghost_accepts: list[str] = []
        self.draft_clears: int = 0
        self.draft_cleared_flags: list[bool] = []
        self.copy_without_selection_count: int = 0
        self.undo_requests: int = 0
        self.overflow_events: list[tuple[int, int, int, int]] = []
        self.chords: list[str] = []

    def compose(self) -> ComposeResult:
        from tldw_chatbook.Widgets.Console.console_draft_text_area import (
            ConsoleDraftTextArea,
        )

        with Vertical():
            yield ConsoleDraftTextArea(
                self._init_text,
                id="console-draft-input",
                placeholder=self._init_placeholder,
                max_rows=self._init_max_rows,
                controller=self._init_controller,
                before_key_callback=self._before_key_callback,
            )
            if self._with_neighbor:
                yield Button("Next focus", id="next-focus")

    def on_mount(self) -> None:
        editor = self.editor
        if self._screen_selection is not None:
            selected = self._screen_selection
            self.screen.get_selected_text = lambda: selected  # type: ignore[method-assign]
        editor.focus()

    @property
    def editor(self):
        from tldw_chatbook.Widgets.Console.console_draft_text_area import (
            ConsoleDraftTextArea,
        )

        return self.query_one("#console-draft-input", ConsoleDraftTextArea)

    def action_record_chord(self, chord: str) -> None:
        self.chords.append(chord)

    def on_console_draft_text_area_submit_requested(self, event) -> None:
        self.submits += 1
        self.submit_voice_flags.append(bool(event.voice_barge_handled))

    def on_console_draft_text_area_large_paste_captured(self, event) -> None:
        self.captured_pastes.append((event.text, event.insert_offset))

    def on_console_draft_text_area_expand_paste_chip_requested(self, _event) -> None:
        self.expand_requests += 1

    def on_console_draft_text_area_history_recall_requested(self, event) -> None:
        self.history_requests.append((event.direction, event.explicit_chord))

    def on_console_draft_text_area_ghost_text_accepted(self, event) -> None:
        self.ghost_accepts.append(event.accepted_text)

    def on_console_draft_text_area_draft_cleared(self, event) -> None:
        self.draft_clears += 1
        self.draft_cleared_flags.append(bool(event.cleared_text))

    def on_console_draft_text_area_copy_without_selection(self, _event) -> None:
        self.copy_without_selection_count += 1

    def on_console_draft_text_area_undo_requested(self, _event) -> None:
        self.undo_requests += 1

    def on_console_draft_text_area_overflow_changed(self, event) -> None:
        self.overflow_events.append(
            (event.lines_above, event.lines_below, event.total_lines, event.current_row)
        )


@pytest.mark.asyncio
async def test_cua_selection_word_home_end_and_goal_column_memory():
    """Verify Shift+Right, Ctrl+A, word jumps, Home/End, Ctrl+Home/End, and vertical goal column."""
    app = _DraftHarnessApp(text="  alpha beta\nhi\n123456789012")
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        editor.cursor_location = (0, 2)
        await pilot.press("shift+right", "shift+right")
        assert editor.selected_text == "al"

        await pilot.press("ctrl+a")
        assert editor.selected_text == "  alpha beta\nhi\n123456789012"

        await pilot.press("ctrl+home")
        assert editor.cursor_location == (0, 0)
        assert editor.selected_text == ""

        await pilot.press("ctrl+end")
        assert editor.cursor_location == (2, 12)

        await pilot.press("end")
        assert editor.cursor_location == (2, 12)
        await pilot.press("home")
        assert editor.cursor_location == (2, 0)

        # Leading spaces: Home goes directly to (0, 0), not smart-home col 2
        editor.cursor_location = (0, 7)
        await pilot.press("home")
        assert editor.cursor_location == (0, 0)

        # Word jumps via Ctrl+Right / Ctrl+Left / Alt+F / Alt+B
        editor.cursor_location = (0, 2)
        await pilot.press("ctrl+right")
        assert editor.cursor_location[1] > 2
        await pilot.press("ctrl+left")
        assert editor.cursor_location == (0, 2)
        await pilot.press("alt+f")
        assert editor.cursor_location[1] > 2
        await pilot.press("alt+b")
        assert editor.cursor_location == (0, 2)

        # Goal-column memory across short middle line
        editor.cursor_location = (0, 8)
        editor.record_cursor_width()
        await pilot.press("down")
        assert editor.cursor_location == (1, 2)
        await pilot.press("down")
        assert editor.cursor_location == (2, 8)


@pytest.mark.asyncio
async def test_cua_deletes_clipboard_and_undoable_clear():
    """Verify Ctrl+U tail preservation, Ctrl+Shift+Backspace + Ctrl+Z restore, and safe Ctrl+C/X."""
    app = _DraftHarnessApp(text="hello world tail")
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        # Ctrl+U deletes (row, 0) to caret ONLY, keeping tail intact
        editor.cursor_location = (0, 11)
        await pilot.press("ctrl+u")
        assert editor.text == " tail"
        assert editor.cursor_location == (0, 0)

        # Ctrl+U at col 0 must NOT merge lines or eat previous line's newline
        editor.load_text("top\nbottom")
        editor.cursor_location = (1, 0)
        await pilot.press("ctrl+u")
        assert editor.text == "top\nbottom"

        # Unselected Ctrl+C never wipes draft and emits CopyWithoutSelection
        editor.load_text("keep me safe")
        editor.cursor_location = (0, 4)
        await pilot.press("ctrl+c")
        assert editor.text == "keep me safe"
        assert app.copy_without_selection_count == 1

        # Unselected Ctrl+X does not delete a line
        await pilot.press("ctrl+x")
        assert editor.text == "keep me safe"

        # Selected Ctrl+C copies without clearing; selected Ctrl+X cuts to clipboard
        await pilot.press("ctrl+a", "ctrl+c")
        assert app.clipboard == "keep me safe"
        assert editor.text == "keep me safe"

        editor.cursor_location = (0, 0)
        await pilot.press("shift+right", "shift+right", "shift+right", "shift+right", "ctrl+x")
        assert app.clipboard == "keep"
        assert editor.text == " me safe"

        # Ctrl+Shift+Backspace clears via undoable replace, Ctrl+Z restores it!
        await pilot.press("ctrl+shift+backspace")
        assert editor.text == ""
        assert app.draft_clears == 1
        assert app.draft_cleared_flags == [True]

        # Repeating Ctrl+Shift+Backspace on an already-empty draft marks cleared_text=False
        await pilot.press("ctrl+shift+backspace")
        assert editor.text == ""
        assert app.draft_clears == 2
        assert app.draft_cleared_flags == [True, False]

        await pilot.press("ctrl+z")
        assert editor.text == " me safe"

        # Ctrl+Shift+Z redoes the clear; repeated Ctrl+Z reaches empty stack -> UndoRequested
        await pilot.press("ctrl+shift+z")
        assert editor.text == ""
        await pilot.press("ctrl+z")
        assert editor.text == " me safe"
        await pilot.press("ctrl+z")
        await pilot.press("ctrl+z")
        # Once undo stack drains, next Ctrl+Z posts UndoRequested
        prev_requests = app.undo_requests
        for _ in range(4):
            await pilot.press("ctrl+z")
        assert app.undo_requests > prev_requests


@pytest.mark.asyncio
async def test_screen_selection_ctrl_c_does_not_emit_copy_without_selection():
    """When screen holds selected text, unselected editor Ctrl+C bubbles to screen."""
    app = _DraftHarnessApp(text="draft untouched", screen_selection="transcript clip")
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+c")
        assert app.editor.text == "draft untouched"
        assert app.copy_without_selection_count == 0


@pytest.mark.asyncio
async def test_enter_submits_multiline_and_global_keys_not_swallowed():
    """Enter submits; Shift+Enter & Ctrl+J insert newline; Tab/F6/Ctrl+K/PageUp/Down/Alt+M pass."""
    app = _DraftHarnessApp(text="hello", with_neighbor=True)
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()
        editor.cursor_location = (0, 5)

        await pilot.press("enter")
        assert app.submits == 1
        assert editor.text == "hello"

        await pilot.press("shift+enter")
        assert editor.text == "hello\n"

        await pilot.press("ctrl+j")
        assert editor.text == "hello\n\n"

        for chord in ("f6", "ctrl+k", "pageup", "pagedown", "alt+m", "ctrl+g", "escape"):
            await pilot.press(chord)
        assert app.chords == ["f6", "ctrl+k", "pageup", "pagedown", "alt+m", "ctrl+g", "escape"]
        assert "m" not in editor.text

        # Tab focuses next widget and never inserts \t
        await pilot.press("tab")
        assert editor.has_focus is False
        assert app.query_one("#next-focus", Button).has_focus is True
        assert "\t" not in editor.text


@pytest.mark.asyncio
async def test_paste_interception_and_adr094_provenance():
    """Large pastes intercept cleanly; small pastes never arm ADR-094 `! ` whereas physical typing does."""
    controller = ConsoleDraftController()
    app = _DraftHarnessApp(controller=controller)
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        large = "\n" + ("x" * 860)
        editor.post_message(events.Paste(large))
        await pilot.pause()
        assert editor.text == ""
        assert [p for p, _ in app.captured_pastes] == [large]
        assert app.captured_pastes[0][1] == 0

        # Multiline >= 6 lines also intercepts even if < 500 chars
        six_lines = "a\nb\nc\nd\ne\nf\ng"
        editor.post_message(events.Paste(six_lines))
        await pilot.pause()
        assert editor.text == ""
        assert app.captured_pastes[-1] == (six_lines, 0)

        # Ctrl+V clipboard fallback intercepts large paste too
        app.copy_to_clipboard(large)
        await pilot.press("ctrl+v")
        assert editor.text == ""
        assert len(app.captured_pastes) == 3

        # Small paste "! ls" inserts normally and NEVER arms ADR-094 raw_cli_prefix_typed
        editor.post_message(events.Paste("! ls -la"))
        await pilot.pause()
        assert editor.text == "! ls -la"
        assert controller.text == "! ls -la"
        assert controller.raw_cli_prefix_typed is False

        # Clear, then physically type "! " -> ADR-094 MUST arm
        await pilot.press("ctrl+shift+backspace")
        assert editor.text == ""
        await pilot.press("!", "space")
        assert editor.text == "! "
        assert controller.raw_cli_prefix_typed is True


@pytest.mark.asyncio
async def test_auto_growth_1_to_6_and_3_plus_symmetric_overflow():
    """Verify height caps 1..3 & 1..6, scroll_y tracking, overflow badge, and ASCII fallback."""
    app = _DraftHarnessApp(text="", max_rows=6)
    async with app.run_test(size=(60, 24)) as pilot:
        editor = app.editor
        await pilot.pause()
        assert editor.styles.height is not None
        assert editor.styles.height.value == 1

        editor.text = "one\ntwo\nthree"
        await pilot.pause()
        assert editor.styles.height.value == 3

        editor.text = "\n".join(f"line {i}" for i in range(12))
        await pilot.pause()
        assert editor.styles.height.value == 6
        assert editor.show_vertical_scrollbar is False

        editor.cursor_location = (0, 0)
        assert editor.lines_above == 0
        assert editor.lines_below > 0
        assert editor.overflow_badge_text().startswith("↓ +")

        editor.cursor_location = (11, 0)
        assert editor.lines_above > 0
        assert editor.lines_below == 0
        assert editor.overflow_badge_text().startswith("↑ +")

        # ASCII mode transforms badge glyphs via resolve_chrome_glyphs
        set_ascii_glyph_mode(True)
        assert editor.overflow_badge_text().startswith("^ +")
        editor.cursor_location = (0, 0)
        assert editor.overflow_badge_text().startswith("v +")
        set_ascii_glyph_mode(False)

        # Compact viewport cap set_max_rows(3) shrinks height to 3
        editor.set_max_rows(3)
        await pilot.pause()
        assert editor.styles.height.value == 3
        assert len(app.overflow_events) >= 1


@pytest.mark.asyncio
async def test_ctrl_e_history_recall_ghost_text_and_placeholder_rendering():
    """Verify Ctrl+E, history recall guards, Right ghost accept, and non-bright_black rendering."""
    app = _DraftHarnessApp(
        text="first\nsecond",
        placeholder="Ask anything… (Ctrl+E expand)",
    )
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        # Ctrl+E emits ExpandPasteChipRequested instead of jumping to line end
        editor.cursor_location = (0, 1)
        await pilot.press("ctrl+e")
        assert app.expand_requests == 1
        assert editor.cursor_location == (0, 1)

        # Plain Up on row 0 of multiline draft MUST NOT emit HistoryRecallRequested
        editor.cursor_location = (0, 2)
        await pilot.press("up")
        assert app.history_requests == []

        # Alt+Up / Alt+Down emit explicit_chord=True even on multiline draft
        await pilot.press("alt+up", "alt+down")
        assert app.history_requests == [(-1, True), (1, True)]

        # Plain Up on single-line/empty draft recalls history; Down only while history_navigating
        app.history_requests.clear()
        editor.load_text("git")
        editor.cursor_location = (0, 3)
        await pilot.press("down")
        assert app.history_requests == []
        await pilot.press("up")
        assert app.history_requests == [(-1, False)]

        editor.set_history_navigating(True)
        await pilot.press("down")
        assert app.history_requests == [(-1, False), (1, False)]

        # Right at document end accepts ghost_text
        editor.set_history_navigating(False)
        editor.ghost_text = " status"
        await pilot.pause()
        line_strip = editor.render_line(0)
        assert "git status" in line_strip.text
        for segment in line_strip:
            if segment.style and segment.style.color:
                assert segment.style.color.name != "bright_black"

        await pilot.press("right")
        assert editor.text == "git status"
        assert editor.ghost_text == ""
        assert app.ghost_accepts == [" status"]

        # Empty placeholder uses ASCII ellipsis under set_ascii_glyph_mode(True) & theme placeholder token
        editor.load_text("")
        set_ascii_glyph_mode(True)
        await pilot.pause()
        ph_strip = editor.render_line(0)
        assert "Ask anything..." in ph_strip.text
        assert "…" not in ph_strip.text
        expected_color = resolve_placeholder_color(app.theme_variables)
        if expected_color != "dim":
            assert any(
                seg.style
                and seg.style.color
                and seg.style.color.name.lower() == expected_color.lower()
                for seg in ph_strip
                if "anything" in seg.text
            )


@pytest.mark.asyncio
async def test_cua_word_deletes_shift_doc_select_and_small_ctrl_v_paste():
    """Verify word deletes, Shift+Home/End/Ctrl+Home/End select, and small Ctrl+V ADR-094 safety."""
    controller = ConsoleDraftController()
    app = _DraftHarnessApp(text="alpha beta\ngamma", controller=controller)
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        # Shift+Home / Shift+End and Ctrl+Shift+Home / Ctrl+Shift+End selection
        editor.move_cursor((0, 5))
        await pilot.press("shift+home")
        assert editor.selected_text == "alpha"
        await pilot.press("home", "shift+end")
        assert editor.selected_text == "alpha beta"
        editor.move_cursor((1, 2))
        await pilot.press("ctrl+shift+home")
        assert editor.selected_text == "alpha beta\nga"
        editor.move_cursor((0, 6))
        await pilot.press("ctrl+shift+end")
        assert editor.selected_text == "beta\ngamma"

        # Word deletes: Ctrl+Backspace, Ctrl+W, Ctrl+Delete
        editor.load_text("one two three four")
        editor.move_cursor((0, 13))
        await pilot.press("ctrl+backspace")
        assert editor.text == "one two  four"
        await pilot.press("ctrl+delete")
        assert editor.text == "one two "
        await pilot.press("ctrl+w")
        assert editor.text == "one "

        # Small Ctrl+V paste of "! id" inserts literally without arming ADR-094 `! `
        editor.load_text("")
        app.copy_to_clipboard("! id")
        await pilot.press("ctrl+v")
        assert editor.text == "! id"
        assert controller.text == "! id"
        assert controller.raw_cli_prefix_typed is False


@pytest.mark.asyncio
async def test_draft_input_modular_css_clears_focus_border_and_outline():
    """Mounted #console-draft-input keeps border=none unfocused/focused even if compact=False."""
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Widgets.Console.console_draft_text_area import (
        ConsoleDraftTextArea,
    )

    class StyledHostApp(App):
        CSS_PATH = TldwCli.CSS_PATH

        def compose(self) -> ComposeResult:
            yield Button("Other", id="other-focus")
            yield ConsoleDraftTextArea("hi", id="console-draft-input", compact=False)

    app = StyledHostApp()
    async with app.run_test(size=(80, 24)) as pilot:
        other = app.query_one("#other-focus", Button)
        editor = app.query_one("#console-draft-input", ConsoleDraftTextArea)
        other.focus()
        await pilot.pause()
        assert editor.has_focus is False
        assert editor.styles.border_top[0] in ("", "none")
        assert editor.styles.border_bottom[0] in ("", "none")

        editor.focus()
        await pilot.pause()
        assert editor.has_focus is True
        assert editor.styles.border_top[0] in ("", "none")
        assert editor.styles.border_bottom[0] in ("", "none")
        assert editor.styles.outline_top[0] in ("", "none")


@pytest.mark.asyncio
async def test_cursor_stays_visible_when_newlines_exceed_max_rows():
    """Shift+Enter and Ctrl+J past max_rows=3 must keep caret inside visible viewport."""
    app = _DraftHarnessApp(text="", max_rows=3)
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()

        await pilot.press("a", "shift+enter", "b", "shift+enter", "c")
        assert editor.styles.height.value == 3
        assert editor.lines_above == 0
        assert editor.lines_below == 0

        await pilot.press("shift+enter")
        assert editor.cursor_location == (3, 0)
        assert editor.lines_above == 1
        assert editor.lines_below == 0

        await pilot.press("ctrl+j")
        assert editor.cursor_location == (4, 0)
        assert editor.lines_above == 2
        assert editor.lines_below == 0

        # Switching to an overflowing draft with cursor at bottom scrolls cleanly
        editor.load_draft_text(
            "\n".join(f"row {idx}" for idx in range(8)),
            cursor_location=(7, 5),
        )
        await pilot.pause()
        assert editor.lines_above > 0
        assert editor.lines_below == 0

        # Soft-wrapping a single line past max_rows=3 also keeps caret scrolled into view
        editor.load_text("")
        await pilot.pause()
        editor.insert("w" * 210)
        await pilot.pause()
        assert editor.total_visual_lines > 3
        assert editor.styles.height.value == 3
        assert editor.lines_above > 0
        assert editor.lines_below == 0


@pytest.mark.asyncio
async def test_load_text_and_load_draft_text_clear_stale_ghost_text():
    """load_text('') and load_draft_text('') must clear ghost_text so Right is a no-op."""
    # Standalone mode
    app = _DraftHarnessApp(text="git")
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        await pilot.pause()
        editor.move_cursor((0, 3))
        editor.ghost_text = " status"
        await pilot.pause()

        editor.load_text("")
        await pilot.pause()
        assert editor.ghost_text == ""
        await pilot.press("right")
        assert editor.text == ""
        assert app.ghost_accepts == []

        editor.load_text("git")
        editor.move_cursor((0, 3))
        editor.ghost_text = " diff"
        await pilot.pause()
        editor.load_draft_text("")
        await pilot.pause()
        assert editor.ghost_text == ""
        await pilot.press("right")
        assert editor.text == ""
        assert app.ghost_accepts == []

    # Controller-attached mode with prompt history: load_text resets controller before ghost sync
    controller = ConsoleDraftController(history=["git status"])
    app_ctrl = _DraftHarnessApp(text="git", controller=controller)
    async with app_ctrl.run_test(size=(60, 20)) as pilot:
        editor = app_ctrl.editor
        await pilot.pause()
        editor.move_cursor((0, 3))
        await pilot.pause()
        assert editor.ghost_text == " status"

        # Recalling/loading fresh draft must clear history_index & ghost_text cleanly
        controller.recall_history(-1, multiline=False, explicit_chord=True, current_cursor=(0, 3))
        assert controller.history_index == -1
        editor.load_text("")
        await pilot.pause()
        assert controller.history_index == 0
        assert controller.text == ""
        assert editor.ghost_text == ""
        await pilot.press("right")
        assert editor.text == ""
        assert app_ctrl.ghost_accepts == []


@pytest.mark.asyncio
async def test_before_key_callback_runs_before_consumption_and_skips_escape():
    """before_key_callback must fire before consumption on printable/enter/edit keys, never Escape."""
    seen: list[str] = []
    app = _DraftHarnessApp(text="", before_key_callback=seen.append)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()

        await pilot.press("x", "backspace", "shift+enter", "ctrl+j", "enter", "escape")
        await pilot.pause()

        assert seen == ["x", "backspace", "shift+enter", "ctrl+j", "enter"]
        assert app.submits == 1
        assert app.submit_voice_flags == [True]
        assert app.chords == ["escape"]


@pytest.mark.asyncio
async def test_empty_clipboard_paste_is_noop_and_paste_chip_suppresses_ghost_text():
    """Empty clipboard Ctrl+V causes zero edit churn; staged PasteChips suppress ghost text."""
    intercepted: list[str] = []
    controller = ConsoleDraftController(history=["fix the tests"])
    app = _DraftHarnessApp(text="", controller=controller)
    async with app.run_test(size=(60, 20)) as pilot:
        editor = app.editor
        editor._paste_interceptor = lambda text: (intercepted.append(text), True)[1]
        await pilot.pause()

        # Empty clipboard Ctrl+V returns early without interceptor or edit_serial bump
        serial_before = controller.edit_serial
        app.copy_to_clipboard("")
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert intercepted == []
        assert controller.edit_serial == serial_before
        assert editor.text == ""

        # Typing matching prefix shows ghost_text; staging a PasteChip suppresses it cleanly
        await pilot.press("f", "i")
        await pilot.pause()
        assert editor.ghost_text == "x the tests"

        editor.load_text("")
        controller.stage_paste_or_file("LARGE CHIP PAYLOAD", origin="paste", insert_anchor=0)
        await pilot.press("f", "i")
        await pilot.pause()
        assert editor.text == "fi"
        assert editor.ghost_text == ""
        await pilot.press("right")
        await pilot.pause()
        assert editor.text == "fi"
        assert app.ghost_accepts == []
