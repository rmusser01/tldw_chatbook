"""Characterisation of the Console composer keymap (decomposition wave 5).

These tests exist to pin the *observable* behaviour of the composer key
table -- the resulting `draft_text()` and `cursor_index` after a REAL key
press driven through `pilot` -- so that moving the composer-only branches
out of `ChatScreen.on_key` and into `ConsoleComposerBar.handle_console_key`
can be proven byte-for-byte behaviour-preserving. They deliberately assert
end state, never internal calls: a characterisation test that asserts
"`delete_left` was called" would pass just as happily against a broken
move.

The screen-level routing is pinned here too, because it is exactly what the
move must NOT change: `ChatScreen.on_key`'s stated policy is to "treat the
Console composer as the default printable text target", so a printable key
pressed while *nothing* is focused still has to land in the composer. That
policy stays on the screen (`_should_capture_console_input` is the gate);
only the per-key branch bodies move.

The host is the real Console screen (`test_console_dictation._ready_host`),
not a hand-built screen fixture -- the keymap is only observable through
the screen's `on_key` before the move, so anything lighter would be
characterising a reimplementation of the thing under test rather than the
thing itself.
"""

from __future__ import annotations

import time

import pytest
from textual.events import Key

from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile

APP_SIZE = (140, 42)


async def _focused_composer(host, pilot, text: str = "") -> ConsoleComposerBar:
    """Mount the ready Console, load `text`, and focus the composer."""
    console = await _mounted_console(host, pilot)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    if text:
        composer.load_draft(text)
    composer.focus()
    await pilot.pause()
    return composer


async def _clear_focus(host, pilot) -> None:
    """Clear focus once the Console's activation stops giving it to the composer.

    The activation focuses the composer more than once in the first ~0.3 s
    after it mounts. A single ``set_focus(None)`` made in that window was
    undone by the next restore, so the "nothing is focused" precondition
    below was left to chance (it raced on dev too). Clear again until focus
    stays cleared for a quiet window.
    """
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        host.set_focus(None)
        await pilot.pause(0.3)
        if host.focused is None:
            return


# ---------------------------------------------------------------------------
# Deletion keys
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backspace_deletes_the_character_left_of_the_caret():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "hello")
        assert composer.cursor_index == 5

        await pilot.press("backspace")
        await pilot.pause()

        assert composer.draft_text() == "hell"
        assert composer.cursor_index == 4


@pytest.mark.asyncio
async def test_delete_removes_the_character_right_of_the_caret():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "hello")
        composer.position_cursor_from_display_index(2)
        await pilot.pause()
        assert composer.cursor_index == 2

        await pilot.press("delete")
        await pilot.pause()

        assert composer.draft_text() == "helo"
        assert composer.cursor_index == 2


@pytest.mark.asyncio
async def test_ctrl_w_deletes_the_word_left_of_the_caret():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "hello world")

        await pilot.press("ctrl+w")
        await pilot.pause()

        assert composer.draft_text() == "hello "
        assert composer.cursor_index == len("hello ")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_u_deletes_current_line_start_while_preserving_tail():
    """ADR-375 (F-09): Ctrl+U deletes to current logical line start, preserving tail."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "throw me away")
        composer.position_cursor_from_display_index(len("throw "))
        await pilot.pause()

        await pilot.press("ctrl+u")
        await pilot.pause()

        assert composer.draft_text() == "me away"
        assert composer.cursor_index == 0

        composer.move_cursor_end()
        await pilot.press("ctrl+u")
        await pilot.pause()

        assert composer.draft_text() == ""
        assert composer.cursor_index == 0


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_c_preserves_unselected_focused_draft_and_ctrl_shift_backspace_clears_undoably():
    """ADR-375 (F-09, amending ADR-299): unselected Ctrl+C keeps the draft; Ctrl+Shift+Backspace clears it."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "throw me away")

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert composer.draft_text() == "throw me away"
        assert composer.cursor_index == len("throw me away")

        await pilot.press("ctrl+shift+backspace")
        await pilot.pause()

        assert composer.draft_text() == ""
        assert composer.cursor_index == 0

        await pilot.press("ctrl+z")
        await pilot.pause()

        assert composer.draft_text() == "throw me away"
        assert composer.cursor_index == len("throw me away")


@pytest.mark.unit
def test_ctrl_shift_backspace_handler_records_history_and_posts_draft_changed(
    monkeypatch,
):
    """ADR-375 (F-09): unselected Ctrl+C consumes cleanly without clearing; Ctrl+Shift+Backspace records undo."""
    composer = ConsoleComposerBar()
    composer.load_draft("throw me away")
    composer.has_focus = True
    posted: list[object] = []
    monkeypatch.setattr(composer, "post_message", posted.append)

    assert composer.handle_console_key(Key("ctrl+c", None)) is True
    assert composer.draft_text() == "throw me away"
    assert composer.cursor_index == len("throw me away")
    assert posted == []
    assert composer.undo() is False

    assert composer.handle_console_key(Key("ctrl+shift+backspace", None)) is True
    assert composer.draft_text() == ""
    assert composer.cursor_index == 0
    assert len(posted) == 1
    message = posted[0]
    assert isinstance(message, ConsoleComposerBar.DraftChanged)
    assert message.composer is composer
    assert message.is_insertion is False
    assert composer.undo() is True
    assert composer.draft_text() == "throw me away"


# ---------------------------------------------------------------------------
# Caret movement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_left_and_right_step_the_caret_without_changing_the_draft():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "abcdef")

        await pilot.press("left")
        await pilot.press("left")
        await pilot.pause()
        assert composer.cursor_index == 4

        await pilot.press("right")
        await pilot.pause()
        assert composer.cursor_index == 5
        assert composer.draft_text() == "abcdef"


@pytest.mark.asyncio
async def test_home_and_end_jump_the_caret_to_the_draft_bounds():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "abcdef")

        await pilot.press("home")
        await pilot.pause()
        assert composer.cursor_index == 0

        await pilot.press("end")
        await pilot.pause()
        assert composer.cursor_index == 6
        assert composer.draft_text() == "abcdef"


@pytest.mark.asyncio
async def test_up_and_down_step_visual_rows_inside_a_multiline_draft():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "first\nsecond\nthird")
        # rows: "first" [0,5)  "second" [6,12)  "third" [13,18)
        composer.position_cursor_from_display_index(13 + 2)
        await pilot.pause()
        assert composer.cursor_index == 15

        # Not on the last visual row after the first Up, so history recall
        # declines and ordinary caret movement gets its chance.
        await pilot.press("up")
        await pilot.pause()
        assert composer.cursor_index == 6 + 2

        await pilot.press("down")
        await pilot.pause()
        assert composer.cursor_index == 13 + 2
        assert composer.draft_text() == "first\nsecond\nthird"


@pytest.mark.asyncio
async def test_up_on_the_first_visual_row_never_moves_the_caret():
    """Row 0 hands Up (single-line) / Alt+Up (multiline) to history recall without moving caret."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "single")
        composer.set_prompt_history(None)
        composer.position_cursor_from_display_index(3)
        await pilot.pause()

        await pilot.press("up")
        await pilot.pause()

        assert composer.cursor_index == 3

        composer.load_draft("first\nsecond")
        composer.position_cursor_from_display_index(3)
        await pilot.pause()

        await pilot.press("alt+up")
        await pilot.pause()

        assert composer.cursor_index == 3


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_a_selects_the_entire_draft():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "select all of me")
        assert composer.has_full_draft_selection() is False

        await pilot.press("ctrl+a")
        await pilot.pause()

        assert composer.has_full_draft_selection() is True
        assert composer.draft_text() == "select all of me"


# ---------------------------------------------------------------------------
# Undo / redo
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_z_undoes_a_typed_run_and_ctrl_shift_z_redoes_it():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)

        await pilot.press("h", "i")
        await pilot.pause()
        assert composer.draft_text() == "hi"

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == ""

        await pilot.press("ctrl+shift+z")
        await pilot.pause()
        assert composer.draft_text() == "hi"


@pytest.mark.asyncio
async def test_ctrl_e_expands_a_collapsed_paste_in_place():
    """Owner decision 2026-10-30: Ctrl+E expands a token; Enter only sends."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot)
        pasted = "P" * (composer.paste_collapse_threshold + 1)
        composer.insert_pasted_text(pasted)
        await pilot.pause()

        editor = composer.query_one("#console-draft-input")
        assert editor.text == ""
        chips = composer.deck_tray_paste_chips()
        assert len(chips) == 1
        assert chips[0].char_count == len(pasted)

        await pilot.press("ctrl+e")
        await pilot.pause()

        assert editor.text == pasted
        assert composer.deck_tray_paste_chips() == ()
        assert composer.draft_text() == pasted
        assert composer.cursor_index == len(pasted)


# ---------------------------------------------------------------------------
# Screen-level routing that the move must NOT change
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_printable_key_reaches_the_composer_while_nothing_is_focused():
    """`on_key`'s policy: the composer is the default printable text target."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await _clear_focus(host, pilot)
        assert host.focused is None

        await pilot.press("z")
        await pilot.pause()

        assert composer.draft_text() == "z"
        assert composer.cursor_index == 1


@pytest.mark.asyncio
async def test_an_edit_key_reaches_the_composer_while_nothing_is_focused():
    """TASK-33622.2: edit keys never mutate an unfocused draft; typing focuses it first."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("abc")
        await _clear_focus(host, pilot)
        assert host.focused is None

        await pilot.press("left", "backspace")
        await pilot.pause()

        assert composer.draft_text() == "abc"
        assert host.focused is None

        await pilot.press("d")
        await pilot.pause()

        assert composer.draft_has_focus is True
        assert composer.draft_text() == "abcd"
        await pilot.press("left", "backspace")
        await pilot.pause()
        assert composer.draft_text() == "abd"
        assert composer.cursor_index == 2


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_c_does_not_clear_the_draft_while_nothing_is_focused():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep me")
        await _clear_focus(host, pilot)
        assert host.focused is None

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert composer.draft_text() == "keep me"


# ---------------------------------------------------------------------------
# ADR-375 (F-09): Safe CUA Ctrl+C / Ctrl+Shift+Backspace / line-start Ctrl+U
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_c_without_selection_preserves_draft(monkeypatch):
    """ADR-375 (F-09): unselected Ctrl+C never clears or mutates the draft."""
    _, host = _ready_host()
    notices: list[tuple[str, str]] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda msg, **kw: notices.append((str(msg), str(kw.get("severity", "")))),
    )
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "important unsent prompt")
        assert composer.has_full_draft_selection() is False

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert composer.draft_text() == "important unsent prompt"
        assert composer.cursor_index == len("important unsent prompt")
        assert any("Select text to copy." in msg for msg, _ in notices), notices


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_shift_backspace_clears_draft_and_is_undoable(monkeypatch):
    """ADR-375 (F-09): Ctrl+Shift+Backspace clears non-empty draft with undo + toast."""
    _, host = _ready_host()
    notices: list[tuple[str, str]] = []
    monkeypatch.setattr(
        host,
        "notify",
        lambda msg, **kw: notices.append((str(msg), str(kw.get("severity", "")))),
    )
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "clear me safely")

        await pilot.press("ctrl+shift+backspace")
        await pilot.pause()

        assert composer.draft_text() == ""
        assert composer.cursor_index == 0
        assert any("Ctrl+Z to undo" in msg for msg, _ in notices), notices

        await pilot.press("ctrl+z")
        await pilot.pause()

        assert composer.draft_text() == "clear me safely"
        assert composer.cursor_index == len("clear me safely")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_u_deletes_only_to_start_of_current_line_not_tail():
    """ADR-375 (F-09): Ctrl+U deletes only from current logical line start to caret."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        # 1. Single-line mid-caret: keeps text after the caret.
        composer = await _focused_composer(host, pilot, "alpha beta gamma")
        composer.position_cursor_from_display_index(len("alpha "))
        await pilot.pause()
        assert composer.cursor_index == len("alpha ")

        await pilot.press("ctrl+u")
        await pilot.pause()

        assert composer.draft_text() == "beta gamma"
        assert composer.cursor_index == 0

        # 2. Multi-line row 2 mid-caret: keeps line 1 and everything after caret.
        multiline = "first line\nsecond mid tail\nthird line"
        composer.load_draft(multiline)
        caret_pos = len("first line\nsecond ")
        composer.position_cursor_from_display_index(caret_pos)
        await pilot.pause()
        assert composer.cursor_index == caret_pos

        await pilot.press("ctrl+u")
        await pilot.pause()

        assert composer.draft_text() == "first line\nmid tail\nthird line"
        assert composer.cursor_index == len("first line\n")

        # Undo restores exact pre-kill draft and caret position.
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.draft_text() == multiline
        assert composer.cursor_index == caret_pos


@pytest.mark.unit
def test_ctrl_u_handles_collapsed_paste_segments_safely():
    """Ctrl+U deletes collapsed tokens on the current line cleanly and keeps earlier lines."""
    composer = ConsoleComposerBar(paste_collapse_threshold=10)
    composer.has_focus = True
    composer.load_draft("line0\n")
    pasted = "pasted line1\npasted line2"
    composer.insert_pasted_text(pasted)
    composer.insert_text(" tail")
    caret_pos = len("line0\n") + len(pasted) + len(" ")
    composer.set_cursor_index(caret_pos)
    assert composer.cursor_index == caret_pos

    assert composer.handle_console_key(Key("ctrl+u", None)) is True
    assert composer.draft_text() == "line0\ntail"
    assert composer.cursor_index == len("line0\n")
    assert composer.undo() is True
    assert composer.draft_text() == f"line0\n{pasted} tail"
    assert composer.cursor_index == caret_pos


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_ctrl_c_passes_through_to_screen_copy_when_screen_text_is_selected(
    monkeypatch,
):
    """ADR-375 (F-09): focused unselected Ctrl+C passes through to Screen.copy_text."""
    _, host = _ready_host()
    copied: list[str] = []
    notices: list[tuple[str, str]] = []
    monkeypatch.setattr(host, "copy_to_clipboard", copied.append)
    monkeypatch.setattr(
        host,
        "notify",
        lambda msg, **kw: notices.append((str(msg), str(kw.get("severity", "")))),
    )
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "keep my draft")
        console = host.screen_stack[-1]
        monkeypatch.setattr(console, "get_selected_text", lambda: "transcript snippet")
        assert composer.has_full_draft_selection() is False

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert copied == ["transcript snippet"]
        assert composer.draft_text() == "keep my draft"
        assert composer.cursor_index == len("keep my draft")
        assert not any("Select text to copy." in msg for msg, _ in notices), notices
