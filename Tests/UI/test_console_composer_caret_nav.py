"""Vertical (up/down) caret movement in the Console composer.

The composer already grows to `MAX_DRAFT_ROWS` (8) wrapped rows, but the
caret could only move left/right/home/end -- never up/down -- inside a
wrapped or multi-line draft. `ConsoleComposerBar.move_cursor_up`/
`move_cursor_down` add row-stepping caret movement; `ChatScreen.on_key`
routes the "up"/"down" keys into them, consuming the event only when the
move actually happened (the composer has no goal-column memory across
moves, and the first/last visual row is a real boundary, not a wrap-around).

All widget-level and routed tests below run at app size (120, 30).
`ConsoleComposerBar._draft_render_width()` reads the mounted Static's own
region, so tests that call `move_cursor_up`/`move_cursor_down` -- not just
the pure wrap classmethods -- need a real mount at a known size AND must read
the real render width off the mounted widget themselves: it is NOT the
`WIDTH` pure-function literal `test_console_composer_overflow.py` uses for
its own unmounted calls (see that module's warning on `WIDTH` -- a
post-rebase composer width change silently broke hand-computed offsets here
that had assumed the two always matched).
"""

from __future__ import annotations

import pytest
from textual.events import Key

from Tests.UI.test_console_composer_overflow import _CssTrueConsoleHarness
from Tests.UI.test_console_dictation import _mounted_console
from Tests.UI.test_console_dictation import _ready_host as _base_ready_host
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea

APP_SIZE = (120, 30)


def _ready_host():
    app, host = _base_ready_host()
    app.console_prompt_history_factory = lambda: PromptHistory(
        "/nonexistent/caret_nav_prompt_history.jsonl"
    )
    return app, host


# ---------------------------------------------------------------------------
# Widget-level: explicit multi-line drafts (real `\n` line breaks)
# ---------------------------------------------------------------------------


async def _focused_composer(host, pilot, text: str) -> ConsoleComposerBar:
    console = await _mounted_console(host, pilot)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    composer.load_draft(text)
    composer.focus()
    await pilot.pause()
    return composer


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_up_from_mid_row_two_lands_on_the_same_column_in_row_one():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(
            host, pilot, "first line here\nsecond row of text\nthird line content"
        )
        # row0 "first line here"        (15 chars) -> [0, 15)
        # row1 "second row of text"     (18 chars) -> [16, 34)
        # row2 "third line content"     (18 chars) -> [35, 53)
        composer.set_cursor_index(35 + 5)
        assert composer.cursor_index == 40

        moved = composer.move_cursor_up()
        await pilot.pause()

        assert moved is True
        assert composer.cursor_index == 16 + 5


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_down_mirrors_up_back_to_the_same_column_in_row_two():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(
            host, pilot, "first line here\nsecond row of text\nthird line content"
        )
        # See row offsets in the mirrored Up test above.
        composer.set_cursor_index(16 + 5)
        assert composer.cursor_index == 21

        moved = composer.move_cursor_down()
        await pilot.pause()

        assert moved is True
        assert composer.cursor_index == 35 + 5


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_up_from_the_first_row_returns_false_and_moves_nothing():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "only one row\nsecond row")
        composer.set_cursor_index(4)
        before = composer.cursor_index

        moved = composer.move_cursor_up()
        await pilot.pause()

        assert moved is False
        assert composer.cursor_index == before


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_down_from_the_last_row_returns_false_and_moves_nothing():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "first row\nlast row here")
        # cursor lands at the end (last row) by default via `load_draft`.
        before = composer.cursor_index
        assert before == len("first row\nlast row here")

        moved = composer.move_cursor_down()
        await pilot.pause()

        assert moved is False
        assert composer.cursor_index == before


def test_middle_collapsed_paste_uses_the_actual_predecessor_and_maps_caret():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_text("tail")
    composer.set_cursor_index(len(first))

    composer.insert_pasted_text(second)

    assert composer.draft_text() == first + second + "tail"
    assert composer.cursor_index == len(first) + len(second)
    assert [seg.text for seg in composer.capture_draft_snapshot().segments] == [
        first,
        second,
        "tail",
    ]


def test_collapsed_paste_before_first_segment_has_no_synthetic_prefix_boundary():
    pasted = "P" * 80
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.load_draft("tail")
    composer.set_cursor_index(0)

    composer.insert_pasted_text(pasted)

    assert composer.draft_text() == pasted + "tail"
    assert composer.cursor_index == len(pasted)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_up_from_a_long_rows_column_fifty_clamps_into_a_twenty_char_row():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        row0 = "12345678901234567890"  # 20 chars -> [0, 20)
        row1 = "A" * 55  # -> [21, 76)
        composer = await _focused_composer(host, pilot, f"{row0}\n{row1}")
        composer.set_cursor_index(21 + 50)
        assert composer.cursor_index == 71

        moved = composer.move_cursor_up()
        await pilot.pause()

        assert moved is True
        # Clamped to row0's own length (20), i.e. row0's end -- not the raw
        # column-50 offset carried over unclamped.
        assert composer.cursor_index == 20


# ---------------------------------------------------------------------------
# Widget-level: a single soft-wrapped (no explicit `\n`) long line
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_up_across_a_soft_wrapped_line_lands_on_the_same_column():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        text = "".join(str(i % 10) for i in range(210))
        composer = await _focused_composer(host, pilot, text)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        wrapped_rows = editor.wrapped_document.get_sections(0)
        assert len(wrapped_rows) > 1
        row0_len = len(wrapped_rows[0])
        assert len(wrapped_rows[1]) > 30

        composer.set_cursor_index(row0_len + 30)
        assert composer.cursor_index == row0_len + 30

        moved = composer.move_cursor_up()
        await pilot.pause()

        assert moved is True
        assert composer.cursor_index == 30


# ---------------------------------------------------------------------------
# Routed: ChatScreen.on_key -> composer.move_cursor_up/move_cursor_down
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_pilot_press_up_and_down_move_the_real_caret():
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "line0\nline1\nline2")
        # row0 "line0" -> [0, 5); row1 "line1" -> [6, 11); row2 "line2" -> [12, 17)
        composer.set_cursor_index(12 + 2)
        assert composer.cursor_index == 14

        await pilot.press("up")
        await pilot.pause()
        assert composer.cursor_index == 6 + 2

        await pilot.press("up")
        await pilot.pause()
        assert composer.cursor_index == 0 + 2

        await pilot.press("down")
        await pilot.pause()
        assert composer.cursor_index == 6 + 2


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_pilot_press_up_on_the_first_row_leaves_the_caret_untouched():
    """Side-effect signal only (fragile to prove non-consumption this way
    alone -- the unit-style test below asserts the actual conditional-stop
    routing behavior directly)."""
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        composer = await _focused_composer(host, pilot, "only one row")
        before = composer.cursor_index

        await pilot.press("up")
        await pilot.pause()

        assert composer.cursor_index == before


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_on_key_only_consumes_up_and_down_when_the_move_actually_happened(
    monkeypatch,
):
    """Unit-style verification of `ChatScreen.on_key`'s conditional-consume
    branch, independent of any cursor side effect: the routing must call
    `event.stop()`/`event.prevent_default()` if and only if
    `move_cursor_up`/`move_cursor_down` returned True.

    A mutation that makes the routing consume unconditionally (`event.stop()`
    called regardless of the move's return value) fails the False-return
    assertions here.
    """
    _, host = _ready_host()
    async with host.run_test(size=APP_SIZE) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("some draft text")
        composer.focus()
        await pilot.pause()

        monkeypatch.setattr(composer, "move_cursor_up", lambda: False)
        not_consumed_up = Key("up", None)
        console.on_key(not_consumed_up)
        assert not_consumed_up._stop_propagation is False
        assert not_consumed_up._no_default_action is False

        monkeypatch.setattr(composer, "move_cursor_down", lambda: False)
        not_consumed_down = Key("down", None)
        console.on_key(not_consumed_down)
        assert not_consumed_down._stop_propagation is False
        assert not_consumed_down._no_default_action is False

        monkeypatch.setattr(composer, "move_cursor_up", lambda: True)
        consumed_up = Key("up", None)
        console.on_key(consumed_up)
        assert consumed_up._stop_propagation is True
        assert consumed_up._no_default_action is True

        monkeypatch.setattr(composer, "move_cursor_down", lambda: True)
        consumed_down = Key("down", None)
        console.on_key(consumed_down)
        assert consumed_down._stop_propagation is True
        assert consumed_down._no_default_action is True


# ---------------------------------------------------------------------------
# Windowed drafts (>MAX_DRAFT_ROWS): the caret-following window must re-window on Up
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_moving_up_above_the_visible_window_scrolls_it_to_follow_the_caret():
    """>MAX_DRAFT_ROWS-row draft: walking caret up scrolls ConsoleDraftTextArea back to LINE0."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=APP_SIZE) as pilot:
        text = "\n".join(f"LINE{i}" for i in range(10))
        composer = await _focused_composer(host, pilot, text)
        assert composer.cursor_index == len(text)  # row9 (LINE9), the tail.

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        initial_row0 = editor.render_line(0).text
        assert "LINE0" not in initial_row0

        for _ in range(9):
            assert composer.move_cursor_up() is True
            await pilot.pause()

        assert composer.cursor_index == 5
        final_row0 = editor.render_line(0).text
        assert "LINE0" in final_row0

        assert composer.move_cursor_up() is False
        await pilot.pause()
        assert composer.cursor_index == 5
        assert "LINE0" in editor.render_line(0).text


def _visual_caret_rowcol(editor: ConsoleDraftTextArea) -> tuple[int, int]:
    """Return (visual_row, visual_column) from ConsoleDraftTextArea's wrapped document."""
    x, y = editor.wrapped_document.location_to_offset(editor.cursor_location)
    return y, x


def _wrapped_row_slices(text: str, editor: ConsoleDraftTextArea) -> list[tuple[int, int, str]]:
    """Return ``(start_offset, end_offset, row_text)`` for each soft-wrapped row."""
    rows = editor.wrapped_document.get_sections(0)
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for row_text in rows:
        start = pos
        end = start + len(row_text)
        spans.append((start, end, row_text))
        pos = end
    return spans


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_down_across_soft_wrapped_rows_matches_wrapped_caret_including_column_zero():
    """Down across soft-wrapped rows lands at the same visual column (clamped at end)."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=APP_SIZE) as pilot:
        text = "".join(str(i % 10) for i in range(210))
        composer = await _focused_composer(host, pilot, text)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        slices = _wrapped_row_slices(text, editor)
        assert len(slices) >= 3
        assert len(slices) <= ConsoleComposerBar.MAX_DRAFT_ROWS
        row0_start, _row0_end, row0_text = slices[0]
        row1_start, _row1_end, row1_text = slices[1]

        for column in (0, 1, 10, len(row0_text) // 2, len(row0_text) - 1):
            composer.set_cursor_index(row0_start + column)
            await pilot.pause()
            assert _visual_caret_rowcol(editor) == (0, column), column

            moved = composer.move_cursor_down()
            await pilot.pause()

            expected_column = min(column, len(row1_text))
            expected_index = row1_start + expected_column
            assert moved is True, column
            assert composer.cursor_index == expected_index, column
            assert _visual_caret_rowcol(editor) == (1, expected_column), column

        penultimate_index, last_index = len(slices) - 2, len(slices) - 1
        pen_start, _pen_end, pen_text = slices[penultimate_index]
        last_start, _last_end, last_text = slices[last_index]
        assert len(last_text) < len(pen_text)
        late_column = len(pen_text) - 1
        composer.set_cursor_index(pen_start + late_column)
        await pilot.pause()
        assert _visual_caret_rowcol(editor) == (penultimate_index, late_column)

        moved = composer.move_cursor_down()
        await pilot.pause()

        expected_column = len(last_text)
        assert moved is True
        assert composer.cursor_index == last_start + expected_column
        assert _visual_caret_rowcol(editor) == (last_index, expected_column)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_up_from_the_first_column_after_a_whitespace_wrap_boundary_ascends():
    """Up from visual column 0 on row 1 after a whitespace soft wrap ascends to row 0."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=APP_SIZE) as pilot:
        text = "the quick brown fox jumps over the lazy dog by the winding river " * 3
        composer = await _focused_composer(host, pilot, text)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        slices = _wrapped_row_slices(text, editor)
        assert len(slices) >= 2
        assert slices[0][1] == slices[1][0]

        boundary_index = slices[1][0]
        composer.set_cursor_index(boundary_index)
        await pilot.pause()

        assert _visual_caret_rowcol(editor) == (1, 0)

        moved = composer.move_cursor_up()
        await pilot.pause()

        assert moved is True
        assert composer.cursor_index == slices[0][0]
        assert _visual_caret_rowcol(editor) == (0, 0)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_windowed_draft_with_unequal_row_lengths_clamps_while_climbing():
    """Windowed (>MAX_DRAFT_ROWS) draft clamps across short middle rows while climbing."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=APP_SIZE) as pilot:
        rows = [
            "SENT0",
            "B" * 20,
            "C",
            "D" * 15,
            "E" * 7,
            "F" * 7,
            "G" * 7,
            "H" * 7,
            "II",
        ]
        text = "\n".join(rows)
        composer = await _focused_composer(host, pilot, text)
        assert composer.cursor_index == len(text)

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        initial_painted = "".join(
            editor.render_line(row).text for row in range(editor.size.height)
        )
        assert "SENT0" not in initial_painted

        # TextArea keeps goal-column memory (col 2 across the "C" valley row -> row1 col 2 == 8, row0 col 2 == 2).
        expected_after_each_up = [71, 63, 55, 47, 31, 28, 8, 2]

        for expected in expected_after_each_up:
            assert composer.move_cursor_up() is True
            await pilot.pause()
            assert composer.cursor_index == expected

        assert "SENT0" in editor.render_line(0).text
        assert _visual_caret_rowcol(editor) == (0, 2)

        assert composer.move_cursor_up() is False
        assert composer.cursor_index == 2


# ---------------------------------------------------------------------------
# Fix round 2 (review): LOW findings -- a no-op boundary Up/Down must still
# collapse a full-draft selection and break undo-coalescing, exactly like
# every other move method's own boundary case (`move_cursor_left` at index
# 0, `move_cursor_right` at the draft's end). Pure unmounted-widget tests,
# following `test_console_composer_undo.py`'s own established convention.
# ---------------------------------------------------------------------------


def test_noop_up_collapses_a_full_draft_selection_so_typing_inserts_not_replaces():
    composer = ConsoleComposerBar()
    composer.load_draft("hello")
    composer.select_all_draft()
    assert composer.has_full_draft_selection() is True

    moved = composer.move_cursor_up()  # single row -- boundary, no-op.

    assert moved is False
    assert composer.has_full_draft_selection() is False
    composer.insert_text("X")
    assert composer.draft_text() == "helloX"  # inserted at the caret, not a replace.


def test_noop_down_breaks_typed_run_coalescing_like_every_other_cursor_key():
    composer = ConsoleComposerBar()
    for character in "ab":
        composer.insert_text(character)
    assert composer.draft_text() == "ab"

    moved = composer.move_cursor_down()  # single row -- boundary, no-op.

    assert moved is False
    for character in "cd":
        composer.insert_text(character)
    assert composer.draft_text() == "abcd"

    # Two separate undo arcs ("cd" then "ab"), not one combined "abcd" --
    # proves the no-op broke coalescing between the two typed runs.
    assert composer.undo() is True
    assert composer.draft_text() == "ab"
    assert composer.undo() is True
    assert composer.draft_text() == ""
    assert composer.undo() is False


# ---------------------------------------------------------------------------
# Fix round 3 (re-review): LOW-A -- clamping to a soft-wrap-CONTIGUOUS target
# row's own full length lands the offset on the NEXT row's column 0 (the two
# rows share that exact source offset with no separator between them), which
# `_row_index_for_canonical_offset` -- and the painted glyph -- both resolve
# to the next row, not the intended target. Zero on explicit-newline drafts,
# where a row's own separator gives "end of row" a distinct offset.
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_clamp_into_a_soft_wrap_contiguous_row_stays_on_that_row_not_the_next():
    """Up/Down near end of a neighbor row clamping onto a shorter valley row stays on valley row."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=APP_SIZE) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.pause()
        composer.load_draft("probe")
        await pilot.pause()
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        width = composer.draft_viewport_width()

        text = f"{'A' * width} BB {'C' * width}"
        composer.load_draft(text)
        composer.focus()
        await pilot.pause()

        slices = _wrapped_row_slices(text, editor)
        assert len(slices) == 3
        assert len(slices) <= ConsoleComposerBar.MAX_DRAFT_ROWS
        row0, row1, row2 = slices
        assert row0[1] == row1[0]
        assert row1[1] == row2[0]
        assert len(row0[2]) - 1 >= len(row1[2])
        assert len(row2[2]) - 1 >= len(row1[2])

        column = len(row1[2])

        composer.set_cursor_index(row2[0] + column)
        await pilot.pause()
        moved_up = composer.move_cursor_up()
        await pilot.pause()
        assert moved_up is True
        assert _visual_caret_rowcol(editor)[0] == 1
        assert composer.cursor_index <= row1[1]

        composer.set_cursor_index(row0[0] + column)
        await pilot.pause()
        moved_down = composer.move_cursor_down()
        await pilot.pause()
        assert moved_down is True
        assert _visual_caret_rowcol(editor)[0] == 1
        assert composer.cursor_index <= row1[1]
