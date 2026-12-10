"""Mounted regressions for the collapsible Console composer."""

import inspect
import re
import time
from itertools import pairwise
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from textual.app import App, ComposeResult
from textual.widgets import Button, Static

from Tests.UI.test_console_native_chat_flow import (
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Widgets.Console import ConsoleComposerBar, ConsoleTranscript
from Tests.UI.consolidated_css import APP_STYLESHEETS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_STYLESHEET = _REPO_ROOT / "tldw_chatbook/css/features/_console.tcss"
_BUNDLED_STYLESHEET = _REPO_ROOT / "tldw_chatbook/css/tldw_cli_modular.tcss"


class _ComposerGeometryApp(App[None]):
    """Mount a composer with the production stylesheet for geometry assertions."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, *, collapsed: bool = False) -> None:
        super().__init__()
        self._initially_collapsed = collapsed

    def compose(self) -> ComposeResult:
        yield ConsoleComposerBar(
            id="console-native-composer",
            collapsed=self._initially_collapsed,
        )


class _BundledConsoleGeometryHarness(ConsoleHarness):
    """Mount the full Console with the generated production stylesheet."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.asyncio
async def test_improvement_recovery_row_tracks_exact_composer_lifecycle() -> None:
    app = _ComposerGeometryApp()

    async with app.run_test(size=(80, 24)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)

        def apply_replacement() -> None:
            composer.load_draft("Draft answer")
            snapshot = composer.capture_draft_snapshot()
            assert composer.replace_snapshot_as_paste(snapshot, "Improved answer")

        def assert_recovery(visible: bool) -> None:
            row = composer.query_one("#console-prompt-improvement-recovery")
            assert row.display is visible
            assert (
                composer.query_one("#console-prompt-improvement-undo", Button).disabled
                is not visible
            )
            assert (
                composer.query_one(
                    "#console-prompt-improvement-review", Button
                ).disabled
                is not visible
            )

        apply_replacement()
        await pilot.pause()
        assert_recovery(True)

        # ADR-210 Step 1 retired collapse; set_collapsed is a compat no-op.
        composer.set_collapsed(True)
        await pilot.pause()
        assert composer.collapsed is False
        assert_recovery(True)
        assert composer.improvement_undo_available

        composer.insert_text("!")
        await pilot.pause()
        assert_recovery(False)
        assert composer.improvement_comparison() is None

        apply_replacement()
        assert composer.stash_draft_for_send() is not None
        await pilot.pause()
        assert_recovery(False)

        apply_replacement()
        composer.load_draft(composer.draft_text())
        await pilot.pause()
        assert_recovery(False)


def _ready_console_host() -> _BundledConsoleGeometryHarness:
    app = _build_test_app()
    _configure_native_ready_console(app)
    return _BundledConsoleGeometryHarness(app)


async def _mounted_console(host: ConsoleHarness, pilot):
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, "#console-native-composer")
    return console


async def _seed_overflowing_transcript(console, pilot):
    """Populate enough multi-line rows to exercise transcript scrolling."""
    store = console._ensure_console_chat_store()
    selected_message_id = ""
    for index in range(24):
        message = store.append_message(
            store.active_session_id,
            role=(
                ConsoleMessageRole.USER
                if index % 2 == 0
                else ConsoleMessageRole.ASSISTANT
            ),
            content="\n".join(f"message {index} line {line}" for line in range(3)),
        )
        selected_message_id = message.id
    await console._sync_native_console_chat_ui()
    transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
    for _ in range(40):
        if transcript.max_scroll_y > 0:
            break
        await pilot.pause(0.05)
    assert transcript.max_scroll_y > 0
    transcript.select_message(selected_message_id)
    return transcript, selected_message_id


def _transcript_tail_is_anchored(transcript: ConsoleTranscript) -> bool:
    """Return Textual's semantic tail-follow state, including manual release."""
    return bool(
        transcript.is_anchored and not getattr(transcript, "_anchor_released", False)
    )


def test_small_ordinary_paste_keeps_explicit_paste_origin_when_not_collapsed():
    composer = ConsoleComposerBar(paste_collapse_threshold=50)

    composer.insert_pasted_text("small paste")

    snapshot = composer.capture_draft_snapshot()
    assert [
        (segment.origin, segment.collapse_state) for segment in snapshot.segments
    ] == [("paste", "literal")]
    assert composer.has_paste_segments() is True


def test_adjacent_collapsed_pastes_have_one_literal_newline_and_expand_copy():
    composer = ConsoleComposerBar(paste_collapse_threshold=20)
    first = "A" * 21
    second = "B" * 22

    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    assert composer.draft_text() == first + "\n" + second
    assert composer._display_draft_text() == (
        f"Pasted text | {len(first)} characters | Ctrl+E expand\n"
        f"Pasted text | {len(second)} characters | Ctrl+E expand"
    )
    assert [
        (segment.text, segment.origin, segment.collapse_state)
        for segment in composer.capture_draft_snapshot().segments
    ] == [
        (first, "paste", "collapsed"),
        ("\n", "literal", "literal"),
        (second, "paste", "collapsed"),
    ]


@pytest.mark.parametrize(
    ("first_suffix", "second_prefix", "expected_boundary"),
    [
        ("\n", "", ""),
        ("", "\n", ""),
        (" \t", " \t", "\n"),
    ],
)
def test_adjacent_collapsed_paste_boundary_respects_only_literal_newlines(
    first_suffix: str,
    second_prefix: str,
    expected_boundary: str,
):
    composer = ConsoleComposerBar(paste_collapse_threshold=20)
    first = ("A" * 21) + first_suffix
    second = second_prefix + ("B" * 22)

    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    assert composer.draft_text() == first + expected_boundary + second


def test_adjacent_paste_snapshot_restore_preserves_boundary_and_block_states():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)
    snapshot = composer.capture_draft_snapshot()

    restored = ConsoleComposerBar(paste_collapse_threshold=50)
    restored.restore_snapshot(snapshot)

    assert restored.draft_text() == first + "\n" + second
    assert restored._display_draft_text().count("Pasted text |") == 2
    assert restored.cursor_index == len(first) + 1 + len(second)


def _paste_token(text: str) -> str:
    return f"Pasted text | {len(text)} characters | Ctrl+E expand"


@pytest.mark.parametrize(
    ("first_suffix", "second_prefix", "display_boundary"),
    [
        ("\n", "", "\n"),
        ("\r\n", "", "\r\n"),
        ("", "\n", "\n"),
        ("", "\r\n", "\r\n"),
        ("\n\n", "", "\n\n"),
        ("", "\r\n\r\n", "\r\n\r\n"),
    ],
)
def test_embedded_line_breaks_separate_collapsed_tokens_in_display_without_rewrite(
    first_suffix: str,
    second_prefix: str,
    display_boundary: str,
):
    composer = ConsoleComposerBar(paste_collapse_threshold=20)
    first = ("A" * 21) + first_suffix
    second = second_prefix + ("B" * 22)

    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    assert composer.draft_text() == first + second
    assert composer._display_draft_text() == (
        _paste_token(first) + display_boundary + _paste_token(second)
    )
    assert not any(
        getattr(segment, "generated_boundary", False)
        for segment in composer.capture_draft_snapshot().segments
    )


@pytest.mark.parametrize("line_break", ["\n", "\r\n"])
@pytest.mark.parametrize("position", ["first", "second", "middle"])
def test_all_line_break_paste_keeps_adjacent_display_labels_separated(
    line_break: str,
    position: str,
):
    all_breaks = line_break * 30
    first = "A" * 60
    second = "B" * 70
    payloads = {
        "first": [all_breaks, second],
        "second": [first, all_breaks],
        "middle": [first, all_breaks, second],
    }[position]
    composer = ConsoleComposerBar(paste_collapse_threshold=20)

    for payload in payloads:
        composer.insert_pasted_text(payload)

    display = composer._display_draft_text()
    labels = [_paste_token(payload) for payload in payloads]
    assert composer.draft_text() == "".join(payloads)
    assert display.count("Pasted text |") == len(payloads)
    for left_label, right_label in pairwise(labels):
        left_end = display.index(left_label) + len(left_label)
        right_start = display.index(right_label, left_end)
        assert line_break in display[left_end:right_start]
    leading, trailing = composer._paste_edge_line_breaks(all_breaks)
    assert leading
    assert trailing
    assert leading + trailing == all_breaks


def test_inserting_collapsed_paste_before_existing_block_adds_right_boundary():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(second)
    composer.position_cursor_from_display_index(0)

    composer.insert_pasted_text(first)

    assert composer.draft_text() == first + "\n" + second
    assert composer._display_draft_text() == (
        _paste_token(first) + "\n" + _paste_token(second)
    )


def test_inserting_collapsed_paste_between_blocks_reuses_and_adds_boundaries():
    first = "A" * 80
    middle = "M" * 85
    last = "Z" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(last)
    composer.position_cursor_from_display_index(len(_paste_token(first)) + 1)

    composer.insert_pasted_text(middle)

    assert composer.draft_text() == first + "\n" + middle + "\n" + last
    snapshot = composer.capture_draft_snapshot()
    assert [segment.text for segment in snapshot.segments] == [
        first,
        "\n",
        middle,
        "\n",
        last,
    ]
    assert [segment.generated_boundary for segment in snapshot.segments] == [
        False,
        True,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("file_first", [True, False])
def test_file_and_collapsed_paste_never_gain_a_generated_boundary(file_first: bool):
    pasted = "P" * 80
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    if file_first:
        composer.insert_file_segment("file body", label="file.txt")
        composer.insert_pasted_text(pasted)
        expected = "file body" + pasted
    else:
        composer.insert_pasted_text(pasted)
        composer.insert_file_segment("file body", label="file.txt")
        expected = pasted + "file body"

    assert composer.draft_text() == expected
    assert not any(
        segment.generated_boundary
        for segment in composer.capture_draft_snapshot().segments
    )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("insertion_kind", ["small_paste", "file", "literal"])
def test_insertion_next_to_generated_boundary_removes_orphan_separator(
    side: str,
    insertion_kind: str,
):
    first = "A" * 80
    second = "B" * 90
    inserted = "small" if insertion_kind == "small_paste" else "inserted"
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)
    boundary_display_index = len(_paste_token(first))
    if side == "right":
        boundary_display_index += 1
    composer.position_cursor_from_display_index(boundary_display_index)

    if insertion_kind == "small_paste":
        composer.insert_pasted_text(inserted)
    elif insertion_kind == "file":
        composer.insert_file_segment(inserted, label="inserted.txt")
    else:
        composer.insert_text(inserted)

    assert composer.draft_text() == first + inserted + second
    assert not any(
        segment.generated_boundary
        for segment in composer.capture_draft_snapshot().segments
    )


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("insertion_kind", ["small_paste", "file", "literal"])
def test_insertion_next_to_user_authored_newline_preserves_it(
    side: str,
    insertion_kind: str,
):
    first = "A" * 80
    second = "B" * 90
    inserted = "small" if insertion_kind == "small_paste" else "inserted"
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer.insert_text("\n")
    composer.insert_pasted_text(second)
    boundary_display_index = len(_paste_token(first))
    if side == "right":
        boundary_display_index += 1
    composer.position_cursor_from_display_index(boundary_display_index)

    if insertion_kind == "small_paste":
        composer.insert_pasted_text(inserted)
    elif insertion_kind == "file":
        composer.insert_file_segment(inserted, label="inserted.txt")
    else:
        composer.insert_text(inserted)

    expected = (
        first + inserted + "\n" + second
        if side == "left"
        else first + "\n" + inserted + second
    )
    assert composer.draft_text() == expected
    snapshot = composer.capture_draft_snapshot()
    assert "\n" in "".join(segment.text for segment in snapshot.segments)
    assert all(not segment.generated_boundary for segment in snapshot.segments)


def test_generic_history_collapsed_literal_is_not_a_paste_block_boundary():
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    huge_literal = "L" * (composer.UNDO_RECOLLAPSE_CHAR_THRESHOLD + 1)
    composer.load_draft(huge_literal)
    composer.insert_text("x")
    assert composer.undo() is True
    assert composer.capture_draft_snapshot().segments[0].origin == "literal"
    assert composer.capture_draft_snapshot().segments[0].collapse_state == "collapsed"

    composer.insert_pasted_text("P" * 80)

    assert composer.draft_text() == huge_literal + ("P" * 80)
    assert not any(
        segment.generated_boundary
        for segment in composer.capture_draft_snapshot().segments
    )


def test_expanded_unedited_paste_retains_block_identity_for_next_paste():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer._segments[0].collapse_state = "expanded"

    composer.insert_pasted_text(second)

    assert composer.draft_text() == first + "\n" + second
    first_snapshot = composer.capture_draft_snapshot().segments[0]
    assert first_snapshot.collapse_state == "expanded"
    assert first_snapshot.paste_block is True


def test_editing_inside_expanded_paste_uses_literal_split_semantics_for_adjacency():
    first = "A" * 80
    second = "B" * 90
    composer = ConsoleComposerBar(paste_collapse_threshold=50)
    composer.insert_pasted_text(first)
    composer._segments[0].collapse_state = "expanded"
    composer.position_cursor_from_display_index(40)
    composer.insert_text(" edited ")
    composer.move_cursor_end()

    composer.insert_pasted_text(second)

    assert composer.draft_text() == first[:40] + " edited " + first[40:] + second
    assert not any(
        segment.generated_boundary
        for segment in composer.capture_draft_snapshot().segments
    )


@settings(max_examples=24, derandomize=True, deadline=None)
@given(
    first_suffix=st.sampled_from(["", " ", "\t", "\n", "\r\n", "\n\n"]),
    second_prefix=st.sampled_from(["", " ", "\t", "\n", "\r\n", "\r\n\r\n"]),
)
def test_adjacent_paste_boundary_matrix_is_canonical_and_visibly_separated(
    first_suffix: str,
    second_prefix: str,
):
    first = ("A" * 60) + first_suffix
    second = second_prefix + ("B" * 70)
    composer = ConsoleComposerBar(paste_collapse_threshold=50)

    composer.insert_pasted_text(first)
    composer.insert_pasted_text(second)

    has_explicit_break = first.endswith(("\n", "\r\n")) or second.startswith(
        ("\n", "\r\n")
    )
    expected_separator = "" if has_explicit_break else "\n"
    assert composer.draft_text() == first + expected_separator + second
    display = composer._display_draft_text()
    first_label_end = display.index(_paste_token(first)) + len(_paste_token(first))
    second_label_start = display.index(_paste_token(second), first_label_end)
    assert "\n" in display[first_label_end:second_label_start]


def _assert_full_button_label_fits(button: Button, expected_label: str) -> None:
    """Assert the mounted button renders its complete label inside its chrome."""
    rendered_line = button.render_line(0)
    rendered_text = rendered_line.text
    internal_chrome_cells = len(rendered_text) - len(rendered_text.strip())
    rendered_label_capacity = button.content_region.width - internal_chrome_cells

    assert str(button.label) == expected_label
    assert rendered_label_capacity >= button.label.cell_length, (
        f"{button.id} region={button.region.width}, "
        f"content={button.content_region.width}, "
        f"label_capacity={rendered_label_capacity}, "
        f"label_cells={button.label.cell_length}, "
        f"rendered={rendered_text!r}"
    )
    assert rendered_text.strip() == expected_label


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_composer_collapse_controls_and_handlers_are_retired() -> None:
    """ADR-210 Step 1 retired the collapse/expand bar and kept set_collapsed as a no-op."""
    host = _ready_console_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("keep me")
        pasted = "preserved paste " * 10
        composer.insert_pasted_text(pasted)

        for selector in (
            "#console-composer-collapse",
            "#console-composer-expand",
            "#console-composer-collapsed",
            "#console-composer-collapsed-status",
            "#console-collapsed-stop-generation",
        ):
            assert list(console.query(selector)) == []

        composer.set_collapsed(True)
        await pilot.pause()
        assert composer.collapsed is False
        assert composer.can_focus is True
        assert composer.query_one("#console-composer-expanded").display is True
        assert composer.draft_text() == "keep me" + pasted
        assert composer.has_paste_segments() is True
        composer.focus()
        await pilot.pause()
        assert composer._cursor_blink_timer is not None
        assert composer._cursor_blink_timer._active.is_set() is True


# The app factory reads the real collection-bound config source.
@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_expanded_escape_clears_transcript_selection_before_focus_fallback():
    host = _ready_console_host()
    async with host.run_test(size=(140, 42)) as pilot:
        console = await _mounted_console(host, pilot)
        # Composer mount precedes worker-owned attach/resume, which can still
        # replace the session. Seed only after that work and its focus restore.
        deadline = time.monotonic() + 30.0
        while (
            not console._console_attach_reconciled
            or console._console_attach_resume_in_progress
            or any(
                timer._callback == console._restore_console_workbench_focus
                and timer._task is not None
                and not timer._task.done()
                for timer in list(console._timers)
            )
        ):
            assert time.monotonic() < deadline, "Console attach/resume never settled"
            await pilot.pause(0.05)
        store = console._ensure_console_chat_store()
        message = store.append_message(
            store.active_session_id,
            role=ConsoleMessageRole.ASSISTANT,
            content="selected answer",
        )
        await console._sync_native_console_chat_ui()
        # A broad sync may coalesce and return False. Direct idle mutations
        # use the real transcript publication path, bypassing only its cache.
        await console._sync_native_console_transcript(force=True)
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        # The row lands on a later tick, and select_message ignores an id the
        # transcript does not hold yet. Esc then had nothing to clear, which
        # since TASK-33622.4 returns to the composer instead.
        await _wait_for_selector(console, pilot, f"#console-message-{message.id}")
        transcript.select_message(message.id)
        transcript.focus()
        await pilot.pause()
        assert transcript.selected_message_id == message.id

        await pilot.press("escape")
        await pilot.pause()

        assert transcript.selected_message_id is None
        assert host.focused is transcript


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_focus_mode_ctrl_shift_f_absorbs_clean_reading_expansion_with_stop_accessible():
    """ADR-210 Step 1: Focus mode replaces composer collapse for uncluttered reading while keeping Stop live."""
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    async with app.run_test(size=(140, 42)) as pilot:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and type(app.screen).__name__ != "ChatScreen":
            await pilot.pause(0.05)
        console = app.screen
        await _wait_for_selector(console, pilot, "#console-native-composer")
        while time.monotonic() < deadline and (
            not console._console_attach_reconciled
            or console._console_attach_resume_in_progress
        ):
            await pilot.pause(0.05)
        transcript, selected = await _seed_overflowing_transcript(console, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        transcript.anchor()
        await pilot.pause()
        baseline_h = transcript.region.height

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
        )
        composer.focus()
        await pilot.pause()
        await pilot.press("ctrl+shift+f")
        await pilot.pause(0.1)
        assert app.focus_mode is True
        assert console.has_class("-focus")
        assert transcript.region.height >= baseline_h
        assert transcript.selected_message_id == selected
        stop = composer.query_one("#console-stop-generation", Button)
        assert stop.display is True

        await pilot.press("ctrl+shift+f")
        await pilot.pause(0.1)
        assert app.focus_mode is False
        assert not console.has_class("-focus")
        assert transcript.selected_message_id == selected


@pytest.mark.asyncio
async def test_console_composer_default_geometry_is_single_row():
    """task-17651: zero chrome rows — the composer IS its draft rows.

    The old box (border 2 + padding 2, COMPOSER_CHROME_ROWS = 4) rendered
    5-8 total rows for 1-4 draft rows. The dense-form composer renders
    exactly its draft height: 1 row empty, capped at 4 for long drafts.
    """
    app = _ComposerGeometryApp()

    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)

        assert composer.region.height == 1

        # ADR-376 (F-02): standard viewport (>=35 rows) draft cap is 6 rows;
        # a huge draft pins the max and growth stays demand-driven — it
        # returns to 1 as the draft shrinks.
        composer.load_draft("x " * 1200)
        await pilot.pause()
        assert composer.region.height == 6

        composer.load_draft("short")
        await pilot.pause()
        assert composer.region.height == 1


@pytest.mark.asyncio
async def test_console_bottom_stack_single_separator_contract():
    """task-17651 / ADR-376 (F-20): one border row between transcript and chips, zero composer margin.

    The workbench frame closes at the grid: the transcript widget and the
    region no longer draw their own bottom edges, and the composer carries
    no border box and zero vertical margin — grid border, chips, 1-row
    composer, footer.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _BundledConsoleGeometryHarness(app)

    async with host.run_test(size=(150, 44)) as pilot:
        console = await _mounted_console(host, pilot)
        transcript = console.query_one("#console-native-transcript", ConsoleTranscript)
        region = console.query_one("#console-transcript-region")
        grid = console.query_one("#console-workspace-grid")
        chips = console.query_one("#console-status-chips")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        footer = console.query_one("#screen-footer-status")

        # The transcript draws no border of its own at any size.
        assert transcript.styles.border.top[0] in ("", "none")
        assert transcript.styles.border.bottom[0] in ("", "none")
        # The region's bottom edge is suppressed, so the transcript content
        # runs flush to the region's last row and the grid's own bottom
        # border is the only separator line.
        assert region.styles.border_bottom[0] in ("", "none")
        assert (
            transcript.region.y + transcript.region.height
            == region.region.y + region.region.height
        )
        # ADR-376 (F-20): below the grid's closing border: chips, then flush
        # 1-row composer (margin: 0 top & bottom), then footer.
        assert chips.region.y == grid.region.y + grid.region.height
        assert composer.styles.margin.top == 0
        assert composer.styles.margin.bottom == 0
        assert composer.region.y == chips.region.y + chips.region.height
        assert composer.region.height == 1
        assert footer.region.y == composer.region.y + composer.region.height


@pytest.mark.asyncio
async def test_console_composer_focus_edge_is_live_and_stable():
    """task-17651: the dense-form focus edge actually renders.

    The inline workbench frame used to override the stylesheet, leaving
    the focused composer visually identical to the rest state. With the
    composer out of the frame grammar, CSS owns the edge: solid at rest,
    thick focus accent when focused, with no dimensional change.
    """
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _BundledConsoleGeometryHarness(app)

    async with host.run_test(size=(150, 44)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        # The Console auto-focuses the composer on mount; move focus away
        # to capture the genuine rest state first.
        console.query_one("#console-native-transcript", ConsoleTranscript).focus()
        await pilot.pause()
        rest_kind, rest_color = composer.styles.border_left
        rest_region = composer.region

        # Painted evidence for the REST edge too — style reads cannot see
        # the global *:focus outline overpainting the row (task-17651).
        rest_row = "".join(
            seg.text for seg in host.screen._compositor.render_strips()[rest_region.y]
        )
        assert rest_row[0] == "│", repr(rest_row[:4])

        composer.focus()
        await pilot.pause()

        focus_kind, focus_color = composer.styles.border_left
        assert rest_kind == "solid"
        assert focus_kind == "thick"
        assert focus_color != rest_color
        assert composer.region == rest_region
        focus_row = "".join(
            seg.text
            for seg in host.screen._compositor.render_strips()[composer.region.y]
        )
        # Thick edge block + padding cell — never the outline's ┌─ corners.
        assert focus_row[0] == "█", repr(focus_row[:4])
        assert focus_row[1] == " ", repr(focus_row[:4])


@pytest.mark.asyncio
async def test_console_transcript_focus_marks_title_without_changing_collapsed_layout():
    """F6 marks the stable title without restoring the old transcript frame."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _BundledConsoleGeometryHarness(app)

    async with host.run_test(size=(150, 44)) as pilot:
        console = await _mounted_console(host, pilot)
        transcript, selected = await _seed_overflowing_transcript(console, pilot)
        region = console.query_one("#console-transcript-region")
        title = console.query_one("#console-transcript-title")
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        context_collapse = console.query_one("#console-context-rail-collapse", Button)

        context_collapse.focus()
        await pilot.pause()

        geometry = {
            widget.id: (widget.region, widget.content_region)
            for widget in (region, title, transcript, composer)
        }
        sample_points = (
            (title.region.x, title.region.y),
            (transcript.region.x, transcript.region.y),
            (transcript.region.right - 1, transcript.region.y),
            (composer.region.x, composer.region.y),
        )
        hits = tuple(host.screen.get_widget_at(*point)[0] for point in sample_points)

        await pilot.press("f6")
        await pilot.pause()

        assert host.focused is transcript
        assert region.styles.border_left[0] in ("", "none")
        assert region.styles.border_right[0] in ("", "none")
        assert region.styles.border_bottom[0] in ("", "none")
        assert region.styles.border_top[0] in ("", "none")
        assert title.styles.text_style.bold
        assert title.styles.text_style.underline
        assert not transcript.styles.text_style.underline
        assert transcript.selected_message_id == selected
        assert {
            widget.id: (widget.region, widget.content_region)
            for widget in (region, title, transcript, composer)
        } == geometry
        assert (
            tuple(host.screen.get_widget_at(*point)[0] for point in sample_points)
            == hits
        )

        # Monochrome oracle: typography remains visible when focus colors do not.
        title.styles.background = transcript.styles.background
        title.styles.color = transcript.styles.color
        assert title.styles.text_style.bold
        assert title.styles.text_style.underline

        await pilot.press("f6")
        await pilot.pause()

        assert host.focused is not transcript
        assert region.styles.border_left[0] in ("", "none")
        assert region.styles.border_right[0] in ("", "none")
        assert region.styles.border_bottom[0] in ("", "none")
        assert region.styles.border_top[0] in ("", "none")
        assert not title.styles.text_style.bold
        assert not title.styles.text_style.underline
        assert transcript.selected_message_id == selected
        assert {
            widget.id: (widget.region, widget.content_region)
            for widget in (region, title, transcript, composer)
        } == geometry
        assert (
            tuple(host.screen.get_widget_at(*point)[0] for point in sample_points)
            == hits
        )


@pytest.mark.asyncio
async def test_console_composer_geometry_is_always_bounded():
    app = _ComposerGeometryApp()

    async with app.run_test(size=(140, 42)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)

        # task-17651 / ADR-376 (F-02): dense-form composer — 1-6 rows standard, no chrome.
        assert 1 <= composer.region.height <= 6
        composer.set_collapsed(True)
        await pilot.pause()
        assert composer.region.height == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(140, 42), (100, 32)])
async def test_menu_button_renders_full_approved_label(size):
    app = _ComposerGeometryApp()

    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        menu = app.query_one("#console-composer-menu", Button)

        _assert_full_button_label_fits(menu, "+ Menu")
        assert menu.region.width == 8
        assert menu.content_region.width == 8


@pytest.mark.parametrize(
    "stylesheet",
    (_SOURCE_STYLESHEET, _BUNDLED_STYLESHEET),
    ids=("source", "bundle"),
)
def test_console_composer_retired_collapse_styles_stay_absent(stylesheet: Path):
    css = stylesheet.read_text(encoding="utf-8")
    for retired in (
        "#console-native-composer.console-composer-collapsed",
        "#console-composer-collapsed-status",
        "#console-composer-expand",
        "#console-composer-collapse",
        "#console-collapsed-stop-generation",
    ):
        assert re.search(rf"{re.escape(retired)}(?![A-Za-z0-9_-])", css) is None


def test_console_composer_has_no_status_strip_selector_dependency():
    source = inspect.getsource(ConsoleComposerBar)

    assert "console-status-chips" not in source


@pytest.mark.asyncio
async def test_composer_bar_no_longer_owns_the_save_chatbook_button():
    """Save Chatbook moved into the composer's ☰ menu.

    The temporary-chat block this test used to assert here moved with it and
    is covered in `Tests/UI/test_console_composer_menu.py`. What remains
    worth pinning is that the button did not stay behind: two surfaces for
    one action is how this branch previously ended up with save-chatbook
    blocked in one place and reachable in two others.
    """
    app = _ComposerGeometryApp()

    async with app.run_test(size=(140, 42)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.pause()

        assert not composer.query("#console-save-chatbook")
        assert not composer.query("#console-attach-context")
        assert composer.query_one("#console-composer-menu", Button)


@pytest.mark.asyncio
async def test_composer_row_menu_left_of_draft_right_aligned_actions_and_morph_on_run():
    """Pin ADR-210 Step 1 row order: [+ Menu] left, draft 1fr, right-aligned Send ↔ ■ Stop ▾."""
    app = _ComposerGeometryApp()

    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause()
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("x")
        await pilot.pause()
        assert list(app.query("#console-composer-collapse")) == []
        menu = app.query_one("#console-composer-menu", Button)
        draft = app.query_one("#console-command-visible-text", Static)
        send = app.query_one("#console-send-message", Button)
        mic = app.query_one("#console-dictation", Button)
        mic_trig = app.query_one("#console-dictation-menu-trigger", Button)
        stop = app.query_one("#console-stop-generation", Button)
        stop_trig = app.query_one("#console-stop-menu-trigger", Button)
        redirect = app.query_one("#console-redirect-generation", Button)

        assert menu.region.right <= draft.region.x
        assert draft.region.right <= send.region.x
        assert send.region.right < mic.region.x
        assert mic.region.right == mic_trig.region.x
        assert stop.display is False and stop_trig.display is False
        assert redirect.display is False

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
            send_label="Queue",
        )
        await pilot.pause()
        assert stop.display is True and stop_trig.display is True
        assert stop.region.right == stop_trig.region.x
        assert redirect.display is True
        assert send.region.right < redirect.region.x
        assert redirect.region.right < stop.region.x
        assert stop_trig.region.right < mic.region.x
        assert mic_trig.region.right <= composer.region.right
