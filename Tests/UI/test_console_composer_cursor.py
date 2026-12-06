"""Console composer caret editing: movement, mid-draft edits, word delete,
Shift+Enter newline, click-to-position, and caret validity across mutations.

The composer's caret is an offset into the canonical draft text (the text that
will be sent); collapsed paste tokens are single units for movement, deletion,
and word boundaries.
"""


import pytest
from textual.screen import ModalScreen
from textual.widgets import Static

from Tests.UI.test_console_native_chat_flow import (
    CapturingGateway,
    _build_console_send_test_app,
    _configure_native_ready_console,
    _wait_for_text,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea
from Tests.UI.consolidated_css import APP_STYLESHEETS


PASTE_CHUNK = "chunk of pasted console text " * 10
PASTE_TOKEN = f"Pasted text | {len(PASTE_CHUNK)} characters | Ctrl+E expand"


def _composer_with(*parts: str) -> ConsoleComposerBar:
    """Build an unmounted composer; ``parts`` alternate typed/pasted text."""
    composer = ConsoleComposerBar()
    for index, part in enumerate(parts):
        if index % 2 == 0:
            composer.insert_text(part)
        else:
            composer.insert_pasted_text(part)
    return composer


# ---------------------------------------------------------------------------
# Caret movement (unmounted segment-model tests)
# ---------------------------------------------------------------------------


def test_composer_cursor_moves_by_character_and_clamps_at_edges():
    composer = _composer_with("hello")

    assert composer.cursor_index == 5
    assert composer.move_cursor_left() is True
    assert composer.cursor_index == 4
    assert composer.move_cursor_right() is True
    assert composer.cursor_index == 5
    assert composer.move_cursor_right() is False
    assert composer.cursor_index == 5

    assert composer.move_cursor_home() is True
    assert composer.cursor_index == 0
    assert composer.move_cursor_left() is False
    assert composer.cursor_index == 0
    assert composer.move_cursor_end() is True
    assert composer.cursor_index == 5


def test_composer_cursor_arrows_skip_paste_tokens_as_units():
    composer = _composer_with("ab", PASTE_CHUNK, "cd")
    token_end = 2 + len(PASTE_CHUNK)

    composer.move_cursor_home()
    composer.move_cursor_right()
    composer.move_cursor_right()
    assert composer.cursor_index == 2

    # Right arrow over the token jumps the whole token in one step.
    composer.move_cursor_right()
    assert composer.cursor_index == token_end
    composer.move_cursor_right()
    assert composer.cursor_index == token_end + 1

    # Left arrow over the token also jumps it in one step.
    composer.move_cursor_left()
    composer.move_cursor_left()
    assert composer.cursor_index == 2


# ---------------------------------------------------------------------------
# Mid-draft insertion and deletion
# ---------------------------------------------------------------------------


def test_composer_insert_text_at_cursor_mid_draft():
    composer = _composer_with("hello world")
    for _ in range(5):
        composer.move_cursor_left()
    assert composer.cursor_index == 6

    composer.insert_text("big ")

    assert composer.draft_text() == "hello big world"
    assert composer.cursor_index == 10


def test_composer_delete_left_and_right_at_cursor_mid_draft():
    composer = _composer_with("abcd")
    composer.move_cursor_home()
    composer.move_cursor_right()
    composer.move_cursor_right()
    assert composer.cursor_index == 2

    composer.delete_left()
    assert composer.draft_text() == "acd"
    assert composer.cursor_index == 1

    composer.delete_right()
    assert composer.draft_text() == "ad"
    assert composer.cursor_index == 1

    # Backspace at the draft start is a no-op; delete at the end is a no-op.
    composer.move_cursor_home()
    composer.delete_left()
    assert composer.draft_text() == "ad"
    composer.move_cursor_end()
    composer.delete_right()
    assert composer.draft_text() == "ad"


def test_composer_collapsed_paste_inserts_at_cursor_and_splits_literal_text():
    composer = _composer_with("before after")
    for _ in range(6):
        composer.move_cursor_left()

    composer.insert_pasted_text(PASTE_CHUNK)

    assert composer.draft_text() == "before" + PASTE_CHUNK + " after"
    assert composer.cursor_index == 6 + len(PASTE_CHUNK)
    assert [
        segment.collapse_state
        for segment in composer.capture_draft_snapshot().segments
    ] == [
        "literal",
        "collapsed",
        "literal",
    ]

    # Typing right after the token merges into the right literal neighbour.
    composer.insert_text("X")
    assert composer.draft_text() == "before" + PASTE_CHUNK + "X after"
    assert [
        segment.collapse_state
        for segment in composer.capture_draft_snapshot().segments
    ] == [
        "literal",
        "collapsed",
        "literal",
    ]


def test_cursor_split_preserves_paste_origin_and_typed_text_stays_literal():
    composer = ConsoleComposerBar(collapse_large_pastes=False)
    composer.insert_pasted_text("pasted")
    composer.move_cursor_home()
    for _ in range(3):
        composer.move_cursor_right()

    composer.insert_file_segment("SECRET", "notes.md · 6 B")
    composer.insert_text("typed")

    snapshot = composer.capture_draft_snapshot()
    assert [(segment.text, segment.origin) for segment in snapshot.segments] == [
        ("pas", "paste"),
        ("SECRET", "inline_file"),
        ("typed", "literal"),
        ("ted", "paste"),
    ]


def test_composer_deletes_paste_token_as_unit_left_and_right():
    composer = _composer_with("ab", PASTE_CHUNK, "cd")

    # Backspace right after the token deletes the whole token.
    composer.move_cursor_home()
    composer.move_cursor_right()
    composer.move_cursor_right()
    composer.move_cursor_right()  # jumps over the token
    composer.delete_left()
    assert composer.draft_text() == "abcd"
    assert composer.cursor_index == 2

    # Forward delete right before the token deletes the whole token.
    composer = _composer_with("ab", PASTE_CHUNK, "cd")
    composer.move_cursor_home()
    composer.move_cursor_right()
    composer.move_cursor_right()
    composer.delete_right()
    assert composer.draft_text() == "abcd"
    assert composer.cursor_index == 2


# ---------------------------------------------------------------------------
# Ctrl+W (readline word-rubout)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        ("hello world", "hello "),
        ("hello  ", ""),
        ("hello world  ", "hello "),
        ("hello", ""),
        ("hello world again", "hello world "),
    ],
)
def test_composer_delete_word_left_readline_semantics(draft, expected):
    composer = _composer_with(draft)

    assert composer.delete_word_left() is True
    assert composer.draft_text() == expected
    assert composer.cursor_index == len(expected)


def test_composer_delete_word_left_at_start_is_noop():
    composer = _composer_with("hello")
    composer.move_cursor_home()

    assert composer.delete_word_left() is False
    assert composer.draft_text() == "hello"


def test_composer_delete_word_left_treats_paste_token_as_single_word():
    composer = _composer_with("foo ", PASTE_CHUNK)

    assert composer.delete_word_left() is True
    assert composer.draft_text() == "foo "
    assert composer.cursor_index == 4


def test_composer_delete_word_left_stops_at_token_boundary():
    composer = _composer_with("foo ", PASTE_CHUNK, "bar")

    # The word right of the token deletes without touching the token...
    assert composer.delete_word_left() is True
    assert composer.draft_text() == "foo " + PASTE_CHUNK
    # ...and a second Ctrl+W deletes the token as one word.
    assert composer.delete_word_left() is True
    assert composer.draft_text() == "foo "


# ---------------------------------------------------------------------------
# Caret validity across paste/clear/restore and selection
# ---------------------------------------------------------------------------


def test_composer_cursor_stays_valid_after_paste_and_clear():
    composer = _composer_with("ab", PASTE_CHUNK, "cd")
    expected_end = 2 + len(PASTE_CHUNK) + 2
    assert composer.cursor_index == expected_end

    # Deleting text left of the caret pulls the caret back with it.
    composer.move_cursor_home()
    composer.delete_right()
    assert composer.draft_text() == "b" + PASTE_CHUNK + "cd"
    composer.move_cursor_end()
    assert composer.cursor_index == expected_end - 1

    composer.clear_draft()
    assert composer.cursor_index == 0
    assert composer.draft_text() == ""

    # Edits after a clear start from a clean caret.
    composer.insert_text("fresh")
    assert composer.draft_text() == "fresh"
    assert composer.cursor_index == 5


def test_composer_load_draft_restores_text_with_cursor_at_end():
    """Draft restore (session sync, `/prompt` handoffs) lands the caret at the end."""
    composer = ConsoleComposerBar()

    composer.load_draft("restored session draft")
    assert composer.draft_text() == "restored session draft"
    assert composer.cursor_index == len("restored session draft")

    # Typing after a restore appends at the restored caret position.
    composer.insert_text("!")
    assert composer.draft_text() == "restored session draft!"

    composer.load_draft("")
    assert composer.cursor_index == 0


def test_composer_select_all_then_typing_replaces_and_positions_cursor():
    composer = _composer_with("select me")

    assert composer.select_all_draft() is True
    assert composer.has_full_draft_selection()
    composer.insert_text("replacement")

    assert composer.draft_text() == "replacement"
    assert composer.cursor_index == len("replacement")
    assert not composer.has_full_draft_selection()


# ---------------------------------------------------------------------------
# Caret movement & Option B editor / Deck Tray chip boundaries
# ---------------------------------------------------------------------------


def test_legacy_static_caret_and_blink_helpers_are_retired() -> None:
    """Task 12 removed legacy Static renderable, blink timer, and inline token mapping."""
    for retired in (
        "_draft_renderable",
        "_canonical_index_at_display",
        "_cursor_display_index",
        "_cursor_blink_timer",
        "_toggle_cursor_blink",
        "_draft_render_width",
        "has_pending_paste_confirmation",
        "activate_visible_draft_screen_position",
    ):
        assert not hasattr(ConsoleComposerBar, retired)


def test_composer_staged_chip_canonical_cursor_steps_atomically():
    composer = _composer_with("ab", PASTE_CHUNK, "cd")
    token_end = 2 + len(PASTE_CHUNK)

    assert len(composer.deck_tray_paste_chips()) == 1
    composer.set_cursor_index(2 + 10)
    # Snaps to chip canonical boundary, never mid-collapsed payload.
    assert composer.cursor_index in (2, token_end)

    composer.move_cursor_home()
    assert composer.cursor_index == 0
    composer.move_cursor_right()
    composer.move_cursor_right()
    assert composer.cursor_index == 2
    composer.move_cursor_right()  # jumps whole chip
    assert composer.cursor_index == token_end
    composer.move_cursor_right()
    assert composer.cursor_index == token_end + 1


# ---------------------------------------------------------------------------
# Screen-level key routing and click-to-position (pilot tests)
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_arrow_home_end_keys_move_caret_and_render_glyph():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft("hello")
        composer.focus()
        await pilot.pause(0.1)

        await pilot.press("left", "left")
        await pilot.pause(0.1)
        assert composer.cursor_index == 3
        assert editor.cursor_location == (0, 3)

        await pilot.press("home")
        await pilot.pause(0.1)
        assert composer.cursor_index == 0
        assert editor.cursor_location == (0, 0)

        await pilot.press("end")
        await pilot.pause(0.1)
        assert composer.cursor_index == 5
        assert editor.cursor_location == (0, 5)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_typing_inserts_at_caret_mid_draft():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("hell world")
        composer.focus()
        await pilot.pause(0.1)

        await pilot.press("left", "left", "left", "left", "left", "left")
        await pilot.press("o")
        await pilot.pause(0.1)

        assert composer.draft_text() == "hello world"
        assert composer.cursor_index == 5


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_ctrl_w_deletes_word_left_of_caret():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("delete this word")
        composer.focus()
        await pilot.pause(0.1)

        await pilot.press("ctrl+w")
        await pilot.pause(0.1)

        assert composer.draft_text() == "delete this "
        assert composer.cursor_index == len("delete this ")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_shift_enter_inserts_newline_enter_still_sends(tmp_path):
    gateway = CapturingGateway()
    # TASK-21590: this is the one test in this module that drives a real send,
    # so it needs the durable persistence the shipping app always has.
    app = _build_console_send_test_app()
    app.console_prompt_history_factory = lambda: PromptHistory(
        tmp_path / "prompt_history.jsonl"
    )
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("line one")
        composer.focus()
        await pilot.pause(0.1)

        await pilot.press("shift+enter")
        await pilot.pause(0.1)
        assert composer.draft_text() == "line one\n"

        await pilot.press("l", "i", "n", "e", " ", "t", "w", "o")
        await pilot.pause(0.1)
        assert composer.draft_text() == "line one\nline two"
        assert not gateway.sent_messages

        await pilot.press("enter")
        # The admission status also says "accepted" before the provider runs.
        # Wait for the actual gateway delivery before checking its payload.
        for _ in range(100):
            if gateway.sent_messages:
                break
            await pilot.pause(0.05)
        assert gateway.sent_messages
        await _wait_for_text(console, pilot, "accepted")

        assert gateway.sent_messages[-1][-1]["content"] == "line one\nline two"
        assert composer.draft_text() == ""
        assert composer.cursor_index == 0


class _CssTrueConsoleHarness(ConsoleHarness):
    """ConsoleHarness that loads the real app CSS bundle.

    The shared harness is a bare ``App`` -- none of the app's stylesheet
    applies under it, so geometry conclusions made there are void (see
    ``lessons-testing-evidence.md``). The click and layout tests below assert
    about real geometry, so they need the real sheet.
    """

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_click_positions_caret_in_literal_text():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft("click to place the caret")
        await pilot.pause(0.1)
        assert composer.cursor_index == len("click to place the caret")

        padding_left = getattr(editor.styles.padding, "left", 0)
        target_column = padding_left + 5
        await pilot.click("#console-draft-input", offset=(target_column, 0))
        await pilot.pause(0.1)

        assert console.app.focused is editor
        assert composer.cursor_index == 5
        # Typing after the click inserts where the caret landed.
        composer.insert_text("X")
        assert composer.draft_text() == "clickX to place the caret"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_screen_coordinate_click_positions_caret():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft("absolute positioning check")
        await pilot.pause(0.1)

        padding_left = getattr(editor.styles.padding, "left", 0)
        await pilot.click(
            offset=(editor.region.x + padding_left + 9, editor.region.y)
        )
        await pilot.pause(0.1)

        assert console.app.focused is editor
        assert composer.cursor_index == 9


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_click_on_paste_chip_expand_in_tray_expands_draft():
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft("prefix ")
        composer.insert_pasted_text(PASTE_CHUNK)
        await pilot.pause(0.1)

        from tldw_chatbook.UI.Console_Modules.deck_tray import _safe_id_fragment

        chips = composer.deck_tray_paste_chips()
        assert len(chips) == 1
        assert editor.text == "prefix "
        expand_btn = console.query_one(
            f"#console-deck-expand-paste-{_safe_id_fragment(chips[0].chip_id, 0)}"
        )
        await pilot.click(expand_btn)
        await pilot.pause(0.1)

        assert composer.deck_tray_paste_chips() == ()
        assert composer.draft_text() == f"prefix {PASTE_CHUNK}"
        assert editor.text == f"prefix {PASTE_CHUNK}"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_prompt_insert_appends_at_end_regardless_of_caret():
    """The `/prompt` and Library handoffs keep their append-at-end contract."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("existing draft")
        composer.move_cursor_home()
        await pilot.pause(0.1)
        assert composer.cursor_index == 0

        assert console._insert_prompt_text_into_composer("resolved body", replace=False)

        assert composer.draft_text() == "existing draft\nresolved body"
        assert composer.cursor_index == len("existing draft\nresolved body")


# ---------------------------------------------------------------------------
# TASK-21692: native TextArea idle/blink ticks arm no layout pass
# ---------------------------------------------------------------------------


async def _focused_composer(pilot, console, draft: str) -> ConsoleComposerBar:
    """Return a focused composer holding ``draft`` after mount settle."""
    await _wait_for_selector(console, pilot, "#console-native-composer")
    for _ in range(50):
        if getattr(console, "_console_attach_reconciled", True):
            break
        await pilot.pause(0.1)
    composer = console.query_one("#console-native-composer", ConsoleComposerBar)
    if draft:
        composer.load_draft(draft)
    composer.focus()
    # Settle mount/attach timers (including the 0.3s fleet survivor tick),
    # wait for one layout-quiet frame, and own the editor blink timer so
    # free-running ticks do not skew idle counts.
    await pilot.pause(0.35)
    screen = composer.screen
    real_refresh_layout = screen._refresh_layout
    layout_seen = False

    def note_layout(*args, **kwargs):
        nonlocal layout_seen
        layout_seen = True
        return real_refresh_layout(*args, **kwargs)

    screen._refresh_layout = note_layout
    try:
        for _ in range(10):
            layout_seen = False
            await pilot.pause(0.05)
            await pilot.pause()
            if not layout_seen:
                break
    finally:
        del screen._refresh_layout
    editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
    editor._pause_blink(visible=True)
    await pilot.pause()
    return composer


async def _count_layout_passes(
    pilot, composer, rounds: int, *, blink: bool = False
) -> int:
    """Count real screen layout passes over ``rounds`` event-loop settles."""
    screen = composer.screen
    editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
    real_refresh_layout = screen._refresh_layout
    calls = 0

    def counting_refresh_layout(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_refresh_layout(*args, **kwargs)

    screen._refresh_layout = counting_refresh_layout
    try:
        for _ in range(rounds):
            if blink:
                editor._toggle_cursor_blink_visible()
            await pilot.pause()
            await pilot.pause()
    finally:
        del screen._refresh_layout
    return calls


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_idle_editor_and_blink_arm_no_layout_pass():
    """Steady-state TextArea blink ticks cost zero extra screen layout passes."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        composer = await _focused_composer(pilot, console, "hello world")
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)

        rounds = 6
        ambient = await _count_layout_passes(pilot, composer, rounds, blink=False)
        blinking = await _count_layout_passes(pilot, composer, rounds, blink=True)
        assert blinking == ambient, (
            f"{rounds} blink ticks cost {blinking - ambient} extra screen layout "
            f"passes (idle floor {ambient})"
        )

        # Verify native cursor blinking actually toggles visibility while staying layout-free.
        before = editor._cursor_visible
        editor._toggle_cursor_blink_visible()
        await pilot.pause()
        assert editor._cursor_visible is (not before)
        editor._toggle_cursor_blink_visible()
        await pilot.pause()
        assert editor._cursor_visible is before


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_draft_geometry_stable_across_wrap_boundaries():
    """Native ConsoleDraftTextArea geometry is stable at every wrap boundary."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        composer = await _focused_composer(pilot, console, "seed")
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        width = composer.draft_viewport_width()
        assert width >= 8

        drafts = {
            "empty": "",
            "short": "hello",
            "fills-last-cell": "x" * (width - 1),
            "exactly-at-width": "x" * width,
            "one-past-width": "x" * (width + 1),
            "wrapped": "word " * 40,
            "cjk-double-width": "漢" * (width // 2),
        }

        for name, draft in drafts.items():
            composer.load_draft(draft)
            composer.focus()
            await pilot.pause(0.1)
            await pilot.pause()

            before = (
                editor.outer_size,
                composer.outer_size,
                editor.total_visual_lines,
                [
                    editor.render_line(row).cell_length
                    for row in range(editor.size.height)
                ],
            )
            await pilot.pause(0.1)
            await pilot.pause()
            after = (
                editor.outer_size,
                composer.outer_size,
                editor.total_visual_lines,
                [
                    editor.render_line(row).cell_length
                    for row in range(editor.size.height)
                ],
            )
            assert before == after, f"{name!r}: geometry drifted {before} -> {after}"


# ---------------------------------------------------------------------------
# TASK-22218: idle ticks/history updates never trigger expensive scans
# ---------------------------------------------------------------------------


def _seeded_history(*inputs: str) -> PromptHistory:
    """Build a history store with in-memory entries only (no file IO)."""
    history = PromptHistory("/nonexistent/t22218_prompt_history.jsonl")
    history._entries = [{"input": text, "timestamp": 0.0} for text in inputs]
    history._loaded = True
    return history


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_idle_ticks_do_not_scan_history_and_skip_reflow(
    monkeypatch,
):
    """While idle at 20 KB draft, event-loop ticks never rescan prompt history."""
    app = _build_test_app()
    history = _seeded_history(
        *[f"prompt number {index}" for index in range(999)],
        "word word word final entry",
    )
    app.console_prompt_history_factory = lambda: history
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        draft = "word " * 4000  # 20,000 characters, wraps to many rows
        composer = await _focused_composer(pilot, console, draft)
        assert composer._prompt_history is history

        counts = {"scan": 0}
        real_complete = history.complete

        def counting_complete(prefix):
            counts["scan"] += 1
            return real_complete(prefix)

        monkeypatch.setattr(history, "complete", counting_complete)

        counts["scan"] = 0
        ambient = await _count_layout_passes(pilot, composer, 6, blink=False)
        blinking = await _count_layout_passes(pilot, composer, 6, blink=True)
        assert counts["scan"] == 0
        assert blinking == ambient


class _ComposerCoverModal(ModalScreen[None]):
    """Bare modal used to cover the Console screen."""

    def compose(self):
        yield Static("covering modal", id="composer-cover-modal-body")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_cursor_suspends_under_modal_and_resumes():
    """Covering Console with a modal blurs editor focus and popping restores it."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        composer = await _focused_composer(pilot, console, "hello world")
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        assert editor.has_focus

        host.push_screen(_ComposerCoverModal())
        await pilot.pause()
        await pilot.pause()
        assert not console.is_active

        host.pop_screen()
        await pilot.pause()
        await pilot.pause()
        assert console.is_active
        assert editor.has_focus


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_typing_after_idle_repaints_new_draft():
    """A typed character repaints immediately inside #console-draft-input."""
    app = _build_test_app()
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        composer = await _focused_composer(pilot, console, "hello")
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        assert "hello" in editor.render_line(0).text

        composer.insert_text("!")
        await pilot.pause()
        assert composer.draft_text() == "hello!"
        assert "hello!" in editor.render_line(0).text


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_composer_history_append_updates_ghost(tmp_path):
    """Appending a newer matching entry refreshes ghost text for the next render."""
    app = _build_test_app()
    history = PromptHistory(tmp_path / "prompt_history.jsonl")
    history._entries = [{"input": "hello world", "timestamp": 0.0}]
    history._loaded = True
    app.console_prompt_history_factory = lambda: history
    _configure_native_ready_console(app)
    host = _CssTrueConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        composer = await _focused_composer(pilot, console, "hello")
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        assert composer._prompt_history is history
        assert "hello world" in editor.render_line(0).text

        recorded = await history.append("hello brave")
        assert recorded is True
        composer._sync_ghost_text_on_editor()
        await pilot.pause()
        assert "hello brave" in editor.render_line(0).text, (
            f"ghost text did not update: {editor.render_line(0).text!r}"
        )
