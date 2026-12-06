"""Console composer overflow, CJK/ZWJ wrap-width, and compact clamp contracts.

Under Option B (`ADR-375`), draft text rendering, cell-aware wrapping, cursor
scrolling, and native cursor painting live in ``ConsoleDraftTextArea``
(``#console-draft-input``) plus ``#console-draft-overflow`` rather than the
retired ``Static`` slice renderer (``_cell_wrap_line`` / ``_visible_draft_line_slices``).
"""

from __future__ import annotations

from rich.cells import cell_len
import pytest
from textual.app import App, ComposeResult

from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea
from Tests.UI.consolidated_css import APP_STYLESHEETS

pytestmark = pytest.mark.bootstrap_profile


class _CssTrueConsoleHarness(ConsoleHarness):
    """ConsoleHarness that loads the real app CSS bundle.

    The shared harness is a bare ``App`` -- none of the app's stylesheet
    applies under it, so geometry/clipping assertions made there are void
    (the live-gate crop shipped through two review rounds because of it).
    """

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


# PURE-FUNCTION width parameter only -- pass it to `_wrap_draft_line_slices`/
# `_cell_wrap_line`/etc. below, where an explicit width argument is exactly
# what's under test. Do NOT assume it equals the mounted widget's real
# `_draft_render_width()`: a post-rebase composer-actions-button width change
# (task-1680's "☰" overflow button) silently drifted the real render width
# away from this literal (57 -> 52) and broke tests elsewhere in the suite
# that had copied this constant to predict mounted/painted geometry. Mounted
# tests must read `composer._draft_render_width()` themselves.
WIDTH = 57

# --- Bug 1 fixture: a whitespace-flush row landing exactly at the wrap width
# ---------------------------------------------------------------------------
# `_LEAD` pushes enough rows above the boundary row that windowing kicks in
# (MAX_DRAFT_ROWS == 4); `_BODY` wraps, at width 57, so its second physical
# row ("lambda mu ... by ") is exactly 57 characters -- the whitespace-flush
# boundary case named in diagnosis; `_TAIL` supplies the sentinel that must
# survive the fixed 4-row window.
_LEAD = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
_BODY = (
    "the quick brown fox jumps over the lazy dog by the winding river "
    "the quick brown fox jumps over the lazy dog by the winding river"
)
_SENTINEL = "SENTINEL_TAIL_MARKER"
_TAIL = f" and then the {_SENTINEL} row must survive on screen for sure"
_BOUNDARY_TEXT = _LEAD + _BODY + _TAIL
# ADR-375 (F-02): MAX_DRAFT_ROWS is 6 at standard viewports (3 compact),
# so the windowing tests need a draft overflowing the 6-row cap. Hard-newline
# pad rows prepend whole rows while keeping every wrap boundary of _BOUNDARY_TEXT
# byte-identical.
_WINDOWED_BOUNDARY_TEXT = ("overflow filler row\n" * 5) + _BOUNDARY_TEXT

# --- Bug 2 fixture: 40 double-width CJK characters + a short ASCII tail ----
# 40 * "個" + " ZEBRA4" is 47 *characters* (under width 57 by character
# count) but 87 *cells* ("個" is cell-width 2), so a char-counted wrap
# under-counts it as a single row when it actually needs two.
_CJK_TAIL = "ZEBRA4"
_CJK_TEXT = "個" * 40 + f" {_CJK_TAIL}"

# --- Fix-round-2 fixtures: review findings (MEDIUM caret-at-start regression,
# LOW ZWJ/grapheme cell-arithmetic leaks) -------------------------------------
# Built from explicit codepoints, never typed/pasted literals: a ZWJ
# (U+200D) or variation selector is invisible in an editor and silently
# corrupts on copy-paste, which would quietly turn a targeted regression
# test into a vacuous one.
_ZWJ_WORD = "".join(
    chr(c) for c in (0x4B, 0x200D, 0x54, 0x43, 0x43, 0x4F, 0x74, 0x52)
)  # "K<ZWJ>TCCOtR" -- reviewer's Finding 2 counterexample (cluster-cells=6,
#    per-character cell_len sum=7); exercises the prefix-trim's cell math.
_ZWJ_EMOJI_STRING = "".join(
    chr(c) for c in (0x74, 0x52, 0x45, 0x6D, 0x1F600, 0x20, 0x200D, 0x200D, 0x65, 0x79)
)  # "tREm<emoji> <ZWJ><ZWJ>ey" -- reviewer's Finding 3 counterexample.
# A genuine width>=8 (the production floor) counterexample for the
# join-boundary cell-arithmetic bug in `_cell_wrap_line`'s hard-break path,
# found by differential fuzzing during the fix. (The reviewer's Finding 3
# string above was an over-width row EMITTED by the round-1 code while
# windowing a larger fuzz draft, not a standalone input -- fed back in
# directly it happens to split legally, which is why this separate
# counterexample was needed; see the review's round-2 adjudication.)
# A run of short chunks ending in a ZWJ followed by a chunk starting with
# a variation selector + emoji.
_ZWJ_JOIN_BOUNDARY_TEXT = "".join(
    chr(c)
    for c in (
        0x23,
        0x5A,
        0x58,
        0x59,
        0x20,
        0x62,
        0x39,
        0x200D,
        0x20,
        0xFE0F,
        0x1F600,
        0x62,
        0x63,
        0x63,
        0x33,
        0x59,
        0x59,
        0x1F600,
        0x33,
        0x58,
        0x5A,
        0x58,
        0x59,
        0x23,
        0x39,
        0x30,
        0x30,
        0x59,
        0x63,
    )
)


class _WrapApp(App):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, text: str, max_rows: int = 6) -> None:
        super().__init__()
        self._text = text
        self._max_rows = max_rows

    def compose(self) -> ComposeResult:
        yield ConsoleDraftTextArea(
            self._text,
            id="console-draft-input",
            max_rows=self._max_rows,
        )


def _rendered_draft_rows(editor: ConsoleDraftTextArea) -> list[str]:
    return [editor.render_line(row).text for row in range(editor.size.height)]


@pytest.mark.asyncio
async def test_cjk_zwj_and_long_draft_wrap_within_editor_width() -> None:
    """Mounted ConsoleDraftTextArea wraps whitespace-flush, CJK, and ZWJ drafts cleanly within width."""
    assert len(_CJK_TEXT) == 47
    assert cell_len(_CJK_TEXT) == 87
    assert cell_len(_CJK_TEXT) > WIDTH > len(_CJK_TEXT)

    for text in (_WINDOWED_BOUNDARY_TEXT, _CJK_TEXT, f"{_ZWJ_WORD} {_ZWJ_EMOJI_STRING}", _ZWJ_JOIN_BOUNDARY_TEXT, "個個個"):
        app = _WrapApp(text)
        width = 8 if "個個個" == text else WIDTH
        async with app.run_test(size=(width, 16)) as pilot:
            await pilot.pause()
            editor = app.query_one("#console-draft-input", ConsoleDraftTextArea)
            for row in _rendered_draft_rows(editor):
                assert cell_len(row.rstrip()) <= editor.content_size.width or editor.content_size.width == 0
            assert editor.size.height <= 6


@pytest.mark.asyncio
async def test_bug1_unfocused_insert_keeps_the_sentinel_row_painted():
    """Insert prose ending in a sentinel while unfocused and verify the tail paints."""
    _, host = _ready_host()
    async with host.run_test(size=(120, 30)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        # Console's activation focus restore runs after mount + a 0.2s timer;
        # settle blur cleanly just like test_console_composer_state_restyle.py.
        for _ in range(20):
            if composer.draft_has_focus:
                composer.blur()
            await pilot.pause(0.05)
            if not composer.draft_has_focus:
                break
        if composer.draft_has_focus:
            composer.blur()
            await pilot.pause()
        assert composer.draft_has_focus is False

        composer.insert_text(_WINDOWED_BOUNDARY_TEXT)
        await pilot.pause()

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        painted_rows = _rendered_draft_rows(editor)
        assert any(_SENTINEL in row for row in painted_rows), painted_rows


@pytest.mark.asyncio
async def test_the_expanded_row_grows_with_the_draft_so_the_screen_shows_all_rows():
    """Parent #console-composer-expanded grows cleanly with #console-draft-input up to clamp."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=(120, 30)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.pause()

        composer.insert_text(_WINDOWED_BOUNDARY_TEXT)
        await pilot.pause()
        await pilot.pause()

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        expanded = composer.query_one("#console-composer-expanded")
        assert editor.region.height == ConsoleComposerBar.COMPACT_MAX_DRAFT_ROWS, (
            editor.region
        )
        assert expanded.region.height >= editor.region.height, (
            expanded.region,
            editor.region,
        )
        draft_last_row_y = editor.region.y + editor.region.height - 1
        assert draft_last_row_y < expanded.region.y + expanded.region.height, (
            "the draft's last row lies outside the parent row's screen region",
            expanded.region,
            editor.region,
        )


@pytest.mark.asyncio
async def test_home_on_a_long_draft_keeps_the_caret_and_leading_text_painted():
    """Caret at draft start (Home) on an overflowing draft paints row 0 and caret at (0, 0)."""
    _, host = _ready_host()
    async with host.run_test(size=(120, 30)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.pause()

        composer.load_draft(_WINDOWED_BOUNDARY_TEXT)
        composer.focus()
        await pilot.pause()
        composer.move_cursor_home()
        await pilot.pause()
        assert composer.cursor_index == 0

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        assert editor.cursor_location == (0, 0)
        assert editor.has_focus is True
        row0 = editor.render_line(0).text
        assert row0.lstrip().startswith("overflow filler row"), row0
        assert editor.lines_below > 0


@pytest.mark.asyncio
async def test_bug2_cjk_insert_keeps_the_tail_painted():
    """40 double-width CJK characters plus an ASCII tail wrap by cells and keep tail painted."""
    _, host = _ready_host()
    async with host.run_test(size=(120, 30)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        await pilot.pause()
        composer.blur()
        await pilot.pause()

        composer.insert_text(_CJK_TEXT)
        await pilot.pause()

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        painted_rows = _rendered_draft_rows(editor)
        assert any(_CJK_TAIL in row for row in painted_rows), painted_rows


# ---------------------------------------------------------------------------
# ADR-375 (F-02, F-20): Compact MAX_DRAFT_ROWS = 3 / standard 6 & margin: 0
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_compact_viewport_clamps_draft_to_3_rows_and_keeps_composer_onscreen():
    """ADR-375 (F-02): at 80x24 with 12-line draft + recovery + evidence, composer <= 4 rows and onscreen."""
    from tldw_chatbook.Chat.citation_evidence_models import (
        EvidenceBundle,
        EvidenceReference,
    )
    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleDispatchRecoveryAction,
        ConsoleDispatchRecoveryActionId,
        ConsoleDispatchRecoveryKind,
        ConsoleDispatchRecoveryState,
    )
    from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
    from tldw_chatbook.Widgets.Console.console_deck_tray import ConsoleDeckTray

    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        footer = console.query_one("#screen-footer-status")

        controller = console._ensure_console_chat_controller()
        recovery_state = ConsoleDispatchRecoveryState(
            kind=ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
            assistant_message_id="assistant-1",
            conversation_id="conversation-1",
            visible_copy="Response delivery status is unknown.",
            warning="Retry anyway may send a duplicate request.",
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
        controller.store.dispatch_recovery_for_presentation = lambda _sid: recovery_state
        bundle = EvidenceBundle(
            bundle_id="b1",
            query="q",
            source="Library Search/RAG",
            references=tuple(
                EvidenceReference(
                    evidence_id=f"S{i}",
                    source_id=f"m-{i}",
                    source_type="media",
                    title=f"Source {i}",
                    snippet=f"Body {i}",
                    authority_label="local",
                    status="available",
                    source_owner="local",
                )
                for i in range(1, 5)
            ),
        )
        launch = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Library Search/RAG retrieval",
            payload={"query": "q", "evidence_bundle": bundle.to_payload()},
            status="staged",
        )
        console._retrieval._stage_console_library_rag_launch(launch)
        console._sync_console_control_bar()
        composer.load_draft("\n".join(f"line {i}" for i in range(1, 13)))
        await pilot.pause(0.1)

        assert composer.effective_max_draft_rows() == 3
        assert composer.region.height <= 4, composer.region
        assert tray.display is True and tray.region.height == 1, tray.region
        assert len(tray.state.items) == 2
        assert composer.region.bottom <= footer.region.y, (
            composer.region,
            footer.region,
        )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_standard_viewport_clamps_draft_to_6_rows_with_zero_vertical_margin():
    """ADR-375 (F-02, F-20): at 120x40, margin is 0 and 12-line draft clamps to 6 rows."""
    app, _ = _ready_host()
    host = _CssTrueConsoleHarness(app)
    async with host.run_test(size=(120, 40)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.load_draft("\n".join(f"line {i}" for i in range(1, 13)))
        await pilot.pause(0.1)

        assert composer.styles.margin.top == 0
        assert composer.styles.margin.bottom == 0
        assert composer.effective_max_draft_rows() == 6
        assert composer.region.height <= 6, composer.region
        assert composer.region.height == 6, composer.region

        # Vertical-only resize across CONSOLE_COMPACT_HEIGHT_ROWS (35) updates the cap live.
        await pilot.resize_terminal(120, 24)
        await pilot.pause(0.1)
        assert composer.effective_max_draft_rows() == 3
        assert composer.region.height == 3, composer.region

        await pilot.resize_terminal(120, 40)
        await pilot.pause(0.1)
        assert composer.effective_max_draft_rows() == 6
        assert composer.region.height == 6, composer.region
