"""Console composer prompt-history UX (TASK-1364): ghost text and recall.

Covers the toad-inspired input UX ported onto the composer's segment/caret
model:

- Ghost text: most-recent-wins history prefix match rendered as a dimmed
  suffix after the caret; offered only on the live draft with an empty
  selection, the caret at end, and a draft that does not start with ``/``
  (the slash-command popup owns completion there). Right-arrow accepts.
- Recall: Up/Down walk history only when the caret sits on the first/last
  visual row of the wrapped draft; index 0 is the live draft, stashed while
  navigating and restored on return; clamped at the oldest entry.
"""

import json

import pytest

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_native_chat_flow import (
    _build_console_send_test_app,
    _configure_native_ready_console,
    _wait_for_reply,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_draft_text_area import ConsoleDraftTextArea


def _seeded_history(*inputs: str) -> PromptHistory:
    """Build a history store with in-memory entries only (no file IO)."""
    history = PromptHistory("/nonexistent/prompt_history.jsonl")
    history._entries = [{"input": text, "timestamp": 0.0} for text in inputs]
    history._loaded = True
    return history


def _composer_with_history(*inputs: str) -> ConsoleComposerBar:
    """Build an unmounted composer wired to a seeded history store."""
    composer = ConsoleComposerBar()
    composer.set_prompt_history(_seeded_history(*inputs))
    return composer


# ---------------------------------------------------------------------------
# Ghost-text suffix computation (unmounted segment-model tests)
# ---------------------------------------------------------------------------


def test_ghost_suffix_offers_most_recent_prefix_match():
    composer = _composer_with_history("fix the bug", "find it", "fix the tests")
    composer.insert_text("fi")
    assert composer._ghost_suffix() == "x the tests"

    composer.clear_draft()
    composer.insert_text("fin")
    assert composer._ghost_suffix() == "d it"


def test_ghost_suffix_requires_caret_at_end():
    composer = _composer_with_history("hello world")
    composer.insert_text("hel")
    assert composer._ghost_suffix() == "lo world"
    composer.move_cursor_left()
    assert composer._ghost_suffix() == ""
    composer.move_cursor_end()
    assert composer._ghost_suffix() == "lo world"


def test_ghost_suffix_suppressed_for_slash_command_drafts():
    """The slash-command popup owns completion for '/'-prefixed drafts."""
    composer = _composer_with_history("/help me with this")
    composer.insert_text("/he")
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_suppressed_with_selection_and_empty_draft():
    composer = _composer_with_history("hello world")
    assert composer._ghost_suffix() == ""  # empty draft

    composer.insert_text("hel")
    composer.select_all_draft()
    assert composer._ghost_suffix() == ""  # selection active


def test_ghost_suffix_suppressed_while_navigating_history():
    composer = _composer_with_history("hello world")
    composer.insert_text("hel")
    composer._history_index = -1
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_exact_match_offers_nothing():
    composer = _composer_with_history("hello")
    composer.insert_text("hello")
    assert composer._ghost_suffix() == ""


def test_ghost_suffix_without_history_store_is_empty():
    composer = ConsoleComposerBar()
    composer.insert_text("hel")
    assert composer._ghost_suffix() == ""


# ---------------------------------------------------------------------------
# Ghost-text rendering (ConsoleDraftTextArea native render_line pass)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_draft_editor_renders_italic_ghost_after_caret():
    from textual.app import App, ComposeResult

    class _App(App[None]):
        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("hello world"))
            yield composer

    app = _App()
    async with app.run_test(size=(60, 12)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        composer.insert_text("hel")
        await pilot.pause()

        strip = editor.render_line(0)
        assert "hello world" in strip.text
        ghost_segs = [
            seg for seg in strip if seg.style is not None and seg.style.italic
        ]
        assert ghost_segs
        assert "lo world" in "".join(seg.text for seg in ghost_segs)


@pytest.mark.asyncio
async def test_draft_editor_ghost_only_at_caret_end_and_focused():
    from textual.app import App, ComposeResult
    from textual.widgets import Button

    class _App(App[None]):
        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("hello world"))
            yield composer
            yield Button("Other", id="other")

    app = _App()
    async with app.run_test(size=(60, 12)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        composer.insert_text("hello")
        composer._sync_ghost_text_on_editor()
        await pilot.pause()

        # Caret mid-draft: ghost suffix is suppressed in both controller & strip.
        composer.set_cursor_index(2)
        composer._sync_ghost_text_on_editor()
        await pilot.pause()
        assert editor.ghost_text == ""
        assert "world" not in editor.render_line(0).text

        # Unfocused with caret at end: no ghost rendered.
        composer.load_draft("hel")
        composer._sync_ghost_text_on_editor()
        app.query_one("#other", Button).focus()
        await pilot.pause()
        composer._sync_ghost_text_on_editor()
        await pilot.pause()
        assert "lo world" not in editor.render_line(0).text


@pytest.mark.asyncio
async def test_draft_editor_ghost_never_grows_row_count():
    """A long ghost stays clipped to the line without growing editor rows."""
    from textual.app import App, ComposeResult

    class _App(App[None]):
        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("hel" + "lo " + "word " * 30))
            yield composer

    app = _App()
    async with app.run_test(size=(50, 12)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        composer.insert_text("hel")
        await pilot.pause()
        assert editor._target_height() == 1
        assert editor.render_line(0).text.startswith("hello ")


# ---------------------------------------------------------------------------
# Right-arrow acceptance
# ---------------------------------------------------------------------------


def test_accept_ghost_text_inserts_suffix_and_moves_caret_to_end():
    composer = _composer_with_history("hello world")
    composer.insert_text("hello w")

    assert composer.accept_ghost_text() is True
    assert composer.draft_text() == "hello world"
    assert composer.cursor_index == len("hello world")
    # The completed draft now matches the entry exactly -- nothing left to
    # suggest, so a second accept is a no-op (caret movement resumes).
    assert composer.accept_ghost_text() is False


def test_accept_ghost_text_without_suggestion_is_noop():
    composer = _composer_with_history("hello world")
    composer.insert_text("zzz")
    assert composer.accept_ghost_text() is False
    assert composer.draft_text() == "zzz"
    assert composer.cursor_index == 3


# ---------------------------------------------------------------------------
# Recall gating: first/last visual row of the wrapped draft
# ---------------------------------------------------------------------------


def test_recall_gating_single_row_draft():
    composer = _composer_with_history("older prompt")
    composer.insert_text("short")
    # Down only recalls while navigating (index < 0); at the live draft it
    # falls through to ordinary caret movement.
    assert composer.recall_history_next() is False
    # A single-row draft recalls on plain Up.
    assert composer.recall_history_previous() is True
    assert composer.draft_text() == "older prompt"
    assert composer._history_index == -1


@pytest.mark.asyncio
async def test_recall_gating_wrapped_draft_rows():
    from textual.app import App, ComposeResult

    class _App(App[None]):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("older prompt"))
            yield composer

    app = _App()
    async with app.run_test(size=(60, 14)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        composer.insert_text("x" * 100)  # wraps to multiple visual rows
        await pilot.pause()
        assert editor.total_visual_lines >= 2
        # Caret at end -> last visual row: Up moves the caret, no recall.
        assert composer.recall_history_previous() is False
        await pilot.press("up")
        await pilot.pause()
        assert composer.draft_text() == "x" * 100
        # Caret moved to row 0: Up now recalls.
        composer.move_cursor_home()
        await pilot.pause()
        assert composer.recall_history_previous() is True
        assert composer.draft_text() == "older prompt"


@pytest.mark.asyncio
async def test_recall_gating_middle_row_recalls_neither_direction():
    from textual.app import App, ComposeResult

    class _App(App[None]):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("older prompt", "newer prompt"))
            yield composer

    app = _App()
    async with app.run_test(size=(60, 14)) as pilot:
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        composer.insert_text("x" * 200)  # wraps to 3+ visual rows
        await pilot.pause()
        assert editor.total_visual_lines >= 3

        composer.set_cursor_index(100)  # middle wrapped row
        await pilot.pause()
        assert not editor.navigator.is_first_wrapped_line(editor.cursor_location)
        assert not editor.navigator.is_last_wrapped_line(editor.cursor_location)
        assert composer.recall_history_previous() is False

        composer._history_index = -1  # pretend we are navigating
        assert composer.recall_history_next() is False

        composer.move_cursor_home()  # first row
        await pilot.pause()
        assert composer.recall_history_next() is False

        composer.move_cursor_end()  # last row
        await pilot.pause()
        assert composer.recall_history_next() is True


def test_recall_gating_requires_history_and_empty_selection():
    composer = ConsoleComposerBar()
    composer.insert_text("short")
    assert composer.recall_history_previous() is False  # no store injected

    composer.set_prompt_history(_seeded_history())
    assert composer.recall_history_previous() is False  # empty history

    composer.set_prompt_history(_seeded_history("older prompt"))
    composer.select_all_draft()
    assert composer.recall_history_previous() is False  # selection active


# ---------------------------------------------------------------------------
# Recall navigation: stash/restore round-trip and clamping
# ---------------------------------------------------------------------------


def test_move_history_stashes_and_restores_live_draft():
    composer = _composer_with_history("first prompt", "second prompt")
    composer.insert_text("wip draft")
    history = composer._prompt_history

    assert composer.recall_history_previous() is True
    assert composer.draft_text() == "second prompt"
    assert composer._history_index == -1
    assert composer.cursor_index == len("second prompt")
    assert history.current == "wip draft"  # live draft stashed

    assert composer.recall_history_previous() is True
    assert composer.draft_text() == "first prompt"
    assert composer._history_index == -2

    # Clamped at the oldest entry: no-op, index unchanged.
    assert composer.recall_history_previous() is False
    assert composer.draft_text() == "first prompt"
    assert composer._history_index == -2

    assert composer.recall_history_next() is True
    assert composer.draft_text() == "second prompt"
    assert composer._history_index == -1

    # Back at the live draft: the stashed in-progress text is restored.
    assert composer.recall_history_next() is True
    assert composer.draft_text() == "wip draft"
    assert composer._history_index == 0
    assert composer.cursor_index == len("wip draft")


def test_move_history_repeated_stash_leaving_live_draft_once():
    """Re-navigating from the live draft re-stashes the CURRENT text."""
    composer = _composer_with_history("older prompt")
    composer.insert_text("wip one")
    history = composer._prompt_history

    assert composer.recall_history_previous() is True
    assert composer.recall_history_next() is True
    assert composer.draft_text() == "wip one"

    composer.insert_text(" v2")
    assert composer.recall_history_previous() is True
    assert history.current == "wip one v2"
    assert composer.recall_history_next() is True
    assert composer.draft_text() == "wip one v2"


def test_clear_history_resets_recall_index_to_live_draft():
    """An accepted send (the clear_history barrier) ends history navigation."""
    composer = _composer_with_history("older prompt")
    composer.insert_text("wip")
    composer._history_index = -1
    composer.clear_history()
    assert composer._history_index == 0


# ---------------------------------------------------------------------------
# Screen-level key routing (pilot tests)
# ---------------------------------------------------------------------------


def _seed_history_file(path, *inputs: str) -> None:
    with open(path, "w", encoding="utf-8") as history_file:
        for index, text in enumerate(inputs):
            history_file.write(
                json.dumps({"input": text, "timestamp": float(index)}) + "\n"
            )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_ghost_text_renders_and_right_arrow_accepts(
    tmp_path, monkeypatch
):
    history_path = tmp_path / "prompt_history.jsonl"
    _seed_history_file(history_path, "explain quantum computing")
    app = _build_test_app()
    # TASK-39166: the history now takes its default path lazily; the app seam
    # gives the Console this file instead.
    app.console_prompt_history_factory = lambda: PromptHistory(history_path)
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        # The screen shares ONE history store between composer and controller.
        assert composer._prompt_history is console._ensure_console_prompt_history()
        composer.focus()
        await pilot.pause(0.3)  # let the mount-time history load land

        composer.insert_text("explain qu")
        await pilot.pause(0.1)
        assert "explain quantum computing" in editor.render_line(0).text

        # Typing dismisses the ghost implicitly (prefix no longer matches).
        await pilot.press("x")
        await pilot.pause(0.1)
        assert "antum computing" not in editor.render_line(0).text
        composer.delete_left()
        await pilot.pause(0.1)
        assert "explain quantum computing" in editor.render_line(0).text

        await pilot.press("right")
        await pilot.pause(0.1)
        assert composer.draft_text() == "explain quantum computing"
        assert composer.cursor_index == len("explain quantum computing")

        # Right at the end with no suggestion falls back to a (no-op) move.
        await pilot.press("right")
        await pilot.pause(0.1)
        assert composer.cursor_index == len("explain quantum computing")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_up_down_recall_gated_to_boundary_rows(tmp_path, monkeypatch):
    history_path = tmp_path / "prompt_history.jsonl"
    _seed_history_file(history_path, "first prompt", "second prompt")
    app = _build_test_app()
    # TASK-39166: the history now takes its default path lazily; the app seam
    # gives the Console this file instead.
    app.console_prompt_history_factory = lambda: PromptHistory(history_path)
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.focus()
        await pilot.pause(0.3)

        # Two-row multiline draft: Up navigates within rows and never clobbers
        # the multiline draft even on row 0 (ADR-375); explicit Alt+Up /
        # Alt+Down recalls history and restores the stashed multiline draft.
        composer.load_draft("line one\nline two")
        await pilot.pause(0.1)
        await pilot.press("up")
        await pilot.pause(0.1)
        assert composer.draft_text() == "line one\nline two"
        # Caret moved up one row at the same column (row 0, col 8).
        assert composer.cursor_index == 8
        assert editor.cursor_location == (0, 8)
        assert editor.total_visual_lines == 2

        # Plain Up on row 0 of multiline draft preserves the draft.
        await pilot.press("up")
        await pilot.pause(0.1)
        assert composer.draft_text() == "line one\nline two"

        # Explicit Alt+Up recalls older history from a multiline draft.
        await pilot.press("alt+up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "second prompt"
        await pilot.press("alt+up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "first prompt"
        # Clamped at the oldest entry.
        await pilot.press("alt+up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "first prompt"

        # Alt+Down walks back; the stashed live draft returns at index 0.
        await pilot.press("alt+down")
        await pilot.pause(0.2)
        assert composer.draft_text() == "second prompt"
        await pilot.press("alt+down")
        await pilot.pause(0.2)
        assert composer.draft_text() == "line one\nline two"

        # Single-line draft: plain Up/Down recall history on first/last row.
        composer.load_draft("single line draft")
        await pilot.pause(0.1)
        await pilot.press("up")
        await pilot.pause(0.2)
        assert composer.draft_text() == "second prompt"
        await pilot.press("down")
        await pilot.pause(0.2)
        assert composer.draft_text() == "single line draft"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_console_send_records_to_shared_prompt_history(tmp_path, monkeypatch):
    """An accepted send lands once in the JSONL store the composer reads."""
    from Tests.UI.test_console_native_chat_flow import CapturingGateway

    history_path = tmp_path / "prompt_history.jsonl"
    gateway = CapturingGateway()
    app = _build_console_send_test_app()
    # TASK-39166: the history now takes its default path lazily; the app seam
    # gives the Console this file instead.
    app.console_prompt_history_factory = lambda: PromptHistory(history_path)
    _configure_native_ready_console(app)
    app.console_provider_gateway_factory = lambda: gateway
    host = ConsoleHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        console = host.screen_stack[-1]
        await _wait_for_selector(console, pilot, "#console-native-composer")

        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        await pilot.pause(0.3)

        composer.load_draft("record this send")
        await pilot.pause(0.1)
        await pilot.press("enter")
        await _wait_for_reply(console, pilot, "accepted")
        for _ in range(50):
            await pilot.pause(0.05)
            if history_path.exists() and history_path.read_text().strip():
                break

        lines = history_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["input"] == "record this send"

        # The accepted send also ended history navigation at the live draft.
        assert composer._history_index == 0


@pytest.mark.asyncio
async def test_placeholder_and_ghost_use_theme_text_placeholder_not_bright_black(
    monkeypatch,
):
    """ADR-375 (F-06): placeholder and ghost text resolve `$ds-text-placeholder`
    (`$text-muted`) with `italic` on ghost text rather than hardcoded
    `"bright_black"`, clearing `>= 4.5:1` across dark, light, HC, and NO_COLOR."""
    from textual.app import App, ComposeResult
    from textual.color import Color

    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
    from Tests.UI.test_theme_contrast import _ratio
    from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
        resolve_placeholder_color,
    )
    from tldw_chatbook.css.Themes.themes import ALL_THEMES

    assert not hasattr(ConsoleComposerBar, "GHOST_TEXT_STYLE")
    assert (
        resolve_placeholder_color({"surface": "ansi_default", "text-muted": "auto 60%"})
        == "dim"
    )

    def _rendered_draft_colors(host_app, widget) -> set[tuple[str, str]]:
        strips = host_app.screen._compositor.render_strips()
        pairs: set[tuple[str, str]] = set()
        for y in range(widget.region.y, widget.region.bottom):
            x = 0
            for seg in strips[y]:
                nx = x + seg.cell_length
                if x < widget.region.right and nx > widget.region.x and seg.text.strip():
                    st = seg.style
                    if (
                        st.color
                        and st.color.triplet
                        and st.bgcolor
                        and st.bgcolor.triplet
                    ):
                        pairs.add(
                            (
                                Color(*st.color.triplet).hex,
                                Color(*st.bgcolor.triplet).hex,
                            )
                        )
                x = nx
        return pairs

    class _ComposerThemeApp(App):
        CSS_PATH = str(BUNDLED_STYLESHEET)

        def compose(self) -> ComposeResult:
            composer = ConsoleComposerBar(id="console-native-composer")
            composer.set_prompt_history(_seeded_history("explain quantum computing"))
            yield composer

    for theme_name, use_no_color in (
        ("textual-dark", False),
        ("textual-light", False),
        ("paper_light", False),
        ("high_contrast_yellow_black", False),
        ("textual-dark", True),
    ):
        if use_no_color:
            monkeypatch.setenv("NO_COLOR", "1")
        else:
            monkeypatch.delenv("NO_COLOR", raising=False)
        app = _ComposerThemeApp()
        async with app.run_test(size=(120, 16)) as pilot:
            for theme in ALL_THEMES:
                app.register_theme(theme)
            app.theme = theme_name
            composer = app.query_one("#console-native-composer", ConsoleComposerBar)
            editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
            composer.focus()
            await pilot.pause()
            await pilot.pause()

            # Placeholder while empty and focused must not paint bright_black.
            placeholder_strip = editor.render_line(0)
            assert all(
                "bright_black" not in str(seg.style) for seg in placeholder_strip
            )
            placeholder_pairs = _rendered_draft_colors(app, editor)
            assert placeholder_pairs
            for fg, bg in placeholder_pairs:
                assert _ratio(fg, bg) >= 4.5, (
                    f"{theme_name} (NO_COLOR={use_no_color}) placeholder "
                    f"{fg} on {bg} is {_ratio(fg, bg):.2f}:1"
                )

            # Ghost text uses italic + theme placeholder color and clears AA.
            composer.insert_text("explain qu")
            await pilot.pause()
            ghost_strip = editor.render_line(0)
            ghost_segs = [
                seg for seg in ghost_strip if seg.style is not None and seg.style.italic
            ]
            assert ghost_segs, (
                f"{theme_name}: expected italic ghost segment, got {ghost_strip!r}"
            )
            assert all(
                "bright_black" not in str(seg.style) for seg in ghost_strip
            )
            for fg, bg in _rendered_draft_colors(app, editor):
                assert _ratio(fg, bg) >= 4.5, (
                    f"{theme_name} (NO_COLOR={use_no_color}) ghost/draft "
                    f"{fg} on {bg} is {_ratio(fg, bg):.2f}:1"
                )
