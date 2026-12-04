"""Glyph-per-meaning guard for the Console glyph vocabulary.

CN-05 (TASK-2154.13): "◌" used to mark temporary session tabs AND
voice-pipeline working states; "●" used to mark agent runs AND live voice
capture. One glyph must mean one thing everywhere it appears, so the voice
lifecycle got its own pair (◉ recording / ◐ working). These tests lock the
separation so a future reuse of a glyph re-collides loudly, here, instead of
silently in two adjacent UI regions again.
"""

from tldw_chatbook.Chat.console_chat_models import CONSOLE_RUN_MARKER_GLYPHS
from tldw_chatbook.Chat.console_glyphs import (
    GLYPH_IN_PROGRESS,
    GLYPH_TEMPORARY,
    GLYPH_VOICE_RECORDING,
    GLYPH_VOICE_WORKING,
)

_RUN_GLYPHS = {glyph for glyph in CONSOLE_RUN_MARKER_GLYPHS.values() if glyph}


def test_voice_glyphs_do_not_collide_with_run_or_temporary_markers():
    """◉/◐ belong to the voice lifecycle only."""
    assert GLYPH_VOICE_RECORDING not in _RUN_GLYPHS
    assert GLYPH_VOICE_WORKING not in _RUN_GLYPHS
    assert GLYPH_VOICE_RECORDING != GLYPH_TEMPORARY
    assert GLYPH_VOICE_WORKING != GLYPH_TEMPORARY
    assert GLYPH_VOICE_RECORDING != GLYPH_VOICE_WORKING


def test_run_and_temporary_glyphs_stay_distinct():
    """The original CN-05 collisions must not be reintroduced at the source."""
    assert GLYPH_IN_PROGRESS != GLYPH_TEMPORARY
    assert GLYPH_TEMPORARY not in _RUN_GLYPHS


# ---------------------------------------------------------------------------
# AC-01 (TASK-2154.19): ASCII-safe fallback mode.
# ---------------------------------------------------------------------------

import pytest  # noqa: E402

from tldw_chatbook.Chat.console_chat_models import ConsoleRunMarker  # noqa: E402
from tldw_chatbook.Chat.console_glyphs import (  # noqa: E402
    GLYPH_ACTIVE,
    GLYPH_CLOSE,
    GLYPH_COLLAPSE_LEFT,
    GLYPH_COLLAPSE_RIGHT,
    GLYPH_COLLAPSED,
    GLYPH_DONE,
    GLYPH_EXPANDED,
    GLYPH_SOURCE_MEDIA,
    GLYPH_SOURCE_NOTE,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import (  # noqa: E402
    ConsoleComposerBar,
)
from tldw_chatbook.Widgets.Console.console_session_surface import (  # noqa: E402
    ConsoleSessionSurface,
)
from tldw_chatbook.Widgets.glyph_fallback import (  # noqa: E402
    ASCII_GLYPH_FALLBACKS,
    FRAME_GLYPH_FALLBACKS,
    ascii_glyph_mode,
    resolve_glyph,
    resolve_glyph_text,
    set_ascii_glyph_mode,
)

_VOCABULARY = {
    GLYPH_ACTIVE,
    GLYPH_CLOSE,
    GLYPH_COLLAPSE_LEFT,
    GLYPH_COLLAPSE_RIGHT,
    GLYPH_COLLAPSED,
    GLYPH_DONE,
    GLYPH_EXPANDED,
    GLYPH_IN_PROGRESS,
    GLYPH_SOURCE_MEDIA,
    GLYPH_SOURCE_NOTE,
    GLYPH_TEMPORARY,
    GLYPH_VOICE_RECORDING,
    GLYPH_VOICE_WORKING,
    ConsoleComposerBar.CURSOR_GLYPH,
    "📎",
} | _RUN_GLYPHS


@pytest.fixture
def ascii_mode():
    """Run one test with ASCII mode on and ALWAYS restore the off default."""
    set_ascii_glyph_mode(True)
    try:
        yield
    finally:
        set_ascii_glyph_mode(False)


def test_ascii_fallback_map_covers_the_console_vocabulary():
    """Every status marker has an ASCII substitute assigned."""
    missing = _VOCABULARY - set(ASCII_GLYPH_FALLBACKS)
    assert not missing, f"glyphs without an ASCII fallback: {sorted(missing)}"


def test_ascii_fallbacks_are_pure_ascii_and_nonempty():
    for glyph, fallback in ASCII_GLYPH_FALLBACKS.items():
        assert fallback, f"{glyph!r} maps to an empty fallback"
        assert fallback.isascii(), f"{glyph!r} fallback {fallback!r} is not ASCII"


def test_resolve_glyph_is_identity_in_default_mode():
    """The out-of-the-box glyph set is unchanged (AC-01 default)."""
    assert ascii_glyph_mode() is False
    for glyph in _VOCABULARY:
        assert resolve_glyph(glyph) == glyph
    assert (
        resolve_glyph_text("◌ scratch ◐ Transcribing…") == "◌ scratch ◐ Transcribing…"
    )


def test_resolve_glyph_substitutes_in_ascii_mode(ascii_mode):
    assert resolve_glyph("●") == "[*]"
    assert resolve_glyph("◌") == "[~]"
    assert resolve_glyph("✕") == "x"
    assert resolve_glyph("▾") == "v"
    # Unknown glyphs pass through untouched in both modes.
    assert resolve_glyph("?") == "?"
    assert resolve_glyph("") == ""


def test_resolve_glyph_text_maps_embedded_markers(ascii_mode):
    assert (
        resolve_glyph_text(ConsoleComposerBar.VOICE_CHIP_TRANSCRIBING_LABEL)
        == "(~) Transcribing…"
    )
    assert resolve_glyph_text("Composer ▾") == "Composer v"
    assert resolve_glyph_text("📎 2 files") == "[+] 2 files"
    # Plain ASCII text is identity even with the mode on.
    assert resolve_glyph_text("Send") == "Send"


#: Roleplay frame B1 (spec section 4.12, G20): the frame's own vocabulary.
_ROLEPLAY_FRAME_GLYPHS = {
    "›": ">",
    "‹": "<",
    "…": "...",
    "·": "-",
    "—": "-",
    "⇥": ">|",
    "→": "->",
    "←": "<-",
    "↑": "^",
    "↓": "v",
    "×": "x",
}


def test_roleplay_frame_glyphs_have_their_ascii_substitutes(ascii_mode):
    for glyph, substitute in _ROLEPLAY_FRAME_GLYPHS.items():
        assert FRAME_GLYPH_FALLBACKS[glyph] == substitute
        assert resolve_glyph(glyph) == substitute
    # "×" (multiplication) and "✕" (close) are different characters.
    assert ASCII_GLYPH_FALLBACKS["✕"] == "x"


def test_frame_glyphs_never_rewrite_console_user_text(ascii_mode):
    """Owner decision 2026-10-09: the frame table is glyph-by-glyph only."""
    text = "a→b ← ↑↓ ⇥ ‹x› — 2×3 · end…"
    assert set(_ROLEPLAY_FRAME_GLYPHS) <= set(text)
    assert resolve_glyph_text(text) == text
    assert resolve_glyph("…") == "..."
    assert resolve_glyph("›") == ">"
    assert not set(FRAME_GLYPH_FALLBACKS) & set(ASCII_GLYPH_FALLBACKS)


def test_tab_label_uses_ascii_markers_in_ascii_mode(ascii_mode):
    label = ConsoleSessionSurface._tab_label(
        "scratch", marker=ConsoleRunMarker.RUNNING, ephemeral=True
    )
    # Temporary and running stack, temporary outermost: "[~] [*] scratch".
    assert label.startswith("[~]")
    assert "[*]" in label
    assert not any(char in label for char in ("●", "◌"))


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_composer_status_and_menu_ascii_mode_emit_only_ascii_chrome(ascii_mode):
    """ADR-375 (F-18): every composer, status, and menu chrome label emits pure
    ASCII in ASCII mode while keeping user text untouched by frame punctuation."""
    from textual.app import App, ComposeResult
    from textual.widgets import Button, Static

    from Tests.UI.consolidated_css import BUNDLED_STYLESHEET
    from tldw_chatbook.Chat.console_display_state import ConsoleControlState
    from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
        derive_composer_dispatch_gate,
    )
    from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
        build_composer_menu_entries,
    )
    from tldw_chatbook.Widgets.Console.console_status_chips import (
        ConsoleStatusChips,
        ConsoleStatusText,
    )

    expected_markers = {
        "▴": "^",
        "◀": "<",
        "▶": ">",
        "■": "#",
        "▲": "^",
        "📋": "[P]",
    }
    for glyph, substitute in expected_markers.items():
        assert ASCII_GLYPH_FALLBACKS[glyph] == substitute
        assert resolve_glyph(glyph) == substitute
        assert resolve_glyph_text(f"x {glyph}") == f"x {substitute}"

    # Unarmed raw CLI primary label and menu entries use pure ASCII chrome.
    unarmed = derive_composer_dispatch_gate(
        draft_text="! ls",
        raw_cli_kind="raw",
        raw_cli_authority="unarmed",
    )
    assert unarmed.primary_label == "Arm..."
    assert unarmed.primary_label.isascii()

    entries = build_composer_menu_entries(
        draft_available=True,
        improvement_undo_available=True,
        ephemeral=True,
        mixin_count=2,
    )
    for entry in entries:
        assert entry.label.isascii(), f"non-ASCII menu label: {entry.label!r}"
    unavailable_prompts = next(
        e
        for e in build_composer_menu_entries(mixin_count=None)
        if e.action_id == "prompts"
    )
    assert unavailable_prompts.label == "Prompts - choices unavailable..."
    assert unavailable_prompts.label.isascii()

    class _ChromeApp(App):
        CSS_PATH = str(BUNDLED_STYLESHEET)

        def compose(self) -> ComposeResult:
            yield ConsoleComposerBar(
                id="console-native-composer",
                raw_cli_authority_provider=lambda: "unarmed",
            )
            yield ConsoleStatusChips(
                ConsoleControlState(
                    provider_label="Provider: OpenAI",
                    model_label="Model: gpt-4o",
                    assistant_label="Assistant: General",
                    rag_label="Library",
                    sources_label="Sources: 0 staged",
                    tools_label="Tools: 0 ready",
                    approvals_label="Approvals: 0 pending",
                ),
                id="console-status-chips",
            )

    app = _ChromeApp()
    async with app.run_test(size=(140, 16)) as pilot:
        await pilot.pause()
        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        collapse_label = str(
            composer.query_one("#console-composer-collapse", Button).label
        )
        expand_label = str(
            composer.query_one("#console-composer-expand", Button).label
        )
        assert collapse_label == "Composer v"
        assert expand_label == "Expand ^"
        assert collapse_label.isascii()
        assert expand_label.isascii()

        composer.load_draft("! ls")
        composer._raw_cli_prefix_typed = True
        composer._sync_raw_cli_state()
        await pilot.pause()
        raw_status = str(
            composer.query_one("#console-raw-cli-status", Static).renderable
        )
        assert raw_status == "RAW CLI - NOT ARMED"
        assert raw_status.isascii()

        collapsed_status = composer._collapsed_status_text()
        assert collapsed_status.isascii(), collapsed_status

        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        left_arrow = str(
            chips.query_one("#console-status-scroll-left", Button).label
        )
        right_arrow = str(
            chips.query_one("#console-status-scroll-right", Button).label
        )
        assert left_arrow == "<"
        assert right_arrow == ">"
        status_text = chips.query_one("#console-status-text", ConsoleStatusText)
        renderable = status_text.renderable
        rendered_line = (
            renderable.plain
            if hasattr(renderable, "plain")
            else str(status_text.render())
        )
        assert " - " in rendered_line
        assert rendered_line.isascii(), rendered_line
