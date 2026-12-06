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
    "▌",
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
    from tldw_chatbook.Chat.console_cost_tracker import ConsoleCostState
    from tldw_chatbook.Chat.console_display_state import (
        CONSOLE_EMERGENCY_STOP_SEND_REASON,
        QUEUE_REASON_FULL,
        ConsoleAttachmentBlock,
        ConsoleBlockedReason,
        ConsoleControlState,
        build_console_disabled_reason,
    )
    from tldw_chatbook.UI.Console_Modules.composer_dispatch_gate import (
        derive_composer_dispatch_gate,
    )
    from tldw_chatbook.Widgets.Console.console_composer_menu_modal import (
        build_composer_menu_entries,
    )
    from tldw_chatbook.Widgets.Console.console_speech_controls import (
        ConsoleSpeechControls,
        ConsoleStateToggle,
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

    # Unarmed raw CLI primary label, disabled-reason gates, and menu entries use pure ASCII chrome.
    unarmed = derive_composer_dispatch_gate(
        draft_text="! ls",
        raw_cli_kind="raw",
        raw_cli_authority="unarmed",
    )
    assert unarmed.primary_label == "Arm..."
    assert unarmed.primary_label.isascii()

    for gate in (
        derive_composer_dispatch_gate(
            draft_text="hi",
            setup_blocked_reason=ConsoleBlockedReason("missing", code="provider_missing"),
        ),
        derive_composer_dispatch_gate(draft_text="hi", emergency_stop_held=True),
        derive_composer_dispatch_gate(draft_text="hi", dispatch_recovery_blocked=True),
        derive_composer_dispatch_gate(draft_text="hi", wake_turn_active=True),
        derive_composer_dispatch_gate(
            draft_text="hi", run_active=True, queue_count=10, queue_cap=10
        ),
        derive_composer_dispatch_gate(draft_text="hi", run_active=True, send_blocked=True),
    ):
        assert gate.inline_consequence.isascii(), gate.inline_consequence
        assert gate.primary_tooltip.isascii(), gate.primary_tooltip

    att_gate = derive_composer_dispatch_gate(
        draft_text="hi",
        attachment_block=ConsoleAttachmentBlock(
            notice="foo—bar.png can't accept images",
            reason="foo—bar.png can't accept images",
        ),
    )
    assert att_gate.inline_consequence == "Send blocked - foo—bar.png can't accept images"
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            queue_blocked_reason=QUEUE_REASON_FULL,
            send_label="Queue full",
            dash=resolve_glyph("—"),
        )
        == "Queue full - manage it to make room"
    )
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            setup_blocked_reason=ConsoleBlockedReason("missing", code="credential_missing"),
            dash=resolve_glyph("—"),
        )
        == "Send blocked - add an API key to continue"
    )
    assert (
        build_console_disabled_reason(
            action_id="send",
            has_draft=True,
            send_blocked=True,
            attachment_block=ConsoleAttachmentBlock(
                notice="foo—bar.png can't accept images",
                reason="foo—bar.png can't accept images",
            ),
            dash=resolve_glyph("—"),
        )
        == "Send blocked - foo—bar.png can't accept images"
    )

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
            yield ConsoleSpeechControls(id="console-speech-controls")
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
                ephemeral=True,
                id="console-status-chips",
            )

    app = _ChromeApp()
    async with app.run_test(size=(140, 20)) as pilot:
        await pilot.pause()
        controls = app.query_one("#console-speech-controls", ConsoleSpeechControls)
        controls.sync_hands_free_state(True, starting=True)
        await pilot.pause()
        hf_switch = controls.query_one("#console-hands-free-switch", ConsoleStateToggle)
        assert hf_switch.state_word == "Starting..."
        assert str(hf_switch.render()) == "Starting..."
        assert str(hf_switch.render()).isascii()

        composer = app.query_one("#console-native-composer", ConsoleComposerBar)
        menu_label = str(composer.query_one("#console-composer-menu", Button).label)
        assert menu_label == "+ Menu"
        assert menu_label.isascii()

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            stop_available=True,
            can_save_chatbook=False,
        )
        await pilot.pause()
        stop_label = str(
            composer.query_one("#console-stop-generation", Button).label
        )
        stop_trig_label = str(
            composer.query_one("#console-stop-menu-trigger", Button).label
        )
        mic_trig_label = str(
            composer.query_one("#console-dictation-menu-trigger", Button).label
        )
        assert stop_label == "# Stop"
        assert stop_trig_label == "v"
        assert mic_trig_label == "v"
        assert stop_label.isascii()
        composer.sync_action_state(
            has_draft=False,
            run_active=False,
            stop_available=False,
            can_save_chatbook=False,
        )
        await pilot.pause()

        # Option B PasteChip summaries & overflow badge emit pure ASCII while preserving user labels.
        from tldw_chatbook.UI.Console_Modules.deck_tray import (
            DeckItemKind,
            derive_deck_tray_state,
        )
        from tldw_chatbook.Widgets.Console.console_deck_tray import (
            _format_pill_text,
            _render_segments,
        )
        from tldw_chatbook.Widgets.Console.console_draft_text_area import (
            ConsoleDraftTextArea,
        )

        composer.load_draft("")
        composer.insert_file_segment("file body\n", "readme·1.md")
        await pilot.pause()
        file_tray = derive_deck_tray_state(paste_chips=composer.deck_tray_paste_chips())
        file_item = next(i for i in file_tray.items if i.kind is DeckItemKind.PASTE_CHIP)
        assert "readme·1.md" in _format_pill_text(1, file_item)
        assert "readme·1.md" in _render_segments(file_item, compact=False)

        composer.load_draft("")
        composer.insert_pasted_text("P" * (composer.paste_collapse_threshold + 1))
        await pilot.pause()
        paste_tray = derive_deck_tray_state(paste_chips=composer.deck_tray_paste_chips())
        paste_item = next(i for i in paste_tray.items if i.kind is DeckItemKind.PASTE_CHIP)
        rendered_compact = _render_segments(paste_item, compact=True)
        rendered_full = _render_segments(paste_item, compact=False)
        assert rendered_compact.isascii(), rendered_compact
        assert rendered_full.isascii(), rendered_full
        assert paste_item.actions
        assert paste_item.actions[0].label.isascii(), paste_item.actions[0].label
        assert "Expand" in paste_item.actions[0].label

        editor = composer.query_one("#console-draft-input", ConsoleDraftTextArea)
        composer.load_draft("\n".join(f"line {i}" for i in range(12)))
        await pilot.pause()
        badge = editor.overflow_badge_text()
        assert badge.isascii(), badge
        assert "^" in badge or "v" in badge, badge

        # Dictation tooltips, voice chip ellipses, and busy dictation copy emit ASCII chrome.
        mic = composer.query_one("#console-dictation", Button)
        voice_chip = composer.query_one("#console-voice-status", Static)
        composer.sync_dictation_state("starting")
        await pilot.pause()
        assert str(mic.tooltip) == "Preparing the speech model - press to cancel."
        assert voice_chip.render_line(0).text.strip().isascii()

        composer.sync_dictation_state("transcribing")
        await pilot.pause()
        assert str(mic.label) == "Dictate..."
        assert str(mic.tooltip) == "Transcribing..."
        assert voice_chip.render_line(0).text.strip().isascii()

        # Disabled-reason strip (run blocked, queue full, emergency stop, image-block preserving user filename).
        composer.sync_dictation_state("idle")
        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=True,
        )
        await pilot.pause()
        reason_strip = composer.query_one("#console-send-disabled-reason", Static)
        assert reason_strip.content.plain == "Send blocked - wait for the active run to finish"
        assert reason_strip.content.plain.isascii()

        composer.sync_action_state(
            has_draft=True,
            run_active=True,
            can_save_chatbook=False,
            send_blocked=True,
            send_label="Queue full",
            queue_blocked_reason=QUEUE_REASON_FULL,
            queue_count=10,
            queue_cap=10,
            queue_owned=True,
        )
        await pilot.pause()
        assert reason_strip.content.plain == "Queue full - manage it to make room"
        assert reason_strip.content.plain.isascii()

        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            can_save_chatbook=False,
            send_blocked=True,
            emergency_stop_held=True,
            queue_blocked_reason=CONSOLE_EMERGENCY_STOP_SEND_REASON,
        )
        await pilot.pause()
        assert reason_strip.content.plain == "Send held - emergency stop is on"
        assert reason_strip.content.plain.isascii()

        composer.sync_action_state(
            has_draft=True,
            run_active=False,
            can_save_chatbook=False,
            send_blocked=True,
            attachment_block=ConsoleAttachmentBlock(
                notice="foo—bar.png can't accept images",
                reason="foo—bar.png can't accept images",
            ),
        )
        await pilot.pause()
        assert (
            reason_strip.content.plain
            == "Send blocked - foo—bar.png can't accept images"
        )

        # Collapsed raw-CLI badge hides inline and embeds separator in Send tooltip at 80 cols.
        composer.load_draft("! ls")
        composer._raw_cli_prefix_typed = True
        composer._sync_raw_cli_state()
        await pilot.pause()
        raw_status = str(
            composer.query_one("#console-raw-cli-status", Static).renderable
        )
        assert raw_status == "RAW CLI - NOT ARMED"
        assert raw_status.isascii()

        arm_label = str(composer.query_one("#console-send-message", Button).label)
        assert arm_label == "Arm..."
        assert arm_label.isascii()

        await pilot.resize_terminal(80, 20)
        await pilot.pause()
        assert composer._raw_cli_inline_collapsed is True
        send_tooltip = str(composer.query_one("#console-send-message", Button).tooltip)
        assert send_tooltip.startswith("RAW CLI - NOT ARMED - "), send_tooltip
        assert send_tooltip.isascii(), send_tooltip

        # Busy dictation chip and narrow per-segment transcribing label emit ASCII chrome.
        composer.load_draft("")
        composer.sync_dictation_state("starting")
        composer.set_voice_preparing_message(
            "Local transcription busy — dictation will run next."
        )
        await pilot.pause()
        busy_painted = voice_chip.render_line(0).text.rstrip()
        assert (
            "Local transcription busy - dictation will run next." in busy_painted
        )
        assert busy_painted.isascii(), busy_painted
        assert (
            str(voice_chip.tooltip)
            == "Local transcription busy - dictation will run next."
        )

        # Narrowing further (e.g. 60 cols) triggers the compact "queued" fallback in ASCII too.
        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        busy_narrow = voice_chip.render_line(0).text.rstrip()
        assert "Local transcription busy - queued." in busy_narrow
        assert busy_narrow.isascii(), busy_narrow

        await pilot.resize_terminal(122, 20)
        await pilot.pause()
        composer.set_voice_status(
            "listening", elapsed_seconds=7, segment_transcribing=True
        )
        await pilot.pause()
        seg_painted = voice_chip.render_line(0).text.rstrip()
        assert seg_painted.isascii(), seg_painted
        assert "(~) Tr" in seg_painted and seg_painted.endswith("..."), seg_painted

        chips = app.query_one("#console-status-chips", ConsoleStatusChips)
        temp_text = chips.segment_text("temporary")
        assert temp_text == "Temporary - not saved - traces off"
        assert temp_text.isascii(), temp_text
        chips.sync_temporary_chip(True, capture_on=True)
        await pilot.pause()
        temp_capture = chips.segment_text("temporary")
        assert temp_capture == "Temporary - not saved - capture on"
        assert temp_capture.isascii(), temp_capture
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

        # ADR-375 Task 8 / Option B: updated placeholder and 4-slot status + +N v overflow in ASCII.
        composer.focus()
        composer.load_draft("")
        await pilot.pause()
        placeholder_plain = editor.render_line(0).text.strip()
        assert (
            placeholder_plain == "Ask, / commands, ! shell, or Ctrl+J newline..."
        ), placeholder_plain
        assert placeholder_plain.isascii()

        chips.sync_cost_state(
            ConsoleCostState(
                label="Context 4% · Current $0.00 · On next send ~+$0.01",
                compact_label="Ctx 4% · Now $0.00 · Next ~+$0.01",
                tooltip="cost",
                alert=False,
                cold=False,
            )
        )
        chips.sync_next_send_estimate("~$0.01")
        chips.sync_state(
            ConsoleControlState.from_values(
                provider="anthropic",
                model="claude-3-haiku",
                character="Guide",
                staged_source_count=2,
                tool_count=4,
                system_prompt_set=True,
                approval_count=1,
            )
        )
        chips.sync_run_chip(True, "Streaming…")
        await pilot.resize_terminal(60, 20)
        await pilot.pause()
        ascii_strip = chips.rendered_plain_text()
        assert ascii_strip.isascii(), ascii_strip
        assert "Run: Streaming..." in ascii_strip
        assert "[~] Temp" in ascii_strip
        assert "[!]" in ascii_strip
        assert "Library:" in ascii_strip
        assert " v" in ascii_strip or "+" in ascii_strip
