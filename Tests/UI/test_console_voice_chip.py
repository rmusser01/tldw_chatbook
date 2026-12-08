"""Console composer voice-status chip tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Static

from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_voice_input import (
    STATE_ERROR,
    STATE_IDLE,
    STATE_LISTENING,
    STATE_PREPARING,
)
from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile
VOICE_COPY_SIZE = (160, 24)


class ComposerApp(ConsolidatedCSSApp):
    CSS_PATH = str(BUNDLED_STYLESHEET)

    def compose(self):
        yield ConsoleComposerBar(id="console-native-composer")


class ProductionCssComposerApp(ComposerApp):
    """Mount the composer with the generated production stylesheet."""

    # ADR-161 task 10: the console vocabulary rides the bundle itself.
    CSS_PATH = [
        str(Path(__file__).resolve().parents[2] / "tldw_chatbook/css" / name)
        for name in ("tldw_cli_modular.tcss",)
    ]


@pytest.mark.asyncio
async def test_voice_presentation_reads_current_composer_helper_bindings(monkeypatch):
    from tldw_chatbook.Widgets.Console import console_composer_bar as owner

    app = ProductionCssComposerApp()
    async with app.run_test(size=(120, 35)) as pilot:
        await pilot.pause()
        composer = app.query_one(ConsoleComposerBar)
        cleared, swapped = [], []
        original_clear = owner._clear_static_content
        original_swap = owner._swap_size_class

        def clear(widget):
            cleared.append(widget)
            return original_clear(widget)

        def swap(widget, prefix, wanted):
            swapped.append((widget, prefix, wanted))
            return original_swap(widget, prefix, wanted)

        monkeypatch.setattr(owner, "resolve_glyph", lambda _name: "REC")
        monkeypatch.setattr(owner, "_clear_static_content", clear)
        monkeypatch.setattr(owner, "_swap_size_class", swap)
        composer.set_voice_status(STATE_LISTENING, elapsed_seconds=3)
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        assert "REC 0:03" in _painted(chip)
        composer.set_voice_status(STATE_IDLE)
        await pilot.pause()
        assert chip in cleared
        assert (chip, "w-", "w-0") in swapped


def _visible(widget) -> bool:
    """True only when the widget and every ancestor are displayed.

    `renderable` having text proves nothing: #console-composer-status carries
    `console-hidden-control` (display: none) and would happily hold a string
    no user can see.
    """
    node = widget
    while node is not None:
        if not getattr(node, "display", True):
            return False
        node = node.parent
    return True


def _painted(widget) -> str:
    """Return the text the widget actually paints on its first (only) row.

    Not `str(widget.renderable)`: that is the raw value handed to `update()`,
    *before* Textual's markup parser has had a go at it. Asserting on it let
    `test_whisper_bracket_tokens_render_literally` pass while the terminal
    showed "● 0:03    hi" -- the uppercase Whisper tokens were parsed as markup
    tags and dropped. Mirrors the helper in `test_console_dictation_firstrun.py`.

    The painted line is also truncated to the chip's width (42 cells at most),
    so anything asserted through here has to be short enough to fit.
    """
    return widget.render_line(0).text.rstrip()


@pytest.mark.asyncio
async def test_idle_collapses_a_chip_that_was_showing():
    """Show it first: asserting width==0 on a never-shown chip proves nothing.

    The chip starts at width 0 from `compose()`, so a bare idle assertion
    would pass even if `set_voice_status` were a no-op.
    """
    app = ComposerApp()
    async with app.run_test(size=(120, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(STATE_LISTENING, partial="hello", elapsed_seconds=1)
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        assert chip.styles.width.value > 0
        assert _painted(chip) != ""

        composer.set_voice_status(STATE_IDLE)
        await pilot.pause()

        assert chip.has_class("w-0") and chip.region.width == 0
        assert chip.display is False
        assert _painted(chip) == ""


@pytest.mark.asyncio
async def test_chip_is_actually_visible_while_listening():
    app = ComposerApp()
    async with app.run_test(size=(140, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(
            STATE_LISTENING, partial="and compare them to", elapsed_seconds=7
        )
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        assert _visible(chip)
        assert chip.styles.width.value > 0
        assert "0:07" in _painted(chip)
        assert "and compare them to" in _painted(chip)


@pytest.mark.asyncio
async def test_whisper_bracket_tokens_render_literally():
    """[BLANK_AUDIO] is routine Whisper output and is not Rich markup.

    Asserted on the painted line, not `renderable`: `rich.markup.escape` only
    escapes tags opening with `[a-z#/@]`, so these uppercase tokens went through
    it unchanged and were then stripped by Textual's markup parser at paint
    time. The old `renderable` assertion could never have caught that -- it read
    the string *before* parsing, and passed with no fix in place at all.
    """
    app = ComposerApp()
    async with app.run_test(size=(145, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(
            STATE_LISTENING, partial="[BLANK_AUDIO] [Music] hi", elapsed_seconds=3
        )
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        painted = _painted(chip)
        assert "[BLANK_AUDIO]" in painted
        assert "[Music]" in painted
        assert painted.endswith("hi")


@pytest.mark.asyncio
async def test_a_bracketed_path_in_a_partial_does_not_blank_the_chip():
    """The other half: `[/tmp/x]` is a `MarkupError`, not a swallowed tag.

    Escaping used to be what stopped this crashing the paint; whatever replaced
    it has to cover this case too, or the fix for the tokens above reintroduces
    a chip that raises instead of rendering.
    """
    app = ComposerApp()
    async with app.run_test(size=(120, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(
            STATE_LISTENING, partial="[/tmp/x] ok", elapsed_seconds=3
        )
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        painted = _painted(chip)
        assert "[/tmp/x]" in painted
        assert painted.endswith("ok")


@pytest.mark.asyncio
async def test_narrow_terminal_hides_chip_below_legible_budget_without_changing_draft():
    app = ComposerApp()
    # At 100 cols in ComposerApp, budget is 15 (room=6 <= 8): chip drops partial
    # while keeping "◉ 0:03" and protecting the 55% draft floor; at 80 cols chip hides.
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.load_draft("retained draft")
        composer.set_voice_status(
            STATE_LISTENING, partial="a very long partial transcript", elapsed_seconds=3
        )
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        assert "very long partial" not in _painted(chip)
        assert "◉" in _painted(chip)

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert not _visible(chip)
        assert chip.region.area == 0
        assert composer._voice_chip_last_width == 0
        assert composer.draft_text() == "retained draft"

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert not _visible(chip)


@pytest.mark.asyncio
async def test_the_transcribing_label_truncates_from_the_right_not_the_left():
    """Review L3: at a composer width that gives the label a room of 9..14
    cells, a right-truncating `[-room:]` slice (correct for `partial`, wrong
    for a fixed constant) painted "scribing…" -- the label's own trailing
    ellipsis surviving while its meaningful prefix was cut. The fix keeps
    the START of the label and puts the ellipsis at the cut, so "Transcr"
    (the readable, identifying part) must survive, never "scribing".

    Terminal width 112 in ComposerApp lands the chip budget at 21 and `room` at
    12 cells -- squarely inside the buggy 9..14 window under ADR-376 55% floor.
    """
    app = ComposerApp()
    async with app.run_test(size=(112, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(
            STATE_LISTENING, elapsed_seconds=7, segment_transcribing=True
        )
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        painted = _painted(chip)
        assert 9 <= composer._voice_chip_last_width - len("◉ 0:07") - 3 <= 14
        assert "◉" in painted
        assert "Transcr" in painted, (
            f"expected the label's start to survive, got {painted!r}"
        )
        assert "scribing" not in painted, (
            f"the label was still truncated from the left, got {painted!r}"
        )


@pytest.mark.asyncio
async def test_preparing_and_error_states_render_their_message():
    app = ComposerApp()
    async with app.run_test(size=(120, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.set_voice_status(STATE_PREPARING, message="Loading model…")
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)
        assert "Loading model…" in _painted(chip)

        composer.set_voice_status(STATE_ERROR, message="No microphone access.")
        await pilot.pause()
        assert "No microphone access." in _painted(chip)


@pytest.mark.asyncio
async def test_busy_dictation_copy_uses_the_existing_chip_and_clears_at_idle():
    app = ProductionCssComposerApp()
    async with app.run_test(size=(80, 12)) as pilot:
        await pilot.pause()
        composer = app.query_one(ConsoleComposerBar)
        message = "Local transcription busy — dictation will run next."
        presentation = [
            composer.query_one(selector)
            for selector in (
                "#console-composer-menu",
                "#console-command-visible-text",
                "#console-send-disabled-reason",
            )
        ]
        actions = composer.query_one("#console-composer-actions")
        mic = composer.query_one("#console-dictation")
        idle_action_width = actions.region.width
        idle_mic_width = mic.region.width
        visibility_before = tuple(_visible(widget) for widget in presentation)
        assert all(visibility_before[:2])

        composer.sync_dictation_state("starting")
        composer.set_voice_preparing_message(message)
        await pilot.pause()
        chip = composer.query_one("#console-voice-status", Static)

        # Under ADR-210 Step 1 (idle right cluster=14), full busy copy now fits at 80 cols.
        assert message in _painted(chip)
        assert str(chip.tooltip) == message
        assert _visible(chip)
        assert all(not _visible(widget) for widget in presentation)
        assert idle_action_width == 14
        assert actions.region.width == idle_action_width
        assert mic.region.width == idle_mic_width
        assert actions.region.right <= composer.region.right <= app.size.width
        assert mic.region.right <= composer.region.right
        assert _visible(mic)
        assert await pilot.click(mic) is True

        # An ordinary control-bar refresh must not erase the busy status.
        composer.sync_dictation_state("starting")
        await pilot.pause()
        assert message in _painted(chip)
        assert str(chip.tooltip) == message

        # Narrowing further (60 cols) triggers the compact "queued." fallback cleanly.
        await pilot.resize_terminal(60, 12)
        await pilot.pause()
        assert "Local transcription busy — queued." in _painted(chip)

        composer.sync_dictation_state("idle")
        await pilot.pause()
        assert chip.has_class("w-0") and chip.region.width == 0
        assert chip.display is False
        assert _painted(chip) == ""
        assert tuple(_visible(widget) for widget in presentation) == visibility_before


@pytest.mark.asyncio
async def test_busy_presentation_preserves_draft_and_caret_then_restores_recording():
    app = ProductionCssComposerApp()
    async with app.run_test(size=(80, 12)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        composer.load_draft("keep this draft")
        for _ in range(5):
            composer.move_cursor_left()
        before_text = composer.draft_text()
        before_caret = composer.cursor_index
        controls = [
            composer.query_one(selector)
            for selector in (
                "#console-composer-menu",
                "#console-command-visible-text",
            )
        ]
        reason = composer.query_one("#console-send-disabled-reason")

        composer.sync_dictation_state("starting")
        composer.set_voice_preparing_message(
            "Local transcription busy — dictation will run next."
        )
        await pilot.pause()

        assert all(not _visible(widget) for widget in (*controls, reason))
        assert composer.draft_text() == before_text
        assert composer.cursor_index == before_caret

        composer.sync_dictation_state("recording")
        await pilot.pause()

        assert all(_visible(widget) for widget in controls)
        assert not _visible(reason)
        assert composer.draft_text() == before_text
        assert composer.cursor_index == before_caret


@pytest.mark.asyncio
async def test_busy_presentation_suppresses_and_restores_staged_attachment():
    app = ProductionCssComposerApp()
    async with app.run_test(size=(80, 12)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        indicator = composer.query_one("#console-attachment-indicator", Static)
        draft = composer.query_one("#console-command-visible-text", Static)
        actions = composer.query_one("#console-composer-actions")
        # ADR-376 Task 6 retired bulk #console-clear-attachment from the composer action bar.
        assert list(composer.query("#console-clear-attachment")) == []

        # ADR-376 Interim F-01: at 80 cols the inline attachment chip yields to
        # preserve the draft floor.
        composer.set_pending_attachment_label("2 files", count=2, total=5)
        await pilot.pause()
        assert not _visible(indicator)
        assert draft.content_region.width >= 32
        assert actions.region.width == 14

        # Widening to >=120 cols restores the standalone inline attachment indicator cleanly.
        await pilot.resize_terminal(120, 12)
        await pilot.pause()
        assert "2 files" in _painted(indicator)
        assert _visible(indicator)
        assert actions.region.width == 18

        composer.set_voice_status(
            STATE_PREPARING,
            message="Local transcription busy — dictation will run next.",
        )
        # A production control-bar refresh may reapply this setter while the
        # deferred capture still owns the full-width preparing presentation.
        composer.set_pending_attachment_label("2 files", count=2, total=5)
        await pilot.pause()

        assert not _visible(indicator)
        assert actions.region.width == 18
        assert "2 files" in str(indicator.renderable)

        expanded = composer.query_one("#console-composer-expanded")
        assert list(composer.query("#console-composer-collapsed")) == []
        composer.set_collapsed(True)
        composer.set_pending_attachment_label("2 files", count=2, total=5)
        assert expanded.display is True
        assert composer.collapsed is False

        composer.set_voice_status(STATE_LISTENING, elapsed_seconds=0)
        await pilot.pause()

        assert "2 files" in _painted(indicator)
        assert _visible(indicator)
        assert actions.region.width == 18

        composer.set_pending_attachment_label(None)
        await pilot.pause()
        assert not _visible(indicator)
        assert actions.region.width == 18


@pytest.mark.asyncio
async def test_production_css_busy_status_stays_meaningful_at_narrow_width():
    app = ProductionCssComposerApp()
    async with app.run_test(size=(48, 12)) as pilot:
        composer = app.query_one(ConsoleComposerBar)

        composer.sync_dictation_state("starting")
        composer.set_voice_preparing_message(
            "Local transcription busy — dictation will run next."
        )
        await pilot.pause()

        chip = composer.query_one("#console-voice-status", Static)
        painted = _painted(chip)
        assert painted == "Queued"
        assert (
            str(chip.tooltip) == "Local transcription busy — dictation will run next."
        )
        assert composer.query_one("#console-dictation").region.right <= app.size.width
        assert _visible(chip)
        assert chip.region.x + chip.region.width <= composer.region.right


@pytest.mark.asyncio
async def test_production_css_ordinary_voice_states_restore_normal_padding():
    app = ProductionCssComposerApp()
    async with app.run_test(size=(160, 12)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        chip = composer.query_one("#console-voice-status", Static)

        composer.set_voice_status(
            STATE_PREPARING,
            message="Local transcription busy — dictation will run next.",
        )
        composer.set_voice_status(STATE_PREPARING, message="Loading model…")
        await pilot.pause()
        assert "Loading model…" in _painted(chip)
        assert chip.styles.padding.left == 1
        assert chip.styles.padding.right == 1
        assert chip.styles.margin.left == 0
        assert chip.styles.margin.right == 0

        composer.set_voice_status(STATE_ERROR, message="No microphone access.")
        await pilot.pause()
        assert "No microphone access." in _painted(chip)
        assert chip.styles.padding.left == 1
        assert chip.styles.padding.right == 1
        assert chip.styles.margin.left == 0
        assert chip.styles.margin.right == 0

        composer.set_voice_status(
            STATE_LISTENING,
            partial="ordinary listening partial",
            elapsed_seconds=7,
        )
        await pilot.pause()
        assert "0:07" in _painted(chip)
        assert "ordinary listening partial" in _painted(chip)
        assert chip.styles.padding.left == 1
        assert chip.styles.padding.right == 1
        assert chip.styles.margin.left == 0
        assert chip.styles.margin.right == 0


@pytest.mark.asyncio
async def test_the_mic_tooltips_claim_nothing_the_backend_no_longer_does():
    """The button's own copy outlived the backend it described.

    It promised "Record one English utterance with local Parakeet v2." and
    "Transcribing locally with Parakeet v2 INT8…". Dictation is now streaming
    (many accumulated segments, not one utterance), runs in whatever
    `transcription.default_language` says, and picks its provider through
    `console_voice_input.resolve()` -- faster-whisper on the machine this was
    verified on. Every one of those three claims was false.
    """
    from textual.widgets import Button

    app = ComposerApp()
    async with app.run_test(size=VOICE_COPY_SIZE) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        mic = composer.query_one("#console-dictation", Button)

        # A static string cannot know any of these, so it must not name them.
        forbidden = ("parakeet", "whisper", "english", "onnx", "int8", "utterance")
        for state in ("idle", "starting", "recording", "transcribing"):
            composer.sync_dictation_state(state)
            await pilot.pause()
            tooltip = str(mic.tooltip)
            lowered = tooltip.lower()
            assert tooltip, f"{state} has no tooltip"
            assert len(tooltip) <= 90, (
                f"{state} tooltip is too long to hover: {tooltip}"
            )
            for word in forbidden:
                assert word not in lowered, f"{state} tooltip still claims {word!r}"

        # The one word the shipped contract test pins (test_console_dictation.py).
        composer.sync_dictation_state("recording")
        await pilot.pause()
        assert "Stop" in str(mic.tooltip)

        composer.sync_dictation_state("idle")
        await pilot.pause()
        assert str(mic.tooltip) == ConsoleComposerBar.DICTATION_IDLE_TOOLTIP


@pytest.mark.asyncio
async def test_there_is_exactly_one_microphone_button():
    """The composer ships one #console-dictation button plus its split trigger."""
    from textual.widgets import Button

    app = ComposerApp()
    async with app.run_test(size=VOICE_COPY_SIZE):
        composer = app.query_one(ConsoleComposerBar)
        mic_like = [
            button
            for button in composer.query(Button)
            if (
                "mic" in str(button.label).lower()
                or "dictat" in (button.id or "")
            )
            and not button.has_class("console-split-trigger")
        ]
        assert len(mic_like) == 1
        assert mic_like[0].id == "console-dictation"
        assert composer.query_one("#console-dictation-menu-trigger").has_class(
            "console-split-trigger"
        )
        assert not composer.query("#console-voice-toggle")


@pytest.mark.asyncio
async def test_chip_mirrors_the_shipping_dictation_states():
    """The chip must track the button's real four-state lifecycle.

    ``ConsoleComposerBar.sync_dictation_state`` is the existing driver behind
    ``#console-dictation`` (see ``Tests/UI/test_console_dictation.py``); this
    asserts the voice-status chip mirrors it end to end.
    """
    app = ComposerApp()
    async with app.run_test(size=(120, 24)) as pilot:
        composer = app.query_one(ConsoleComposerBar)
        chip = composer.query_one("#console-voice-status", Static)

        composer.sync_dictation_state("starting")
        await pilot.pause()
        assert _visible(chip)
        assert "Preparing" in _painted(chip)

        composer.sync_dictation_state("recording")
        await pilot.pause()
        assert "◉" in _painted(chip)

        composer.sync_dictation_state("transcribing")
        await pilot.pause()
        assert "Transcribing" in _painted(chip)

        composer.sync_dictation_state("idle")
        await pilot.pause()
        assert chip.has_class("w-0") and chip.region.width == 0
        assert chip.display is False
        assert _painted(chip) == ""
