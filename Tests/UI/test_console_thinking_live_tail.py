"""A live thinking body paints a bounded tail (TASK-47854).

Measured (2026-12-21, 235x52, production stylesheet): wrapping a live block's
whole text on every 0.2 s Console refresh cost 60 ms at 2.6k characters and
258 ms at 182k, so a long block left the app behind its own refreshes and a
click on the rail took up to 2 s. The live body now paints its last
LIVE_THINKING_TAIL_CHARS characters; the ended block paints in full.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from Tests.private_profile import private_profile_test
from Tests.UI.test_console_thinking_disclosures import (
    ThinkingTranscriptHarness,
    _assistant,
    _disclosure,
    _displayable,
)
from tldw_chatbook.Chat.console_turn_grouping import LIVE_THINKING_TAIL_CHARS
from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

LONG = "".join(f"Row {n}: ghost at ({n % 28}, {n % 31}). " for n in range(6000))


async def _open(transcript, pilot, message) -> None:
    transcript.toggle_tool_output(_disclosure(transcript, message).activity_message_id)
    await pilot.pause()
    await transcript.refresh_messages()


def _body(transcript, message) -> str:
    disclosure = _disclosure(transcript, message)
    return str(disclosure.detail_stack.children[0].content)


@pytest.mark.asyncio
@private_profile_test
async def test_a_long_live_block_paints_only_its_end_and_copies_all_of_it(request):
    assert len(LONG) > 20 * LIVE_THINKING_TAIL_CHARS
    app = ThinkingTranscriptHarness()
    live = _assistant(blocks=(_displayable(LONG),))

    async with app.run_test(size=(235, 52)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        transcript.set_messages([live], session_id="s")
        await transcript.refresh_messages()
        await _open(transcript, pilot, live)  # a long block starts folded

        painted = _body(transcript, live)
        hidden = len(LONG) - LIVE_THINKING_TAIL_CHARS
        assert painted.startswith(
            f"… {hidden:,} earlier characters, shown in full when thinking ends\n"
        )
        assert painted.endswith(LONG[-LIVE_THINKING_TAIL_CHARS:])
        assert len(painted) < LIVE_THINKING_TAIL_CHARS + 80
        activity_id = _disclosure(transcript, live).activity_message_id
        assert transcript.thinking_detail_text(activity_id) == LONG

        grown = LONG + "Row 6000: done. "
        streaming = replace(live, thinking=ThinkingEnvelope((_displayable(grown),)))
        transcript.set_messages([streaming], session_id="s")
        await transcript.refresh_messages()
        assert _body(transcript, streaming).endswith("Row 6000: done. ")
        assert len(_body(transcript, streaming)) < LIVE_THINKING_TAIL_CHARS + 80


@pytest.mark.asyncio
@private_profile_test
async def test_the_ended_block_paints_in_full_when_opened(request):
    app = ThinkingTranscriptHarness()
    live = _assistant(blocks=(_displayable(LONG),))

    async with app.run_test(size=(235, 52)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        transcript.set_messages([live], session_id="s")
        await transcript.refresh_messages()
        await _open(transcript, pilot, live)

        ended = replace(live, content="The plan.", status="complete")
        transcript.set_messages([ended], session_id="s")
        await transcript.refresh_messages()

        assert _body(transcript, ended) == LONG


def test_a_short_or_ended_block_is_painted_as_it_is():
    from tldw_chatbook.Chat.console_turn_grouping import live_thinking_view

    assert live_thinking_view("short", "live") == "short"
    assert live_thinking_view(LONG, "complete") == LONG


# TASK-47854 review rounds 1-2: the tail must not start inside a character. Round 2:
# unicodedata.combining is 0 for most of these, so the cut now steps to the
# next grapheme boundary (regex \X).
FLAGS = "\U0001F1EF\U0001F1F5\U0001F1FA\U0001F1F8"  # JP US: four regional indicators


@pytest.mark.parametrize(
    ("joiner", "starts"),
    [
        ("e\u0301", ""),  # e + combining acute
        ("\U0001F468\u200d\U0001F469", ""),  # man ZWJ woman
        ("\u2764\ufe0f", ""),  # heart + variation selector 16
        ("\U0001F44D\U0001F3FD", ""),  # thumbs up + skin tone (Sk, not a mark)
        ("#\u20e3", ""),  # keycap: combining enclosing keycap (Me)
        ("\u0915\u093f", ""),  # Devanagari ki: vowel sign i (Mc)
        ("\u0e01\u0e31", ""),  # Thai: mai han-akat (Mn, combining class 0)
        ("\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F", ""),
        # The cut lands on a flag's second half: the tail starts at the next
        # flag, and every flag after it still pairs.
        (FLAGS, FLAGS[2:]),
    ],
    ids=["acute", "zwj", "vs16", "skin-tone", "keycap", "devanagari", "thai",
         "tag-flag", "flags"],
)
def test_the_tail_never_starts_inside_a_character(joiner, starts):
    from tldw_chatbook.Chat.console_turn_grouping import (
        live_thinking_label,
        live_thinking_view,
    )

    # The cut lands one code point into the joined character.
    text = "x" * 50 + joiner + "y" * (LIVE_THINKING_TAIL_CHARS - len(joiner) + 1)
    view = live_thinking_view(text, "live")
    tail = view.split("\n", 1)[1]

    assert tail.startswith(starts + "y") and text.endswith(tail)
    # The title's 72-character preview is cut the same way.
    label_text = "z" * 30 + joiner + "w" * (72 - len(joiner) + 1)
    preview = live_thinking_label(label_text).split("…", 1)[1]
    assert preview.startswith(starts + "w") and label_text.endswith(preview)
