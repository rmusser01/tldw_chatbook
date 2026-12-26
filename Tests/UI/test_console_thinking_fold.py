"""Long live thinking folds to a title with its live size (TASK-47855).

Live (2026-12-19): a reasoning model's minutes of maze arithmetic filled the
transcript, and the only status was "Streaming reply…".
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.private_profile import private_profile_test
from Tests.UI.test_console_thinking_disclosures import (
    ThinkingTranscriptHarness,
    _assistant,
    _disclosure,
    _displayable,
)
from tldw_chatbook.Chat.console_turn_grouping import LIVE_THINKING_FOLD_CHARS
from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

SHORT = "Look at the maze first."
LONG = SHORT + " ghost at (3, 4); pellet count 991." * 60


async def _show(transcript, pilot, message) -> None:
    transcript.set_messages([message], session_id="s")
    await transcript.refresh_messages()
    await pilot.pause()


def _grown(message, text):
    return replace(message, thinking=ThinkingEnvelope((_displayable(text),)))


@pytest.mark.asyncio
@private_profile_test
async def test_live_thinking_opens_then_folds_once_long_with_its_size(request):
    assert len(SHORT) < LIVE_THINKING_FOLD_CHARS < len(LONG)
    app = ThinkingTranscriptHarness()
    live = _assistant(blocks=(_displayable(SHORT),))

    async with app.run_test(size=(235, 52)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _show(transcript, pilot, live)
        disclosure = _disclosure(transcript, live)
        assert disclosure.expanded
        assert disclosure.label == f"Thinking · {len(SHORT):,} chars · …{SHORT}"

        longer = _grown(live, LONG)
        await _show(transcript, pilot, longer)
        disclosure = _disclosure(transcript, longer)
        assert not disclosure.expanded
        assert disclosure.label.startswith(f"Thinking · {len(LONG):,} chars · …")
        assert disclosure.label.endswith("pellet count 991.")

        # The toggle still opens it, and a user's choice is kept.
        transcript.toggle_tool_output(disclosure.activity_message_id)
        await pilot.pause()
        await _show(transcript, pilot, _grown(live, LONG + " more"))
        assert _disclosure(transcript, longer).expanded

        ended = replace(longer, content="The plan.", status="complete")
        await _show(transcript, pilot, ended)
        assert _disclosure(transcript, ended).label == "Thinking"


@pytest.mark.asyncio
@private_profile_test
async def test_a_block_that_arrives_long_starts_folded(request):
    app = ThinkingTranscriptHarness()
    live = _assistant(blocks=(_displayable(LONG),))

    async with app.run_test(size=(235, 52)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        await _show(transcript, pilot, live)
        assert not _disclosure(transcript, live).expanded


def test_the_run_status_says_thinking_before_the_reply_streams():
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.UI.Console_Modules.agent import console_send_activity_copy

    store = ConsoleChatStore()
    session = store.ensure_session()
    current = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="", persist=False
    )
    node = store._nodes_by_session[session.id][current.id]
    node.status = "streaming"
    state = SimpleNamespace(status="streaming", visible_copy="")

    def copy() -> str:
        phase = store.live_reply_phase(session.id)
        return console_send_activity_copy(
            state, reply_started=bool(phase), reply_phase=phase
        )

    assert store.live_reply_phase(session.id) == ""
    assert copy() == "Waiting for reply…"

    node.thinking = ThinkingEnvelope((_displayable(SHORT),))
    assert store.live_reply_phase(session.id) == "thinking"
    assert store.has_live_reply_output(session.id)
    assert copy() == "Thinking…"

    store._stream_chunks_by_message[current.id] = ["Here is"]
    assert store.live_reply_phase(session.id) == "writing"
    assert copy() == "Streaming reply…"
