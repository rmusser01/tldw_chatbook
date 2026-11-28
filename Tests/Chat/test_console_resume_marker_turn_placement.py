"""TASK-34100.3.1 AC#4: a NULL-anchored run's error row stays on its own turn.

After a relaunch, a blocked attempt's "Error · failed" row was drawn on turn
1's reply in one live run and on turn 2's in another
(``setup-wizard-ux-qa/evidence/g3-verify-k3/24``, ``g3-r2-k3/25``). The blocked
attempt is an agent run whose reply never got its persisted id recorded
(``assistant_message_id`` NULL): the turn paused on the trace card instead of
reaching a terminal finalizer, and Send without capture then answered the same
reply row under a new run.

``inject_resume_agent_markers`` paired every NULL-anchored block with the
oldest assistant reply that no id-anchored block had claimed. Two things made
that the wrong reply:

- A run with nothing to show (a plain answer) yields an empty block, and empty
  blocks were dropped before claiming, so their replies stayed "unclaimed".
- The pairing ignored when the run happened: the NULL run sits between the
  runs that answered turn 2 and turn 3, yet it was matched from the top of the
  chat.

These tests drive the placement function with the exact block shapes
``ConsoleAgentBridge.resume_marker_messages`` returns (oldest run first).
"""

from __future__ import annotations

from tldw_chatbook.Chat.console_agent_bridge import inject_resume_agent_markers
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)

ERROR_ROW = "⚠ trace capture could not be saved, so this request was not sent"
THINKING_ROW = "▸ Thinking"


def _user(text: str) -> ConsoleChatMessage:
    return ConsoleChatMessage(role=ConsoleMessageRole.USER, content=text)


def _reply(text: str, persisted_id: str, status: str = "complete") -> ConsoleChatMessage:
    return ConsoleChatMessage(
        role=ConsoleMessageRole.ASSISTANT,
        content=text,
        status=status,
        persisted_message_id=persisted_id,
    )


def _marker(text: str) -> ConsoleChatMessage:
    return ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL, content=text, status="complete"
    )


def _three_turns() -> list[ConsoleChatMessage]:
    return [
        _user("turn 1"),
        _reply("reply 1", "a1"),
        _user("turn 2"),
        _reply("reply 2", "a2"),
        _user("turn 3"),
        _reply("reply 3", "a3"),
    ]


def _owner_of(result: list[ConsoleChatMessage], marker_text: str) -> str | None:
    """The content of the assistant reply a marker row is drawn under."""
    owner = None
    for message in result:
        if message.role is ConsoleMessageRole.ASSISTANT:
            owner = message.content
        elif message.role is ConsoleMessageRole.TOOL and message.content == marker_text:
            return owner
    raise AssertionError(f"{marker_text!r} was not placed: {result!r}")


def test_blocked_attempt_answered_by_send_without_capture_stays_on_its_turn() -> None:
    """The live shape: turns 1-3 answered by plain runs (empty blocks), the
    blocked attempt (NULL, one error row) between turn 2's and turn 3's runs,
    and turn 3's reply row reused by the Send-without-capture run. Dev drew
    the error row under turn 1."""
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_error_row_skips_an_earlier_reply_whose_own_run_shows_rows() -> None:
    """The second live variant: turn 1's run showed a row of its own, so
    turn 1 counted as claimed and dev drew the error row under turn 2."""
    blocks = [
        ("a1", [_marker(THINKING_ROW)]),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, THINKING_ROW) == "reply 1"
    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_error_row_lands_before_the_rows_of_the_run_that_answered_the_turn() -> None:
    """Both runs of turn 3 draw under its reply, in the order they ran."""
    answered = "⚙ calculator → 4"
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", [_marker(answered)]),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    contents = [message.content for message in result]
    assert contents[contents.index("reply 3") :] == ["reply 3", ERROR_ROW, answered]


def test_unanswered_blocked_turn_keeps_its_row_when_a_later_turn_followed() -> None:
    """The user moved on instead of answering the blocked turn: turn 3's
    reply row is the failed placeholder and turn 4 has its own run. The
    error row belongs to turn 3, not to turn 1 and not to the newest reply."""
    messages = [
        *_three_turns()[:4],
        _user("turn 3"),
        _reply("", "a3", status="failed"),
        _user("turn 4"),
        _reply("reply 4", "a4"),
    ]
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a4", []),
    ]

    result = inject_resume_agent_markers(messages, blocks)

    assert _owner_of(result, ERROR_ROW) == ""
    contents = [message.content for message in result]
    assert contents.index(ERROR_ROW) == contents.index("turn 4") - 1


def test_newest_blocked_attempt_with_no_later_run_sits_after_the_latest_anchor() -> None:
    """A crash or relaunch right after the blocked attempt: no run answered
    it yet, so nothing bounds it from above. It still never jumps back over
    turns that have their own runs."""
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_legacy_runs_without_any_anchor_keep_ordinal_placement() -> None:
    """Pre-Phase-C data (every run NULL) keeps the documented fallback:
    the Nth run's rows under the Nth reply, the extra run appended."""
    blocks = [
        (None, [_marker("⚙ first")]),
        (None, [_marker("⚙ second")]),
        (None, [_marker("⚙ third")]),
        (None, [_marker("⚙ orphan")]),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, "⚙ first") == "reply 1"
    assert _owner_of(result, "⚙ second") == "reply 2"
    assert _owner_of(result, "⚙ third") == "reply 3"
    assert result[-1].content == "⚙ orphan"


def test_legacy_plain_runs_still_hold_their_reply_for_the_ordinal_fallback() -> None:
    """A legacy plain run (no rows) still answered its turn: the next legacy
    run's rows go under the NEXT reply, not the plain one's."""
    blocks = [
        (None, []),
        (None, [_marker("⚙ second")]),
    ]

    result = inject_resume_agent_markers(_three_turns()[:4], blocks)

    assert _owner_of(result, "⚙ second") == "reply 2"


def test_off_path_anchor_neither_claims_nor_bounds_a_null_run() -> None:
    """A run whose reply lives on another branch is still hidden, and it does
    not pull a NULL run's row onto the wrong reply."""
    blocks = [
        ("a1", []),
        ("off-branch", [_marker("⚙ hidden")]),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert "⚙ hidden" not in [message.content for message in result]
    assert _owner_of(result, ERROR_ROW) == "reply 2"
