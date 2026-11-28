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


def test_a_null_run_listed_right_after_an_off_path_run_is_hidden() -> None:
    """An off-path run is hidden, and so is a NULL run listed right after it.

    Its reply went off the active path after it ran, so the NULL run that
    came next most likely sat on that abandoned branch too (review r1 F4).
    Hiding is the documented choice when a run's turn is not on the path:
    drawing it on reply 2 would put a later turn's error on an earlier reply.
    """
    blocks = [
        ("a1", []),
        ("off-branch", [_marker("⚙ hidden")]),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    contents = [message.content for message in result]
    assert "⚙ hidden" not in contents
    assert ERROR_ROW not in contents


def test_regenerating_an_earlier_turn_hides_the_blocked_attempt() -> None:
    """Turn 3 blocked (NULL), Send without capture answered it (a3), then the
    user regenerated turn 2: the path is now u1 r1 u2 r2'. Turn 3's error row
    belongs to the abandoned branch; it was drawn under the regenerated
    turn-2 reply (review r1 F4)."""
    messages = [
        _user("turn 1"),
        _reply("reply 1", "a1"),
        _user("turn 2"),
        _reply("reply 2 regenerated", "a2r"),
    ]
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
        ("a2r", []),
    ]

    result = inject_resume_agent_markers(messages, blocks)

    assert ERROR_ROW not in [message.content for message in result]


def test_rewinding_past_the_blocked_turn_hides_its_attempt() -> None:
    """/rewind to turn 2, then a new turn 3': the old turn 3's blocked attempt
    and its answer (a3-old) are off the path. The row was drawn under r3'."""
    messages = [
        *_three_turns()[:4],
        _user("turn 3 again"),
        _reply("reply 3 new", "a3n"),
    ]
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3-old", []),
        ("a3n", []),
    ]

    result = inject_resume_agent_markers(messages, blocks)

    assert ERROR_ROW not in [message.content for message in result]


def test_cancelled_blocked_turn_then_an_earlier_regenerate_hides_the_attempt() -> None:
    """Turn 3 blocked and cancelled (no run answered it), then turn 2
    regenerated: the run listed after the NULL run is on the path, but the
    one before it is not, so the NULL run's turn is not either."""
    messages = [
        _user("turn 1"),
        _reply("reply 1", "a1"),
        _user("turn 2"),
        _reply("reply 2 regenerated", "a2r"),
    ]
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a2r", []),
    ]

    result = inject_resume_agent_markers(messages, blocks)

    assert ERROR_ROW not in [message.content for message in result]


def test_legacy_null_runs_keep_their_replies_when_a_later_anchor_is_off_path() -> None:
    """Pre-Phase-C runs (NULL, before any anchored run) keep the ordinal
    fallback even when the first anchored run after them is off the path."""
    blocks = [
        (None, [_marker("⚙ first")]),
        (None, [_marker("⚙ second")]),
        ("off-branch", []),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, "⚙ first") == "reply 1"
    assert _owner_of(result, "⚙ second") == "reply 2"


def test_an_earlier_unclaimed_reply_is_never_taken() -> None:
    """Turn 1 was answered without an agent run, so its reply is unclaimed.
    The NULL run sits between turn 2's and turn 3's runs: it may only take a
    reply after turn 2's (review r1, the window's lower bound)."""
    blocks = [
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_three_turns(), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"
    contents = [message.content for message in result]
    assert contents[contents.index("reply 1") + 1] == "turn 2"


def _four_turns_with_failed_third() -> list[ConsoleChatMessage]:
    return [
        *_three_turns()[:4],
        _user("turn 3"),
        _reply("", "a3", status="failed"),
        _user("turn 4"),
        _reply("reply 4", "a4"),
    ]


def test_a_local_command_neither_claims_nor_bounds_a_null_run() -> None:
    """A raw CLI command run while turn 3 was blocked is anchored to turn 3's
    reply row, the transcript's leaf then. It did not produce that reply, so
    it must not claim it or bound the NULL run: the error row was drawn on
    turn 4's reply (review r1 F5)."""
    local = [("a3", [_marker("$ ls")])]
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a4", []),
    ]

    result = inject_resume_agent_markers(
        _four_turns_with_failed_third(), blocks, local_command_blocks=local
    )

    assert _owner_of(result, ERROR_ROW) == ""
    contents = [message.content for message in result]
    assert contents[contents.index("turn 4") - 2 : contents.index("turn 4")] == [
        ERROR_ROW,
        "$ ls",
    ]


def test_a_local_command_on_a_user_message_does_not_split_its_turn() -> None:
    """A local command anchored to turn 3's USER message is drawn after it,
    but the NULL run's error row stays under turn 3's reply, not between the
    user message and its reply."""
    messages = [
        *_three_turns()[:4],
        ConsoleChatMessage(
            role=ConsoleMessageRole.USER, content="turn 3", persisted_message_id="u3"
        ),
        _reply("", "a3", status="failed"),
    ]
    local = [("u3", [_marker("$ ls")])]
    blocks = [("a1", []), ("a2", []), (None, [_marker(ERROR_ROW)])]

    result = inject_resume_agent_markers(messages, blocks, local_command_blocks=local)

    contents = [message.content for message in result]
    assert contents[contents.index("turn 3") :] == ["turn 3", "$ ls", "", ERROR_ROW]


def test_resume_passes_local_commands_apart_from_primary_runs(tmp_path) -> None:
    """Through the real bridge and AgentRunsDB, and the Console's own resume
    seam: the local command is anchored to turn 3's reply row, and the
    blocked attempt's error row still lands on turn 3."""
    from types import SimpleNamespace

    from Tests.UI.test_console_resume_active_path import _append_local_command_run
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    db = AgentRunsDB(tmp_path / "agent-runs.db")
    conversation = "local-and-blocked"
    for anchor in ("a1", "a2"):
        run_id = db.create_run(
            conversation_id=conversation, agent_kind="primary", assistant_message_id=anchor
        )
        db.set_status(run_id, "done")
    blocked = db.create_run(conversation_id=conversation, agent_kind="primary")
    db.append_steps(
        blocked,
        [
            {
                "index": 0,
                "kind": "error",
                "summary": "trace capture could not be saved, so this request was not sent",
            }
        ],
    )
    db.set_status(blocked, "error")
    _append_local_command_run(db, conversation_id=conversation, anchor="a3")
    run_id = db.create_run(
        conversation_id=conversation, agent_kind="primary", assistant_message_id="a4"
    )
    db.set_status(run_id, "done")
    bridge = ConsoleAgentBridge(agent_runs_db=db, store=None, provider_gateway=None)
    error_text = next(
        marker.content
        for _anchor, block in bridge.resume_marker_messages(conversation)
        for marker in block
        if "trace capture could not be saved" in marker.content
    )

    result = ConsoleAgentController._inject_resume_agent_markers(
        SimpleNamespace(_ensure_console_agent_bridge=lambda: bridge),
        _four_turns_with_failed_third(),
        conversation,
    )

    assert _owner_of(result, error_text) == ""
