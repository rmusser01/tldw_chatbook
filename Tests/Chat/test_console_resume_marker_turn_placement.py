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

import pytest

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


def _on_path(*rows: tuple[str, str], failed: str = "") -> list[ConsoleChatMessage]:
    """An active path of persisted rows, each the child of the row before.

    An id starting with ``u`` is a user message, any other a reply; ``failed``
    names a reply left as a failed placeholder.
    """
    messages: list[ConsoleChatMessage] = []
    parent = None
    for persisted_id, content in rows:
        is_user = persisted_id.startswith("u")
        messages.append(
            ConsoleChatMessage(
                role=ConsoleMessageRole.USER if is_user else ConsoleMessageRole.ASSISTANT,
                content=content,
                status="failed" if persisted_id == failed else "complete",
                persisted_message_id=persisted_id,
                parent_message_id=parent,
            )
        )
        parent = persisted_id
    return messages


def _tree(
    path: list[ConsoleChatMessage], off_path: dict[str, str]
) -> dict[str, str | None]:
    """The whole tree's persisted parents: the path's plus off-path rows'."""
    parents = {message.persisted_message_id: message.parent_message_id for message in path}
    parents.update(off_path)
    return parents


THREE_TURN_PATH = (
    ("u1", "turn 1"),
    ("a1", "reply 1"),
    ("u2", "turn 2"),
    ("a2", "reply 2"),
    ("u3", "turn 3"),
    ("a3", "reply 3"),
)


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
    run's rows go under the NEXT reply, not the plain one's.

    A deliberate change to the ordinal fallback (code review item 3): it
    used to count only runs with rows, which drew a tool row after a plain
    legacy turn one reply too early. The cost is the rare legacy run killed
    before it saved a reply or any row: later legacy rows now move one reply
    down, as they always did after a killed run that had rows."""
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
    turn-2 reply (review r1 F4). With the tree known, a2's branch replaced
    reply 2 itself, so no turn is left in the window before r2'."""
    messages = _on_path(
        ("u1", "turn 1"), ("a1", "reply 1"), ("u2", "turn 2"), ("a2r", "reply 2 regenerated")
    )
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
        ("a2r", []),
    ]

    for parents in (None, _tree(messages, {"a2": "u2", "u3": "a2", "a3": "u3"})):
        result = inject_resume_agent_markers(messages, blocks, persisted_parents=parents)

        assert ERROR_ROW not in [message.content for message in result]


def test_rewinding_past_the_blocked_turn_hides_its_attempt() -> None:
    """/rewind to turn 2, then a new turn 3': the old turn 3's blocked attempt
    and its answer (a3-old) are off the path. The row was drawn under r3'."""
    messages = _on_path(*THREE_TURN_PATH[:4], ("u3n", "turn 3 again"), ("a3n", "reply 3 new"))
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3-old", []),
        ("a3n", []),
    ]

    for parents in (None, _tree(messages, {"u3": "a2", "a3-old": "u3"})):
        result = inject_resume_agent_markers(messages, blocks, persisted_parents=parents)

        assert ERROR_ROW not in [message.content for message in result]


def test_cancelled_blocked_turn_then_an_earlier_regenerate_hides_the_attempt() -> None:
    """Turn 3 blocked and cancelled (no run answered it), then turn 2
    regenerated: the run listed after the NULL run is on the path, but the
    one before it is not, so the NULL run's turn is not either."""
    messages = _on_path(
        ("u1", "turn 1"), ("a1", "reply 1"), ("u2", "turn 2"), ("a2r", "reply 2 regenerated")
    )
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a2r", []),
    ]

    for parents in (None, _tree(messages, {"a2": "u2", "u3": "a2"})):
        result = inject_resume_agent_markers(messages, blocks, persisted_parents=parents)

        assert ERROR_ROW not in [message.content for message in result]


def test_a_regenerate_swiped_back_from_keeps_the_next_blocked_turn() -> None:
    """Review r2 F2: regenerate reply 2, select variant 1 again with ``<``,
    then turn 3 blocks and Send without capture answers it. The regenerated
    run (a2r) is off the path, but its branch replaced reply 2, which is
    behind the blocked turn: turn 3 is still on the path, so its error row
    stays under reply 3 (r1 hid it)."""
    messages = _on_path(*THREE_TURN_PATH)
    parents = _tree(messages, {"a2r": "u2"})
    blocks = [
        ("a1", []),
        ("a2", []),
        ("a2r", [_marker("⚙ regenerated")]),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    for listed in (blocks, blocks[:-1]):  # answered, and still unanswered
        result = inject_resume_agent_markers(messages, listed, persisted_parents=parents)

        assert _owner_of(result, ERROR_ROW) == "reply 3"
        assert "⚙ regenerated" not in [message.content for message in result]


def test_without_the_tree_a_swiped_back_regenerate_still_hides_the_attempt() -> None:
    """Control: with no parent for the off-path run its branch point is
    unknown, and hiding stays the choice over guessing a turn."""
    blocks = [
        ("a1", []),
        ("a2", []),
        ("a2r", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_on_path(*THREE_TURN_PATH), blocks)

    assert ERROR_ROW not in [message.content for message in result]


def test_a_blocked_turn_sent_after_a_rewind_stays_on_the_new_turn() -> None:
    """/rewind to turn 2, then the new turn 3 blocks and Send without
    capture answers it. The old turn 3's run (a3-old) is listed before the
    blocked attempt; its branch replaced the new turn 3's user message, so
    the attempt belongs to the new turn's reply."""
    messages = _on_path(*THREE_TURN_PATH[:4], ("u3n", "turn 3 again"), ("a3n", "reply 3 new"))
    blocks = [
        ("a1", []),
        ("a2", []),
        ("a3-old", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3n", []),
    ]

    result = inject_resume_agent_markers(
        messages, blocks, persisted_parents=_tree(messages, {"u3": "a2", "a3-old": "u3"})
    )

    assert _owner_of(result, ERROR_ROW) == "reply 3 new"


def test_editing_a_later_turn_keeps_an_earlier_blocked_turn() -> None:
    """Turn 3 blocked and was cancelled (failed placeholder), turn 4 was
    sent and answered, then turn 4 was edited and answered again. The old
    turn 4's run is off the path, but its branch left after turn 3's reply,
    so turn 3's error row stays under turn 3's reply."""
    messages = _on_path(
        *THREE_TURN_PATH[:4],
        ("u3", "turn 3"),
        ("a3", ""),
        ("u4n", "turn 4 edited"),
        ("a4n", "reply 4 new"),
        failed="a3",
    )
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a4-old", []),
        ("a4n", []),
    ]

    result = inject_resume_agent_markers(
        messages, blocks, persisted_parents=_tree(messages, {"u4": "a3", "a4-old": "u4"})
    )

    assert _owner_of(result, ERROR_ROW) == ""
    contents = [message.content for message in result]
    assert contents.index(ERROR_ROW) == contents.index("turn 4 edited") - 1


def test_a_blocked_turn_rewound_away_is_not_drawn_on_the_reply_before_it() -> None:
    """/rewind to reply 2 after turn 3 blocked, with no later run: the
    transcript ends at reply 2, so turn 3 is not on the path. The leftover
    was appended at the end, under reply 2."""
    blocks = [("a1", []), ("a2", []), (None, [_marker(ERROR_ROW)])]

    result = inject_resume_agent_markers(_three_turns()[:4], blocks)

    assert ERROR_ROW not in [message.content for message in result]


def test_a_blocked_turn_with_no_reply_row_yet_is_drawn_after_its_message() -> None:
    """The window's start is reply 2 and the transcript goes on to turn 3's
    user message, which has no reply row: the leftover is still appended."""
    blocks = [("a1", []), ("a2", []), (None, [_marker(ERROR_ROW)])]

    result = inject_resume_agent_markers([*_three_turns()[:5]], blocks)

    assert [message.content for message in result][-2:] == ["turn 3", ERROR_ROW]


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


_SWIPE_BACK_ROWS = (
    ("u1", None, "user", "turn 1"),
    ("a1", "u1", "assistant", "reply 1"),
    ("u2", "a1", "user", "turn 2"),
    ("a2", "u2", "assistant", "reply 2"),
    ("a2r", "u2", "assistant", "reply 2 regenerated"),
    ("u3", "a2", "user", "turn 3"),
    ("a3", "u3", "assistant", "reply 3"),
)


@pytest.mark.parametrize(
    ("active_leaf", "runs", "expected_owner"),
    [
        # Regenerate reply 2, select variant 1 again, turn 3 blocks, Send
        # without capture answers it: the row stays on turn 3 (review r2 F2).
        ("a3", ("a1", "a2", "a2r", None, "a3"), "reply 3"),
        # Turn 3 blocks and is answered, then reply 2 is regenerated and
        # kept: turn 3 left the path, so its row is hidden (review r1 F4).
        ("a2r", ("a1", "a2", None, "a3", "a2r"), None),
    ],
    ids=["swiped-back-regenerate", "kept-regenerate"],
)
def test_resume_reads_the_branch_point_from_the_restored_tree(
    tmp_path, monkeypatch, active_leaf, runs, expected_owner
) -> None:
    """Through the real resume plumbing (ChaChaNotes tree, the store's
    restore, AgentRunsDB, the bridge and the Console's resume seam): the
    seam hands placement the whole tree's parents, so the regenerated run's
    branch point is known. It reads them without copying a single node
    (code review item 4: it snapshotted the whole tree whenever an anchor
    was off the path, as here)."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_conversation_hydration import (
        console_messages_from_conversation_tree,
    )
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    db = CharactersRAGDB(":memory:", "test_client")
    try:
        conversation_id = ChatConversationService(db).create_conversation(
            id="swipe-back", title="Swipe back", scope_type="global", state="in-progress"
        )
        for second, (message_id, parent, role, content) in enumerate(_SWIPE_BACK_ROWS):
            row = {
                "id": message_id,
                "conversation_id": conversation_id,
                "sender": role,
                "role": role,
                "content": content,
                "timestamp": f"2026-01-01T00:00:{second:02d}.000000+00:00",
            }
            if parent is not None:
                row["parent_message_id"] = parent
            db.add_message(row)
        db.set_conversation_active_leaf(conversation_id, active_leaf)
        # The production resume plumbing, as `_resume_into_store` in
        # Tests/UI/test_console_resume_active_path.py, with the screen-free
        # flatten the launch wake uses.
        tree = ChatConversationService(db).get_conversation_tree(
            conversation_id, depth_cap=10_000, root_limit=10_000
        )
        leaf_id, before_id = db.get_conversation_active_cursor(conversation_id)
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        session = store.restore_persisted_session(
            title="Swipe back",
            workspace_id=None,
            persisted_conversation_id=conversation_id,
            all_nodes=console_messages_from_conversation_tree(tree, db=db),
            active_leaf_persisted_id=leaf_id,
            active_leaf_before_persisted_id=before_id,
        )
        agent_runs = AgentRunsDB(tmp_path / "agent-runs.db")
        for anchor in runs:
            run_id = agent_runs.create_run(
                conversation_id=conversation_id,
                agent_kind="primary",
                assistant_message_id=anchor,
            )
            if anchor is None:
                agent_runs.append_steps(
                    run_id,
                    [
                        {
                            "index": 0,
                            "kind": "error",
                            "summary": "trace capture could not be saved, so this request was not sent",
                        }
                    ],
                )
            agent_runs.set_status(run_id, "done" if anchor else "error")
        bridge = ConsoleAgentBridge(agent_runs_db=agent_runs, store=None, provider_gateway=None)
        error_text = next(
            marker.content
            for _anchor, block in bridge.resume_marker_messages(conversation_id)
            for marker in block
            if "trace capture could not be saved" in marker.content
        )

        messages = store.messages_for_session(session.id)
        copies: list[str] = []
        snapshot = ConsoleChatStore._snapshot

        def counted(message):
            copies.append(message.persisted_message_id)
            return snapshot(message)

        monkeypatch.setattr(ConsoleChatStore, "_snapshot", staticmethod(counted))
        result = ConsoleAgentController._inject_resume_agent_markers(
            SimpleNamespace(
                _ensure_console_agent_bridge=lambda: bridge,
                _ensure_console_chat_store=lambda: store,
            ),
            messages,
            conversation_id,
        )

        assert copies == []
        assert store.persisted_parents_for_session(session.id) == {
            message_id: parent for message_id, parent, _role, _content in _SWIPE_BACK_ROWS
        }
        contents = [message.content for message in result]
        if expected_owner is None:
            assert error_text not in contents
        else:
            assert _owner_of(result, error_text) == expected_owner
    finally:
        db.close_connection()


FOUR_TURN_PATH = (
    *THREE_TURN_PATH,
    ("u4", "turn 4"),
    ("a4", "reply 4"),
)
SEND_WITHOUT_CAPTURE_ROW = "⚙ calculator → 4"


def test_an_answering_null_run_stays_with_the_attempt_it_answered() -> None:
    """Review r2 F5: turn 3 blocked (a NULL attempt), Send without capture
    answered it but never recorded its reply id (a ``done`` NULL run, seen
    live with TASK-34100.3.1.1's crash), then turn 4 was answered. The
    answering run's rows were drawn under reply 4."""
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(SEND_WITHOUT_CAPTURE_ROW)]),
        ("a4", []),
    ]

    result = inject_resume_agent_markers(
        _on_path(*FOUR_TURN_PATH), blocks, answering_null_runs={3}
    )

    contents = [message.content for message in result]
    assert contents[contents.index("reply 3") : contents.index("turn 4")] == [
        "reply 3",
        ERROR_ROW,
        SEND_WITHOUT_CAPTURE_ROW,
    ]


def test_a_second_blocked_attempt_is_its_own_turn() -> None:
    """Control for F5: turn 3 blocked and was cancelled (failed placeholder),
    then turn 4 blocked too and Send without capture answered it (a4). The
    second attempt did not answer anything: its row goes on turn 4."""
    second_error = "⚠ trace capture could not be saved (turn 4)"
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(second_error)]),
        ("a4", []),
    ]

    result = inject_resume_agent_markers(_on_path(*FOUR_TURN_PATH, failed="a3"), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"
    assert _owner_of(result, second_error) == "reply 4"


def test_an_answering_run_after_a_hidden_attempt_is_hidden_too() -> None:
    """The attempt's turn left the path (reply 2 was regenerated and kept),
    so the run that answered it is hidden with it, not drawn on r2': it
    shares the attempt's window, which cannot hold a turn."""
    messages = _on_path(
        ("u1", "turn 1"), ("a1", "reply 1"), ("u2", "turn 2"), ("a2r", "reply 2 regenerated")
    )
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(SEND_WITHOUT_CAPTURE_ROW)]),
        ("a2r", []),
    ]

    result = inject_resume_agent_markers(
        messages,
        blocks,
        persisted_parents=_tree(messages, {"a2": "u2", "u3": "a2", "a3": "u3"}),
        answering_null_runs={3},
    )

    contents = [message.content for message in result]
    assert ERROR_ROW not in contents
    assert SEND_WITHOUT_CAPTURE_ROW not in contents


def test_the_bridge_marks_a_finished_null_run_as_answering(tmp_path) -> None:
    """Through the real AgentRunsDB, bridge and the Console's resume seam:
    the blocked attempt ended ``error``, the unanchored Send without capture
    ended ``done`` (the live shape in ``g04v6-vk/14``), and its tool row
    lands on turn 3 with the attempt."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import STEP_TOOL_RESULT
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    db = AgentRunsDB(tmp_path / "agent-runs.db")
    conversation = "answering-null"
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
    answered = db.create_run(conversation_id=conversation, agent_kind="primary")
    db.append_steps(
        answered,
        [{"index": 0, "kind": STEP_TOOL_RESULT, "tool_name": "calculator", "result": "4"}],
    )
    db.set_status(answered, "done")
    run_id = db.create_run(
        conversation_id=conversation, agent_kind="primary", assistant_message_id="a4"
    )
    db.set_status(run_id, "done")
    bridge = ConsoleAgentBridge(agent_runs_db=db, store=None, provider_gateway=None)

    groups = bridge.resume_marker_block_groups(conversation)
    result = ConsoleAgentController._inject_resume_agent_markers(
        SimpleNamespace(_ensure_console_agent_bridge=lambda: bridge),
        _on_path(*FOUR_TURN_PATH),
        conversation,
    )

    assert groups.answering_null_runs == {3}
    tool_row = next(
        marker.content for marker in groups.primary[3][1] if marker.content.startswith("⚙")
    )
    contents = [message.content for message in result]
    assert contents.index(tool_row) < contents.index("turn 4")
    assert _owner_of(result, tool_row) == "reply 3"


def test_a_later_reply_with_no_run_is_never_taken() -> None:
    """Review r2 F3, the window's upper bound: turn 4 was answered without
    an agent run (a direct-path reply), so reply 4 is unclaimed. The blocked
    attempt sits between turn 2's and turn 3's runs, so it may only go up
    to reply 3, never on to reply 4."""
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(_on_path(*FOUR_TURN_PATH), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_out_of_order_anchors_bound_the_window_by_the_next_later_reply() -> None:
    """Review r2 F3, anchors out of transcript order: turn 2's reply was
    claimed by a run listed after turn 3's (say a retry of reply 2 once
    turn 3 existed). The blocked attempt listed between them came after
    turn 3's run, so its window starts at reply 3. The next listed run's
    reply (reply 2) is before that start, so it cannot bound the window:
    the next later anchored reply does, and with none the attempt takes
    the unclaimed reply 4."""
    blocks = [
        ("a1", []),
        ("a3", []),
        (None, [_marker(ERROR_ROW)]),
        ("a2", []),
    ]

    result = inject_resume_agent_markers(_on_path(*FOUR_TURN_PATH), blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 4"


def _generated(
    messages: list[ConsoleChatMessage], **states: str
) -> list[ConsoleChatMessage]:
    """Give every reply the generation state a current build saves with it.

    A reply that finished is saved as ``complete``; ``states`` overrides it
    per persisted id (a blocked turn's unanswered reply row stays
    ``dispatch_started``, live ``g04v6-k3/14``). Rows saved before the
    generation-state column existed have none (the helpers above).
    """
    from dataclasses import replace

    return [
        replace(
            message,
            assistant_generation_state=states.get(
                message.persisted_message_id or "", "complete"
            ),
        )
        if message.role is ConsoleMessageRole.ASSISTANT
        else message
        for message in messages
    ]


def test_a_plain_path_reply_before_the_blocked_turn_is_not_taken() -> None:
    """Code review item 1: turn 2 went on the plain path (a one-shot
    ``/prefill``, or the ``[console] agent_runtime`` kill-switch off), which
    records no agent run, so reply 2 is unclaimed in the blocked attempt's
    window. It finished, so it is not the attempt's: the attempt's turn was
    answered by turn 3's run."""
    messages = _generated(
        _on_path(
            ("u1", "turn 1"), ("a1", "reply 1"), ("u2", "turn 2"), ("p2", "reply 2"),
            ("u3", "turn 3"), ("a3", "reply 3"),
        )
    )
    blocks = [("a1", []), (None, [_marker(ERROR_ROW)]), ("a3", [])]

    result = inject_resume_agent_markers(messages, blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_a_blocked_attempt_after_two_plain_turns_stays_on_its_turn() -> None:
    """Code review item 1: turns 1 and 2 went on the plain path, so the
    blocked attempt is the chat's first run, listed before every anchored
    one. It took reply 1 (the ordinal fallback) although reply 1 finished
    with no run of its own."""
    messages = _generated(
        _on_path(
            ("u1", "turn 1"), ("p1", "reply 1"), ("u2", "turn 2"), ("p2", "reply 2"),
            ("u3", "turn 3"), ("a3", "reply 3"),
        )
    )
    blocks = [(None, [_marker(ERROR_ROW)]), ("a3", [])]

    result = inject_resume_agent_markers(messages, blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"


def test_a_cancelled_blocked_turn_keeps_its_own_reply_beside_plain_replies() -> None:
    """The cancelled-turn shape the oldest-unclaimed rule exists for, with a
    plain-path turn before and after it: the attempt's own reply row never
    finished (``dispatch_started``), so it is the one the attempt takes,
    not the finished plain reply 2 before it."""
    messages = _generated(
        _on_path(
            ("u1", "turn 1"), ("a1", "reply 1"), ("u2", "turn 2"), ("p2", "reply 2"),
            ("u3", "turn 3"), ("a3", ""), ("u4", "turn 4"), ("p4", "reply 4"),
            ("u5", "turn 5"), ("a5", "reply 5"),
        ),
        a3="dispatch_started",
    )
    blocks = [("a1", []), (None, [_marker(ERROR_ROW)]), ("a5", [])]

    result = inject_resume_agent_markers(messages, blocks)

    assert _owner_of(result, ERROR_ROW) == ""
    contents = [message.content for message in result]
    assert contents.index(ERROR_ROW) == contents.index("turn 4") - 1


def test_a_finished_reply_the_next_unanchored_run_answered_is_still_taken() -> None:
    """Control for item 1: when Send without capture answered the attempt
    without recording its reply (review r2 F5), the attempt's own reply
    finished. The run listed next answered it, so the attempt still takes
    it and the answering run goes with it."""
    blocks = [
        ("a1", []),
        ("a2", []),
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(SEND_WITHOUT_CAPTURE_ROW)]),
        ("a4", []),
    ]

    result = inject_resume_agent_markers(
        _generated(_on_path(*FOUR_TURN_PATH)), blocks, answering_null_runs={3}
    )

    contents = [message.content for message in result]
    assert contents[contents.index("reply 3") : contents.index("turn 4")] == [
        "reply 3",
        ERROR_ROW,
        SEND_WITHOUT_CAPTURE_ROW,
    ]


def test_an_unanchored_answer_on_a_chats_first_turn_stays_with_its_attempt() -> None:
    """Code review item 2: the chat's first send blocked and Send without
    capture answered it without recording its reply. Both runs are listed
    before every anchored run, where the pairing did not apply, so the
    answering run's rows were drawn under reply 2."""
    blocks = [
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(SEND_WITHOUT_CAPTURE_ROW)]),
        ("a2", []),
    ]

    result = inject_resume_agent_markers(
        _generated(_on_path(*THREE_TURN_PATH[:4])), blocks, answering_null_runs={1}
    )

    contents = [message.content for message in result]
    assert contents[contents.index("reply 1") : contents.index("turn 2")] == [
        "reply 1",
        ERROR_ROW,
        SEND_WITHOUT_CAPTURE_ROW,
    ]


def test_legacy_finished_runs_before_generation_states_keep_ordinal_placement() -> None:
    """Control for item 2: runs from before replies had a generation state
    (legacy data) keep the ordinal fallback even when one of them finished
    right after one that failed: each run had a reply of its own then."""
    blocks = [
        (None, [_marker("⚙ first")]),
        (None, [_marker("⚙ second")]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(
        _three_turns(), blocks, answering_null_runs={1}
    )

    assert _owner_of(result, "⚙ first") == "reply 1"
    assert _owner_of(result, "⚙ second") == "reply 2"


def test_the_bridge_pairs_an_unanchored_answer_on_a_chats_first_turn(tmp_path) -> None:
    """Code review item 2 through the real AgentRunsDB, bridge and the
    Console's resume seam: the chat's first send blocked (``error``), Send
    without capture answered it but recorded no reply id (``done``), then
    turn 2 was answered (``a2``). Both runs' rows land on reply 1."""
    from types import SimpleNamespace

    from tldw_chatbook.Agents.agent_models import STEP_TOOL_RESULT
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
    from tldw_chatbook.UI.Console_Modules.agent import ConsoleAgentController

    db = AgentRunsDB(tmp_path / "agent-runs.db")
    conversation = "first-turn-answering-null"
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
    answered = db.create_run(conversation_id=conversation, agent_kind="primary")
    db.append_steps(
        answered,
        [{"index": 0, "kind": STEP_TOOL_RESULT, "tool_name": "calculator", "result": "4"}],
    )
    db.set_status(answered, "done")
    run_id = db.create_run(
        conversation_id=conversation, agent_kind="primary", assistant_message_id="a2"
    )
    db.set_status(run_id, "done")
    bridge = ConsoleAgentBridge(agent_runs_db=db, store=None, provider_gateway=None)
    groups = bridge.resume_marker_block_groups(conversation)
    error_row, tool_row = (
        next(marker.content for marker in groups.primary[0][1] if "trace" in marker.content),
        next(marker.content for marker in groups.primary[1][1] if marker.content.startswith("⚙")),
    )

    result = ConsoleAgentController._inject_resume_agent_markers(
        SimpleNamespace(_ensure_console_agent_bridge=lambda: bridge),
        _generated(_on_path(*THREE_TURN_PATH[:4])),
        conversation,
    )

    assert groups.answering_null_runs == {1}
    contents = [message.content for message in result]
    assert contents[contents.index("reply 1") : contents.index("turn 2")] == [
        "reply 1",
        error_row,
        tool_row,
    ]


TURN_1_ROW = "⚙ calculator → 2"
TURN_2_ROW = "⚙ calculator → 3"


def test_a_finished_unanchored_run_on_the_first_turn_keeps_its_own_reply() -> None:
    """Re-review item 1 (S1): turn 1's run finished (``done``) but its reply
    id was never recorded (killed between the reply and the anchor write,
    live ``g04v6-vk/14``, or a refused anchor write). It is not an attempt:
    its own reply finished, so it must not pass over it. It was drawn under
    reply 2."""
    blocks = [(None, [_marker(TURN_1_ROW)]), ("a2", []), ("a3", [])]

    result = inject_resume_agent_markers(
        _generated(_on_path(*THREE_TURN_PATH)), blocks, answering_null_runs={0}
    )

    assert _owner_of(result, TURN_1_ROW) == "reply 1"


def test_two_finished_unanchored_runs_keep_their_own_replies() -> None:
    """Re-review item 1 (S1c): two first turns, each finished without its
    reply id. The second is not Send without capture answering the first
    (that pairs only with an attempt), so each keeps its own reply. Both
    were drawn under reply 1."""
    blocks = [(None, [_marker(TURN_1_ROW)]), (None, [_marker(TURN_2_ROW)]), ("a3", [])]

    result = inject_resume_agent_markers(
        _generated(_on_path(*THREE_TURN_PATH)), blocks, answering_null_runs={0, 1}
    )

    assert _owner_of(result, TURN_1_ROW) == "reply 1"
    assert _owner_of(result, TURN_2_ROW) == "reply 2"


def test_a_blocked_turn_after_a_finished_unanchored_turn_stays_on_its_turn() -> None:
    """Re-review item 1 (S6), the AC#4 defect itself: turn 1 finished without
    its reply id, turn 2 blocked and Send without capture answered it without
    one either, then turn 3 was answered (a3). The blocked attempt's error
    row was drawn under reply 1 and turn 1's rows under reply 3."""
    blocks = [
        (None, [_marker(TURN_1_ROW)]),
        (None, [_marker(ERROR_ROW)]),
        (None, [_marker(SEND_WITHOUT_CAPTURE_ROW)]),
        ("a3", []),
    ]

    result = inject_resume_agent_markers(
        _generated(_on_path(*THREE_TURN_PATH)), blocks, answering_null_runs={0, 2}
    )

    assert _owner_of(result, TURN_1_ROW) == "reply 1"
    contents = [message.content for message in result]
    assert contents[contents.index("reply 2") : contents.index("turn 3")] == [
        "reply 2",
        ERROR_ROW,
        SEND_WITHOUT_CAPTURE_ROW,
    ]


def test_a_finished_reply_whose_run_was_superseded_is_not_an_attempts() -> None:
    """Re-review item 2: resume lists only non-superseded runs, so a finished
    reply whose run was superseded looks like a plain-path reply, and a NULL
    attempt passes over it (code review item 1). That is right for the
    shapes the app produces today. Only Retry supersedes (``prepare_retry``;
    Regenerate forks a sibling and supersedes nothing, ``g04v6-cr-fixes/
    rr-10``), and only failed replies can be retried, so a superseded
    finished reply is an earlier turn's: Retry supersedes the newest primary
    run, an earlier turn's when the failed reply had none. Here turn 3's
    plain-path reply failed, its Retry (the NULL attempt) superseded turn 2's
    run and was refused, then turn 4 was answered: the attempt's row goes on
    the failed reply 3, not on turn 2's finished reply."""
    messages = _generated(_on_path(*FOUR_TURN_PATH), a3="failed")
    blocks = [("a1", []), (None, [_marker(ERROR_ROW)]), ("a4", [])]

    result = inject_resume_agent_markers(messages, blocks)

    assert _owner_of(result, ERROR_ROW) == "reply 3"
