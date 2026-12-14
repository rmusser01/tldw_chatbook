"""A captured plain-path send carries the compaction memory (TASK-46519).

With Capture on, the plain provider path (every character chat) sent the
request frozen when the turn was committed, before the memory preflight ran.
A compaction (Ask answered "Compact and send", or Automatic) paid for a
summary the provider never received: the next request still carried every
message, and a long chat soon reached the trimmed-history card (TASK-45922).
The request now carries the memory, and the trace records the history the
memory replaced as a rewritten tail anchored at the memory's boundary (ADR-337,
2026-10-27 amendment).

Real controller, agent bridge, gateway, request preparation and trace
factory; only the provider's HTTP (llama.cpp) or the hosted handler is faked.
llama.cpp sends system rows in the message list and runs on the 32,000-token
application fallback window; the hosted model takes the system prompt
separately and compacts under a small custom budget.
"""

from __future__ import annotations

import pytest

from Tests.Chat.test_console_trace_action_calls import (
    _calls,
    _console,
    _rows,
    _traced,
    close_idle_handles,  # noqa: F401  (fixture used through pytestmark)
)
from Tests.Chat.test_console_trace_history_trim import (
    _LONG,
    _character_session,
    _status,
    _trim_counts,
)
from tldw_chatbook.Chat.console_context_compaction import (
    IMMUTABLE_SUMMARY_INSTRUCTION,
)
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextBudgetMode,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_prepared_request import MEMORY_OPEN_TAG
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("close_idle_handles"),
]


def _record_hosted_calls(app, monkeypatch):
    """Keep each hosted call's system message beside its rows."""
    handler = app.gateway._chat_api_call_fn
    app.hosted_calls = []

    def recording(*args, **kwargs):
        app.hosted_calls.append(
            (kwargs.get("system_message"), kwargs["messages_payload"])
        )
        return handler(*args, **kwargs)

    monkeypatch.setattr(app.gateway, "_chat_api_call_fn", recording)


def _calls_seen(app) -> list[tuple[object, list[dict]]]:
    """(system message, rows) of every provider call, summaries included."""
    if hasattr(app, "hosted_calls"):
        return app.hosted_calls
    return [(None, payload["messages"]) for payload in app.http_payloads]


def _chat_calls(app) -> list[tuple[object, list[dict]]]:
    """The chat requests the provider received, without compaction summaries."""
    return [
        call
        for call in _calls_seen(app)
        if IMMUTABLE_SUMMARY_INSTRUCTION not in str(call)
    ]


def _carries_memory(call) -> bool:
    return MEMORY_OPEN_TAG in str(call)


def _traced_system(app):
    """The latest trace call's rebuilt system message (single preamble)."""
    from tldw_chatbook.Chat.console_trace_native_reader import (
        ConsoleTraceNativeReader,
    )

    with app.db.transaction() as cursor:
        (turn,) = cursor.execute(
            "SELECT turn_id FROM console_trace_calls ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    return (
        ConsoleTraceNativeReader(app.db)
        .read_calls(turn)[-1]
        .capture.request.get("system_message")
    )


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("hosted", "compaction"),
    [(False, "ask_compact_and_send"), (False, "automatic"), (True, "automatic")],
    ids=["llama_cpp-ask_compact_and_send", "llama_cpp-automatic", "hosted-automatic"],
)
async def test_a_compacted_captured_character_chat_sends_and_records_its_memory(
    tmp_path, monkeypatch, hosted, compaction
):
    async with _console(tmp_path, monkeypatch, project=False, hosted=hosted) as app:
        session_id = _character_session(app)
        if hosted:
            _record_hosted_calls(app, monkeypatch)
        app.store.set_session_context_policy_overrides(
            session_id,
            ConsoleContextPolicyOverrides(
                compaction_mode=(
                    ContextCompactionMode.AUTOMATIC
                    if compaction == "automatic"
                    else ContextCompactionMode.ASK
                ),
                # The hosted model's 1,047,576-token window needs a budget.
                **(
                    {
                        "budget_mode": ContextBudgetMode.CUSTOM,
                        "custom_budget_tokens": 9_000,
                    }
                    if hosted
                    else {}
                ),
            ),
        )
        controller = app.controller

        # Twice the 12 messages that outgrow the window without compaction.
        for turn in range(24):
            await controller.submit_draft(
                f"Turn {turn}: {_LONG}", session_id=session_id
            )
            held = app.store.preparation_for_session(session_id)
            if (
                held is not None
                and held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
            ):
                await controller.compact_and_send(held.preparation_id)
            assert _status(app, session_id) == "completed", (
                turn,
                controller.run_state_for(session_id).visible_copy,
                app.reservation_errors,
            )
            # Every request the provider got is one the trace recorded.
            sent = _chat_calls(app)
            assert _rows(_traced(app)) == _rows(sent[-1][1]), turn
            if hosted:  # the system message, memory included, too
                assert _traced_system(app) == sent[-1][0], turn
            assert len(_calls(app)) == len(sent), turn

        # A summary was paid for, and the provider got it.
        assert len(_calls_seen(app)) > len(_chat_calls(app))
        assert _carries_memory(_chat_calls(app)[-1])
        # Nothing was trimmed: the memory kept the chat under the window.
        assert _trim_counts(app, session_id) == []
        assert app.reservation_errors == []


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_range_memory_reaches_a_captured_character_chat(tmp_path, monkeypatch):
    """Summarize from here replaces a range, not the oldest units: the turns
    before it stay in the request, and the trace records it the same way."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        session_id = _character_session(app)
        app.store.set_session_context_policy_overrides(
            session_id,
            ConsoleContextPolicyOverrides(compaction_mode=ContextCompactionMode.OFF),
        )
        controller = app.controller
        for turn in range(6):
            await controller.submit_draft(
                f"Turn {turn}: {_LONG}", session_id=session_id
            )
        third = [
            row
            for row in app.store.messages_for_session(session_id)
            if row.role.value == "user"
        ][2]
        summarized = await controller.summarize_from(third.id)
        assert summarized.accepted, summarized.visible_copy

        for turn in range(6, 12):
            await controller.submit_draft(
                f"Turn {turn}: {_LONG}", session_id=session_id
            )
            assert _status(app, session_id) == "completed", (
                turn,
                controller.run_state_for(session_id).visible_copy,
                app.reservation_errors,
            )
            sent = _chat_calls(app)
            assert _carries_memory(sent[-1]), turn
            # Turns 0 and 1 precede the range and are still sent.
            assert str(sent[-1][1]).count("Turn 0: ") == 1, turn
            assert _rows(_traced(app)) == _rows(sent[-1][1]), turn
            assert len(_calls(app)) == len(sent), turn
        assert _trim_counts(app, session_id) == []
        assert app.reservation_errors == []


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_repeated_identical_exchanges_lose_the_copies_the_memory_replaced(
    tmp_path, monkeypatch
):
    """Every message and reply is the same text, so the units are equal by
    content: the memory's units are picked by message id, not by the first
    equal rows (TASK-46519 review round 2: message 12 lost the wrong copies
    and every later message stopped at the trace card)."""
    async with _console(tmp_path, monkeypatch, project=False) as app:
        session_id = _character_session(app)
        app.store.set_session_context_policy_overrides(
            session_id,
            ConsoleContextPolicyOverrides(
                compaction_mode=ContextCompactionMode.AUTOMATIC
            ),
        )
        controller = app.controller
        for turn in range(24):
            await controller.submit_draft(_LONG, session_id=session_id)
            assert _status(app, session_id) == "completed", (
                turn,
                controller.run_state_for(session_id).visible_copy,
                app.reservation_errors,
            )
            sent = _chat_calls(app)
            assert _rows(_traced(app)) == _rows(sent[-1][1]), turn
            assert len(_calls(app)) == len(sent), turn
        assert _carries_memory(_chat_calls(app)[-1])
        assert _trim_counts(app, session_id) == []
        assert app.reservation_errors == []
