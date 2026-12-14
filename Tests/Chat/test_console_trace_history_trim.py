"""A captured send whose history was trimmed to fit the window (TASK-45922).

With compaction Off, or Ask answered "Send without compacting", a chat that
outgrows the model's context window has its oldest messages left out of the
request (the safety window; ADR-052). The trace planner cannot record a
request that drops history it already recorded: only a conversation memory
anchors a rewritten history (ADR-337, 2026-10-27 amendment), so the send
stops at the trace card, and so does every later message until the chat is
compacted. The card used to say only that the trace "could not be saved"; it
now names the trim and what to do.

The plain provider path is the one that trims: every character chat takes
it, and so does a chat with the agent runtime off. Real controller, agent
bridge, gateway, request preparation and trace factory; only the provider's
HTTP is faked. The window is the 32,000-token application fallback that
every model with no listed window gets (the shipped default, OpenAI
``gpt-5.6-terra``, among them).
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_trace_action_calls import (
    _calls,
    _console,
    _rows,
    _traced,
    close_idle_handles,  # noqa: F401  (fixture used through pytestmark)
)
from Tests.Chat.test_console_trace_runtime import (
    _saved_message,
    _semantic_request,
)
from Tests.Chat.test_console_trace_runtime import (
    make_database as make_database,  # noqa: PLC0414 - pytest fixture re-export
)
from Tests.Chat.test_console_trace_runtime import (
    make_gateway as make_gateway,  # noqa: PLC0414 - pytest fixture re-export
)
from Tests.UI.test_console_prompt_queue import _ui_controller
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.console_action_capture import ACTION_NOT_SENT_COPY
from tldw_chatbook.Chat.console_chat_models import ConsoleDispatchRecoveryKind
from tldw_chatbook.Chat.console_context_compaction import (
    IMMUTABLE_SUMMARY_INSTRUCTION,
)
from tldw_chatbook.Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    ContextBudgetMode,
    ContextCompactionMode,
)
from tldw_chatbook.Chat.console_conversation_hydration import hydrate_console_session
from tldw_chatbook.Chat.console_prepared_request import MEMORY_OPEN_TAG
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution
from tldw_chatbook.Chat.console_trace_call_recovery import TraceCallProviderContact
from tldw_chatbook.Chat.console_trace_errors import (
    TraceCallPersistenceError,
    TraceReservationRefused,
    TraceSurfaceChangeRefused,
)
from tldw_chatbook.Chat.console_trace_models import FrozenTracePolicy, new_opaque_id
from tldw_chatbook.Chat.console_trace_provenance import (
    ConsoleRequestRoute,
    ConsoleTraceCaptureMode,
)
from tldw_chatbook.Chat.console_turn_preparation import ConsolePreparationPauseKind
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    derive_dispatch_recovery_presentation,
)
from tldw_chatbook.UI.Console_Modules.provider_continuation_recovery import (
    _trace_call_copy,
    trace_call_recovery_state,
)
from tldw_chatbook.Utils.token_counter import (
    ContextWindowResolution,
    resolve_context_window,
)

# The Console bridge reads the tool gates through config, which keeps the
# collection-time profile only (TASK-41508; RecoveryRequired otherwise).
pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.usefixtures("close_idle_handles"),
]

# About 2,400 tokens a message: the 32,000-token window is outgrown after
# a dozen exchanges.
_LONG = "older words " * 1200
_RUN_COPY = (
    "Trace capture cannot record a chat trimmed to fit the model's context "
    "window. Send without capture; to keep capturing, run /compact before your "
    "next message."
)
_TRIM_NOTE = re.compile(
    r"Earlier messages were trimmed to fit the model's context window "
    r"\((\d+) dropped\)\."
)


def _character_session(app) -> str:
    """A saved character chat: Console always sends it on the plain path."""
    store = app.store
    character_id = int(app.db.add_character_card({"name": "Ava"}))
    session = store.create_session(
        workspace_id="project-trace",
        title="Chat with Ava",
        settings=app.session.settings,
        assistant_kind="character",
        assistant_id=str(character_id),
        character_id=character_id,
        character_name="Ava",
    )
    store.seed_character_roleplay(
        session.id,
        system_template="You are {{char}}.",
        greeting_template="Hi {{user}}, I am {{char}}.",
        global_default="User",
    )
    assert store.persist_session_if_needed(session.id)
    return session.id


def _status(app, session_id) -> str:
    return app.controller.run_state_for(session_id).status.value


def _paused(app, session_id):
    return app.store.preparation_for_session(session_id)


def _trim_counts(app, session_id) -> list[int]:
    """The dropped count of each "Earlier messages were trimmed" note."""
    return [
        int(match.group(1))
        for row in app.store.messages_for_session(session_id)
        if (match := _TRIM_NOTE.fullmatch(row.content))
    ]


async def _send_until_refused(app, session_id) -> None:
    """Send long messages, answering an Ask hold with Send without compacting."""
    controller = app.controller
    for turn in range(30):
        await controller.submit_draft(f"Turn {turn}: {_LONG}", session_id=session_id)
        held = _paused(app, session_id)
        if (
            held is not None
            and held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
        ):
            await controller.send_without_compacting(held.preparation_id)
        if _status(app, session_id) != "completed":
            return
    raise AssertionError("the chat never outgrew the window")


def _assert_names_the_trim(app, session_id):
    """The paused send's run line and card name the trim; returns the pause."""
    paused = _paused(app, session_id)
    assert paused.pause_kind is ConsolePreparationPauseKind.TRACE_CALL
    dropped = _trim_counts(app, session_id)[-1]
    controller = app.controller
    assert controller.run_state_for(session_id).visible_copy == _RUN_COPY
    contact = controller.trace_call_provider_contact(paused.preparation_id)
    assert contact == TraceCallProviderContact("no", history_trimmed=dropped)
    _title, problem, impact = _trace_call_copy(
        trace_call_recovery_state(paused, provider_contact=contact)
    )
    assert problem == (
        "Problem: Earlier messages were left out to fit the model's context "
        f"window ({dropped} dropped), and trace capture cannot record a "
        "request that drops history it already recorded."
    )
    assert impact.startswith(
        "Impact: The provider was not contacted. Later messages stop here too "
        "until the chat is compacted. Choose Send without capture for this one."
    )
    return paused


async def _send_without_capture(app, session_id, paused) -> None:
    """Send without capture sends the paused turn and records no call."""
    calls, sent = len(_calls(app)), len(app.sent)
    result = await app.controller.send_without_capture(paused.preparation_id)
    assert result.accepted and _status(app, session_id) == "completed", (
        result.visible_copy,
        result.blocker,
        app.controller.run_state_for(session_id).visible_copy,
    )
    assert (len(app.sent), len(_calls(app))) == (sent + 1, calls)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "compaction", "remedy"),
    [
        ("plain_path", "off", "compact"),
        ("character", "off", "capture_off"),
        ("character", "ask", "compact_and_send"),
    ],
)
async def test_a_trimmed_history_is_refused_and_the_card_says_what_to_do(
    tmp_path, monkeypatch, shape, compaction, remedy
):
    # The premise: the fallback window, not a catalog or server window.
    assert resolve_context_window("llama_cpp", "qwen3.7-27b") == (
        ContextWindowResolution(32_000, "application fallback", False)
    )
    async with _console(
        tmp_path, monkeypatch, project=False, plain_path=shape == "plain_path"
    ) as app:
        session_id = _character_session(app) if shape == "character" else app.session.id
        if compaction == "off":
            app.store.set_session_context_policy_overrides(
                session_id,
                ConsoleContextPolicyOverrides(
                    compaction_mode=ContextCompactionMode.OFF
                ),
            )
        controller = app.controller

        await _send_until_refused(app, session_id)

        # The refusal: only the trimmed request stopped, at the trace card.
        assert app.reservation_errors == ["unsupported_surface_change"]
        assert len(_trim_counts(app, session_id)) == 1
        paused = _assert_names_the_trim(app, session_id)

        if compaction == "ask":
            # TASK-46520: the hold's "Send without compacting" carries over to
            # the uncaptured resend: it sends, and nothing is left pending.
            await _send_without_capture(app, session_id, paused)
            # The next message meets the compaction hold again, not "Finish
            # or discard the pending response"; Compact and send records it.
            await controller.submit_draft(f"Next: {_LONG}", session_id=session_id)
            held = _paused(app, session_id)
            assert held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
            await controller.compact_and_send(held.preparation_id)
            assert _status(app, session_id) == "completed"
            assert _rows(_traced(app)) == _rows(app.wire())
            assert app.reservation_errors == ["unsupported_surface_change"]
            return

        sent = len(app.sent)
        # Retry capture stops at the same card; the provider is not contacted.
        await controller.retry_library_preparation(paused.preparation_id)
        assert _status(app, session_id) == "blocked"
        assert controller.run_state_for(session_id).visible_copy == _RUN_COPY
        assert len(app.sent) == sent

        await _send_without_capture(app, session_id, paused)

        # The next message is trimmed too, and stops at the same card.
        await controller.submit_draft(f"Next: {_LONG}", session_id=session_id)
        assert len(app.sent) == sent + 1
        await _send_without_capture(
            app, session_id, _assert_names_the_trim(app, session_id)
        )

        calls = len(_calls(app))
        if remedy == "compact":
            # /compact: the next message carries the memory and is recorded.
            compacted, copy = await controller.compact_context_now(session_id)
            assert compacted, copy
            await controller.submit_draft(f"After: {_LONG}", session_id=session_id)
            assert _status(app, session_id) == "completed"
            assert len(_calls(app)) == calls + 1
            assert _rows(_traced(app)) == _rows(app.wire())
        else:
            # Capture off for this chat (the Trace view's c), then it sends.
            snapshot = controller.capture_policy_snapshot(session_id)
            await controller.replace_conversation_trace_privacy(
                session_id,
                capture_enabled=False,
                pii_redaction_enabled=None,
                expected_policy_revision=snapshot.policy_revision,
            )
            await controller.submit_draft(f"After: {_LONG}", session_id=session_id)
            assert _status(app, session_id) == "completed"
            assert len(_calls(app)) == calls
        # Two uncaptured sends and the last message (and /compact's summary).
        assert len(app.sent) == sent + 3 + (remedy == "compact")


@pytest.mark.parametrize(
    ("refusal", "trimmed"),
    [
        (TraceSurfaceChangeRefused(kind="count_or_span", prefix=0), 2),
        # The change starts after a kept history row: not the front drop.
        (TraceSurfaceChangeRefused(kind="count_or_span", prefix=1), 0),
        (TraceSurfaceChangeRefused(kind="sequence_gap", prefix=0), 0),
        (TraceSurfaceChangeRefused(), 0),
        (TraceReservationRefused("trace_tool_chain_unavailable"), 0),
    ],
    ids=["front_drop", "deeper_change", "sequence_gap", "no_kind", "other_refusal"],
)
def test_only_a_front_drop_refusal_of_a_trimmed_request_names_the_trim(
    tmp_path, make_database, make_gateway, refusal, trimmed
):
    """A trimmed request refused for another reason keeps the generic card."""
    database = make_database(tmp_path / "trim.sqlite", "trim")
    conversation = database.add_conversation({"title": "trim"})
    _, revision = _saved_message(database, conversation, "hello")
    policy = FrozenTracePolicy(new_opaque_id(), "credentials-v1", False, None)

    def refuse(_request, _resolution, _route):
        raise refusal

    gateway = make_gateway(trace_call_boundary_factory=refuse)
    resolution = ConsoleProviderResolution(
        provider="openai",
        model="test-model",
        ready=True,
        base_url="https://api.openai.com/v1",
        execution_key="openai",
        streaming=False,
    )
    request = gateway.prepare_chat_request(
        resolution,
        _semantic_request([{"role": "user", "content": "hello"}], [revision], policy),
        route=ConsoleRequestRoute.FRESH,
        capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
    )
    request = replace(request, dropped_messages=2)  # its window dropped two
    with pytest.raises(TraceCallPersistenceError) as caught:
        gateway._reserve_trace_call(request, resolution, ConsoleRequestRoute.FRESH)
    assert caught.value.history_trimmed == trimmed


# TASK-46522: the Ask hold's answer after a relaunch. The paused send and its
# "Send without compacting" answer live in controller memory, so a relaunch
# reads the trimmed-history pause as an accepted turn awaiting dispatch. Its
# Retry response used to stop at the in-stream threshold copy, "... then send
# again", though a new message is refused while the card is pending and the
# hold's answer was no longer offered. The card's Retry now names its own
# step and offers Send without compacting.

_HELD_COPY = (
    "Not sent: this chat reached its compaction threshold. Run /compact or "
    "Compact now in Chat settings ▸ Context and memory (Ctrl+O), then Retry "
    "response, or choose Send without compacting."
)
_RETRY = ("retry_response", "Retry response", True)
_UNCOMPACTED = ("send_uncompacted", "Send without compacting", True)
_DISCARD = ("discard", "Discard", True)


def _offered(app, session_id) -> list[tuple[str, str, bool]]:
    """The recovery card's actions, as the Console presents them."""
    presentation = derive_dispatch_recovery_presentation(
        app.store.dispatch_recovery_for_presentation(session_id)
    )
    return [(row.action_id, row.label, row.enabled) for row in presentation.actions]


def _presser(app, session_id):
    """Press a card action by its id through the Console's recovery handler;
    returns the copy it notifies (a refused action's result)."""
    calls = defaultdict(list)
    ui = _ui_controller(app.controller, calls)

    async def press(action_id: str) -> list[str]:
        calls["notified"].clear()
        await ui.handle_primary_intent(
            session_id,
            action=action_id,
            expected_revision=(
                app.controller.prompt_queue_registry.snapshot(session_id).revision
            ),
        )
        return [text for text, _severity in calls["notified"]]

    return press


def _system_rows(app, session_id) -> list[str]:
    return [
        row.content
        for row in app.store.messages_for_session(session_id)
        if row.role.value == "system"
    ]


def _summaries(app) -> int:
    return sum(IMMUTABLE_SUMMARY_INSTRUCTION in json.dumps(sent) for sent in app.sent)


@asynccontextmanager
async def _killed_during_the_trim_pause(tmp_path, monkeypatch):
    """A plain-path chat whose Ask holds were answered Send without
    compacting stops at the trimmed-history card, and the app is killed
    there; yields the reopened chat, hydrated the way the app opens one."""
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    async with _console(one, monkeypatch, project=False, plain_path=True) as app:
        session_id = app.session.id
        await _send_until_refused(app, session_id)
        paused = _assert_names_the_trim(app, session_id)
        # The premise: the answer is the controller's, for this preparation.
        assert paused.preparation_id in app.controller._compaction_hold_answered
        with (
            closing(sqlite3.connect(one / "chat.sqlite")) as source,
            closing(sqlite3.connect(two / "chat.sqlite")) as copy,
        ):
            source.backup(copy)
        conversation = app.session.persisted_conversation_id
    async with _console(two, monkeypatch, project=False, plain_path=True) as app:
        created = app.session
        app.session = await hydrate_console_session(
            app=SimpleNamespace(chachanotes_db=app.db),
            store=app.store,
            conversation_id=conversation,
            tree=ChatConversationService(app.db).get_conversation_tree(
                conversation, root_limit=100, depth_cap=100
            ),
            settings=created.settings,
            target_workspace_id="project-trace",
        )
        app.store.set_session_project_instruction_state(
            app.session.id, created.project_instruction_state
        )
        yield app


async def _held_at_the_first_hold(app, monkeypatch, session_id) -> None:
    """Answer the first Ask hold Send without compacting while the turn's
    dispatch checkpoint cannot start: Chatbook still holds the accepted
    request (a live card, no relaunch) and the answer is spent."""
    controller = app.controller
    for turn in range(30):
        await controller.submit_draft(f"Turn {turn}: {_LONG}", session_id=session_id)
        held = _paused(app, session_id)
        if (
            held is not None
            and held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
        ):
            with monkeypatch.context() as patch:

                def fails(*_args, **_kwargs):
                    raise RuntimeError("dispatch did not start")

                patch.setattr(
                    app.store.persistence.console_dispatch_repository,
                    "cas_state",
                    fails,
                )
                await controller.send_without_compacting(held.preparation_id)
            # The premise: the start failed after the answer was read.
            assert held.preparation_id not in controller._compaction_hold_answered
            return
        assert _status(app, session_id) == "completed"
    raise AssertionError("the chat never reached the Ask hold")


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize(
    ("shape", "then"),
    [
        ("relaunch", "compact"),
        ("relaunch", "send_uncompacted"),
        ("relaunch", "discard"),
        ("live", "send_uncompacted"),
    ],
)
async def test_a_recovery_retry_held_at_the_threshold_names_retry_and_offers_the_holds_answer(
    tmp_path, monkeypatch, shape, then
):
    """AC #1-#3: the app is killed at the trimmed-history pause (or, live, the
    answer is spent by a start that failed), and the card's Retry response
    stops at the threshold. Its copy names compact-then-Retry-response, and
    each action the card then offers does what it says."""
    if shape == "relaunch":
        opened = _killed_during_the_trim_pause(tmp_path, monkeypatch)
    else:
        opened = _console(tmp_path, monkeypatch, project=False, plain_path=True)
    async with opened as app:
        session_id = app.session.id
        if shape == "live":
            await _held_at_the_first_hold(app, monkeypatch, session_id)
        controller, press = app.controller, _presser(app, session_id)
        recovery = app.store.dispatch_recovery_for_presentation(session_id)
        assert recovery.kind is ConsoleDispatchRecoveryKind.ACCEPTED
        assert _offered(app, session_id) == [_RETRY, _DISCARD]
        sent = len(app.sent)

        # Retry response stops at the threshold: nothing goes out, not even a
        # summary, and the copy names the card's own steps. (A rebuilt Retry's
        # refusal is also a notice; a held request's resume returns accepted.)
        notified = await press("retry_response")
        assert notified == ([_HELD_COPY] if shape == "relaunch" else [])
        assert controller.run_state_for(session_id).visible_copy == _HELD_COPY
        assert _system_rows(app, session_id)[-1] == _HELD_COPY
        assert len(app.sent) == sent
        assert _offered(app, session_id) == [_RETRY, _UNCOMPACTED, _DISCARD]

        if then == "compact":
            # Compact, then Retry response: sent with the memory, and captured.
            compacted, copy = await controller.compact_context_now(session_id)
            assert compacted, copy
            assert await press("retry_response") == []
            assert len(app.sent) == sent + 2 and _summaries(app) == 1
            assert MEMORY_OPEN_TAG in json.dumps(app.wire())
            assert _rows(_traced(app)) == _rows(app.wire())
        elif then == "send_uncompacted" and shape == "relaunch":
            # Uncompacted, the request is trimmed again: Capture refuses it, as
            # it did before the kill, and the card keeps the answer on offer.
            assert await press("send_uncompacted") == [ACTION_NOT_SENT_COPY]
            assert len(app.sent) == sent
            assert _offered(app, session_id) == [_RETRY, _UNCOMPACTED, _DISCARD]
            # Capture off for the next send, as that copy says: it goes out.
            controller.set_next_trace_privacy(
                session_id,
                capture_enabled=False,
                pii_redaction_enabled=None,
                expected_policy_revision=controller.capture_policy_snapshot(
                    session_id
                ).policy_revision,
            )
            assert await press("send_uncompacted") == []
            assert len(app.sent) == sent + 1 and _summaries(app) == 0
            assert MEMORY_OPEN_TAG not in json.dumps(app.wire())
        elif then == "send_uncompacted":
            # The live card's request is not trimmed yet: sent and captured.
            assert await press("send_uncompacted") == []
            assert len(app.sent) == sent + 1 and _summaries(app) == 0
            assert MEMORY_OPEN_TAG not in json.dumps(app.wire())
            assert _rows(_traced(app)) == _rows(app.wire())
        else:
            # Discard keeps the message; the next send meets the Ask hold again.
            assert await press("discard") == []
            assert len(app.sent) == sent
            await controller.submit_draft(f"Next: {_LONG}", session_id=session_id)
            held = _paused(app, session_id)
            assert held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
            return
        assert app.store.dispatch_recovery_for_session(session_id) is None
        assert _status(app, session_id) == "completed"


@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_a_retry_anyway_held_at_the_threshold_names_retry_anyway(
    tmp_path, monkeypatch
):
    """A send answered Send without compacting is killed while the provider
    holds its request, so the relaunch offers Retry anyway (delivery unknown).
    That Retry stops at the threshold too: its copy names Retry anyway, and
    the card's Send without compacting sends it again (TASK-46522)."""
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()

    def kill():
        with (
            closing(sqlite3.connect(one / "chat.sqlite")) as source,
            closing(sqlite3.connect(two / "chat.sqlite")) as copy,
        ):
            source.backup(copy)

    # The hosted model's large window needs a budget to reach the trigger.
    budget = ConsoleContextPolicyOverrides(
        compaction_mode=ContextCompactionMode.ASK,
        budget_mode=ContextBudgetMode.CUSTOM,
        custom_budget_tokens=9_000,
    )
    setup = {"project": False, "hosted": True, "plain_path": True}
    replies = []
    async with _console(one, monkeypatch, replies=replies, **setup) as app:
        session_id, controller = app.session.id, app.controller
        app.store.set_session_context_policy_overrides(session_id, budget)
        for turn in range(30):
            await controller.submit_draft(
                f"Turn {turn}: {_LONG}", session_id=session_id
            )
            held = _paused(app, session_id)
            if (
                held is not None
                and held.pause_kind is ConsolePreparationPauseKind.CONTEXT_COMPACTION
            ):
                replies.append(kill)
                await controller.send_without_compacting(held.preparation_id)
                break
            assert _status(app, session_id) == "completed"
        assert (two / "chat.sqlite").exists() and not replies
        conversation = app.session.persisted_conversation_id
    async with _console(two, monkeypatch, replies=replies, **setup) as app:
        app.session = await hydrate_console_session(
            app=SimpleNamespace(chachanotes_db=app.db),
            store=app.store,
            conversation_id=conversation,
            tree=ChatConversationService(app.db).get_conversation_tree(
                conversation, root_limit=100, depth_cap=100
            ),
            settings=app.session.settings,
            target_workspace_id="project-trace",
        )
        session_id, controller = app.session.id, app.controller
        app.store.set_session_context_policy_overrides(session_id, budget)
        press = _presser(app, session_id)
        recovery = app.store.dispatch_recovery_for_presentation(session_id)
        assert recovery.kind is ConsoleDispatchRecoveryKind.DISPATCH_STARTED
        anyway = ("retry_anyway", "Retry anyway", True)
        assert _offered(app, session_id) == [anyway, _DISCARD]

        copy = _HELD_COPY.replace("Retry response", "Retry anyway")
        assert await press("retry_anyway") == [copy]
        assert controller.run_state_for(session_id).visible_copy == copy
        assert app.sent == []
        assert _offered(app, session_id) == [anyway, _UNCOMPACTED, _DISCARD]

        assert await press("send_uncompacted") == []
        assert len(app.sent) == 1
        assert IMMUTABLE_SUMMARY_INSTRUCTION not in json.dumps(app.sent)
        assert app.store.dispatch_recovery_for_session(session_id) is None
        assert _status(app, session_id) == "completed"
        assert _rows(_traced(app)) == _rows(app.wire())


#: The in-stream stop for a turn that had no hold card and keeps no card
#: (an agent wake: ``test_console_automatic_turn_compaction_hold.py``).
_SEND_AGAIN_COPY = (
    "Conversation context reached its compaction threshold. Run /compact or "
    "Compact now in Chat settings ▸ Context and memory (Ctrl+O), then send again."
)


@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("chat", ["saved", "temporary"])
async def test_a_send_whose_hold_probe_failed_stops_with_the_step_that_works(
    tmp_path, monkeypatch, chat
):
    """A composer send whose Ask probe fails open is committed and stopped in
    the stream. Its turn keeps its recovery card, which refuses a new message,
    so its copy names the card's Retry and the card offers Send without
    compacting (TASK-46522). The copy relies on a temporary chat, whose owner
    the store retires instead of keeping a card, never reaching this stop: it
    has no durable history to compact."""
    async with _console(tmp_path, monkeypatch, project=False, plain_path=True) as app:
        controller, session_id = app.controller, app.session.id
        if chat == "temporary":
            session_id = app.store.create_session(
                workspace_id="project-trace",
                settings=app.session.settings,
                ephemeral=True,
            ).id
            # Capture On pauses a temporary chat's send before commit.
            app.store.replace_session_trace_privacy_override(
                session_id,
                capture_enabled=False,
                pii_redaction_enabled=None,
                expected_policy_revision=controller.capture_policy_snapshot(
                    session_id
                ).policy_revision,
            )
        real = controller._provider_continuation_history_for_resolution
        probes = []

        def failing_in_the_probe(*args, **kwargs):
            if sys._getframe(1).f_code.co_name == "_assess_context_compaction":
                probes.append("probe")
                raise RuntimeError("history unavailable to the probe")
            return real(*args, **kwargs)

        monkeypatch.setattr(
            controller,
            "_provider_continuation_history_for_resolution",
            failing_in_the_probe,
        )
        for turn in range(30 if chat == "saved" else 16):
            await controller.submit_draft(
                f"Turn {turn}: {_LONG}", session_id=session_id
            )
            if _status(app, session_id) != "completed":
                break
        sent = len(app.sent)

        if chat == "temporary":
            # Past the window (the plain path trimmed it), never at the stop.
            assert len(_trim_counts(app, session_id)) > 1
            assert _status(app, session_id) == "completed"
            assert not {_SEND_AGAIN_COPY, _HELD_COPY} & set(
                _system_rows(app, session_id)
            )
            return
        assert probes, "the composer's Ask probe ran and failed"
        assert getattr(_paused(app, session_id), "pause_kind", None) is None
        assert controller.run_state_for(session_id).visible_copy == _HELD_COPY
        assert _system_rows(app, session_id)[-1] == _HELD_COPY
        # The card stands in for the hold card the probe could not offer.
        assert _offered(app, session_id) == [_RETRY, _UNCOMPACTED, _DISCARD]
        assert await _presser(app, session_id)("send_uncompacted") == []
        assert len(app.sent) == sent + 1 and _summaries(app) == 0
        assert app.store.dispatch_recovery_for_session(session_id) is None
        assert _status(app, session_id) == "completed"
        assert _rows(_traced(app)) == _rows(app.wire())
