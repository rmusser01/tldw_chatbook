"""TASK-33621.80: automatic turns over the Ask compaction trigger.

TASK-33621.4 stopped every send a user starts before commit at the Ask
trigger. Two automatic turns were left: an agent wake and a goal iteration.

An agent wake used to be accepted, commit its notice and an empty assistant
row, and then hit the post-commit Ask block: the row was marked Failed, a
System row said "Conversation context reached its compaction threshold", and
the wake was completed (its results consumed) without the agent ever seeing
them. Now the wake stops before acceptance: its chain pauses with the
``compaction_ask`` code (no retry timer, results kept), and it goes on once
the user compacts the chat.

A goal iteration sends fresh context -- the goal handoff, never the chat's
history -- so the Ask trigger, which counts history, cannot fire for it. The
pin below fails if that ever changes.

Real ChaChaNotes DB, store, controller, request preparation, compaction
service, fleet-wake coordinator, automatic-work ledger and Console runtime;
only the provider network is doubled.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_console_compaction_live_session import (
    _MODEL,
    _OVERRIDES,
    _LiveProviderGateway,
)
from Tests.Chat.test_console_fleet_wake import (
    _drain,
    _FakeWakeBridge,
    _survivor,
    _terminal_subagent_run,
)
from Tests.Chat.test_fleet_attention import _AppStub
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_context_policy import ContextCompactionMode
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.prompt_history import PromptHistory
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from Tests.Chat.console_controller_factory import bind_fleet_marks, bind_runtime_app

pytestmark = pytest.mark.bootstrap_profile

_SESSION = "session-1"
_OFF = replace(_OVERRIDES, compaction_mode=ContextCompactionMode.OFF)
_ASK = replace(_OVERRIDES, compaction_mode=ContextCompactionMode.ASK)


async def _settle(predicate, seconds: float = 8.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return bool(predicate())


class _WakeRig:
    """A saved chat over its Ask trigger with one finished background child."""

    def __init__(self, tmp_path: Path) -> None:
        self.db_path = tmp_path / "chat.sqlite"
        self.db = CharactersRAGDB(self.db_path, client_id="task33621-80")
        self.runs_db = owned_agent_runs_db(
            tmp_path / "runs.db", client_id="task33621-80"
        )
        self.app = _AppStub(self.db)
        self.app.local_chat_conversation_service = ChatConversationService(self.db)
        self.store = ConsoleChatStore(persistence=ChatPersistenceService(self.db))
        self.store.create_session(session_id=_SESSION, title="Research")
        self.store.set_session_context_policy_overrides(_SESSION, _OFF)
        self.gateway = _LiveProviderGateway()
        self.controller = ConsoleChatController(
            store=self.store,
            provider_gateway=self.gateway,
            provider="openai",
            model=_MODEL,
            agent_bridge=_FakeWakeBridge(self.runs_db),
            agent_runtime_enabled=False,
        )
        self.controller.prompt_history = PromptHistory(tmp_path / "history.jsonl")
        self.runtime: ConsoleRuntime | None = None
        self.cid = ""
        self.chain = ""
        self.child = ""

    def _wire(self) -> None:
        self.runtime = ConsoleRuntime(self.app)
        self.runtime.set_chat_store(self.store)
        bind_runtime_app(self.controller, self.runtime)
        self.runtime.set_chat_controller(self.controller)
        bind_fleet_marks(self.controller, self.app)
        self.controller.fleet_wake.wire()

    def _remember_conversation(self) -> None:
        session = next(s for s in self.store.sessions() if s.id == _SESSION)
        self.cid = str(session.persisted_conversation_id)

    async def under_the_ask_trigger(self) -> None:
        """One real turn under Ask: the chat is well under its trigger."""

        self._wire()
        self.store.set_session_context_policy_overrides(_SESSION, _ASK)
        result = await self.controller.submit_draft(
            "question-0: explain step 0.", session_id=_SESSION
        )
        assert result.accepted is True, result.visible_copy
        assert not await self._composer_send_would_hold()
        self._remember_conversation()

    async def over_the_ask_trigger(self) -> None:
        """Send real turns under Off, then switch the chat to Ask."""

        self._wire()
        for index in range(12):
            result = await self.controller.submit_draft(
                f"question-{index}: explain step {index} in detail.",
                session_id=_SESSION,
            )
            assert result.accepted is True, result.visible_copy
            self.store.set_session_context_policy_overrides(_SESSION, _ASK)
            # A composer send on this chat would now be held at Ask.
            if await self._composer_send_would_hold():
                break
            self.store.set_session_context_policy_overrides(_SESSION, _OFF)
        else:
            raise AssertionError("the custom budget was never crossed")
        self._remember_conversation()

    async def _composer_send_would_hold(self) -> bool:
        resolution = await self.gateway.resolve_for_send(None)
        hold, _alert = await self.controller._assess_context_compaction(
            session_id=_SESSION,
            resolution=resolution,
            provider_messages=[
                *self.controller._provider_messages_for_session(
                    _SESSION, annotate_ids=True
                ),
                {"role": "user", "content": "one more question"},
            ],
            uncommitted_user_message_id=None,
        )
        return hold is not None

    def finish_a_background_child(self) -> None:
        self.chain = self.runs_db.automatic_work.create_chain(
            self.cid, root_submission_id=uuid4().hex
        )
        self.finish_a_child_of_the_chain("Saved research result")

    def finish_a_child_of_the_chain(self, result: str) -> None:
        _parent, self.child = _terminal_subagent_run(
            self.runs_db, self.cid, result=result, work_chain_id=self.chain
        )
        self.controller.fleet_wake.on_fleet_drained(
            _drain(self.cid, _survivor(self.child, session_id=_SESSION))
        )

    async def wake_paused(self) -> bool:
        """Wait until the wake is paused and its delivery has fully ended."""

        wake = self.controller.fleet_wake
        return await _settle(
            lambda: (
                wake.pause_reason(self.cid) == "compaction_ask"
                and not wake._active
                and not wake._delivery_tasks
                and not self.runtime._turn_custody
            )
        )

    def attempts(self) -> list[str]:
        with self.runs_db.connection() as conn:
            return [
                row["state"]
                for row in conn.execute(
                    "SELECT state FROM automatic_wake_attempts "
                    "WHERE conversation_id = ? ORDER BY rowid",
                    (self.cid,),
                )
            ]

    def failed_rows(self) -> list[str]:
        return [
            message.id
            for message in self.store.messages_for_session(_SESSION)
            if message.status == "failed"
        ]

    def wake_notices(self) -> list[str]:
        return [
            message.content
            for message in self.store.messages_for_session(_SESSION)
            if getattr(message.metadata, "origin", "") == "agent_wake"
        ]

    async def close(self) -> None:
        if self.runtime is not None:
            await self.runtime.dispose()
        self.runs_db.close()
        self.db.close_connection()


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TLDW_AGENTS_AUTOWAKE_ENABLED", "true")
    return _WakeRig(tmp_path)


@pytest.mark.asyncio
async def test_an_agent_wake_over_the_ask_trigger_pauses_before_commit(rig) -> None:
    """AC#2: no Failed turn, no unattended model call, no retry loop."""

    try:
        await rig.over_the_ask_trigger()
        streams = rig.gateway.stream_calls
        messages_before = len(rig.store.messages_for_session(_SESSION))
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake

        assert await _settle(lambda: rig.attempts() and not wake._active), (
            "the wake never ran"
        )
        # Longer than the coordinator's 1 s pre-acceptance retry delay.
        await asyncio.sleep(2.5)

        assert rig.failed_rows() == [], "a policy pause must not mark a turn Failed"
        assert rig.wake_notices() == [], "nothing is committed before acceptance"
        assert not any(
            message.role is ConsoleMessageRole.ASSISTANT
            for message in rig.store.messages_for_session(_SESSION)[messages_before:]
        )
        assert rig.gateway.stream_calls == streams, "no model call for the wake"
        assert rig.gateway.auxiliary_calls == 0, "an unattended wake never compacts"
        assert rig.attempts() == ["aborted"], "one refused attempt, then no retry"
        assert wake.pause_reason(rig.cid) == "compaction_ask"
        assert wake.has_pending(rig.cid), "the results stay pending"
        assert rig.runs_db.get_run(rig.child)["wake_delivered_at"] is None
        snapshot = rig.runs_db.automatic_work.snapshot(rig.chain)
        assert (snapshot.status, snapshot.pause_reason) == ("paused", "compaction_ask")
        assert snapshot.used["generation"] == 0, "a refused wake spends no turn"
        copy = rig.controller.run_state_for(_SESSION).visible_copy
        assert "/compact" in copy and "saved" in copy, copy
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_compacting_the_chat_lets_the_paused_wake_go_on_once(rig) -> None:
    """The user's decision resumes the wake: /compact, then one delivery."""

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused(), (
            rig.failed_rows(),
            rig.controller.run_state_for(_SESSION).visible_copy,
        )
        streams = rig.gateway.stream_calls

        compacted, copy = await rig.controller.compact_context_now(_SESSION)

        assert compacted is True, copy
        assert rig.gateway.auxiliary_calls == 1, "only the user's compaction"
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.gateway.stream_calls == streams + 1, "the wake replied once"
        assert len(rig.wake_notices()) == 1
        assert "Saved research result" in rig.wake_notices()[0]
        assistant = [
            message
            for message in rig.store.messages_for_session(_SESSION)
            if message.role is ConsoleMessageRole.ASSISTANT
        ][-1]
        assert assistant.status == "complete"
        assert rig.failed_rows() == []
        assert wake.pause_reason(rig.cid) is None
        assert rig.runs_db.get_run(rig.child)["wake_delivered_at"]
        assert rig.attempts() == ["aborted", "completed"]
        assert rig.runs_db.automatic_work.snapshot(rig.chain).status == "active"
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_automatic_compaction_in_a_wake_keeps_the_exchange_it_answers(
    rig, monkeypatch
) -> None:
    """TASK-54937: the wake's reply joins the last exchange, so that one stays.

    Folding it would leave the reply without its question in every later
    request. The notice does not protect it, but the wake's empty reply row
    does: it is saved before the chat is compacted (save_pending_reply).
    """

    summary_requests, replies_to = [], []
    summarize, reply = rig.gateway.complete_auxiliary, rig.gateway.stream_chat

    async def complete_auxiliary(request, *, route=None):
        summary_requests.append(str(request.messages))
        return await summarize(request, route=route)

    async def stream_chat(resolution, messages, **kwargs):
        replies_to.append([row["role"] for row in messages.messages_payload])
        async for chunk in reply(resolution, messages, **kwargs):
            yield chunk

    try:
        await rig.over_the_ask_trigger()
        monkeypatch.setattr(rig.gateway, "complete_auxiliary", complete_auxiliary)
        monkeypatch.setattr(rig.gateway, "stream_chat", stream_chat)
        questions = [
            message.content
            for message in rig.store.messages_for_session(_SESSION)
            if message.role is ConsoleMessageRole.USER
        ]
        rig.store.set_session_context_policy_overrides(_SESSION, _OVERRIDES)
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await _settle(lambda: replies_to and not wake._active)
        assert len(rig.wake_notices()) == 1

        [summary_request] = summary_requests
        assert questions[0] in summary_request
        assert questions[-1] not in summary_request

        result = await rig.controller.submit_draft("next", session_id=_SESSION)
        assert result.accepted is True, result.visible_copy
        assert [roles[0] for roles in replies_to] == ["user", "user"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_long_ask_hold_does_not_spend_the_chains_time_limit(rig) -> None:
    """TASK-33621.153: time held at the Ask trigger is not counted.

    A chain's clock starts at its first accepted wake. A later wake of that
    chain pauses at the Ask trigger, and the user runs /compact long after the
    chain's time limit would have passed. Owner decision 2026-11-12: the wake
    goes on, and the limit keeps counting only the time the work ran. Before,
    the retry was refused (wall_budget) and the fleet section changed from
    'Paused: context limit' to 'Paused: time limit'.

    The first wake runs under Off: a delivered wake's reply is the second one
    in its exchange, which ends the chat's compactable units (TASK-33621.155),
    so the history /compact can summarize has to come before it.
    """

    from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkLimits
    from tldw_chatbook.DB.automatic_work import AutomaticWorkLedger

    waited = [0.0]
    ledger = AutomaticWorkLedger(
        rig.runs_db,
        wall_clock=lambda: time.time() + waited[0],
        monotonic_clock=lambda: time.monotonic() + waited[0],
    )
    rig.runs_db.automatic_work = ledger
    try:
        await rig.over_the_ask_trigger()
        rig.store.set_session_context_policy_overrides(_SESSION, _OFF)
        wake = rig.controller.fleet_wake
        rig.chain = ledger.create_chain(
            rig.cid,
            root_submission_id=uuid4().hex,
            limits=AutomaticWorkLimits(wall_seconds=600),
        )
        rig.finish_a_child_of_the_chain("First research result")
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.attempts() == ["completed"]
        assert ledger.snapshot(rig.chain).started_at is not None, "clock started"
        waited[0] += 300.0  # the chain's work runs 300 s of its 600 s

        rig.store.set_session_context_policy_overrides(_SESSION, _ASK)
        before_the_hold = time.time()
        rig.finish_a_child_of_the_chain("Saved research result")
        assert await rig.wake_paused(), (rig.attempts(), wake.pause_reason(rig.cid))
        held = ledger.snapshot(rig.chain)
        assert (held.status, held.pause_reason) == ("paused", "compaction_ask")
        streams = rig.gateway.stream_calls

        waited[0] += 1200.0  # twice the chain's limit passes during the hold
        compacted, copy = await rig.controller.compact_context_now(_SESSION)

        assert compacted is True, copy
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert wake.pause_reason(rig.cid) is None, "not 'Paused: time limit'"
        assert rig.gateway.stream_calls == streams + 1, "the wake replied once"
        assert "Saved research result" in rig.wake_notices()[-1]
        assert rig.runs_db.get_run(rig.child)["wake_delivered_at"]
        assert rig.attempts() == ["completed", "aborted", "completed"]
        assert rig.failed_rows() == []
        resumed = ledger.snapshot(rig.chain)
        assert resumed.status == "active"
        moved = resumed.deadline_at - held.deadline_at
        assert 1200.0 <= moved <= 1200.0 + (time.time() - before_the_hold), (
            "only the hold stays out"
        )
        assert resumed.deadline_at - (time.time() + waited[0]) < 300.0, (
            "the 300 s the work ran before the hold still count"
        )
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_resumed_wake_survives_a_concurrent_database_writer(
    rig, monkeypatch
) -> None:
    """The wake's reply is not refused when another writer commits mid-save.

    Live, a wake resumed by /compact starts while Console is still writing,
    and its mix-in attempt save failed with "database is locked": the turn
    read "Mix-in attempt could not be saved; response was not sent." and the
    wake's results were used up. The save reads, then writes; another
    connection committing in between must make that writer wait, not fail
    this one. Since TASK-39119 an anchorless wake saves its empty reply row
    with save_pending_assistant instead, so both reply-row saves are hooked.
    """

    reply_row_saves = {"save_conversation_mixin_attempt", "save_pending_assistant"}

    def _called_from_a_reply_row_save() -> bool:
        frame = sys._getframe(2)
        for _ in range(3):
            if frame is None:
                return False
            if frame.f_code.co_name in reply_row_saves:
                return True
            frame = frame.f_back
        return False

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        with sqlite3.connect(rig.db_path) as setup:
            setup.execute("CREATE TABLE concurrent_writer (x INTEGER)")
        persistence = rig.store.persistence
        real_create = persistence.create_message
        writer: list[str] = []

        def create_while_another_connection_writes(*args, **kwargs):
            if _called_from_a_reply_row_save() and not writer:
                # The save's transaction has read; another connection writes.
                persistence.db.get_connection().execute(
                    "SELECT count(*) FROM messages"
                ).fetchone()
                other = sqlite3.connect(rig.db_path, timeout=0.2)
                try:
                    other.execute("INSERT INTO concurrent_writer VALUES (1)")
                    other.commit()
                    writer.append("committed")
                except sqlite3.OperationalError:
                    writer.append("waited")
                finally:
                    other.close()
            return real_create(*args, **kwargs)

        monkeypatch.setattr(
            persistence, "create_message", create_while_another_connection_writes
        )

        compacted, copy = await rig.controller.compact_context_now(_SESSION)

        assert compacted is True, copy
        assert await _settle(lambda: not wake.has_pending(rig.cid))
        assert await _settle(lambda: not wake._active)
        assert writer == ["waited"], "the other writer waits for the save"
        assistant = [
            message
            for message in rig.store.messages_for_session(_SESSION)
            if message.role is ConsoleMessageRole.ASSISTANT
        ][-1]
        assert assistant.status == "complete", [
            m.content
            for m in rig.store.messages_for_session(_SESSION)
            if m.role is ConsoleMessageRole.SYSTEM
        ]
        assert rig.failed_rows() == []
        assert rig.attempts() == ["aborted", "completed"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_rewind_summarize_also_lets_the_paused_wake_go_on(rig) -> None:
    """/rewind Summarize up to here is a compaction too."""

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        streams = rig.gateway.stream_calls
        last_prompt = [
            message
            for message in rig.store.messages_for_session(_SESSION)
            if message.role is ConsoleMessageRole.USER
        ][-1]

        summarized = await rig.controller.summarize_up_to(last_prompt.id)

        assert summarized.accepted is True, summarized.visible_copy
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.gateway.stream_calls == streams + 1
        assert len(rig.wake_notices()) == 1
        assert rig.failed_rows() == []
        assert rig.attempts() == ["aborted", "completed"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_compact_and_send_lets_the_wake_go_on_after_your_reply(rig) -> None:
    """The hold card's Compact and send compacts too; the wake follows."""

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        streams = rig.gateway.stream_calls
        held = await rig.controller.submit_draft(
            "carry on with the saved result", session_id=_SESSION
        )
        assert held.accepted is False and held.preparation_id is not None

        result = await rig.controller.compact_and_send(held.preparation_id)

        assert result.accepted is True, result.visible_copy
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.gateway.auxiliary_calls == 1
        assert rig.gateway.stream_calls == streams + 2, "your reply, then the wake"
        messages = rig.store.messages_for_session(_SESSION)
        user = max(
            i
            for i, m in enumerate(messages)
            if m.role is ConsoleMessageRole.USER
            and m.content == "carry on with the saved result"
        )
        notice = next(
            i
            for i, m in enumerate(messages)
            if getattr(m.metadata, "origin", "") == "agent_wake"
        )
        assert user < notice, "the wake runs after your message"
        assert rig.failed_rows() == []
        assert rig.attempts() == ["aborted", "completed"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_sending_your_own_message_without_compacting_leaves_the_wake_paused(
    rig,
) -> None:
    """Send without compacting is the user's own turn; the results wait."""

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        streams = rig.gateway.stream_calls

        held = await rig.controller.submit_draft(
            "carry on with the saved result", session_id=_SESSION
        )
        assert held.accepted is False and held.preparation_id is not None
        result = await rig.controller.send_without_compacting(held.preparation_id)

        assert result.accepted is True, result.visible_copy
        assert await _settle(lambda: rig.gateway.stream_calls == streams + 1)
        assert await _settle(lambda: not wake._active)
        await asyncio.sleep(1.5)
        assert rig.gateway.stream_calls == streams + 1, "no wake turn followed"
        assert rig.wake_notices() == []
        assert wake.pause_reason(rig.cid) == "compaction_ask"
        assert wake.has_pending(rig.cid)
        assert rig.attempts() == ["aborted"]
        assert rig.failed_rows() == []
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_turning_ask_off_lets_the_paused_wake_go_on_after_the_next_turn(
    rig,
) -> None:
    """Changing When limit nears is a decision too; the next settle retries."""

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        streams = rig.gateway.stream_calls
        rig.store.set_session_context_policy_overrides(_SESSION, _OFF)

        result = await rig.controller.submit_draft(
            "carry on with the saved result", session_id=_SESSION
        )

        assert result.accepted is True, result.visible_copy
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.gateway.stream_calls == streams + 2, "the send, then the wake"
        assert rig.gateway.auxiliary_calls == 0, "Off never compacts"
        assert len(rig.wake_notices()) == 1
        assert rig.failed_rows() == []
        assert rig.attempts() == ["aborted", "completed"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_compact_with_nothing_to_summarize_still_lets_the_wake_check(
    rig,
) -> None:
    """A chat brought back under its trigger another way: /compact re-checks.

    Deleting turns (or a /rewind restore) can leave the chat under its trigger
    with nothing left to summarize. /compact then refuses, but the wake still
    tries once: under the trigger it goes on (over it, it pauses again).
    """

    try:
        await rig.over_the_ask_trigger()
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await rig.wake_paused()
        users = [
            message
            for message in rig.store.messages_for_session(_SESSION)
            if message.role is ConsoleMessageRole.USER
        ]
        rig.store.delete_message(users[1].id)
        assert not await rig._composer_send_would_hold(), "now under the trigger"
        streams = rig.gateway.stream_calls

        compacted, copy = await rig.controller.compact_context_now(_SESSION)

        assert compacted is False, copy
        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            copy,
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert rig.gateway.stream_calls == streams + 1, "the wake replied once"
        assert len(rig.wake_notices()) == 1
        assert rig.failed_rows() == []
        assert rig.attempts() == ["aborted", "completed"]
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_failing_wake_probe_never_blocks_the_wake(rig, monkeypatch) -> None:
    """The wake's Ask probe fails open, as the composer's does."""

    try:
        await rig.under_the_ask_trigger()
        streams = rig.gateway.stream_calls
        real = rig.controller._provider_messages_for_session
        probes: list[str] = []

        def failing_in_the_probe(*args, **kwargs):
            if sys._getframe(1).f_code.co_name == "pause_wake_at_ask_trigger":
                probes.append("probe")
                raise RuntimeError("history unavailable to the probe")
            return real(*args, **kwargs)

        monkeypatch.setattr(
            rig.controller, "_provider_messages_for_session", failing_in_the_probe
        )
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake

        assert await _settle(lambda: not wake.has_pending(rig.cid)), (
            probes,
            rig.attempts(),
            wake.pause_reason(rig.cid),
        )
        assert await _settle(lambda: not wake._active)
        assert probes == ["probe"], "the wake's Ask probe ran and failed"
        assert wake.pause_reason(rig.cid) is None, "not an interrupted-work pause"
        assert rig.attempts() == ["completed"]
        assert len(rig.wake_notices()) == 1
        assert rig.gateway.stream_calls == streams + 1
        assert rig.failed_rows() == []
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_wake_stopped_in_the_stream_says_send_again_and_the_next_send_is_held(
    rig, monkeypatch
) -> None:
    """A wake whose Ask probe failed over the trigger stops in the stream. It
    has no recovery card (its reply is Failed), so "send again" is the step
    that works: the next send meets the hold card (TASK-46522 keeps this copy;
    a turn that keeps its card names the card's Retry instead)."""

    from tldw_chatbook.Chat import console_compaction_gate as gate

    try:
        await rig.over_the_ask_trigger()
        streams = rig.gateway.stream_calls
        probes: list[str] = []
        real = gate.pause_wake_at_ask_trigger

        class HistoryUnavailable:
            """The controller as the wake's probe sees it: no history."""

            def __init__(self, controller) -> None:
                self._controller = controller

            def __getattr__(self, name):
                return getattr(self._controller, name)

            def _provider_messages_for_session(self, *_args, **_kwargs):
                probes.append("probe")
                raise RuntimeError("history unavailable to the probe")

        async def probe(controller, *args):
            return await real(HistoryUnavailable(controller), *args)

        # The probe's own seam: the real probe runs, fails, and fails open.
        monkeypatch.setattr(gate, "pause_wake_at_ask_trigger", probe)
        rig.finish_a_background_child()
        wake = rig.controller.fleet_wake
        assert await _settle(lambda: rig.failed_rows() and not wake._active)
        assert probes == ["probe"], "the wake's Ask probe ran and failed"

        copy = (
            "Conversation context reached its compaction threshold. Run /compact "
            "or Compact now in Chat settings ▸ Context and memory (Ctrl+O), then "
            "send again."
        )
        assert rig.controller.run_state_for(_SESSION).visible_copy == copy
        assert rig.store.messages_for_session(_SESSION)[-1].content == copy
        assert rig.store.dispatch_recovery_for_presentation(_SESSION) is None
        assert rig.gateway.stream_calls == streams, "the wake was not sent"
        held = await rig.controller.submit_draft(
            "one more question", session_id=_SESSION
        )
        assert held.accepted is False and held.preparation_id is not None
        assert held.visible_copy.startswith("Your message is held:"), held
    finally:
        await rig.close()


@pytest.mark.asyncio
async def test_a_wake_whose_chat_closes_during_its_probe_writes_no_pause(
    rig, monkeypatch
) -> None:
    """A lapsed wake authority records nothing, not even an Ask pause."""

    try:
        await rig.over_the_ask_trigger()
        wake = rig.controller.fleet_wake
        real = rig.controller._assess_context_compaction
        probed: list[bool] = []

        async def closing_during_the_probe(**kwargs):
            from_the_wake = (
                sys._getframe(1).f_code.co_name == "pause_wake_at_ask_trigger"
            )
            outcome = await real(**kwargs)
            if from_the_wake:
                wake.fence_conversation(rig.cid, generation=1)
                probed.append(outcome[0] is not None)
            return outcome

        monkeypatch.setattr(
            rig.controller, "_assess_context_compaction", closing_during_the_probe
        )
        rig.finish_a_background_child()

        assert await _settle(lambda: bool(probed))
        await asyncio.sleep(0.5)

        assert probed == [True], "the chat was over its trigger"
        assert wake.pause_reason(rig.cid) is None
        assert rig.runs_db.automatic_work.snapshot(rig.chain).pause_reason is None
        assert rig.attempts() == ["aborted"], "the prepared attempt is released"
        assert rig.wake_notices() == []
        assert rig.failed_rows() == []
    finally:
        await rig.close()


# -- goal iterations -------------------------------------------------------

from Tests.Chat.test_automatic_provider_budget import (  # noqa: E402
    resolution as _goal_resolution,
)
from Tests.Chat.test_console_goal_dispatch import build_goal_rig  # noqa: E402
from Tests.Chat.test_goal_conversation_provisioning import (  # noqa: E402
    stores as _stores_fixture,
)

stores = _stores_fixture


@pytest.mark.asyncio
async def test_a_goal_iteration_over_the_ask_trigger_sends_fresh_context(
    stores, monkeypatch
) -> None:
    """AC#1: neither held nor Failed, because the goal never sends history.

    The Ask trigger counts the chat's history; a goal iteration sends only its
    handoff. If a goal iteration ever starts carrying history, this pin fails:
    it must then stop before commit and the goal must say why and how to go
    on, the way an agent wake pauses (see the tests above).
    """

    goal, store, session, controller, coordinator, gateway, calls = build_goal_rig(
        stores, monkeypatch
    )
    try:
        store.set_session_context_policy_overrides(session.id, _ASK)
        for index in range(10):
            store.append_message(
                session.id,
                role=ConsoleMessageRole.USER,
                content=f"history-{index}: explain step {index}.",
                persist=True,
            )
            store.append_message(
                session.id,
                role=ConsoleMessageRole.ASSISTANT,
                content=f"history-answer-{index} " + "detail " * 150,
                persist=True,
            )
        hold, _alert = await controller._assess_context_compaction(
            session_id=session.id,
            resolution=_goal_resolution(),
            provider_messages=[
                *controller._provider_messages_for_session(
                    session.id, annotate_ids=True
                ),
                {"role": "user", "content": "one more question"},
            ],
            uncommitted_user_message_id=None,
        )
        assert hold is not None, "the chat must be over its Ask trigger"

        result = await coordinator.dispatch_once(goal.id)

        assert result.outcome is not None and result.outcome.status == "done", result
        assert len(calls) == 1, "the goal iteration reached the provider once"
        assert "history-" not in str(calls[0]), "a goal sends fresh context"
        assert "Repair fixture" in str(calls[0])
        rows = store.messages_for_session(session.id)
        assert [m.id for m in rows if m.status == "failed"] == []
        assert not any(
            "compaction threshold" in m.content
            for m in rows
            if m.role is ConsoleMessageRole.SYSTEM
        )
        assert store.preparation_for_session(session.id) is None
        assert stores[0].goal_runs.get(goal.id).pause_reason is None
    finally:
        await gateway.aclose()
