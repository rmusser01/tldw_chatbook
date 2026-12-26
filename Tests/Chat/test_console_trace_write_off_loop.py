"""TASK-49401: a send's trace record must not stall the Console.

The record is written after the turn is saved, and it needs the database's
write lock. So does closing a queued or agent-started turn whose record could
not be written. Both waited for that lock on the event loop, so the whole UI
stood still while another connection wrote.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from Tests.Chat.console_controller_factory import bind_runtime_app
from Tests.Chat.test_console_chat_start import _native_start_rig
from Tests.Chat.test_console_durable_commit_offload import _hold_write_lock
from Tests.Chat.test_console_first_send_atomicity import _until, _WriteLockHolder
from Tests.Chat.test_console_queued_trace_failure import _console, _queue_revision
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _force_capture_on,
    _restored_store,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_trace_provenance import TraceProvenancePersistenceError

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_HOLD_SECONDS = 2.0
_ORIGINS = {
    "manual": ConsoleSubmissionOrigin.MANUAL,
    "queued": ConsoleSubmissionOrigin.QUEUED,
    "agent": ConsoleSubmissionOrigin.AGENT_CHAT_START,
}


@dataclass
class _Turn:
    """One turn, from the moment its trace record is about to be written."""

    controller: Any
    store: Any
    session_id: str
    send: Any
    owned_runs: Any = None
    #: Runs as the turn's trace record is written, on whichever thread writes.
    on_trace_write: Any = None
    trace_fails: bool = False
    trace_requests: list[Any] = field(default_factory=list)

    @property
    def db(self) -> Any:
        return self.store.persistence.db

    @property
    def path(self) -> Path:
        return Path(self.db.db_path_str)

    def conversation_id(self) -> str:
        with sqlite3.connect(self.path) as fresh:
            return fresh.execute(
                "SELECT conversation_id FROM messages ORDER BY rowid DESC LIMIT 1"
            ).fetchone()[0]

    def saved(self) -> tuple[list[str], tuple[str, str]]:
        """Read the open checkpoints and the last reply from a new connection."""
        with sqlite3.connect(self.path) as fresh:
            checkpoints = fresh.execute(
                "SELECT state FROM console_dispatch_checkpoints"
            ).fetchall()
            reply = fresh.execute(
                "SELECT assistant_generation_state, content FROM messages "
                "WHERE role = 'assistant' ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        return [row[0] for row in checkpoints], tuple(reply)


async def _turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str) -> _Turn:
    """Build a Capture-On turn of ``origin``, not yet sent."""
    if origin == "agent":
        rig = await _native_start_rig(tmp_path)
        controller, store, runs, _source, target, _chain, request = rig
        _force_capture_on(monkeypatch)

        async def send() -> None:
            await controller._chat_start.start(request)
            await asyncio.gather(*controller._chat_start.tasks())

        turn = _Turn(controller, store, target.id, send, runs)
    else:
        _db, store, controller = _console(tmp_path, monkeypatch)
        append = controller.prompt_history.append
        queued: list[Any] = []

        async def queue_once_accepted(text: str) -> None:
            await append(text)
            if origin == "queued" and not queued:
                queued.append(
                    await controller.queue_prompt(
                        "session-1",
                        text="second",
                        expected_revision=_queue_revision(controller),
                    )
                )
                assert queued[0].status is QueueMutationStatus.APPLIED

        monkeypatch.setattr(controller.prompt_history, "append", queue_once_accepted)

        async def send() -> None:
            await controller.run_prompt_chain("first", session_id="session-1")

        turn = _Turn(controller, store, "session-1", send)

    build = controller._build_durable_trace_request

    def observed(**kwargs: Any) -> Any:
        if kwargs["preparation"].origin != _ORIGINS[origin].value:
            return build(**kwargs)
        if turn.on_trace_write is not None:
            turn.on_trace_write()
        if turn.trace_fails:
            raise TraceProvenancePersistenceError()
        turn.trace_requests.append(build(**kwargs))
        return turn.trace_requests[-1]

    monkeypatch.setattr(controller, "_build_durable_trace_request", observed)
    return turn


async def _longest_stall(turn: _Turn) -> tuple[float, float]:
    """Send the turn; return the loop's longest stall under the lock and the send's time.

    Only time under the lock counts. The reply that follows loads its tokenizer
    and its modules on the loop, which takes over 0.5 s on a busy machine.
    """
    beats: list[float] = []
    locked: list[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        while not stop.is_set():
            beats.append(time.monotonic())
            await asyncio.sleep(0.01)
        beats.append(time.monotonic())

    monitor = asyncio.create_task(heartbeat())
    assert await _until(lambda: beats), "the heartbeat must run before the send"
    original = turn.on_trace_write

    def timed() -> None:
        original()
        locked.append(time.monotonic())

    turn.on_trace_write = timed
    started = time.monotonic()
    try:
        await turn.send()
    finally:
        stop.set()
        await monitor
    elapsed = time.monotonic() - started
    assert locked, "the turn never reached its trace record"
    released = locked[0] + _HOLD_SECONDS
    stall = max(
        min(end, released) - max(start, locked[0])
        for start, end in zip(beats, beats[1:], strict=False)
    )
    return stall, elapsed


def _lock_the_database(turn: _Turn, holders: list[threading.Thread]) -> None:
    """Take the write lock from another connection for ``_HOLD_SECONDS``."""
    acquired = threading.Event()
    holders.append(
        threading.Thread(
            target=_hold_write_lock,
            args=(str(turn.path), _HOLD_SECONDS, acquired),
            daemon=True,
        )
    )
    holders[-1].start()
    assert acquired.wait(timeout=5)


async def _finish(turn: _Turn) -> None:
    await turn.controller.shutdown()
    if turn.owned_runs is not None:
        turn.owned_runs.close()


@pytest.mark.parametrize("origin", ["manual", "queued", "agent"])
async def test_the_loop_keeps_running_while_the_trace_record_waits_for_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    turn = await _turn(tmp_path, monkeypatch, origin)
    holders: list[threading.Thread] = []
    turn.on_trace_write = lambda: _lock_the_database(turn, holders)
    try:
        stall, elapsed = await _longest_stall(turn)

        assert elapsed >= _HOLD_SECONDS * 0.9, "the write never met the held lock"
        assert stall < 0.5, f"the event loop stood still for {stall:.2f}s"
        assert turn.trace_requests and turn.trace_requests[0] is not None
        assert turn.saved()[0] == []
        if origin != "agent":  # Its scripted gateway answers no Capture-On call.
            assert (
                turn.controller.run_state_for(turn.session_id).status
                is ConsoleRunStatus.COMPLETED
            )
    finally:
        await _finish(turn)


@pytest.mark.parametrize("origin", ["queued", "agent"])
async def test_the_loop_keeps_running_while_an_unrecorded_turn_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    holders: list[threading.Thread] = []
    turn.on_trace_write = lambda: _lock_the_database(turn, holders)
    try:
        stall, elapsed = await _longest_stall(turn)

        assert elapsed >= _HOLD_SECONDS * 0.9, "the close never met the held lock"
        assert stall < 0.5, f"the event loop stood still for {stall:.2f}s"
        assert turn.saved() == (
            [],
            ("failed", "Accepted turn failed before provider dispatch."),
        )
        user = turn.store.messages_for_session(turn.session_id)[-2]
        assert (
            turn.db.get_connection()
            .execute(
                "SELECT event_kind FROM message_trajectory_metadata WHERE message_id = ?",
                (user.persisted_message_id,),
            )
            .fetchall()
        ), "the message's own trajectory record was dropped"
    finally:
        await _finish(turn)


_WRITES = [
    ("manual", "record"),
    ("queued", "record"),
    ("agent", "record"),
    ("queued", "closing"),
    ("agent", "closing"),
]


@pytest.mark.parametrize("action", ["stop", "cancel", "close", "quit"])
@pytest.mark.parametrize(("origin", "write"), _WRITES)
async def test_a_turn_ended_during_either_write_is_closed_or_offered_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
    write: str,
    action: str,
) -> None:
    """The awaits let Stop, close, quit and a cancelled caller arrive mid-write."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    runtime = ConsoleRuntime(app=None)
    if controller._agent_bridge is not None:
        runtime.set_agent_bridge(controller._agent_bridge)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    store.switch_session(session_id)
    lock = _WriteLockHolder(turn.path)
    settling, settlements = threading.Event(), []
    settle = store.settle_accepted_durable_turn

    def observed_settle(*args: Any, **kwargs: Any) -> bool:
        settlements.append(kwargs["terminal_state"])
        settling.set()
        return settle(*args, **kwargs)

    monkeypatch.setattr(store, "settle_accepted_durable_turn", observed_settle)
    writing = threading.Event()

    def hold() -> None:
        lock.__enter__()
        writing.set()

    turn.on_trace_write = hold
    turn.trace_fails = write == "closing"
    send = asyncio.create_task(turn.send())
    ending: asyncio.Task[Any] | None = None
    try:
        assert await _until((writing if write == "record" else settling).is_set)
        await asyncio.sleep(0.1)  # Let the write reach the held lock.
        if action == "stop":
            assert controller.stop_active_run() is True
        elif action == "cancel":
            start = controller._chat_start._active.get(session_id)
            (send if start is None else start.task).cancel()
        elif action == "close":
            revision = controller.lifecycle_impact(session_id=session_id).revision
            ending = asyncio.create_task(
                runtime.close_session(session_id, expected_revision=revision)
            )
        else:
            ending = asyncio.create_task(runtime.dispose())
        await asyncio.sleep(0.2)
        assert turn.saved()[0] == ["accepted"], "the turn ended before its write did"
        lock.release()
        await asyncio.wait_for(asyncio.gather(send, return_exceptions=True), 20)
        if ending is not None:
            await asyncio.wait_for(ending, 20)

        checkpoints, (state, content) = turn.saved()
        if (origin, write, action) == ("queued", "record", "quit"):
            # Quitting ends the queue first, so its claim cannot be acknowledged:
            # the turn stays open and the reopened chat offers it.
            assert (checkpoints, state, settlements) == (
                ["accepted"],
                "accepted",
                [],
            )
            reopened, reopened_id = _restored_store(turn.db, turn.conversation_id())
            offered = reopened.dispatch_recovery_for_presentation(reopened_id)
            assert offered is not None and offered.recovery_needed
            return
        assert checkpoints == [], "the turn was left open"
        assert len(settlements) == 1, settlements
        if write == "record" and action != "cancel":
            assert (state, content) == ("stopped", "Response stopped.")
        else:
            assert (state, content) == (
                "failed",
                "Accepted turn failed before provider dispatch.",
            )
        assert controller._ordinary_native_commits == {}
        assert controller._durable_postcommit_continuations == {}
        if action in {"stop", "cancel"}:
            assert store.dispatch_recovery_for_presentation(session_id) is None
            assert store.preparation_for_session(session_id) is None
            following = await controller.run_prompt_chain("next", session_id=session_id)
            assert following.accepted is True, following.visible_copy
    finally:
        lock.release()
        await asyncio.gather(
            send, *([] if ending is None else [ending]), return_exceptions=True
        )
        await runtime.dispose()
        if turn.owned_runs is not None:
            turn.owned_runs.close()


@pytest.mark.parametrize("action", ["stop", "cancel"])
@pytest.mark.parametrize("origin", ["manual", "queued", "agent"])
async def test_an_ended_turn_whose_trace_record_then_fails_shows_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, action: str
) -> None:
    """A stopped turn must not come back as a card asking to retry its record."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    store.switch_session(session_id)
    writing, fail = threading.Event(), threading.Event()

    def wait_to_fail() -> None:
        writing.set()
        fail.wait(timeout=20)

    turn.on_trace_write = wait_to_fail
    turn.trace_fails = True
    send = asyncio.create_task(turn.send())
    try:
        assert await _until(writing.is_set)
        if action == "stop":
            assert controller.stop_active_run() is True
            reply = ("stopped", "Response stopped.")
        else:
            start = controller._chat_start._active.get(session_id)
            (send if start is None else start.task).cancel()
            await asyncio.sleep(0.05)
            reply = ("failed", "Accepted turn failed before provider dispatch.")
        fail.set()
        await asyncio.wait_for(asyncio.gather(send, return_exceptions=True), 20)

        assert turn.saved() == ([], reply)
        assert store.preparation_for_session(session_id) is None
        assert store.dispatch_recovery_for_presentation(session_id) is None
        assert controller._ordinary_native_commits == {}
        assert controller._durable_postcommit_continuations == {}
    finally:
        fail.set()
        await asyncio.gather(send, return_exceptions=True)
        await _finish(turn)


@pytest.mark.parametrize(("origin", "write"), _WRITES)
async def test_a_store_that_replaced_the_turns_own_mid_write_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, write: str
) -> None:
    """The old turn ends in its own store, and nothing here still claims it."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    store.switch_session(session_id)
    writing, release = threading.Event(), threading.Event()
    settle = store.settle_accepted_durable_turn

    def wait_here() -> None:
        writing.set()
        release.wait(timeout=20)

    def held_settle(*args: Any, **kwargs: Any) -> bool:
        wait_here()
        return settle(*args, **kwargs)

    if write == "closing":
        turn.on_trace_write, turn.trace_fails = lambda: None, True
        monkeypatch.setattr(store, "settle_accepted_durable_turn", held_settle)
    else:
        turn.on_trace_write = wait_here
    successor = ConsoleChatStore()
    next_session = successor.create_session(session_id=session_id, title="Successor")
    next_session.draft = "successor draft"
    send = asyncio.create_task(turn.send())
    try:
        assert await _until(writing.is_set)
        controller.store = successor
        before = controller.run_state_for(session_id)
        release.set()
        await asyncio.wait_for(asyncio.gather(send, return_exceptions=True), 20)

        assert successor.messages_for_session(session_id) == []
        assert next_session.draft == "successor draft"
        assert next_session.persisted_conversation_id is None
        assert controller.run_state_for(session_id) == before
        assert controller._ordinary_native_commits == {}
        assert controller._durable_postcommit_continuations == {}
        checkpoints, (state, _content) = turn.saved()
        offered = store.dispatch_recovery_for_presentation(session_id)
        if write == "closing":
            assert (checkpoints, state, offered) == ([], "failed", None)
        else:
            assert (checkpoints, state) == (["accepted"], "accepted")
            assert offered is not None and offered.recovery_needed
    finally:
        release.set()
        await asyncio.gather(send, return_exceptions=True)
        controller.store = store
        await _finish(turn)


async def test_a_live_turn_is_never_offered_for_recovery_mid_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever re-reads the chat's recovery mid-write must find it live."""
    turn = await _turn(tmp_path, monkeypatch, "manual")
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    store.switch_session(session_id)
    lock, writing = _WriteLockHolder(turn.path), threading.Event()

    def hold() -> None:
        lock.__enter__()
        writing.set()

    turn.on_trace_write = hold
    first = asyncio.create_task(turn.send())
    second: asyncio.Task[Any] | None = None
    try:
        # The first turn's row is in the saved list before its chat knows it.
        assert await _until(writing.is_set)
        with pytest.raises(RuntimeError, match="still hydrating"):
            store.restore_persisted_session(
                title="again",
                workspace_id=None,
                persisted_conversation_id=turn.conversation_id(),
                all_nodes=[],
                active_leaf_persisted_id=None,
            )
        assert store.dispatch_recovery_for_session(session_id) is None
        lock.release()
        await asyncio.wait_for(first, 20)

        # A later turn must refuse what the store's branch guard would refuse.
        writing.clear()
        lock = _WriteLockHolder(turn.path)
        asked, reply = store.messages_for_session(session_id)
        second = asyncio.create_task(controller.submit_draft("again"))
        assert await _until(writing.is_set)
        for refused in (
            await controller.regenerate_message(reply.id),
            await controller.edit_and_resend_message(asked.id, "edited"),
        ):
            assert refused.accepted is False, refused.visible_copy
        assert store.dispatch_recovery_for_session(session_id) is None
        lock.release()
        assert (await asyncio.wait_for(second, 20)).accepted is True
        assert turn.saved()[0] == []
        assert controller.run_state_for(session_id).status is ConsoleRunStatus.COMPLETED
    finally:
        lock.release()
        await asyncio.gather(
            first, *([] if second is None else [second]), return_exceptions=True
        )
        await _finish(turn)
