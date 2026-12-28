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
from Tests.Chat.test_console_first_send_atomicity import _until, _WriteLockHolder
from Tests.Chat.test_console_queued_trace_failure import _console, _queue_revision
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _force_capture_on,
    _restored_store,
)
from Tests.Chat.test_reasoning_prefill_lifecycle import supported as prefill_supported
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_trace_provenance import TraceProvenancePersistenceError
from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

_HOLD_SECONDS = 3.0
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
    #: When the write under test ended, and when another connection took the
    #: write lock and let it go (monotonic seconds).
    written: list[float] = field(default_factory=list)
    locked: list[float] = field(default_factory=list)
    released: list[float] = field(default_factory=list)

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

    def recorded(self) -> list[tuple[str, str, str]]:
        """Read each message's own record as (saved text, kind, its turn's text)."""
        with sqlite3.connect(self.path) as fresh:
            return fresh.execute(
                "SELECT said.content, row.event_kind, opened.content "
                "FROM message_trajectory_metadata AS row "
                "JOIN messages AS said ON said.id = row.message_id "
                "LEFT JOIN messages AS opened ON opened.id = row.turn_id "
                "WHERE row.event_kind IN ('user', 'assistant') ORDER BY row.seq"
            ).fetchall()

    def last_asked(self) -> str:
        """Return the ID of the last saved user message."""
        with sqlite3.connect(self.path) as fresh:
            return fresh.execute(
                "SELECT id FROM messages WHERE role = 'user' "
                "ORDER BY rowid DESC LIMIT 1"
            ).fetchone()[0]

    def record_saved(self, message_id: str | None = None) -> bool:
        """Whether a saved user message, by default the last, has its own record."""
        with sqlite3.connect(self.path) as fresh:
            return bool(
                fresh.execute(
                    "SELECT 1 FROM message_trajectory_metadata "
                    "WHERE message_id = ? AND event_kind = 'user'",
                    (message_id or self.last_asked(),),
                ).fetchall()
            )


async def _turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str) -> _Turn:
    """Build a Capture-On turn of ``origin``, not yet sent."""
    if origin == "agent":
        rig = await _native_start_rig(tmp_path)
        controller, store, runs, _source, target, _chain, request = rig
        _force_capture_on(monkeypatch)

        async def send() -> Any:
            started = await controller._chat_start.start(request)
            return started, await asyncio.gather(*controller._chat_start.tasks())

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

        async def send() -> Any:
            return await controller.run_prompt_chain("first", session_id="session-1")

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
        turn.written.append(time.monotonic())
        return turn.trace_requests[-1]

    monkeypatch.setattr(controller, "_build_durable_trace_request", observed)
    return turn


async def _longest_stall_under_lock(turn: _Turn, *, stopped: bool = False) -> float:
    """Send the turn; return the loop's longest stall while the lock was held.

    Only time under the lock counts. The reply that follows loads its tokenizer
    and its modules on the loop, which takes over 0.5 s on a busy machine.
    ``stopped`` presses Stop while the record is written, before the lock is taken.
    """
    press_stop = _stop_button(turn)

    def reach_the_lock() -> None:
        if stopped:
            press_stop()
        _lock_the_database(turn)

    beats: list[float] = []
    stop = asyncio.Event()

    async def heartbeat() -> None:
        while not stop.is_set():
            beats.append(time.monotonic())
            await asyncio.sleep(0.01)
        beats.append(time.monotonic())

    monitor = asyncio.create_task(heartbeat())
    assert await _until(lambda: beats), "the heartbeat must run before the send"
    turn.on_trace_write = reach_the_lock
    try:
        result = await turn.send()
        # A slow machine can refuse the save itself: say so, not "too slow".
        assert turn.locked, (
            f"the turn never reached its trace record: {result}, "
            f"{turn.controller.run_state_for(turn.session_id)}"
        )
        assert await _until(lambda: turn.released)
    finally:
        stop.set()
        await monitor
    assert turn.written, "the write under test never ran"
    assert turn.written[-1] >= turn.released[0], "the write never met the held lock"
    return max(
        min(end, turn.released[0]) - max(start, turn.locked[0])
        for start, end in zip(beats, beats[1:], strict=False)
    )


def _stop_button(turn: _Turn) -> Any:
    """Return a callable that presses Stop on the loop, from any other thread."""
    loop = asyncio.get_running_loop()

    async def press() -> None:
        assert turn.controller.stop_active_run() is True

    return lambda: asyncio.run_coroutine_threadsafe(press(), loop).result(timeout=20)


def _lock_the_database(turn: _Turn) -> None:
    """Hold the write lock from another connection for ``_HOLD_SECONDS``."""
    acquired = threading.Event()

    def hold() -> None:
        connection = sqlite3.connect(turn.path, timeout=5)
        try:
            connection.execute("BEGIN IMMEDIATE")
            turn.locked.append(time.monotonic())
            acquired.set()
            time.sleep(_HOLD_SECONDS)
            turn.released.append(time.monotonic())  # Before a waiter can go on.
            connection.commit()
        finally:
            connection.close()

    threading.Thread(target=hold, daemon=True).start()
    assert acquired.wait(timeout=5)


def _refuse_the_close_once(turn: _Turn, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the first write that closes a turn, as a busy database does."""
    repository = type(turn.store.persistence.console_dispatch_repository)
    settle, refused = repository.settle_with_assistant, []

    def refuse_once(owner: Any, settlement: Any) -> Any:
        if settlement.terminal_state in {"failed", "stopped"} and not refused:
            refused.append(True)
            raise RuntimeError("database is locked")
        return settle(owner, settlement)

    monkeypatch.setattr(repository, "settle_with_assistant", refuse_once)


def _script_replies(turn: _Turn, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer from here on without a provider, as ``_console`` does.

    The agent setup's own provider cannot answer a captured send.
    """
    controller, store = turn.controller, turn.store

    async def reply(**kwargs: Any) -> ConsoleSubmitResult:
        await kwargs["before_provider_dispatch"]()
        store.append_stream_chunk(kwargs["assistant_message_id"], "reply")
        store.mark_message_complete(kwargs["assistant_message_id"])
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=turn.session_id
        )
        return ConsoleSubmitResult(
            True, True, terminal_status=ConsoleRunStatus.COMPLETED
        )

    monkeypatch.setattr(controller, "_stream_assistant_response", reply)


async def _assert_the_chat_goes_on(turn: _Turn) -> None:
    """The queue holds no claim on the ended turn, and the next message is answered."""
    controller, session_id = turn.controller, turn.session_id
    assert controller.prompt_queue_registry.snapshot(session_id).claimed_count == 0
    following = await controller.run_prompt_chain("next", session_id=session_id)
    assert following.terminal_status is ConsoleRunStatus.COMPLETED, following


async def _finish(turn: _Turn) -> None:
    await turn.controller.shutdown()
    if turn.owned_runs is not None:
        turn.owned_runs.close()


@pytest.mark.parametrize("origin", ["manual", "queued", "agent"])
async def test_the_loop_keeps_running_while_the_trace_record_waits_for_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    turn = await _turn(tmp_path, monkeypatch, origin)
    try:
        stall = await _longest_stall_under_lock(turn)

        assert stall < _HOLD_SECONDS / 2, f"the event loop stood still for {stall:.2f}s"
        assert turn.trace_requests and turn.trace_requests[0] is not None
        assert turn.saved()[0] == []
        if origin != "agent":  # Its scripted gateway answers no Capture-On call.
            assert (
                turn.controller.run_state_for(turn.session_id).status
                is ConsoleRunStatus.COMPLETED
            )
    finally:
        await _finish(turn)


@pytest.mark.parametrize(
    ("origin", "stopped"),
    [
        ("queued", False),
        ("agent", False),
        ("manual", True),
        ("queued", True),
        ("agent", True),
    ],
)
async def test_the_loop_keeps_running_while_an_unrecorded_turn_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, stopped: bool
) -> None:
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    store, loop_thread = turn.store, threading.get_ident()
    settle, write_rows = store.settle_accepted_durable_turn, store.write_trajectory_rows
    recorded_on: dict[str, int] = {}

    def timed_settle(*args: Any, **kwargs: Any) -> bool:
        try:
            return settle(*args, **kwargs)
        finally:
            turn.written.append(time.monotonic())

    def observed_rows(rows: Any) -> bool:
        recorded_on.update({row.message_id: threading.get_ident() for row in rows})
        return write_rows(rows)

    monkeypatch.setattr(store, "settle_accepted_durable_turn", timed_settle)
    monkeypatch.setattr(store, "write_trajectory_rows", observed_rows)
    try:
        if stopped:
            store.switch_session(turn.session_id)
        stall = await _longest_stall_under_lock(turn, stopped=stopped)

        assert stall < _HOLD_SECONDS / 2, f"the event loop stood still for {stall:.2f}s"
        assert turn.saved() == (
            [],
            ("stopped", "Response stopped.")
            if stopped
            else ("failed", "Accepted turn failed before provider dispatch."),
        )
        # The message's own record needs the lock too, once the turn is closed.
        assert await _until(turn.record_saved), "the message's own record was dropped"
        assert recorded_on[turn.last_asked()] != loop_thread
    finally:
        await _finish(turn)


@pytest.mark.parametrize("origin", ["queued", "agent"])
async def test_a_closed_turn_does_not_keep_its_chat_waiting_for_its_own_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    """The record is best effort and can wait for the lock ten times over."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    loop_thread, write_rows = threading.get_ident(), store.write_trajectory_rows
    waiting, release = threading.Event(), threading.Event()

    def held_off_the_loop(rows: Any) -> bool:
        if threading.get_ident() != loop_thread:
            waiting.set()
            release.wait(timeout=20)
        return write_rows(rows)

    monkeypatch.setattr(store, "write_trajectory_rows", held_off_the_loop)
    try:
        await asyncio.wait_for(turn.send(), 20)
        assert await _until(waiting.is_set)
        failed = turn.last_asked()
        assert controller.run_state_for(session_id).status is ConsoleRunStatus.FAILED
        assert controller._ordinary_native_commits == {}

        following = await asyncio.wait_for(
            controller.run_prompt_chain("next", session_id=session_id), 20
        )

        assert following.accepted is True, following.visible_copy
        assert turn.record_saved(failed) is False
        assert controller._maintenance_background, "a backup would not wait for it"
        release.set()
        assert await _until(lambda: turn.record_saved(failed))
    finally:
        release.set()
        await _finish(turn)


async def test_an_agent_start_that_gets_no_owner_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its continuation is kept only once something owns the turn's end."""
    turn = await _turn(tmp_path, monkeypatch, "agent")
    refused: list[bool] = []

    def refuse(*_args: Any) -> None:
        refused.append(True)
        raise RuntimeError("Durable native commit owner changed.")

    monkeypatch.setattr(turn.controller, "_register_ordinary_native_commit", refuse)
    try:
        await turn.send()

        assert refused
        assert turn.controller._durable_postcommit_continuations == {}
    finally:
        await _finish(turn)


@pytest.mark.parametrize("stopped", [False, True], ids=["failed", "stopped"])
@pytest.mark.parametrize("origin", ["queued", "agent"])
async def test_a_reply_retried_after_a_refused_close_is_recorded_in_its_own_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, stopped: bool
) -> None:
    """Retry must work, and its message must open the turn it could not close."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    _script_replies(turn, monkeypatch)
    if stopped:
        store.switch_session(session_id)
        turn.on_trace_write = _stop_button(turn)
    _refuse_the_close_once(turn, monkeypatch)
    try:
        await turn.send()
        assert store.dispatch_recovery_for_presentation(session_id) is not None
        assert controller.run_state_for(session_id).status is ConsoleRunStatus.BLOCKED

        retried = await controller.retry_dispatch_recovery(session_id)

        assert retried.accepted is True, retried.visible_copy
        assert retried.terminal_status is ConsoleRunStatus.COMPLETED, retried
        assert store.dispatch_recovery_for_presentation(session_id) is None
        # The scripted provider skips the finish that writes a reply's record.
        store.record_trajectory_timing(
            store.messages_for_session(session_id)[-1].id,
            completed_at=time.time(),
            flush=True,
        )
        assert await _until(turn.record_saved), "the message's own record was dropped"
        records = turn.recorded()[-2:]
        asked = next(text for text, kind, _opened in records if kind == "user")
        assert sorted((kind, opened) for _text, kind, opened in records) == [
            ("assistant", asked),
            ("user", asked),
        ]
        await _assert_the_chat_goes_on(turn)
    finally:
        await _finish(turn)


@pytest.mark.parametrize("origin", ["queued", "agent"])
async def test_a_stopped_turn_that_cannot_be_shown_does_not_lock_its_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    """Its queue must let go of it, whether it is closed or left to its card."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    _script_replies(turn, monkeypatch)
    store.switch_session(session_id)
    press_stop, publish = _stop_button(turn), store.publish_durable_turn_owners
    refusals: list[str] = []

    def stop_then_refuse() -> None:
        press_stop()
        refusals.append("database is locked")

    def refuse_once(*args: Any, **kwargs: Any) -> Any:
        if refusals:
            raise RuntimeError(refusals.pop())
        return publish(*args, **kwargs)

    turn.on_trace_write = stop_then_refuse
    monkeypatch.setattr(store, "publish_durable_turn_owners", refuse_once)
    try:
        await turn.send()
        assert turn.locked == [] and refusals == []
        if store.dispatch_recovery_for_presentation(session_id) is not None:
            discarded = await controller.discard_dispatch_recovery(session_id)
            assert discarded.accepted is True, discarded.visible_copy

        assert turn.saved()[0] == []
        await _assert_the_chat_goes_on(turn)
    finally:
        await _finish(turn)


@pytest.mark.parametrize(
    ("origin", "trace_fails"),
    [("manual", False), ("manual", True), ("queued", False), ("queued", True)],
)
async def test_a_stopped_turn_gives_back_the_prefill_it_never_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, trace_fails: bool
) -> None:
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = trace_fails
    controller, store, session_id = turn.controller, turn.store, turn.session_id
    store.switch_session(session_id)
    monkeypatch.setattr(
        controller.provider_gateway,
        "resolve_reasoning_prefill",
        prefill_supported,
        raising=False,
    )
    # That provider needs an address and takes no tools.
    controller.base_url = "http://127.0.0.1:9099"
    controller._agent_runtime_enabled = False
    prefill = store.reasoning_prefill_state(session_id)
    append, press_stop = controller.prompt_history.append, _stop_button(turn)
    leased: list[bool] = []

    async def set_before_the_follow_up(text: str) -> None:
        if text == "first":
            prefill.set_next(PrefillValue(text="Once"))
        await append(text)

    def stop() -> None:
        leased.append(prefill.inspect()["next_leased"])
        press_stop()

    if origin == "manual":
        prefill.set_next(PrefillValue(text="Once"))
    else:
        monkeypatch.setattr(
            controller.prompt_history, "append", set_before_the_follow_up
        )
        # The shared setup's own submitter leaves the prefill out.
        coordinator = controller.prompt_queue_coordinator
        monkeypatch.setattr(
            coordinator, "_submit_queued", controller._submit_queued_entry
        )
    turn.on_trace_write = stop
    try:
        result = await turn.send()

        assert leased == [True], result
        assert turn.saved() == ([], ("stopped", "Response stopped."))
        state = prefill.inspect()
        assert (state["reservation_count"], state["next_leased"]) == (0, False)
        assert state["next_enabled"] is True
    finally:
        await _finish(turn)


_WRITES = [
    ("manual", "record"),
    ("queued", "record"),
    ("agent", "record"),
    ("queued", "closing"),
    ("agent", "closing"),
]


@pytest.mark.parametrize(("origin", "write"), _WRITES)
async def test_a_quit_does_not_wait_for_the_record_of_a_turn_it_could_not_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str, write: str
) -> None:
    """The record would wait ten times more for the lock that refused the close."""
    turn = await _turn(tmp_path, monkeypatch, origin)
    turn.trace_fails = True
    controller, store = turn.controller, turn.store
    waiting, go_on = threading.Event(), threading.Event()
    write_rows, attempted = store.write_trajectory_rows, []

    def wait_here() -> None:
        waiting.set()
        go_on.wait(timeout=20)

    def refused_close(*_args: Any, **_kwargs: Any) -> bool:
        if write == "closing":
            wait_here()
        raise RuntimeError("database is locked")

    def observed_rows(rows: Any) -> bool:
        attempted.extend(row.message_id for row in rows)
        return write_rows(rows)

    if write == "record":
        turn.on_trace_write = wait_here
    monkeypatch.setattr(store, "settle_accepted_durable_turn", refused_close)
    monkeypatch.setattr(store, "write_trajectory_rows", observed_rows)
    send = asyncio.create_task(turn.send())
    try:
        assert await _until(waiting.is_set)
        controller.begin_shutdown()
        go_on.set()
        await asyncio.wait_for(asyncio.gather(send, return_exceptions=True), 20)

        assert turn.saved()[0] == ["accepted"]
        assert turn.last_asked() not in attempted
    finally:
        go_on.set()
        await asyncio.gather(send, return_exceptions=True)
        await _finish(turn)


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
        if write == "closing":
            assert await _until(turn.record_saved), "the message's record was dropped"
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


@pytest.mark.parametrize("action", ["stop", "signal", "cancel"])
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
        elif action == "signal":  # Noted on the turn's owner, its task left alone.
            controller.signal_stop(session_id=session_id)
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


@pytest.mark.parametrize(("origin", "write"), [*_WRITES, ("manual", "closing")])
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

    stopped = (origin, write) == ("manual", "closing")  # Else its card is offered.
    if write == "closing":
        turn.on_trace_write = _stop_button(turn) if stopped else lambda: None
        turn.trace_fails = True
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
            ended = "stopped" if stopped else "failed"
            assert (checkpoints, state, offered) == ([], ended, None)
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
