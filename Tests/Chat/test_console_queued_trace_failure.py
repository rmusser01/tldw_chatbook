"""TASK-49400: a queued turn whose trace record fails must not lock its chat.

The turn is saved before its trace record is written. When that write failed,
the turn was marked failed only in memory: SQLite still listed it as the chat's
active dispatch, so every later send in the chat was refused.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from Tests.Chat.test_console_chat_start import _native_start_rig
from Tests.Chat.test_console_first_send_atomicity import _controller
from Tests.Chat.test_console_prompt_mixin_retry import capture_mode
from Tests.Chat.test_console_recovery_canvas_owner import (
    _actions,
    _canvas_console,
    _reply,
    _retry,
    _saved,
    _send,
    _tool,
)
from Tests.Chat.test_console_trace_first_send_atomicity import (
    _fail_trace_request_once,
    _force_capture_on,
)
from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleRunState,
    ConsoleRunStatus,
    ConsoleSubmissionOrigin,
)
from tldw_chatbook.Chat.console_message_actions import ConsoleMessageActionService
from tldw_chatbook.Chat.console_prompt_queue import QueueMutationStatus
from tldw_chatbook.Chat.console_prompt_queue_coordinator import _PromptChain
from tldw_chatbook.Chat.console_turn_resend import resend_turn

pytestmark = pytest.mark.bootstrap_profile

_SESSION = "session-1"
_FAILED_COPY = "Accepted turn failed before provider dispatch."


def _submit_queued_through(controller: Any) -> Any:
    """What the app gives the queue to send its messages with."""

    async def submit_queued(prompt: Any, **kwargs: Any) -> ConsoleSubmitResult:
        return await controller.submit_draft(
            getattr(prompt, "text", prompt),
            session_id=kwargs["session_id"],
            origin=ConsoleSubmissionOrigin.QUEUED,
            queue_entry_id=kwargs["entry_id"],
            queue_authorization=kwargs["authorization"],
        )

    return submit_queued


def _console(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build a Capture-On Console whose provider answers every send."""
    db, store, controller, _gateway = _controller(tmp_path)
    _force_capture_on(monkeypatch)

    async def stream(**kwargs: Any) -> ConsoleSubmitResult:
        await kwargs["before_provider_dispatch"]()
        store.append_stream_chunk(kwargs["assistant_message_id"], "reply")
        store.mark_message_complete(kwargs["assistant_message_id"])
        controller._set_run_state(
            ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=_SESSION
        )
        return ConsoleSubmitResult(
            True, True, terminal_status=ConsoleRunStatus.COMPLETED
        )

    monkeypatch.setattr(controller, "_stream_assistant_response", stream)
    controller.prompt_queue_coordinator._submit_queued = _submit_queued_through(
        controller
    )
    return db, store, controller


async def _send_then_fail_the_queued_follow_up(
    store: Any,
    controller: Any,
    monkeypatch: pytest.MonkeyPatch,
    queue: tuple[str, ...] = ("second",),
    leave_chat: bool = False,
) -> None:
    """Send "first"; queue ``queue`` behind it and fail its first trace record.

    ``leave_chat`` opens another chat while the first reply is being written.
    """
    append = controller.prompt_history.append
    restore: list[Any] = []

    async def queue_once_accepted(text: str) -> None:
        await append(text)
        if restore:
            return
        restore.append(
            _fail_trace_request_once(
                "missing_repository", store=store, monkeypatch=monkeypatch
            )
        )
        for follow_up in queue:
            queued = await controller.queue_prompt(
                _SESSION, text=follow_up, expected_revision=_queue_revision(controller)
            )
            assert queued.status is QueueMutationStatus.APPLIED
        if leave_chat:
            store.create_session()

    monkeypatch.setattr(controller.prompt_history, "append", queue_once_accepted)
    await controller.run_prompt_chain("first", session_id=_SESSION)
    restore[0]()


def _queue_revision(controller: Any) -> int:
    return controller.prompt_queue_registry.snapshot(_SESSION).revision


def _count(db: Any, table: str) -> int:
    return db.get_connection().execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _last_reply(store: Any) -> Any:
    return store.messages_for_session(_SESSION)[-1]


@pytest.mark.asyncio
async def test_a_failed_queued_turn_is_closed_and_the_next_send_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)

    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.FAILED
    assert _count(db, "console_dispatch_checkpoints") == 0
    reply = _last_reply(store)
    assert (reply.status, reply.content) == ("failed", _FAILED_COPY)
    saved = (
        db.get_connection()
        .execute(
            "SELECT content, assistant_generation_state FROM messages WHERE id = ?",
            (reply.persisted_message_id,),
        )
        .fetchone()
    )
    assert tuple(saved) == (_FAILED_COPY, "failed")
    # A background chat's failure notice names this reply, not the one before it.
    assert controller._ordinary_outcome_assistant_ids[_SESSION] == reply.id

    third = await controller.run_prompt_chain("third", session_id=_SESSION)

    assert third.accepted is True, third.visible_copy
    assert third.terminal_status is ConsoleRunStatus.COMPLETED
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
async def test_a_message_waiting_behind_the_failed_turn_is_sent_after_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    await _send_then_fail_the_queued_follow_up(
        store, controller, monkeypatch, queue=("second", "third")
    )
    assert _count(db, "console_dispatch_checkpoints") == 0

    await controller.resume_prompt_queue(_SESSION)

    user, reply = store.messages_for_session(_SESSION)[-2:]
    assert (user.content, reply.content) == ("third", "reply")
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["closing_write", "showing_the_reply"])
async def test_a_failed_queued_turn_that_cannot_be_closed_offers_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """The closing write can fail for the same reason the trace record did."""
    db, store, controller = _console(tmp_path, monkeypatch)
    refused: list[bool] = []

    if fault == "closing_write":
        refused = _refuse_the_closing_write_once(
            store.persistence.console_dispatch_repository, monkeypatch
        )
    else:
        show = store._hydrate_durable_turn_owner_messages

        def refuse_the_second_turn(session_id: str, commit: Any, **kwargs: Any) -> Any:
            if store.get_message(commit.user_message_id).content == "second":
                refused.append(True)
                raise RuntimeError("Committed USER owner changed sessions.")
            return show(session_id, commit, **kwargs)

        monkeypatch.setattr(
            store, "_hydrate_durable_turn_owner_messages", refuse_the_second_turn
        )

    await _send_then_fail_the_queued_follow_up(store, controller, monkeypatch)

    assert refused
    assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
    assert store.dispatch_recovery_for_presentation(_SESSION) is not None

    discarded = await controller.discard_dispatch_recovery(_SESSION)

    assert discarded.accepted is True, discarded.visible_copy
    assert _count(db, "console_dispatch_checkpoints") == 0
    third = await controller.run_prompt_chain("third", session_id=_SESSION)
    assert third.accepted is True, third.visible_copy


async def _fail_a_queued_send(
    store: Any,
    controller: Any,
    monkeypatch: pytest.MonkeyPatch,
    session_id: str = _SESSION,
) -> None:
    """Queue one message by hand and fail its trace record."""
    restore = _fail_trace_request_once(
        "missing_repository", store=store, monkeypatch=monkeypatch
    )
    # The app opens a queue only behind an accepted send; open it by hand so
    # that the queued turn can be the chat's first.
    coordinator = controller.prompt_queue_coordinator
    begun = coordinator.registry.begin_chain(
        session_id, context_epoch=0, expected_revision=0
    )
    coordinator.registry.admit(
        session_id, text="first", expected_revision=begun.snapshot.revision
    )
    coordinator._chains[session_id] = _PromptChain()
    controller._set_run_state(
        ConsoleRunState(ConsoleRunStatus.COMPLETED), session_id=session_id
    )

    await coordinator._drain_waiting(session_id, ConsoleRunStatus.COMPLETED)
    restore()


@pytest.mark.asyncio
async def test_a_failed_queued_first_send_keeps_the_chat_it_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session learns the saved chat's ID, so the next send stays in it."""
    db, store, controller = _console(tmp_path, monkeypatch)

    await _fail_a_queued_send(store, controller, monkeypatch)

    saved = db.get_connection().execute("SELECT id FROM conversations").fetchall()
    assert [row[0] for row in saved] == [store.sessions()[0].persisted_conversation_id]
    second = await controller.run_prompt_chain("second", session_id=_SESSION)
    assert second.accepted is True, second.visible_copy
    assert _count(db, "conversations") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("id_published", [True, False])
async def test_a_failed_first_send_still_ends_when_its_chat_id_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_published: bool
) -> None:
    db, store, controller = _console(tmp_path, monkeypatch)

    def fail_identity(session_id: str, commit: Any) -> None:
        if id_published:
            store.publish_committed_identity(session_id, commit.identity)
        raise RuntimeError("Durable Console Library policy is unavailable.")

    monkeypatch.setattr(store, "publish_durable_turn_identity", fail_identity)

    await _fail_a_queued_send(store, controller, monkeypatch)

    if not id_published:  # Then only its recovery card can close it.
        assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.BLOCKED
        discarded = await controller.discard_dispatch_recovery(_SESSION)
        assert discarded.accepted is True, discarded.visible_copy
    else:
        assert controller.run_state_for(_SESSION).status is ConsoleRunStatus.FAILED
    assert _count(db, "console_dispatch_checkpoints") == 0


@pytest.mark.asyncio
async def test_a_failed_agent_started_turn_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat an agent starts ends its failed turn on the same exit."""
    (
        controller,
        store,
        runs,
        _source,
        target,
        _chain,
        request,
    ) = await _native_start_rig(tmp_path)
    _force_capture_on(monkeypatch)
    _fail_trace_request_once("missing_repository", store=store, monkeypatch=monkeypatch)
    try:
        await controller._chat_start.start(request)
        await asyncio.gather(*controller._chat_start.tasks())

        reply = store.messages_for_session(target.id)[-1]
        assert (reply.status, reply.content) == ("failed", _FAILED_COPY)
        assert _count(store.persistence.db, "console_dispatch_checkpoints") == 0
    finally:
        await controller.shutdown()
        runs.close()


def _refuse_the_closing_write_once(
    repository: Any, monkeypatch: pytest.MonkeyPatch
) -> list[bool]:
    """Fail the first write that closes a turn as failed; return what it refused."""
    refused: list[bool] = []
    settle = repository.settle_with_assistant

    def refuse_once(settlement: Any) -> Any:
        if settlement.terminal_state == "failed" and not refused:
            refused.append(True)
            raise RuntimeError("database is locked")
        return settle(settlement)

    monkeypatch.setattr(repository, "settle_with_assistant", refuse_once)
    return refused


@pytest.mark.asyncio
async def test_retry_response_sends_an_agent_started_turn_that_could_not_be_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TASK-49873: a turn an agent starts is committed and retried the same way."""
    (
        controller,
        store,
        runs,
        _source,
        target,
        _chain,
        request,
    ) = await _native_start_rig(tmp_path)
    _force_capture_on(monkeypatch)
    restore = _fail_trace_request_once(
        "missing_repository", store=store, monkeypatch=monkeypatch
    )
    refused = _refuse_the_closing_write_once(
        store.persistence.console_dispatch_repository, monkeypatch
    )
    try:
        await controller._chat_start.start(request)
        await asyncio.gather(*controller._chat_start.tasks())
        assert refused
        restore()
        owner = store.messages_for_session(target.id)[-1].persisted_message_id

        # This rig's provider cannot be captured, so the retry goes out with
        # Capture off; the queued cases below cover a captured one.
        result = await controller.retry_dispatch_recovery(target.id)

        assert result.accepted, result.visible_copy
        reply = store.messages_for_session(target.id)[-1]
        assert (reply.status, reply.content) == ("complete", "target answer")
        assert reply.persisted_message_id == owner
        assert store.dispatch_recovery_for_presentation(target.id) is None
        assert _count(store.persistence.db, "console_dispatch_checkpoints") == 0
    finally:
        await controller.shutdown()
        runs.close()


async def _queue_a_turn_that_fails_unsent(
    app: Any, monkeypatch: pytest.MonkeyPatch, *, closing_write_fails: bool
) -> None:
    """Send a queued message whose trace record, and maybe closing write, fails once."""
    refused = (
        _refuse_the_closing_write_once(app.repository, monkeypatch)
        if closing_write_fails
        else []
    )
    monkeypatch.setattr(
        app.controller.prompt_queue_coordinator,
        "_submit_queued",
        _submit_queued_through(app.controller),
    )
    await _fail_a_queued_send(app.store, app.controller, monkeypatch, app.session.id)
    assert bool(refused) is closing_write_fails


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("canvas", [True, False], ids=["canvas", "no-canvas"])
@pytest.mark.parametrize("earlier_messages", [0, 1])
async def test_retry_response_sends_a_queued_turn_that_could_not_be_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    canvas: bool,
    earlier_messages: int,
) -> None:
    """The card's other way on: the real stream sends it and saves its reply.

    The turn failed before its stream started, so only the database knew which
    mix-in attempt its reply belonged to, and every retry was refused with
    "Mix-in attempt could not be saved; response was not sent."
    """
    async with _canvas_console(tmp_path, monkeypatch, capture=True) as app:
        if not canvas:
            monkeypatch.setattr(app.controller, "_canvas_enabled_reader", lambda: False)
        _force_capture_on(monkeypatch)
        for _message in range(earlier_messages):
            assert (await _send(app, "Hello")).accepted
        await _queue_a_turn_that_fails_unsent(
            app, monkeypatch, closing_write_fails=True
        )
        assert _actions(app) == ["Retry response", "Discard"]
        assert len(app.sent) == earlier_messages
        owner = _reply(app).persisted_message_id

        if canvas:
            app.replies = [_tool("canvas_create", title="Made", html="<p>made</p>")]
        result = await _retry(app)

        assert result.accepted, result.visible_copy
        assert len(app.sent) == earlier_messages + 1 + canvas
        reply = _reply(app)
        assert (reply.status, reply.content) == ("complete", f"Reply {len(app.sent)}")
        assert _actions(app) is None
        assert _count(app.db, "console_dispatch_checkpoints") == 0
        assert reply.persisted_message_id == owner
        saved = app.db.get_message_by_id(owner)
        assert (saved["content"], saved["assistant_generation_state"]) == (
            reply.content,
            "complete",
        )
        assert [row[:2] for row in _saved(app)] == [("Made", 1)] * canvas

        requests = len(app.sent)
        assert (await _send(app, "Thanks")).accepted
        assert len(app.sent) == requests + 1
        assert (_reply(app).status, _reply(app).content) == (
            "complete",
            f"Reply {requests + 1}",
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_retry_response_sends_when_the_chat_never_learned_its_saved_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a chat cannot look a saved attempt up, so the retry must not need one."""
    async with _canvas_console(tmp_path, monkeypatch, capture=True) as app:
        _force_capture_on(monkeypatch)

        def fail_identity(session_id: str, identity: Any) -> None:
            raise RuntimeError("The saved id was not published.")

        monkeypatch.setattr(app.store, "publish_committed_identity", fail_identity)
        await _queue_a_turn_that_fails_unsent(
            app, monkeypatch, closing_write_fails=False
        )
        assert app.store.sessions()[0].persisted_conversation_id is None
        assert _actions(app) == ["Retry response", "Discard"]

        # With Capture on, this chat's trace record stops the retry instead.
        capture_mode(monkeypatch, False)
        result = await _retry(app)

        assert result.accepted, result.visible_copy
        assert (_reply(app).status, _reply(app).content) == ("complete", "Reply 1")
        assert _actions(app) is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers")
@pytest.mark.parametrize("action", ["retry", "resend"])
async def test_a_failed_queued_reply_can_be_retried_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """When the turn is closed as failed, its reply offers Retry, and that sends.

    So does Resend on the turn's message, which retries the same reply.

    The Retry was refused for the same reason as the card's, and the reply
    offered "Regenerate with current mix-ins" in its place until a restart.
    """
    async with _canvas_console(tmp_path, monkeypatch, capture=True) as app:
        _force_capture_on(monkeypatch)
        await _queue_a_turn_that_fails_unsent(
            app, monkeypatch, closing_write_fails=False
        )
        failed = _reply(app)
        assert (failed.status, _actions(app)) == ("failed", None)
        offered = ConsoleMessageActionService().available_actions(failed)
        assert {"Retry"} == {
            row.label for row in offered if row.action_id in {"retry", "regenerate"}
        }

        if action == "retry":
            result = await app.controller.retry_message(failed.id)
        else:
            user = app.store.messages_for_session(app.session.id)[-2]
            result = await resend_turn(app.controller, user.id)

        assert result.accepted, result.visible_copy
        assert (_reply(app).status, _reply(app).content) == ("complete", "Reply 1")
        saved = app.db.get_message_by_id(failed.persisted_message_id)
        assert (saved["content"], saved["assistant_generation_state"]) == (
            "Reply 1",
            "complete",
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("shut_down_console_controllers")
async def test_resend_after_discard_follows_the_discarded_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card's Discard, then Resend, in one session: the new attempt names the old.

    A restart always did this. Without one, the discarded attempt was unknown.
    """
    async with _canvas_console(tmp_path, monkeypatch, capture=True) as app:
        _force_capture_on(monkeypatch)
        await _queue_a_turn_that_fails_unsent(
            app, monkeypatch, closing_write_fails=True
        )
        discarded = await app.controller.discard_dispatch_recovery(app.session.id)
        assert discarded.accepted, discarded.visible_copy
        user = app.store.messages_for_session(app.session.id)[-2]

        result = await resend_turn(app.controller, user.id)

        assert result.accepted, result.visible_copy
        assert (_reply(app).status, _reply(app).content) == ("complete", "Reply 1")
        first, second = (
            app.db.get_connection()
            .execute(
                "SELECT attempt_id, retry_of_attempt_id, replaces_attempt_id "
                "FROM console_prompt_mixin_attempts ORDER BY rowid"
            )
            .fetchall()
        )
        assert tuple(first)[1:] == (None, None)
        assert tuple(second)[1:] == (first[0], first[0])


@pytest.mark.unit
def test_known_recovery_refcount_and_cleanup() -> None:
    """Batch 5 (#4490): nested known_recovery uses a refcount and cleans up on remove/shutdown."""
    from types import SimpleNamespace
    from tldw_chatbook.Chat.console_chat_models import ConsoleRunStatus
    from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
        ConsolePromptQueueCoordinator,
        ConsolePromptQueueRegistry,
        known_recovery,
    )

    coordinator = ConsolePromptQueueCoordinator(
        registry=ConsolePromptQueueRegistry(),
        context_epoch=lambda _sid: 0,
        run_status=lambda _sid: ConsoleRunStatus.IDLE,
        submit_queued=lambda *_a, **_k: None,
    )
    ctrl = SimpleNamespace(prompt_queue_coordinator=coordinator)
    with known_recovery(ctrl, "s1"):
        assert "s1" in coordinator.known_recoveries
        with known_recovery(ctrl, "s1"):
            assert coordinator.known_recoveries["s1"] == 2
        assert "s1" in coordinator.known_recoveries
        assert coordinator.known_recoveries["s1"] == 1
    assert "s1" not in coordinator.known_recoveries

    coordinator.known_recoveries["s2"] = 1
    coordinator.announced_recoveries["s2"] = "m1"
    coordinator.remove_session("s2")
    assert "s2" not in coordinator.known_recoveries
    assert "s2" not in coordinator.announced_recoveries

    coordinator.known_recoveries["s3"] = 1
    coordinator.announced_recoveries["s3"] = "m2"
    coordinator.shutdown()
    assert not coordinator.known_recoveries
    assert not coordinator.announced_recoveries


@pytest.mark.unit
def test_batch5_trace_and_revision_defensive_guards() -> None:
    """Batch 5 (#4527, #4640, #4605): empty/malformed inputs return safe refusal values."""
    from types import SimpleNamespace
    from tldw_chatbook.Chat.console_message_actions import held_question_is_next
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_semantic_revision import _join_file_data
    from tldw_chatbook.Chat.console_trace_rewritten_tail import (
        ForkSkillTurn,
        _fork_turn_proven,
        fork_turn_plan,
    )

    assert _join_file_data({"image_data_base64": None, "attachments": ["data_base64"]}, [None, "x"]) is None
    assert _join_file_data({"image_data_base64": None, "attachments": [{"data_base64": None}]}, [None]) is None
    assert _join_file_data({"image_data_base64": None, "attachments": []}, []) is None

    fork = ForkSkillTurn(user_message_id="u1", attempt_id="a1")
    assert fork_turn_plan(fork, prefix=0, recorded=2, descriptors=()) == (None, 0)
    assert _fork_turn_proven(
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        owner_id="o1",
        fork=fork,
        incoming=(),
        current_turn_id="u1",
        policy_id="p1",
    ) is False

    msg = SimpleNamespace(id="m1", role=ConsoleMessageRole.USER, status="complete")
    store = SimpleNamespace(
        iter_messages_newest_first=lambda _sid: [msg],
        sessions=lambda: [],
    )
    assert held_question_is_next(store, "missing-session", "m1") is False
