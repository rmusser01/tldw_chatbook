"""``has_stoppable_work`` answers for each real-work branch of Stop (TASK-47790).

The Console's Stop warns "No active Console run to stop." unless
``has_stoppable_work`` reports real work, because ``stop_active_run()`` also
returns True after cancelling only session-attributed preparation reads. Each
case below drives one real-work branch of ``stop_active_run()`` on a real
controller and checks that both answer True, and that ``stop_for_user`` (the
Stop handler's decision, TASK-47817) stops without the warning. Each case is
pinned to the ``has_stoppable_work`` predicate that answers for its branch:
removing that predicate turns the case red. A branch added to
``stop_active_run()`` later has no case here until one is written for it.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_first_send_atomicity import _controller
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_pre_provider_stop import (
    has_stoppable_work,
    stop_for_user,
)


def _rules(controller, session_id, tasks):
    controller.response_rules = SimpleNamespace(
        state=lambda _sid: SimpleNamespace(phase="drafting"),
        cancel=lambda *_args: None,
    )


def _hook_review(controller, session_id, tasks):
    controller.add_pending_round(session_id, "review-1", kind="hook_review")


def _received_intents(controller, session_id, tasks):
    # A hooks runtime holding an intake its send has not accepted yet.
    controller._hooks_v2_runtime = SimpleNamespace(
        _chat_controller=controller,
        has_received_intents=lambda sid, **_kwargs: sid == session_id,
        cancel_received_intents=lambda sid=None: sid == session_id,
    )


def _library_search(controller, session_id, tasks):
    search = asyncio.ensure_future(asyncio.sleep(60))
    tasks.append(search)
    controller._library_search_tasks[session_id] = search


def _native_commit(controller, session_id, tasks):
    commit = asyncio.ensure_future(asyncio.sleep(60))
    tasks.append(commit)
    # A stand-in save owner with the fields Stop reads and sets.
    controller._ordinary_native_commits["preparation-1"] = SimpleNamespace(
        task=commit, session=SimpleNamespace(id=session_id), explicit_stop=False
    )


def _pending_continuation(controller, session_id, tasks):
    # A queued continuation this session's Stop may still seal.
    controller.prompt_queue_coordinator.pending_continuation_stop_available = (
        lambda sid: sid == session_id
    )


def _chat_start(controller, session_id, tasks):
    start = asyncio.ensure_future(asyncio.sleep(60))
    tasks.append(start)
    # A stand-in authorization with the fields Stop and its cleanup read.
    controller._chat_start._active[session_id] = SimpleNamespace(
        task=start,
        accepted=False,
        withdrawn=False,
        running=True,
        context=None,
        withdrawal_reason=None,
        request=SimpleNamespace(
            session_id=session_id, source_session_id="source-elsewhere"
        ),
    )


def _citation_repair(controller, session_id, tasks):
    # Stop's repair branch needs the reply it repairs, not a stream task.
    controller._active_citation_repair_sessions[session_id] = SimpleNamespace(
        selection_committed=False, phase="checking", cancel_reason=None
    )
    controller._active_assistant_message_ids[session_id] = "assistant-1"


def _streaming_row(controller, session_id, tasks):
    row = controller.store.append_message(
        session_id, role=ConsoleMessageRole.ASSISTANT, content="partial"
    )
    controller.store._message_or_raise(row.id).status = "streaming"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "drive",
    [
        _rules,
        _hook_review,
        _received_intents,
        _library_search,
        _native_commit,
        _pending_continuation,
        _chat_start,
        _citation_repair,
        _streaming_row,
    ],
    ids=lambda drive: drive.__name__.lstrip("_"),
)
async def test_each_real_work_branch_is_stoppable_work(tmp_path, drive):
    _db, store, controller, _gateway = _controller(tmp_path)
    session_id = store.active_session_id
    runtime = controller._hooks_v2_runtime
    tasks: list[asyncio.Future] = []
    try:
        assert not has_stoppable_work(controller, session_id)
        drive(controller, session_id, tasks)

        assert has_stoppable_work(controller, session_id)
        assert stop_for_user(controller, session_id) == (True, False)  # no warning
    finally:
        controller._hooks_v2_runtime = runtime
        controller._ordinary_native_commits.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await controller.shutdown()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_an_accepted_preparation_is_stoppable_work(tmp_path):
    """Stop cancels a live accepted submit before its stream takes over."""
    from Tests.Chat.test_console_dispatch_queue_recovery import _ephemeral_store
    from Tests.Chat.test_console_turn_preparation import _preparation_values
    from tldw_chatbook.Chat.console_turn_preparation import (
        ConsoleTurnPreparation,
        ConsoleTurnPreparationState,
    )

    # The recipe of test_console_accepted_stop_guards' "current" case.
    db, store, session_id = _ephemeral_store(tmp_path)
    controller = ConsoleChatController(
        store=store, provider_gateway=object(), agent_runtime_enabled=False
    )
    assert store.active_session_id == session_id
    assert not has_stoppable_work(controller, session_id)
    recovery = store.dispatch_recovery_for_session(session_id)
    values = _preparation_values(
        ConsoleTurnPreparationState.ACCEPTED, session_id=session_id
    )
    values.update(preparation_id=recovery.preparation_id, ephemeral=True)
    assert store.begin_preparation(ConsoleTurnPreparation(**values))
    store._dispatch_recoveries_by_session[session_id] = replace(
        recovery, runtime_active=True, recovery_needed=False
    )
    submit = asyncio.create_task(asyncio.Event().wait())
    controller._active_submit_tasks[submit] = session_id
    controller._active_submit_preparations[submit] = recovery.preparation_id
    controller._active_stream_tasks[session_id] = submit
    controller._active_assistant_message_ids[session_id] = (
        recovery.assistant_message_id
    )
    try:
        assert has_stoppable_work(controller, session_id)
        assert stop_for_user(controller, session_id) == (True, False)  # no warning
        assert submit.cancelling()
    finally:
        submit.cancel()
        await asyncio.gather(submit, return_exceptions=True)
        db.close_connection()


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_received_turn_in_the_slot_is_stoppable_work():
    """Stop seals a turn the runtime received but has not started."""
    from Tests.Chat.test_console_received_custody import _case, _retire

    runtime, store, session, request = _case()
    controller = ConsoleChatController(store=store, provider_gateway=SimpleNamespace())
    runtime._chat_controller = controller

    async def stalled(_record, **_kwargs):
        await asyncio.Event().wait()

    runtime._run_custodied_turn = stalled
    try:
        assert store.active_session_id == session.id
        assert not has_stoppable_work(controller, session.id)
        runtime.accept_turn(request)

        assert has_stoppable_work(controller, session.id)
        assert stop_for_user(controller, session.id) == (True, False)  # no warning
    finally:
        await _retire(runtime)


@pytest.mark.asyncio
async def test_an_attributed_read_alone_is_not_stoppable_work(tmp_path):
    from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read

    _db, store, controller, _gateway = _controller(tmp_path)
    session_id = store.active_session_id
    entered, release = threading.Event(), threading.Event()

    def held_read():
        entered.set()
        release.wait(10)

    read = asyncio.create_task(
        run_preparation_read(
            held_read,
            creator=controller,
            session_id=session_id,
            reads=controller._preparation_reads,
            require_current=lambda: None,
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        assert not has_stoppable_work(controller, session_id)
        # It still cancels the read, and still warns.
        assert stop_for_user(controller, session_id) == (True, True)
    finally:
        release.set()
        await asyncio.gather(read, return_exceptions=True)
        await controller.shutdown()


@pytest.mark.asyncio
async def test_a_stream_task_with_no_streaming_row_is_not_stoppable_work(tmp_path):
    """The Console warns unless Stop both acted and found work
    (``not (stopped and work)``), so leaving a stream task out of
    ``has_stoppable_work`` can only add that warning, never hide one.

    With no streaming run, streaming row or accepted preparation, Stop has no
    reply to stop: it leaves the task alone and returns False, and the user is
    warned. While Stop cancelled only a read, counting the task reported work
    and skipped the warning, though the task ran on untouched.
    """
    from tldw_chatbook.Chat.console_preparation_reads import run_preparation_read

    _db, store, controller, _gateway = _controller(tmp_path)
    session_id = store.active_session_id
    stream = asyncio.create_task(asyncio.Event().wait())
    controller._active_stream_tasks[session_id] = stream
    entered, release = threading.Event(), threading.Event()

    def held_read():
        entered.set()
        release.wait(10)

    read = None
    try:
        assert not has_stoppable_work(controller, session_id)
        assert stop_for_user(controller, session_id) == (False, True)  # did nothing
        assert not stream.cancelled() and not stream.done()

        read = asyncio.create_task(
            run_preparation_read(
                held_read,
                creator=controller,
                session_id=session_id,
                reads=controller._preparation_reads,
                require_current=lambda: None,
            )
        )
        assert await asyncio.to_thread(entered.wait, 10)
        assert not has_stoppable_work(controller, session_id)
        assert stop_for_user(controller, session_id) == (True, True)  # the read only
        await asyncio.sleep(0)
        assert not stream.cancelled() and not stream.done()
    finally:
        release.set()
        controller._active_stream_tasks.pop(session_id, None)
        stream.cancel()
        await asyncio.gather(
            stream, *([read] if read is not None else []), return_exceptions=True
        )
        await controller.shutdown()


def test_stop_with_no_controller_does_nothing_and_warns():
    assert stop_for_user(None, "") == (False, True)
