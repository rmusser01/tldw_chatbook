"""``has_stoppable_work`` answers for every real-work branch of Stop (TASK-47790).

The Console's Stop warns "No active Console run to stop." unless
``has_stoppable_work`` reports real work, because ``stop_active_run()`` also
returns True after cancelling only session-attributed preparation reads. Each
case below drives one real-work branch of ``stop_active_run()`` on a real
controller: both must answer True. A new branch in one that is missing from the
other fails here, instead of bringing the false warning back (469a0c9c63).
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_first_send_atomicity import _controller
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_pre_provider_stop import has_stoppable_work


def _rules(controller, session_id, tasks):
    controller.response_rules = SimpleNamespace(
        state=lambda _sid: SimpleNamespace(phase="drafting"),
        cancel=lambda *_args: None,
    )


def _hook_review(controller, session_id, tasks):
    controller.add_pending_round(session_id, "review-1", kind="hook_review")


def _library_search(controller, session_id, tasks):
    search = asyncio.ensure_future(asyncio.sleep(60))
    tasks.append(search)
    controller._library_search_tasks[session_id] = search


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
    stream = asyncio.ensure_future(asyncio.sleep(60))
    tasks.append(stream)
    controller._active_citation_repair_sessions[session_id] = SimpleNamespace(
        selection_committed=False, phase="checking", cancel_reason=None
    )
    controller._active_assistant_message_ids[session_id] = "assistant-1"
    controller._active_stream_tasks[session_id] = stream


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
        _library_search,
        _chat_start,
        _citation_repair,
        _streaming_row,
    ],
    ids=lambda drive: drive.__name__.lstrip("_"),
)
async def test_each_real_work_branch_is_stoppable_work(tmp_path, drive):
    _db, store, controller, _gateway = _controller(tmp_path)
    session_id = store.active_session_id
    tasks: list[asyncio.Future] = []
    try:
        assert not has_stoppable_work(controller, session_id)
        drive(controller, session_id, tasks)

        assert has_stoppable_work(controller, session_id)
        assert controller.stop_active_run()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await controller.shutdown()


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
        assert controller.stop_active_run()  # it still cancels the read
    finally:
        release.set()
        await asyncio.gather(read, return_exceptions=True)
        await controller.shutdown()
