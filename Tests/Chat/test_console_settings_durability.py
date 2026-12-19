"""Application-lifetime Console settings durability contracts."""

from __future__ import annotations

import asyncio
import threading

import pytest

from tldw_chatbook.Chat.console_settings_durability import (
    ConsoleSettingsDurabilityOwner,
    submit_gated_executor_call,
)


@pytest.mark.asyncio
async def test_close_fences_admission_and_waits_for_lease_transfer() -> None:
    owner = ConsoleSettingsDurabilityOwner()
    lease = owner.try_acquire()
    assert lease is not None

    draining = asyncio.create_task(owner.close_and_drain())
    await asyncio.sleep(0)
    assert owner.try_acquire() is None
    assert not draining.done()

    finished = asyncio.Event()

    async def admitted_work() -> None:
        finished.set()

    owner.launch(lease, admitted_work(), name="admitted-settings")
    await draining

    assert finished.is_set()
    assert owner.tasks == set()


@pytest.mark.asyncio
async def test_cancelled_drain_does_not_cancel_admitted_thread_work() -> None:
    owner = ConsoleSettingsDurabilityOwner()
    lease = owner.try_acquire()
    assert lease is not None
    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def blocking_write() -> None:
        started.set()
        assert release.wait(timeout=5)
        completed.set()

    async def admitted_work() -> None:
        await asyncio.to_thread(blocking_write)

    task = owner.launch(lease, admitted_work(), name="thread-settings")
    assert await asyncio.to_thread(started.wait, 1)
    draining = asyncio.create_task(owner.close_and_drain())
    draining.cancel()
    with pytest.raises(asyncio.CancelledError):
        await draining

    assert not task.cancelled()
    release.set()
    await owner.close_and_drain()
    assert completed.is_set()


@pytest.mark.asyncio
async def test_admission_registers_before_a_configured_task_factory_can_step_work() -> (
    None
):
    """A custom factory must not run storage before its owner retains the task."""
    owner = ConsoleSettingsDurabilityOwner()
    lease = owner.try_acquire()
    assert lease is not None
    started = []

    async def admitted_work():
        started.append(True)
        assert asyncio.current_task() in owner.tasks
        return "saved"

    def eager_then_raise(_loop, coroutine, **_kwargs):
        coroutine.send(None)
        raise RuntimeError("factory lost the started task")

    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    loop.set_task_factory(eager_then_raise)
    try:
        task = owner.launch(lease, admitted_work(), name="registered-settings")
        assert started == []
    finally:
        loop.set_task_factory(previous_factory)
    assert await task == "saved"
    await owner.close_and_drain()
    assert owner.tasks == set()


@pytest.mark.asyncio
async def test_gated_call_left_queued_by_a_refused_submit_never_runs() -> None:
    """Work a refused submit left queued stays inert, even on the caller thread.

    An inline executor that runs the call inside the submit still runs it.
    """
    loop = asyncio.get_running_loop()
    calls = []
    queued = []

    def enqueue_then_raise(_executor, callback, *args):
        queued.append((callback, args))
        raise RuntimeError("submit refused")

    def inline(_executor, callback, *args):
        future = loop.create_future()
        future.set_result(callback(*args))
        return future

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(loop, "run_in_executor", enqueue_then_raise)
        with pytest.raises(RuntimeError, match="submit refused"):
            submit_gated_executor_call(calls.append, "refused")
        for callback, args in queued:
            callback(*args)
        patch.setattr(loop, "run_in_executor", inline)
        await submit_gated_executor_call(calls.append, "inline")

    assert queued
    assert calls == ["inline"]
