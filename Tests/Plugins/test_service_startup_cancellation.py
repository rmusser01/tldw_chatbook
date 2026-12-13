"""A cancelled caller must not break the plugin worker's shared start (TASK-45977)."""

import asyncio
import gc
import threading

import pytest

from Tests.Plugins.platform_support import managed_runtime


def _held_service(tmp_path, monkeypatch, entered, release):
    """A service whose worker start waits at the runtime-owner acquisition."""
    from tldw_chatbook.Plugins import runtime_owner
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    original = runtime_owner.PluginRuntimeOwner.try_acquire

    def held(self):
        entered.set()
        assert release.wait(5)
        return original(self)

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", held)
    return PluginService(
        tmp_path / "profile",
        workspace_lookup=lambda _: None,
        marker_store_factory=lambda _: FilePluginMarkerStore(tmp_path / "marker"),
        accept_reduced_protection=True,
    )


def _busy_service(tmp_path, monkeypatch, entered, release):
    """A service whose worker start waits, then fails with plugin_owner_busy."""
    from tldw_chatbook.Plugins import runtime_owner
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    def busy(self):
        entered.set()
        assert release.wait(5)
        return False

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", busy)
    return PluginService(
        tmp_path / "profile",
        workspace_lookup=lambda _: None,
        marker_store_factory=lambda _: FilePluginMarkerStore(tmp_path / "marker"),
        accept_reduced_protection=True,
    )


def _unretrieved(seen):
    return [c for c in seen if "never retrieved" in str(c.get("message", ""))]


async def _wait_closed(service):
    for _ in range(500):  # set just before close waits for the start
        if service._closed:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("close never reached its wait for the start")


async def _cancel_a_startup_waiter(service, entered):
    waiter = asyncio.create_task(service._call(lambda: None))
    assert await asyncio.to_thread(entered.wait, 5), "the worker never started"
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter


@pytest.mark.asyncio
async def test_a_cancelled_startup_waiter_leaves_readiness_and_close_intact(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        # One caller's cancellation must not reach the future every caller shares.
        assert not service._ready.cancelled()
    finally:
        release.set()
    # The start settles on its own (it is refused off qualified platforms).
    await asyncio.to_thread(service._ready.exception, 5)
    await asyncio.wait_for(service.aclose(), 10)


@managed_runtime
@pytest.mark.asyncio
async def test_after_a_cancelled_startup_waiter_the_next_call_runs(
    tmp_path, monkeypatch
):
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
    finally:
        release.set()
    assert await asyncio.wait_for(service._call(lambda: "ready"), 10) == "ready"
    await asyncio.wait_for(service.aclose(), 10)


@pytest.mark.asyncio
async def test_a_failed_start_after_a_cancelled_waiter_still_closes(
    tmp_path, monkeypatch
):
    """Close settles a failed start without raising or leaving its failure unretrieved."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
        finally:
            release.set()
        # No local keeps the failure: its traceback holds the worker frame, the
        # readiness future and the cancelled waiter's wrapper alive.
        assert (
            str(await asyncio.to_thread(service._ready.exception, 5))
            == "plugin_owner_busy"
        )
        await asyncio.wait_for(service.aclose(), 10)
        # The cancelled waiter's wrapper is only collectable once the service
        # (whose readiness future holds it) is gone; only then could an
        # unretrieved failure be reported.
        del service
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_cancelled_close_leaves_the_start_alone_and_stops_it_later(
    tmp_path, monkeypatch
):
    """A close cancelled during the start neither cancels it nor strands its worker."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        thread = service._thread
        closing = asyncio.create_task(service.aclose())
        await _wait_closed(service)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert not service._ready.cancelled()
    finally:
        release.set()
    # Whether the start then succeeds (its loop is stopped) or is refused, the
    # worker thread must end rather than run on behind a closed service.
    await asyncio.to_thread(thread.join, 10)
    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_a_cancelled_close_leaves_no_failed_start_unretrieved(
    tmp_path, monkeypatch
):
    """A start that fails after its close was cancelled is still read (review M2)."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
            closing = asyncio.create_task(service.aclose())
            await _wait_closed(service)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
        finally:
            release.set()
        thread = service._thread
        await asyncio.to_thread(thread.join, 10)
        del service, closing
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not thread.is_alive()
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_close_whose_coroutine_is_closed_still_stops_a_late_start(
    tmp_path, monkeypatch
):
    """GeneratorExit is not swallowed, and a start that lands later is stopped (review M1)."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        closing = service.aclose()
        closing.send(None)  # runs to its wait for the start
        assert service._closed
        closing.close()  # raised "coroutine ignored GeneratorExit" before
    finally:
        release.set()
        await asyncio.to_thread(service._thread.join, 10)
        stranded = service._thread.is_alive()
        if stranded:  # stop it so a regression fails here, not hangs the run
            service._loop.call_soon_threadsafe(service._loop.stop)
            await asyncio.to_thread(service._thread.join, 10)
    assert not stranded


@pytest.mark.asyncio
async def test_a_closed_close_leaves_no_failed_start_unretrieved(tmp_path, monkeypatch):
    """A start that fails after its close coroutine was closed is still read."""
    entered, release = threading.Event(), threading.Event()
    service = _busy_service(tmp_path, monkeypatch, entered, release)
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        try:
            await _cancel_a_startup_waiter(service, entered)
            closing = service.aclose()
            closing.send(None)
            closing.close()
        finally:
            release.set()
        await asyncio.to_thread(service._thread.join, 10)
        del service, closing
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not _unretrieved(seen), seen


@pytest.mark.asyncio
async def test_a_cancelled_start_is_joined_not_raised_by_close(tmp_path, monkeypatch):
    """Close joins a start whose readiness was cancelled; only its own cancel re-raises."""
    entered, release = threading.Event(), threading.Event()
    service = _held_service(tmp_path, monkeypatch, entered, release)
    try:
        await _cancel_a_startup_waiter(service, entered)
        service._ready.cancel()
    finally:
        release.set()
    await asyncio.wait_for(service.aclose(), 10)
    assert not service._thread.is_alive()
