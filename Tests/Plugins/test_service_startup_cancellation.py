"""A cancelled caller must not break the plugin worker's shared start (TASK-45977)."""

import asyncio
import gc
import threading

import pytest


@pytest.mark.asyncio
async def test_a_cancelled_startup_waiter_leaves_readiness_and_close_intact(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Plugins import runtime_owner
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    entered, release = threading.Event(), threading.Event()
    original = runtime_owner.PluginRuntimeOwner.try_acquire

    def held(self):
        entered.set()
        assert release.wait(5)
        return original(self)

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", held)
    service = PluginService(
        tmp_path / "profile",
        workspace_lookup=lambda _: None,
        marker_store_factory=lambda _: FilePluginMarkerStore(tmp_path / "marker"),
        accept_reduced_protection=True,
    )
    try:
        waiter = asyncio.create_task(service._call(lambda: None))
        assert await asyncio.to_thread(entered.wait, 5), "the worker never started"
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        # One caller's cancellation must not reach the future every caller shares.
        assert not service._ready.cancelled()
    finally:
        release.set()
    assert await asyncio.wait_for(service._call(lambda: "ready"), 10) == "ready"
    await asyncio.wait_for(service.aclose(), 10)


@pytest.mark.asyncio
async def test_a_failed_start_after_a_cancelled_waiter_still_closes(
    tmp_path, monkeypatch
):
    """Close settles a failed start without raising or leaving its failure unretrieved."""
    from tldw_chatbook.Plugins import runtime_owner
    from tldw_chatbook.Plugins.authority_store import FilePluginMarkerStore
    from tldw_chatbook.Plugins.service import PluginService

    entered, release = threading.Event(), threading.Event()

    def busy(self):
        entered.set()
        assert release.wait(5)
        return False  # the worker then fails with plugin_owner_busy

    monkeypatch.setattr(runtime_owner.PluginRuntimeOwner, "try_acquire", busy)
    service = PluginService(
        tmp_path / "profile",
        workspace_lookup=lambda _: None,
        marker_store_factory=lambda _: FilePluginMarkerStore(tmp_path / "marker"),
        accept_reduced_protection=True,
    )
    loop = asyncio.get_running_loop()
    seen = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: seen.append(context))
    try:
        waiter = asyncio.create_task(service._call(lambda: None))
        assert await asyncio.to_thread(entered.wait, 5), "the worker never started"
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        release.set()
        failure = await asyncio.to_thread(service._ready.exception, 5)
        assert str(failure) == "plugin_owner_busy"
        for _ in range(5):
            await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        release.set()
        loop.set_exception_handler(previous)
    assert not [
        context
        for context in seen
        if "never retrieved" in str(context.get("message", ""))
    ], seen
    await asyncio.wait_for(service.aclose(), 10)
