"""Exclusive leases on ordinary Console model loops and their HTTP clients."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from contextvars import Context


class _ModelExecutor(ThreadPoolExecutor):
    """A cancelled asyncio Future can leave a physical transport call running."""

    def __init__(self) -> None:
        super().__init__(thread_name_prefix="console-agent-io")
        self._count_lock = threading.Lock()
        self._count = 0

    def submit(self, fn, /, *args, **kwargs):
        with self._count_lock:
            self._count += 1
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._returned(None)
            raise
        future.add_done_callback(self._returned)
        return future

    def _returned(self, _future) -> None:
        with self._count_lock:
            self._count -= 1

    def busy(self) -> bool:
        with self._count_lock:
            return bool(self._count)


def _only_driver_io(loop: asyncio.AbstractEventLoop) -> bool:
    """Reject arbitrary registered callbacks even when no asyncio Task is live."""
    selector = getattr(loop, "_selector", None)
    wakeup = getattr(loop, "_ssock", None)
    if callable(getattr(selector, "get_map", None)) and wakeup is not None:
        return set(selector.get_map()) == {wakeup.fileno()}
    # Windows' proactor keeps its own pending IOCP registrations, including
    # its private wakeup read. Unknown implementations retire conservatively.
    cache = getattr(getattr(loop, "_proactor", None), "_cache", None)
    wakeup_read = getattr(loop, "_self_reading_future", None)
    return isinstance(cache, dict) and all(
        entry[0] is wakeup_read for entry in cache.values()
    )


class ModelWorkers:
    """Lease each live turn an exclusive loop. Keep at most one idle driver."""

    def __init__(self, gateway) -> None:
        self._gateway = gateway
        self._lock = threading.Lock()
        self._idle = None
        self._closed = False

    def checkout(self, owner):
        from .console_agent_bridge import _ModelCallLifeline

        with self._lock:
            if self._closed:
                raise RuntimeError("model workers are closed")
            worker, self._idle = self._idle, None
        if worker is not None:
            try:
                worker._operation = owner.reserve_model()
            except BaseException:
                worker.shutdown()
                raise
            return worker
        worker = _ModelCallLifeline(
            "console-agent-loop",
            close_current_loop=getattr(self._gateway, "aclose_current_loop", None),
        )
        try:
            worker.loop.set_default_executor(_ModelExecutor())
            worker.start(owner=owner)
        except BaseException:
            worker.shutdown()
            raise
        return worker

    def release(self, worker) -> None:
        from .console_agent_bridge import _LOOP_THREAD_JOIN_SECONDS

        loop = worker.loop
        idle = Future()

        def returned() -> None:
            # All project-supported event loops are CPython asyncio loops. An
            # alternative driver with unknown scheduler state is retired.
            try:
                executor = getattr(loop, "_default_executor", None)
                ready = getattr(loop, "_ready", None)
                scheduled = getattr(loop, "_scheduled", None)
                generators = getattr(loop, "_asyncgens", None)
                self_read_callbacks = tuple(
                    cb
                    for cb in (
                        getattr(loop, "_read_from_self", None),
                        getattr(loop, "_loop_self_reading", None),
                    )
                    if cb is not None
                )
                clean = (
                    isinstance(executor, _ModelExecutor)
                    and not executor.busy()
                    and ready is not None
                    and all(
                        h.cancelled()
                        or getattr(h, "_callback", None) in self_read_callbacks
                        for h in ready
                    )
                    and scheduled is not None
                    and not any(not h.cancelled() for h in scheduled)
                    and generators is not None
                    and not generators
                    and not asyncio.all_tasks(loop)
                    and _only_driver_io(loop)
                )
            except Exception:
                clean = False
            idle.set_result(clean)

        try:
            loop.call_soon_threadsafe(returned, context=Context())
            clean = idle.result(timeout=_LOOP_THREAD_JOIN_SECONDS)
        except (TimeoutError, RuntimeError):
            clean = False
        if clean:
            # A delayed probe is observation only. If it misses the deadline,
            # the original reservation stays with the dedicated shutdown path.
            # Detach the retired turn before exposing the worker to another
            # checkout; run capacity callbacks outside the idle-slot lock.
            parked = False
            with self._lock:
                if not self._closed and self._idle is None:
                    operation, worker._operation = worker._operation, None
                    self._idle = worker
                    parked = True
                else:
                    operation = None
            if parked:
                if operation is not None:
                    Context().run(operation.finish)
                return
        worker.shutdown()

    def fence(self) -> None:
        """Reject new turns immediately; join idle transport on the disposal worker."""
        with self._lock:
            self._closed = True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            worker, self._idle = self._idle, None
        if worker is not None:
            worker.shutdown()
