"""Daemon workers for ordinary Console tools, with one bounded warm spare."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import Context
from queue import SimpleQueue


class ToolWork:
    """Wait for this individual call, independent of the backing thread's lifetime."""

    def __init__(self, callback: Callable[[], None]) -> None:
        self.callback = callback
        self.returned = threading.Event()

    def is_alive(self) -> bool:
        return not self.returned.is_set()

    def join(self, timeout: float) -> None:
        self.returned.wait(timeout)


class DaemonToolWorkers:
    """Reuse one physically returned worker. A busy call never queues another caller."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: SimpleQueue | None = None
        self._closed = False

    def submit(self, callback: Callable[[], None]) -> ToolWork:
        work = ToolWork(callback)
        with self._lock:
            if self._closed:
                raise RuntimeError("tool workers are closed")
            if self._idle is not None:
                self._idle.put(work)
                self._idle = None
            else:
                queue = SimpleQueue()
                queue.put(work)
                threading.Thread(
                    target=self._run,
                    args=(queue,),
                    name="console-agent-tool",
                    daemon=True,
                ).start()
        return work

    def _run(self, queue: SimpleQueue) -> None:
        from tldw_chatbook.Backup_Recovery import storage_admission
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        thread = threading.current_thread()
        while (work := queue.get()) is not None:
            completed = False
            try:
                Context().run(run_finite_local_worker, work.callback)
                # A tool may deliberately retain an active transaction or an
                # uncertain native lease. Never hand that thread to another call.
                with storage_admission._lock:
                    completed = not any(
                        lease.resource_thread is thread
                        for lease in storage_admission._live_leases
                    )
            finally:
                # The callback's scopes, native handle retirement and capacity
                # registration have physically returned before the next caller.
                with self._lock:
                    keep = completed and not self._closed and self._idle is None
                    if keep:
                        self._idle = queue
                    work.returned.set()
            if not keep:
                return
            del work

    def close(self) -> None:
        """Retire idle work now and every still-busy daemon after its own return."""
        with self._lock:
            self._closed = True
            if self._idle is not None:
                self._idle.put(None)
                self._idle = None
