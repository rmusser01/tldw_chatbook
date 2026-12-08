"""Admission and physical return for finite runtime producers."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from functools import partial, wraps
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Utils.platform_files import os

from .bootstrap import RecoveryRequired

if TYPE_CHECKING:
    from tldw_chatbook.app import TldwCli


class ProducerLifetime:
    """Retain complete accepted call chains until their original methods return."""

    def __init__(self):
        self.closed = False
        self.calls = {}
        self.lock = threading.RLock()

    @contextmanager
    def operation(self):
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        identity = (os.getpid(), threading.current_thread(), task)
        with self.lock:
            depth = self.calls.get(identity, 0)
            if self.closed and not depth:
                raise RecoveryRequired("runtime_producer_paused")
            self.calls[identity] = depth + 1
        try:
            yield
        finally:
            with self.lock:
                if depth:
                    self.calls[identity] = depth
                else:
                    del self.calls[identity]

    def close(self):
        with self.lock:
            self.closed = True

    async def drain(self, deadline):
        while True:
            with self.lock:
                if not self.closed:
                    raise RecoveryRequired("runtime_producer_not_closed")
                if not self.calls:
                    return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))

    def resume(self):
        with self.lock:
            if self.calls:
                raise RecoveryRequired("runtime_work_not_settled")
            self.closed = False


def producer_call(function):
    """Keep intake fenced across awaits, including accepted result/error writes."""

    @wraps(function)
    async def call(self, *args, **kwargs):
        with self._producer_lifetime.operation():
            return await function(self, *args, **kwargs)

    return call


@dataclass(slots=True, eq=False)
class ConsolePreparationRead:
    """One internal read handle; observers share it without admission state."""

    creator: object = field(repr=False)
    callback: Callable[[], Any] = field(repr=False)
    source: object = field(repr=False)
    task: asyncio.Task[Any] = field(repr=False)
    session_id: str | None
    retired: asyncio.Future[None] = field(repr=False)
    callback_returned: bool = False
    result: Any = field(default=None, repr=False)
    _producer: asyncio.Future[Any] | None = field(default=None, repr=False)
    _observers: tuple[set[ConsolePreparationRead], ...] = field(default=(), repr=False)


# Only finite handle bookkeeping is serialized; no callback or await is inside.
_READS_LOCK = threading.RLock()

_READ_HANDOFF_LIMIT = 0.001


def _preparation_handoffs():
    """Limit GIL convoys only while original finite callback bodies run.

    TASK-38987: the shared owner, so a config write overlapping a read
    cannot leave the interval lowered. Imported on first use (boot budget).
    """
    from tldw_chatbook.Utils.switch_interval import switch_interval_at_most

    return switch_interval_at_most(_READ_HANDOFF_LIMIT)


def _observe_locked(read, observer):
    if not any(observer is existing for existing in read._observers):
        read._observers += (observer,)
        observer.add(read)


def observe_preparation_reads(
    reads: set[ConsolePreparationRead], observer: set[ConsolePreparationRead]
) -> None:
    """Attach existing standalone reads to an additional creator's teardown."""
    with _READS_LOCK:
        for read in tuple(reads):
            _observe_locked(read, observer)


def preparation_reads_for(
    reads: set[ConsolePreparationRead], session_id: str | None = None
) -> tuple[ConsolePreparationRead, ...]:
    """Snapshot exact reads; app-scoped reads also belong to session teardown."""
    with _READS_LOCK:
        return tuple(
            read
            for read in reads
            if session_id is None
            or read.session_id is None
            or read.session_id == session_id
        )


def preparation_tasks_for(reads, session_id=None):
    """Return the exact issuing tasks for a creator's retained native reads."""
    return tuple(
        dict.fromkeys(read.task for read in preparation_reads_for(reads, session_id))
    )


def _retire(read):
    with _READS_LOCK:
        for observer in read._observers:
            observer.discard(read)
        read._observers = ()
    if not read.retired.done():
        read.retired.set_result(None)


@dataclass(slots=True)
class _HookSourceBinding:
    read: ConsolePreparationRead
    process: int
    thread: threading.Thread
    task: asyncio.Task[Any] | None
    active: bool = True


_source_binding: ContextVar[_HookSourceBinding | None] = ContextVar(
    "console_hook_preparation_source", default=None
)


def _current_task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def preparation_read_for(creator: object) -> ConsolePreparationRead | None:
    """Return the registered read only inside its owning worker invocation."""
    binding = _source_binding.get()
    if (
        binding is None
        or not binding.active
        or binding.read.creator is not creator
        or binding.process != os.getpid()
        or binding.thread is not threading.current_thread()
        or binding.task is not _current_task()
    ):
        return None
    return binding.read


def preparation_source_for(creator: object) -> object | None:
    """Return captured sources only inside their owning worker invocation."""
    read = preparation_read_for(creator)
    return read.source if read is not None else None


async def run_preparation_read[Result](
    callback: Callable[[], Result],
    *,
    creator: object,
    session_id: str | None,
    reads: set[ConsolePreparationRead],
    observers: tuple[set[ConsolePreparationRead], ...] = (),
    require_current: Callable[[], None],
    source: object = None,
) -> Result:
    """Retire an original hook read before returning or delivering cancellation.

    Args:
        callback: Captured original synchronous hook read.
        creator: Original controller or runtime identity.
        session_id: Session attribution, or None for app-scoped work.
        reads: Creator's physical-read observer set.
        observers: Additional sets observing this same exact handle.
        require_current: Pure source validator, called outside bookkeeping locks.
        source: Opaque captured source available only inside the worker scope.

    Returns:
        Original callback result after its native scope has exited.

    Raises:
        asyncio.CancelledError: Caller cancellation after native retirement and
            exception consumption; otherwise the original callback's exception.
        BaseException: Original callback, source or submission failure when the
            caller was not cancelled.
    """
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("A Console hook read requires its issuing task.")
    require_current()
    read = ConsolePreparationRead(
        creator,
        callback,
        source,
        task,
        session_id,
        asyncio.get_running_loop().create_future(),
    )
    with _READS_LOCK:
        for observer in (reads, *observers):
            _observe_locked(read, observer)
    submit_resolved = threading.Event()
    submitted = False

    def invoke():
        # An enqueue-then-raise submission may leave a work item behind.
        submit_resolved.wait()
        if not submitted:
            return None
        binding = _HookSourceBinding(
            read, os.getpid(), threading.current_thread(), _current_task()
        )
        token = _source_binding.set(binding)
        try:
            with _preparation_handoffs():
                require_current()
                read.result = callback()
                read.callback_returned = True
                require_current()
                return read.result
        except StopIteration as error:
            # asyncio Futures cannot transport StopIteration; convert inside
            # the worker before its physical outcome crosses to the coroutine.
            raise RuntimeError("coroutine raised StopIteration") from error
        finally:
            binding.active = False
            _source_binding.reset(token)

    try:
        try:
            context = copy_context()
            read._producer = asyncio.get_running_loop().run_in_executor(
                None, context.run, invoke
            )
            submitted = True
        finally:
            submit_resolved.set()
        producer = read._producer
        cancelled = None
        while not producer.done():
            try:
                await asyncio.shield(producer)
            except asyncio.CancelledError as error:
                # A callback-raised CancelledError is its actual native outcome,
                # including when this Task retains a prior cancellation count.
                if (
                    producer.done()
                    and not producer.cancelled()
                    and producer.exception() is error
                ):
                    break
                cancelled = error
            except BaseException:  # noqa: BLE001 - consume the original producer outcome below.
                break
        try:
            result = producer.result()
        except BaseException:
            if cancelled is not None:
                raise cancelled from None
            raise
        if cancelled is not None:
            raise cancelled
        require_current()
        return result
    finally:
        _retire(read)


async def drain_preparation_reads(
    reads: set[ConsolePreparationRead], session_id: str | None = None
) -> bool:
    """Wait only for physical read retirement, preserving cancellation intent.

    Args:
        reads: Creator's physical-read observer set.
        session_id: Selected session; None includes every read. App-scoped reads
            are always included.

    Returns:
        Whether this drain's caller was cancelled while exact reads retired.
        The caller decides when to re-deliver that cancellation.

    Raises:
        RuntimeError: A read attempts to drain itself or its retirement notice
            was cancelled instead of establishing physical completion.
    """
    cancelled = False
    while pending := preparation_reads_for(reads, session_id):
        if any(read.task is _current_task() for read in pending):
            raise RuntimeError("A Console hook read cannot finalize its own creator.")
        for read in pending:
            while not read.retired.done():
                try:
                    await asyncio.shield(read.retired)
                except asyncio.CancelledError:
                    if read.retired.cancelled():
                        raise RuntimeError(
                            "Hook read retirement signal was cancelled."
                        ) from None
                    cancelled = True
            if read.retired.cancelled():
                raise RuntimeError("Hook read retirement signal was cancelled.")
            read.retired.result()
    return cancelled


async def await_finite_read[_Result](
    operation: Coroutine[Any, Any, _Result],
) -> _Result:
    """Retire a stock finite read before delivering view-worker cancellation."""
    worker = asyncio.Task(operation)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:  # noqa: BLE001 - cancellation wins.
                break
        if not worker.cancelled():
            worker.exception()
        raise


@dataclass(slots=True)
class ResearchStartupLifetime:
    """The app's admission fence and issued native Research startup reads."""

    reads: set[ConsolePreparationRead] = field(default_factory=set)
    closed: bool = False


_startup_app: ContextVar[TldwCli | None] = ContextVar("research_startup_app", default=None)


def _research_startup_closing(app: TldwCli) -> bool:
    return app.research_startup_is_closing() or app.research_startup_lifetime.closed


async def run_research_startup(
    app: TldwCli, work: Callable[[], Awaitable[None]]
) -> None:
    """Keep late workers from starting another recovery page during shutdown."""
    if _research_startup_closing(app):
        return
    token = _startup_app.set(app)
    try:
        await work()
    finally:
        _startup_app.reset(token)


def _accepted_startup_call() -> None:
    """Close fences new submission; an already issued native call still retires."""


async def call_research_local[**P, R](
    function: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Use the usual offload outside startup and retain exact startup calls."""
    app = _startup_app.get()
    if app is None:
        return await asyncio.to_thread(function, *args, **kwargs)
    if _research_startup_closing(app):
        raise asyncio.CancelledError

    from .participants import run_finite_local_worker

    callback = partial(function, *args, **kwargs)
    if function is not run_finite_local_worker:
        callback = partial(run_finite_local_worker, function, *args, **kwargs)
    result = await run_preparation_read(
        callback,
        creator=app,
        session_id=None,
        reads=app.research_startup_lifetime.reads,
        require_current=_accepted_startup_call,
    )
    if _research_startup_closing(app):
        raise asyncio.CancelledError
    return result


async def drain_research_startup(app: TldwCli) -> asyncio.CancelledError | None:
    """Close admission and wait for the app's exact native startup calls."""
    try:
        lifetime = app.research_startup_lifetime
    except AttributeError:
        return None
    lifetime.closed = True
    if lifetime.reads and await drain_preparation_reads(lifetime.reads):
        return asyncio.CancelledError()
    return None
