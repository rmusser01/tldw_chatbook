"""App-owned accounting for physical agent operations (ADR-134).

This ledger holds metadata only. No provider calls, callbacks, or joins run
under its lock. Finishing a run leaves its owner alive until all operations
finish, including workers abandoned by a timeout and detached model cleanup.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from threading import Event, Lock, Thread, current_thread
from typing import Literal
from uuid import uuid4

from tldw_chatbook.state import (
    _current_owner,
    current_execution_owner as current_execution_owner,
)

from loguru import logger

from .agent_models import WorkOrigin as WorkOrigin


class CapacityRefused(RuntimeError):
    """A stable, body-free admission refusal reason."""


class CleanupUnprovenRefused(CapacityRefused):
    """A refusal that only a restart clears; it has two meanings.

    With a retained record (``retention``), raised by ``reserve_tool`` and
    ``run_on_custody_thread``: this owner's own cleanup is unproven, so its
    run or turn ends (TASK-40716). Without one, raised by
    ``WorktreeActivity.restart_refusal``: another owner's claim is held until
    restart (TASK-41950), and this run goes on. Handlers that end the run
    therefore match only a refusal whose ``retention`` is set.
    """

    def __init__(self, label: str, retention: UnprovenRetention | None = None) -> None:
        super().__init__("previous_tool_cleanup_unproven")
        self.label = label
        self.retention = retention  # what a pre-run stop offers to release


def _integer(value: object, default: int) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    return default


@dataclass(frozen=True)
class ExecutionSnapshot:
    execution_id: str
    conversation_id: str
    run_id: str | None
    origin: WorkOrigin
    child: bool
    root_finished: bool
    tool_workers: int
    stopping_tool_workers: int
    model_lifelines: int
    stopping_model_lifelines: int


@dataclass(frozen=True)
class CapacitySnapshot:
    closed: bool
    child_executions: int
    stopping_children: int
    tool_workers: int
    stopping_tool_workers: int
    model_lifelines: int
    stopping_model_lifelines: int
    executions: tuple[ExecutionSnapshot, ...]


class RuntimeCapacity:
    """One native Console runtime's capacity; never a process singleton."""

    def __init__(
        self,
        *,
        max_tool_workers: int = 8,
        reserved_manual_tool_workers: int = 2,
        max_child_executions: int = 6,
        reserved_manual_children: int = 2,
    ) -> None:
        self._lock = Lock()
        self._tool_observers: set[Callable[[], None]] = set()
        self._child_observers: set[Callable[[], None]] = set()
        self._read_settings = False
        self.set_tool_limits(max_tool_workers, reserved_manual_tool_workers)
        self.set_child_limits(max_child_executions, reserved_manual_children)
        self._closed = False
        self._owners: dict[str, ExecutionOwner] = {}
        self._retained: list[UnprovenRetention] = []

    @classmethod
    def from_settings(cls) -> RuntimeCapacity:
        """Read current agent settings before each tool admission."""
        capacity = cls()
        capacity._read_settings = True
        capacity._refresh_limits()
        return capacity

    def set_tool_limits(self, total: int, reserved_manual: int) -> None:
        """Change future admission without cancelling already admitted work."""
        total = _integer(total, 8)
        total = total if total > 0 else 8
        reserve = max(0, min(_integer(reserved_manual, 2), total))
        with self._lock:
            previous = getattr(self, "max_tool_workers", total)
            previous_auto = previous - getattr(
                self, "reserved_manual_tool_workers", reserve
            )
            self.max_tool_workers = total
            self.reserved_manual_tool_workers = reserve
        if total > previous or total - reserve > previous_auto:
            self._notify_tool_available()

    def subscribe_tool_availability(
        self, callback: Callable[[], None]
    ) -> Callable[[], None]:
        """Observe actual tool/child releases and limit increases outside the lock."""
        return self._subscribe(self._tool_observers, callback)

    def subscribe_child_availability(
        self, callback: Callable[[], None]
    ) -> Callable[[], None]:
        """Observe a freed or added child slot outside the lock.

        A slot is free once its owner is gone, even if cleanup was never proved.
        The callback runs on whichever thread released it, and is only a prompt
        to try again: admission still decides.

        Returns:
            A function that stops the notifications.
        """
        return self._subscribe(self._child_observers, callback)

    def _subscribe(
        self, observers: set[Callable[[], None]], callback: Callable[[], None]
    ) -> Callable[[], None]:
        with self._lock:
            observers.add(callback)

        def unsubscribe() -> None:
            with self._lock:
                observers.discard(callback)

        return unsubscribe

    def _notify(self, observers: set[Callable[[], None]]) -> None:
        with self._lock:
            current = tuple(observers)
        for callback in current:
            try:
                callback()
            except Exception:  # noqa: BLE001 - observers cannot prevent retirement
                logger.warning("Capacity availability observer failed")

    def _notify_tool_available(self) -> None:
        self._notify(self._tool_observers)

    def _notify_child_removed(self, outcome: bool | None) -> None:
        """Report a child owner's removal, which sets its drain outcome once."""
        if outcome is True:
            self._notify_tool_available()
        if outcome is not None:
            self._notify(self._child_observers)

    def _refresh_limits(self) -> None:
        if self._read_settings:
            from .run_log import _setting

            self.set_tool_limits(
                _setting("max_runtime_tool_workers", 8),
                _setting("reserved_manual_tool_workers", 2),
            )
            self.set_child_limits(
                _setting("max_runtime_subagents", 6),
                _setting("reserved_manual_subagents", 2),
            )

    def set_child_limits(self, total: int, reserved_manual: int) -> None:
        """Apply child limits to future launches while retaining occupied leases."""
        total = _integer(total, 6)
        total = total if total > 0 else 6
        reserve = max(0, min(_integer(reserved_manual, 2), total))
        with self._lock:
            previous = getattr(self, "max_child_executions", total)
            previous_auto = previous - getattr(
                self, "reserved_manual_children", reserve
            )
            self.max_child_executions = total
            self.reserved_manual_children = reserve
        if total > previous or total - reserve > previous_auto:
            self._notify_tool_available()
            self._notify(self._child_observers)

    def begin_execution(
        self, *, origin: WorkOrigin, conversation_id: str, child: bool = False
    ) -> ExecutionOwner:
        """Create an owner from trusted dispatch metadata before starting work."""
        if not isinstance(origin, WorkOrigin):
            raise TypeError("origin must be a WorkOrigin")
        self._refresh_limits()
        with self._lock:
            if self._closed:
                raise CapacityRefused("runtime_closed")
            if child:
                children = [owner for owner in self._owners.values() if owner.child]
                if len(children) >= self.max_child_executions:
                    raise CapacityRefused("child_capacity")
                automatic = sum(
                    owner.origin is WorkOrigin.AUTOMATIC for owner in children
                )
                if origin is WorkOrigin.AUTOMATIC and automatic >= (
                    self.max_child_executions - self.reserved_manual_children
                ):
                    raise CapacityRefused("automatic_child_capacity")
            owner = ExecutionOwner(self, origin, conversation_id, child)
            self._owners[owner.execution_id] = owner
            return owner

    def _workflow_children_ready(self, count: int) -> bool:
        """Observe an immediate native launch set; actual admission still decides."""
        self._refresh_limits()
        with self._lock:
            children = tuple(owner for owner in self._owners.values() if owner.child)
            automatic = sum(owner.origin is WorkOrigin.AUTOMATIC for owner in children)
            return (
                not self._closed
                and count > 0
                and len(children) + count <= self.max_child_executions
                and automatic + count
                <= self.max_child_executions - self.reserved_manual_children
            )

    def close(self) -> None:
        """Close admission before shutdown drains existing operations."""
        with self._lock:
            self._closed = True

    def retained(self) -> tuple[UnprovenRetention, ...]:
        """Return unproven cleanups whose resources are still held."""
        with self._lock:
            return tuple(self._retained)

    def snapshot(self) -> CapacitySnapshot:
        """Return detached metadata, including terminal owners still stopping."""
        with self._lock:
            entries = tuple(
                ExecutionSnapshot(
                    owner.execution_id,
                    owner.conversation_id,
                    owner._run_id,
                    owner.origin,
                    owner.child,
                    owner._root_finished,
                    sum(op.kind == "tool" for op in owner._operations),
                    sum(op.kind == "tool" and op._stopping for op in owner._operations),
                    sum(op.kind == "model" for op in owner._operations),
                    sum(
                        op.kind == "model" and op._stopping for op in owner._operations
                    ),
                )
                for owner in self._owners.values()
            )
            return CapacitySnapshot(
                self._closed,
                sum(entry.child for entry in entries),
                sum(
                    entry.child
                    and (
                        entry.root_finished
                        or entry.stopping_tool_workers > 0
                        or entry.stopping_model_lifelines > 0
                    )
                    for entry in entries
                ),
                sum(entry.tool_workers for entry in entries),
                sum(entry.stopping_tool_workers for entry in entries),
                sum(entry.model_lifelines for entry in entries),
                sum(entry.stopping_model_lifelines for entry in entries),
                entries,
            )


_current_ordinary_tree = ContextVar("ordinary_console_tree", default=None)
_current_tool_operation: ContextVar[OwnedOperation | None] = ContextVar(
    "native_tool_operation", default=None
)


def current_tool_operation() -> OwnedOperation | None:
    """Return the original physical operation on this tool worker."""
    return _current_tool_operation.get()


@contextmanager
def bind_tool_operation(
    operation: OwnedOperation | None, *, abandon_event: Event | None = None
) -> Iterator[None]:
    if operation is not None:
        operation._abandon_event = abandon_event
    token = _current_tool_operation.set(operation)
    try:
        yield
    finally:
        _current_tool_operation.reset(token)


def current_ordinary_tree(controller=None):
    tree = _current_ordinary_tree.get()
    if tree is not None and (controller is None or tree.controller is controller):
        return tree
    return None


def set_current_ordinary_tree(tree):
    """Publish or clear the ordinary tree in the originating execution context."""
    _current_ordinary_tree.set(tree)


@contextmanager
def bind_ordinary_tree(tree):
    token = _current_ordinary_tree.set(tree)
    try:
        if tree is None:
            yield
        else:
            with tree.owner.activate():
                yield
    finally:
        _current_ordinary_tree.reset(token)


class ExecutionOwner:
    """A run's root and physical operations, guarded by the runtime lock."""

    def __init__(
        self,
        capacity: RuntimeCapacity,
        origin: WorkOrigin,
        conversation_id: str,
        child: bool,
    ):
        self.capacity = capacity
        self.origin = origin
        self.child = child
        self.conversation_id = conversation_id
        self.execution_id = uuid4().hex
        self._run_id: str | None = None
        self._root_finished = False
        self._operations: set[OwnedOperation] = set()
        self._drain_callbacks: list[Callable[[bool], None]] = []
        self._cleanup_unproven = False
        self._drain_outcome: bool | None = None

    @property
    def is_admitted(self) -> bool:
        """Report native membership until physical retirement, granting no authority."""
        with self.capacity._lock:
            return self.capacity._owners.get(self.execution_id) is self

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _current_owner.set(self)
        try:
            yield
        finally:
            _current_owner.reset(token)

    def bind_run(self, run_id: str) -> None:
        with self.capacity._lock:
            if self._run_id is not None and self._run_id != run_id:
                raise ValueError("execution already belongs to another run")
            self._run_id = run_id

    @property
    def run_id(self) -> str | None:
        """The created run, or None when execution has not reached persistence."""
        with self.capacity._lock:
            return self._run_id

    @property
    def cleanup_unproven(self) -> bool:
        """Whether this owner's drain can never be proven (TASK-40716)."""
        with self.capacity._lock:
            return self._cleanup_unproven

    def reserve_tool(self) -> OwnedOperation:
        return self._reserve("tool")

    def reserve_model(self) -> OwnedOperation:
        return self._reserve("model")

    def _reserve(self, kind: Literal["tool", "model"]) -> OwnedOperation:
        capacity = self.capacity
        capacity._refresh_limits()
        with capacity._lock:
            if capacity._closed:
                raise CapacityRefused("runtime_closed")
            if self._root_finished:
                raise CapacityRefused("execution_finished")
            if kind == "tool":
                stopping = [
                    op for op in self._operations if op.kind == "tool" and op._stopping
                ]
                for op in stopping:
                    if op.retention is not None:  # TASK-40716: end the run
                        raise CleanupUnprovenRefused(op.retention.label, op.retention)
                if stopping:
                    raise CapacityRefused("previous_tool_still_running")
                tools = [
                    op
                    for owner in capacity._owners.values()
                    for op in owner._operations
                    if op.kind == "tool"
                ]
                if len(tools) >= capacity.max_tool_workers:
                    raise CapacityRefused("tool_capacity")
                automatic = sum(op.owner.origin is WorkOrigin.AUTOMATIC for op in tools)
                if self.origin is WorkOrigin.AUTOMATIC and automatic >= (
                    capacity.max_tool_workers - capacity.reserved_manual_tool_workers
                ):
                    raise CapacityRefused("automatic_tool_capacity")
            operation = OwnedOperation(self, kind)
            self._operations.add(operation)
            return operation

    def finish_root(self) -> None:
        with self.capacity._lock:
            self._root_finished = True
            callbacks, outcome = self._prune_if_finished()
        self._invoke_callbacks(callbacks, outcome)
        if self.child:
            self.capacity._notify_child_removed(outcome)

    def on_drained(self, callback: Callable[[bool], None]) -> None:
        """Invoke callback once physical ownership drains, outside the lock."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self.capacity._lock:
            if self._drain_outcome is None:
                self._drain_callbacks.append(callback)
                return
            outcome = self._drain_outcome
        self._invoke_callbacks((callback,), outcome)

    def drain_state(self) -> Literal["proven", "unproven", "live"]:
        """Whether this owner drained, can never drain proven, or may still return.

        ``unproven`` covers an unproven drain and an owner whose remaining
        operations are all retained unproven cleanups (TASK-40716).
        """
        with self.capacity._lock:
            if self._drain_outcome is not None:
                return "proven" if self._drain_outcome else "unproven"
            if (
                self._cleanup_unproven
                and self._root_finished
                and all(op.retention is not None for op in self._operations)
            ):
                return "unproven"
            return "live"

    def mark_cleanup_unproven(self) -> None:
        """Make the eventual drain outcome uncertain without releasing capacity."""
        with self.capacity._lock:
            if self._drain_outcome is None:
                self._cleanup_unproven = True

    @staticmethod
    def _invoke_callbacks(
        callbacks: tuple[Callable[[bool], None], ...], outcome: bool | None
    ) -> None:
        if outcome is None:
            return
        for callback in callbacks:
            try:
                callback(outcome)
            except Exception as exc:  # noqa: BLE001 - callbacks are isolated
                logger.warning(
                    "Execution drain callback failed (exception_type={})",
                    type(exc).__name__,
                )

    def _prune_if_finished(
        self,
    ) -> tuple[tuple[Callable[[bool], None], ...], bool | None]:
        if self._root_finished and not self._operations:
            self.capacity._owners.pop(self.execution_id, None)
            if self._drain_outcome is None:
                self._drain_outcome = not self._cleanup_unproven
                callbacks = tuple(self._drain_callbacks)
                self._drain_callbacks.clear()
                return callbacks, self._drain_outcome
        return (), None


class UnprovenRetention:
    """One operation whose cleanup could not be proven (ADR-134, TASK-40716).

    Its resource, scopes, storage leases and activity claim stay held until
    restart (no proof path exists yet) and are never reused. Its run ends at once.
    ``abandon`` returns only the tool-worker slot. Disposal stops waiting for it.
    """

    def __init__(self, operation: OwnedOperation, label: str) -> None:
        self.operation = operation
        self.label = label
        self.abandoned = False
        self._proven = Event()

    @property
    def run_id(self) -> str | None:
        return self.operation.owner.run_id

    @property
    def proven(self) -> bool:
        return self._proven.is_set()

    def hold(self) -> None:
        """Keep this worker's original scopes until restart or ``prove()``.

        Callers hold on a daemon worker, so process exit ends the wait and a
        held custody never delays exit. Custody is already entered here, so a
        joined worker is reported and still holds: unwinding would release a
        resource that may be live.
        """
        thread = current_thread()
        if not thread.daemon:
            logger.error(
                "Unproven cleanup of {} is held on a joined thread; exit may wait",
                self.label,
            )
        with _custody_lock:
            _custody_threads.add(thread)
        try:
            self._proven.wait()
        finally:
            with _custody_lock:
                _custody_threads.discard(thread)

    def prove(self) -> None:
        """Record a late cleanup proof; the held scopes then unwind normally."""
        capacity = self.operation.owner.capacity
        with capacity._lock:
            if self in capacity._retained:
                capacity._retained.remove(self)
        self._proven.set()

    def abandon(self) -> bool:
        """Return the tool-worker slot; the resource stays held (ADR-155)."""
        with self.operation.owner.capacity._lock:
            if self.abandoned or self.proven:
                return False
            self.abandoned = True
        self.operation.finish()
        return True


def cleanup_unproven_result(tool_name: str):
    """End the run: this call's cleanup is unproven and its resources stay held."""
    from .agent_models import RunTerminationReason, ToolResult

    return ToolResult(
        ok=False,
        error=(
            f"the cleanup of {tool_name} could not be proven, so its workspace "
            "and storage stay held until you restart the app"
        ),
        dispatch_state="uncertain",
        termination_reason=RunTerminationReason.CLEANUP_UNPROVEN,
    )


_custody_lock = Lock()
_custody_threads: set[Thread] = set()


def holds_unproven_custody(thread: Thread) -> bool:
    """Whether ``thread`` is a worker holding an unproven cleanup's scopes."""
    with _custody_lock:
        return thread in _custody_threads


def run_on_custody_thread(function, operation_of, poll_seconds: float = 0.1):
    """Run ``function`` on a daemon worker so an unproven cleanup can hold it.

    Returns its result, or raises ``CleanupUnprovenRefused`` as soon as the
    operation from ``operation_of()`` is retained, leaving the daemon worker
    holding the original scopes. The calling (pool) thread never holds.
    """
    box: dict = {}

    def target() -> None:
        try:
            box["result"] = function()
        except BaseException as error:  # noqa: BLE001 -- re-raised on the caller
            box["error"] = error

    worker = Thread(target=copy_context().run, args=(target,), daemon=True)
    worker.start()
    while worker.is_alive():
        operation = operation_of()
        retention = getattr(operation, "retention", None)
        if retention is not None:
            raise CleanupUnprovenRefused(retention.label, retention)
        worker.join(poll_seconds)
    if "error" in box:
        raise box["error"]
    return box.get("result")


def join_unless_retained(thread: Thread, poll_seconds: float = 0.1) -> bool:
    """Join ``thread`` unless it holds unproven custody; True when it returned."""
    while thread.is_alive():
        if holds_unproven_custody(thread):
            return False
        thread.join(poll_seconds)
    return True


def wait_retired_unless_retained(calls, poll_seconds: float = 0.1) -> None:
    """Wait for each call's ``retired`` event, except a retained unproven one.

    Disposal records a retained call and stops waiting for it (TASK-40716).
    """
    for call in calls:
        while not call.retired.wait(poll_seconds):
            operation = getattr(call, "operation", None)
            if operation is not None and operation.retention is not None:
                logger.warning("Disposal leaves an unproven cleanup held until exit")
                break


class OwnedOperation:
    """Release only from the worker/driver finally or a failed start."""

    def __init__(self, owner: ExecutionOwner, kind: Literal["tool", "model"]):
        self.owner = owner
        self.kind = kind
        self._stopping = False
        self._abandon_event: Event | None = None
        self.retention: UnprovenRetention | None = None

    @property
    def stopping(self) -> bool:
        with self.owner.capacity._lock:
            return self._stopping or (
                self._abandon_event is not None and self._abandon_event.is_set()
            )

    def mark_stopping(self) -> None:
        with self.owner.capacity._lock:
            self._stopping = True

    def retain_unproven(self, label: str) -> UnprovenRetention:
        """Keep this operation's resource held because its cleanup is unproven.

        The operation stays stopping and keeps its tool-worker slot until an
        explicit ``abandon`` or restart. The owner's drain is unproven.
        """
        capacity = self.owner.capacity
        with capacity._lock:
            self._stopping = True
            if self.owner._drain_outcome is None:
                self.owner._cleanup_unproven = True
            if self.retention is None:
                self.retention = UnprovenRetention(self, label)
                capacity._retained.append(self.retention)
            return self.retention

    def finish(self) -> None:
        with self.owner.capacity._lock:
            released = self.kind == "tool" and self in self.owner._operations
            self.owner._operations.discard(self)
            callbacks, outcome = self.owner._prune_if_finished()
        self.owner._invoke_callbacks(callbacks, outcome)
        if self.owner.child:
            self.owner.capacity._notify_child_removed(outcome)
        if released and not (self.owner.child and outcome is True):
            self.owner.capacity._notify_tool_available()


def require_workflow_operation(operation: object) -> None:
    """Require the native workflow operation and its original capacity owner."""
    if not isinstance(operation, OwnedOperation):
        raise PermissionError("native workflow operation required")
    require_workflow_capacity(operation.owner.capacity, operation.owner)


def require_workflow_capacity(capacity: object, owner: object = None) -> None:
    """Require native capacity and, when present, its original execution owner."""
    if (
        not isinstance(capacity, RuntimeCapacity)
        or owner is not None
        and (not isinstance(owner, ExecutionOwner) or owner.capacity is not capacity)
    ):
        raise PermissionError("native workflow capacity required")
