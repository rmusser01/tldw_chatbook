"""Core scheduler loop for evaluating and dispatching scheduled tasks."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, asynccontextmanager, contextmanager
from functools import wraps
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional, TYPE_CHECKING

from loguru import logger

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.Metrics.metrics_logger import log_counter
from tldw_chatbook.Utils.persistent_diagnostics import persist_event

# ADR-097 boot ratchet: deferred off the boot path (loads on first use). (emergency_stop imports at its read site.)
# ADR-097 boot ratchet: deferred off the boot path (loads on first use). (scheduler_heartbeat imports at its write site.)
from tldw_chatbook.Scheduling.constants import (
    HANDLER_TIMEOUT_SECONDS,
    MISSED_FIRE_GRACE_SECONDS,
    SCHEDULER_POLL_INTERVAL_SECONDS,
    coerce_positive_float,
)
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import DORMANT_TRANSFER_STATES
from tldw_chatbook.Scheduling.scheduler.queue import (
    PriorityQueue,
    is_server_scoped_owner,
)
from tldw_chatbook.Scheduling.services.briefing_projection import BriefingProjection
from tldw_chatbook.Scheduling.services.watchlist_projection import WatchlistProjection

# dreams phase 1: typing only -- see the matching guard in `queue.py`
# (module-level import would put the Dreams chain on every boot census).
# guardian task 2: same guard for the Guardian projection.
if TYPE_CHECKING:
    from tldw_chatbook.Scheduling.services.dreams_projection import DreamsProjection
    from tldw_chatbook.Scheduling.services.guardian_projection import (
        GuardianProjection,
    )

Handler = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


def _admitted_dispatch(method):
    """Keep a complete scheduler operation admitted through nested dispatch."""

    @wraps(method)
    async def admitted(self, *args, **kwargs):
        async with self._admitted() as allowed:
            if not allowed:
                return False
            return await method(self, *args, **kwargs)

    return admitted


class _OffLoopExecutionScope:
    """One ``execution_scope`` whose entry and release both run on a worker.

    TASK-33620.15.24: storage admission stats and resolves paths and reads
    control records. Entered on the app's event loop, the 30-second tick's two
    admissions held keyboard input for up to ~60 ms. The lease itself has no
    thread affinity, so it is acquired and closed on worker threads and only
    held across the awaited body. That is what this seam relies on: if a
    storage lease ever gains thread affinity, this must change (guarded by
    ``test_scope_lease_acquired_on_one_thread_closes_on_another``).

    A release that overtakes an entry still in flight (its waiter was
    cancelled) marks the scope released; the entry then closes the lease it
    acquired itself, so a cancelled wait can never leak admission.
    """

    def __init__(self, owners: tuple[str, ...], path: Path | None) -> None:
        self._owners = owners
        self._path = path
        self._lock = threading.Lock()
        self._stack: ExitStack | None = None
        self._released = False

    def enter(self) -> bool:
        """Acquire admission (worker thread); False for a refusal."""
        stack = ExitStack()
        # Looked up at call time: the module global is the seam tests replace.
        allowed = stack.enter_context(execution_scope(self._owners, self._path))
        with self._lock:
            if not self._released:
                self._stack = stack
                return allowed
        stack.close()
        return False

    def release(self) -> None:
        """Close the acquired lease (worker thread). Idempotent."""
        with self._lock:
            self._released = True
            stack, self._stack = self._stack, None
        if stack is not None:
            stack.close()


@dataclass(frozen=True)
class QueueReloadToken:
    """Identity for one scheduler queue-reload request."""

    value: int


#: Why a dispatch was late (`_report_lateness_cause`). These three strings are
#: simultaneously branch outcomes, the `cause` label on the
#: `scheduler_dispatch_late` counter, and the vocabulary
#: `Docs/User_Guide/schedules.md` teaches users to read in the logs -- so they
#: get one home rather than being retyped at each site (review of PR #1964).
#: Renaming one here renames it in the metric, which is the point: a label the
#: dashboards know and a branch condition can no longer drift apart.
#:
#: The scheduler was not running when the task was due.
LATENESS_CAUSE_AWAY = "away"
#: The scheduler was running and the preceding tick demonstrably held the loop.
LATENESS_CAUSE_BUSY = "busy"
#: The scheduler was running, and nothing it ran accounts for the delay --
#: the process was not scheduled (suspend, sleep, starved event loop).
LATENESS_CAUSE_STALLED = "stalled"


class SchedulerLoop:
    """Polls the scheduled-task database and dispatches due tasks."""

    #: TASK-26026: task types that get a durable per-dispatch run ledger.
    #: Watchlists already have their own (local_watchlist_runs); these two
    #: are the handlers that lacked one.
    _LEDGER_TASK_TYPES = frozenset({"reminder", "briefing_job"})

    #: TASK-26028: hard bound on a handler's preflight check so it can
    #: never wedge the loop (AC#6).
    _PREFLIGHT_TIMEOUT_SECONDS = 10.0

    #: Hard bound on each startup gate the first dispatch waits for (see
    #: ``first_dispatch_gates``): startup work that hangs delays the first
    #: tick by this much and no more.
    _FIRST_DISPATCH_GATE_TIMEOUT_SECONDS = 10.0

    def __init__(
        self,
        db: Any,
        handlers: dict[str, Handler],
        poll_interval: float = SCHEDULER_POLL_INTERVAL_SECONDS,
        clock: Optional[Callable[[], datetime]] = None,
        watchlist_projection: WatchlistProjection | None = None,
        briefing_projection: BriefingProjection | None = None,
        dreams_projection: "DreamsProjection | None" = None,  # dreams phase 1
        guardian_projection: GuardianProjection | None = None,  # guardian task 2
        queue_reload_interval_ticks: int = 60,
        expected_unhandled_types: frozenset[str] = frozenset(),
        missed_fire_grace_seconds: float = MISSED_FIRE_GRACE_SECONDS,
        handler_timeout_seconds: float | None = HANDLER_TIMEOUT_SECONDS,
        heartbeat_path: Path | None = None,
        emergency_stop_path: Path | None = None,
        on_reminder_dispatched: Callable[[str], None] | None = None,
    ) -> None:
        self.db = db
        self.handlers = handlers
        self.poll_interval = poll_interval
        # UAT finding 3a: the only route from "a reminder just fired" to
        # "the workbench's row repaints" -- `mark_reminder_dispatched`
        # below is where the row's own fired/enabled/next_run_at state
        # actually changes, so this fires AFTER that write, on both the
        # handler-succeeded and handler-failed branches (both call it).
        # Posting from `ReminderHandler.handle` instead (which holds only a
        # toast callable anyway) would race the DB write: that call returns
        # before `mark_reminder_dispatched` runs, so a UI refresh
        # triggered there could reload the pre-fire row. Guarded the same
        # way `on_queue_changed` is guarded elsewhere in this package --
        # a broken callback must never fail a dispatch.
        self.on_reminder_dispatched = on_reminder_dispatched
        # TASK-26025: durable liveness. None uses the default user-data
        # path; injectable for tests. last_success/error persist across
        # ticks so a stalled loop's last state is inspectable.
        self._heartbeat_path = heartbeat_path
        self._emergency_stop_path = emergency_stop_path
        self._last_success_at: datetime | None = None
        self._last_error: str | None = None
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.queue_reload_interval_ticks = queue_reload_interval_ticks
        #: Task types that are queued but deliberately have no handler. Declaring
        #: one suppresses the startup warning below, so that a retired feature
        #: does not look like a misconfiguration on every launch.
        self.expected_unhandled_types = expected_unhandled_types
        #: A dispatch more than this many seconds after its scheduled time is
        #: "late" and records missed-fire state (task-18937). Default 2x the
        #: default poll interval: a running scheduler lands within one poll.
        #: Junk values from editable TOML degrade to the documented default
        #: (review: grace setting bypasses validation).
        self.missed_fire_grace_seconds = coerce_positive_float(
            missed_fire_grace_seconds, MISSED_FIRE_GRACE_SECONDS
        )
        #: Handler execution timeout (task-18939): a handler still running
        #: after this many seconds is cancelled and its dispatch records
        #: ``timed_out`` -- the schedule advances, so a wedged handler cannot
        #: wedge the loop. Zero/negative disables the bound entirely; a task
        #: row's ``timeout_seconds`` overrides per task.
        self.handler_timeout_seconds = coerce_positive_float(
            handler_timeout_seconds
            if handler_timeout_seconds is not None
            else HANDLER_TIMEOUT_SECONDS,
            HANDLER_TIMEOUT_SECONDS,
            allow_zero=True,
        )
        self.running = False
        #: When this loop last started polling, or None while it is not
        #: running (task-19562). Necessary but NOT sufficient to name the
        #: cause of a late dispatch: if a task's scheduled time fell before
        #: this instant the app really was away, but a scheduled time after
        #: it only rules "away" out -- it does not establish that a handler
        #: was what held the loop. `_last_tick_dispatch_seconds` carries that
        #: second half.
        self._running_since: datetime | None = None
        #: How long the previous tick spent dispatching, on the loop's own
        #: clock (review of task-19562). This is the evidence half of the
        #: attribution, and it is what makes "busy" falsifiable rather than
        #: assumed: `tick` freezes `now` at its start, so an over-running
        #: handler cannot make a task in ITS OWN tick look late -- it delays
        #: the NEXT tick. A dispatch is only attributed to a busy scheduler
        #: when the preceding tick demonstrably burned more than the
        #: missed-fire grace. Without this, a suspended machine (lid closed,
        #: app still running, zero handler time consumed) was reported as
        #: "an earlier handler held the loop", which is simply false.
        self._last_tick_dispatch_seconds: float = 0.0
        self._tick_count = 0
        #: TASK-33620.1: the last tick held its due work for the emergency stop.
        self._held_by_emergency_stop = False
        self._reload_condition = threading.Condition()
        self._reload_requested_serial = 0
        self._reload_acknowledged_serial = 0
        self._owner_loop: asyncio.AbstractEventLoop | None = None
        self._reload_event: asyncio.Event | None = None
        self._maintenance_closed = False
        self._maintenance_tasks = {}
        self._maintenance_db_tasks = set()
        #: Strong references to spawned due-retry tasks (ADR-368 B4,
        #: TASK-38579) -- the automation handler's own `_pending`
        #: discipline: a bare `asyncio.create_task` result with nothing
        #: else holding it is only weakly referenced by the event loop.
        self._retry_tasks: set[asyncio.Task[Any]] = set()
        self._maintenance_changed = asyncio.Event()
        self._maintenance_open = asyncio.Event()
        self._maintenance_open.set()
        #: Zero-arg callables returning awaitables that must finish before
        #: the FIRST tick dispatches anything. For startup work that
        #: decides what may be dispatched at all and is started beside this
        #: loop, not before it -- Dreams' boot reconcile stops the watches
        #: of a Dreams the config says is off, and an overdue one must not
        #: be dispatched before that has landed (review of #2921, round 3,
        #: T14a). Registered before ``run`` starts; each is waited for
        #: once, bounded by ``_FIRST_DISPATCH_GATE_TIMEOUT_SECONDS``.
        self.first_dispatch_gates: list[Callable[[], Any]] = []
        # Startup owners may keep individual occurrences held after the
        # responsiveness wait expires. Guards are synchronous and fail closed.
        self.dispatch_guards: list[Callable[[dict[str, Any], str], bool]] = []
        self.queue = PriorityQueue(
            db,
            watchlist_projection=watchlist_projection,
            briefing_projection=briefing_projection,
            dreams_projection=dreams_projection,  # dreams phase 1
            guardian_projection=guardian_projection,  # guardian task 2
        )

    @contextmanager
    def _maintenance_operation(self):
        task = asyncio.current_task()
        depth = self._maintenance_tasks.get(task, 0)
        if self._maintenance_closed and not depth:
            raise RuntimeError("scheduler_maintenance_paused")
        self._maintenance_tasks[task] = depth + 1
        try:
            yield
        finally:
            if depth:
                self._maintenance_tasks[task] = depth
            else:
                del self._maintenance_tasks[task]
            self._maintenance_changed.set()

    @asynccontextmanager
    async def _admitted(self):
        """Hold a maintenance operation and this loop's storage admission.

        The maintenance fence is entered on the loop (no I/O), so a closed
        fence still refuses at once. Admission is resolved and released
        through :meth:`_offload` (TASK-33620.15.24): the body waits for it, so
        nothing runs before admission resolves and a refusal still yields
        False, while the event loop stays free. Both hops are owned by the
        maintenance drain even when their awaiter is cancelled.
        """
        with self._maintenance_operation():
            scope = _OffLoopExecutionScope(("db.scheduled_tasks",), self.db.db_path)
            try:
                yield await self._offload(scope.enter)
            finally:
                await self._offload(scope.release)

    def _maintenance_close_admission(self) -> None:
        """Fence new ticks/manual dispatch; admitted work finishes naturally."""
        self._maintenance_closed = True
        self._maintenance_open.clear()

    async def _maintenance_drain(self, deadline: float) -> bool:
        """Wait without cancelling a dispatch or its persisted outcome."""
        if not self._maintenance_closed:
            raise RuntimeError("scheduler_maintenance_not_closed")
        while self._maintenance_tasks or self._maintenance_db_tasks:
            self._maintenance_changed.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                await asyncio.wait_for(self._maintenance_changed.wait(), remaining)
            except TimeoutError:
                return False
        return True

    def _maintenance_resume(self) -> None:
        """Reopen after the capture coordinator releases storage maintenance."""
        self._maintenance_closed = False
        self._maintenance_open.set()

    async def wait_for_maintenance_admission(self) -> bool:
        """Wait until storage maintenance lets new work in.

        The public seam for work that writes the stores this loop works
        on without being dispatched by it -- Dreams' boot reconcile
        (review of #2921, round 4). It used to wait on the private
        ``_maintenance_open`` event, which :meth:`stop` also sets to wake
        this loop's own waiters while a capture may still be open.

        Returns:
            True when admission is open. False when the wait ended only
            because the loop was stopped with admission still closed: the
            caller must hold, not write under the capture.
        """
        await self._maintenance_open.wait()
        return not self._maintenance_closed

    async def _offload(self, callback, *args, **kwargs):
        """Retain ownership of worker work even when its awaiter is cancelled."""
        task = asyncio.create_task(asyncio.to_thread(callback, *args, **kwargs))
        self._maintenance_db_tasks.add(task)

        def finished(completed):
            self._maintenance_db_tasks.discard(completed)
            self._maintenance_changed.set()
            if not completed.cancelled():
                # Observe errors if the original awaiter was cancelled. An
                # ordinary await still receives the original exception.
                completed.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def _load_queue(self) -> None:
        """Materialize installed projections and retire their worker caches."""
        from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

        queue = self.queue
        databases = set()
        if type(queue) is PriorityQueue:
            for projection in (queue.watchlist_projection, queue.briefing_projection):
                if type(projection) in (WatchlistProjection, BriefingProjection):
                    db = projection.subscriptions_db
                    if type(db) is SubscriptionsDB and not db.is_memory_db:
                        databases.add(db)

        def load():
            with (
                execution_scope(("db.scheduled_tasks",), self.db.db_path) as allowed,
                ExitStack() as retirement,
            ):
                if not allowed:
                    return
                for db in databases:
                    retirement.callback(db.close)
                queue.load()

        await self._offload(load)

    def request_reload(self) -> QueueReloadToken:
        """Ask the loop to reload the queue and return its request identity.

        Without this, a reminder created mid-session sits in the database for
        up to ``queue_reload_interval_ticks`` polls (~30 minutes at the
        defaults) before the periodic reload picks it up -- and under
        task-18937's missed-fire accounting, that delay would be reported as
        a false "missed while away" the moment the task finally dispatched.
        The service layer calls this from mutation workers. Serial allocation
        and wake-up state are synchronized because those workers are not the
        scheduler's asyncio thread.
        """
        with self._reload_condition:
            self._reload_requested_serial += 1
            token = QueueReloadToken(self._reload_requested_serial)
            owner_loop = self._owner_loop
            reload_event = self._reload_event

        if owner_loop is not None and reload_event is not None:
            try:
                owner_loop.call_soon_threadsafe(
                    self._wake_for_reload, token.value, reload_event
                )
            except RuntimeError:
                # The owning event loop can close between the synchronized
                # snapshot and call_soon_threadsafe. The durable DB write still
                # stands; a later scheduler start will load and acknowledge it.
                pass
        return token

    def _wake_for_reload(self, serial: int, reload_event: asyncio.Event) -> None:
        """Wake the owning loop only while ``serial`` still needs a load."""
        with self._reload_condition:
            should_wake = (
                reload_event is self._reload_event
                and serial > self._reload_acknowledged_serial
            )
        if should_wake:
            reload_event.set()

    def wait_for_reload_blocking(self, token: QueueReloadToken, timeout: float) -> bool:
        """Block for at most ``timeout`` seconds for ``token`` to be loaded."""
        deadline = time.monotonic() + max(timeout, 0.0)
        with self._reload_condition:
            while self._reload_acknowledged_serial < token.value:
                if not self.running:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._reload_condition.wait(remaining)
            return True

    async def wait_for_reload(self, token: QueueReloadToken, timeout: float) -> bool:
        """Wait asynchronously and boundedly for ``token`` to be loaded."""
        return await asyncio.to_thread(
            self.wait_for_reload_blocking, token, timeout=timeout
        )

    async def _reload_queue(self) -> None:
        """Load the queue and acknowledge only requests covered by that load."""
        with self._reload_condition:
            covered_serial = self._reload_requested_serial
        await self._load_queue()
        with self._reload_condition:
            self._reload_acknowledged_serial = max(
                self._reload_acknowledged_serial, covered_serial
            )
            self._reload_condition.notify_all()

    def report_configuration(self) -> None:
        """Log what this scheduler will and will not run, once, at startup.

        Watchlist checks silently did nothing for the entire life of the feature
        because a running scheduler and an unwired one looked identical from
        outside: the handler was registered only behind a flag that shipped
        false, and each dropped task produced one warning per poll that nobody
        read (TASK-1210, TASK-1212).

        Two things are reported: which handlers exist, so a wired scheduler can
        be recognised at all, and which queued work has nowhere to go, so a
        misconfiguration surfaces where it was made rather than where it bites.
        """
        registered = sorted(self.handlers)
        logger.info(
            "Scheduler starting: {count} handler(s) registered ({names}), "
            "poll interval {interval}s, {queued} task(s) queued",
            count=len(registered),
            names=", ".join(registered) or "none",
            interval=self.poll_interval,
            queued=len(self.queue),
        )

        queued_types = {
            task.get("type", "reminder") for task in getattr(self.queue, "_items", [])
        }
        orphaned = sorted(
            queued_types - set(self.handlers) - set(self.expected_unhandled_types)
        )
        if orphaned:
            logger.warning(
                "Scheduler has queued work it cannot run: no handler registered "
                "for task type(s) {types}. These tasks will be discarded on every "
                "poll and their schedules will never fire.",
                types=", ".join(orphaned),
            )

        # TASK-1240. The same fact the log line above states, put on disk:
        # discovering that watchlist checks never ran (TASK-1210) took a runtime
        # import trace and a seeded database probe, and should have taken this.
        #
        # Wrapped like the five sites in app.py/Logging_Config.py. The component
        # here is the literal "scheduling", so `persist_event`'s token guard
        # cannot fire today -- but this call sits on `Scheduler.run()`'s path,
        # before the poll loop starts, and the invariant is the same everywhere:
        # diagnostics must never break the thing they observe.
        try:
            persist_event(
                "scheduling",
                "scheduler_configured",
                item_count=len(registered),
                status="unhandled_types" if orphaned else "ok",
            )
        except Exception:
            pass

    async def run(self) -> None:
        """Run the scheduler until :meth:`stop` is called.

        The running window is closed HERE, not in `stop()` (review of PR
        #1964). `stop()` is a request -- `app.py` calls it and only then
        cancels the worker -- so it can land while a tick is still walking its
        due list. Clearing `_running_since` there made every remaining dispatch
        in that tick report `away`, i.e. claimed an absent scheduler for one
        that was visibly dispatching. The `finally` closes the window at the
        moment the loop actually leaves, including on cancellation, which is
        the only instant the claim is true.
        """
        owner_loop = asyncio.get_running_loop()
        with self._reload_condition:
            self.running = True
            self._owner_loop = owner_loop
            self._reload_event = asyncio.Event()
        self._running_since = self.clock()
        try:
            while self.running:
                await self._maintenance_open.wait()
                if not self.running:
                    return
                if not self._maintenance_closed:
                    break
                self._maintenance_open.clear()
            async with self._admitted() as allowed:
                if not allowed:
                    return
                await self._reload_queue()
                self.report_configuration()
                # TASK-26026: before dispatching anything, fail any run rows left
                # `running` by a prior process exit (AC#4) and prune history to
                # its retention bound (AC#3). Runs before the poll loop starts,
                # so no live run of THIS process can be wrongly failed -- no row
                # boundary needed (unlike the watchlist sweep, which runs
                # alongside live work). Never lets maintenance break startup.
                await self._reconcile_and_prune_run_ledger()
            await self._await_first_dispatch_gates()
            while self.running:
                await self._maintenance_open.wait()
                if not self.running:
                    break
                if self._maintenance_closed:
                    self._maintenance_open.clear()
                    continue
                reload_event = self._reload_event
                if reload_event is None:
                    break
                # Clear at the START of an iteration. Clearing after tick()
                # would erase a worker-thread request that arrived while a
                # handler was active and then put the loop to sleep for a full
                # poll interval despite the still-pending serial.
                reload_event.clear()
                async with self._admitted() as allowed:
                    if not allowed:
                        return
                    if self._maintenance_closed or not self.running:
                        # Admission resolves off the loop, so a pause or stop()
                        # can land while it does. This tick had not begun:
                        # skip it, and let the loop top hold or exit.
                        continue
                    if (
                        self._tick_count > 0
                        and self._tick_count % self.queue_reload_interval_ticks == 0
                    ):
                        await self._reload_queue()
                    with self._reload_condition:
                        reload_pending = (
                            self._reload_requested_serial
                            > self._reload_acknowledged_serial
                        )
                    if reload_pending:
                        await self._reload_queue()
                    self._tick_count += 1
                    await self.tick()
                with self._reload_condition:
                    reload_pending = (
                        self._reload_requested_serial > self._reload_acknowledged_serial
                    )
                if reload_pending:
                    continue
                try:
                    await asyncio.wait_for(
                        reload_event.wait(), timeout=self.poll_interval
                    )
                except asyncio.TimeoutError:
                    pass
        finally:
            self._running_since = None
            with self._reload_condition:
                self.running = False
                self._owner_loop = None
                self._reload_event = None
                self._reload_condition.notify_all()

    async def _await_first_dispatch_gates(self) -> None:
        """Wait, bounded, for the startup gates before the first tick.

        Outside the maintenance operation on purpose: a gate that is slow
        to open must not hold a backup capture's drain open with it. A
        gate that times out or raises is logged and passed -- startup work
        that fails or hangs must never stop the scheduler.

        Individual startup owners retain per-task dispatch guards after this
        bounded wait. A timeout keeps unrelated work responsive without
        authorizing the pending owner's occurrences.
        """
        gates, self.first_dispatch_gates = self.first_dispatch_gates, []
        for gate in gates:
            try:
                await asyncio.wait_for(
                    gate(), timeout=self._FIRST_DISPATCH_GATE_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning(
                    "Scheduler: a startup gate did not open within {}s; "
                    "dispatching anyway",
                    self._FIRST_DISPATCH_GATE_TIMEOUT_SECONDS)
            except Exception as exc:  # noqa: BLE001 - never stops the loop
                logger.warning(
                    "Scheduler: a startup gate failed: {}", type(exc).__name__)

    @_admitted_dispatch
    async def tick(self) -> None:
        """Evaluate once and dispatch any due tasks.

        The dispatch span is measured (review of task-19562) because it is
        the only evidence that distinguishes a loop held by its own handlers
        from a process that was not scheduled at all -- see
        `_report_lateness_cause`. Recorded in a `finally` so a raising
        handler cannot leave the previous tick's figure standing.
        """
        now = self.clock()
        tick_error: str | None = None
        try:
            await self._dispatch_due(now)
        except Exception as exc:  # noqa: BLE001 -- captured for the heartbeat
            # TASK-26025 AC#3: the last error is RETAINED and surfaced, not
            # only logged. Re-raised after recording so existing behavior
            # (the run loop's own handling) is unchanged.
            tick_error = f"{type(exc).__name__}: {exc}"[:500]
            raise
        finally:
            self._last_tick_dispatch_seconds = max(
                (self.clock() - now).total_seconds(), 0.0
            )
            # TASK-31507: the heartbeat write is blocking file I/O (mkstemp +
            # rename); it must not run on the event loop. Awaited so a reader
            # observing the finished tick always sees its heartbeat.
            heartbeat = asyncio.ensure_future(
                self._offload(self._record_heartbeat, now, error=tick_error)
            )
            try:
                await asyncio.shield(heartbeat)
            except asyncio.CancelledError:
                # Shutdown cancels tick() while it awaits the write (Qodo
                # #2399 finding 2). The thread cannot be cancelled and must
                # not mutate heartbeat state after the scheduler reports
                # stopped, so wait for the started write to finish before
                # propagating -- a reader observing the stopped scheduler
                # then still sees this tick's heartbeat, not the previous
                # one. A second cancellation while waiting abandons the
                # wait: a forced double-cancel outranks the guarantee.
                try:
                    await asyncio.wait({heartbeat})
                    if heartbeat.done() and not heartbeat.cancelled():
                        heartbeat.exception()  # consume; observation never raises
                except Exception:  # noqa: BLE001 -- best effort under cancel
                    pass
                raise
            except Exception:  # noqa: BLE001 -- observation never breaks the loop
                logger.debug("scheduler heartbeat offload failed")

    def _record_heartbeat(self, tick_at: datetime, *, error: str | None) -> None:
        """Persist one liveness snapshot (TASK-26025). Never raises."""
        if error is None:
            self._last_success_at = tick_at
        else:
            self._last_error = error
        try:
            from tldw_chatbook.Scheduling.scheduler_heartbeat import (  # ADR-097 boot ratchet: deferred off the boot path (loads on first use).
                SchedulerHeartbeat,
                default_heartbeat_path,
                write_heartbeat,
            )

            path = self._heartbeat_path or default_heartbeat_path()
        except Exception:  # noqa: BLE001 -- resolution must not mask a tick error
            return
        write_heartbeat(
            path,
            SchedulerHeartbeat(
                last_tick_at=tick_at,
                last_success_at=self._last_success_at,
                last_error=self._last_error,
                poll_interval=self.poll_interval,
                tick_count=self._tick_count,
                held_by_emergency_stop=getattr(
                    self, "_held_by_emergency_stop", False
                ),
            ),
        )

    async def _emergency_stopped(self) -> bool:
        """Whether the global emergency stop holds new dispatches (26004).

        The whole check runs off the event loop: the stop-state read is
        blocking file I/O (TASK-31507), and resolving the default path is a
        guarded config read that can enter storage admission
        (TASK-33620.15.24; live, 98 ms on the loop in one tick). Fail-safe is
        preserved: a refused lookup or a failed read reads as stopped,
        holding work rather than proceeding on doubt.
        """
        try:
            return await self._offload(self._read_emergency_stop)
        except Exception:  # noqa: BLE001 -- doubt holds work (AC#4 of 26004)
            return True

    def _read_emergency_stop(self) -> bool:
        """Resolve the stop path and read its state (worker thread).

        The deferred import sits inside this guarded hop too, so a failure to
        import the stop module also reads as stopped (it used to raise out of
        the tick): the fail-safe direction, holding work on doubt.
        """
        # ADR-097 boot ratchet: deferred off the boot path (loads on first use).
        from tldw_chatbook.emergency_stop import (
            default_emergency_stop_path,
            is_emergency_stopped,
        )

        # Config can refuse this lookup when native backup intent arrives
        # before local scheduler settlement. An unknown stop state holds
        # dispatch just like an unreadable sentinel; the next tick retries.
        # Resolved fresh, not through the stop module's cached path
        # (TASK-33620.1.1): this guarded config read is refused while a native
        # backup intent is pending, and that refusal is what holds dispatch
        # (Tests/Backup_Recovery/test_scheduler_native_pause_intent.py).
        path = getattr(self, "_emergency_stop_path", None) or (
            default_emergency_stop_path()
        )
        return is_emergency_stopped(path)

    async def _reconcile_and_prune_run_ledger(self) -> None:
        """Startup maintenance for the TASK-26026 run ledger. Never raises."""
        if not hasattr(self.db, "fail_interrupted_task_runs"):
            return
        try:
            failed = await self._offload(
                self.db.fail_interrupted_task_runs, now=self.clock()
            )
            if failed:
                logger.info(
                    "run-ledger reconcile: failed {n} interrupted run(s)", n=failed
                )
            await self._offload(self.db.prune_task_runs)
        except Exception:  # noqa: BLE001 -- maintenance never breaks startup
            logger.opt(exception=True).debug("run-ledger maintenance failed")

    async def _dispatch_due(self, now: datetime) -> None:
        """Dispatch everything due at ``now`` (the tick's frozen clock).

        TASK-26004: the global emergency stop is checked BEFORE draining the
        due queue, so a stop holds new dispatches without consuming them --
        held tasks stay queued and fire when the stop clears (AC#1/#2/#6).
        Fail-safe: an unreadable stop state reads as stopped, so a doubt
        holds work rather than proceeding (AC#4).
        """
        # TASK-33620.1: the heartbeat this tick writes says whether it held.
        self._held_by_emergency_stop = await self._emergency_stopped()
        if self._held_by_emergency_stop:
            logger.debug("scheduler: emergency stop active; holding due dispatches")
            return
        due = self.queue.pop_due(now)
        for task in due:
            task_type = task.get("type", "reminder")
            task_id = task.get("id")
            handler = self.handlers.get(task_type)
            if handler is None:
                # Counted separately from tasks that ran, so "the scheduler is
                # busy" and "the scheduler is discarding everything" are
                # distinguishable in metrics rather than only in a log line that
                # repeats every poll (TASK-1212).
                log_counter(
                    "scheduler_tasks_unhandled",
                    labels={"task_type": task_type},
                )
                logger.warning(
                    "No handler registered for task type {task_type}; skipping task {task_id}",
                    task_type=task_type,
                    task_id=task_id,
                )
                continue
            if not await self._still_armable(task, task_type):
                continue
            await self.dispatch_reminder(task, handler, task_type, now)
        # ADR-368 B4 (TASK-38579): after fresh occurrences, fire automation
        # retry-ladder runs whose `next_retry_at` has passed. Same admission
        # and emergency-stop posture as the dispatches above -- this whole
        # method runs inside `tick`'s maintenance/execution admission
        # wrappers, and the early return above holds retries under a stop
        # exactly as it holds new dispatches.
        await self._dispatch_due_retries(now)

    async def _dispatch_due_retries(self, now: datetime) -> None:
        """Spawn one automation ladder retry per due run row (ADR-368 B4).

        A new per-tick scan (no precedent existed: the missed-fire work of
        task-18937 is dispatch-time, not a scan), read off the event loop
        through `_offload`. Each retry spawns as its own task rather than
        being awaited inline -- the handler's own spawn discipline, so a
        slow provider behind one retry cannot stall every other due task
        behind it. `run_retry` re-checks ownership/armability and the
        overlap claim at fire time; a collision consumes nothing and the
        next tick re-finds the still-due row.
        """
        # `getattr`, not attribute access: `test_scheduler_heartbeat`
        # hand-wires loop instances via `__new__` with no `db`/`handlers`
        # (minimal fixtures avoiding the ctor's DB deps), and an empty
        # due queue never touched either attribute before this scan --
        # the scan must keep that true (it has nothing to do without a
        # DB seam anyway).
        db = getattr(self, "db", None)
        if db is None or not hasattr(db, "list_due_automation_retries"):
            return
        handler = getattr(self, "handlers", {}).get("automation_definition")
        run_retry = getattr(handler, "run_retry", None)
        if not callable(run_retry):
            return
        try:
            due_retries = await self._offload(db.list_due_automation_retries, now)
        except Exception:  # noqa: BLE001 -- the scan never breaks the tick
            logger.opt(exception=True).debug("due-automation-retry scan failed")
            return
        for run_row in due_retries:
            retry_task = asyncio.create_task(
                run_retry(run_row),
                name=f"automation_retry_{run_row.get('id')}",
            )
            self._retry_tasks.add(retry_task)
            retry_task.add_done_callback(self._retry_tasks.discard)

    #: Which DB reader re-validates a queued row at dispatch time, per
    #: queue task type. Projection rows (watchlist/briefing jobs) have no
    #: DB row of their own and are absent here -- they are never
    #: transferable, so there is nothing to re-check.
    _ARMABILITY_READERS = {
        "reminder": "get_reminder_task",
        "automation_definition": "get_automation_definition",
    }

    async def _still_armable(self, task: dict[str, Any], task_type: str) -> bool:
        """Re-read a due row's ownership/transfer state right before firing.

        `PriorityQueue.load()` snapshots armable rows and `pop_due` then
        filters that in-memory list by `next_run_at` alone, so
        `owner_id`/`transfer_state` are never re-read between the snapshot
        and the actual dispatch. A transfer push landing inside that
        window -- it CASes the row to `to_server_sent` and creates the
        server task while an earlier task in the same due list is being
        awaited -- left the loop dispatching a row that was, by then, live
        on the server: one local fire plus one server fire, the exact
        double execution §3 exists to prevent (final review I6). The
        manual run-now path already had this guard
        (`run_reminder_now`/`SchedulingService.run_reminder_now`); this is
        the same check on the scheduled path.

        A queued reminder must still exist, be enabled, and own the selected
        occurrence. Refresh its payload from that row before invoking the handler.
        Other task types retain their ownership check, including on a failed read.

        Deliberately NOT atomic with the dispatch that follows: a run
        that starts before the disarming CAS completes is the case spec
        §6.4 closes on -- "an in-flight local run at transfer time
        completes and writes its result locally -- disarming stops *new*
        dispatches only. Harmless and stated." This guard minimizes new
        dispatches; making check+dispatch a single critical section would
        buy nothing the spec asks for, at the cost of holding a lock
        across a handler's whole runtime.
        """
        reader_name = self._ARMABILITY_READERS.get(task_type)
        task_id = task.get("id")
        if reader_name is None or not task_id:
            return True
        reader = getattr(self.db, reader_name, None)
        if reader is None:
            return True
        try:
            row = await self._offload(reader, task_id)
        except Exception:  # noqa: BLE001
            logger.exception("Dispatch-time re-check failed for task {task_id}", task_id=task_id)
            return task_type != "reminder"
        if not row:
            return task_type != "reminder"

        if is_server_scoped_owner(row.get("owner_id")):
            reason = "ownership moved to the server"
        elif row.get("transfer_state") in DORMANT_TRANSFER_STATES:
            reason = "a transfer is in progress"
        elif task_type == "reminder":
            # A pop removes an entire batch from the live queue. Reconcile the
            # captured occurrence with the authoritative row after earlier
            # handlers have yielded, including a manual run consuming its slot.
            if not row.get("enabled") or row.get("next_run_at") != task.get("next_run_at"):
                return False
            task.update(row)
            return True
        else:
            return True

        log_counter(
            "scheduler_tasks_skipped",
            labels={"task_type": task_type, "cause": "transfer"},
        )
        logger.info(
            "Skipping due task {task_id}: {reason} since the queue snapshot",
            task_id=task_id,
            reason=reason,
        )
        return False

    @_admitted_dispatch
    async def dispatch_reminder(
        self,
        task: dict[str, Any],
        handler: Handler,
        task_type: str,
        now: datetime,
        *,
        scheduled: bool = True,
    ) -> bool:
        """Run one task's handler and record the dispatch outcome.

        This is the single dispatch seam shared by ``tick`` and
        ``run_reminder_now`` (task-18938): handler await, then
        ``mark_reminder_dispatched`` with this loop's clock and missed-fire
        grace. Returns True when the handler succeeded.

        The handler await is bounded by the execution timeout
        (task-18939): the task row's ``timeout_seconds`` override when set,
        else the loop's ``handler_timeout_seconds`` default; ``None``/zero/
        negative disables the bound. A timeout cancels the handler and
        records the distinct terminal status ``timed_out`` -- the schedule
        still advances, so a wedged handler can never wedge the loop.

        Args:
            task: The queue/task row being dispatched.
            handler: The registered handler for ``task_type``.
            task_type: The task's type key (``"reminder"`` for DB rows).
            now: The dispatch time (the loop's clock for scheduled runs;
                the caller's "now" for manual runs).
            scheduled: False for a manual "Run now". Lateness is not
                attributed for those: a manual run of an overdue task is
                late by definition and by the user's own choice, so
                reporting it as a loop-blocking delay would be noise
                dressed as a diagnostic.
        """
        try:
            if any(not guard(task, task_type) for guard in self.dispatch_guards):
                return False
        except Exception as exc:  # noqa: BLE001 - uncertain admission fails closed
            logger.warning("Scheduler startup dispatch admission unavailable: {}", type(exc).__name__)
            return False
        task_id = task.get("id")
        if scheduled:
            self._report_lateness_cause(task, task_type, now)
        # TASK-26026: open a durable run row for ledgered types (excluding
        # server-scoped rows, whose history is server-authoritative per
        # ADR-077 -- AC#6). Never lets a ledger write break dispatch.
        run_id = await self._begin_run_ledger(task, task_type, task_id, now)
        # TASK-26028: a handler may declare a preflight that runs immediately
        # before dispatch. A failed preflight is a DISTINCT, legible outcome
        # (never runs the handler), records a grouped incident (told once per
        # condition), and keeps the task visibly needing attention.
        preflight_reason = await self._run_preflight(handler, task)
        if preflight_reason is not None:
            await self._finish_run_ledger(
                run_id, "preflight_failed", now, error=preflight_reason
            )
            self._record_preflight_incident(task, task_type, task_id, preflight_reason)
            # AC#3 (review minor #2): a failed preflight must NOT consume the
            # occurrence -- calling mark_reminder_dispatched would disable a
            # one_time reminder forever (enabled=False, next_run_at=None),
            # hiding the very problem the preflight surfaced. The task stays
            # due so it retries once the precondition is fixed; the grouped
            # incident (recorded above) prevents notification spam. It never
            # ran, so there is no dispatch to record on the task row.
            return False
        timeout = self._effective_timeout_seconds(task)
        timed_out = False
        try:
            if timeout is not None and timeout > 0:
                await asyncio.wait_for(handler(task), timeout=timeout)
            else:
                await handler(task)
        except asyncio.TimeoutError:
            timed_out = True
            log_counter(
                "scheduler_tasks_timed_out",
                labels={"task_type": task_type},
            )
            logger.warning(
                "{task_type} handler timed out for task {task_id} after "
                "{timeout}s; cancelling and advancing the schedule",
                task_type=task_type,
                task_id=task_id,
                timeout=timeout,
            )
        except Exception as exc:
            logger.exception(
                "{task_type} handler failed for task {task_id}",
                task_type=task_type,
                task_id=task_id,
            )
            await self._finish_run_ledger(
                run_id, "failed", now, error=f"{type(exc).__name__}: {exc}"
            )
            if task_type == "reminder" and task_id:
                await self._offload(
                    self.db.mark_reminder_dispatched,
                    task_id,
                    now,
                    False,
                    grace_seconds=self.missed_fire_grace_seconds,
                )
                self._notify_reminder_dispatched(task_id)
            return False

        await self._finish_run_ledger(
            run_id,
            "timed_out" if timed_out else "completed",
            now,
            error="handler cancelled at execution deadline" if timed_out else None,
        )
        if task_type == "reminder" and task_id:
            await self._offload(
                self.db.mark_reminder_dispatched,
                task_id,
                now,
                not timed_out,
                grace_seconds=self.missed_fire_grace_seconds,
                timed_out=timed_out,
            )
            self._notify_reminder_dispatched(task_id)
        return not timed_out

    def _notify_reminder_dispatched(self, task_id: Any) -> None:
        """Tell the app a reminder's row just changed (finding 3a).

        Called once `mark_reminder_dispatched` has actually committed, on
        both the success/timed-out and handler-failed paths -- either
        one can flip the row's bucket (fired, or still armed for retry).
        Never allowed to fail the dispatch: same tolerance
        `SchedulingService.on_queue_changed` already applies to its own
        callback. `getattr` (not `self.on_reminder_dispatched` directly):
        several existing tests build a `SchedulerLoop` via
        `SchedulerLoop.__new__(...)` and hand-set only the attributes
        they need, bypassing `__init__` entirely -- this must not raise
        `AttributeError` for those.
        """
        callback = getattr(self, "on_reminder_dispatched", None)
        if callback is None:
            return
        try:
            callback(task_id)
        except Exception:  # noqa: BLE001 -- a broken callback must not break dispatch
            logger.exception(
                "on_reminder_dispatched callback failed for task {task_id}",
                task_id=task_id,
            )

    async def _begin_run_ledger(
        self, task: dict[str, Any], task_type: str, task_id: Any, now: datetime
    ) -> int | None:
        """Open a run-ledger row for a ledgered, non-server-scoped task."""
        if (
            task_type not in self._LEDGER_TASK_TYPES
            or not task_id
            or is_server_scoped_owner(task.get("owner_id"))
            or not hasattr(self.db, "begin_task_run")
        ):
            return None
        try:
            return await self._offload(
                self.db.begin_task_run, str(task_id), task_type, now
            )
        except Exception:  # noqa: BLE001 -- the ledger never breaks dispatch
            logger.opt(exception=True).debug("run-ledger begin failed")
            return None

    async def _finish_run_ledger(
        self, run_id: int | None, status: str, now: datetime, *, error: str | None
    ) -> None:
        """Close a run-ledger row with its terminal status."""
        if run_id is None or not hasattr(self.db, "finish_task_run"):
            return
        try:
            await self._offload(
                self.db.finish_task_run, run_id, status, now, error=error
            )
        except Exception:  # noqa: BLE001 -- the ledger never breaks dispatch
            logger.opt(exception=True).debug("run-ledger finish failed")

    async def _run_preflight(self, handler: Handler, task: dict[str, Any]):
        """Run a handler's optional preflight; return a reason string on
        failure, or None to proceed (TASK-26028).

        Bounded so a preflight cannot itself wedge the loop (AC#6), and
        never raises out -- a preflight that errors is treated as a
        proceed, not a false block (the handler's own failure handling
        then applies).
        """
        preflight = getattr(handler, "preflight", None)
        if not callable(preflight):
            return None
        try:
            if asyncio.iscoroutinefunction(preflight):
                result = await asyncio.wait_for(
                    preflight(task), timeout=self._PREFLIGHT_TIMEOUT_SECONDS
                )
            else:
                # Qodo #6 (PR #2301): a SYNC preflight ran inline on the
                # scheduler loop, so a blocking one wedged every dispatch and
                # heartbeat and the timeout could never interrupt it. Run it
                # off-loop under the same bound. (On timeout the worker
                # thread finishes in the background; the loop proceeds.)
                result = await asyncio.wait_for(
                    self._offload(preflight, task),
                    timeout=self._PREFLIGHT_TIMEOUT_SECONDS,
                )
                if asyncio.iscoroutine(result):
                    # a non-async callable can still return a coroutine
                    result = await asyncio.wait_for(
                        result, timeout=self._PREFLIGHT_TIMEOUT_SECONDS
                    )
        except Exception:  # noqa: BLE001 -- a broken preflight never blocks dispatch
            logger.opt(exception=True).debug("preflight check raised; proceeding")
            return None
        ok, reason = result if isinstance(result, tuple) else (bool(result), "")
        if ok:
            return None
        return str(reason or "preflight check failed")

    def _record_preflight_incident(
        self, task: dict[str, Any], task_type: str, task_id: Any, reason: str
    ) -> None:
        """Record a grouped incident for a preflight failure (TASK-26028
        AC#4, composing with TASK-26027). Never breaks dispatch."""
        if (
            not task_id
            or is_server_scoped_owner(task.get("owner_id"))
            or not hasattr(self.db, "record_task_failure")
        ):
            return
        try:
            from tldw_chatbook.Scheduling.task_incidents import (
                normalize_error_signature,
            )

            self.db.record_task_failure(
                str(task_id),
                task_type,
                normalize_error_signature(f"preflight: {reason}"),
                self.clock(),
            )
        except Exception:  # noqa: BLE001 -- incident recording never breaks dispatch
            logger.opt(exception=True).debug("preflight incident record failed")

    def _report_lateness_cause(
        self, task: dict[str, Any], task_type: str, now: datetime
    ) -> str | None:
        """Name why this dispatch is late, while the loop still knows.

        task-19562. `tick` awaits every due handler serially and inline, so
        one slow handler pushes every task behind it past the missed-fire
        grace -- a watchlist check may run for the whole 300 s execution
        timeout against a 60 s grace. The row that results is
        indistinguishable from one produced by the app being closed, and the
        UI said so out loud ("the scheduler was not running at the scheduled
        time") for a scheduler that had never stopped.

        The row cannot carry the difference without a schema change, but the
        loop can state it here. Two facts are needed, and the first version
        of this used only one:

        * `_running_since` -- a scheduled time BEFORE it means the app was
          genuinely away. This half rules "away" in or out and is sound.
        * `_last_tick_dispatch_seconds` -- the review of task-19562 measured
          the missing half. `scheduled_at >= _running_since` alone was being
          reported as "an earlier handler in the same tick held the loop",
          and that was false twice over. A suspended machine (lid closed, app
          still running) consumes ZERO handler time and produced exactly that
          warning; and `tick` freezes `now` at its start, so a handler can
          never make a task in its OWN tick look late -- it delays the NEXT
          tick. "busy" therefore now requires the evidence: the preceding
          tick must itself have burned more than the missed-fire grace.

        When the scheduler was up but nothing it did explains the delay, the
        honest answer is neither -- the process was not scheduled (suspend,
        sleep, or a starved event loop). That is reported as ``"stalled"``
        rather than folded into a cause it is not.

        The counter makes the causes separable in metrics; the UI copy
        deliberately claims none of them (see `scheduling/task_detail.py`).

        Returns:
            ``"busy"`` (late, and the previous tick demonstrably held the
            loop), ``"stalled"`` (late, scheduler was up, nothing it ran
            accounts for it), ``"away"`` (late, scheduler was not up at the
            scheduled time), or None when not late.
        """
        scheduled_raw = task.get("next_run_at")
        if not isinstance(scheduled_raw, str) or not scheduled_raw:
            return None
        try:
            scheduled_at = datetime.fromisoformat(scheduled_raw)
        except ValueError:
            return None
        if scheduled_at.tzinfo is None:
            scheduled_at = scheduled_at.replace(tzinfo=timezone.utc)
        late_by = (now - scheduled_at).total_seconds()
        if late_by <= self.missed_fire_grace_seconds:
            return None

        running_since = self._running_since
        held_seconds = self._last_tick_dispatch_seconds
        if running_since is None or scheduled_at < running_since:
            cause = LATENESS_CAUSE_AWAY
        elif held_seconds > self.missed_fire_grace_seconds:
            cause = LATENESS_CAUSE_BUSY
        else:
            cause = LATENESS_CAUSE_STALLED
        log_counter(
            "scheduler_dispatch_late",
            labels={"task_type": task_type, "cause": cause},
        )
        if cause == LATENESS_CAUSE_BUSY:
            logger.warning(
                "Scheduled task dispatched late because the preceding tick exceeded "
                "the grace period; this is not a missed fire"
            )
        elif cause == LATENESS_CAUSE_STALLED:
            logger.warning(
                "Scheduled task dispatched late while the scheduler was active "
                "without attributable handler delay; this is not a missed fire"
            )
        return cause

    def _effective_timeout_seconds(self, task: dict[str, Any]) -> float | None:
        """Resolve the execution timeout for one task (task-18939).

        The task row's ``timeout_seconds`` wins when present and positive;
        zero or negative on the ROW also disables the bound (an explicit
        per-task opt-out), while a NULL row falls back to the loop's
        ``handler_timeout_seconds`` default (itself disabled by
        zero/negative config).
        """
        row_override = task.get("timeout_seconds")
        if isinstance(row_override, (int, float)) and not isinstance(
            row_override, bool
        ):
            if row_override <= 0:
                return None
            return float(row_override)
        default = self.handler_timeout_seconds
        if default is None or default <= 0:
            return None
        return float(default)

    @_admitted_dispatch
    async def run_reminder_now(self, task_id: str) -> bool:
        """Dispatch one reminder immediately, bypassing the poll wait.

        The manual "Run now" path (task-18938). Uses the SAME dispatch seam
        as ``tick`` and the SAME handler the scheduler would use, so a
        manual run is a real dispatch: a recurring task's next occurrence is
        computed and persisted, a one_time task is consumed exactly as a
        scheduled firing would consume it. Works on disabled tasks --
        manual intent outranks the schedule -- without re-enabling them.

        No-duplicate guard: a task sitting in the live queue is popped
        first, so a manual run and a pending scheduled occurrence cannot
        both dispatch it. The queue is reloaded after, reconciling the
        post-dispatch next_run_at.

        Returns True when the handler succeeded; False for a missing task,
        no registered reminder handler, or a handler failure (each also
        reported through the task's ``last_status`` where applicable).
        """
        handler = self.handlers.get("reminder")
        if handler is None:
            logger.warning(
                "Manual reminder run refused for task {task_id}: no reminder "
                "handler registered",
                task_id=task_id,
            )
            return False

        self.queue.remove(task_id)
        row = await self._offload(self.db.get_reminder_task, task_id)
        if row is None:
            return False

        # ADR-077 decision 1: server-scoped rows are the server's to
        # execute. A local manual run would either double-execute against
        # the server's own firing or consume a row this side never owns --
        # refuse honestly rather than dispatch on the wrong side.
        if is_server_scoped_owner(row.get("owner_id")):
            logger.warning(
                "Manual reminder run refused for task {task_id}: "
                "server-scoped rows are executed by the server (ADR-077)",
                task_id=task_id,
            )
            return False

        # spec §6.1 ruling 2: a row actually sent to the server (or a
        # dormant server-release copy) is not this side's to run. Same
        # guard `SchedulingService.run_reminder_now` applies -- defense in
        # depth, since this loop method is itself a public entry point,
        # not exclusively reached through the service.
        if row.get("transfer_state") in DORMANT_TRANSFER_STATES:
            logger.warning(
                "Manual reminder run refused for task {task_id}: "
                "a transfer is in progress",
                task_id=task_id,
            )
            return False

        succeeded = await self.dispatch_reminder(
            row, handler, "reminder", self.clock(), scheduled=False
        )
        await self._load_queue()
        return succeeded

    def stop(self) -> None:
        """Signal the loop to exit after the current tick.

        Deliberately does NOT clear `_running_since` (review of PR #1964).
        This is a request, not the departure: `app.py` calls it and then
        cancels the worker, so a tick can still be dispatching when it
        returns. Clearing the window here made `_report_lateness_cause` read
        `running_since is None` as proof the scheduler was away and label the
        rest of that same tick `away` -- an absent scheduler asserted for one
        that was demonstrably running. `run()`'s `finally` closes the window
        when the loop actually leaves, which still covers the gap before the
        next `run()`.
        """
        with self._reload_condition:
            self.running = False
            owner_loop = self._owner_loop
            reload_event = self._reload_event
            self._reload_condition.notify_all()
        self._maintenance_open.set()
        if owner_loop is not None and reload_event is not None:
            try:
                owner_loop.call_soon_threadsafe(reload_event.set)
            except RuntimeError:
                pass
