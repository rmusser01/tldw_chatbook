"""Handler for scheduled `automation_definition` rows (schedules-handoff §7.2).

Local-owner, `lifecycle=configured` automation definitions with a
`next_run_at` feed `PriorityQueue.load` as real rows, keyed by `"type":
"automation_definition"` -- one handler instance registers in
`SchedulerLoop.handlers` for all of them, dispatching to a family-keyed
executor registry (`agent_task` drops in a second registry entry later;
this module never grows a second handler class for it).
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Sequence

from loguru import logger

from tldw_chatbook.Scheduling.automation_run_state import RunStateService
from tldw_chatbook.Scheduling.constants import (
    DEFAULT_RETRY_OFFSETS_MINUTES,
    HANDLER_TIMEOUT_SECONDS,
    coerce_positive_float,
)
from tldw_chatbook.Scheduling.schedule_compute import compute_next_run_at, schedule_slot_for
from tldw_chatbook.Scheduling.slot_keys import canonical_hash

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tldw_chatbook.Notifications.notification_dispatch_service import (
        NotificationDispatchService,
    )
    from tldw_chatbook.Scheduling.automation_execution import ExecutionOutcome
    from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB

#: The Library RAG search service (or `None`) and one definition row in, one
#: `ExecutionOutcome` out (see
#: `automation_execution.ExecutionOutcome`, imported lazily below so this
#: module's own top level never carries the Library seams the real
#: implementation pulls in). `Any` here, not the real dataclass -- the
#: alias must be evaluable at import time even though the class it
#: describes is only ever imported inside the spawned coroutine.
Executor = Callable[[Any, dict], Awaitable[Any]]

#: `NotificationKind` values this handler can emit, per terminal run
#: status (server `NOTIFICATION_KIND_BY_STATUS` parity,
#: `tldw_api/notifications_reminders_schemas.py`).
_NOTIFICATION_KIND_BY_STATUS = {
    "completed": "automation_run_succeeded",
    "failed": "automation_run_failed",
    "timed_out": "automation_run_timed_out",
    "skipped": "automation_run_skipped",
}

#: (notification_policy key, default when the key is absent, severity) per
#: status. `on_failure` gates both `failed` and `timed_out` -- a timeout is
#: a failure from the notification policy's point of view. `on_skip`
#: defaults False (server parity: skipped runs are silent unless asked
#: for), the only status here whose default is not True.
_NOTIFICATION_GATE_BY_STATUS = {
    "completed": ("on_success", True, "information"),
    "failed": ("on_failure", True, "warning"),
    "timed_out": ("on_failure", True, "warning"),
    "skipped": ("on_skip", False, "information"),
}

#: Failure-reason codes eligible for the retry ladder (ADR-368 B4,
#: amended 2026-11-02): the provider/transient class ONLY, in both of the
#: shapes the executor can produce it. `execution_error` is the RAISING
#: path (an executor exception); `generation_required_unavailable` is the
#: IN-BAND path -- a required-mode run whose
#: `generate_library_rag_answer` call returned a FAILED answer (503,
#: auth, rate-limit), which the executor classifies as a degraded
#: completed-mapping outcome. The answer service never raises for provider
#: outages, so without this entry the ladder and the exhaustion-only
#: incident seam are unreachable for their target class.
#: `retrieval_failed`-coded runs never ladder (retrieval is local Library
#: infrastructure, not the provider-transient class), and
#: `execution_timeout` / `advance_error` / `bookkeeping_error` are
#: deliberately excluded: a 300 s policy timeout retried 3x would
#: quadruple worst-case wall time, and the latter two never executed (or
#: failed after executing) so a re-run is not warranted.
_ELIGIBLE_RETRY_CODES = frozenset(
    {"execution_error", "generation_required_unavailable"}
)

#: The one in-band code that reroutes from the completed mapping to the
#: ladder classifier (see `_ELIGIBLE_RETRY_CODES`): required-mode
#: generation failures. Optional-mode non-ready answers never carry it --
#: an optional run that answers evidence-only is an honest success.
_IN_BAND_LADDER_CODE = "generation_required_unavailable"


def _is_ladderable_in_band_failure(outcome: Any) -> bool:
    """Whether a completed-mapping candidate is a required-mode in-band
    provider failure that must ladder instead of completing.

    True only for the exact degraded shape `_classify` builds for a
    required-mode run whose answer came back FAILED: `outcome == "degraded"`
    with `failure_reason.code == _IN_BAND_LADDER_CODE`. Every other
    degraded completion (retrieval, scope, optional-mode) stays on the
    completed path.
    """
    failure_reason = getattr(outcome, "failure_reason", None)
    return (
        getattr(outcome, "outcome", None) == "degraded"
        and isinstance(failure_reason, dict)
        and failure_reason.get("code") == _IN_BAND_LADDER_CODE
    )


def _parse_next_run_at(value: Any) -> datetime | None:
    """Parse a definition row's `next_run_at` into an aware UTC datetime.

    Same naive-means-UTC discipline as `schedule_compute._naive_as_utc`.
    Junk or missing input yields `None` rather than raising -- a malformed
    row must not kill the queue.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _armable_local(definition: Any) -> bool:
    """Whether one definition row would still arm for local dispatch.

    Re-checks at retry fire time exactly what
    `ScheduledTasksDB.list_armable_automation_definitions` filters by when
    the queue snapshot was taken: `recurring_question` family,
    `lifecycle=configured`, a real `next_run_at`, no dormant transfer, and
    not a server-scoped owner (ADR-077 -- a definition transferred to the
    server between the failure and the due retry is no longer this side's
    to re-run; `_still_armable` precedent). Lazy imports keep this module's
    top level free of the DB/queue seams, same discipline as
    `_execute_recurring_question`.
    """
    if not isinstance(definition, dict):
        return False
    from tldw_chatbook.Scheduling.db.scheduled_tasks_db import DORMANT_TRANSFER_STATES
    from tldw_chatbook.Scheduling.scheduler.queue import is_server_scoped_owner

    return (
        definition.get("family") == "recurring_question"
        and definition.get("lifecycle") == "configured"
        and bool(definition.get("next_run_at"))
        and definition.get("transfer_state") not in DORMANT_TRANSFER_STATES
        and not is_server_scoped_owner(definition.get("owner_id"))
    )


def _failure_signature(failure_reason: Any) -> str:
    """A stable pre-normalization string for one failure-reason dict."""
    if not isinstance(failure_reason, dict):
        return "no-error-text"
    code = failure_reason.get("code") or "unknown"
    error_type = failure_reason.get("error_type")
    return f"{code}: {error_type}" if error_type else str(code)


async def _execute_recurring_question(
    search_service: Any, definition_row: dict, run_state_db: Any = None
) -> "ExecutionOutcome":
    """Default `recurring_question` executor: a lazy-import wrapper.

    `automation_execution` imports two Library RAG seams at its own top
    level -- heavier than the boot-census ratchet (ADR-097) allows this
    handler module to carry. The import happens here, inside the
    coroutine the scheduler loop never awaits directly (it is only ever
    reached from inside `AutomationDefinitionHandler._run`, itself only
    reached from a spawned `asyncio.Task`), so it costs nothing until a
    `recurring_question` definition actually fires. `run_state_db` (the
    handler's own `ScheduledTasksDB`, ADR-368 continuity/monitor state)
    is bound by the default registry in `__init__` -- tests inject
    executors directly and pass their own.
    """
    from tldw_chatbook.Scheduling.automation_execution import execute_recurring_question

    return await execute_recurring_question(
        search_service, definition_row, run_state_db=run_state_db
    )


class AutomationDefinitionHandler:
    """Fire-and-forget scheduled automation-definition execution.

    Follows `BriefingJobHandler`'s spawn shape (spec §7.2, design-review
    correction: not optional). `SchedulerLoop.tick` awaits every handler
    serially, inline (briefings phase-4 locked decision), and a
    `recurring_question` run is RAG retrieval plus an LLM call -- awaiting
    it here would stall every other due task behind whichever provider is
    slowest. `handle` therefore does only synchronous, in-memory-cheap
    work (family lookup, the claim check, the run-row insert, and
    advancing the schedule) and spawns the actual execution as an
    independent `asyncio.Task`, returning before that task has had a
    chance to run at all.

    Claim guard (briefing precedent, spec §7.2 "Overlap guard"): `_claimed`
    holds the definition ids with a run currently in flight, from just
    before the `running` row is inserted (`handle`) until the spawned
    task's own `finally` releases it (`_run`) -- so an interval shorter
    than the run's own duration degrades to back-to-back runs, never
    concurrent ones. `_pending` is the strong-reference set that keeps a
    spawned task alive (a bare `asyncio.create_task` result with nothing
    else holding it is only weakly referenced by the event loop); the name
    is pinned by a later end-to-end test that awaits it directly to drain
    in-flight runs.
    """

    def __init__(
        self,
        db: "ScheduledTasksDB",
        rag_search_service_getter: Callable[[], Any] | None = None,
        notify: Callable[..., Any] | None = None,
        dispatch_service: "NotificationDispatchService | None" = None,
        handler_timeout_seconds: float | None = None,
        executors: dict[str, Executor] | None = None,
        on_queue_changed: Callable[[], None] | None = None,
        retry_offsets: Sequence[float] | None = None,
    ) -> None:
        """Initialize the handler.

        Args:
            db: The `ScheduledTasksDB` automation runs/results/definitions
                are read from and written to.
            rag_search_service_getter: Zero-arg getter for the app's
                Library RAG search service, resolved fresh per execution
                and passed to the executor.
            notify: The app's bound `notify`, passed to
                `dispatch_service.dispatch` for its toast.
            dispatch_service: Notification seam. `None` (the default)
                makes every notification a no-op -- headless/tests.
            handler_timeout_seconds: Per-handler execution timeout
                override; `None` (the default) falls back to the module
                default `HANDLER_TIMEOUT_SECONDS`, itself disabled by a
                zero/negative config value (`coerce_positive_float`
                discipline, `SchedulerLoop.__init__` precedent).
            executors: Family-keyed executor registry. `None` (the
                default) registers only `"recurring_question"`, wired to a
                lazy-import wrapper around Task 3's
                `execute_recurring_question` -- so `agent_task` can add a
                second entry later without touching this handler's shape.
                Tests inject fakes here directly.
            on_queue_changed: Called (guarded, never fails the dispatch)
                after a successful schedule advance in `_dispatch` and
                after `run_now`'s dispatch (`SchedulingService.
                on_queue_changed` seam precedent) -- the in-memory queue
                only reloads periodically (~30 min), so without this an
                advanced `next_run_at` would not reach the live queue
                until that reload, and an every-15-min definition would
                run every 30 (Finding D). `None` (the default) makes it a
                no-op.
            retry_offsets: Retry-ladder offsets in minutes (ADR-368 B4):
                an eligible ``execution_error`` failure re-runs the SAME
                run row at ``now + offsets[attempt - 1]``. Wired from the
                sanitized ``[scheduling] automation_retry_offsets_minutes``
                config; `None` (the default) uses
                `DEFAULT_RETRY_OFFSETS_MINUTES`, and an empty sequence
                disables the ladder (every eligible failure is terminal).
        """
        self.db = db
        self.rag_search_service_getter = rag_search_service_getter
        self.notify = notify
        self.dispatch_service = dispatch_service
        self.on_queue_changed = on_queue_changed
        #: Ladder offsets, minutes -- see the `retry_offsets` ctor arg.
        #: Empty tuple disables the ladder.
        self.retry_offsets: tuple[float, ...] = (
            tuple(retry_offsets)
            if retry_offsets is not None
            else DEFAULT_RETRY_OFFSETS_MINUTES
        )
        self.handler_timeout_seconds = coerce_positive_float(
            handler_timeout_seconds
            if handler_timeout_seconds is not None
            else HANDLER_TIMEOUT_SECONDS,
            HANDLER_TIMEOUT_SECONDS,
            allow_zero=True,
        )
        if executors is not None:
            self.executors: dict[str, Executor] = dict(executors)
        else:
            # The default executor needs the run-state DB (ADR-368
            # continuity + monitor state live in ScheduledTasksDB), so it
            # is a closure over `self.db` rather than a bare reference to
            # the module-level wrapper.
            run_state_db = self.db

            async def _default_recurring_question(
                search_service: Any, task: dict[str, Any]
            ) -> Any:
                return await _execute_recurring_question(
                    search_service, task, run_state_db=run_state_db
                )

            self.executors = {"recurring_question": _default_recurring_question}
        #: Definition ids with a run currently claimed -- see class
        #: docstring for the exact window this covers.
        self._claimed: set[str] = set()
        #: Strong references to spawned run tasks -- see class docstring.
        self._pending: set[asyncio.Task[Any]] = set()

    async def handle(self, task: dict[str, Any]) -> None:
        """Process one scheduled `automation_definition` row.

        `task` is the definition row dict (Task 5's queue projection adds
        `"type": "automation_definition"`, not consulted here -- the loop
        already routed on it). Every DB write below runs through
        `asyncio.to_thread` (`dispatch_reminder`'s own convention for this
        loop), so `handle` itself never blocks the event loop even though
        it is all synchronous, in-order work.

        Args:
            task: The definition row being dispatched.
        """
        definition_id = task.get("id")
        family = task.get("family")
        executor = self.executors.get(family)
        if executor is None:
            logger.warning(
                f"No executor registered for automation family {family!r} "
                f"(definition {definition_id!r}); skipping dispatch."
            )
            return

        next_run = _parse_next_run_at(task.get("next_run_at"))
        if next_run is None:
            logger.warning(
                f"Automation definition {definition_id!r} has no usable "
                f"next_run_at; skipping dispatch."
            )
            return
        slot = schedule_slot_for(next_run)

        await self._dispatch(
            task,
            executor=executor,
            trigger_reason="scheduled",
            schedule_slot=slot,
            advance_schedule=True,
        )

    async def run_now(self, definition_row: dict[str, Any]) -> str | None:
        """Dispatch one definition immediately (manual "Run now", Task 6).

        Reuses `handle`'s claim/spawn machinery via `_dispatch`, with
        `trigger_reason="manual"` and `schedule_slot=None` -- manual runs
        never slot-collide (NULL is distinct from every other value in the
        run's `(definition_id, definition_version, schedule_slot)`
        UNIQUE, so a manual run never dedupes against, or is deduped by, a
        scheduled one) -- and no schedule advance: a manual run does not
        consume or move the definition's next scheduled occurrence.

        The service seam (`SchedulingService.run_automation_now`) has
        already applied the owner/lifecycle/transfer/health refusals
        before calling this; the only refusal left here is the same
        overlap claim `handle` itself enforces.

        Args:
            definition_row: The definition row, shaped like `handle`'s
                `task` argument (a `"next_run_at"` is not required -- a
                manual run needs no slot).

        Returns:
            The new run's id, or `None` when a run was already claimed for
            this definition -- the skip is recorded exactly as `handle`'s
            own overlap guard records it (`status="skipped"`,
            `trigger_reason="manual"`).
        """
        definition_id = definition_row.get("id")
        family = definition_row.get("family")
        executor = self.executors.get(family)
        if executor is None:
            logger.warning(
                f"No executor registered for automation family {family!r} "
                f"(definition {definition_id!r}); skipping manual dispatch."
            )
            return None

        run_id = await self._dispatch(
            definition_row,
            executor=executor,
            trigger_reason="manual",
            schedule_slot=None,
            advance_schedule=False,
        )
        self._notify_queue_changed()
        return run_id

    async def _dispatch(
        self,
        task: dict[str, Any],
        *,
        executor: Executor,
        trigger_reason: str,
        schedule_slot: str | None,
        advance_schedule: bool,
    ) -> str | None:
        """Claim, insert the `running` row, spawn the run -- the shared post-claim body.

        Extracted from `handle` (Task 6): `handle` calls this with
        `trigger_reason="scheduled"`, a real `schedule_slot`, and
        `advance_schedule=True`; `run_now` calls it with
        `trigger_reason="manual"`, `schedule_slot=None`, and
        `advance_schedule=False`. See the class docstring's "Claim guard"
        for the exact window `_claimed` covers.

        Returns the new run's id, or `None` when the definition already
        has a run claimed (a `skipped` row is written first, exactly as
        the pre-extraction `handle` wrote it) or the slot's UNIQUE deduped
        the insert.
        """
        definition_id = task.get("id")
        owner_id = task.get("owner_id") or "local"
        version = task.get("version") or 1

        if definition_id in self._claimed:
            # Not an error: another dispatch (scheduled or manual) fired
            # before the previous run finished. The claim -- held by that
            # still-running execution -- is the refusal.
            logger.info(
                f"Skipping automation definition {definition_id!r}: a run "
                f"is already in flight for it."
            )
            skipped_run_id = await asyncio.to_thread(
                self.db.create_automation_run,
                owner_id,
                definition_id,
                version,
                trigger_reason,
                status="skipped",
                outcome="none",
                schedule_slot=None,
                run_summary={"skipped": "overlap", "claimed_slot": schedule_slot},
            )
            self._notify(
                task,
                run_id=skipped_run_id,
                status="skipped",
                outcome_value="none",
                message=(
                    f"{task.get('name') or 'Automation'} skipped: a run "
                    f"was already in progress."
                ),
            )
            return None

        self._claimed.add(definition_id)
        # From here to the successful spawn below, `_run`'s own `finally`
        # does not exist yet to release the claim -- and this span has two
        # real awaits (`create_automation_run`, `update_automation_
        # definition`), either of which can raise (DB busy/locked) or be
        # cancelled (the loop's per-handler `wait_for`). Without this
        # try/finally an exception here stranded the claim forever (the
        # definition became un-runnable until process restart) and, past
        # the insert, orphaned the `running` row. `claim_released_by_spawn`
        # is the only path that must NOT discard here: once `_run` is
        # actually spawned, IT owns the release (its own `finally`).
        claim_released_by_spawn = False
        try:
            now = datetime.now(timezone.utc)
            config = task.get("config")
            run_id = await asyncio.to_thread(
                self.db.create_automation_run,
                owner_id,
                definition_id,
                version,
                trigger_reason,
                status="running",
                schedule_slot=schedule_slot,
                started_at=now,
                scope_snapshot=config.get("scope") if isinstance(config, dict) else None,
                finding_policy_snapshot=task.get("finding_policy"),
            )
            if run_id is None:
                # The (definition, version, slot) UNIQUE fired: this slot
                # already ran. Dedupe is a result, not an error -- nothing
                # else to do; the finally below releases the claim.
                return None

            if advance_schedule:
                schedule = task.get("schedule")
                try:
                    await asyncio.to_thread(
                        self.db.update_automation_definition,
                        definition_id,
                        bump_version=False,
                        next_run_at=compute_next_run_at(
                            schedule if isinstance(schedule, dict) else {}, now=now
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 - must not wedge the definition
                    # The `running` row already exists but the schedule
                    # could not be advanced: letting this propagate would
                    # strand that row at `running` forever (the claim is
                    # released by the `finally` below either way, but
                    # nothing would ever mark the run terminal, and the
                    # next dispatch of this same still-unadvanced slot
                    # would just hit the UNIQUE and dedupe -- Finding C).
                    # Best-effort terminalize instead, and never spawn.
                    logger.warning(
                        f"Automation definition {definition_id!r} schedule "
                        f"advance failed after run {run_id!r} was claimed: "
                        f"{type(exc).__name__}"
                    )
                    try:
                        await asyncio.to_thread(
                            self.db.update_automation_run,
                            run_id,
                            status="failed",
                            outcome="degraded",
                            ended_at=datetime.now(timezone.utc),
                            failure_reason={
                                "code": "advance_error",
                                "error_type": type(exc).__name__,
                            },
                        )
                    except Exception:  # noqa: BLE001 - the DB may be the broken thing
                        pass
                    return None
                # Advance succeeded: push the new `next_run_at` to the live
                # queue now rather than waiting for its periodic reload
                # (Finding D).
                self._notify_queue_changed()

            spawned = asyncio.create_task(
                self._run(executor, task, run_id=run_id, definition_id=definition_id, owner_id=owner_id),
                name=f"automation_run_{run_id}",
            )
            self._pending.add(spawned)
            spawned.add_done_callback(self._pending.discard)
            claim_released_by_spawn = True
            return run_id
        finally:
            if not claim_released_by_spawn:
                self._claimed.discard(definition_id)

    async def _run(
        self,
        executor: Executor,
        task: dict[str, Any],
        *,
        run_id: str,
        definition_id: str,
        owner_id: str,
    ) -> None:
        """Run one execution to completion, containing every failure.

        This coroutine is the whole body of the spawned task, so nothing
        it does may raise: an exception escaping a task nobody awaits
        becomes asyncio's "Task exception was never retrieved". The
        execution timeout (task-18939 semantics) wraps only the executor
        call, per `handler_timeout_seconds` (`<=0` disables the bound,
        `SchedulerLoop._effective_timeout_seconds` precedent). The outer
        `except Exception` below is the same containment for the
        bookkeeping that runs AFTER a successful (or already-handled
        timeout/error) executor call -- `update_automation_run`/
        `create_automation_result` can themselves raise (DB busy/locked),
        and without this guard that escaped the same way, stranding the
        run row at `running` and dropping the notification. Best-effort:
        it tries once to mark the run `failed` and to notify, but a
        failure inside THAT attempt is swallowed too -- the DB may be the
        broken thing.
        """
        try:
            timeout = self.handler_timeout_seconds
            try:
                outcome: "ExecutionOutcome" = await self._execute(executor, task)
            except asyncio.TimeoutError:
                await asyncio.to_thread(
                    self.db.update_automation_run,
                    run_id,
                    status="timed_out",
                    outcome="degraded",
                    ended_at=datetime.now(timezone.utc),
                    failure_reason={"code": "execution_timeout"},
                )
                logger.warning(
                    f"Automation run {run_id} for definition "
                    f"{definition_id!r} timed out after {timeout}s"
                )
                self._notify(
                    task,
                    run_id=run_id,
                    status="timed_out",
                    outcome_value="degraded",
                    message=(
                        f"{task.get('name') or 'Automation'} timed out "
                        f"after {timeout}s."
                    ),
                )
                return
            except Exception as exc:  # noqa: BLE001 - must never escape uncaught
                logger.warning(
                    f"Automation run {run_id} for definition "
                    f"{definition_id!r} failed: {type(exc).__name__}"
                )
                # Ladder classification (ADR-368 B4): a fresh dispatch's row
                # carries attempt_count=0, so this failure is attempt 1. An
                # eligible failure re-arms the SAME row silently; exhaustion
                # (or an ineligible code, or a disabled ladder) terminalizes,
                # opens the incident, and notifies once.
                await self._apply_execution_failure(
                    run_id,
                    task,
                    failure_reason={
                        "code": "execution_error",
                        "error_type": type(exc).__name__,
                    },
                    prior_attempts=0,
                )
                return

            # Monitor-mode skip mapping (TASK-38578, ADR-368 B3) -- BEFORE
            # the completed mapping: a skip is its own terminal status, not
            # a completed run. `_record_skip` carries the mapping (and the
            # B3 watermark stamp: a skip IS a successful occurrence); the
            # `getattr` tolerance for fakes predating `skip_reason` lives
            # there with it.
            if getattr(outcome, "skip_reason", None) == "no_change":
                await self._record_skip(run_id, task)
                # A fresh skip closes a prior open incident exactly like the
                # retry door's skip branch (final review 2026-11-02): a
                # skip IS a successful occurrence, and without this the
                # exhaustion-gated `should_notify` suppression becomes
                # lifetime-scoped -- a later outage of the same signature
                # would never re-alert.
                await self._record_incident_success(definition_id)
                return

            # In-band ladder rerouting (ADR-368 amendment, final review
            # 2026-11-02): a required-mode run whose generation failed
            # IN BAND (`generation_required_unavailable`) is the
            # provider-transient class -- the answer service never raises
            # for provider outages -- so it goes through the shared ladder
            # classifier (same eligibility, attempt math, incident, and
            # notification suppression as the raising path), never through
            # the completed mapping. A fresh dispatch's row carries
            # attempt_count=0, so this failure is attempt 1.
            if _is_ladderable_in_band_failure(outcome):
                await self._apply_execution_failure(
                    run_id,
                    task,
                    failure_reason=dict(outcome.failure_reason),
                    prior_attempts=0,
                )
                return

            await self._record_completion(run_id, task, owner_id, outcome)
            if outcome.outcome != "degraded":
                # A fresh success closes a prior open incident exactly like
                # the retry door (final review 2026-11-02): only a genuine
                # success closes -- a degraded completion keeps its incident
                # for grouping (briefing-precedent ruling).
                await self._record_incident_success(definition_id)
        except Exception as exc:  # noqa: BLE001 - must never escape the spawned task
            logger.exception(
                f"Automation run {run_id} for definition {definition_id!r} "
                f"bookkeeping failed after execution: {type(exc).__name__}"
            )
            try:
                await asyncio.to_thread(
                    self.db.update_automation_run,
                    run_id,
                    status="failed",
                    outcome="degraded",
                    ended_at=datetime.now(timezone.utc),
                    failure_reason={
                        "code": "bookkeeping_error",
                        "error_type": type(exc).__name__,
                    },
                )
            except Exception:  # noqa: BLE001 - the DB may be the broken thing
                pass
            self._notify(
                task,
                run_id=run_id,
                status="failed",
                outcome_value="degraded",
                message=(
                    f"{task.get('name') or 'Automation'} failed: bookkeeping "
                    f"error ({type(exc).__name__})."
                ),
            )
        finally:
            self._claimed.discard(definition_id)

    @contextmanager
    def _claim(self, definition_id: str):
        """Hold the overlap claim for the wrapped span (release on exit).

        The add/finally-discard pair `_run`'s own `finally` performs; the
        context-manager form exists for `run_retry`, whose body is awaited
        by the caller rather than spawned through `_dispatch`.
        """
        self._claimed.add(definition_id)
        try:
            yield
        finally:
            self._claimed.discard(definition_id)

    async def _execute(self, executor: Executor, task: dict[str, Any]) -> Any:
        """Run one executor call under the handler timeout, resolving the search service.

        The timeout-wrapped executor call `_run` used to inline (task-18939
        semantics: the bound wraps only the executor call; `<=0` disables
        it), extracted so `run_retry` runs the SAME executor seam (ADR-368
        B4) without going through `_dispatch` -- whose run-slot UNIQUE
        would dedupe a retry's re-insert into a silent no-op. The search
        service is resolved fresh per call through
        `rag_search_service_getter` (the executor takes the service, not
        the app). Raises `asyncio.TimeoutError` or the executor's own
        exception for the caller to classify.
        """
        getter = self.rag_search_service_getter
        search_service = getter() if getter is not None else None
        timeout = self.handler_timeout_seconds
        if timeout is not None and timeout > 0:
            return await asyncio.wait_for(
                executor(search_service, task), timeout=timeout
            )
        return await executor(search_service, task)

    async def run_retry(self, run_row: dict[str, Any]) -> None:
        """Fire one due ladder retry: UPDATE the run row, never `_dispatch`.

        Called by the scheduler loop's per-tick due-retry scan
        (`SchedulerLoop._dispatch_due_retries`) for each row
        `list_due_automation_retries` returns. The retry re-checks
        ownership/armability at fire time (a definition may have
        transferred to the server since the failure -- the `_still_armable`
        precedent), holds the same overlap claim as a scheduled dispatch,
        and executes through the same executor seam WITHOUT re-inserting a
        run row: the run-slot UNIQUE would dedupe a fresh insert to a
        silent no-op, so the existing row is UPDATEd in place. A claim
        collision (a manual run-now in flight) consumes nothing -- no
        attempt, no overlap-`skipped` row -- and the next tick re-finds
        the still-due row. Nothing here may raise (the loop spawns this
        coroutine as a bare task, `_run`'s containment rule).

        Args:
            run_row: The due run row, shaped like `list_automation_runs`
                rows (`id`, `definition_id`, `owner_id`, `attempt_count`).
        """
        run_id = run_row.get("id")
        definition_id = run_row.get("definition_id")
        if not run_id or not definition_id:
            return
        if definition_id in self._claimed:
            logger.info(
                f"Skipping due retry for automation definition "
                f"{definition_id!r}: a run is already in flight for it."
            )
            return
        with self._claim(definition_id):
            try:
                definition = await asyncio.to_thread(
                    self.db.get_automation_definition, definition_id
                )
                if not _armable_local(definition):
                    # Stand-down logging parity with the no-executor branch
                    # below (final review 2026-11-02): an abandoned retry is a
                    # ladder-visible event either way.
                    logger.warning(
                        f"Abandoning retry {run_id!r}: definition "
                        f"{definition_id!r} is no longer armable locally."
                    )
                    await asyncio.to_thread(
                        self.db.update_automation_run,
                        run_id,
                        status="failed",
                        outcome="degraded",
                        ended_at=datetime.now(timezone.utc),
                        retry_exhausted=1,
                        next_retry_at=None,
                        failure_reason={
                            "code": "retry_abandoned",
                            "why": "definition no longer armable locally",
                        },
                    )
                    return
                assert definition is not None  # _armable_local narrows the type
                executor = self.executors.get(definition.get("family"))
                if executor is None:
                    logger.warning(
                        f"Abandoning retry {run_id!r}: no executor registered "
                        f"for automation family {definition.get('family')!r}."
                    )
                    await asyncio.to_thread(
                        self.db.update_automation_run,
                        run_id,
                        status="failed",
                        outcome="degraded",
                        ended_at=datetime.now(timezone.utc),
                        retry_exhausted=1,
                        next_retry_at=None,
                        failure_reason={
                            "code": "retry_abandoned",
                            "why": "no executor registered for family",
                        },
                    )
                    return
                try:
                    outcome = await self._execute(executor, definition)
                except asyncio.TimeoutError:
                    # `timed_out` never ladders (ADR-368 B4): terminal for
                    # this run, same mapping as a fresh dispatch's timeout.
                    timeout = self.handler_timeout_seconds
                    await asyncio.to_thread(
                        self.db.update_automation_run,
                        run_id,
                        status="timed_out",
                        outcome="degraded",
                        ended_at=datetime.now(timezone.utc),
                        failure_reason={"code": "execution_timeout"},
                        retry_exhausted=1,
                        next_retry_at=None,
                    )
                    self._notify(
                        definition,
                        run_id=run_id,
                        status="timed_out",
                        outcome_value="degraded",
                        message=(
                            f"{definition.get('name') or 'Automation'} "
                            f"timed out after {timeout}s."
                        ),
                    )
                    return
                except Exception as exc:  # noqa: BLE001 - contained below
                    logger.warning(
                        f"Automation retry {run_id} for definition "
                        f"{definition_id!r} failed: {type(exc).__name__}"
                    )
                    await self._apply_execution_failure(
                        run_id,
                        definition,
                        failure_reason={
                            "code": "execution_error",
                            "error_type": type(exc).__name__,
                        },
                        prior_attempts=int(run_row.get("attempt_count") or 0),
                    )
                    return
                if getattr(outcome, "skip_reason", None) == "no_change":
                    await self._record_skip(run_id, definition, next_retry_at=None)
                    await self._record_incident_success(definition_id)
                    return
                # In-band ladder rerouting (ADR-368 amendment, final review
                # 2026-11-02) -- the retry's own twin of `_run`'s reroute: a
                # retry that fails in-band with the same code advances
                # `attempt_count` and re-arms/exhausts exactly like the
                # raising path, because the shared classifier receives the
                # same `prior_attempts` (the run row's `attempt_count`).
                if _is_ladderable_in_band_failure(outcome):
                    await self._apply_execution_failure(
                        run_id,
                        definition,
                        failure_reason=dict(outcome.failure_reason),
                        prior_attempts=int(run_row.get("attempt_count") or 0),
                    )
                    return
                owner_id = run_row.get("owner_id") or "local"
                await self._record_completion(
                    run_id, definition, owner_id, outcome, next_retry_at=None
                )
                if outcome.outcome != "degraded":
                    # A recovered retry resolves any open incident from an
                    # earlier occurrence. A `degraded` completion does NOT
                    # (briefing-precedent ruling: only a genuine success
                    # closes -- a partial failure keeps its incident for
                    # grouping).
                    await self._record_incident_success(definition_id)
            except Exception as exc:  # noqa: BLE001 - never escape a bare task
                logger.exception(
                    f"Automation retry {run_id} for definition {definition_id!r} "
                    f"bookkeeping failed: {type(exc).__name__}"
                )
                try:
                    await asyncio.to_thread(
                        self.db.update_automation_run,
                        run_id,
                        status="failed",
                        outcome="degraded",
                        ended_at=datetime.now(timezone.utc),
                        failure_reason={
                            "code": "bookkeeping_error",
                            "error_type": type(exc).__name__,
                        },
                        retry_exhausted=1,
                        next_retry_at=None,
                    )
                except Exception:  # noqa: BLE001 - the DB may be the broken thing
                    pass

    async def _apply_execution_failure(
        self,
        run_id: str,
        task: dict[str, Any],
        *,
        failure_reason: dict[str, Any],
        prior_attempts: int,
    ) -> None:
        """Classify one failed execution against the retry ladder.

        Shared by `_run` (fresh dispatch, `prior_attempts=0`) and `run_retry`
        (`prior_attempts` = the run row's `attempt_count`). An ELIGIBLE
        failure (`failure_reason.code` in `_ELIGIBLE_RETRY_CODES`) with
        offsets configured and attempts remaining UPDATEs the same row back
        to `queued` with the next `next_retry_at` -- suppressing both the
        failure notification and the incident while a retry is pending
        (AC#1). Otherwise the failure is terminal: `failed` + `retry_
        exhausted=1`, the incident opens via `record_task_failure` with
        `task_id="automation:<definition_id>"` (briefing convention,
        ADR-368 B4), and the (single) failure notification fires -- gated
        by the incident's `should_notify` so a grouped recurrence of an
        already-open signature does not re-alert.
        """
        definition_id = task.get("id")
        offsets = self.retry_offsets
        code = (
            failure_reason.get("code") if isinstance(failure_reason, dict) else None
        )
        attempt = int(prior_attempts) + 1
        now = datetime.now(timezone.utc)
        if code in _ELIGIBLE_RETRY_CODES and offsets and attempt <= len(offsets):
            await asyncio.to_thread(
                self.db.update_automation_run,
                run_id,
                status="queued",
                attempt_count=attempt,
                next_retry_at=now + timedelta(minutes=offsets[attempt - 1]),
            )
            logger.info(
                f"Automation run {run_id} for definition {definition_id!r} "
                f"failed ({code}); retry {attempt} of {len(offsets)} armed "
                f"for +{offsets[attempt - 1]} minutes"
            )
            return
        await asyncio.to_thread(
            self.db.update_automation_run,
            run_id,
            status="failed",
            outcome="degraded",
            ended_at=now,
            failure_reason=failure_reason,
            retry_exhausted=1,
            next_retry_at=None,
        )
        if isinstance(failure_reason, dict):
            detail = failure_reason.get("error_type") or code or "error"
        else:
            detail = "error"
        should_notify = await self._record_incident_failure(
            definition_id, failure_reason, now
        )
        if should_notify:
            self._notify(
                task,
                run_id=run_id,
                status="failed",
                outcome_value="degraded",
                message=(
                    f"{task.get('name') or 'Automation'} failed after "
                    f"{attempt} attempt(s): {detail}."
                ),
            )

    async def _record_incident_failure(
        self, definition_id: Any, failure_reason: dict[str, Any], now: datetime
    ) -> bool:
        """Open/bump the automation's incident; return whether to notify.

        Mirrors `BriefingJobHandler._should_notify_failure`'s call shape
        exactly (TASK-26027 seam): a NEW (task_id, signature) opens an
        `alerting` incident and returns True; a repeat of an open incident
        bumps its count and returns False. Fail-open: an incident-store
        failure still notifies (the alert must not be lost with the
        ledger).
        """
        try:
            from tldw_chatbook.Scheduling.task_incidents import (
                normalize_error_signature,
            )

            _incident_id, should_notify = await asyncio.to_thread(
                self.db.record_task_failure,
                f"automation:{definition_id}",
                "automation_definition",
                normalize_error_signature(_failure_signature(failure_reason)),
                now,
            )
            return bool(should_notify)
        except Exception:  # noqa: BLE001 - incident failure never blocks alerting
            logger.opt(exception=True).debug("automation incident record failed")
            return True

    async def _record_incident_success(self, definition_id: Any) -> None:
        """Close every open incident for this definition on a recovered run.

        Fail-soft (`BriefingJobHandler._close_incident` discipline): a
        failure here must never break the success path it follows.
        """
        try:
            await asyncio.to_thread(
                self.db.record_task_success,
                f"automation:{definition_id}",
                datetime.now(timezone.utc),
            )
        except Exception:  # noqa: BLE001 - never blocks the success path
            logger.opt(exception=True).debug("automation incident close failed")

    async def _record_skip(
        self, run_id: str, task: dict[str, Any], **ladder_columns: Any
    ) -> None:
        """Record a monitor-mode skip (TASK-38578, ADR-368 B3 mapping).

        `getattr` tolerance lives at the call sites: executors are
        injectable fakes by design, and a fake predating the `skip_reason`
        field has no such attribute. The watermark stamp is the spec's
        assignment (B3): a skip IS a successful occurrence -- the monitor
        confirmed nothing changed. `ladder_columns` (retry-path callers
        pass `next_retry_at=None`) merge into the run-row UPDATE so a
        retried row's pending-retry marker is cleared on the skip.
        """
        from tldw_chatbook.Utils.timestamps import utc_now_iso

        definition_id = task.get("id")
        await asyncio.to_thread(
            self.db.update_automation_run,
            run_id,
            status="skipped",
            outcome="no_change",
            run_summary={"skipped": "no_change"},
            ended_at=datetime.now(timezone.utc),
            **ladder_columns,
        )
        await asyncio.to_thread(
            RunStateService(self.db).watermark_success,
            definition_id,
            utc_now_iso(),
        )
        self._notify(
            task,
            run_id=run_id,
            status="skipped",
            outcome_value="no_change",
            message=(
                f"{task.get('name') or 'Automation'} skipped: "
                f"no change since the last run."
            ),
        )

    async def _record_completion(
        self,
        run_id: str,
        task: dict[str, Any],
        owner_id: str,
        outcome: Any,
        **ladder_columns: Any,
    ) -> None:
        """Record a completed outcome (status write, finding result, notify).

        The completed mapping `_run` inlined before the ladder, shared with
        `run_retry` so a retry's finding lands exactly like a fresh one's
        (the retry IS the occurrence's completion -- dropping its result
        would burn the occurrence the ladder exists to save). See
        `_record_skip` for `ladder_columns`.
        """
        definition_id = task.get("id")
        await asyncio.to_thread(
            self.db.update_automation_run,
            run_id,
            status="completed",
            outcome=outcome.outcome,
            run_summary={"title": outcome.title, "summary": outcome.summary},
            evidence_summary=outcome.evidence_summary,
            failure_reason=outcome.failure_reason,
            ended_at=datetime.now(timezone.utc),
            **ladder_columns,
        )
        if outcome.outcome == "finding":
            dedupe_key = canonical_hash(
                {
                    "definition_id": definition_id,
                    "run_id": run_id,
                    "kind": "finding",
                }
            )
            await asyncio.to_thread(
                self.db.create_automation_result,
                owner_id,
                definition_id,
                run_id,
                "finding",
                outcome.title,
                outcome.summary,
                dedupe_key,
                answer=outcome.answer,
                answer_mode=outcome.answer_mode,
                confidence=outcome.confidence,
                source_refs=outcome.source_refs,
            )
        if outcome.outcome == "degraded":
            code = (
                outcome.failure_reason.get("code")
                if isinstance(outcome.failure_reason, dict)
                else None
            )
            message = f"Run degraded: {code}." if code else "Run degraded."
        else:
            if definition_id:
                from tldw_chatbook.Utils.timestamps import utc_now_iso

                await asyncio.to_thread(
                    RunStateService(self.db).watermark_success,
                    definition_id,
                    utc_now_iso(),
                )
            message = outcome.summary or outcome.title or "Completed."
        self._notify(
            task,
            run_id=run_id,
            status="completed",
            outcome_value=outcome.outcome,
            message=message,
        )

    def _notify_queue_changed(self) -> None:
        """Invoke `on_queue_changed`, tolerating a broken callback.

        Same containment discipline as `SchedulingService.
        _notify_queue_changed`: a wiring failure here must never fail the
        dispatch that triggered it.
        """
        if self.on_queue_changed is None:
            return
        try:
            self.on_queue_changed()
        except Exception:  # noqa: BLE001 - callback failure is not the caller's
            logger.exception(
                "AutomationDefinitionHandler on_queue_changed callback "
                "failed; the dispatch itself succeeded and the scheduler "
                "queue will reload on its periodic interval."
            )

    def _notify(
        self,
        task: dict[str, Any],
        *,
        run_id: str | None,
        status: str,
        outcome_value: str,
        message: str,
    ) -> None:
        """Dispatch one notification for a terminal run status.

        No-op without a dispatch service; the `notification_policy` gate
        (`_NOTIFICATION_GATE_BY_STATUS`) ports the server's
        `_notification_enabled(definition, status)` semantics. Never
        raises -- a notification failure must never surface as a
        scheduling failure (same containment rule as
        `BriefingJobHandler._notify_result`).
        """
        if self.dispatch_service is None:
            return
        kind = _NOTIFICATION_KIND_BY_STATUS.get(status)
        gate = _NOTIFICATION_GATE_BY_STATUS.get(status)
        if kind is None or gate is None:
            return
        gate_key, gate_default, severity = gate
        policy = task.get("notification_policy")
        if not isinstance(policy, dict):
            policy = {}
        if not bool(policy.get(gate_key, gate_default)):
            return
        definition_id = task.get("id")
        try:
            self.dispatch_service.dispatch(
                notify=self.notify,
                category="automation",
                title=str(task.get("name") or "Automation"),
                message=message,
                severity=severity,
                source_entity_kind="automation_definition",
                source_entity_id=definition_id,
                payload={"kind": kind, "run_id": run_id, "outcome": outcome_value},
            )
        except Exception as exc:  # noqa: BLE001 - must never escape uncaught
            logger.warning(
                f"Automation notification dispatch failed for definition "
                f"{definition_id!r}: {type(exc).__name__}"
            )

    async def __call__(self, task: dict[str, Any]) -> None:
        """Allow the handler to be invoked directly by the scheduler loop."""
        await self.handle(task)
