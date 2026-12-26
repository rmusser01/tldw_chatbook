"""Tests for the automation-definition scheduler handler (schedules-handoff
PR-2 task 4).

`AutomationDefinitionHandler.handle` follows `BriefingJobHandler`'s spawn
shape: synchronous claim-check + run-row insert + schedule advance, then a
spawned `asyncio.Task` for the actual execution. Every executor here is a
fake injected via `executors={"recurring_question": fake}` -- no Library
imports in this suite, so a fake `ExecutionOutcome`-shaped dataclass stands
in for the real one (`automation_execution.ExecutionOutcome` pulls in the
Library RAG seams this handler module deliberately avoids at import time).
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pytest

from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.schedule_compute import schedule_slot_for
from tldw_chatbook.Scheduling.scheduler.handlers.automation_handler import (
    AutomationDefinitionHandler,
)

pytestmark = pytest.mark.unit

NEXT_RUN_ISO = "2026-01-01T00:00:00+00:00"


@dataclass
class _FakeOutcome:
    """Stands in for `automation_execution.ExecutionOutcome` (same fields)."""

    outcome: str
    title: str = "Found something"
    summary: str = "A short summary."
    answer: Any = None
    answer_mode: str = "none"
    confidence: dict = field(default_factory=dict)
    source_refs: list = field(default_factory=list)
    evidence_summary: dict = field(default_factory=dict)
    failure_reason: dict | None = None


class _DispatchSpy:
    """Records dispatch kwargs; mirrors NotificationDispatchService.dispatch."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def dispatch(self, **kwargs: Any) -> dict:
        self.calls.append(kwargs)
        return {"persisted": True}


def _make_db(tmp_path) -> ScheduledTasksDB:
    return ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")


class _RaiseOnceThenDelegate:
    """Wraps a real `ScheduledTasksDB`; the first `create_automation_run`
    call raises, every call after (including a later `handle`'s own retry)
    delegates to the real accessor. Everything else passes straight
    through via `__getattr__`."""

    def __init__(self, db: ScheduledTasksDB, *, exc: Exception) -> None:
        self._db = db
        self._exc = exc
        self._raised = False

    def create_automation_run(self, *args: Any, **kwargs: Any) -> Any:
        if not self._raised:
            self._raised = True
            raise self._exc
        return self._db.create_automation_run(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)


class _RaiseOnceOnUpdateThenDelegate:
    """Wraps a real `ScheduledTasksDB`; the first `update_automation_run`
    call raises, every call after (including the handler's own best-effort
    retry) delegates to the real accessor. Everything else passes straight
    through via `__getattr__`."""

    def __init__(self, db: ScheduledTasksDB, *, exc: Exception) -> None:
        self._db = db
        self._exc = exc
        self._raised = False

    def update_automation_run(self, *args: Any, **kwargs: Any) -> Any:
        if not self._raised:
            self._raised = True
            raise self._exc
        return self._db.update_automation_run(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)


class _RaiseOnceOnUpdateDefinitionThenDelegate:
    """Wraps a real `ScheduledTasksDB`; the first `update_automation_definition`
    call (the schedule advance) raises, every call after delegates to the
    real accessor. Everything else passes straight through via
    `__getattr__`."""

    def __init__(self, db: ScheduledTasksDB, *, exc: Exception) -> None:
        self._db = db
        self._exc = exc
        self._raised = False

    def update_automation_definition(self, *args: Any, **kwargs: Any) -> Any:
        if not self._raised:
            self._raised = True
            raise self._exc
        return self._db.update_automation_definition(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)


def _make_definition(db: ScheduledTasksDB, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(
        owner_id="local",
        family="recurring_question",
        name="Daily Q",
        schedule={"kind": "interval", "every_seconds": 3600},
        input={"question": "What happened today?"},
        config={},
        finding_policy={},
        notification_policy={},
        next_run_at=NEXT_RUN_ISO,
    )
    kwargs.update(overrides)
    definition_id = db.create_automation_definition(**kwargs)
    row = db.get_automation_definition(definition_id)
    assert row is not None
    row["type"] = "automation_definition"
    return row


async def _never_called(app: Any, definition_row: dict[str, Any]) -> None:
    raise AssertionError("the executor must not run")


async def _drain(handler: AutomationDefinitionHandler) -> None:
    """Await every currently-pending spawned run to completion."""
    pending = list(handler._pending)
    if pending:
        await asyncio.gather(*pending)


@pytest.mark.asyncio
async def test_happy_path_writes_running_then_completed_plus_finding_and_notifies(
    tmp_path,
):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()
    search_marker = object()
    notify_marker = object()

    async def fake_executor(search_service, definition_row):
        assert search_service is search_marker
        assert definition_row["id"] == row["id"]
        return _FakeOutcome(
            outcome="finding",
            title="Found it",
            summary="Here you go",
            source_refs=[{"source": "notes", "id": "n1"}],
        )

    handler = AutomationDefinitionHandler(
        db=db,
        rag_search_service_getter=lambda: search_marker,
        notify=notify_marker,
        dispatch_service=spy,
        executors={"recurring_question": fake_executor},
    )

    await handler.handle(row)

    # The running row is committed before `handle` returns -- proof by
    # ordering, not timing: nothing has awaited the executor yet.
    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "running"

    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"
    assert runs[0]["outcome"] == "finding"

    results = db.list_automation_results("local", definition_id=row["id"])
    assert len(results) == 1
    assert results[0]["kind"] == "finding"
    assert results[0]["review_state"] == "unread"

    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["payload"]["kind"] == "automation_run_succeeded"
    assert call["notify"] is notify_marker
    assert call["severity"] == "information"


@pytest.mark.asyncio
async def test_timeout_path_records_timed_out_and_notifies(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()

    async def slow_executor(app, definition_row):
        await asyncio.sleep(10)
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        handler_timeout_seconds=0.05,
        executors={"recurring_question": slow_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "timed_out"
    assert runs[0]["outcome"] == "degraded"
    assert runs[0]["failure_reason"] == {"code": "execution_timeout"}

    assert len(spy.calls) == 1
    assert spy.calls[0]["payload"]["kind"] == "automation_run_timed_out"
    assert spy.calls[0]["severity"] == "warning"


@pytest.mark.asyncio
async def test_executor_exception_records_failed_and_notifies(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()

    async def raising_executor(app, definition_row):
        raise RuntimeError("boom")

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": raising_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "failed"
    assert runs[0]["outcome"] == "degraded"
    assert runs[0]["failure_reason"] == {
        "code": "execution_error",
        "error_type": "RuntimeError",
    }

    assert len(spy.calls) == 1
    assert spy.calls[0]["payload"]["kind"] == "automation_run_failed"
    assert spy.calls[0]["severity"] == "warning"


@pytest.mark.asyncio
async def test_overlap_claim_writes_one_skipped_row_no_double_execution(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    gate = asyncio.Event()
    calls: list[int] = []

    async def gated_executor(app, definition_row):
        calls.append(1)
        await gate.wait()
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": gated_executor}
    )

    await handler.handle(row)  # spawns and claims definition_id
    await handler.handle(row)  # sees the claim; writes a skipped row instead

    gate.set()
    await _drain(handler)

    assert calls == [1]  # the executor was never invoked a second time

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 2
    statuses = sorted(r["status"] for r in runs)
    assert statuses == ["completed", "skipped"]

    skipped = next(r for r in runs if r["status"] == "skipped")
    expected_slot = schedule_slot_for(datetime.fromisoformat(NEXT_RUN_ISO))
    assert skipped["run_summary"] == {
        "skipped": "overlap",
        "claimed_slot": expected_slot,
    }
    assert skipped["schedule_slot"] is None


@pytest.mark.asyncio
async def test_same_slot_dispatched_twice_second_handle_writes_nothing(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    calls: list[int] = []

    async def fake_executor(app, definition_row):
        calls.append(1)
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": fake_executor}
    )

    await handler.handle(row)
    await _drain(handler)
    assert len(db.list_automation_runs("local", definition_id=row["id"])) == 1

    # Same (now-stale) `row` -> same next_run_at -> same slot. The claim
    # was already released by the drained run above, so this reaches the
    # slot-dedupe UNIQUE, not the overlap-claim branch.
    await handler.handle(row)
    await _drain(handler)

    assert len(db.list_automation_runs("local", definition_id=row["id"])) == 1
    assert calls == [1]


@pytest.mark.asyncio
async def test_schedule_is_advanced_before_the_executor_completes(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    gate = asyncio.Event()

    async def gated_executor(app, definition_row):
        await gate.wait()
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": gated_executor}
    )

    await handler.handle(row)

    updated = db.get_automation_definition(row["id"])
    assert updated is not None
    assert updated["next_run_at"] != row["next_run_at"]

    gate.set()
    await _drain(handler)


@pytest.mark.asyncio
async def test_scheduled_advance_does_not_bump_definition_version(tmp_path):
    """PR-2 parked item: the handler's `next_run_at` advance is not an edit
    -- `version` (used for optimistic-lock conflict detection) must stay
    stable across a dispatch."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    assert row["version"] == 1

    async def fast_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": fast_executor}
    )

    await handler.handle(row)
    await _drain(handler)

    updated = db.get_automation_definition(row["id"])
    assert updated is not None
    assert updated["next_run_at"] != row["next_run_at"]
    assert updated["version"] == 1


@pytest.mark.asyncio
async def test_on_queue_changed_fires_once_after_a_successful_scheduled_advance(
    tmp_path,
):
    """Finding D: the in-memory queue only reloads periodically (~30 min);
    without a callback, a schedule advance written to the DB by `handle`
    would not reach the live queue until that periodic reload -- an
    every-15-min definition would then run every 30. `on_queue_changed`
    closes that gap; it must fire exactly once per successful scheduled
    dispatch, and a broken callback must never fail the dispatch."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    calls: list[int] = []

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db,
        executors={"recurring_question": fake_executor},
        on_queue_changed=lambda: calls.append(1),
    )

    await handler.handle(row)
    await _drain(handler)

    assert calls == [1]


@pytest.mark.asyncio
async def test_on_queue_changed_broken_callback_does_not_fail_the_dispatch(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)

    def boom() -> None:
        raise RuntimeError("callback is broken")

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db,
        executors={"recurring_question": fake_executor},
        on_queue_changed=boom,
    )

    run_id = await handler.handle(row)  # must not raise
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_on_queue_changed_fires_after_run_now_dispatch(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    calls: list[int] = []

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db,
        executors={"recurring_question": fake_executor},
        on_queue_changed=lambda: calls.append(1),
    )

    run_id = await handler.run_now(row)
    assert run_id is not None
    await _drain(handler)

    assert calls == [1]


@pytest.mark.asyncio
async def test_notification_policy_on_failure_false_suppresses_the_notification(
    tmp_path,
):
    db = _make_db(tmp_path)
    row = _make_definition(db, notification_policy={"on_failure": False})
    spy = _DispatchSpy()

    async def raising_executor(app, definition_row):
        raise RuntimeError("boom")

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": raising_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "failed"  # the row is still written
    assert spy.calls == []  # but the notification is suppressed


@pytest.mark.asyncio
async def test_run_now_writes_manual_trigger_reason_null_slot_no_advance(tmp_path):
    """Task 6: manual dispatch writes trigger_reason="manual", slot=None,
    and leaves the definition's next_run_at untouched (no schedule advance)."""
    db = _make_db(tmp_path)
    row = _make_definition(db)

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": fake_executor}
    )

    run_id = await handler.run_now(row)
    assert run_id is not None

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["id"] == run_id
    assert runs[0]["trigger_reason"] == "manual"
    assert runs[0]["schedule_slot"] is None
    assert runs[0]["status"] == "running"

    # No schedule advance: next_run_at is exactly what it was before.
    updated = db.get_automation_definition(row["id"])
    assert updated is not None
    assert updated["next_run_at"] == row["next_run_at"]

    await _drain(handler)
    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_run_now_does_not_slot_collide_with_a_scheduled_run(tmp_path):
    """NULL schedule_slot is distinct in the UNIQUE: manual runs never dedupe
    against, or get deduped by, a scheduled run for the same definition."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    calls: list[str] = []

    async def fake_executor(app, definition_row):
        calls.append("run")
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": fake_executor}
    )

    await handler.handle(row)  # scheduled dispatch, claims + releases
    await _drain(handler)
    assert len(db.list_automation_runs("local", definition_id=row["id"])) == 1

    run_id = await handler.run_now(row)  # manual dispatch, same slot moment
    await _drain(handler)

    assert run_id is not None
    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 2
    assert calls == ["run", "run"]


@pytest.mark.asyncio
async def test_run_now_claim_refused_records_skipped_row_with_manual_reason(
    tmp_path,
):
    """A run already claimed (scheduled or manual) refuses a manual run the
    same way `handle`'s own overlap guard does: one skipped row, no second
    execution."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    gate = asyncio.Event()
    calls: list[int] = []

    async def gated_executor(app, definition_row):
        calls.append(1)
        await gate.wait()
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": gated_executor}
    )

    await handler.handle(row)  # spawns and claims definition_id
    run_id = await handler.run_now(row)  # sees the claim; skipped, no spawn
    assert run_id is None

    gate.set()
    await _drain(handler)

    assert calls == [1]  # the executor was never invoked a second time

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 2
    statuses = sorted(r["status"] for r in runs)
    assert statuses == ["completed", "skipped"]

    skipped = next(r for r in runs if r["status"] == "skipped")
    assert skipped["trigger_reason"] == "manual"
    assert skipped["schedule_slot"] is None
    assert skipped["run_summary"] == {"skipped": "overlap", "claimed_slot": None}


@pytest.mark.asyncio
async def test_run_now_no_executor_for_family_returns_none(tmp_path):
    db = _make_db(tmp_path)
    row = _make_definition(db, family="agent_task")
    handler = AutomationDefinitionHandler(db=db, executors={})

    run_id = await handler.run_now(row)

    assert run_id is None
    assert db.list_automation_runs("local", definition_id=row["id"]) == []


@pytest.mark.asyncio
async def test_a_db_error_inserting_the_running_row_does_not_strand_the_claim(
    tmp_path,
):
    db = _make_db(tmp_path)
    row = _make_definition(db)
    flaky = _RaiseOnceThenDelegate(
        db, exc=sqlite3.OperationalError("database is locked")
    )

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=flaky, executors={"recurring_question": fake_executor}
    )

    with pytest.raises(sqlite3.OperationalError):
        await handler.handle(row)

    # The claim must not be stranded by the unexpected DB failure.
    assert handler._claimed == set()

    # A second `handle` for the same definition must proceed past the
    # claim check (it is not treated as an overlap) -- no `skipped` row.
    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"
    assert not any(r["status"] == "skipped" for r in runs)


@pytest.mark.asyncio
async def test_advance_schedule_failure_terminalizes_the_run_and_releases_the_claim(
    tmp_path,
):
    """Finding C: if `update_automation_definition` (the schedule advance)
    raises after the `running` row was already inserted, the run must not
    be left stranded at `running` forever with the claim also stuck (the
    wedge) -- it must be best-effort terminalized as `failed`/`degraded`
    without spawning the executor, and the claim must be released so a
    later dispatch for a different slot proceeds normally."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    flaky = _RaiseOnceOnUpdateDefinitionThenDelegate(
        db, exc=sqlite3.OperationalError("database is locked")
    )
    called: list[int] = []

    async def fake_executor(app, definition_row):
        called.append(1)
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=flaky, executors={"recurring_question": fake_executor}
    )

    await handler.handle(row)  # advance raises -- must not raise out, must not spawn

    assert called == []  # the executor was never spawned
    assert handler._claimed == set()  # the claim was released
    assert handler._pending == set()  # nothing was spawned

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert runs[0]["outcome"] == "degraded"
    assert runs[0]["failure_reason"]["code"] == "advance_error"

    # A subsequent dispatch for a DIFFERENT slot (the flaky wrapper only
    # raises once) proceeds normally -- the handler itself is not wedged.
    row2 = dict(row)
    row2["next_run_at"] = "2026-01-02T00:00:00+00:00"
    await handler.handle(row2)
    await _drain(handler)

    assert called == [1]
    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 2
    statuses = sorted(r["status"] for r in runs)
    assert statuses == ["completed", "failed"]


@pytest.mark.asyncio
async def test_a_failed_advance_is_retried_when_the_same_slot_is_dispatched_again(
    tmp_path,
):
    """One failed schedule advance must not stop the automation for good.

    The run row for the slot already exists, so every later dispatch of the
    still-unadvanced row hits the slot UNIQUE. That dispatch has to finish
    the advance, without executing the slot."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    flaky = _RaiseOnceOnUpdateDefinitionThenDelegate(
        db, exc=sqlite3.OperationalError("database is locked")
    )
    called: list[int] = []
    queue_changes: list[int] = []

    async def fake_executor(app, definition_row):
        called.append(1)
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=flaky,
        executors={"recurring_question": fake_executor},
        on_queue_changed=lambda: queue_changes.append(1),
    )

    await handler.handle(row)  # the advance fails
    assert db.get_automation_definition(row["id"])["next_run_at"] == NEXT_RUN_ISO

    # What the scheduler does at its next queue reload: same row, same slot.
    [requeued] = db.list_armable_automation_definitions()
    await handler.handle(requeued)
    await _drain(handler)

    advanced = db.get_automation_definition(row["id"])
    assert datetime.fromisoformat(advanced["next_run_at"]) > datetime.now(timezone.utc)
    assert queue_changes == [1]
    assert handler._claimed == set()
    assert called == []  # the slot itself is not executed
    assert len(db.list_automation_runs("local", definition_id=row["id"])) == 1

    # The next slot runs normally.
    await handler.handle(advanced)
    await _drain(handler)
    assert called == [1]


@pytest.mark.asyncio
async def test_a_slot_interrupted_before_its_advance_is_moved_on(tmp_path):
    """A cancelled dispatch or an app exit can leave the slot's run row
    behind with the schedule never advanced."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    slot = schedule_slot_for(datetime.fromisoformat(NEXT_RUN_ISO))
    db.create_automation_run(
        "local", row["id"], row["version"], "scheduled", schedule_slot=slot
    )
    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": _never_called}
    )

    await handler.handle(row)

    advanced = db.get_automation_definition(row["id"])
    assert datetime.fromisoformat(advanced["next_run_at"]) > datetime.now(timezone.utc)
    assert handler._pending == set()


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            {"next_run_at": "2099-01-01T00:00:00+00:00", "bump_version": False},
            id="moved",
        ),
        pytest.param({"next_run_at": NEXT_RUN_ISO, "name": "Edited"}, id="edited"),
    ],
)
@pytest.mark.asyncio
async def test_a_stale_queue_row_does_not_advance_a_definition_that_changed(
    tmp_path, changes
):
    """A deduped row can also be a stale snapshot of a definition that has
    already advanced, or that the user has since rescheduled."""
    db = _make_db(tmp_path)
    row = _make_definition(db)

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=db, executors={"recurring_question": fake_executor}
    )
    await handler.handle(row)
    await _drain(handler)
    db.update_automation_definition(row["id"], **changes)

    await handler.handle(row)  # the old slot again
    await _drain(handler)

    assert (
        db.get_automation_definition(row["id"])["next_run_at"]
        == (changes["next_run_at"])
    )


@pytest.mark.asyncio
async def test_a_db_error_in_post_execution_bookkeeping_does_not_escape_the_spawned_task(
    tmp_path,
):
    """`_run`'s completed-path bookkeeping (`update_automation_run` after a
    successful executor call) must be contained the same way the executor
    call itself is: a DB error there must not become an unretrieved
    exception on the spawned task, must not strand the claim, and must
    still notify (as a failure, via the best-effort retry)."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    flaky = _RaiseOnceOnUpdateThenDelegate(
        db, exc=sqlite3.OperationalError("database is locked")
    )
    spy = _DispatchSpy()

    async def fake_executor(app, definition_row):
        return _FakeOutcome(outcome="finding")

    handler = AutomationDefinitionHandler(
        db=flaky,
        dispatch_service=spy,
        executors={"recurring_question": fake_executor},
    )

    await handler.handle(row)

    # No exception escapes the spawned task -- `gather` must return cleanly.
    pending = list(handler._pending)
    await asyncio.gather(*pending)

    # The claim is released despite the bookkeeping failure.
    assert handler._claimed == set()

    # The best-effort retry (this fake's SECOND `update_automation_run`
    # call) goes through: the run lands `failed`/`degraded`, not stranded
    # at `running`.
    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert runs[0]["outcome"] == "degraded"
    assert runs[0]["failure_reason"]["code"] == "bookkeeping_error"

    # The notification still fires, as a failure.
    assert len(spy.calls) == 1
    assert spy.calls[0]["payload"]["kind"] == "automation_run_failed"
    assert spy.calls[0]["severity"] == "warning"


@pytest.mark.asyncio
async def test_degraded_completed_outcome_notifies_with_the_failure_code_not_completed(
    tmp_path,
):
    """A `degraded` outcome on the "completed" status path must not send
    the generic "Completed." message -- that reads as success on every
    degraded interval run."""
    db = _make_db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()

    async def degraded_executor(app, definition_row):
        return _FakeOutcome(
            outcome="degraded",
            title="",
            summary="",
            failure_reason={"code": "retrieval_blocked"},
        )

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": degraded_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert runs[0]["status"] == "completed"
    assert runs[0]["outcome"] == "degraded"

    assert len(spy.calls) == 1
    message = spy.calls[0]["message"]
    assert "retrieval_blocked" in message
    assert message != "Completed."
