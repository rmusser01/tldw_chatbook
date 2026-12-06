"""Retry ladder + automation incident seam tests (TASK-38579, ADR-368 B4).

Handler-level fakes throughout (no Library imports, no scheduler-loop
harness): executors are injected like `test_automation_handler.py`'s fakes,
notifications are recorded by a dispatch spy, and incidents are read straight
off the real `ScheduledTasksDB`. The ladder semantics under test: a run row
rearms while ``attempt <= len(offsets)`` (attempt is the 1-based number of
the just-failed try), so the default ``(5, 15, 30)`` offsets give the initial
attempt plus three retries at +5/+15/+30 -- exactly the spec's ladder.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any

import pytest

from tldw_chatbook.Scheduling.constants import _sanitize_automation_retry_offsets
from tldw_chatbook.Library.library_rag_answer_service import (
    ANSWER_STATUS_FAILED,
    LibraryRagAnswer,
)
from tldw_chatbook.Library.library_rag_service import LibraryRagSearchOutcome
from tldw_chatbook.Library.library_rag_state import LibraryRagResultRow
from tldw_chatbook.Scheduling import automation_execution
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.scheduler.handlers.automation_handler import (
    AutomationDefinitionHandler,
)
from tldw_chatbook.Scheduling.scheduler.loop import SchedulerLoop

pytestmark = pytest.mark.unit

NEXT_RUN_ISO = "2026-01-01T00:00:00+00:00"


@dataclass
class _FakeOutcome:
    """Stands in for `automation_execution.ExecutionOutcome` (same fields)."""

    outcome: str = "finding"
    title: str = "Found something"
    summary: str = "A short summary."
    answer: Any = None
    answer_mode: str = "none"
    confidence: dict = field(default_factory=dict)
    source_refs: list = field(default_factory=list)
    evidence_summary: dict = field(default_factory=dict)
    failure_reason: dict | None = None
    skip_reason: str | None = None


def _outcome_ok() -> _FakeOutcome:
    return _FakeOutcome(outcome="finding")


async def _ok_executor(app, definition_row) -> _FakeOutcome:
    return _outcome_ok()


async def _skip_executor(app, definition_row) -> _FakeOutcome:
    return _FakeOutcome(
        outcome="none",
        title="No change since the last run",
        skip_reason="no_change",
    )


async def _raising_executor(app, definition_row) -> _FakeOutcome:
    raise RuntimeError("provider 503")


async def _slow_executor(app, definition_row) -> _FakeOutcome:
    await asyncio.sleep(10)
    return _outcome_ok()


class _DispatchRecorder:
    """Records dispatched notifications as (definition_id, kind) pairs."""

    def __init__(self) -> None:
        self.notifications: list[tuple[Any, Any]] = []

    def dispatch(self, **kwargs: Any) -> dict:
        payload = kwargs.get("payload") or {}
        self.notifications.append(
            (kwargs.get("source_entity_id"), payload.get("kind"))
        )
        return {"persisted": True}


def _make_handler(
    tmp_path,
    offsets: tuple[float, ...] = (5.0, 15.0, 30.0),
    executor=_ok_executor,
) -> tuple[ScheduledTasksDB, AutomationDefinitionHandler, _DispatchRecorder]:
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    recorder = _DispatchRecorder()
    handler = AutomationDefinitionHandler(
        db=db,
        rag_search_service_getter=None,
        dispatch_service=recorder,
        on_queue_changed=lambda: None,
        handler_timeout_seconds=1,
        retry_offsets=offsets,
        executors={"recurring_question": executor},
    )
    return db, handler, recorder


def _seed_configured_definition(
    db: ScheduledTasksDB, owner_id: str = "local", config: dict | None = None
) -> dict:
    """A local-owner, lifecycle=configured recurring_question row (armable)."""
    definition_id = db.create_automation_definition(
        owner_id=owner_id,
        family="recurring_question",
        name="Daily Q",
        schedule={"kind": "interval", "every_seconds": 3600},
        input={"question": "What happened today?"},
        config=config or {},
        finding_policy={},
        notification_policy={},
        next_run_at=NEXT_RUN_ISO,
    )
    row = db.get_automation_definition(definition_id)
    assert row is not None
    return row


def _seed_failed_run(
    db: ScheduledTasksDB,
    definition: dict,
    *,
    attempt_count: int = 1,
    status: str = "queued",
    next_retry_at: datetime | None = None,
) -> dict:
    """A ladder-pending run row written through the DB's real create API."""
    db.create_automation_run(
        "local",
        definition["id"],
        definition.get("version") or 1,
        "scheduled",
        status=status,
        attempt_count=attempt_count,
        next_retry_at=next_retry_at,
    )
    runs = db.list_automation_runs("local", definition_id=definition["id"])
    assert len(runs) == 1
    return runs[0]


async def _drain(handler: AutomationDefinitionHandler) -> None:
    """Await every currently-pending spawned run to completion."""
    pending = list(handler._pending)
    if pending:
        await asyncio.gather(*pending)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --- AC#1: eligible failure rearms silently ----------------------------------


@pytest.mark.asyncio
async def test_eligible_failure_schedules_retry_without_alerting(tmp_path):
    db, handler, recorder = _make_handler(tmp_path, executor=_raising_executor)
    definition = _seed_configured_definition(db)

    await handler.handle(definition)
    await _drain(handler)

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "queued"  # non-terminal: retry pending
    assert run["attempt_count"] == 1
    assert run["next_retry_at"] is not None
    assert recorder.notifications == []  # suppressed while a retry is pending
    assert db.list_task_incidents(f"automation:{definition['id']}") == []


# --- AC#2: the retry is UPDATE+spawn, never a second run row -----------------


@pytest.mark.asyncio
async def test_due_retry_dispatches_update_path_no_new_row(tmp_path):
    db, handler, recorder = _make_handler(tmp_path, executor=_ok_executor)
    definition = _seed_configured_definition(db)
    _seed_failed_run(
        db,
        definition,
        attempt_count=1,
        next_retry_at=_utcnow() - timedelta(minutes=1),
    )
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]

    await handler.run_retry(run)

    runs = db.list_automation_runs("local", definition_id=definition["id"])
    assert len(runs) == 1  # UPDATE of the same row, no re-insert
    assert runs[0]["status"] == "completed"
    assert runs[0]["next_retry_at"] is None  # ladder closed
    # The retry's finding is not dropped: the result row lands as usual.
    results = db.list_automation_results("local", definition_id=definition["id"])
    assert len(results) == 1 and results[0]["kind"] == "finding"


@pytest.mark.asyncio
async def test_claim_collision_consumes_nothing(tmp_path):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    _seed_failed_run(db, definition, attempt_count=1, next_retry_at=_utcnow())
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    handler._claimed.add(definition["id"])  # manual run-now in flight

    await handler.run_retry(run)

    runs = db.list_automation_runs("local", definition_id=definition["id"])
    assert len(runs) == 1  # no overlap-skipped row either
    assert runs[0]["attempt_count"] == 1  # unchanged: nothing consumed
    assert runs[0]["status"] == "queued"  # retried next tick, not abandoned


@pytest.mark.asyncio
async def test_loop_tick_scan_spawns_due_retry(tmp_path):
    """The tick's due-retry scan (inside the admitted tick) fires the retry."""
    db, handler, recorder = _make_handler(tmp_path, executor=_ok_executor)
    definition = _seed_configured_definition(db)
    _seed_failed_run(
        db,
        definition,
        attempt_count=1,
        next_retry_at=_utcnow() - timedelta(minutes=1),
    )

    # Explicit absent sentinel + tmp heartbeat: this suite must not depend
    # on the default user-data paths (environmentally unstable here; the
    # missing sentinel reads as NOT stopped by design).
    loop = SchedulerLoop(
        db,
        handlers={"automation_definition": handler},
        emergency_stop_path=tmp_path / "emergency_stop.json",
        heartbeat_path=tmp_path / "heartbeat.json",
    )
    await loop.tick()

    assert loop._retry_tasks  # spawned as a task, not awaited inline
    await asyncio.gather(*list(loop._retry_tasks))

    runs = db.list_automation_runs("local", definition_id=definition["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"


# --- AC#3: ownership / armability at fire time -------------------------------


@pytest.mark.asyncio
async def test_ownership_transfer_stands_down(tmp_path):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db, owner_id="server:user-1")
    _seed_failed_run(db, definition, attempt_count=1, next_retry_at=_utcnow())
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]

    await handler.run_retry(run)

    refreshed = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert refreshed["status"] == "failed"
    assert refreshed["failure_reason"]["code"] == "retry_abandoned"
    assert refreshed["retry_exhausted"] == 1


# --- AC#4: exhaustion terminalizes, opens the incident, notifies once --------


@pytest.mark.asyncio
async def test_exhaustion_terminal_failure_opens_incident_and_notifies_once(
    tmp_path,
):
    # One offset = one retry: the initial failure rearms (+5 min), the retry's
    # failure is attempt 2 of a 1-offset ladder and exhausts.
    db, handler, recorder = _make_handler(
        tmp_path, offsets=(5.0,), executor=_raising_executor
    )
    definition = _seed_configured_definition(db)

    await handler.handle(definition)  # attempt 1 fails -> rearmed, silent
    await _drain(handler)
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "queued" and run["attempt_count"] == 1
    assert recorder.notifications == []

    # Make the armed retry due and fire it through the same seam the loop uses.
    db.update_automation_run(
        run["id"], next_retry_at=_utcnow() - timedelta(minutes=1)
    )
    due = db.list_due_automation_retries(_utcnow())
    assert len(due) == 1
    await handler.run_retry(due[0])

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "failed" and run["retry_exhausted"] == 1
    assert len(recorder.notifications) == 1  # exactly one failure notice
    assert recorder.notifications[0] == (definition["id"], "automation_run_failed")
    incidents = db.list_task_incidents(f"automation:{definition['id']}")
    assert len(incidents) == 1
    assert incidents[0]["task_id"] == f"automation:{definition['id']}"


@pytest.mark.asyncio
async def test_successful_retry_closes_incident(tmp_path):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    db.record_task_failure(  # stale incident from an earlier occurrence
        f"automation:{definition['id']}",
        "automation_definition",
        "sig",
        _utcnow(),
    )
    _seed_failed_run(db, definition, attempt_count=1, next_retry_at=_utcnow())
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]

    await handler.run_retry(run)

    incidents = db.list_task_incidents(f"automation:{definition['id']}")
    assert len(incidents) == 1
    assert incidents[0]["status"] == "closed"


# --- AC#5: non-laddering classes and the offsets junk rule -------------------


@pytest.mark.asyncio
async def test_timed_out_never_ladders(tmp_path):
    db, handler, recorder = _make_handler(tmp_path, executor=_slow_executor)
    definition = _seed_configured_definition(db)

    await asyncio.wait_for(handler.handle(definition), timeout=5)
    await _drain(handler)  # the spawned run hits the 1 s handler timeout

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "timed_out"
    assert run["next_retry_at"] is None
    assert run["attempt_count"] == 0
    assert db.list_task_incidents(f"automation:{definition['id']}") == []


@pytest.mark.asyncio
async def test_interrupted_retry_does_not_rearm(tmp_path):
    db, _handler, _rec = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    _seed_failed_run(
        db,
        definition,
        attempt_count=1,
        status="queued",
        next_retry_at=_utcnow() + timedelta(minutes=5),
    )

    db.reconcile_stale_automation_runs(older_than_seconds=0)  # startup path

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] in ("failed", "interrupted")  # terminalized
    # The ladder does not re-arm: the terminalized row is never due again.
    assert db.list_due_automation_retries(_utcnow()) == []


def test_offsets_sanitizer():
    assert _sanitize_automation_retry_offsets([5, 15, 30]) == (5.0, 15.0, 30.0)
    assert _sanitize_automation_retry_offsets([5, "x", -1]) == (5.0,)
    assert _sanitize_automation_retry_offsets([]) == ()  # disables the ladder
    assert _sanitize_automation_retry_offsets(None) == (5.0, 15.0, 30.0)
    # bools are not numbers here (True is an int in Python)
    assert _sanitize_automation_retry_offsets([True, 5]) == (5.0,)
    # inf would make `now + timedelta(minutes=inf)` raise; it is dropped
    assert _sanitize_automation_retry_offsets([float("inf")]) == ()


# --- Final review (2026-11-02): the in-band provider-transient class --------


def _rag_row() -> LibraryRagResultRow:
    """One healthy retrieval row (real `LibraryRagResultRow` shape)."""
    return LibraryRagResultRow(
        result_id="r1",
        title="Title r1",
        snippet="snippet",
        score=0.9,
        source_id="src-1",
        chunk_id="chunk-1",
        citations=(),
        provenance=MappingProxyType({"source_type": "media"}),
    )


async def _provider_503_search(app, request):
    """Retrieval succeeds (local Library infrastructure is not under test)."""
    return LibraryRagSearchOutcome(status="ready", results=(_rag_row(),))


async def _provider_503_answer(**kwargs):
    """The answer service's OWN provider-outage shape: an in-band FAILED
    `LibraryRagAnswer` -- `generate_library_rag_answer` never raises for a
    503/auth/rate-limit (mirrors `test_automation_execution.py`'s row-6
    parametrization of the answer service's failure statuses)."""
    return LibraryRagAnswer(
        status=ANSWER_STATUS_FAILED,
        text="",
        error="503 Service Unavailable",
    )


def _make_real_executor_handler(
    tmp_path, monkeypatch, offsets: tuple[float, ...] = (5.0, 15.0, 30.0)
) -> tuple[ScheduledTasksDB, AutomationDefinitionHandler, _DispatchRecorder]:
    """Handler wired to the REAL executor (the default registry -- no
    `executors=` injection), with only the two Library seams monkeypatched
    in `automation_execution`, so the run flows through the real
    `execute_recurring_question` classification. The answer fake is the
    in-band provider-failure shape, never a raise."""
    monkeypatch.setattr(automation_execution, "get_cli_setting", lambda *a, **k: None)
    monkeypatch.setattr(
        automation_execution,
        "resolve_library_rag_answer_provider",
        lambda: ("anthropic", "claude-haiku-4-5"),
    )
    monkeypatch.setattr(
        automation_execution, "run_library_rag_search", _provider_503_search
    )
    monkeypatch.setattr(
        automation_execution, "generate_library_rag_answer", _provider_503_answer
    )
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    recorder = _DispatchRecorder()
    handler = AutomationDefinitionHandler(
        db=db,
        rag_search_service_getter=None,
        dispatch_service=recorder,
        on_queue_changed=lambda: None,
        handler_timeout_seconds=5,
        retry_offsets=offsets,
    )
    return db, handler, recorder


@pytest.mark.asyncio
async def test_in_band_required_generation_failure_rearms_silently(
    tmp_path, monkeypatch
):
    """The ladder's target class is IN BAND (ADR-368 amendment): a
    required-mode run whose provider call failed with a FAILED answer --
    classified `generation_required_unavailable` -- must rearm through the
    shared ladder classifier exactly like a raising executor, or the ladder
    and the exhaustion-only incident seam are unreachable for real provider
    outages."""
    db, handler, recorder = _make_real_executor_handler(
        tmp_path, monkeypatch, offsets=(5.0, 15.0)
    )
    definition = _seed_configured_definition(
        db, config={"generation_mode": "required"}
    )

    await handler.handle(definition)
    await _drain(handler)

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "queued"  # rearmed, NOT completed/degraded
    assert run["attempt_count"] == 1
    assert run["next_retry_at"] is not None
    assert recorder.notifications == []  # suppressed while a retry is pending
    assert db.list_task_incidents(f"automation:{definition['id']}") == []


@pytest.mark.asyncio
async def test_in_band_failure_retry_advances_amplitude_then_exhaustions(
    tmp_path, monkeypatch
):
    """A retry that fails in-band again advances `attempt_count` exactly
    like the raising path (second rung), and repeated in-band failures
    exhaust: terminal `failed` + the incident opens + exactly one failure
    notification."""
    db, handler, recorder = _make_real_executor_handler(
        tmp_path, monkeypatch, offsets=(5.0, 15.0)
    )
    definition = _seed_configured_definition(
        db, config={"generation_mode": "required"}
    )

    await handler.handle(definition)  # attempt 1: rearmed
    await _drain(handler)

    # Fire the armed retry: it fails in-band again and climbs a rung.
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    db.update_automation_run(
        run["id"], next_retry_at=_utcnow() - timedelta(minutes=1)
    )
    await handler.run_retry(db.list_due_automation_retries(_utcnow())[0])
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "queued" and run["attempt_count"] == 2
    assert recorder.notifications == []

    # Third failure: the 2-offset ladder is exhausted -> terminal + incident
    # + one notification.
    db.update_automation_run(
        run["id"], next_retry_at=_utcnow() - timedelta(minutes=1)
    )
    await handler.run_retry(db.list_due_automation_retries(_utcnow())[0])
    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "failed" and run["retry_exhausted"] == 1
    assert run["failure_reason"]["code"] == "generation_required_unavailable"
    assert len(recorder.notifications) == 1
    assert recorder.notifications[0] == (definition["id"], "automation_run_failed")
    incidents = db.list_task_incidents(f"automation:{definition['id']}")
    assert len(incidents) == 1
    assert incidents[0]["task_id"] == f"automation:{definition['id']}"


@pytest.mark.asyncio
async def test_optional_mode_failed_answer_is_honest_success_never_ladders(
    tmp_path, monkeypatch
):
    """Optional-mode evidence-only completions stay on the completed path:
    a run that answers evidence-only (the provider failed but evidence was
    found) is an honest success and never ladders."""
    db, handler, recorder = _make_real_executor_handler(tmp_path, monkeypatch)
    definition = _seed_configured_definition(
        db, config={"generation_mode": "optional"}
    )

    await handler.handle(definition)
    await _drain(handler)

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "completed"
    assert run["outcome"] == "finding"  # evidence_only answer_mode, kept
    assert run["attempt_count"] == 0
    assert run["next_retry_at"] is None
    assert db.list_due_automation_retries(_utcnow()) == []


# --- Final review (2026-11-02): fresh success/skip closes open incidents ----


@pytest.mark.asyncio
async def test_fresh_success_closes_open_incident(tmp_path):
    """A fresh (non-retry) successful dispatch must close a prior open
    incident too -- otherwise exhaustion-gated `should_notify` suppression
    becomes lifetime-scoped (a later outage of the same signature never
    re-alerts)."""
    db, handler, recorder = _make_handler(tmp_path, executor=_ok_executor)
    definition = _seed_configured_definition(db)
    db.record_task_failure(  # open incident from an earlier occurrence
        f"automation:{definition['id']}",
        "automation_definition",
        "sig",
        _utcnow(),
    )

    await handler.handle(definition)
    await _drain(handler)

    incidents = db.list_task_incidents(f"automation:{definition['id']}")
    assert len(incidents) == 1
    assert incidents[0]["status"] == "closed"


@pytest.mark.asyncio
async def test_fresh_skip_closes_open_incident(tmp_path):
    """A fresh monitor-mode skip is a successful occurrence (ADR-368 B3) and
    closes a prior open incident, matching the retry door's skip branch."""
    db, handler, recorder = _make_handler(tmp_path, executor=_skip_executor)
    definition = _seed_configured_definition(db)
    db.record_task_failure(
        f"automation:{definition['id']}",
        "automation_definition",
        "sig",
        _utcnow(),
    )

    await handler.handle(definition)
    await _drain(handler)

    run = db.list_automation_runs("local", definition_id=definition["id"])[0]
    assert run["status"] == "skipped"
    incidents = db.list_task_incidents(f"automation:{definition['id']}")
    assert len(incidents) == 1
    assert incidents[0]["status"] == "closed"
