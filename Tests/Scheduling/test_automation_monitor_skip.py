"""Monitor-mode silent skip for `recurring_question` runs (TASK-38578, ADR-368 B3).

With `monitor.enabled` reserved run state set for a definition, the
executor's monitor gate -- sitting between retrieval and the generation
call, reusing the SAME retrieval results -- digests the result set
(order-stable, snippet + provenance `modified_at`) and compares it to
`monitor.digest`: unchanged means the run returns a `skip_reason`
outcome without ever paying the continuity build or the model call;
changed means a normal run whose new digest (+ `monitor.digest_at`) is
stored BEFORE generation proceeds. Any error in the gate -- including a
raising retrieval seam -- fails open to a normal (degraded) run.

The handler side: a `skip_reason="no_change"` outcome is recorded as
`status="skipped"` / run `outcome="no_change"`, stamps
`watermark.last_success`, records no result row, and notifies through
the existing `on_skip` gate (silent unless `notification_policy.
on_skip` is true).

Executor tests fake only retrieval/generation (monkeypatched as
`automation_execution` module attributes, `test_automation_execution.py`'s
idiom); handler tests inject a skipping fake executor
(`test_automation_handler.py`'s idiom). Both use a real on-disk
`ScheduledTasksDB` because the monitor gate and the skip mapping are
DB-backed state transitions.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Library.library_rag_answer_service import (
    ANSWER_STATUS_READY,
    LibraryRagAnswer,
)
from tldw_chatbook.Scheduling import automation_execution
from tldw_chatbook.Scheduling.automation_execution import ExecutionOutcome
from tldw_chatbook.Scheduling.automation_run_state import RunStateService
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.scheduler.handlers.automation_handler import (
    AutomationDefinitionHandler,
)

pytestmark = pytest.mark.unit

NEXT_RUN_ISO = "2026-01-01T00:00:00+00:00"


def _db(tmp_path) -> ScheduledTasksDB:
    return ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")


# --- executor side -----------------------------------------------------------


class _FakeSearch:
    """Stand-in Library RAG search service -- retrieval is monkeypatched, so
    nothing calls it."""


def _row(source_id, chunk_id, snippet, modified=None):
    return SimpleNamespace(
        source_id=source_id, chunk_id=chunk_id, snippet=snippet,
        result_id=f"{source_id}-{chunk_id}", title=source_id, score=0.9,
        citations=(), score_kind="vector", vector_score=0.9,
        provenance={"modified_at": modified} if modified else None,
    )


def _outcome(rows, status="ok"):
    return SimpleNamespace(status=status, results=tuple(rows))


def _stub_retrieval(monkeypatch, rows, raises=False):
    calls = {"n": 0}

    async def fake_search(app, request):
        calls["n"] += 1
        if raises:
            raise RuntimeError("retrieval down")
        return _outcome(rows)

    monkeypatch.setattr(automation_execution, "run_library_rag_search", fake_search)
    return calls


def _stub_generation(monkeypatch, text="ANSWER"):
    calls = {"n": 0}

    async def fake_generate(**kwargs):
        calls["n"] += 1
        # A real `LibraryRagAnswer` shape: `_classify` reads `status` and
        # `citation_status` off whatever generation returned.
        return LibraryRagAnswer(status=ANSWER_STATUS_READY, text=text)

    monkeypatch.setattr(automation_execution, "generate_library_rag_answer", fake_generate)
    return calls


def _pin_target_resolution(monkeypatch):
    """Pin `[scheduling]` config and the Library provider resolver to
    "nothing configured" -- `resolve_execution_target`'s env-independence
    idiom (`test_automation_continuity.py`); not what these tests exercise."""
    monkeypatch.setattr(automation_execution, "get_cli_setting", lambda *a, **k: None)
    monkeypatch.setattr(
        automation_execution, "resolve_library_rag_answer_provider", lambda: (None, None)
    )


def _definition(definition_id="d1", question="What changed?"):
    return {
        "id": definition_id,
        "family": "recurring_question",
        "owner_id": "local",
        "lifecycle": "configured",
        "input": {"question": question, "config": {"scope": {"mode": "all"}}},
    }


@pytest.mark.asyncio
async def test_unchanged_digest_skips_generation(tmp_path, monkeypatch):
    db = _db(tmp_path)
    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _pin_target_resolution(monkeypatch)
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    gen = _stub_generation(monkeypatch)
    first = await automation_execution.execute_recurring_question(
        _FakeSearch(), _definition(), run_state_db=db
    )
    assert first.skip_reason is None
    second = await automation_execution.execute_recurring_question(
        _FakeSearch(), _definition(), run_state_db=db
    )
    assert second.skip_reason == "no_change"
    assert gen["n"] == 1  # only the first fire paid for generation


@pytest.mark.asyncio
async def test_changed_digest_runs_and_stores(tmp_path, monkeypatch):
    db = _db(tmp_path)
    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _pin_target_resolution(monkeypatch)
    calls = _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    _stub_generation(monkeypatch)
    await automation_execution.execute_recurring_question(_FakeSearch(), _definition(), run_state_db=db)
    assert calls["n"] == 1  # one retrieval per fire -- the gate never re-retrieves
    # same source id, new content -> digest differs -> runs again, one retrieval per fire
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "beta")])
    _stub_generation(monkeypatch)
    third = await automation_execution.execute_recurring_question(_FakeSearch(), _definition(), run_state_db=db)
    assert third.skip_reason is None
    assert RunStateService(db).get("d1", "monitor.digest") is not None


@pytest.mark.asyncio
async def test_monitor_disabled_and_fail_open(tmp_path, monkeypatch):
    db = _db(tmp_path)  # monitor.enabled unset
    _pin_target_resolution(monkeypatch)
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    gen = _stub_generation(monkeypatch)
    result = await automation_execution.execute_recurring_question(_FakeSearch(), _definition(), run_state_db=db)
    assert result.skip_reason is None and gen["n"] == 1

    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _stub_retrieval(monkeypatch, [], raises=True)  # digest path dies -> fail open
    _stub_generation(monkeypatch)
    result2 = await automation_execution.execute_recurring_question(_FakeSearch(), _definition(), run_state_db=db)
    assert result2.skip_reason is None  # degraded outcome path, NOT a skip


# --- handler side ------------------------------------------------------------


class _DispatchSpy:
    """Records dispatch kwargs; mirrors NotificationDispatchService.dispatch."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def dispatch(self, **kwargs: Any) -> dict:
        self.calls.append(kwargs)
        return {"persisted": True}


def _skip_outcome() -> ExecutionOutcome:
    """The executor's monitor-skip outcome shape (see `_monitor_skip_outcome`)."""
    return ExecutionOutcome(
        outcome="none",
        title="No change since the last run",
        summary="",
        answer=None,
        answer_mode="none",
        confidence={},
        source_refs=[],
        evidence_summary={
            "result_count": 1,
            "answer_present": False,
            "retrieval_status": "ok",
            "generation_status": "skipped_monitor",
        },
        failure_reason=None,
        skip_reason="no_change",
    )


def _make_definition(db: ScheduledTasksDB, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "owner_id": "local",
        "family": "recurring_question",
        "name": "Daily Q",
        "schedule": {"kind": "interval", "every_seconds": 3600},
        "input": {"question": "What happened today?"},
        "config": {},
        "finding_policy": {},
        "notification_policy": {},
        "next_run_at": NEXT_RUN_ISO,
    }
    kwargs.update(overrides)
    definition_id = db.create_automation_definition(**kwargs)
    row = db.get_automation_definition(definition_id)
    assert row is not None
    row["type"] = "automation_definition"
    return row


async def _drain(handler: AutomationDefinitionHandler) -> None:
    """Await every currently-pending spawned run to completion."""
    pending = list(handler._pending)
    if pending:
        await asyncio.gather(*pending)


@pytest.mark.asyncio
async def test_handler_maps_skip_to_skipped_row_watermark_and_silence(tmp_path):
    """A `skip_reason="no_change"` outcome records `status="skipped"` /
    `outcome="no_change"`, stamps `watermark.last_success`, writes no
    result row, and stays silent (`on_skip` defaults False)."""
    db = _db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()

    async def skipping_executor(app, definition_row):
        return _skip_outcome()

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": skipping_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    runs = db.list_automation_runs("local", definition_id=row["id"])
    assert len(runs) == 1
    assert runs[0]["status"] == "skipped"
    assert runs[0]["outcome"] == "no_change"

    watermark = RunStateService(db).get(row["id"], "watermark.last_success")
    assert isinstance(watermark, str) and watermark  # stamped on the skip

    assert db.list_automation_results("local", definition_id=row["id"]) == []
    assert spy.calls == []  # on_skip gate: silent by default


@pytest.mark.asyncio
async def test_handler_skip_notifies_automation_run_skipped_when_on_skip_enabled(tmp_path):
    db = _db(tmp_path)
    row = _make_definition(db, notification_policy={"on_skip": True})
    spy = _DispatchSpy()

    async def skipping_executor(app, definition_row):
        return _skip_outcome()

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": skipping_executor},
    )

    await handler.handle(row)
    await _drain(handler)

    assert len(spy.calls) == 1
    assert spy.calls[0]["payload"]["kind"] == "automation_run_skipped"
    assert spy.calls[0]["payload"]["outcome"] == "no_change"
    assert spy.calls[0]["severity"] == "information"


@pytest.mark.asyncio
async def test_failed_generation_does_not_store_monitor_digest_so_retry_runs(
    tmp_path, monkeypatch
):
    """A transient generation failure must not advance `monitor.digest`, or
    the retry ladder's next attempt would falsely skip the changed finding."""
    db = _db(tmp_path)
    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _pin_target_resolution(monkeypatch)
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "new-finding")])

    attempts = {"n": 0}

    async def flaky_generate(**kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient provider 503")
        return LibraryRagAnswer(status=ANSWER_STATUS_READY, text="RECOVERED")

    monkeypatch.setattr(
        automation_execution, "generate_library_rag_answer", flaky_generate
    )
    with pytest.raises(RuntimeError, match="transient provider 503"):
        await automation_execution.execute_recurring_question(
            _FakeSearch(), _definition(), run_state_db=db
        )
    assert RunStateService(db).get("d1", "monitor.digest") is None

    retry_outcome = await automation_execution.execute_recurring_question(
        _FakeSearch(), _definition(), run_state_db=db
    )
    assert retry_outcome.skip_reason is None
    assert retry_outcome.answer == "RECOVERED"
    assert attempts["n"] == 2
    assert RunStateService(db).get("d1", "monitor.digest") is not None


@pytest.mark.asyncio
async def test_handler_stamps_watermark_last_success_on_normal_completion(tmp_path):
    db = _db(tmp_path)
    row = _make_definition(db)
    spy = _DispatchSpy()

    async def ok_executor(app, definition_row):
        return ExecutionOutcome(
            outcome="finding",
            title="Found update",
            summary="Summary",
            answer="Answer",
            answer_mode="generated",
            confidence={},
            source_refs=[],
            evidence_summary={"result_count": 1},
            failure_reason=None,
        )

    handler = AutomationDefinitionHandler(
        db=db,
        dispatch_service=spy,
        executors={"recurring_question": ok_executor},
    )
    await handler.handle(row)
    await _drain(handler)

    watermark = RunStateService(db).get(row["id"], "watermark.last_success")
    assert isinstance(watermark, str) and watermark
