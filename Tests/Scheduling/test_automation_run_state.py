"""RunStateService + retrieval digest (TASK-38576, ADR-368).

The service is the ONLY writer surface Tasks 2-4 consume: reserved keys,
the 8 KiB serialized-value bound, fail-soft writes, and the order-stable
retrieval digest the monitor gate compares.
"""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from loguru import logger

from tldw_chatbook.Scheduling.automation_run_state import (
    RESERVED_KEYS,
    RunStateService,
    digest_retrieval_results,
)
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB


class _Row:  # minimal LibraryRagResultRow stand-in
    def __init__(self, source_id, chunk_id, snippet, modified=None):
        self.source_id, self.chunk_id, self.snippet = source_id, chunk_id, snippet
        self.provenance = {"modified_at": modified} if modified else None


def test_digest_stable_under_reordering():
    a = [_Row("s1", "c1", "alpha"), _Row("s2", "c2", "beta", modified="2026-10-01")]
    b = list(reversed(a))
    assert digest_retrieval_results(a) == digest_retrieval_results(b)


def test_digest_changes_on_snippet_or_timestamp():
    base = [_Row("s1", "c1", "alpha")]
    assert digest_retrieval_results(base) != digest_retrieval_results([_Row("s1", "c1", "changed")])
    assert digest_retrieval_results(base) != digest_retrieval_results([_Row("s1", "c1", "alpha", modified="2026-10-02")])


def test_service_roundtrip_reserved_and_bound(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    svc = RunStateService(db)
    svc.set("d1", "my-key", {"cursor": 3})
    assert svc.get("d1", "my-key") == {"cursor": 3}
    svc.set_reserved("d1", "monitor.enabled", True)
    assert svc.get("d1", "monitor.enabled") is True
    assert svc.scratch("d1") == {"my-key": {"cursor": 3}}  # reserved excluded
    with pytest.raises(ValueError):
        svc.set("d1", "big", "x" * (8 * 1024 + 1))
    svc.set("d1", "soft-fail", object())  # unserializable: logs, does not raise


def test_set_circular_value_fails_soft_not_contract_raise(tmp_path):
    """Final-review fix (2026-11-02): `json.dumps` raises ValueError("Circular
    reference detected") for a self-referential value -- a runtime fault to
    swallow like any other unserializable value, NOT the documented 8 KiB
    bound contract, so `set` must log it and never let it escape the
    fail-soft contract."""
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    svc = RunStateService(db)
    circular: list[Any] = []
    circular.append(circular)
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING")
    try:
        svc.set("d1", "loop", circular)  # must log + return, not raise
    finally:
        logger.remove(sink)
    assert any("loop" in entry for entry in logged)
    assert svc.get("d1", "loop") is None


# -- supporting coverage for the same ACs -------------------------------


def test_reserved_keys_are_the_adr_238_set():
    assert RESERVED_KEYS == frozenset({
        "watermark.last_success", "monitor.enabled", "monitor.digest", "monitor.digest_at"
    })


def test_set_reserved_rejects_scratch_keys(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    svc = RunStateService(db)
    with pytest.raises(ValueError):
        svc.set_reserved("d1", "my-key", {"cursor": 3})


def test_get_default_and_watermark_success(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    svc = RunStateService(db)
    assert svc.get("d1", "missing") is None
    assert svc.get("d1", "missing", default=0) == 0
    svc.watermark_success("d1", "2026-10-18T09:00:00+00:00")
    assert svc.get("d1", "watermark.last_success") == "2026-10-18T09:00:00+00:00"
    # the watermark is reserved: scratch never surfaces it
    assert svc.scratch("d1") == {}


def test_db_run_state_crud_roundtrip(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    assert db.get_automation_run_state("d1", "k") is None
    db.set_automation_run_state("d1", "k", {"n": 1})
    db.set_automation_run_state("d1", "k2", [1, 2])
    assert db.get_automation_run_state("d1", "k") == {"n": 1}
    assert db.list_automation_run_state("d1") == {"k": {"n": 1}, "k2": [1, 2]}
    # set is an upsert on the (definition_id, key) PK
    db.set_automation_run_state("d1", "k", {"n": 2})
    assert db.list_automation_run_state("d1") == {"k": {"n": 2}, "k2": [1, 2]}
    # auto-stamped updated_at
    with closing(db._get_connection()) as conn:
        stamped = conn.execute(
            "SELECT updated_at FROM automation_run_state "
            "WHERE definition_id = ? AND key = ?", ("d1", "k")
        ).fetchone()
    assert stamped is not None and stamped[0]
    db.delete_automation_run_state("d1", "k")
    assert db.get_automation_run_state("d1", "k") is None
    assert db.list_automation_run_state("d1") == {"k2": [1, 2]}
    # per-definition isolation
    assert db.list_automation_run_state("other") == {}


def test_db_run_state_size_bound_at_the_margin(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    # json.dumps('"' + 'x'*8190 + '"') is exactly 8192 bytes: allowed
    db.set_automation_run_state("d1", "edge", "x" * 8190)
    assert db.get_automation_run_state("d1", "edge") == "x" * 8190
    with pytest.raises(ValueError):
        db.set_automation_run_state("d1", "over", "x" * 8191)


def test_list_due_automation_retries_filters_and_orders(tmp_path):
    db = ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")
    now = datetime.now(timezone.utc)

    def _seed(definition, *, attempt, retry_at, status="queued", exhausted=0):
        run_id = db.create_automation_run(
            "local", definition, 1, "schedule",
            attempt_count=attempt, next_retry_at=retry_at,
            retry_exhausted=exhausted, status=status,
        )
        assert run_id is not None
        return run_id

    due_soon = _seed("d-soon", attempt=1, retry_at=now + timedelta(minutes=5))
    due_now = _seed("d-now", attempt=2, retry_at=now - timedelta(minutes=1))
    # Not due yet (future) -- excluded even though queued.
    _seed("d-later", attempt=1, retry_at=now + timedelta(minutes=30))
    # Due but no longer queued -- the ladder consumed it.
    _seed("d-done", attempt=1, retry_at=now - timedelta(minutes=2), status="completed")
    # Due but exhausted -- terminal, never re-fires.
    _seed(
        "d-exhausted", attempt=3, retry_at=now - timedelta(minutes=3), exhausted=1,
    )
    # A plain scheduled run (never ladder'd): next_retry_at NULL.
    _seed("d-plain", attempt=0, retry_at=None)

    rows = db.list_due_automation_retries(now + timedelta(minutes=10))
    assert [row["definition_id"] for row in rows] == ["d-now", "d-soon"]
    assert rows[0]["id"] == due_now and rows[1]["id"] == due_soon
    assert all(row["attempt_count"] >= 1 for row in rows)
