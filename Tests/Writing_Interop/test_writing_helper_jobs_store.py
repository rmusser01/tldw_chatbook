"""Tests for local writing_helper_jobs SQLite store, recovery migration, and scope seam."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import threading
from threading import Event

import pytest

from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.Writing_Interop import local_writing_service
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.recovery import _SCHEMA, recovery_adapters
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService

EXPECTED_JOB_KEYS = {
    "id",
    "source",
    "project_id",
    "origin_scene_id",
    "origin_scene_title",
    "kind",
    "status",
    "title",
    "prompt",
    "options",
    "context_snapshot",
    "provider_label",
    "result_markdown",
    "result_payload",
    "saved_target_ids",
    "error_message",
    "created_at",
    "updated_at",
    "completed_at",
}


def _writing_adapter():
    return next(
        adapter
        for adapter in recovery_adapters()
        if adapter.owner_id == "writing.local"
    )


def _build_legacy_v0_db(path: Path) -> Path:
    """Create a real v0 writing.local database from the declared v0 schema."""
    v0_catalog = next(sql_tuple for version, sql_tuple in _SCHEMA if version == 0)
    with closing(sqlite3.connect(path)) as conn:
        for statement in v0_catalog:
            conn.execute(statement)
        conn.execute(
            """
            INSERT INTO writing_projects (
                id, title, created_at, last_modified
            ) VALUES ('proj-legacy', 'Legacy Novel', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        conn.execute("PRAGMA user_version = 0")
        conn.commit()
    path.chmod(0o600)
    return path


def test_fresh_db_has_user_version_1_and_passes_recovery_validation(tmp_path):
    db_path = tmp_path / "writing.db"
    service = LocalWritingService(db_path)
    try:
        # Touch the store to trigger lazy file-backed schema creation.
        assert service.list_helper_jobs(source="local", project_id="proj-1") == []
    finally:
        service.close()

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)

    adapter = _writing_adapter()
    assert adapter.schema_policy().versions == (0, 1)
    assert adapter.validate(db_path) == ()
    assert validate_candidate(adapter, db_path, Event(), migrate=False) == ()


def test_legacy_v0_db_validates_and_migrates_via_recovery_policy(tmp_path):
    db_path = _build_legacy_v0_db(tmp_path / "writing_v0.db")
    adapter = _writing_adapter()

    # Genuine v0 database validates before migration.
    assert adapter.validate(db_path) == ()
    assert validate_candidate(adapter, db_path, Event(), migrate=False) == ()

    # Declared 0 -> 1 migration step exists on schema_policy().migration_steps.
    policy = adapter.schema_policy()
    step = next(
        (
            statements
            for start, end, statements in policy.migration_steps
            if start == 0 and end == 1
        ),
        None,
    )
    assert step is not None

    # Full restricted backup/recovery migration upgrades v0 -> v1 cleanly.
    assert validate_candidate(adapter, db_path, Event(), migrate=True) == ()
    assert adapter.validate(db_path) == ()

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)
        assert conn.execute(
            "SELECT title FROM writing_projects WHERE id = 'proj-legacy'"
        ).fetchone() == ("Legacy Novel",)
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'writing_helper_jobs'"
        ).fetchone() == ("writing_helper_jobs",)
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_writing_helper_jobs_scope'"
        ).fetchone() == ("idx_writing_helper_jobs_scope",)


def test_legacy_v0_db_upgrades_when_opened_by_local_writing_service(tmp_path):
    db_path = _build_legacy_v0_db(tmp_path / "writing_v0_open.db")
    service = LocalWritingService(db_path)
    try:
        project = service.get_project("proj-legacy")
        assert project is not None
        assert project["title"] == "Legacy Novel"

        job = service.create_helper_job(
            source="local",
            project_id="proj-legacy",
            kind="continuity",
            title="Check Act I timeline",
            prompt="Check for timeline contradictions.",
        )
        assert job["project_id"] == "proj-legacy"
    finally:
        service.close()

    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)

    adapter = _writing_adapter()
    assert adapter.validate(db_path) == ()
    assert validate_candidate(adapter, db_path, Event(), migrate=False) == ()


def test_local_writing_service_crud_isolation_recovery_and_pruning(tmp_path):
    service = LocalWritingService(tmp_path / "writing_crud.db")
    try:
        # Works with arbitrary project_id (no FK to writing_projects) and isolates (source, project_id).
        local_job = service.create_helper_job(
            source="local",
            project_id="shared-proj",
            kind="brainstorm",
            title="Local brainstorm",
            prompt="Give 3 twists.",
            origin_scene_id="scene-1",
            origin_scene_title="Opening",
            options={"scope": "scene"},
            context_snapshot={"scene_markdown": "Secret draft prose"},
            provider_label="openai/gpt-4o",
            status="queued",
            job_id="job-local-1",
        )
        assert set(local_job.keys()) == EXPECTED_JOB_KEYS
        assert local_job["id"] == "job-local-1"
        assert local_job["source"] == "local"
        assert local_job["project_id"] == "shared-proj"
        assert local_job["origin_scene_id"] == "scene-1"
        assert local_job["origin_scene_title"] == "Opening"
        assert local_job["options"] == {"scope": "scene"}
        assert local_job["context_snapshot"] == {"scene_markdown": "Secret draft prose"}
        assert local_job["result_payload"] == {}
        assert local_job["saved_target_ids"] == []
        assert local_job["result_markdown"] is None
        assert local_job["error_message"] is None
        assert local_job["completed_at"] is None

        server_job = service.create_helper_job(
            source="server",
            project_id="shared-proj",
            kind="research",
            title="Server research",
            prompt="Check medieval armor weights.",
            status="running",
            job_id="job-server-1",
        )
        assert server_job["source"] == "server"

        # get_helper_job
        assert service.get_helper_job("job-local-1")["title"] == "Local brainstorm"
        assert service.get_helper_job("missing-job") is None

        # (source, project_id) isolation
        local_list = service.list_helper_jobs(source="local", project_id="shared-proj")
        server_list = service.list_helper_jobs(source="server", project_id="shared-proj")
        assert [j["id"] for j in local_list] == ["job-local-1"]
        assert [j["id"] for j in server_list] == ["job-server-1"]

        # Create ready & failed jobs to confirm recover_interrupted_helper_jobs only touches queued/running.
        ready_job = service.create_helper_job(
            source="local",
            project_id="shared-proj",
            kind="notes",
            title="Ready result",
            prompt="Summarize.",
            status="ready",
            context_snapshot={"scene_markdown": "Keep until terminal"},
            job_id="job-ready-1",
        )
        assert ready_job["status"] == "ready"

        recovered = service.recover_interrupted_helper_jobs()
        assert recovered == 2
        assert service.get_helper_job("job-local-1")["status"] == "interrupted"
        assert (
            service.get_helper_job("job-local-1")["error_message"]
            == "Interrupted when app closed — click Retry to run again"
        )
        assert service.get_helper_job("job-server-1")["status"] == "interrupted"
        assert service.get_helper_job("job-ready-1")["status"] == "ready"

        # Non-terminal update preserves/updates context_snapshot.
        retried = service.update_helper_job(
            "job-local-1",
            status="queued",
            error_message=None,
            context_snapshot={"scene_markdown": "Refreshed prose"},
        )
        assert retried is not None
        assert retried["status"] == "queued"
        assert retried["context_snapshot"] == {"scene_markdown": "Refreshed prose"}

        # Saving clears context_snapshot to {} automatically.
        saved = service.update_helper_job(
            "job-ready-1",
            status="saved",
            result_markdown="## Notes\nGreat scene.",
            result_payload={"entries": [{"title": "Note 1"}]},
            saved_target_ids=["note-1", "note-2"],
            completed_at="2026-12-14T10:00:00Z",
        )
        assert saved is not None
        assert saved["status"] == "saved"
        assert saved["saved_target_ids"] == ["note-1", "note-2"]
        assert saved["result_payload"] == {"entries": [{"title": "Note 1"}]}
        assert saved["context_snapshot"] == {}

        # Updating missing job returns None; unknown field raises ValueError.
        assert service.update_helper_job("does-not-exist", status="failed") is None
        with pytest.raises(ValueError, match="Unsupported helper job field"):
            service.update_helper_job("job-ready-1", bogus_col="nope")

        # Discarding clears context_snapshot and hides from default list_helper_jobs.
        old_discarded = service.create_helper_job(
            source="local",
            project_id="shared-proj",
            kind="brainstorm",
            title="Old discarded",
            prompt="Old.",
            context_snapshot={"scene_markdown": "Should vanish on discard"},
            job_id="job-discard-old",
        )
        discarded = service.update_helper_job(old_discarded["id"], status="discarded")
        assert discarded is not None
        assert discarded["context_snapshot"] == {}

        recent_discarded = service.create_helper_job(
            source="local",
            project_id="shared-proj",
            kind="brainstorm",
            title="Recent discarded",
            prompt="Recent.",
            job_id="job-discard-recent",
        )
        service.update_helper_job(recent_discarded["id"], status="discarded")

        # Backdate old_discarded to 45 days ago.
        old_ts = (
            (datetime.now(timezone.utc) - timedelta(days=45))
            .isoformat()
            .replace("+00:00", "Z")
        )
        with service._transaction() as conn:
            conn.execute(
                "UPDATE writing_helper_jobs SET updated_at = ? WHERE id = ?",
                (old_ts, "job-discard-old"),
            )

        visible_ids = {
            item["id"]
            for item in service.list_helper_jobs(
                source="local", project_id="shared-proj", include_discarded=False
            )
        }
        assert "job-discard-old" not in visible_ids
        assert "job-discard-recent" not in visible_ids
        assert {"job-local-1", "job-ready-1"} <= visible_ids

        all_ids = {
            item["id"]
            for item in service.list_helper_jobs(
                source="local", project_id="shared-proj", include_discarded=True
            )
        }
        assert {"job-discard-old", "job-discard-recent"} <= all_ids

        # Prune discarded jobs older than 30 days.
        pruned = service.prune_discarded_helper_jobs(older_than_days=30)
        assert pruned == 1
        assert service.get_helper_job("job-discard-old") is None
        assert service.get_helper_job("job-discard-recent") is not None

        # delete_helper_job
        assert service.delete_helper_job("job-discard-recent") is True
        assert service.delete_helper_job("job-discard-recent") is False

        # Ordering: updated_at DESC, created_at DESC
        with service._transaction() as conn:
            conn.execute(
                "UPDATE writing_helper_jobs SET updated_at = ?, created_at = ? WHERE id = ?",
                ("2026-12-10T00:00:00Z", "2026-12-10T00:00:00Z", "job-local-1"),
            )
            conn.execute(
                "UPDATE writing_helper_jobs SET updated_at = ?, created_at = ? WHERE id = ?",
                ("2026-12-12T00:00:00Z", "2026-12-11T00:00:00Z", "job-ready-1"),
            )
        ordered = service.list_helper_jobs(source="local", project_id="shared-proj")
        assert [item["id"] for item in ordered] == ["job-ready-1", "job-local-1"]

        # purge_helper_jobs_for_project only removes target (source, project_id)
        purged = service.purge_helper_jobs_for_project(
            source="local", project_id="shared-proj"
        )
        assert purged == 2
        assert service.list_helper_jobs(source="local", project_id="shared-proj") == []
        assert [
            item["id"]
            for item in service.list_helper_jobs(
                source="server", project_id="shared-proj"
            )
        ] == ["job-server-1"]
    finally:
        service.close()


@pytest.mark.asyncio
async def test_writing_scope_service_helper_jobs_run_on_backend_thread_for_server_source(
    tmp_path, monkeypatch
):
    executed_threads: set[str] = set()
    real_connect = local_writing_service.connect_private_sqlite

    def _tracking_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(
            lambda _sql: executed_threads.add(threading.current_thread().name)
        )
        return conn

    monkeypatch.setattr(
        local_writing_service, "connect_private_sqlite", _tracking_connect
    )

    service = LocalWritingService(tmp_path / "writing_scope.db")
    scope = WritingScopeService(local_service=service, server_service=None)
    loop_thread = threading.current_thread().name

    try:
        created = await scope.create_helper_job(
            source="server",
            project_id="srv-proj-1",
            kind="continuity",
            title="Server project continuity",
            prompt="Check timeline.",
            origin_scene_id="srv-scene-1",
            origin_scene_title="Chapter 1",
            options={"scope": "project"},
            context_snapshot={"text": "prose"},
            provider_label="anthropic/claude",
        )
        assert created["source"] == "server"
        assert created["project_id"] == "srv-proj-1"

        fetched = await scope.get_helper_job(created["id"])
        assert fetched is not None
        assert fetched["id"] == created["id"]

        listed = await scope.list_helper_jobs(
            source="server", project_id="srv-proj-1"
        )
        assert [item["id"] for item in listed] == [created["id"]]

        interrupted = await scope.recover_interrupted_helper_jobs()
        assert interrupted == 1

        updated = await scope.update_helper_job(
            created["id"],
            status="discarded",
        )
        assert updated is not None
        assert updated["status"] == "discarded"
        assert updated["context_snapshot"] == {}

        pruned = await scope.prune_discarded_helper_jobs(older_than_days=30)
        assert pruned == 0

        deleted = await scope.delete_helper_job(created["id"])
        assert deleted is True

        second = await scope.create_helper_job(
            source="server",
            project_id="srv-proj-1",
            kind="notes",
            title="Second",
            prompt="Prompt",
        )
        assert second["source"] == "server"
        purged = await scope.purge_helper_jobs_for_project(
            source="server", project_id="srv-proj-1"
        )
        assert purged == 1
    finally:
        service.close()

    assert executed_threads
    assert loop_thread not in executed_threads
    assert all(name.startswith("writing-backend") for name in executed_threads)


@pytest.mark.asyncio
async def test_writing_scope_service_helper_jobs_raise_when_local_service_missing():
    scope = WritingScopeService(local_service=None, server_service=None)
    with pytest.raises(RuntimeError, match="Local writing service is unavailable"):
        await scope.list_helper_jobs(source="local", project_id="proj-1")
    with pytest.raises(RuntimeError, match="Local writing service is unavailable"):
        await scope.create_helper_job(
            source="local",
            project_id="proj-1",
            kind="notes",
            title="T",
            prompt="P",
        )


def test_local_writing_service_refuses_future_schema_version(tmp_path):
    db_path = tmp_path / "writing_future.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
    db_path.chmod(0o600)

    service = LocalWritingService(db_path)
    try:
        with pytest.raises(RuntimeError, match="newer than this build supports"):
            service.list_helper_jobs(source="local", project_id="proj-1")
    finally:
        service.close()


def test_writing_migration_authorizer_is_tightly_scoped():
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions

    with closing(sqlite3.connect(":memory:")) as conn:
        restrictions = _Restrictions(conn)
        restrictions.migrating = True
        restrictions.migration_owner = "writing.local"

        assert (
            restrictions.authorize(
                sqlite3.SQLITE_CREATE_TABLE, "writing_helper_jobs", None, "main", None
            )
            == sqlite3.SQLITE_OK
        )
        assert (
            restrictions.authorize(
                sqlite3.SQLITE_CREATE_INDEX,
                "idx_writing_helper_jobs_scope",
                "writing_helper_jobs",
                "main",
                None,
            )
            == sqlite3.SQLITE_OK
        )
        # Unrelated table/index or writes to domain tables stay denied.
        assert (
            restrictions.authorize(
                sqlite3.SQLITE_CREATE_TABLE, "evil_table", None, "main", None
            )
            == sqlite3.SQLITE_DENY
        )
        assert (
            restrictions.authorize(
                sqlite3.SQLITE_INSERT, "writing_helper_jobs", None, "main", None
            )
            == sqlite3.SQLITE_DENY
        )
        restrictions.migration_owner = "research.local"
        assert (
            restrictions.authorize(
                sqlite3.SQLITE_CREATE_TABLE, "writing_helper_jobs", None, "main", None
            )
            == sqlite3.SQLITE_DENY
        )


def test_restored_queued_and_running_jobs_stay_inert_on_open_until_explicit_recovery(
    tmp_path,
):
    db_path = tmp_path / "writing_restored.db"
    service = LocalWritingService(db_path)
    try:
        service.create_helper_job(
            source="local",
            project_id="proj-1",
            kind="brainstorm",
            title="Queued before backup",
            prompt="P1",
            status="queued",
            job_id="job-q",
        )
        service.create_helper_job(
            source="local",
            project_id="proj-1",
            kind="notes",
            title="Running before backup",
            prompt="P2",
            status="running",
            job_id="job-r",
        )
    finally:
        service.close()

    adapter = _writing_adapter()
    assert adapter.validate(db_path) == ()

    reopened = LocalWritingService(db_path)
    try:
        assert reopened.get_helper_job("job-q")["status"] == "queued"
        assert reopened.get_helper_job("job-r")["status"] == "running"
        assert reopened.recover_interrupted_helper_jobs() == 2
        assert reopened.get_helper_job("job-q")["status"] == "interrupted"
        assert reopened.get_helper_job("job-r")["status"] == "interrupted"
    finally:
        reopened.close()
