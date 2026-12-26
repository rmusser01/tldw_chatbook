"""TASK-48505: an undo never puts a database back beside a log of another file."""

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from Tests.Backup_Recovery.test_rollback_credentials import (
    _CALDAV_KEY,
    _caldav_case,
    _recover,
    _records,
)
from tldw_chatbook.Backup_Recovery import bootstrap, publication
from tldw_chatbook.Backup_Recovery.journal import Journal
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService

_REFUSED = "^rollback_sqlite_sidecar_present$"
_TEXT = {
    "calendar": ("external_calendar_accounts", "display_name"),
    "research": ("research_runs", "query"),
}


def _write_in_dying_process(path, name, value):
    """Commit to the WAL in a process that dies, as a crash would, before closing."""
    table, column = _TEXT[name]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,sqlite3,sys; os.umask(0o077); c=sqlite3.connect(sys.argv[1]); "
            "c.execute('PRAGMA journal_mode=WAL'); "
            "c.execute('PRAGMA wal_autocheckpoint=0'); "
            "c.execute(sys.argv[2], (sys.argv[3],)); c.commit(); os._exit(0)",
            str(path),
            f"UPDATE {table} SET {column}=?",
            value,
        ],
        check=True,
        timeout=60,
    )
    assert Path(f"{path}-wal").stat().st_size


def _leave_wal(path, name, scratch):
    """Leave a WAL whose writer never checkpointed, so the main file is untouched."""
    copy = scratch / "wal-writer.db"
    shutil.copyfile(path, copy)
    with closing(sqlite3.connect(copy)) as db:
        db.execute("PRAGMA journal_mode=WAL")
    _write_in_dying_process(copy, name, "stray")
    shutil.copyfile(f"{copy}-wal", f"{path}-wal")
    Path(f"{path}-wal").chmod(0o600)


def _leave_hot_journal(path, name, scratch):
    """Leave the journal of a writer that died before its first page write."""
    table, column = _TEXT[name]
    copy = scratch / "journal-writer.db"
    shutil.copyfile(path, copy)
    with closing(sqlite3.connect(copy, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA cache_size=1")
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"UPDATE {table} SET {column}='stray'")
        db.execute("CREATE TABLE pad(value)")
        db.executemany("INSERT INTO pad VALUES (zeroblob(4000))", [()] * 200)
        shutil.copyfile(f"{copy}-journal", f"{path}-journal")
        db.execute("ROLLBACK")
    Path(f"{path}-journal").chmod(0o600)


def _shown(path, name):
    """Read the value the way the app does: a normal open, which replays any log."""
    table, column = _TEXT[name]
    with closing(sqlite3.connect(path)) as db:
        return db.execute(f"SELECT {column} FROM {table}").fetchone()[0]


def _files(live):
    return {path: path.read_bytes() for path in live.rglob("*") if path.is_file()}


@pytest.fixture
def case(tmp_path, monkeypatch, helper_resource_root, request):
    """A Replace of two databases; neither has a log of its own unless asked."""
    recorded = getattr(request, "param", None) == "recorded"

    def settle(calendar):
        research = calendar.parents[2] / "research.db"
        if not recorded:
            # The last clean close checkpoints and removes the fixture's WAL.
            with closing(sqlite3.connect(research)) as db:
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("UPDATE research_runs SET query='previous'")
                db.commit()
            assert not Path(f"{research}-wal").exists()

    with _caldav_case(tmp_path, monkeypatch, helper_resource_root, settle) as (
        _plan,
        backend,
        calendar,
        replace,
    ):
        live = tmp_path / "live"

        def stop_at(step):
            def stopped(*args, **kwargs):
                raise KeyboardInterrupt("replacement interrupted")

            with monkeypatch.context() as patch:
                patch.setattr(publication, step, stopped)
                with pytest.raises(KeyboardInterrupt):
                    replace()
            pending, _ = bootstrap._records(tmp_path / "bootstrap")
            return pending[0]["operation_id"]

        yield (
            {"calendar": calendar, "research": live / "research.db"},
            backend,
            replace,
            stop_at,
        )


def _refused(tmp_path, operation, backend, action):
    """The refusal changes no file, keyring entry or recorded step."""
    live = tmp_path / "live"
    files, values = _files(live), dict(backend.values)
    events = [row.event for row in _records(tmp_path, operation)]
    with pytest.raises(ValueError, match=_REFUSED):
        _recover(tmp_path, operation, action)
    assert _files(live) == files
    assert backend.values == values
    assert [row.event for row in _records(tmp_path, operation)] == events
    assert not bootstrap.startup_permission(
        live / "config.toml", tmp_path / "bootstrap"
    )[0]


@pytest.mark.parametrize("action", ["finish", "rollback"])
@pytest.mark.parametrize(
    ("name", "leave"),
    [
        ("calendar", _leave_wal),
        ("research", _leave_wal),
        ("research", _leave_hot_journal),
    ],
)
def test_stray_log_refuses_the_undo_until_it_is_gone(
    tmp_path, case, name, leave, action
):
    paths, backend, _replace, stop_at = case
    operation = stop_at("finalize_candidate")
    leave(paths[name], name, tmp_path)
    _refused(tmp_path, operation, backend, action)
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{paths[name]}{suffix}").unlink(missing_ok=True)
    # Either direction is still open after the refusal, and completes.
    if action == "finish":
        assert _recover(tmp_path, operation, "finish") == "committed"
    else:
        assert _recover(tmp_path, operation) == "rolled_back"
        assert _shown(paths["research"], "research") == "previous"
        assert _shown(paths["calendar"], "calendar") == "Work"


def test_replace_keeps_recovery_pending_when_its_own_undo_meets_a_stray_log(
    tmp_path, case, monkeypatch
):
    paths, _backend, replace, _stop_at = case
    finalize = publication.finalize_candidate

    def disturbed(*args, **kwargs):
        _leave_wal(paths["research"], "research", tmp_path)
        return finalize(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(publication, "finalize_candidate", disturbed)
        with pytest.raises(ValueError, match=_REFUSED):
            replace()
    ((pending,), _) = bootstrap._records(tmp_path / "bootstrap")
    Path(f"{paths['research']}-wal").unlink()
    assert _recover(tmp_path, pending["operation_id"]) == "rolled_back"
    assert _shown(paths["research"], "research") == "previous"


@pytest.mark.parametrize("moment", ["before_unpublish", "before_restore"])
@pytest.mark.parametrize("name", ["research", "calendar"])
def test_log_that_appears_during_the_undo_never_meets_the_original(
    tmp_path, case, monkeypatch, name, moment
):
    """The calendar is remapped here, so it returns through its own move."""
    paths, backend, _replace, stop_at = case
    operation = stop_at("finalize_candidate")
    if name == "calendar":
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
    append, left = Journal._append, []
    _leave_wal(paths[name], name, tmp_path)
    wal = Path(f"{paths[name]}-wal")
    data = wal.read_bytes()
    wal.unlink()

    def disturbed(self, parent, event, evidence):
        append(self, parent, event, evidence)
        due = (
            event == "rollback_started"
            if moment == "before_unpublish"
            else event == "move_observed" and not paths[name].exists()
        )
        if due and not left:
            wal.write_bytes(data)
            wal.chmod(0o600)
            left.append(event)

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "_append", disturbed)
        with pytest.raises(ValueError, match=_REFUSED):
            _recover(tmp_path, operation)
    assert left and paths[name].exists() is (moment == "before_unpublish")
    wal.unlink()
    assert _recover(tmp_path, operation) == "rolled_back"
    assert _shown(paths["research"], "research") == "previous"
    assert _shown(paths["calendar"], "calendar") == "Work"


@pytest.mark.parametrize("suffix", ["-wal", "-journal", "-shm"])
def test_harmless_leftover_still_rolls_back(tmp_path, case, suffix):
    """An empty log holds nothing to replay; SQLite rebuilds a -shm on its own.

    A database whose own -wal and -shm were recorded refuses instead, because
    the leftover occupies their place (``rollback_originals_unverified``).
    """
    paths, _backend, _replace, stop_at = case
    operation = stop_at("finalize_candidate")
    leftover = Path(f"{paths['research']}{suffix}")
    leftover.write_bytes(b"\0" * 32768 if suffix == "-shm" else b"")
    leftover.chmod(0o600)
    assert _recover(tmp_path, operation) == "rolled_back"
    assert _shown(paths["research"], "research") == "previous"


@pytest.mark.parametrize("case", ["recorded"], indirect=True)
def test_recorded_wal_returns_with_its_database(tmp_path, case):
    paths, _backend, _replace, stop_at = case
    operation = stop_at("finalize_candidate")
    assert _recover(tmp_path, operation) == "rolled_back"
    assert Path(f"{paths['research']}-wal").stat().st_size
    assert _shown(paths["research"], "research") == "WAL-only"


@pytest.mark.parametrize("started", [False, True])
def test_wal_of_an_original_that_never_moved_is_its_own(
    tmp_path, case, monkeypatch, started
):
    """Finish must not part them: the log holds the reader's own latest rows."""
    paths, backend, replace, stop_at = case
    if started:
        append = Journal._append

        def stopped(self, parent, event, evidence):
            append(self, parent, event, evidence)
            if event == "publication_started":
                raise KeyboardInterrupt("replacement interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(Journal, "_append", stopped)
            with pytest.raises(KeyboardInterrupt):
                replace()
        ((pending,), _) = bootstrap._records(tmp_path / "bootstrap")
        operation = pending["operation_id"]
    else:
        operation = stop_at("publish_candidate")
    _write_in_dying_process(paths["calendar"], "calendar", "newer")
    files, values = _files(tmp_path / "live"), dict(backend.values)
    refusal = "publication_sqlite_sidecar_present" if started else "target_changed"
    with pytest.raises(ValueError, match=f"^{refusal}$"):
        _recover(tmp_path, operation, "finish")
    assert _files(tmp_path / "live") == files and backend.values == values
    assert _recover(tmp_path, operation) == "rolled_back"
    assert _shown(paths["calendar"], "calendar") == "newer"


def test_log_written_while_finish_moves_another_database_stays_with_its_own(
    tmp_path, case, monkeypatch
):
    """The check before each move, not only the one before the first."""
    paths, _backend, _replace, stop_at = case
    operation = stop_at("publish_candidate")
    retire, left = publication._retire, []

    def disturbed(item):
        retire(item)
        if not left:
            assert item.target != str(paths["calendar"])
            _write_in_dying_process(paths["calendar"], "calendar", "newer")
            left.append(item.target)

    with monkeypatch.context() as patch:
        patch.setattr(publication, "_retire", disturbed)
        with pytest.raises(ValueError, match="^publication_sqlite_sidecar_present$"):
            _recover(tmp_path, operation, "finish")
    assert left
    assert _recover(tmp_path, operation) == "rolled_back"
    assert _shown(paths["calendar"], "calendar") == "newer"


def test_log_that_appears_before_an_unmoved_calendar_is_remapped(
    tmp_path, case, monkeypatch
):
    """The remap moves this original aside, away from a log that is its own."""
    paths, backend, _replace, stop_at = case
    operation = stop_at("publish_candidate")
    backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
    append, left = Journal._append, []

    def disturbed(self, parent, event, evidence):
        append(self, parent, event, evidence)
        if event == "rollback_started":
            _leave_hot_journal(paths["calendar"], "calendar", tmp_path)
            left.append(event)

    with monkeypatch.context() as patch:
        patch.setattr(Journal, "_append", disturbed)
        with pytest.raises(ValueError, match="^publication_sqlite_sidecar_present$"):
            _recover(tmp_path, operation)
    assert left
    Path(f"{paths['calendar']}-journal").unlink()
    assert _recover(tmp_path, operation) == "rolled_back"
    assert _shown(paths["calendar"], "calendar") == "Work"


@pytest.mark.parametrize(
    ("leave", "refusal"),
    [
        (_leave_wal, "credential_sidecar_unprocessed"),
        (_leave_hot_journal, "publication_sqlite_sidecar_present"),
    ],
)
def test_log_beside_an_unmoved_calendar_refuses_before_its_new_password(
    tmp_path, case, leave, refusal
):
    """The remap would move this original aside, so it must refuse before it writes."""
    paths, backend, _replace, stop_at = case
    operation = stop_at("publish_candidate")
    backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
    leave(paths["calendar"], "calendar", tmp_path)
    files, values = _files(tmp_path / "live"), dict(backend.values)
    events = [row.event for row in _records(tmp_path, operation)]
    with pytest.raises(ValueError, match=f"^{refusal}$"):
        _recover(tmp_path, operation)
    assert backend.values == values
    assert [row.event for row in _records(tmp_path, operation)] == events
    assert _files(tmp_path / "live") == files


@pytest.mark.parametrize("prefix", ["rollback", "publication"])
def test_refusal_reaches_the_user_with_its_cause(tmp_path, case, prefix):
    """Through the service, which hides most errors while recovery is pending."""
    paths, backend, _replace, stop_at = case
    if prefix == "publication":
        operation = stop_at("publish_candidate")
        backend.values[_CALDAV_KEY] = "someone-elses-new-secret"
    else:
        operation = stop_at("finalize_candidate")
    _leave_hot_journal(paths["calendar"], "calendar", tmp_path)
    service = RecoveryService(tmp_path / "control")
    try:
        started = service.start_recovery(
            operation, action="rollback", rollback_password=b"rollback"
        )
        status = service.wait(started)
    finally:
        service.close()
    assert status["state"] == "recovery_required"
    assert status["issues"] == (f"{prefix}_sqlite_sidecar_present",)
    assert "-wal or -journal" in service.issue_message(status["issues"][0])


def test_name_too_long_for_a_log_is_not_an_error(tmp_path):
    """Every replaced file is looked at, and SQLite could not create this log."""
    from types import SimpleNamespace

    target = tmp_path / ("a" * 250)
    item = SimpleNamespace(
        target=str(target), logical_id="x", previous=SimpleNamespace(kind="file")
    )
    publication._refuse_stray_sqlite_logs(SimpleNamespace(artifacts=[item]))


def test_restored_file_named_like_a_log_is_known(tmp_path):
    """A plain file pair such as ``travel`` and ``travel-journal`` can be undone."""
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.journal import _Artifact, observe_artifact

    artifacts = []
    for name in ("travel", "travel-journal"):
        live, retained = tmp_path / name, tmp_path / f"retained-{name}"
        live.write_text("previous")
        previous = observe_artifact(live)
        live.rename(retained)
        live.write_text("restored")
        artifacts.append(
            _Artifact(
                logical_id=name,
                candidate=observe_artifact(live),
                target=str(live),
                previous=previous,
                retained=str(retained),
            )
        )
    prepared = SimpleNamespace(artifacts=artifacts)
    publication._refuse_stray_sqlite_logs(prepared)
    (tmp_path / "travel-wal").mkdir()
    (tmp_path / "travel-wal" / "note.txt").write_text("a folder is no log")
    publication._refuse_stray_sqlite_logs(prepared)
    (tmp_path / "travel-journal").write_text("someone else's")
    with pytest.raises(ValueError, match=_REFUSED):
        publication._refuse_stray_sqlite_logs(prepared)
