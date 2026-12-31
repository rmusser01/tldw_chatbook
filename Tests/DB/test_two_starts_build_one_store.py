"""Two copies of the app that build or upgrade the same store at once (TASK-69545).

Each store used to read its version before it held the write lock, so the slower
start repeated steps the other had finished. That ended its start, and could leave
a version in the file that no later start got past.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import pytest

from tldw_chatbook.DB import (
    base_db,
    Client_Media_DB_v2,
    Evals_DB,
    Library_Ingest_Jobs_DB,
    Prompts_DB,
    Workspace_DB,
)

pytestmark = pytest.mark.unit


class _Store(NamedTuple):
    build: Callable[[Path], None]
    connects: object  # the module whose connect_private_sqlite opens the file
    age: str = ""  # turns a finished file into one of an older version


def _media(path: Path) -> None:
    Client_Media_DB_v2.MediaDatabase(str(path), "test").close_connection()


def _prompts(path: Path) -> None:
    Prompts_DB.PromptsDatabase(str(path), "test").close_connection()


def _evals(path: Path) -> None:
    Evals_DB.EvalsDB(str(path), "test").close()


def _workspace(path: Path) -> None:
    Workspace_DB.WorkspaceDB(path, "test").close()


def _ingest_jobs(path: Path) -> None:
    Library_Ingest_Jobs_DB.LibraryIngestJobsDB(path, "test").close()


_STORES = {
    "media": _Store(_media, Client_Media_DB_v2),
    "prompts": _Store(_prompts, Prompts_DB),
    "evals": _Store(_evals, Evals_DB),
    # A new Evals file is made in one step; only an older one runs the migrations.
    "evals-upgrade": _Store(_evals, Evals_DB, "PRAGMA user_version = 2"),
    "workspace": _Store(_workspace, base_db),
    "ingest-jobs": _Store(_ingest_jobs, Library_Ingest_Jobs_DB),
}


@pytest.fixture(params=_STORES)
def store(request) -> _Store:
    return _STORES[request.param]


def _prepare(store: _Store, path: Path) -> None:
    if store.age:
        store.build(path)
        with closing(sqlite3.connect(path)) as conn:
            conn.execute(store.age)


def _contents(path: Path) -> tuple[list, list, int]:
    with closing(sqlite3.connect(path)) as conn:
        versions = []
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='schema_version'").fetchone():
            versions = conn.execute("SELECT version FROM schema_version").fetchall()
        return (
            conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall(),
            versions,
            conn.execute("PRAGMA user_version").fetchone()[0],
        )


def _is_unlocked(path: Path) -> bool:
    with closing(sqlite3.connect(path, timeout=0)) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return False
        conn.rollback()
        return True


def test_a_start_survives_a_rival_at_every_unlocked_moment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: _Store
) -> None:
    alone = tmp_path / "alone.db"
    _prepare(store, alone)
    store.build(alone)
    expected = _contents(alone)

    connect = store.connects.connect_private_sqlite
    watch = None

    def watched_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if watch is not None:
            conn.set_trace_callback(watch)
        return conn

    monkeypatch.setattr(store.connects, "connect_private_sqlite", watched_connect)
    stop = 0
    while True:
        path = tmp_path / f"{stop}.db"
        _prepare(store, path)
        moments = 0
        rival_error = None

        def before_statement(_sql: str, path: Path = path, stop: int = stop) -> None:
            nonlocal moments, rival_error, watch
            if watch is None or not _is_unlocked(path):
                return
            if moments == stop:
                watch = None
                try:
                    store.build(path)
                except Exception as error:  # noqa: BLE001 - SQLite would drop it
                    rival_error = error
            moments += 1

        watch = before_statement
        store.build(path)
        met_rival, watch = watch is None, None
        assert rival_error is None, stop
        if not met_rival:
            break
        assert _contents(path) == expected, stop
        store.build(path)  # The next start opens it too.
        stop += 1
    assert stop > 1  # Otherwise no rival ever ran.


def test_a_start_waits_for_a_file_that_is_not_in_wal_mode_yet(
    tmp_path: Path, store: _Store
) -> None:
    """SQLite's busy timeout does not cover the switch to WAL."""
    path = tmp_path / "store.db"
    store.build(path)
    with closing(sqlite3.connect(path, check_same_thread=False)) as other:
        assert other.execute("PRAGMA journal_mode = DELETE").fetchone() == ("delete",)
        other.execute("BEGIN IMMEDIATE")
        release = threading.Timer(0.3, other.rollback)
        release.start()
        try:
            store.build(path)
        finally:
            release.join()


@pytest.mark.parametrize(
    ("store_name", "database"),
    [
        ("media", Client_Media_DB_v2.MediaDatabase),
        ("prompts", Prompts_DB.PromptsDatabase),
    ],
)
def test_a_start_refuses_a_file_that_a_newer_app_upgraded_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store_name: str, database: type
) -> None:
    path = tmp_path / "store.db"
    build = _STORES[store_name].build
    transaction = database.transaction

    def late_transaction(self, *args, **kwargs):
        monkeypatch.setattr(database, "transaction", transaction)
        build(path)
        with closing(sqlite3.connect(path)) as newer:
            newer.execute("UPDATE schema_version SET version = 99")
            newer.commit()
        return transaction(self, *args, **kwargs)

    monkeypatch.setattr(database, "transaction", late_transaction)
    with pytest.raises(Exception, match="No migration path defined from version 99"):
        build(path)
