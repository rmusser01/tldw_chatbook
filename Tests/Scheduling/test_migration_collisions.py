"""Two processes that migrate a new Scheduling database at once (TASK-68377).

Every migration used to look at the schema first and take the write lock only
with its first write. A second process could finish the whole chain in between.
Here a rival tries exactly that after each statement of each migration. It does
not wait for a lock, so "locked" means the migration had shut it out.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_chatbook.Scheduling.db.migrations import (
    v0_to_v1,
    v1_to_v2,
    v2_to_v3,
    v3_to_v4,
    v4_to_v5,
    v5_to_v6,
    v6_to_v7,
)

pytestmark = pytest.mark.unit

_CHAIN = (v0_to_v1, v1_to_v2, v2_to_v3, v3_to_v4, v4_to_v5, v5_to_v6, v6_to_v7)


class _Db:
    """What a migration asks of its database: fresh connections."""

    def __init__(self, path: Path, factory=sqlite3.Connection, timeout=5.0):
        self._open = lambda: sqlite3.connect(path, factory=factory, timeout=timeout)

    def _get_connection(self) -> sqlite3.Connection:
        return self._open()


def _migrate_to(path: Path, version: int) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
    for step in _CHAIN[:version]:
        step.migrate(_Db(path))


@pytest.mark.parametrize("start", range(len(_CHAIN)))
def test_a_migration_survives_a_rival_after_any_of_its_statements(
    tmp_path: Path, start: int
) -> None:
    failures, stops, finished = [], 0, 0
    while True:
        path = tmp_path / f"{stops}.db"
        _migrate_to(path, start)
        seen = 0

        class Watched(sqlite3.Connection):
            def _after(self, cursor):
                nonlocal seen, finished
                if seen == stops:
                    try:
                        for step in _CHAIN:
                            step.migrate(_Db(path, timeout=0))
                        finished += 1
                    except sqlite3.OperationalError as error:
                        if "locked" not in str(error):
                            raise
                seen += 1
                return cursor

            def execute(self, *args):
                return self._after(super().execute(*args))

            def executescript(self, *args):
                return self._after(super().executescript(*args))

        try:
            _CHAIN[start].migrate(_Db(path, factory=Watched))
            for step in _CHAIN[start + 1 :]:
                step.migrate(_Db(path))
        except sqlite3.Error as error:
            failures.append((stops, str(error)))
        with closing(sqlite3.connect(path)) as conn:
            rows = conn.execute("SELECT version FROM schema_version").fetchall()
        if rows != [(len(_CHAIN),)]:
            failures.append((stops, rows))
        if seen <= stops:
            break
        stops += 1
    assert stops > 1  # Otherwise nothing was stopped.
    assert failures == []
    if start:
        assert finished == 0  # Shut out from the first look to the commit.
