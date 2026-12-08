"""The restore sandbox's ChaChaNotes v90 -> v91 step (TASK-42130).

The step drops and recreates exactly two triggers on
``console_trace_surface_replacements``: the lineage trigger (rewritten) and
the owner guard (unchanged, recreated so it still fires first). A real v90
candidate holding a trace graph migrates to v91 inside the sandbox without
touching its source.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from threading import Event

import pytest

from tldw_chatbook.Backup_Recovery.sqlite_validation import _Restrictions
from tldw_chatbook.DB.recovery_core_schema import (
    CHACHANOTES_V90_LINEAGE_TRIGGER,
    CHACHANOTES_V90_SCHEMAS,
    CHACHANOTES_V91_LINEAGE_TRIGGER,
    CHACHANOTES_V91_RECREATED_TRIGGERS,
    CHACHANOTES_V91_SCHEMAS,
)

OK, DENY = sqlite3.SQLITE_OK, sqlite3.SQLITE_DENY
TABLE = "console_trace_surface_replacements"
LINEAGE = "console_trace_surface_replacements_lineage"
OWNER_GUARD = "console_trace_surface_replacements_owner_guard"
# What SQLite's DROP TRIGGER and CREATE TRIGGER ask for, beside themselves.
BOOKKEEPING = [
    (sqlite3.SQLITE_DELETE, "sqlite_master", None),
    (sqlite3.SQLITE_INSERT, "sqlite_master", None),
]


def _sandbox(step=True):
    restrictions = _Restrictions(sqlite3.connect(":memory:"))
    restrictions.migrating = True
    restrictions.migration_owner = "db.chachanotes.primary"
    restrictions.recreated_triggers = CHACHANOTES_V91_RECREATED_TRIGGERS if step else {}
    return restrictions


def test_the_step_lists_only_the_two_replacement_triggers():
    assert CHACHANOTES_V91_RECREATED_TRIGGERS == {LINEAGE: TABLE, OWNER_GUARD: TABLE}


def test_v91_catalogs_differ_from_v90_only_in_the_lineage_trigger():
    assert len(CHACHANOTES_V91_SCHEMAS) == len(CHACHANOTES_V90_SCHEMAS)
    for v90, v91 in zip(CHACHANOTES_V90_SCHEMAS, CHACHANOTES_V91_SCHEMAS, strict=True):
        assert set(v90) - set(v91) == {CHACHANOTES_V90_LINEAGE_TRIGGER}
        assert set(v91) - set(v90) == {CHACHANOTES_V91_LINEAGE_TRIGGER}


@pytest.mark.parametrize("name", [LINEAGE, OWNER_GUARD])
@pytest.mark.parametrize(
    "action",
    [sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_CREATE_TRIGGER],
    ids=["drop", "create"],
)
def test_the_step_may_drop_and_create_each_trigger(action, name):
    assert _sandbox().authorize(action, name, TABLE, "main", None) == OK
    # Outside the step the same request is refused.
    assert _sandbox(False).authorize(action, name, TABLE, "main", None) == DENY


@pytest.mark.parametrize(
    ("action", "first", "second"), BOOKKEEPING, ids=["delete", "insert"]
)
def test_the_step_may_write_its_catalog_rows(action, first, second):
    assert _sandbox().authorize(action, first, second, "main", None) == OK
    assert _sandbox(False).authorize(action, first, second, "main", None) == DENY


@pytest.mark.parametrize(
    ("action", "first", "second", "database", "source"),
    [
        # The table's other triggers.
        (sqlite3.SQLITE_DROP_TRIGGER, f"{TABLE}_no_update", TABLE, "main", None),
        (sqlite3.SQLITE_DROP_TRIGGER, f"{TABLE}_no_delete", TABLE, "main", None),
        (sqlite3.SQLITE_CREATE_TRIGGER, f"{TABLE}_no_delete", TABLE, "main", None),
        # A listed name on another table, and another table's lineage guard.
        (
            sqlite3.SQLITE_CREATE_TRIGGER,
            LINEAGE,
            "console_trace_surface_nodes",
            "main",
            None,
        ),
        (
            sqlite3.SQLITE_DROP_TRIGGER,
            "console_trace_surface_nodes_contiguous",
            "console_trace_surface_nodes",
            "main",
            None,
        ),
        # The listed pair in the temp database, or from a trigger body.
        (sqlite3.SQLITE_CREATE_TRIGGER, LINEAGE, TABLE, "temp", None),
        (sqlite3.SQLITE_DROP_TRIGGER, LINEAGE, TABLE, "main", OWNER_GUARD),
        # Rewriting catalog text, or touching the table or its rows.
        (sqlite3.SQLITE_UPDATE, "sqlite_master", "sql", "main", None),
        (sqlite3.SQLITE_DROP_TABLE, TABLE, None, "main", None),
        (sqlite3.SQLITE_DELETE, TABLE, None, "main", None),
        (sqlite3.SQLITE_INSERT, TABLE, None, "main", None),
        (sqlite3.SQLITE_DELETE, "console_trace_surface_nodes", None, "main", None),
        # Bookkeeping from a trigger body.
        (sqlite3.SQLITE_INSERT, "sqlite_master", None, "main", LINEAGE),
    ],
    ids=[
        "no-update",
        "no-delete",
        "create-no-delete",
        "other-table",
        "node-contiguity",
        "temp",
        "trigger",
        "catalog-sql",
        "drop-table",
        "delete-rows",
        "insert-rows",
        "delete-nodes",
        "trigger-catalog-insert",
    ],
)
def test_the_step_refuses_anything_else(action, first, second, database, source):
    assert _sandbox().authorize(action, first, second, database, source) == DENY


def test_a_v90_candidate_with_a_trace_graph_migrates_without_touching_its_source(
    tmp_path,
):
    from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
    from Tests.DB.trace_lineage_graph import TraceGraph, populate_forked_graph
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.private_sqlite import copy_private_sqlite
    from tldw_chatbook.DB.recovery_core import core_adapters

    source = tmp_path / "v90.sqlite"
    with chachanotes_db_at_version(source, 90, client_id="v90-restore") as db:
        graph = populate_forked_graph(TraceGraph(db))
        db.get_connection().execute(
            """INSERT INTO console_trace_surface_replacements(
                   replacement_id, segment_id, predecessor_head_id,
                   start_node_id, start_sequence, end_node_id, end_sequence,
                   replacement_node_id)
               VALUES ('kept', 'child', ?, ?, 0, ?, 3, ?)""",
            (graph.id("c4"), graph.id("r0"), graph.id("c3"), graph.id("c5")),
        )
    before = source.read_bytes()
    candidate = tmp_path / "candidate.sqlite"
    copy_private_sqlite("recovery.core.chachanotes", source, candidate)
    adapter = next(
        owner for owner in core_adapters() if owner.owner_id == "db.chachanotes.primary"
    )
    assert validate_candidate(adapter, candidate, Event(), migrate=True) == ()
    with closing(sqlite3.connect(candidate)) as connection:
        assert (
            connection.execute(
                "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
            ).fetchone()[0]
            == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        )
        assert CharactersRAGDB._CURRENT_SCHEMA_VERSION >= 91
        assert connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = ?", (LINEAGE,)
        ).fetchone() == (CHACHANOTES_V91_LINEAGE_TRIGGER,)
        assert connection.execute(
            "SELECT replacement_id FROM console_trace_surface_replacements"
        ).fetchall() == [("kept",)]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert source.read_bytes() == before


def test_a_v90_candidate_with_an_altered_lineage_trigger_is_not_migrated(tmp_path):
    """The step runs only over an exact v90 catalog."""

    from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.private_sqlite import copy_private_sqlite
    from tldw_chatbook.DB.recovery_core import core_adapters

    source = tmp_path / "v90.sqlite"
    with chachanotes_db_at_version(source, 90, client_id="v90-altered") as db:
        connection = db.get_connection()
        connection.execute(f"DROP TRIGGER {LINEAGE}")
        connection.execute(
            f"CREATE TRIGGER {LINEAGE} BEFORE INSERT ON {TABLE} BEGIN SELECT 1; END"
        )
    candidate = tmp_path / "candidate.sqlite"
    copy_private_sqlite("recovery.core.chachanotes", source, candidate)
    adapter = next(
        owner for owner in core_adapters() if owner.owner_id == "db.chachanotes.primary"
    )
    assert validate_candidate(adapter, candidate, Event(), migrate=True) == (
        "unsupported_schema",
    )
