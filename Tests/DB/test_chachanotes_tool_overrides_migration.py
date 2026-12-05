from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.console_tool_overrides import (
    copy_tool_overrides_for_fork,
    read_tool_overrides,
    reset_tool_overrides_row,
    save_tool_overrides,
)
from tldw_chatbook.DB.sql_validation import validate_table_name


@contextmanager
def _make_db() -> Iterator[CharactersRAGDB]:
    db = CharactersRAGDB(db_path=":memory:", client_id="test-client")
    try:
        yield db
    finally:
        db.close_connection()


def _create_conv(db: CharactersRAGDB, conv_id: str = "conv-1") -> str:
    db.add_conversation(
        {
            "id": conv_id,
            "root_id": conv_id,
            "character_id": None,
            "title": "Test",
        }
    )
    return conv_id


def test_schema_version_is_87_and_table_is_valid_and_unsynced():
    with _make_db() as db:
        assert (
            validate_table_name("console_tool_override_preferences", "chachanotes")
            is True
        )
        with db.transaction() as cur:
            triggers = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='console_tool_override_preferences'"
            ).fetchall()
            assert triggers == []
        assert db._get_db_version(db.get_connection()) == db._CURRENT_SCHEMA_VERSION
        assert db._CURRENT_SCHEMA_VERSION == 87


def test_crud_cas_corrupt_reset_fork_and_cascade():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-1")
        c2 = _create_conv(db, "conv-2")
        c3 = _create_conv(db, "conv-3")

        with db.transaction() as cur:
            sync_before = cur.execute("SELECT COUNT(*) FROM sync_log").fetchone()[0]

            # ABSENT + empty disabled_tools is a no-op at expected_revision
            assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT
            noop = save_tool_overrides(
                cur,
                c1,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset(),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert noop.read_status is ToolOverrideReadStatus.ABSENT
            assert noop.revision == 0
            assert (
                cur.execute(
                    "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
                    (c1,),
                ).fetchone()
                is None
            )

            # 0 -> 1: insert non-empty
            saved = save_tool_overrides(
                cur,
                c1,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write", "mcp:local:img::gen"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert saved.revision == 1
            assert saved.read_status is ToolOverrideReadStatus.VALID
            assert read_tool_overrides(cur, c1) == saved

            # Stale expected_revision conflicts
            with pytest.raises(ToolOverrideConflictError):
                save_tool_overrides(
                    cur,
                    c1,
                    expected_revision=0,
                    value=ConsoleSessionToolOverrides(
                        disabled_tools=frozenset({"local:fs_edit"}),
                        read_status=ToolOverrideReadStatus.VALID,
                    ),
                )

            # 1 -> 2: non-empty UPDATE
            updated = save_tool_overrides(
                cur,
                c1,
                expected_revision=1,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_edit"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert updated.revision == 2
            assert updated.disabled_tools == frozenset({"local:fs_edit"})
            assert read_tool_overrides(cur, c1) == updated

            # 2 -> 3: clearing existing row preserves monotonic CAS revision
            cleared = save_tool_overrides(
                cur,
                c1,
                expected_revision=2,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset(),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert cleared.read_status is ToolOverrideReadStatus.VALID
            assert cleared.disabled_tools == frozenset()
            assert cleared.revision == 3
            assert read_tool_overrides(cur, c1) == cleared

            # 3 -> 4: re-saving non-empty uses cleared.revision
            resaved = save_tool_overrides(
                cur,
                c1,
                expected_revision=cleared.revision,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert resaved.revision == 4
            assert resaved.read_status is ToolOverrideReadStatus.VALID
            assert read_tool_overrides(cur, c1) == resaved

            # Fork copies valid overrides at revision 1 on target
            copied = copy_tool_overrides_for_fork(cur, c1, c2)
            assert copied.disabled_tools == resaved.disabled_tools
            assert copied.revision == 1

            # Forking absent overrides produces ABSENT without creating a row
            absent_fork = copy_tool_overrides_for_fork(cur, c3, c3)
            assert absent_fork.read_status is ToolOverrideReadStatus.ABSENT
            assert (
                cur.execute(
                    "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
                    (c3,),
                ).fetchone()
                is None
            )

            # Corrupt payload fails closed, save_tool_overrides & fork refuse, reset recovers cleanly
            cur.execute(
                "UPDATE console_tool_override_preferences SET overrides_json='{bad' WHERE conversation_id=?",
                (c1,),
            )
            corrupt = read_tool_overrides(cur, c1)
            assert corrupt.read_status is ToolOverrideReadStatus.CORRUPT
            assert corrupt.blocks_send is True

            with pytest.raises(ToolOverrideConflictError):
                save_tool_overrides(
                    cur,
                    c1,
                    expected_revision=4,
                    value=ConsoleSessionToolOverrides(
                        disabled_tools=frozenset({"local:fs_write"}),
                        read_status=ToolOverrideReadStatus.VALID,
                    ),
                )

            with pytest.raises(ToolOverrideConflictError):
                copy_tool_overrides_for_fork(cur, c1, c3)

            reset = reset_tool_overrides_row(cur, c1)
            assert reset.read_status is ToolOverrideReadStatus.ABSENT
            assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT

            # Insert, update, clear, fork, and reset leave sync_log completely untouched
            assert cur.execute("SELECT COUNT(*) FROM sync_log").fetchone()[0] == sync_before

            # Hard delete cascades without emitting any tool-override sync_log rows
            cur.execute("DELETE FROM conversations WHERE id=?", (c2,))
            row = cur.execute(
                "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
                (c2,),
            ).fetchone()
            assert row is None
            assert (
                cur.execute(
                    "SELECT COUNT(*) FROM sync_log WHERE entity LIKE '%tool_override%'"
                ).fetchone()[0]
                == 0
            )


def test_save_rejects_invalid_arguments_and_blocking_values():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-invalid")
        with db.transaction() as cur:
            for bad_rev in (-1, True, False, "0"):
                with pytest.raises(
                    ToolOverrideConflictError, match="tool_override_invalid_argument"
                ):
                    save_tool_overrides(
                        cur,
                        c1,
                        expected_revision=bad_rev,  # type: ignore[arg-type]
                        value=ConsoleSessionToolOverrides(
                            disabled_tools=frozenset({"local:fs_write"}),
                            read_status=ToolOverrideReadStatus.VALID,
                        ),
                    )
            for status in (
                ToolOverrideReadStatus.UNHYDRATED,
                ToolOverrideReadStatus.CORRUPT,
            ):
                with pytest.raises(
                    ToolOverrideConflictError, match="tool_override_invalid_argument"
                ):
                    save_tool_overrides(
                        cur,
                        c1,
                        expected_revision=0,
                        value=ConsoleSessionToolOverrides(
                            disabled_tools=frozenset(),
                            read_status=status,
                        ),
                    )


def test_read_rejects_invalid_and_bool_row_metadata_as_corrupt():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-meta")
        conn = db.get_connection()
        conn.execute("PRAGMA ignore_check_constraints = ON")
        with db.transaction() as cur:
            cur.execute(
                "INSERT INTO console_tool_override_preferences "
                "(conversation_id, schema_version, revision, overrides_json) "
                "VALUES (?, ?, ?, ?)",
                (c1, 2, 1, '{"v":1,"disabled":[]}'),
            )
            bad_sv = read_tool_overrides(cur, c1)
            assert bad_sv.read_status is ToolOverrideReadStatus.CORRUPT
            assert bad_sv.blocks_send is True
            assert "schema_version=2" in (bad_sv.error_detail or "")
            assert "revision=1" in (bad_sv.error_detail or "")

            cur.execute(
                "UPDATE console_tool_override_preferences SET schema_version=1, revision=-1 WHERE conversation_id=?",
                (c1,),
            )
            bad_rev = read_tool_overrides(cur, c1)
            assert bad_rev.read_status is ToolOverrideReadStatus.CORRUPT
            assert bad_rev.blocks_send is True
            assert bad_rev.revision == 0
            assert "schema_version=1" in (bad_rev.error_detail or "")
            assert "revision=-1" in (bad_rev.error_detail or "")

    class _FakeCursor:
        def __init__(self, row):
            self._row = row

        def execute(self, _sql, _params):
            return self

        def fetchone(self):
            return self._row

    bool_sv = read_tool_overrides(
        _FakeCursor((True, 0, '{"v":1,"disabled":[]}')),  # type: ignore[arg-type]
        "conv-bool-sv",
    )
    assert bool_sv.read_status is ToolOverrideReadStatus.CORRUPT
    assert bool_sv.blocks_send is True
    assert "schema_version=True" in (bool_sv.error_detail or "")

    bool_rev = read_tool_overrides(
        _FakeCursor((1, True, '{"v":1,"disabled":[]}')),  # type: ignore[arg-type]
        "conv-bool-rev",
    )
    assert bool_rev.read_status is ToolOverrideReadStatus.CORRUPT
    assert bool_rev.blocks_send is True
    assert bool_rev.revision == 0
    assert "revision=True" in (bool_rev.error_detail or "")


def test_db_check_constraints_enforced():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-checks")
        with db.transaction() as cur:
            with pytest.raises(sqlite3.IntegrityError):
                cur.execute(
                    "INSERT INTO console_tool_override_preferences "
                    "(conversation_id, schema_version, revision, overrides_json) "
                    "VALUES (?, 2, 0, '{\"v\":1,\"disabled\":[]}')",
                    (c1,),
                )
            with pytest.raises(sqlite3.IntegrityError):
                cur.execute(
                    "INSERT INTO console_tool_override_preferences "
                    "(conversation_id, schema_version, revision, overrides_json) "
                    "VALUES (?, 1, -1, '{\"v\":1,\"disabled\":[]}')",
                    (c1,),
                )
            oversized = "x" * 131073
            with pytest.raises(sqlite3.IntegrityError):
                cur.execute(
                    "INSERT INTO console_tool_override_preferences "
                    "(conversation_id, schema_version, revision, overrides_json) "
                    "VALUES (?, 1, 0, ?)",
                    (c1, oversized),
                )


def test_soft_deleted_conversation_retains_override_row():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-soft-del")
        with db.transaction() as cur:
            saved = save_tool_overrides(
                cur,
                c1,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            cur.execute(
                "UPDATE conversations SET deleted=1 WHERE id=?",
                (c1,),
            )
            assert read_tool_overrides(cur, c1) == saved


def test_requires_parent_transaction_for_writes():
    with _make_db() as db:
        c1 = _create_conv(db, "conv-tx")
        conn = db.get_connection()
        assert not conn.in_transaction
        cur = conn.cursor()
        with pytest.raises(
            RuntimeError, match="tool_overrides_parent_transaction_required"
        ):
            save_tool_overrides(
                cur,
                c1,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
        with pytest.raises(
            RuntimeError, match="tool_overrides_parent_transaction_required"
        ):
            reset_tool_overrides_row(cur, c1)
        with pytest.raises(
            RuntimeError, match="tool_overrides_parent_transaction_required"
        ):
            copy_tool_overrides_for_fork(cur, c1, c1)


def test_upgrade_from_v86_to_v87_preserves_data_and_installs_table(tmp_path: Path):
    db_path = tmp_path / "v86_to_v87.sqlite"
    with patch.object(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 86):
        legacy_db = CharactersRAGDB(db_path=str(db_path), client_id="legacy-client")
        try:
            conv_id = _create_conv(legacy_db, "conv-v86")
            with legacy_db.transaction() as cur:
                tables = {
                    row[0]
                    for row in cur.execute(
                        "SELECT name FROM sqlite_schema WHERE type='table'"
                    ).fetchall()
                }
                assert "console_tool_override_preferences" not in tables
                assert legacy_db._get_db_version(legacy_db.get_connection()) == 86
        finally:
            legacy_db.close_connection()

    upgraded_db = CharactersRAGDB(db_path=str(db_path), client_id="upgraded-client")
    try:
        assert upgraded_db.get_conversation_by_id(conv_id) is not None
        with upgraded_db.transaction() as cur:
            assert (
                read_tool_overrides(cur, conv_id).read_status
                is ToolOverrideReadStatus.ABSENT
            )
            saved = save_tool_overrides(
                cur,
                conv_id,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
            assert saved.revision == 1
            assert read_tool_overrides(cur, conv_id) == saved
        assert (
            upgraded_db._get_db_version(upgraded_db.get_connection())
            == upgraded_db._CURRENT_SCHEMA_VERSION
        )
    finally:
        upgraded_db.close_connection()


def test_recovery_core_schema_and_operations_include_tool_overrides(tmp_path: Path):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_core import core_adapters
    from tldw_chatbook.DB.recovery_core_schema import (
        CHACHANOTES_TOOL_OVERRIDES_V86_TO_V87_SQL,
        CHACHANOTES_V87_SCHEMAS,
        CORE_SCHEMAS,
    )
    from tldw_chatbook.DB.recovery_operations import (
        _SUBSCRIPTIONS_TOOL_OVERRIDES_V87_SCHEMAS,
        _subscriptions_chachanotes_stamps,
        recovery_adapters,
    )

    core_entry = next(
        row for row in CORE_SCHEMAS if row[0] == "db.chachanotes.primary"
    )
    assert core_entry[1] == 87
    assert any("console_tool_override_preferences" in sql for sql in core_entry[2])
    assert len(CHACHANOTES_V87_SCHEMAS) == 4
    for lineage in CHACHANOTES_V87_SCHEMAS:
        assert any("console_tool_override_preferences" in sql for sql in lineage)

    assert len(_SUBSCRIPTIONS_TOOL_OVERRIDES_V87_SCHEMAS) == 8
    for hybrid_schema in _SUBSCRIPTIONS_TOOL_OVERRIDES_V87_SCHEMAS:
        assert any("console_tool_override_preferences" in sql for sql in hybrid_schema)
        assert _subscriptions_chachanotes_stamps(hybrid_schema) == ((87,),)

    core_adapter = next(
        a for a in core_adapters() if a.owner_id == "db.chachanotes.primary"
    )
    policy = core_adapter.schema_policy()
    assert 87 in policy.versions
    assert 86 in policy.versions
    assert (86, 87, CHACHANOTES_TOOL_OVERRIDES_V86_TO_V87_SQL) in policy.migration_steps

    subs_adapter = next(
        a for a in recovery_adapters() if a.owner_id == "db.subscriptions"
    )
    assert subs_adapter is not None

    # Validate live v87 DB with populated row and ensure validate_candidate preserves it
    v87_path = tmp_path / "live_v87.sqlite"
    v87_db = CharactersRAGDB(db_path=str(v87_path), client_id="recovery-v87")
    try:
        conv_id = _create_conv(v87_db, "conv-recovery")
        with v87_db.transaction() as cur:
            expected_saved = save_tool_overrides(
                cur,
                conv_id,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_write", "mcp:local:img::gen"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )
    finally:
        v87_db.close_connection()
    assert core_adapter.validate(v87_path) == ()
    assert validate_candidate(core_adapter, v87_path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(v87_path)) as conn:
        assert read_tool_overrides(conn.cursor(), conv_id) == expected_saved

    # Restricted v86 -> v87 candidate migration
    v86_path = tmp_path / "candidate_v86.sqlite"
    with patch.object(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 86):
        v86_db = CharactersRAGDB(db_path=str(v86_path), client_id="recovery-v86")
        v86_db.close_connection()
    assert core_adapter.validate(v86_path) == ()
    assert validate_candidate(core_adapter, v86_path, Event(), migrate=True) == ()
    with closing(sqlite3.connect(v86_path)) as conn:
        assert (
            conn.execute(
                "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
            ).fetchone()[0]
            == 87
        )
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='console_tool_override_preferences'"
            ).fetchone()
            is not None
        )
