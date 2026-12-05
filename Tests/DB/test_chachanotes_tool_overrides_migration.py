from __future__ import annotations

import sqlite3
from contextlib import closing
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


def _make_db() -> CharactersRAGDB:
    return CharactersRAGDB(db_path=":memory:", client_id="test-client")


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
    db = _make_db()
    assert validate_table_name("console_tool_override_preferences", "chachanotes") is True
    with db.transaction() as cur:
        triggers = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='console_tool_override_preferences'"
        ).fetchall()
        assert triggers == []
    assert db._get_db_version(db.get_connection()) == db._CURRENT_SCHEMA_VERSION
    assert db._CURRENT_SCHEMA_VERSION == 87


def test_crud_cas_corrupt_reset_fork_and_cascade():
    db = _make_db()
    c1 = _create_conv(db, "conv-1")
    c2 = _create_conv(db, "conv-2")
    c3 = _create_conv(db, "conv-3")

    with db.transaction() as cur:
        assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT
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
        assert read_tool_overrides(cur, c1) == saved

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

        copied = copy_tool_overrides_for_fork(cur, c1, c2)
        assert copied.disabled_tools == saved.disabled_tools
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

        # Saving empty disabled_tools deletes existing row and advances revision
        emptied = save_tool_overrides(
            cur,
            c1,
            expected_revision=1,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        assert emptied.read_status is ToolOverrideReadStatus.ABSENT
        assert emptied.revision == 2
        assert (
            cur.execute(
                "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
                (c1,),
            ).fetchone()
            is None
        )

        # Re-insert and corrupt payload: fails closed, refuses fork, reset recovers cleanly
        resaved = save_tool_overrides(
            cur,
            c1,
            expected_revision=0,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write"}),
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        assert resaved.revision == 1
        cur.execute(
            "UPDATE console_tool_override_preferences SET overrides_json='{bad' WHERE conversation_id=?",
            (c1,),
        )
        corrupt = read_tool_overrides(cur, c1)
        assert corrupt.read_status is ToolOverrideReadStatus.CORRUPT
        assert corrupt.blocks_send is True

        with pytest.raises(ToolOverrideConflictError):
            copy_tool_overrides_for_fork(cur, c1, c3)

        cleared = reset_tool_overrides_row(cur, c1)
        assert cleared.read_status is ToolOverrideReadStatus.ABSENT
        assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT

        # Hard delete cascades
        cur.execute("DELETE FROM conversations WHERE id=?", (c2,))
        row = cur.execute(
            "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
            (c2,),
        ).fetchone()
        assert row is None


def test_requires_parent_transaction_for_writes():
    db = _make_db()
    c1 = _create_conv(db, "conv-tx")
    conn = db.get_connection()
    assert not conn.in_transaction
    cur = conn.cursor()
    with pytest.raises(RuntimeError, match="tool_overrides_parent_transaction_required"):
        save_tool_overrides(
            cur,
            c1,
            expected_revision=0,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write"}),
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
    with pytest.raises(RuntimeError, match="tool_overrides_parent_transaction_required"):
        reset_tool_overrides_row(cur, c1)
    with pytest.raises(RuntimeError, match="tool_overrides_parent_transaction_required"):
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
            assert read_tool_overrides(cur, conv_id).read_status is ToolOverrideReadStatus.ABSENT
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
        assert upgraded_db._get_db_version(upgraded_db.get_connection()) == upgraded_db._CURRENT_SCHEMA_VERSION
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

    core_entry = next(row for row in CORE_SCHEMAS if row[0] == "db.chachanotes.primary")
    assert core_entry[1] == 87
    assert any("console_tool_override_preferences" in sql for sql in core_entry[2])
    assert len(CHACHANOTES_V87_SCHEMAS) == 4
    for lineage in CHACHANOTES_V87_SCHEMAS:
        assert any("console_tool_override_preferences" in sql for sql in lineage)

    assert len(_SUBSCRIPTIONS_TOOL_OVERRIDES_V87_SCHEMAS) == 8
    for hybrid_schema in _SUBSCRIPTIONS_TOOL_OVERRIDES_V87_SCHEMAS:
        assert any("console_tool_override_preferences" in sql for sql in hybrid_schema)
        assert _subscriptions_chachanotes_stamps(hybrid_schema) == ((87,),)

    core_adapter = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")
    policy = core_adapter.schema_policy()
    assert 87 in policy.versions
    assert 86 in policy.versions
    assert (86, 87, CHACHANOTES_TOOL_OVERRIDES_V86_TO_V87_SQL) in policy.migration_steps

    subs_adapter = next(a for a in recovery_adapters() if a.owner_id == "db.subscriptions")
    assert subs_adapter is not None

    # Validate live v87 DB and restricted v86 -> v87 candidate migration
    v87_path = tmp_path / "live_v87.sqlite"
    v87_db = CharactersRAGDB(db_path=str(v87_path), client_id="recovery-v87")
    v87_db.close_connection()
    assert core_adapter.validate(v87_path) == ()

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
