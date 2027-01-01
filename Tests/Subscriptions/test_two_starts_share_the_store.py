"""Two starts that open the Watchlists store at once (TASK-68377)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from loguru import logger

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB, store_is_built

pytestmark = pytest.mark.unit


def test_a_store_is_built_only_once_its_last_step_is_stamped(tmp_path: Path) -> None:
    path = tmp_path / "subscriptions.db"
    assert not store_is_built(path)
    SubscriptionsDB(path, "cli").close()
    assert store_is_built(path)
    with closing(sqlite3.connect(path)) as conn:  # What a start in progress shows.
        conn.execute("UPDATE schema_version SET version = 3")
        conn.commit()
    assert not store_is_built(path)


def test_looking_at_a_store_another_start_uses_logs_no_warning(tmp_path: Path) -> None:
    path = tmp_path / "subscriptions.db"
    store = SubscriptionsDB(path, "cli")
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        assert Path(f"{path}-wal").stat().st_size  # Something to check in.
        assert store_is_built(path)
    finally:
        logger.remove(sink)
        store.close()
    assert not warnings


def test_a_search_trigger_another_start_recreated_is_taken(tmp_path: Path) -> None:
    path = tmp_path / "subscriptions.db"
    SubscriptionsDB(path, "cli").close()
    store = SubscriptionsDB(path, "cli")
    recreated = []

    with closing(sqlite3.connect(path, timeout=0)) as rival:

        def before(statement: str) -> None:
            words = statement.split()
            if words[:2] == ["CREATE", "TRIGGER"]:
                name = next(word for word in words[2:] if word.startswith("sub"))
                if name[-3:] in ("_ad", "_au") and name not in recreated:
                    rival.execute(statement)
                    recreated.append(name)

        store.conn.set_trace_callback(before)
        try:
            store._ensure_watchlists_schema()
        finally:
            store.conn.set_trace_callback(None)
            store.close()
    assert recreated == ["subscription_items_fts_ad", "subscription_items_fts_au"]
