"""Install Radar tables and clean up work identities on subscription deletion."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from .sql_validation import split_migration_statements

if TYPE_CHECKING:
    from .Subscriptions_DB import SubscriptionsDB

_MIGRATIONS = (
    (5, "subscriptions_v4_to_v5_research_radar.sql"),
    (6, "subscriptions_v5_to_v6_radar_events.sql"),
    (7, "subscriptions_v6_to_v7_radar_insights.sql"),
    (8, "subscriptions_v7_to_v8_radar_pairs.sql"),
    (9, "subscriptions_v8_to_v9_radar_evidence.sql"),
    (10, "subscriptions_v9_to_v10_radar_passages.sql"),
    (11, "subscriptions_v10_to_v11_radar_indexes.sql"),
)


def install_radar_schema(db: SubscriptionsDB) -> None:
    """Recheck each pending stamp under the writer lock for concurrent opens."""
    from .Subscriptions_DB import SubscriptionError

    current = db.conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    for version, filename in _MIGRATIONS:
        if current >= version:
            continue
        migration = Path(__file__).parent / "migrations" / filename
        with db.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                >= version
            ):
                continue
            for statement in split_migration_statements(
                migration.read_text(encoding="utf-8"), error_type=SubscriptionError
            ):
                conn.execute(statement)


def delete_subscription_rows(cursor: sqlite3.Cursor, subscription_id: int) -> bool:
    """Delete the subscription and release only orphaned Radar identities."""
    conn = cursor.connection
    radar = conn.execute(
        "SELECT 1 FROM radar_profiles WHERE source_id=?", (subscription_id,)
    ).fetchone()
    cursor.execute("DELETE FROM subscriptions WHERE id = ?", (subscription_id,))
    success = cursor.rowcount > 0
    if radar:
        conn.execute(
            "DELETE FROM radar_aliases WHERE (provider, record_id) NOT IN "
            "(SELECT provider, record_id FROM radar_observations)"
        )
        conn.execute(
            "DELETE FROM radar_works WHERE id NOT IN (SELECT work_id FROM radar_aliases)"
        )
    return success
