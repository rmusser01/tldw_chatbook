"""Construct the captured pre-clock physical schema from an empty current store."""

import sqlite3

from tldw_chatbook.DB.subscriptions_schema import catalog_key, listening_objects


def remove_listening_objects(connection: sqlite3.Connection) -> None:
    """Undo Subscriptions v5 (ADR-367), leaving the exact v4 DDL."""
    # Triggers and indexes first, then children before the tables they reference.
    for sql in reversed(listening_objects()):
        kind, name = catalog_key(sql)
        connection.execute(f"DROP {kind} IF EXISTS {name}")


def remove_clock_columns(connection: sqlite3.Connection) -> None:
    """Reproduce the Watchlist DDL shared by Subscriptions v2 and v3."""
    remove_listening_objects(connection)
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_schedule_revision")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_last_claimed_date")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_activated_at")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_timezone")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_local_time")
