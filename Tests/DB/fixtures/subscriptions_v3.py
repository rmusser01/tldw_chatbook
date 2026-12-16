"""Construct the captured pre-clock physical schema from an empty native clock."""

import sqlite3


def remove_clock_columns(connection: sqlite3.Connection) -> None:
    """Reproduce the Watchlist DDL shared by Subscriptions v2 and v3."""
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_schedule_revision")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_last_claimed_date")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_activated_at")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_timezone")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_local_time")
