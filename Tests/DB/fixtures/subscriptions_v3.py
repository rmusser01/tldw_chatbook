"""Construct the captured pre-clock physical schema from an empty native clock."""

import sqlite3


def remove_clock_columns(connection: sqlite3.Connection) -> None:
    """Reproduce the Watchlist DDL shared by Subscriptions v2 and v3."""
    remove_radar_tables(connection)
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_schedule_revision")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_last_claimed_date")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_activated_at")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_timezone")
    connection.execute("ALTER TABLE watchlists DROP COLUMN briefing_local_time")


def remove_radar_indexes(connection: sqlite3.Connection) -> None:
    """Restore a v5 to v10 catalog, which had only implicit Radar indexes."""
    for (name,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE name GLOB 'idx_radar_*'"
    ).fetchall():
        connection.execute(f"DROP INDEX {name}")


def remove_radar_tables(connection: sqlite3.Connection) -> None:
    """Restore the pre-Radar physical catalog for historical migration fixtures."""
    connection.execute("DROP TABLE radar_passages")
    connection.execute("DROP TABLE radar_evidence")
    connection.execute("DROP TABLE radar_pairs")
    connection.execute("DROP TABLE radar_choices")
    connection.execute("DROP TABLE radar_days")
    connection.execute("DROP TABLE radar_jobs")
    connection.execute("DROP TABLE radar_usage")
    connection.execute("DROP TABLE radar_analysis_settings")
    connection.execute("DROP TABLE radar_events")
    connection.execute("DROP TABLE radar_conflicts")
    connection.execute("DROP TABLE radar_observations")
    connection.execute("DROP TABLE radar_aliases")
    connection.execute("DROP TABLE radar_works")
    connection.execute("DROP TABLE radar_progress")
    connection.execute("DROP TABLE radar_profiles")
