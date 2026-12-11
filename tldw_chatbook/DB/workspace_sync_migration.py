"""Trusted native and detached migration for the named workspace owner."""

from pathlib import Path

from .migration_sql import split_migration_statements


def owned_workspace_migration() -> tuple[str, ...]:
    """Read the installed v11 DDL, retaining each complete trigger body."""
    sql = (
        Path(__file__).with_name("migrations") / "workspaces_v10_to_v11_owned_sync.sql"
    )
    return tuple(
        part.strip().removesuffix(";")
        for part in split_migration_statements(
            sql.read_text("utf-8"), error_type=ValueError
        )
    )
