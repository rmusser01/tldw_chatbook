"""The installed queued-delegation migration of the AgentRuns store."""

import sqlite3
from functools import lru_cache
from pathlib import Path

from .sql_validation import split_migration_statements

QUEUED_RUNS_SCHEMA_VERSION = 34


@lru_cache(maxsize=1)
def queued_receipt_migration() -> tuple[str, ...]:
    """Load the installed statements shared by native and staged migration."""
    path = Path(__file__).with_name("migrations") / "agent_runs_v33_to_v34_queued_delegation.sql"
    return tuple(
        split_migration_statements(
            path.read_text(encoding="utf-8"), error_type=sqlite3.DatabaseError
        )
    )
