"""Trusted native and detached migration for the named workspace owner."""

from pathlib import Path

from .sql_identifier_core import split_migration_statements


def owned_workspace_migration() -> tuple[str, ...]:
    """Read the installed v11 DDL, retaining each complete trigger body."""
    return _migration(
        Path(__file__).with_name("migrations") / "workspaces_v10_to_v11_owned_sync.sql"
    )


def research_source_migration() -> tuple[str, ...]:
    """Read the installed native source-order and sync declarations."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v11_to_v12_research_source_sync.sql"
    )


def research_quick_note_migration() -> tuple[str, ...]:
    """Read the installed Quick Note relation and apply journal declarations."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v12_to_v13_research_quick_note_sync.sql"
    )


def research_studio_migration() -> tuple[str, ...]:
    """Read the Studio snapshot and conditional exchange declarations."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v13_to_v14_research_studio.sql"
    )


def research_studio_files_migration() -> tuple[str, ...]:
    """Read the private Studio file identity and original-byte declarations."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v14_to_v15_research_studio_files.sql"
    )


def output_metadata_migration() -> tuple[str, ...]:
    """Read the provenance columns added to output memberships."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v16_to_v17_output_metadata.sql"
    )


def copy_receipts_migration() -> tuple[str, ...]:
    """Read the payload-free cross-authority Copy receipt declarations."""
    return _migration(
        Path(__file__).with_name("migrations")
        / "workspaces_v17_to_v18_copy_receipts.sql"
    )


def _migration(sql: Path) -> tuple[str, ...]:
    return tuple(
        part.strip().removesuffix(";")
        for part in split_migration_statements(
            sql.read_text("utf-8"), error_type=ValueError
        )
    )
