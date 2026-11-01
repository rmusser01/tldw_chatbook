"""Shared declarations and checks for literal, installed recovery SQLite call sites.

These helpers neither choose an authority nor open/copy a database. Each owner
retains its statically qualified private-SQLite calls and exact schema policy.
"""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Mapping

from tldw_chatbook.Backup_Recovery.models import SchemaPolicy, StorageItem


@dataclass(frozen=True)
class _SQLiteDeclaration:
    owner_id: str
    setting_name: str | None
    leaf: str
    versions: tuple[int, ...]
    schemas: tuple[tuple[int, tuple[str, ...]], ...]
    dependencies: tuple[str, ...] = ()
    activation_required: bool = True
    optional_default: bool = False

    def discover(self, config: Mapping[str, object]) -> tuple[StorageItem, ...]:
        # Only backup discovery needs the installed catalogs and path policy.
        from tldw_chatbook.DB.recovery_operations import _discover_sqlite_declaration

        return _discover_sqlite_declaration(self, config)

    def schema_policy(self) -> SchemaPolicy:
        return SchemaPolicy(self.owner_id, self.versions, self.schemas, ())

    def relocate(self, candidate: Path, mapping: Mapping[str, Path]) -> None:
        """Validate immutable historical bytes, granting no execution authority.

        Historical IDs, leases, pending states and paths are evidence, not local
        claims. Staged restore and the durable activation ledger (tasks17/20/21)
        own fresh local identities and reviewed bindings; this method never
        starts a runtime constructor or rewrites history to look locally approved.
        """
        issues = self.validate(candidate)
        if issues:
            raise ValueError(issues[0])


_STATISTICS = {
    ("table", name, name, f"CREATE TABLE {name}({','.join(columns)})"): (
        name,
        tuple((i, col, "", 0, None, 0, 0) for i, col in enumerate(columns)),
        (),
    )
    for name, columns in (
        ("sqlite_stat1", ("tbl", "idx", "stat")),
        ("sqlite_stat4", ("tbl", "idx", "neq", "nlt", "ndlt", "sample")),
    )
}


def _split_statistics(rows):
    """Separate only SQLite's exact engine-produced statistics table forms."""
    stats = tuple(row for row in rows if row in _STATISTICS)
    if len(stats) == 1 and stats[0][1] == "sqlite_stat4":
        raise ValueError("unsupported_schema")
    return tuple(row for row in rows if row not in _STATISTICS), stats


def _statistics_metadata(metadata, stats):
    if not stats:
        return metadata
    return tuple(
        sorted(
            (*metadata, *(_STATISTICS[row] for row in stats)),
            key=lambda item: (len(item), item[0]),
        )
    )


def _validate_sqlite(
    connection: sqlite3.Connection,
    versions: tuple[int, ...],
    schemas: tuple[tuple[int, tuple[str, ...]], ...],
    *,
    version_query: str = "PRAGMA user_version",
    allow_statistics: bool = False,
) -> tuple[str, ...]:
    from tldw_chatbook.Backup_Recovery.mobile_preview_budget import (
        current,
        integrity_cost,
        matching_schemas,
        reserve,
        scalar_cost,
    )
    from tldw_chatbook.Backup_Recovery.sqlite_validation import (
        _canvas_payload_issues,
        _canvas_schema_access,
        _catalog,
        _current_restrictions,
        _restrict_connection,
    )

    restrictions = _current_restrictions(connection)
    if any(
        "canvas_revision_payload_valid" in sql
        for _, schema in schemas
        for sql in schema
    ):
        if restrictions is None:
            restrictions = _restrict_connection(connection)
    else:
        connection.execute("PRAGMA trusted_schema=OFF")
    if current() is not None and not allow_statistics:
        matches = matching_schemas(connection, schemas)
        matched = tuple(row[0] for row in matches)
        actual = matches[0][1] if matches else ()
    else:
        catalog = _catalog(connection, _schemas=schemas)
        if allow_statistics:
            reserve(128 + 32 * len(catalog))
            catalog, _stats = _split_statistics(catalog)
        actual = tuple(row[3] for row in catalog if row[3] is not None)
        matched = tuple(known for known, schema in schemas if actual == schema)
    if not matched:
        return ("unsupported_schema",)
    scalar_cost(connection)
    version = connection.execute(version_query).fetchone()[0]
    if version not in versions or version not in matched:
        return ("unsupported_schema_version",)
    with _canvas_schema_access(connection, actual, restrictions):
        integrity_cost(connection)
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            return ("invalid_domain_reference",)
        payload_issues = _canvas_payload_issues(connection, restrictions)
        if payload_issues:
            return payload_issues
        if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            return ("invalid_sqlite_integrity",)
        return ()


@contextmanager
def _checked_capture(
    owner_id: str,
    item: StorageItem,
    destination: Path,
    cancel: Event,
    validate: Callable[[Path], tuple[str, ...]],
) -> Iterator[Callable[[], None]]:
    from tldw_chatbook.Backup_Recovery.admission import _local

    if item.owner != owner_id or item.path is None or item.status != "included":
        raise ValueError("invalid_capture_item")
    scope = getattr(_local, "capture_scope", None)
    if scope is None:
        raise ValueError("capture_requires_maintenance")
    scope.check()
    if destination.exists():
        raise FileExistsError("capture_destination_exists")

    def guard():
        if cancel.is_set():
            raise InterruptedError("cancelled")

    guard()
    yield guard
    guard()
    issues = validate(destination)
    if issues:
        raise ValueError(issues[0])
