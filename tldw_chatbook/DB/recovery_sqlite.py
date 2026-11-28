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

from tldw_chatbook.Backup_Recovery.models import (
    SchemaPolicy,
    StorageItem,
    discovery_context,
    storage_logical_id,
)
from tldw_chatbook.Backup_Recovery.profile_paths import database_path, user_data_dir


def _sqlite_inventory_status(
    config, path, *, owner, setting_name=None, optional_default=False
):
    """Recognize observable absence only for an explicitly optional default.

    This cannot prove historical never-use after all deletion evidence is gone.
    Existing files, explicit selectors and residual SQLite state are never unused.
    """
    from tldw_chatbook.Backup_Recovery.file_inventory import _inventory_root
    from tldw_chatbook.Backup_Recovery.profile_paths import (
        DATABASE_PATHS,
        custom_database_input,
        setting,
    )

    item = _inventory_root(path, owner=owner, external=False)
    if item.status != "unused":
        return "unsupported" if item.status == "included_directory" else item.status
    if not optional_default:
        return "missing_required"
    if setting_name:
        row = next(row for row in DATABASE_PATHS if row[1] == setting_name)
        legacy = "~/.local/share/tldw_cli/" + row[3] if row[3] else None
        if (
            custom_database_input(setting(config, "database", setting_name), legacy)
            is not None
        ):
            return "missing_required"
    suffixes = ("-wal", "-shm", "-journal")
    if owner in {"tts.profile_store", "tts.references"}:
        suffixes += (".lock",)
    for suffix in suffixes:
        sidecar = _inventory_root(Path(str(path) + suffix), owner=owner, external=False)
        if sidecar.status != "unused":
            return "missing_required" if sidecar.status == "included" else "unavailable"
    return "unused"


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
        context = discovery_context(config)
        if self.setting_name:
            path = database_path(config, self.setting_name)
        elif self.owner_id == "db.agent_runs":
            path = database_path(config, "chachanotes_db_path").parent / self.leaf
        else:
            path = user_data_dir(config) / self.leaf
        status = _sqlite_inventory_status(
            config,
            path,
            owner=self.owner_id,
            setting_name=self.setting_name,
            optional_default=self.optional_default,
        )
        return (
            StorageItem(
                self.owner_id,
                storage_logical_id(context, self.owner_id),
                path,
                status,
                tuple(
                    storage_logical_id(context, owner)
                    for owner in ("config",) + self.dependencies
                ),
            ),
        )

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
    catalog = _catalog(connection)
    if allow_statistics:
        catalog, _stats = _split_statistics(catalog)
    actual = tuple(row[3] for row in catalog if row[3] is not None)
    matched = tuple(known for known, schema in schemas if actual == schema)
    if not matched:
        return ("unsupported_schema",)
    version = connection.execute(version_query).fetchone()[0]
    if version not in versions or version not in matched:
        return ("unsupported_schema_version",)
    with _canvas_schema_access(connection, actual, restrictions):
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
