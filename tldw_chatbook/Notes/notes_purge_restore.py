"""Admission of a physically restored enrolled Notes library before any of its contents are read."""

from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3

from tldw_chatbook.Backup_Recovery.profile_paths import lexical_path


_DEVICE_NAME = "tldw_chatbook_notes_sync_state.db"
_EVIDENCE_ERRORS = (OSError, RuntimeError, ValueError, sqlite3.Error)
_CHAT_ENTITIES = (
    "conversations",
    "messages",
    "character_cards",
    "chat_dictionaries",
    "world_books",
    "world_book_entries",
)
_CHAT_LOG_TRIGGERS = {
    f"{entity}_sync_{operation}"
    for entity in _CHAT_ENTITIES
    for operation in ("create", "update", "delete", "undelete")
} | {
    f"sync_log_prune_{entity}{suffix}"
    for entity in _CHAT_ENTITIES
    for suffix in ("", "_hard")
}


def restored_generation() -> str:
    """Use the independently recorded generation minted on both isolated and replace restore."""
    from tldw_chatbook.Backup_Recovery.isolated_restore import verified_data_identity

    return json.dumps(verified_data_identity(), separators=(",", ":"))


def _digest(parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def witness_scope(row) -> str:
    return _digest(
        [
            row[key]
            for key in (
                "server_profile_id",
                "authenticated_principal_id",
                "dataset_id",
                "authority_id",
                "owner_id",
                "dataset_generation",
            )
        ]
    )


def witness_store(path: Path):
    """Select this installation's excluded Notes device store, including isolated native libraries."""
    from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore

    # Ordinary installed layout uses this same device-only store. A separately selected native
    # database keeps its witness in the selected directory; it never opens an unrelated profile.
    path = lexical_path(path)
    device_path = path.with_name(_DEVICE_NAME)
    if device_path == path:
        raise ValueError("Notes deletion witness must be separate from its product")
    return _digest(str(path)), NotesDeviceStateStore(device_path)


def witnessed_device(path: Path, scope) -> str | None:
    """Return the previously active device even when the restored product predates enrollment."""
    source, device = witness_store(path)
    with closing(device):
        witness = device.deletion_witnesses(source).get(witness_scope(scope))
        return witness[2] if witness else None


def observe_receipt(
    path: Path, scope, receipt: tuple[int, str | None], *, device_id: str | None = None
) -> None:
    source, device = witness_store(path)
    with closing(device):
        device.observe_deletion(
            source, witness_scope(scope), *receipt, verified_device_id=device_id
        )


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            """SELECT name FROM sqlite_schema WHERE type='table' AND
                name IN ('note_sync_purge_scopes','note_sync_first_links')"""
        )
    }


def _evidence(connection, source, device, tables):
    external = {
        scope: witness[:2]
        for scope, witness in device.deletion_witnesses(source).items()
    }
    native = {}
    if "note_sync_purge_scopes" not in tables:
        return native, external
    scopes = connection.cursor()
    scopes.row_factory = sqlite3.Row
    for row in scopes.execute("SELECT * FROM note_sync_purge_scopes"):
        receipt = connection.execute(
            """SELECT barrier_sequence,purge_id FROM note_sync_purges
                    WHERE scope_id=? ORDER BY barrier_sequence DESC LIMIT 1""",
            (row["scope_id"],),
        ).fetchone()
        native[witness_scope(row)] = tuple(receipt) if receipt else (0, None)
    return native, external


class _ObservedSource:
    """Check the receipt prefix only when another SQLite connection changed this live library."""

    def __init__(self, connection, path):
        self.connection = connection
        self.path = path
        self.witness = None
        self.version = connection.execute("PRAGMA data_version").fetchone()[0]

    def changed(self) -> bool:
        version = self.connection.execute("PRAGMA data_version").fetchone()[0]
        if self.version == version:
            return False
        self.version = version
        return True

    def matches(self) -> bool:
        try:
            tables = _tables(self.connection)
            if self.witness is None:
                if (
                    not _enrolled(self.connection, tables)
                    and not self.path.with_name(_DEVICE_NAME).exists()
                ):
                    return True
                self.witness = witness_store(self.path)
            native, external = _evidence(self.connection, *self.witness, tables)
            return native == external
        except _EVIDENCE_ERRORS:
            return False


def pending_restore(
    connection: sqlite3.Connection, source: tuple[int, int], generation: str
) -> bool:
    """An older first-link binding also carries its source witness across v94 → v95."""
    tables = _tables(connection)
    verified = set()
    if "note_sync_purge_scopes" in tables:
        for profile, principal, dataset, dev, ino, restored in connection.execute(
            """SELECT server_profile_id,authenticated_principal_id,dataset_id,verified_dev,
                      verified_ino,verified_generation FROM note_sync_purge_scopes"""
        ):
            if (dev, ino, restored) != (*source, generation):
                return True
            verified.add((profile, principal, dataset))
    if "note_sync_first_links" in tables:
        for profile, principal, dataset, dev, ino in connection.execute(
            """SELECT server_profile_id,authenticated_principal_id,dataset_id,source_dev,source_ino
               FROM note_sync_first_links JOIN note_sync_publish_bindings USING(binding_id)"""
        ):
            if (profile, principal, dataset) not in verified and (
                (dev, ino) != source or json.loads(generation)[1] != "ordinary"
            ):
                return True
    return False


def _enrolled(connection: sqlite3.Connection, tables: set[str]) -> bool:
    return bool(
        (
            "note_sync_purge_scopes" in tables
            and connection.execute(
                "SELECT 1 FROM note_sync_purge_scopes LIMIT 1"
            ).fetchone()
        )
        or (
            "note_sync_first_links" in tables
            and connection.execute(
                "SELECT 1 FROM note_sync_first_links LIMIT 1"
            ).fetchone()
        )
    )


def restored_notes_readable(connection: sqlite3.Connection, path: str | Path) -> bool:
    """Check a read-only Notes or search snapshot against the excluded device receipt.

    The caller holds the same SQLite read transaction through retrieval. No historical
    schema is upgraded and neither the product nor a missing device store is created.
    """
    try:
        path = lexical_path(path)
        tables = _tables(connection)
        enrolled = _enrolled(connection, tables)
        if not enrolled and not path.with_name(_DEVICE_NAME).exists():
            return True
        source_id, device = witness_store(path)
        with closing(device):
            native, external = _evidence(connection, source_id, device, tables)
        if native != external:
            return False
        if not enrolled:
            return True
        stat = path.stat()
        return not pending_restore(
            connection, (stat.st_dev, stat.st_ino), restored_generation()
        )
    except _EVIDENCE_ERRORS:
        return False


def install_restore_gate(db, connection: sqlite3.Connection) -> None:
    """Install protection on an ordinary product connection, preserving its semantic guard."""
    db._local.notes_restore_gate = None
    # An editor may already be open when another handle enrolls this physical source.
    monitor = _ObservedSource(connection, db.db_path)
    db._local.notes_purge_monitor = monitor
    enrolled = _enrolled(connection, _tables(connection))
    if not enrolled and not db.db_path.with_name(_DEVICE_NAME).exists():
        return
    matches = monitor.matches()
    if not enrolled and matches:
        return
    source = db.db_path.stat()
    identity = source.st_dev, source.st_ino
    generation = restored_generation()
    if not matches or pending_restore(connection, identity, generation):
        guard = RestoredNotesGate(
            connection, db._local.semantic_mutation_authorization, identity, generation
        )
        guard.block()
        db._local.notes_restore_gate = guard


class RestoredNotesGate:
    """Only the purge installer can read the quarantined product before the authenticated cut."""

    def __init__(self, connection, semantic, identity, generation) -> None:
        self.connection = connection
        self.semantic = semantic
        self.identity = identity
        self.generation = generation
        self.installing = False

    def _authorize(self, action, table, column, database, trigger):
        if table and action in {
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_INSERT,
            sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_DELETE,
        }:
            safe_metadata = {
                "note_sync_purge_scopes",
                "note_sync_purges",
                "note_sync_publish_bindings",
                "note_sync_first_links",
            }
            # Ordinary Chat writes maintain their own log rows and read RAG foreign keys.
            # Directly reading the shared log could expose a restored Note payload.
            if table == "sync_log" and trigger in _CHAT_LOG_TRIGGERS:
                return self.semantic.sqlite_authorizer(
                    action, table, column, database, trigger
                )
            if (
                action == sqlite3.SQLITE_READ
                and table.startswith("rag_")
                and column
                in {"profile_id", "conversation_id", "message_id", "trace_id"}
            ):
                return self.semantic.sqlite_authorizer(
                    action, table, column, database, trigger
                )
            if table not in safe_metadata and (
                table.startswith(("note_", "notes_", "rag_"))
                or table
                in {
                    "notes",
                    "sync_conflicts",
                    "sync_log",
                    "research_quick_note_owner_proofs",
                }
            ):
                return sqlite3.SQLITE_DENY
        return self.semantic.sqlite_authorizer(action, table, column, database, trigger)

    def block(self) -> None:
        self.connection.set_authorizer(self._authorize)

    def refresh(self, db) -> None:
        if (
            not self.installing
            and not self.connection.in_transaction
            and db._local.notes_purge_monitor.matches()
            and not pending_restore(self.connection, self.identity, self.generation)
        ):
            self.connection.set_authorizer(self.semantic.sqlite_authorizer)
            db._local.notes_restore_gate = None

    @contextmanager
    def installing_barrier(self):
        # Changing the authorizer invalidates SQLite's prepared SQL cache in both directions.
        self.installing = True
        self.connection.set_authorizer(self.semantic.sqlite_authorizer)
        try:
            yield
        finally:
            self.block()
            self.installing = False
