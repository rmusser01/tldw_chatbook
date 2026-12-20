"""Resolve Reading List references through admitted native Notes and Media mappings."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


class NativeReadingTargets:
    """Read only live rows witnessed in the selected server, principal and dataset."""

    def __init__(
        self,
        notes_db: CharactersRAGDB | None,
        media_db: MediaDatabase | None,
        *,
        server: str,
        principal: str,
        dataset: str,
        note_authority: str,
        media_authority: str,
    ) -> None:
        self.notes_db = notes_db
        self.media_db = media_db
        self._leases = ContextVar("reading_target_leases", default=None)
        self.scope = (server, principal, dataset)
        self.authorities = {"notes.note": note_authority, "media.item": media_authority}
        self.media_scope = hashlib.sha256(
            json.dumps(self.scope, separators=(",", ":")).encode()
        ).hexdigest()

    @contextmanager
    def retain(self, domains: tuple[str, ...]) -> Iterator[None]:
        """Admit the required sources before opening the distinct Collections owner transaction."""
        from tldw_chatbook.Backup_Recovery.activation import execution_scope

        stores = {
            "notes.note": ("db.chachanotes.primary", self.notes_db),
            "media.item": ("db.media.primary", self.media_db),
        }
        allowed = {}
        with ExitStack() as stack:
            for domain in domains:
                owner, db = stores[domain]
                allowed[domain] = bool(
                    db is not None
                    and not db.is_memory_db
                    and stack.enter_context(execution_scope((owner,), Path(db.db_path)))
                )
            token = self._leases.set(allowed)
            try:
                yield
            finally:
                self._leases.reset(token)

    def _lookup(self, domain: str, value: str, *, portable: bool):
        from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

        allowed = self._leases.get()
        if allowed is None:
            if domain not in self.authorities:
                return None
            with self.retain((domain,)):
                return self._lookup(domain, value, portable=portable)
        if not allowed.get(domain):
            return None
        if domain == "notes.note":
            from tldw_chatbook.DB.ChaChaNotes_DB import (
                CharactersRAGDBError as OwnerError,
            )
        else:
            from tldw_chatbook.DB.Client_Media_DB_v2 import DatabaseError as OwnerError
        try:
            return self._read(domain, value, portable=portable)
        except (RecoveryRequired, sqlite3.DatabaseError, OwnerError):
            return None

    def _read(self, domain: str, value: str, *, portable: bool):
        if domain == "notes.note" and self.notes_db is not None:
            field = "h.object_id" if portable else "h.local_note_id"
            with self.notes_db.transaction() as conn:
                return conn.execute(
                    f"""SELECT h.object_id, h.local_note_id FROM note_sync_replica_heads h
                        JOIN note_sync_replica_rows w ON w.local_note_id=h.local_note_id
                        JOIN notes n ON n.id=h.local_note_id
                        WHERE h.server_profile_id=? AND h.authenticated_principal_id=? AND h.dataset_id=?
                        AND h.deleted=0 AND n.deleted=0 AND {field}=?""",  # nosec B608
                    (*self.scope, value),
                ).fetchone()
        if domain == "media.item" and self.media_db is not None:
            field = "m.uuid" if portable else "m.id"
            with self.media_db.transaction() as conn:
                row = conn.execute(
                    f"""SELECT m.uuid,m.id FROM Media m
                        JOIN media_original_receipts r ON r.media_uuid=m.uuid
                        JOIN media_original_home b ON b.singleton=1 AND b.scope=?
                        WHERE m.deleted=0 AND m.is_trash=0 AND {field}=?
                        AND NOT EXISTS (SELECT 1 FROM media_original_changes c
                                        WHERE c.media_uuid=m.uuid AND c.state='purged')""",  # nosec B608
                    (self.media_scope, value),
                ).fetchone()
                if row and (portable or str(row[1]) == value):
                    return row
        return None

    def portable(self, domain: str, authority: str, local_id: str) -> str | None:
        """Map a reference from the named native owner to its admitted object."""
        if self.authorities.get(domain) != authority:
            return None
        row = self._lookup(domain, local_id, portable=False)
        return str(row[0]) if row else None

    def local(self, domain: str, object_id: str) -> tuple[str, str] | None:
        """Locate the same living native object before installing a relationship."""
        row = self._lookup(domain, object_id, portable=True)
        return (self.authorities[domain], str(row[1])) if row else None
