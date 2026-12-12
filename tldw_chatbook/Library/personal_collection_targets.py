"""Scoped, read-only lookups for references copied from the legacy Library."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path

from tldw_chatbook.DB.personal_collection_identity import (
    installation_selection,
    personal_library_namespace,
)

from .personal_collections import PersonalCollectionChanged
from .reading_content_targets import NativeReadingTargets


class PersonalCollectionTargets:
    """Resolve only living, previously admitted IDs from the selected personal home."""

    def __init__(self, authority, capture_scope, notes_db, media_db):
        self.authority = authority
        self.capture_scope = capture_scope
        self.notes_db = notes_db
        self.media_db = media_db

    @contextmanager
    def retain(self):
        from tldw_chatbook.Backup_Recovery.activation import execution_scope
        from tldw_chatbook.DB.base_db import operation_owned_connection

        scope = self.capture_scope()
        with ExitStack() as stack:
            native, chat = None, None
            if scope is not None:
                native = NativeReadingTargets(
                    self.notes_db,
                    self.media_db,
                    server=scope["server"],
                    principal=scope["principal"],
                    dataset=scope["dataset"],
                    note_authority=self.authority,
                    media_authority=self.authority,
                )
                stack.enter_context(native.retain(("notes.note", "media.item")))
                for db in (self.notes_db, self.media_db):
                    if db is not None and not db.is_memory_db:
                        stack.enter_context(
                            operation_owned_connection(db, read_only=True)
                        )
                if (
                    self.notes_db is not None
                    and not self.notes_db.is_memory_db
                    and stack.enter_context(
                        execution_scope(
                            ("db.chachanotes.primary",), Path(self.notes_db.db_path)
                        )
                    )
                ):
                    chat = self.notes_db
            yield _Snapshot(self.authority, self.capture_scope, scope, native, chat)


class _Snapshot:
    def __init__(self, authority, capture_scope, scope, native, chat):
        self.authority, self.capture_scope, self.scope = authority, capture_scope, scope
        self.native, self.chat = native, chat
        self._selected = None

    def check(self):
        if self.capture_scope() != self.scope:
            raise PersonalCollectionChanged(
                "The personal home changed. Review the import again."
            )

    def resolve(self, conn, kind, local_id):
        from tldw_chatbook.Sync_Interop.personal_collection_contract import (
            MEMBER_DOMAINS,
            validate_target,
        )

        domain = MEMBER_DOMAINS.get(kind.casefold())
        if domain is None or not self.scope:
            return None
        if self._selected is None:
            namespace = personal_library_namespace(conn)
            device = installation_selection(
                namespace, self.authority, self.scope["selection_key"]
            )
            self._selected = bool(
                conn.execute(
                    "SELECT 1 FROM personal_collection_bindings b JOIN personal_collection_selections s USING(authority_key) "
                    "WHERE b.authority_key=? AND b.binding=? AND s.selection_key=?",
                    (namespace, self.scope["binding"], device),
                ).fetchone()
            )
        if not self._selected:
            return None
        if domain in ("notes.note", "media.item"):
            portable = self.native.portable(domain, self.authority, local_id)
        elif domain == "reading.bookmark":
            portable = self._bookmark(conn, local_id)
        else:
            portable = self._conversation(local_id)
        if not portable:
            return None
        try:
            return validate_target({"domain": domain, "object": portable})
        except ValueError:
            return None

    def _bookmark(self, conn, local_id):
        row = conn.execute(
            """SELECT r.portable_id FROM reading_bookmark_records r
               JOIN reading_bookmark_bindings b USING(authority_key)
               JOIN reading_bookmark_rows w USING(authority_key,local_id)
               JOIN collection_capture_items c ON c.authority_key=r.authority_key AND c.capture_id=r.local_id
               JOIN reading_bookmark_receipts a ON a.authority_key=r.authority_key AND a.portable_id=r.portable_id
                   AND a.head=r.head AND a.payload_hash=r.acknowledged_hash
               WHERE r.authority_key=? AND r.local_id=? AND b.binding=? AND c.purge_state IS NULL
               AND NOT EXISTS (SELECT 1 FROM reading_bookmark_receipts t WHERE t.authority_key=r.authority_key
                   AND t.portable_id=r.portable_id AND t.payload_hash IS NULL)""",
            (self.authority, local_id, self.scope["bookmark_binding"]),
        ).fetchone()
        return row[0] if row else None

    def _conversation(self, local_id):
        if self.chat is None:
            return None
        from tldw_chatbook.DB.chachanotes_chat_capture import physical_identity

        with self.chat.transaction() as conn:
            row = conn.execute(
                """SELECT c.id FROM conversations c JOIN chat_sync_heads h
                   ON h.domain='chat.conversation' AND h.object_id=c.id
                   JOIN chat_sync_receipts r ON r.domain=h.domain AND r.object_id=h.object_id
                       AND r.object_revision=h.object_revision AND r.server_cursor=h.server_cursor
                   JOIN chat_sync_binding b ON b.singleton=1
                   WHERE b.server_profile_id=? AND b.authenticated_principal_id=? AND b.dataset_id=?
                       AND b.source_dev=? AND b.source_ino=? AND c.deleted=0 AND h.deleted=0 AND c.id=?
                       AND NOT EXISTS (SELECT 1 FROM chat_sync_review_holds v WHERE v.conversation_id=c.id
                           OR (v.domain=h.domain AND v.object_id=c.id))
                       AND NOT EXISTS (SELECT 1 FROM chat_sync_intents i WHERE i.domain=h.domain
                           AND i.object_id=c.id AND i.operation='tombstone')""",
                (
                    self.scope["server"],
                    self.scope["principal"],
                    self.scope["dataset"],
                    *physical_identity(self.chat.db_path_str),
                    local_id,
                ),
            ).fetchone()
        return row[0] if row else None
