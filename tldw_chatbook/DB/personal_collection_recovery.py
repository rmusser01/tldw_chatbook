"""Read-only integrity checks for installed Collections v8 backup candidates."""

from __future__ import annotations

import json

from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    MAX_BYTES,
    fingerprint,
    validate_record,
)
from tldw_chatbook.DB.personal_collection_identity import personal_library_namespace
from tldw_chatbook.Sync_Interop.reading_contract import portable_id, read_item


def personal_collection_issues(conn, expired) -> tuple[str, ...]:
    """Check all native documents, durable sends and decisions before publishing a library."""
    invalid = ("invalid_sqlite_integrity",)
    if (
        conn.execute(
            """SELECT 1 FROM personal_collection_sync s JOIN personal_collection_items i USING(authority_key,collection_id)
           LEFT JOIN personal_collection_receipts r USING(authority_key,collection_id,head)
           WHERE s.head IS NOT NULL AND r.head IS NULL
              OR s.acknowledged_revision > i.revision OR s.pending_revision > i.revision
              OR (s.pending_revision=i.revision AND s.pending_json!=i.record_json) LIMIT 1"""
        ).fetchone()
        or conn.execute(
            """SELECT 1 FROM personal_collection_reviews v JOIN personal_collection_items i USING(authority_key,collection_id)
           WHERE v.local_revision>i.revision
              OR v.reason='missing_from_home' AND (v.head IS NOT NULL OR v.record_json IS NOT NULL)
              OR v.reason!='missing_from_home' AND (v.head IS NULL OR v.record_json IS NULL) LIMIT 1"""
        ).fetchone()
    ):
        return invalid
    documents = conn.execute(
        """SELECT collection_id, CASE WHEN typeof(payload)='text' AND length(CAST(payload AS BLOB))<=?
                    THEN payload END, digest FROM (
               SELECT i.collection_id, i.record_json AS payload,
                      CASE WHEN s.acknowledged_revision=i.revision THEN r.payload_hash END AS digest
               FROM personal_collection_items i LEFT JOIN personal_collection_sync s USING(authority_key,collection_id)
               LEFT JOIN personal_collection_receipts r USING(authority_key,collection_id,head)
               UNION ALL SELECT collection_id,pending_json,NULL FROM personal_collection_sync WHERE pending_id IS NOT NULL
               UNION ALL SELECT collection_id,record_json,NULL FROM personal_collection_reviews
                   WHERE reason!='missing_from_home')""",
        (MAX_BYTES,),
    )
    try:
        personal_library_namespace(conn)
        metadata = conn.execute(
            """SELECT collection_id,pending_id,head,NULL,0 FROM personal_collection_sync
               UNION ALL SELECT collection_id,mutation_id,head,expected_head,1 FROM personal_collection_receipts
               UNION ALL SELECT collection_id,NULL,head,NULL,1 FROM personal_collection_reviews
                   WHERE reason!='missing_from_home'"""
        )
        for uid, mutation, head, expected, required in metadata:
            if expired():
                return ("sqlite_resource_limit",)
            if mutation is not None:
                portable_id(mutation)
            if required or head is not None:
                read_item({"id": uid, "head": head, "record": None})
            if expected is not None:
                if mutation is None:
                    return invalid
                read_item({"id": uid, "head": expected, "record": None})
        for uid, payload, digest in documents:
            if expired():
                return ("sqlite_resource_limit",)
            if payload is None:
                return invalid
            portable_id(uid)
            record = validate_record(json.loads(payload))
            if digest is not None and fingerprint(record) != digest:
                return invalid
    except (TypeError, ValueError, RecursionError, UnicodeError):
        return invalid
    return ()
