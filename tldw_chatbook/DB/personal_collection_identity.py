"""The local personal collection library travels with its Collections database."""

from __future__ import annotations

import sqlite3

from tldw_chatbook.Sync_Interop.personal_collection_contract import fingerprint

_FILE_NAMESPACE = "personal_collections_v1"


def personal_library_namespace(conn: sqlite3.Connection) -> str:
    """Keep the sole existing namespace, including one created by a path-keyed v8 owner."""
    # All other personal tables reference one of these roots. The two endpoints
    # of each primary-key index detect ambiguity without scanning collection JSON.
    row = conn.execute(
        """SELECT (SELECT min(authority_key) FROM personal_collection_items),
                  (SELECT max(authority_key) FROM personal_collection_items),
                  (SELECT min(authority_key) FROM personal_collection_bindings),
                  (SELECT max(authority_key) FROM personal_collection_bindings),
                  (SELECT min(authority_key) FROM personal_collection_import_receipts),
                  (SELECT max(authority_key) FROM personal_collection_import_receipts)"""
    ).fetchone()
    keys = {key for key in row if key is not None}
    if len(keys) > 1:
        raise ValueError(
            "This Collections file contains multiple personal library identities."
        )
    key = next(iter(keys), _FILE_NAMESPACE)
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Invalid personal library identity.")
    return key


def installation_selection(
    namespace: str, capture_authority: str, selection: str
) -> str:
    """Keep consent local to the installation and capture root that issued it."""
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError("Missing personal collections installation selection.")
    if namespace == capture_authority and namespace != _FILE_NAMESPACE:
        # A sole older namespace already scoped its selections to the original
        # profile path. Retain them there while a relocated copy asks again.
        return selection
    return fingerprint(
        ["personal-collections-installation-v1", capture_authority, selection]
    )
