"""Resolve Studio provenance through the acknowledged Research source set."""

import sqlite3

from ..Sync_Interop.research_studio_contract import translate
from .research_chat_citations import _links
from .research_source_sync import _workspace


def _memberships(conn, workspace_uid, artifact):
    if not isinstance(artifact, dict) or not artifact.get("source_ids"):
        return {}
    acknowledged = _links(conn, workspace_uid)
    rows = conn.execute(
        "SELECT membership_id,item_id FROM research_workspace_sources WHERE workspace_id=?",
        (_workspace(conn, workspace_uid),),
    )
    return {key: (int(item), *acknowledged[int(item)]) for key, item in rows}


def to_wire(conn: sqlite3.Connection, workspace_uid: str, artifact: dict) -> dict:
    """Replace local membership and Media identifiers in a saved output."""
    return translate(
        artifact, _memberships(conn, workspace_uid, artifact), to_wire=True
    )


def from_wire(conn: sqlite3.Connection, workspace_uid: str, artifact: dict) -> dict:
    """Resolve a portable output, rejecting unresolved references as a unit."""
    return translate(
        artifact, _memberships(conn, workspace_uid, artifact), to_wire=False
    )
