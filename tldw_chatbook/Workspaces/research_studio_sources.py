"""Resolve Studio provenance through the acknowledged Research source set."""

import sqlite3

from ..Sync_Interop.research_studio_contract import translate
from .research_chat_citations import _links
from .research_source_sync import _workspace


def _memberships(conn, workspace_uid):
    acknowledged = _links(conn, workspace_uid)
    rows = conn.execute(
        "SELECT membership_id,item_id FROM research_workspace_sources WHERE workspace_id=?",
        (_workspace(conn, workspace_uid),),
    )
    return {key: (int(item), *acknowledged[int(item)]) for key, item in rows}


def translate_versions(
    conn: sqlite3.Connection,
    workspace_uid: str,
    versions: list[dict],
    *,
    to_wire: bool,
) -> list[dict]:
    """Use one acknowledged source set for the entire card in this transaction."""
    links = (
        _memberships(conn, workspace_uid)
        if any(isinstance(item, dict) and item.get("source_ids") for item in versions)
        else {}
    )
    return [translate(item, links, to_wire=to_wire) for item in versions]


def to_wire(conn: sqlite3.Connection, workspace_uid: str, artifact: dict) -> dict:
    """Replace local membership and Media identifiers in a saved output."""
    return translate_versions(conn, workspace_uid, [artifact], to_wire=True)[0]


def from_wire(conn: sqlite3.Connection, workspace_uid: str, artifact: dict) -> dict:
    """Resolve a portable output, rejecting unresolved references as a unit."""
    return translate_versions(conn, workspace_uid, [artifact], to_wire=False)[0]
