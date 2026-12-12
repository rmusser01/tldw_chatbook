"""Workspace-owned saved Studio snapshots, independent of published Study records."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import sqlite3
from typing import TypedDict, Unpack
from uuid import uuid4

from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Sync_Interop.research_studio_contract import (
    encoded,
    validate_artifact,
)

from .models import DEFAULT_WORKSPACE_ID, WorkspaceAuthority
from .registry_service import LocalWorkspaceRegistryService


@dataclass(frozen=True, slots=True)
class StudioArtifact:
    """A complete saved output with native source membership IDs and editor version."""

    id: str
    workspace_id: str
    version: int
    created_at: str
    updated_at: str
    artifact_type: str
    title: str
    content: str
    content_type: str
    source_ids: tuple[str, ...]
    preview_text: str | None
    summary: str | None
    metadata: dict
    data: dict


class _Edits(TypedDict, total=False):
    title: str
    content: str
    content_type: str
    source_ids: tuple[str, ...] | list[str]
    preview_text: str | None
    summary: str | None
    metadata: dict
    data: dict


def _snapshot(row: sqlite3.Row) -> StudioArtifact:
    payload = validate_artifact(json.loads(row["artifact_json"]))
    payload["source_ids"] = tuple(payload["source_ids"])
    return StudioArtifact(
        id=row["id"],
        workspace_id=row["workspace_id"],
        version=row["version"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        **payload,
    )


def _payload(conn: sqlite3.Connection, workspace_id: str, artifact: dict) -> str:
    """Check local references in the same transaction that saves the snapshot."""
    if isinstance(artifact["source_ids"], tuple):
        artifact["source_ids"] = list(artifact["source_ids"])
    validate_artifact(artifact)
    refs = artifact["source_ids"]
    if refs:
        links = dict(
            conn.execute(
                """SELECT membership_id,item_id FROM research_workspace_sources
               WHERE workspace_id=? AND membership_id IN (SELECT value FROM json_each(?))""",
                (workspace_id, json.dumps(refs)),
            )
        )
        data = artifact["data"]
        items = {str(i) for i in data.get("sourceMediaIds", [])}
        items.update(
            str(q["sourceMediaId"])
            for q in data.get("questions", [])
            if q.get("sourceMediaId") is not None
        )
        if links.keys() != set(refs) or not items <= set(links.values()):
            raise ValueError("A Studio source is unavailable in this workspace")
        coverage = artifact["metadata"].get("sourceCoverage", {})
        for group in ("usableSources", "skippedSources", "truncatedSources"):
            for entry in coverage.get(group, []):
                if (
                    "mediaId" in entry
                    and str(entry["mediaId"]) != links[entry["sourceId"]]
                ):
                    raise ValueError("Studio source coverage changed")
    return encoded(artifact).decode()


def _write(
    conn: sqlite3.Connection,
    workspace_id: str,
    uid: str,
    artifact: dict | None,
    now: str,
    previous: sqlite3.Row | None,
) -> sqlite3.Row:
    """Write a new version or retain a content-free tombstone under both identities."""
    payload = None if artifact is None else _payload(conn, workspace_id, artifact)
    if previous is None:
        return conn.execute(
            """INSERT INTO research_studio_artifacts
               (id,uid,workspace_id,artifact_type,artifact_json,version,created_at,updated_at)
               VALUES(?,?,?,?,?,1,?,?) RETURNING *""",
            (
                str(uuid4()),
                uid,
                workspace_id,
                artifact["artifact_type"] if artifact else None,
                payload,
                now,
                now,
            ),
        ).fetchone()
    row = conn.execute(
        """UPDATE research_studio_artifacts
           SET artifact_json=?,version=version+1,updated_at=?
           WHERE workspace_id=? AND uid=? AND id=? AND version=? RETURNING *""",
        (payload, now, workspace_id, uid, previous["id"], previous["version"]),
    ).fetchone()
    if row is None:
        raise ValueError("Studio artifact changed")
    return row


def _live(
    conn: sqlite3.Connection, workspace_id: str, artifact_id: str
) -> sqlite3.Row | None:
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError("Invalid Studio identity")
    return conn.execute(
        """SELECT * FROM research_studio_artifacts
           WHERE workspace_id=? AND id=? AND artifact_json IS NOT NULL""",
        (workspace_id, artifact_id),
    ).fetchone()


class ResearchStudioStore:
    """Save and reopen native Studio artifacts without requiring any enrollment."""

    def __init__(self, registry: LocalWorkspaceRegistryService) -> None:
        self.registry = registry

    @contextmanager
    def _workspace(self, workspace_id: str, *, write: bool = False):
        db = self.registry.db
        with operation_owned_connection(db), db.transaction(immediate=write) as conn:
            if (
                not isinstance(workspace_id, str)
                or workspace_id == DEFAULT_WORKSPACE_ID
            ):
                raise ValueError("Select a named workspace")
            row = conn.execute(
                "SELECT archived FROM workspace_records WHERE workspace_id=? AND authority=?",
                (workspace_id, WorkspaceAuthority.LOCAL_ONLY.value),
            ).fetchone()
            if not row or (write and row["archived"]):
                raise ValueError("Local workspace unavailable")
            yield conn

    def create(
        self,
        workspace_id: str,
        *,
        artifact_type: str,
        title: str,
        content: str,
        content_type: str = "text/markdown",
        source_ids: tuple[str, ...] | list[str] = (),
        preview_text: str | None = None,
        summary: str | None = None,
        metadata: dict | None = None,
        data: dict | None = None,
    ) -> StudioArtifact:
        """Save a completed snapshot under fresh native and portable identities."""
        artifact = dict(
            artifact_type=artifact_type,
            title=title,
            content=content,
            content_type=content_type,
            source_ids=source_ids,
            preview_text=preview_text,
            summary=summary,
            metadata={} if metadata is None else metadata,
            data={} if data is None else data,
        )
        with self._workspace(workspace_id, write=True) as conn:
            row = _write(
                conn,
                workspace_id,
                str(uuid4()),
                artifact,
                self.registry._now_factory(),
                None,
            )
            return _snapshot(row)

    def get(self, workspace_id: str, artifact_id: str) -> StudioArtifact | None:
        """Return an output only within its owning workspace."""
        with self._workspace(workspace_id) as conn:
            row = _live(conn, workspace_id, artifact_id)
            return _snapshot(row) if row else None

    def list(
        self,
        workspace_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[tuple[StudioArtifact, ...], int]:
        """Read a bounded page and its total from the same snapshot."""
        if (
            type(limit) is not int
            or not 1 <= limit <= 100
            or type(offset) is not int
            or not 0 <= offset < 2**63
        ):
            raise ValueError("Invalid Studio page")
        with self._workspace(workspace_id) as conn:
            count = conn.execute(
                """SELECT count(*) FROM research_studio_artifacts
                   WHERE workspace_id=? AND artifact_json IS NOT NULL""",
                (workspace_id,),
            ).fetchone()[0]
            rows = conn.execute(
                """SELECT * FROM research_studio_artifacts
                   WHERE workspace_id=? AND artifact_json IS NOT NULL
                   ORDER BY updated_at DESC, id LIMIT ? OFFSET ?""",
                (workspace_id, limit, offset),
            )
            return tuple(_snapshot(row) for row in rows), count

    def _edit(
        self,
        workspace_id: str,
        artifact_id: str,
        expected_version: int,
        changes: dict | None,
    ) -> sqlite3.Row:
        with self._workspace(workspace_id, write=True) as conn:
            row = _live(conn, workspace_id, artifact_id)
            if (
                type(expected_version) is not int
                or not row
                or row["version"] != expected_version
            ):
                raise ValueError("Studio artifact changed or was removed")
            artifact = None
            if changes is not None:
                artifact = json.loads(row["artifact_json"])
                artifact.update(changes)
            return _write(
                conn,
                workspace_id,
                row["uid"],
                artifact,
                self.registry._now_factory(),
                row,
            )

    def update(
        self,
        workspace_id: str,
        artifact_id: str,
        *,
        expected_version: int,
        **changes: Unpack[_Edits],
    ) -> StudioArtifact:
        """Edit only supplied snapshot fields while preserving type and identity."""
        if not changes or changes.keys() - _Edits.__annotations__.keys():
            raise ValueError("Invalid Studio edit")
        return _snapshot(
            self._edit(workspace_id, artifact_id, expected_version, changes)
        )

    def delete(
        self, workspace_id: str, artifact_id: str, *, expected_version: int
    ) -> None:
        """Remove this saved output while retaining the identity for sync."""
        self._edit(workspace_id, artifact_id, expected_version, None)
