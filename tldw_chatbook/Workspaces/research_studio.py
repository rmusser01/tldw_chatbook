"""Workspace-owned saved Studio snapshots, independent of published Study records."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import json
import sqlite3
from typing import TypedDict, Unpack
from uuid import uuid4

from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Sync_Interop.research_studio_contract import (
    encoded,
    supports_history,
    validate_history,
)
from tldw_chatbook.Sync_Interop.research_studio_deck import current_copy, revise_deck
from tldw_chatbook.Sync_Interop.research_studio_files import describe_file, verify_file

from .models import DEFAULT_WORKSPACE_ID, WorkspaceAuthority
from .registry_service import LocalWorkspaceRegistryService

# WorkspaceDB v15. Keep every row below detached recovery's SQLite length limit.
_PART_BYTES = 512 * 1024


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
    file: dict | None = None


class _Edits(TypedDict, total=False):
    title: str
    content: str
    content_type: str
    source_ids: tuple[str, ...] | list[str]
    preview_text: str | None
    summary: str | None
    metadata: dict
    data: dict
    file_name: str
    file_bytes: bytes


def _saved_states(row: sqlite3.Row) -> tuple[dict, list[dict]]:
    """Split the private stored timeline from the current artifact."""
    current = json.loads(row["artifact_json"])
    history = current.pop("history", [])
    validate_history(current, history)
    return current, history


def _snapshot(row: sqlite3.Row, payload: dict | None = None) -> StudioArtifact:
    if payload is None:
        payload, _ = _saved_states(row)
    payload = dict(payload)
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
    history = artifact.get("history", [])
    validate_history({k: v for k, v in artifact.items() if k != "history"}, history)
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


def _mark_file(conn: sqlite3.Connection, uid: str) -> None:
    """Keep file identity even when a review or removal has no local snapshot."""
    conn.execute(
        "INSERT INTO research_studio_file_ids(uid) VALUES(?) ON CONFLICT DO NOTHING",
        (uid,),
    )


def _file_bytes(conn: sqlite3.Connection, uid: str, artifact: dict) -> bytes:
    """Resolve only this output's exact original, including an immutable pending version."""
    descriptor = artifact.get("file")
    if not descriptor:
        raise ValueError("Studio output has no file")
    parts = conn.execute(
        """SELECT position,body FROM research_studio_file_bytes
           WHERE uid=? AND sha256=? ORDER BY position""",
        (uid, descriptor["sha256"]),
    )
    with BytesIO() as buffer:
        for index, (position, body) in enumerate(parts):
            remaining = descriptor["size_bytes"] - buffer.tell()
            if index != position or len(body) != min(_PART_BYTES, remaining):
                raise ValueError("Studio file is incomplete")
            buffer.write(body)
        data = buffer.getvalue()
    verify_file(artifact["artifact_type"], descriptor, data)
    return data


def _store_file(conn: sqlite3.Connection, uid: str, digest: str, data: bytes) -> None:
    """Install a verified original in bounded parts under its own output identity."""
    _mark_file(conn, uid)
    conn.execute(
        "DELETE FROM research_studio_file_bytes WHERE uid=? AND sha256=?",
        (uid, digest),
    )
    view = memoryview(data)
    conn.executemany(
        "INSERT INTO research_studio_file_bytes(uid,sha256,position,body) VALUES(?,?,?,?)",
        (
            (uid, digest, index, view[start : start + _PART_BYTES])
            for index, start in enumerate(range(0, len(view), _PART_BYTES))
        ),
    )


def _prune_files(conn: sqlite3.Connection, uid: str) -> None:
    """Keep all originals needed by the live timeline or a pending immutable upload."""
    conn.execute(
        """DELETE FROM research_studio_file_bytes WHERE uid=?
           AND sha256 IS NOT (SELECT json_extract(artifact_json,'$.file.sha256')
                              FROM research_studio_artifacts WHERE uid=?)
           AND sha256 IS NOT (SELECT json_extract(pending_json,'$.artifact.file.sha256')
                              FROM studio_sync_state WHERE uid=?)
           AND NOT EXISTS (SELECT 1 FROM research_studio_artifacts AS a, json_each(a.artifact_json,'$.history') AS h
                           WHERE a.uid=research_studio_file_bytes.uid AND json_extract(h.value,'$.file.sha256')=research_studio_file_bytes.sha256)
           AND NOT EXISTS (SELECT 1 FROM studio_sync_state AS s, json_each(s.pending_json,'$.history') AS h
                           WHERE s.uid=research_studio_file_bytes.uid AND json_extract(h.value,'$.file.sha256')=research_studio_file_bytes.sha256)""",
        (uid, uid, uid),
    )


def _write(
    conn: sqlite3.Connection,
    workspace_id: str,
    uid: str,
    artifact: dict | None,
    now: str,
    previous: sqlite3.Row | None,
    *,
    file_bytes: bytes | dict[str, bytes] | None = None,
) -> sqlite3.Row:
    """Write a new version or retain a content-free tombstone under both identities."""
    payload = None if artifact is None else _payload(conn, workspace_id, artifact)
    if previous is None:
        row = conn.execute(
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
    else:
        row = conn.execute(
            """UPDATE research_studio_artifacts
               SET artifact_json=?,version=version+1,updated_at=?
               WHERE workspace_id=? AND uid=? AND id=? AND version=? RETURNING *""",
            (payload, now, workspace_id, uid, previous["id"], previous["version"]),
        ).fetchone()
        if row is None:
            raise ValueError("Studio artifact changed")
    if artifact and "file" in artifact:
        if file_bytes is None:
            # Metadata-only edits still require an intact original.
            _file_bytes(conn, uid, artifact)
        elif isinstance(file_bytes, dict):
            for digest, data in file_bytes.items():
                _store_file(conn, uid, digest, data)
        else:
            _store_file(conn, uid, artifact["file"]["sha256"], file_bytes)
    if previous and (artifact is None or file_bytes is not None):
        _prune_files(conn, uid)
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


def _pinned(
    conn: sqlite3.Connection, workspace_id: str, artifact_id: str, expected_version: int
) -> sqlite3.Row:
    row = _live(conn, workspace_id, artifact_id)
    if (
        type(expected_version) is not int
        or not row
        or row["version"] != expected_version
    ):
        raise ValueError("Studio artifact changed or was removed")
    return row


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
        content: str = "",
        content_type: str = "text/markdown",
        source_ids: tuple[str, ...] | list[str] = (),
        preview_text: str | None = None,
        summary: str | None = None,
        metadata: dict | None = None,
        data: dict | None = None,
        file_name: str | None = None,
        file_bytes: bytes | None = None,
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
        if file_name is not None or file_bytes is not None:
            if file_name is None or file_bytes is None:
                raise ValueError("Provide a Studio file name and bytes together")
            artifact["file"] = describe_file(artifact_type, file_name, file_bytes)
        with self._workspace(workspace_id, write=True) as conn:
            row = _write(
                conn,
                workspace_id,
                str(uuid4()),
                artifact,
                self.registry._now_factory(),
                None,
                file_bytes=file_bytes,
            )
            return _snapshot(row)

    def get(self, workspace_id: str, artifact_id: str) -> StudioArtifact | None:
        """Return an output only within its owning workspace."""
        with self._workspace(workspace_id) as conn:
            row = _live(conn, workspace_id, artifact_id)
            return _snapshot(row) if row else None

    def versions(
        self, workspace_id: str, artifact_id: str, *, expected_version: int
    ) -> list[StudioArtifact]:
        """Read passive snapshots oldest first. The card revision pins every preview."""
        with self._workspace(workspace_id) as conn:
            row = _pinned(conn, workspace_id, artifact_id, expected_version)
            current, history = _saved_states(row)
            if not supports_history(current):
                raise ValueError("Use the presentation project history")
            return [_snapshot(row, item) for item in [*history, current]]

    def restore_version(
        self, workspace_id: str, artifact_id: str, number: int, *, expected_version: int
    ) -> StudioArtifact:
        """Restore a prior saved state on the current card, preserving later versions."""
        with self._workspace(workspace_id, write=True) as conn:
            row = _pinned(conn, workspace_id, artifact_id, expected_version)
            current, history = _saved_states(row)
            if type(number) is not int or not 1 <= number <= len(history):
                raise ValueError("Select an earlier saved version")
            chosen = history[number - 1]
            if chosen == current:
                return _snapshot(row, current)
            if "file" in chosen:
                _file_bytes(conn, row["uid"], current)
            return _snapshot(
                _write(
                    conn,
                    workspace_id,
                    row["uid"],
                    {**chosen, "history": [*history, current]},
                    self.registry._now_factory(),
                    row,
                )
            )

    def read_file(
        self,
        workspace_id: str,
        artifact_id: str,
        *,
        expected_version: int,
        current_only: bool = False,
    ) -> bytes:
        """Read a verified original from the selected live workspace revision."""
        with self._workspace(workspace_id) as conn:
            row = _pinned(conn, workspace_id, artifact_id, expected_version)
            artifact, _ = _saved_states(row)
            data = _file_bytes(conn, row["uid"], artifact)
            if (
                current_only
                and artifact["artifact_type"] == "slides"
                and artifact["file"]["mime_type"] == "application/json"
            ):
                return current_copy(data)
            return data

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
        changes: _Edits | None,
    ) -> sqlite3.Row:
        with self._workspace(workspace_id, write=True) as conn:
            row = _pinned(conn, workspace_id, artifact_id, expected_version)
            artifact = None
            file_bytes = None
            if changes is not None:
                prior, history = _saved_states(row)
                artifact = dict(prior)
                if "file_name" in changes or "file_bytes" in changes:
                    name = changes.pop("file_name", None)
                    file_bytes = changes.pop("file_bytes", None)
                    descriptor = describe_file(
                        artifact["artifact_type"], name, file_bytes
                    )
                    if (
                        artifact["artifact_type"] == "slides"
                        and artifact["file"]["mime_type"] == "application/json"
                    ):
                        if descriptor["mime_type"] != "application/json":
                            raise ValueError(
                                "Save a PDF or PPTX on a separate card to keep this project's history"
                            )
                        previous = _file_bytes(conn, row["uid"], artifact)
                        revised = revise_deck(previous, file_bytes)
                        if revised is not file_bytes:
                            file_bytes = revised
                            descriptor = describe_file("slides", name, file_bytes)
                    elif (
                        artifact["artifact_type"] == "slides"
                        and descriptor["mime_type"] == "application/json"
                    ):
                        raise ValueError("Start an editable project on a separate card")
                    if descriptor["sha256"] != prior["file"][
                        "sha256"
                    ] and supports_history(prior):
                        _file_bytes(conn, row["uid"], prior)
                    if artifact["content_type"] == artifact["file"]["mime_type"]:
                        artifact["content_type"] = descriptor["mime_type"]
                    artifact["file"] = descriptor
                artifact.update(changes)
                if isinstance(artifact["source_ids"], tuple):
                    artifact["source_ids"] = list(artifact["source_ids"])
                if supports_history(prior) and artifact != prior:
                    history.append(prior)
                if history:
                    artifact["history"] = history
            return _write(
                conn,
                workspace_id,
                row["uid"],
                artifact,
                self.registry._now_factory(),
                row,
                file_bytes=file_bytes,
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
