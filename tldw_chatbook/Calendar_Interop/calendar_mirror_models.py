"""Pure immutable models, canonical SHA-256 digests, and journal serialization for Calendar Sync v2 mirroring."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Literal

MIRROR_UUID_METADATA_KEY = "tldw_mirror_uuid"

CalendarMirrorSourceAuthority = Literal["local", "server"]
CalendarMirrorEntityType = Literal["calendar", "item"]
CalendarMirrorSide = Literal["local", "remote"]
CalendarMirrorJournalStatus = Literal["running", "completed", "failed"]
CalendarMirrorStepStatus = Literal["pending", "in_progress", "done", "failed", "skipped"]

CalendarMirrorOpKind = Literal[
    "push_calendar_create",
    "pull_calendar_create",
    "push_item_create",
    "pull_item_create",
    "push_item_update",
    "pull_item_update",
    "push_item_delete",
    "pull_item_delete",
    "advance_baseline",
    "resolve_duplicate_fork",
]

CalendarMirrorConflictKind = Literal[
    "both_modified",
    "local_deleted_remote_modified",
    "remote_deleted_local_modified",
]

CalendarMirrorResolution = Literal[
    "keep-local",
    "accept-remote",
    "duplicate-fork",
    "defer-later",
]

_VALID_SOURCE_AUTHORITIES = frozenset({"local", "server"})


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _stringify_enum_or_str(value: Any, *, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _normalize_timestamp(value: Any) -> str:
    """Normalize ISO dates and timestamps into a canonical UTC string when tz-aware."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()

    text = str(value).strip()
    if not text:
        return ""
    if "T" in text or "t" in text or " " in text:
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return text
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        return parsed.isoformat()
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return text


def _sha256_canonical_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class CalendarMirrorScope:
    """Scoped identity key for Calendar Sync v2 mirror state."""

    server_profile_id: str
    authenticated_principal_id: str | None = None
    workspace_scope: str | None = None
    source_authority: CalendarMirrorSourceAuthority = "server"

    def __post_init__(self) -> None:
        if not isinstance(self.server_profile_id, str) or not self.server_profile_id.strip():
            raise ValueError("server_profile_id must be a non-empty string")
        if self.source_authority not in _VALID_SOURCE_AUTHORITIES:
            raise ValueError("source_authority must be one of: local, server")
        if self.authenticated_principal_id is not None:
            stripped_principal = str(self.authenticated_principal_id).strip()
            object.__setattr__(
                self,
                "authenticated_principal_id",
                stripped_principal or None,
            )
        if self.workspace_scope is not None:
            stripped_workspace = str(self.workspace_scope).strip()
            object.__setattr__(
                self,
                "workspace_scope",
                stripped_workspace or None,
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scope into a JSON-compatible mapping."""
        return {
            "server_profile_id": self.server_profile_id,
            "authenticated_principal_id": self.authenticated_principal_id,
            "workspace_scope": self.workspace_scope,
            "source_authority": self.source_authority,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalendarMirrorScope:
        """Deserialize a scope from its JSON mapping representation."""
        raw_authority = str(data.get("source_authority") or "server")
        if raw_authority not in _VALID_SOURCE_AUTHORITIES:
            raise ValueError("source_authority must be one of: local, server")
        authority: CalendarMirrorSourceAuthority = (
            "local" if raw_authority == "local" else "server"
        )
        return cls(
            server_profile_id=str(data["server_profile_id"]),
            authenticated_principal_id=_opt_str(data.get("authenticated_principal_id")),
            workspace_scope=_opt_str(data.get("workspace_scope")),
            source_authority=authority,
        )


@dataclass(frozen=True, slots=True)
class CalendarMirrorOperation:
    """Single planned non-conflicting mirror action."""

    op_id: str
    op_kind: CalendarMirrorOpKind
    entity_type: CalendarMirrorEntityType
    local_id: int | None
    remote_id: int | None
    local_calendar_id: int | None
    remote_calendar_id: int | None
    title: str
    summary: str
    correlation_uuid: str | None = None
    conflict_key: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CalendarMirrorConflict:
    """Surfaced three-way conflict awaiting explicit user resolution."""

    conflict_key: str
    kind: CalendarMirrorConflictKind
    entity_type: Literal["item"]
    local_id: int | None
    remote_id: int | None
    item_label: str
    cause: str
    local_summary: str
    remote_summary: str
    local_digest: str | None = None
    remote_digest: str | None = None
    baseline_digest: str | None = None
    local_payload: dict[str, Any] | None = None
    remote_payload: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CalendarMirrorSkipped:
    """Entity intentionally excluded from bidirectional mirroring."""

    entity_type: CalendarMirrorEntityType
    side: CalendarMirrorSide
    entity_id: str
    title: str
    reason: str


@dataclass(frozen=True, slots=True)
class CalendarMirrorPlan:
    """Immutable dry-run mirror preview plan."""

    plan_id: str
    scope: CalendarMirrorScope
    window_start: str
    window_end: str
    remote_partial: bool
    operations: tuple[CalendarMirrorOperation, ...] = ()
    conflicts: tuple[CalendarMirrorConflict, ...] = ()
    skipped: tuple[CalendarMirrorSkipped, ...] = ()
    warnings: tuple[str, ...] = ()
    has_pending_journal: bool = False


@dataclass(frozen=True, slots=True)
class CalendarMirrorJournalStep:
    """Durable execution step recorded in a crash-resumable mirror journal."""

    step_id: str
    op_kind: CalendarMirrorOpKind
    entity_type: CalendarMirrorEntityType
    status: CalendarMirrorStepStatus = "pending"
    local_id: int | None = None
    remote_id: int | None = None
    local_calendar_id: int | None = None
    remote_calendar_id: int | None = None
    title: str = ""
    summary: str = ""
    correlation_uuid: str | None = None
    conflict_key: str | None = None
    resolution: CalendarMirrorResolution | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize step into a JSON-compatible dictionary."""
        return {
            "step_id": self.step_id,
            "op_kind": self.op_kind,
            "entity_type": self.entity_type,
            "status": self.status,
            "local_id": self.local_id,
            "remote_id": self.remote_id,
            "local_calendar_id": self.local_calendar_id,
            "remote_calendar_id": self.remote_calendar_id,
            "title": self.title,
            "summary": self.summary,
            "correlation_uuid": self.correlation_uuid,
            "conflict_key": self.conflict_key,
            "resolution": self.resolution,
            "payload": copy.deepcopy(self.payload),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalendarMirrorJournalStep:
        """Deserialize a journal step from a dictionary."""
        raw_payload = data.get("payload")
        payload = copy.deepcopy(dict(raw_payload)) if isinstance(raw_payload, Mapping) else {}
        return cls(
            step_id=str(data["step_id"]),
            op_kind=data["op_kind"],
            entity_type=data["entity_type"],
            status=data.get("status", "pending"),
            local_id=_opt_int(data.get("local_id")),
            remote_id=_opt_int(data.get("remote_id")),
            local_calendar_id=_opt_int(data.get("local_calendar_id")),
            remote_calendar_id=_opt_int(data.get("remote_calendar_id")),
            title=str(data.get("title") or ""),
            summary=str(data.get("summary") or ""),
            correlation_uuid=_opt_str(data.get("correlation_uuid")),
            conflict_key=_opt_str(data.get("conflict_key")),
            resolution=data.get("resolution"),
            payload=payload,
            error=_opt_str(data.get("error")),
        )


@dataclass(frozen=True, slots=True)
class CalendarMirrorJournal:
    """Durable mirror run journal supporting crash-safe resume."""

    run_id: str
    scope: CalendarMirrorScope
    window_start: str
    window_end: str
    status: CalendarMirrorJournalStatus
    started_at: str
    updated_at: str
    steps: tuple[CalendarMirrorJournalStep, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize journal and all steps into a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "scope": self.scope.to_dict(),
            "window_start": self.window_start,
            "window_end": self.window_end,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalendarMirrorJournal:
        """Deserialize a mirror journal from a dictionary."""
        raw_steps = data.get("steps") or ()
        steps = tuple(
            CalendarMirrorJournalStep.from_dict(step)
            for step in raw_steps
            if isinstance(step, Mapping)
        )
        return cls(
            run_id=str(data["run_id"]),
            scope=CalendarMirrorScope.from_dict(data["scope"]),
            window_start=str(data["window_start"]),
            window_end=str(data["window_end"]),
            status=data["status"],
            started_at=str(data["started_at"]),
            updated_at=str(data["updated_at"]),
            steps=steps,
        )


@dataclass(frozen=True, slots=True)
class CalendarMirrorApplyResult:
    """Outcome summary returned after applying or resuming a mirror run."""

    run_id: str
    applied_count: int
    skipped_count: int
    resolved_conflicts: int
    deferred_conflicts: int
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    resumed: bool = False


def canonical_item_digest(fields: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over server-visible item fields.

    Normalizes timezone-aware ISO timestamps to UTC ``Z`` and ignores volatile
    or correlation-only fields such as ``id``, ``updated_at``, and
    ``metadata["tldw_mirror_uuid"]``.
    """
    normalized = (
        _stringify_enum_or_str(fields.get("kind"), default="event").strip().lower(),
        str(fields.get("title") or "").strip(),
        str(fields.get("description") or ""),
        str(fields.get("location") or ""),
        _normalize_timestamp(fields.get("start_at")),
        _normalize_timestamp(fields.get("end_at")),
        _normalize_timestamp(fields.get("due_at")),
        bool(fields.get("all_day", False)),
        _stringify_enum_or_str(fields.get("status"), default="confirmed").strip().lower(),
    )
    return _sha256_canonical_json(normalized)


def _canonical_link_tuple(link: Any) -> tuple[str, str, str, str]:
    if isinstance(link, Mapping):
        return (
            str(link.get("target_type") or "").strip(),
            str(link.get("target_id") or "").strip(),
            str(link.get("label") or ""),
            str(link.get("url") or ""),
        )
    if isinstance(link, tuple) and len(link) == 4:
        return (
            str(link[0] or "").strip(),
            str(link[1] or "").strip(),
            str(link[2] or ""),
            str(link[3] or ""),
        )
    return (
        str(link.target_type or "").strip(),
        str(link.target_id or "").strip(),
        str(link.label or ""),
        str(link.url or ""),
    )


def _canonical_annotation_tuple(annotation: Any) -> tuple[str, tuple[str, ...]] | None:
    if isinstance(annotation, Mapping):
        raw_body = annotation.get("body")
        raw_tags = annotation.get("tags") or ()
    elif isinstance(annotation, tuple) and len(annotation) == 2:
        raw_body, raw_tags = annotation
    else:
        raw_body = annotation.body
        raw_tags = annotation.tags or ()

    body = str(raw_body or "").strip()
    if not body:
        return None
    tags = tuple(
        sorted(
            {
                str(tag).strip()
                for tag in raw_tags
                if tag is not None and str(tag).strip()
            }
        )
    )
    return (body, tags)


def canonical_overlay_digest(
    *,
    local_tags: Iterable[str] | None,
    links: Iterable[Any] | None,
    annotations: Iterable[Any] | None,
) -> str:
    """Compute a deterministic SHA-256 digest over item overlays.

    Order-independent across ``local_tags``, ``links``, and ``annotations``, and
    ignores empty-body actor-local tag-overlay annotation rows.
    """
    normalized_tags = sorted(
        {
            str(tag).strip()
            for tag in (local_tags or ())
            if tag is not None and str(tag).strip()
        }
    )
    normalized_links = sorted(_canonical_link_tuple(link) for link in (links or ()))
    normalized_annotations: list[tuple[str, tuple[str, ...]]] = []
    for annotation in annotations or ():
        parsed = _canonical_annotation_tuple(annotation)
        if parsed is not None:
            normalized_annotations.append(parsed)
    normalized_annotations.sort()

    return _sha256_canonical_json(
        {
            "local_tags": normalized_tags,
            "links": normalized_links,
            "annotations": normalized_annotations,
        }
    )


def canonical_calendar_digest(fields: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over mirrored calendar metadata."""
    normalized = (
        str(fields.get("name") or "").strip(),
        str(fields.get("description") or ""),
        str(fields.get("color") or ""),
        str(fields.get("timezone") or "UTC").strip(),
        str(fields.get("visibility") or "private").strip(),
    )
    return _sha256_canonical_json(normalized)


__all__ = [
    "MIRROR_UUID_METADATA_KEY",
    "CalendarMirrorApplyResult",
    "CalendarMirrorConflict",
    "CalendarMirrorConflictKind",
    "CalendarMirrorEntityType",
    "CalendarMirrorJournal",
    "CalendarMirrorJournalStatus",
    "CalendarMirrorJournalStep",
    "CalendarMirrorOpKind",
    "CalendarMirrorOperation",
    "CalendarMirrorPlan",
    "CalendarMirrorResolution",
    "CalendarMirrorScope",
    "CalendarMirrorSide",
    "CalendarMirrorSkipped",
    "CalendarMirrorSourceAuthority",
    "CalendarMirrorStepStatus",
    "canonical_calendar_digest",
    "canonical_item_digest",
    "canonical_overlay_digest",
]
