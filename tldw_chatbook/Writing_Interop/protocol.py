"""Strict v3 ``writing.*`` control protocol models & host handler (ADR-385 Step 2).

Mirrored 1:1 by ``shell-rs/src/writing_protocol.rs`` and pinned by shared golden
fixtures under ``Tests/fixtures/protocol/writing/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)
from tldw_chatbook.Writing_Interop.writing_view_service import (
    WRITING_BACKENDS,
    WRITING_BIBLE_KINDS,
    WRITING_ENTITY_KINDS,
    WRITING_MODES,
    WRITING_MUTABLE_STATUSES,
    WRITING_OUTLINE_KINDS,
    WRITING_SECTIONS,
    WRITING_STATUS_FILTERS,
    WritingBibleRowView,
    WritingCapabilitiesView,
    WritingCapabilityNoticeView,
    WritingChangeNotification,
    WritingCommandResult,
    WritingOutlineRowView,
    WritingOverviewView,
    WritingProjectSummaryView,
    WritingSceneDetailView,
    WritingServiceClosedError,
    WritingTrashRowView,
    WritingVersionRowView,
    WritingViewService,
    WritingViewSnapshot,
)

WRITING_PROTOCOL_SCHEMA_VERSION = 1

MAX_WRITING_PROJECTS = 100
MAX_WRITING_OUTLINE_ROWS = 400
MAX_WRITING_VERSIONS = 100
MAX_WRITING_TRASH = 100
MAX_WRITING_BIBLE_ENTRIES = 150
MAX_WRITING_WARNINGS = 32
MAX_WRITING_CAPABILITY_NOTICES = 32
MAX_WRITING_COUNT = 10_000_000
MAX_WRITING_ID_BYTES = 200
MAX_WRITING_QUERY_BYTES = 256
MAX_WRITING_TEXT_BYTES = 1024
MAX_WRITING_BODY_BYTES = 65_536
_U64_MAX = (1 << 64) - 1
_I64_MAX = (1 << 63) - 1

WRITING_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "set_section",
        "set_mode",
        "switch_backend",
        "set_filter",
        "clear_filters",
        "select_project",
        "select_outline_row",
        "move_selection",
        "select_version",
        "select_trash",
        "set_bible_kind",
        "select_bible_entry",
        "apply_nav_context",
        "create_project",
        "create_manuscript",
        "create_chapter",
        "create_scene",
        "rename_entity",
        "delete_entity",
        "save_scene",
        "set_scene_status",
        "create_version",
        "restore_version",
        "restore_trash",
        "create_bible_entry",
        "delete_bible_entry",
    }
)


def _ensure_exact_keys(
    data: Mapping[str, Any],
    required: frozenset[str],
    optional: frozenset[str],
    *,
    ctx: str,
) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{ctx}: expected JSON object")
    keys = frozenset(data.keys())
    missing = required - keys
    if missing:
        raise ValueError(f"{ctx}: missing required fields {sorted(missing)}")
    extra = keys - (required | optional)
    if extra:
        raise ValueError(f"{ctx}: unexpected fields {sorted(extra)}")


def _ensure_bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field}: expected boolean")
    return value


def _ensure_u64(
    value: Any, *, field: str, min_val: int = 0, max_val: int = _U64_MAX
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field}: expected integer")
    if value < min_val or value > max_val:
        raise ValueError(f"{field}: integer out of range [{min_val}, {max_val}]")
    return value


def _ensure_i64(
    value: Any, *, field: str, min_val: int = -_I64_MAX, max_val: int = _I64_MAX
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field}: expected integer")
    if value < min_val or value > max_val:
        raise ValueError(f"{field}: integer out of range [{min_val}, {max_val}]")
    return value


def _ensure_str(
    value: Any,
    *,
    field: str,
    max_bytes: int,
    allow_empty: bool = True,
    allow_multiline: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field}: must be non-empty")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{field}: exceeds {max_bytes} UTF-8 bytes")
    for ch in value:
        code = ord(ch)
        if allow_multiline and ch in ("\n", "\t"):
            continue
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            raise ValueError(f"{field}: contains forbidden control character U+{code:04X}")
    return value


def _ensure_enum(value: Any, allowed: tuple[str, ...] | frozenset[str], *, field: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{field}: invalid value {value!r}")
    return value


def _ensure_list(value: Any, *, field: str, max_len: int) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{field}: expected list")
    if len(value) > max_len:
        raise ValueError(f"{field}: length {len(value)} exceeds {max_len}")
    return value


@dataclass(frozen=True)
class WritingSnapshotRequest:
    refresh: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {"refresh": True} if self.refresh else {}

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        payload = self.to_payload()
        type(self).from_payload(payload)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "writing.snapshot.request",
            request_id,
            deadline_ms,
            payload,
        )

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> WritingSnapshotRequest:
        _ensure_exact_keys(
            data, frozenset(), frozenset({"refresh"}), ctx="writing.snapshot.request"
        )
        refresh = (
            _ensure_bool(data["refresh"], field="refresh")
            if "refresh" in data
            else False
        )
        return cls(refresh=refresh)

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WritingSnapshotRequest:
        if message.version != CONTROL_PROTOCOL_VERSION:
            raise ValueError("Invalid control protocol version")
        if message.message_type != "writing.snapshot.request":
            raise ValueError(f"Unexpected message type: {message.message_type}")
        return cls.from_payload(message.payload)


def _project_to_dict(p: WritingProjectSummaryView) -> dict[str, Any]:
    return {
        "project_id": p.project_id,
        "title": p.title,
        "subtitle": p.subtitle,
        "author": p.author,
        "genre": p.genre,
        "status": p.status,
        "word_count": p.word_count,
        "target_word_count": p.target_word_count,
        "version": p.version,
        "source": p.source,
    }


def _project_from_dict(data: Any) -> WritingProjectSummaryView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "project_id",
                "title",
                "subtitle",
                "author",
                "genre",
                "status",
                "word_count",
                "target_word_count",
                "version",
                "source",
            }
        ),
        frozenset(),
        ctx="project",
    )
    return WritingProjectSummaryView(
        project_id=_ensure_str(
            data["project_id"],
            field="project.project_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        title=_ensure_str(
            data["title"],
            field="project.title",
            max_bytes=MAX_WRITING_TEXT_BYTES,
            allow_empty=False,
        ),
        subtitle=_ensure_str(
            data["subtitle"], field="project.subtitle", max_bytes=MAX_WRITING_TEXT_BYTES
        ),
        author=_ensure_str(
            data["author"], field="project.author", max_bytes=MAX_WRITING_ID_BYTES
        ),
        genre=_ensure_str(
            data["genre"], field="project.genre", max_bytes=MAX_WRITING_ID_BYTES
        ),
        status=_ensure_enum(
            data["status"], WRITING_MUTABLE_STATUSES, field="project.status"
        ),
        word_count=_ensure_u64(
            data["word_count"], field="project.word_count", max_val=MAX_WRITING_COUNT
        ),
        target_word_count=_ensure_u64(
            data["target_word_count"],
            field="project.target_word_count",
            max_val=MAX_WRITING_COUNT,
        ),
        version=_ensure_u64(
            data["version"],
            field="project.version",
            min_val=1,
            max_val=MAX_WRITING_COUNT,
        ),
        source=_ensure_enum(data["source"], WRITING_BACKENDS, field="project.source"),
    )


def _outline_to_dict(r: WritingOutlineRowView) -> dict[str, Any]:
    return {
        "row_id": r.row_id,
        "kind": r.kind,
        "entity_id": r.entity_id,
        "parent_id": r.parent_id,
        "title": r.title,
        "status": r.status,
        "word_count": r.word_count,
        "depth": r.depth,
        "version": r.version,
        "is_active": r.is_active,
    }


def _outline_from_dict(data: Any) -> WritingOutlineRowView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "row_id",
                "kind",
                "entity_id",
                "parent_id",
                "title",
                "status",
                "word_count",
                "depth",
                "version",
                "is_active",
            }
        ),
        frozenset(),
        ctx="outline_row",
    )
    return WritingOutlineRowView(
        row_id=_ensure_str(
            data["row_id"],
            field="outline.row_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        kind=_ensure_enum(data["kind"], WRITING_OUTLINE_KINDS, field="outline.kind"),
        entity_id=_ensure_str(
            data["entity_id"],
            field="outline.entity_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        parent_id=_ensure_str(
            data["parent_id"], field="outline.parent_id", max_bytes=MAX_WRITING_ID_BYTES
        ),
        title=_ensure_str(
            data["title"],
            field="outline.title",
            max_bytes=MAX_WRITING_TEXT_BYTES,
            allow_empty=False,
        ),
        status=_ensure_enum(
            data["status"], WRITING_MUTABLE_STATUSES, field="outline.status"
        ),
        word_count=_ensure_u64(
            data["word_count"], field="outline.word_count", max_val=MAX_WRITING_COUNT
        ),
        depth=_ensure_u64(data["depth"], field="outline.depth", max_val=4),
        version=_ensure_u64(
            data["version"],
            field="outline.version",
            min_val=1,
            max_val=MAX_WRITING_COUNT,
        ),
        is_active=_ensure_bool(data["is_active"], field="outline.is_active"),
    )


def _scene_detail_to_dict(s: WritingSceneDetailView) -> dict[str, Any]:
    return {
        "scene_id": s.scene_id,
        "project_id": s.project_id,
        "chapter_id": s.chapter_id,
        "manuscript_id": s.manuscript_id,
        "title": s.title,
        "synopsis": s.synopsis,
        "status": s.status,
        "body_markdown": s.body_markdown,
        "word_count": s.word_count,
        "version": s.version,
        "content_markdown_fidelity": s.content_markdown_fidelity,
        "updated_at": s.updated_at,
    }


def _scene_detail_from_dict(data: Any) -> WritingSceneDetailView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "scene_id",
                "project_id",
                "chapter_id",
                "manuscript_id",
                "title",
                "synopsis",
                "status",
                "body_markdown",
                "word_count",
                "version",
                "content_markdown_fidelity",
                "updated_at",
            }
        ),
        frozenset(),
        ctx="active_scene",
    )
    return WritingSceneDetailView(
        scene_id=_ensure_str(
            data["scene_id"],
            field="active_scene.scene_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        project_id=_ensure_str(
            data["project_id"],
            field="active_scene.project_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        chapter_id=_ensure_str(
            data["chapter_id"],
            field="active_scene.chapter_id",
            max_bytes=MAX_WRITING_ID_BYTES,
        ),
        manuscript_id=_ensure_str(
            data["manuscript_id"],
            field="active_scene.manuscript_id",
            max_bytes=MAX_WRITING_ID_BYTES,
        ),
        title=_ensure_str(
            data["title"],
            field="active_scene.title",
            max_bytes=MAX_WRITING_TEXT_BYTES,
            allow_empty=False,
        ),
        synopsis=_ensure_str(
            data["synopsis"],
            field="active_scene.synopsis",
            max_bytes=MAX_WRITING_TEXT_BYTES,
        ),
        status=_ensure_enum(
            data["status"], WRITING_MUTABLE_STATUSES, field="active_scene.status"
        ),
        body_markdown=_ensure_str(
            data["body_markdown"],
            field="active_scene.body_markdown",
            max_bytes=MAX_WRITING_BODY_BYTES,
            allow_multiline=True,
        ),
        word_count=_ensure_u64(
            data["word_count"],
            field="active_scene.word_count",
            max_val=MAX_WRITING_COUNT,
        ),
        version=_ensure_u64(
            data["version"],
            field="active_scene.version",
            min_val=1,
            max_val=MAX_WRITING_COUNT,
        ),
        content_markdown_fidelity=_ensure_str(
            data["content_markdown_fidelity"],
            field="active_scene.content_markdown_fidelity",
            max_bytes=64,
            allow_empty=False,
        ),
        updated_at=_ensure_str(
            data["updated_at"], field="active_scene.updated_at", max_bytes=64
        ),
    )


def _version_to_dict(v: WritingVersionRowView) -> dict[str, Any]:
    return {
        "version_id": v.version_id,
        "entity_kind": v.entity_kind,
        "entity_id": v.entity_id,
        "version_number": v.version_number,
        "label": v.label,
        "word_count": v.word_count,
        "created_at": v.created_at,
    }


def _version_from_dict(data: Any) -> WritingVersionRowView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "version_id",
                "entity_kind",
                "entity_id",
                "version_number",
                "label",
                "word_count",
                "created_at",
            }
        ),
        frozenset(),
        ctx="version",
    )
    return WritingVersionRowView(
        version_id=_ensure_str(
            data["version_id"],
            field="version.version_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        entity_kind=_ensure_enum(
            data["entity_kind"], WRITING_ENTITY_KINDS, field="version.entity_kind"
        ),
        entity_id=_ensure_str(
            data["entity_id"],
            field="version.entity_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        version_number=_ensure_u64(
            data["version_number"],
            field="version.version_number",
            min_val=1,
            max_val=MAX_WRITING_COUNT,
        ),
        label=_ensure_str(
            data["label"], field="version.label", max_bytes=MAX_WRITING_TEXT_BYTES
        ),
        word_count=_ensure_u64(
            data["word_count"], field="version.word_count", max_val=MAX_WRITING_COUNT
        ),
        created_at=_ensure_str(
            data["created_at"], field="version.created_at", max_bytes=64
        ),
    )


def _trash_to_dict(t: WritingTrashRowView) -> dict[str, Any]:
    return {
        "trash_id": t.trash_id,
        "entity_kind": t.entity_kind,
        "entity_id": t.entity_id,
        "project_id": t.project_id,
        "title": t.title,
        "deleted_at": t.deleted_at,
    }


def _trash_from_dict(data: Any) -> WritingTrashRowView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "trash_id",
                "entity_kind",
                "entity_id",
                "project_id",
                "title",
                "deleted_at",
            }
        ),
        frozenset(),
        ctx="trash",
    )
    return WritingTrashRowView(
        trash_id=_ensure_str(
            data["trash_id"],
            field="trash.trash_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        entity_kind=_ensure_enum(
            data["entity_kind"], WRITING_ENTITY_KINDS, field="trash.entity_kind"
        ),
        entity_id=_ensure_str(
            data["entity_id"],
            field="trash.entity_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        project_id=_ensure_str(
            data["project_id"], field="trash.project_id", max_bytes=MAX_WRITING_ID_BYTES
        ),
        title=_ensure_str(
            data["title"],
            field="trash.title",
            max_bytes=MAX_WRITING_TEXT_BYTES,
            allow_empty=False,
        ),
        deleted_at=_ensure_str(
            data["deleted_at"], field="trash.deleted_at", max_bytes=64
        ),
    )


def _bible_to_dict(b: WritingBibleRowView) -> dict[str, Any]:
    return {
        "entry_id": b.entry_id,
        "kind": b.kind,
        "name": b.name,
        "summary": b.summary,
        "status": b.status,
        "version": b.version,
    }


def _bible_from_dict(data: Any) -> WritingBibleRowView:
    _ensure_exact_keys(
        data,
        frozenset({"entry_id", "kind", "name", "summary", "status", "version"}),
        frozenset(),
        ctx="bible_entry",
    )
    return WritingBibleRowView(
        entry_id=_ensure_str(
            data["entry_id"],
            field="bible.entry_id",
            max_bytes=MAX_WRITING_ID_BYTES,
            allow_empty=False,
        ),
        kind=_ensure_enum(data["kind"], WRITING_BIBLE_KINDS, field="bible.kind"),
        name=_ensure_str(
            data["name"],
            field="bible.name",
            max_bytes=MAX_WRITING_TEXT_BYTES,
            allow_empty=False,
        ),
        summary=_ensure_str(
            data["summary"], field="bible.summary", max_bytes=MAX_WRITING_TEXT_BYTES
        ),
        status=_ensure_str(data["status"], field="bible.status", max_bytes=64),
        version=_ensure_u64(
            data["version"], field="bible.version", min_val=1, max_val=MAX_WRITING_COUNT
        ),
    )


def _overview_to_dict(o: WritingOverviewView) -> dict[str, Any]:
    return {
        "project_count": o.project_count,
        "manuscript_count": o.manuscript_count,
        "chapter_count": o.chapter_count,
        "scene_count": o.scene_count,
        "total_words": o.total_words,
        "target_words": o.target_words,
        "version_count": o.version_count,
        "trash_count": o.trash_count,
        "bible_count": o.bible_count,
    }


def _overview_from_dict(data: Any) -> WritingOverviewView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "project_count",
                "manuscript_count",
                "chapter_count",
                "scene_count",
                "total_words",
                "target_words",
                "version_count",
                "trash_count",
                "bible_count",
            }
        ),
        frozenset(),
        ctx="overview",
    )
    return WritingOverviewView(
        project_count=_ensure_u64(
            data["project_count"],
            field="overview.project_count",
            max_val=MAX_WRITING_COUNT,
        ),
        manuscript_count=_ensure_u64(
            data["manuscript_count"],
            field="overview.manuscript_count",
            max_val=MAX_WRITING_COUNT,
        ),
        chapter_count=_ensure_u64(
            data["chapter_count"],
            field="overview.chapter_count",
            max_val=MAX_WRITING_COUNT,
        ),
        scene_count=_ensure_u64(
            data["scene_count"],
            field="overview.scene_count",
            max_val=MAX_WRITING_COUNT,
        ),
        total_words=_ensure_u64(
            data["total_words"],
            field="overview.total_words",
            max_val=MAX_WRITING_COUNT,
        ),
        target_words=_ensure_u64(
            data["target_words"],
            field="overview.target_words",
            max_val=MAX_WRITING_COUNT,
        ),
        version_count=_ensure_u64(
            data["version_count"],
            field="overview.version_count",
            max_val=MAX_WRITING_COUNT,
        ),
        trash_count=_ensure_u64(
            data["trash_count"],
            field="overview.trash_count",
            max_val=MAX_WRITING_COUNT,
        ),
        bible_count=_ensure_u64(
            data["bible_count"],
            field="overview.bible_count",
            max_val=MAX_WRITING_COUNT,
        ),
    )


def _capabilities_to_dict(c: WritingCapabilitiesView) -> dict[str, Any]:
    return {
        "backend": c.backend,
        "can_switch_backend": c.can_switch_backend,
        "server_configured": c.server_configured,
        "supports_direct_manuscript_scenes": c.supports_direct_manuscript_scenes,
        "supports_versions": c.supports_versions,
        "supports_trash_restore": c.supports_trash_restore,
        "supports_story_bible": c.supports_story_bible,
        "notices": [
            {
                "operation_id": n.operation_id,
                "reason_code": n.reason_code,
                "user_message": n.user_message,
            }
            for n in c.notices
        ],
    }


def _capabilities_from_dict(data: Any) -> WritingCapabilitiesView:
    _ensure_exact_keys(
        data,
        frozenset(
            {
                "backend",
                "can_switch_backend",
                "server_configured",
                "supports_direct_manuscript_scenes",
                "supports_versions",
                "supports_trash_restore",
                "supports_story_bible",
                "notices",
            }
        ),
        frozenset(),
        ctx="capabilities",
    )
    raw_notices = _ensure_list(
        data["notices"],
        field="capabilities.notices",
        max_len=MAX_WRITING_CAPABILITY_NOTICES,
    )
    notices = []
    for idx, item in enumerate(raw_notices):
        _ensure_exact_keys(
            item,
            frozenset({"operation_id", "reason_code", "user_message"}),
            frozenset(),
            ctx=f"capabilities.notices[{idx}]",
        )
        notices.append(
            WritingCapabilityNoticeView(
                operation_id=_ensure_str(
                    item["operation_id"],
                    field="notice.operation_id",
                    max_bytes=MAX_WRITING_ID_BYTES,
                    allow_empty=False,
                ),
                reason_code=_ensure_str(
                    item["reason_code"],
                    field="notice.reason_code",
                    max_bytes=64,
                    allow_empty=False,
                ),
                user_message=_ensure_str(
                    item["user_message"],
                    field="notice.user_message",
                    max_bytes=MAX_WRITING_TEXT_BYTES,
                    allow_empty=False,
                ),
            )
        )
    return WritingCapabilitiesView(
        backend=_ensure_enum(
            data["backend"], WRITING_BACKENDS, field="capabilities.backend"
        ),
        can_switch_backend=_ensure_bool(
            data["can_switch_backend"], field="capabilities.can_switch_backend"
        ),
        server_configured=_ensure_bool(
            data["server_configured"], field="capabilities.server_configured"
        ),
        supports_direct_manuscript_scenes=_ensure_bool(
            data["supports_direct_manuscript_scenes"],
            field="capabilities.supports_direct_manuscript_scenes",
        ),
        supports_versions=_ensure_bool(
            data["supports_versions"], field="capabilities.supports_versions"
        ),
        supports_trash_restore=_ensure_bool(
            data["supports_trash_restore"], field="capabilities.supports_trash_restore"
        ),
        supports_story_bible=_ensure_bool(
            data["supports_story_bible"], field="capabilities.supports_story_bible"
        ),
        notices=tuple(notices),
    )


@dataclass(frozen=True)
class WritingSnapshotResponse:
    snapshot: WritingViewSnapshot
    schema_version: int = WRITING_PROTOCOL_SCHEMA_VERSION

    @classmethod
    def from_snapshot(cls, snapshot: WritingViewSnapshot) -> WritingSnapshotResponse:
        return cls(snapshot=snapshot, schema_version=WRITING_PROTOCOL_SCHEMA_VERSION)

    def to_payload(self) -> dict[str, Any]:
        s = self.snapshot
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "revision": s.revision,
            "backend": s.backend,
            "mode": s.mode,
            "section": s.section,
            "filter_query": s.filter_query,
            "status_filter": s.status_filter,
            "selected_project_id": s.selected_project_id,
            "selected_scene_id": s.selected_scene_id,
            "selected_outline_row_id": s.selected_outline_row_id,
            "selected_trash_id": s.selected_trash_id,
            "selected_bible_kind": s.selected_bible_kind,
            "selected_bible_id": s.selected_bible_id,
            "projects": [_project_to_dict(p) for p in s.projects],
            "outline": [_outline_to_dict(r) for r in s.outline],
            "versions": [_version_to_dict(v) for v in s.versions],
            "trash": [_trash_to_dict(t) for t in s.trash],
            "bible_entries": [_bible_to_dict(b) for b in s.bible_entries],
            "overview": _overview_to_dict(s.overview),
            "capabilities": _capabilities_to_dict(s.capabilities),
            "header_line": s.header_line,
            "status_line": s.status_line,
            "warnings": list(s.warnings),
            "error_message": s.error_message,
        }
        if s.selected_version_number is not None:
            payload["selected_version_number"] = s.selected_version_number
        if s.active_scene is not None:
            payload["active_scene"] = _scene_detail_to_dict(s.active_scene)
        return payload

    def to_control_message(self, request_id: str) -> ControlMessage:
        payload = self.to_payload()
        type(self).from_payload(payload)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "writing.snapshot.response",
            request_id,
            None,
            payload,
        )

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> WritingSnapshotResponse:
        _ensure_exact_keys(
            data,
            frozenset(
                {
                    "schema_version",
                    "revision",
                    "backend",
                    "mode",
                    "section",
                    "filter_query",
                    "status_filter",
                    "selected_project_id",
                    "selected_scene_id",
                    "selected_outline_row_id",
                    "selected_trash_id",
                    "selected_bible_kind",
                    "selected_bible_id",
                    "projects",
                    "outline",
                    "versions",
                    "trash",
                    "bible_entries",
                    "overview",
                    "capabilities",
                    "header_line",
                    "status_line",
                    "warnings",
                    "error_message",
                }
            ),
            frozenset({"selected_version_number", "active_scene"}),
            ctx="writing.snapshot.response",
        )
        schema_version = _ensure_u64(
            data["schema_version"], field="schema_version", min_val=1, max_val=100
        )
        if schema_version != WRITING_PROTOCOL_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported writing schema_version: {schema_version}"
            )
        backend = _ensure_enum(data["backend"], WRITING_BACKENDS, field="backend")
        capabilities = _capabilities_from_dict(data["capabilities"])
        if capabilities.backend != backend:
            raise ValueError("capabilities.backend must match snapshot backend")

        sel_vnum: int | None = None
        if "selected_version_number" in data:
            sel_vnum = _ensure_u64(
                data["selected_version_number"],
                field="selected_version_number",
                min_val=1,
                max_val=MAX_WRITING_COUNT,
            )

        active_scene: WritingSceneDetailView | None = None
        if "active_scene" in data:
            active_scene = _scene_detail_from_dict(data["active_scene"])

        projects = tuple(
            _project_from_dict(item)
            for item in _ensure_list(
                data["projects"], field="projects", max_len=MAX_WRITING_PROJECTS
            )
        )
        outline = tuple(
            _outline_from_dict(item)
            for item in _ensure_list(
                data["outline"], field="outline", max_len=MAX_WRITING_OUTLINE_ROWS
            )
        )
        versions = tuple(
            _version_from_dict(item)
            for item in _ensure_list(
                data["versions"], field="versions", max_len=MAX_WRITING_VERSIONS
            )
        )
        trash = tuple(
            _trash_from_dict(item)
            for item in _ensure_list(
                data["trash"], field="trash", max_len=MAX_WRITING_TRASH
            )
        )
        bible_entries = tuple(
            _bible_from_dict(item)
            for item in _ensure_list(
                data["bible_entries"],
                field="bible_entries",
                max_len=MAX_WRITING_BIBLE_ENTRIES,
            )
        )
        warnings = tuple(
            _ensure_str(w, field="warnings[]", max_bytes=MAX_WRITING_TEXT_BYTES)
            for w in _ensure_list(
                data["warnings"], field="warnings", max_len=MAX_WRITING_WARNINGS
            )
        )

        snapshot = WritingViewSnapshot(
            revision=_ensure_u64(data["revision"], field="revision"),
            backend=backend,
            mode=_ensure_enum(data["mode"], WRITING_MODES, field="mode"),
            section=_ensure_enum(data["section"], WRITING_SECTIONS, field="section"),
            filter_query=_ensure_str(
                data["filter_query"],
                field="filter_query",
                max_bytes=MAX_WRITING_QUERY_BYTES,
            ),
            status_filter=_ensure_enum(
                data["status_filter"], WRITING_STATUS_FILTERS, field="status_filter"
            ),
            selected_project_id=_ensure_str(
                data["selected_project_id"],
                field="selected_project_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            selected_scene_id=_ensure_str(
                data["selected_scene_id"],
                field="selected_scene_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            selected_outline_row_id=_ensure_str(
                data["selected_outline_row_id"],
                field="selected_outline_row_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            selected_version_number=sel_vnum,
            selected_trash_id=_ensure_str(
                data["selected_trash_id"],
                field="selected_trash_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            selected_bible_kind=_ensure_enum(
                data["selected_bible_kind"],
                WRITING_BIBLE_KINDS,
                field="selected_bible_kind",
            ),
            selected_bible_id=_ensure_str(
                data["selected_bible_id"],
                field="selected_bible_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            projects=projects,
            outline=outline,
            active_scene=active_scene,
            versions=versions,
            trash=trash,
            bible_entries=bible_entries,
            overview=_overview_from_dict(data["overview"]),
            capabilities=capabilities,
            header_line=_ensure_str(
                data["header_line"], field="header_line", max_bytes=MAX_WRITING_TEXT_BYTES
            ),
            status_line=_ensure_str(
                data["status_line"], field="status_line", max_bytes=MAX_WRITING_TEXT_BYTES
            ),
            warnings=warnings,
            error_message=_ensure_str(
                data["error_message"],
                field="error_message",
                max_bytes=MAX_WRITING_TEXT_BYTES,
            ),
        )
        return cls(snapshot=snapshot, schema_version=schema_version)

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WritingSnapshotResponse:
        if message.version != CONTROL_PROTOCOL_VERSION:
            raise ValueError("Invalid control protocol version")
        if message.message_type != "writing.snapshot.response":
            raise ValueError(f"Unexpected message type: {message.message_type}")
        return cls.from_payload(message.payload)


_COMMAND_OPTIONAL_FIELDS: frozenset[str] = frozenset(
    {
        "section",
        "mode",
        "backend",
        "query",
        "status_filter",
        "project_id",
        "row_id",
        "delta",
        "version_number",
        "trash_id",
        "bible_kind",
        "entry_id",
        "scene_id",
        "manuscript_id",
        "chapter_id",
        "entity_kind",
        "entity_id",
        "title",
        "subtitle",
        "author",
        "genre",
        "target_word_count",
        "body_markdown",
        "synopsis",
        "status",
        "label",
        "name",
        "summary",
        "world_kind",
        "expected_version",
    }
)


@dataclass(frozen=True)
class WritingCommandRequest:
    action: str
    section: str | None = None
    mode: str | None = None
    backend: str | None = None
    query: str | None = None
    status_filter: str | None = None
    project_id: str | None = None
    row_id: str | None = None
    delta: int | None = None
    version_number: int | None = None
    trash_id: str | None = None
    bible_kind: str | None = None
    entry_id: str | None = None
    scene_id: str | None = None
    manuscript_id: str | None = None
    chapter_id: str | None = None
    entity_kind: str | None = None
    entity_id: str | None = None
    title: str | None = None
    subtitle: str | None = None
    author: str | None = None
    genre: str | None = None
    target_word_count: int | None = None
    body_markdown: str | None = None
    synopsis: str | None = None
    status: str | None = None
    label: str | None = None
    name: str | None = None
    summary: str | None = None
    world_kind: str | None = None
    expected_version: int | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": self.action}
        for key in sorted(_COMMAND_OPTIONAL_FIELDS):
            val = getattr(self, key)
            if val is not None:
                payload[key] = val
        return payload

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        payload = self.to_payload()
        type(self).from_payload(payload)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "writing.command.request",
            request_id,
            deadline_ms,
            payload,
        )

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> WritingCommandRequest:
        _ensure_exact_keys(
            data,
            frozenset({"action"}),
            _COMMAND_OPTIONAL_FIELDS,
            ctx="writing.command.request",
        )
        action = _ensure_enum(data["action"], WRITING_ACTIONS, field="action")
        kwargs: dict[str, Any] = {"action": action}

        if "section" in data:
            kwargs["section"] = _ensure_enum(
                data["section"], WRITING_SECTIONS, field="section"
            )
        if "mode" in data:
            kwargs["mode"] = _ensure_enum(data["mode"], WRITING_MODES, field="mode")
        if "backend" in data:
            kwargs["backend"] = _ensure_enum(
                data["backend"], WRITING_BACKENDS, field="backend"
            )
        if "query" in data:
            kwargs["query"] = _ensure_str(
                data["query"], field="query", max_bytes=MAX_WRITING_QUERY_BYTES
            )
        if "status_filter" in data:
            kwargs["status_filter"] = _ensure_enum(
                data["status_filter"], WRITING_STATUS_FILTERS, field="status_filter"
            )
        for id_key in (
            "project_id",
            "row_id",
            "trash_id",
            "entry_id",
            "scene_id",
            "manuscript_id",
            "chapter_id",
            "entity_id",
        ):
            if id_key in data:
                kwargs[id_key] = _ensure_str(
                    data[id_key], field=id_key, max_bytes=MAX_WRITING_ID_BYTES
                )
        if "delta" in data:
            delta = _ensure_i64(data["delta"], field="delta", min_val=-1000, max_val=1000)
            if delta == 0:
                raise ValueError("delta: must be non-zero")
            kwargs["delta"] = delta
        if "version_number" in data:
            kwargs["version_number"] = _ensure_u64(
                data["version_number"],
                field="version_number",
                min_val=1,
                max_val=MAX_WRITING_COUNT,
            )
        if "bible_kind" in data:
            kwargs["bible_kind"] = _ensure_enum(
                data["bible_kind"], WRITING_BIBLE_KINDS, field="bible_kind"
            )
        if "entity_kind" in data:
            kwargs["entity_kind"] = _ensure_enum(
                data["entity_kind"], WRITING_ENTITY_KINDS, field="entity_kind"
            )
        for text_key in (
            "title",
            "subtitle",
            "author",
            "genre",
            "synopsis",
            "label",
            "name",
            "summary",
            "world_kind",
        ):
            if text_key in data:
                kwargs[text_key] = _ensure_str(
                    data[text_key], field=text_key, max_bytes=MAX_WRITING_TEXT_BYTES
                )
        if "target_word_count" in data:
            kwargs["target_word_count"] = _ensure_u64(
                data["target_word_count"],
                field="target_word_count",
                max_val=MAX_WRITING_COUNT,
            )
        if "body_markdown" in data:
            kwargs["body_markdown"] = _ensure_str(
                data["body_markdown"],
                field="body_markdown",
                max_bytes=MAX_WRITING_BODY_BYTES,
                allow_multiline=True,
            )
        if "status" in data:
            kwargs["status"] = _ensure_enum(
                data["status"], WRITING_MUTABLE_STATUSES, field="status"
            )
        if "expected_version" in data:
            kwargs["expected_version"] = _ensure_u64(
                data["expected_version"],
                field="expected_version",
                min_val=1,
                max_val=MAX_WRITING_COUNT,
            )

        req = cls(**kwargs)
        req.validate_action_invariants()
        return req

    def validate_action_invariants(self) -> None:
        if self.action == "set_section" and self.section is None:
            raise ValueError("set_section requires section")
        if self.action == "set_mode" and self.mode is None:
            raise ValueError("set_mode requires mode")
        if self.action == "switch_backend" and self.backend is None:
            raise ValueError("switch_backend requires backend")
        if self.action == "move_selection" and self.delta is None:
            raise ValueError("move_selection requires non-zero delta")
        if self.action == "select_project" and not (self.project_id or "").strip():
            raise ValueError("select_project requires project_id")
        if self.action == "select_outline_row" and not (self.row_id or "").strip():
            raise ValueError("select_outline_row requires row_id")
        if self.action == "select_version" and self.version_number is None:
            raise ValueError("select_version requires version_number")
        if self.action == "select_trash" and not (self.trash_id or "").strip():
            raise ValueError("select_trash requires trash_id")
        if self.action == "set_bible_kind" and self.bible_kind is None:
            raise ValueError("set_bible_kind requires bible_kind")
        if self.action == "select_bible_entry" and not (self.entry_id or "").strip():
            raise ValueError("select_bible_entry requires entry_id")
        if self.action in {
            "create_project",
            "create_manuscript",
            "create_chapter",
            "create_scene",
        } and not (self.title or "").strip():
            raise ValueError(f"{self.action} requires non-empty title")
        if (
            self.action == "create_scene"
            and self.chapter_id is not None
            and self.manuscript_id is not None
        ):
            raise ValueError("create_scene cannot specify both chapter_id and manuscript_id")
        if self.action == "rename_entity":
            if self.entity_kind is None or not (self.entity_id or "").strip() or not (self.title or "").strip():
                raise ValueError("rename_entity requires entity_kind, entity_id, and title")
        if self.action == "delete_entity":
            if self.entity_kind is None or not (self.entity_id or "").strip():
                raise ValueError("delete_entity requires entity_kind and entity_id")
        if self.action == "save_scene":
            if (
                self.body_markdown is None
                and self.title is None
                and self.synopsis is None
                and self.status is None
            ):
                raise ValueError("save_scene requires at least one mutable field")
        if self.action == "set_scene_status" and self.status is None:
            raise ValueError("set_scene_status requires status")
        if self.action == "create_bible_entry" and not (self.name or "").strip():
            raise ValueError("create_bible_entry requires non-empty name")

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WritingCommandRequest:
        if message.version != CONTROL_PROTOCOL_VERSION:
            raise ValueError("Invalid control protocol version")
        if message.message_type != "writing.command.request":
            raise ValueError(f"Unexpected message type: {message.message_type}")
        return cls.from_payload(message.payload)


@dataclass(frozen=True)
class WritingCommandResponse:
    action: str
    accepted: bool
    revision: int
    snapshot: WritingSnapshotResponse | None = None
    reason: str | None = None

    @classmethod
    def from_result(cls, result: WritingCommandResult) -> WritingCommandResponse:
        return cls(
            action=result.action,
            accepted=result.accepted,
            revision=result.revision,
            snapshot=(
                WritingSnapshotResponse.from_snapshot(result.snapshot)
                if result.snapshot is not None
                else None
            ),
            reason=result.reason,
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
        }
        if self.snapshot is not None:
            payload["snapshot"] = self.snapshot.to_payload()
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_control_message(self, request_id: str) -> ControlMessage:
        payload = self.to_payload()
        type(self).from_payload(payload)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "writing.command.response",
            request_id,
            None,
            payload,
        )

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> WritingCommandResponse:
        _ensure_exact_keys(
            data,
            frozenset({"action", "accepted", "revision"}),
            frozenset({"snapshot", "reason"}),
            ctx="writing.command.response",
        )
        action = _ensure_enum(data["action"], WRITING_ACTIONS, field="action")
        accepted = _ensure_bool(data["accepted"], field="accepted")
        revision = _ensure_u64(data["revision"], field="revision")
        snapshot = (
            WritingSnapshotResponse.from_payload(data["snapshot"])
            if "snapshot" in data
            else None
        )
        reason = (
            _ensure_str(data["reason"], field="reason", max_bytes=MAX_WRITING_TEXT_BYTES)
            if "reason" in data
            else None
        )
        return cls(
            action=action,
            accepted=accepted,
            revision=revision,
            snapshot=snapshot,
            reason=reason,
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WritingCommandResponse:
        if message.version != CONTROL_PROTOCOL_VERSION:
            raise ValueError("Invalid control protocol version")
        if message.message_type != "writing.command.response":
            raise ValueError(f"Unexpected message type: {message.message_type}")
        return cls.from_payload(message.payload)


@dataclass(frozen=True)
class WritingChangedEvent:
    revision: int
    backend: str
    mode: str
    section: str
    selected_project_id: str
    selected_scene_id: str
    scene_count: int
    total_words: int

    @classmethod
    def from_notification(
        cls, note: WritingChangeNotification
    ) -> WritingChangedEvent:
        return cls(
            revision=note.revision,
            backend=note.backend,
            mode=note.mode,
            section=note.section,
            selected_project_id=note.selected_project_id,
            selected_scene_id=note.selected_scene_id,
            scene_count=note.scene_count,
            total_words=note.total_words,
        )

    @classmethod
    def from_snapshot(cls, snapshot: WritingViewSnapshot) -> WritingChangedEvent:
        return cls(
            revision=snapshot.revision,
            backend=snapshot.backend,
            mode=snapshot.mode,
            section=snapshot.section,
            selected_project_id=snapshot.selected_project_id,
            selected_scene_id=snapshot.selected_scene_id,
            scene_count=snapshot.overview.scene_count,
            total_words=snapshot.overview.total_words,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "backend": self.backend,
            "mode": self.mode,
            "section": self.section,
            "selected_project_id": self.selected_project_id,
            "selected_scene_id": self.selected_scene_id,
            "scene_count": self.scene_count,
            "total_words": self.total_words,
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        payload = self.to_payload()
        type(self).from_payload(payload)
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "writing.changed",
            request_id,
            None,
            payload,
        )

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> WritingChangedEvent:
        _ensure_exact_keys(
            data,
            frozenset(
                {
                    "revision",
                    "backend",
                    "mode",
                    "section",
                    "selected_project_id",
                    "selected_scene_id",
                    "scene_count",
                    "total_words",
                }
            ),
            frozenset(),
            ctx="writing.changed",
        )
        return cls(
            revision=_ensure_u64(data["revision"], field="revision"),
            backend=_ensure_enum(data["backend"], WRITING_BACKENDS, field="backend"),
            mode=_ensure_enum(data["mode"], WRITING_MODES, field="mode"),
            section=_ensure_enum(data["section"], WRITING_SECTIONS, field="section"),
            selected_project_id=_ensure_str(
                data["selected_project_id"],
                field="selected_project_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            selected_scene_id=_ensure_str(
                data["selected_scene_id"],
                field="selected_scene_id",
                max_bytes=MAX_WRITING_ID_BYTES,
            ),
            scene_count=_ensure_u64(
                data["scene_count"], field="scene_count", max_val=MAX_WRITING_COUNT
            ),
            total_words=_ensure_u64(
                data["total_words"], field="total_words", max_val=MAX_WRITING_COUNT
            ),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> WritingChangedEvent:
        if message.version != CONTROL_PROTOCOL_VERSION:
            raise ValueError("Invalid control protocol version")
        if message.message_type != "writing.changed":
            raise ValueError(f"Unexpected message type: {message.message_type}")
        return cls.from_payload(message.payload)


class WritingProtocolHostHandler:
    """Async RPC dispatcher bridging ``writing.*`` control messages to :class:`WritingViewService`."""

    def __init__(self, service: WritingViewService) -> None:
        self._service = service

    @property
    def service(self) -> WritingViewService:
        return self._service

    async def handle_message_async(self, request: ControlMessage) -> ControlMessage:
        if request.version != CONTROL_PROTOCOL_VERSION:
            raise ControlProtocolError("unsupported_version")

        try:
            if request.message_type == "writing.snapshot.request":
                snap_req = WritingSnapshotRequest.from_control_message(request)
                snap = await self._service.get_snapshot(force_refresh=snap_req.refresh)
                return WritingSnapshotResponse.from_snapshot(snap).to_control_message(
                    request.request_id
                )
            if request.message_type == "writing.command.request":
                cmd_req = WritingCommandRequest.from_control_message(request)
                cmd_kwargs = {
                    key: getattr(cmd_req, key)
                    for key in _COMMAND_OPTIONAL_FIELDS
                    if getattr(cmd_req, key) is not None
                }
                result = await self._service.execute_command(
                    cmd_req.action, **cmd_kwargs
                )
                return WritingCommandResponse.from_result(result).to_control_message(
                    request.request_id
                )
        except WritingServiceClosedError as exc:
            raise ControlProtocolError("authority_unavailable") from exc
        except ValueError as exc:
            raise ControlProtocolError("invalid_payload") from exc

        raise ControlProtocolError("unknown_message_type")
