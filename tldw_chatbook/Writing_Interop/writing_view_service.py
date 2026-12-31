"""App-free Writing host view service (ADR-385 Rule 5 Step 1, ADR-250).

Owns all durable Writing destination state in Python with zero Textual or
``TldwCli`` imports. Wraps :class:`WritingScopeService` (local + optional
server backends) to project projects, hierarchical outline rows, active scene
prose, version history, trash recovery entries, and Story Bible items into
immutable snapshots ready for the strict v3 ``writing.*`` protocol.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from tldw_chatbook.Writing_Interop.writing_scope_service import (
    WritingBackend,
    WritingScopeService,
)

WRITING_BACKENDS: tuple[str, ...] = ("local", "server")
WRITING_MODES: tuple[str, ...] = ("workbench", "quiet")
WRITING_SECTIONS: tuple[str, ...] = ("outline", "story_bible", "versions", "trash")
WRITING_STATUS_FILTERS: tuple[str, ...] = (
    "all",
    "draft",
    "outlining",
    "writing",
    "revising",
    "complete",
    "archived",
    "outline",
    "final",
)
WRITING_MUTABLE_STATUSES: tuple[str, ...] = (
    "draft",
    "outlining",
    "writing",
    "revising",
    "complete",
    "archived",
    "outline",
    "final",
)
WRITING_OUTLINE_KINDS: tuple[str, ...] = (
    "manuscript",
    "chapter",
    "scene",
    "unassigned_chapters",
)
WRITING_ENTITY_KINDS: tuple[str, ...] = ("project", "manuscript", "chapter", "scene")
WRITING_BIBLE_KINDS: tuple[str, ...] = (
    "character",
    "world_info",
    "plot_line",
    "plot_hole",
)

_MAX_PROJECTS = 100
_MAX_OUTLINE_ROWS = 400
_MAX_VERSIONS = 100
_MAX_TRASH = 100
_MAX_BIBLE_ENTRIES = 150
_MAX_WARNINGS = 32
_MAX_CAPABILITY_NOTICES = 32
_MAX_COUNT = 10_000_000
_MAX_BODY_BYTES = 65_536
_MAX_TEXT_BYTES = 1024
_MAX_QUERY_BYTES = 256

_SQL_INTERNAL_RE = re.compile(
    r"(?is)("
    r"\bSELECT\s+(?:\*|[A-Za-z_][A-Za-z0-9_.]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_.]*)*)\s+FROM\s+[A-Za-z_][A-Za-z0-9_]*"
    r"|\bINSERT\s+INTO\b"
    r"|\bUPDATE\s+[A-Za-z_][A-Za-z0-9_]*\s+SET\b"
    r"|\bDELETE\s+FROM\b"
    r"|\bCREATE\s+TABLE\b"
    r"|\bsqlite3?\b"
    r"|\bno\s+such\s+(?:table|column)\b"
    r"|\bconstraint\s+failed\b"
    r"|\bdatabase\s+is\s+locked\b"
    r"|\bdisk\s+i/o\s+error\b"
    r"|Traceback\s+\(most\s+recent\s+call\s+last\)"
    r"|\bFile\s+\"[^\"]+\",\s+line\s+\d+"
    r"|/(?:Users|home|var|tmp|private|etc|opt|Volumes|Library|usr)/[^\s]+"
    r"|[A-Za-z]:\\[^\s]+"
    r"|\bBearer\s+[A-Za-z0-9._\-+/=]+"
    r"|\b(?:api[_-]?key|token|authorization|password|secret)\s*[:=]\s*[^\s,;]+"
    r")"
)
_WORD_RE = re.compile(r"\S+")


class WritingServiceClosedError(RuntimeError):
    """Raised when an operation is attempted after :meth:`WritingViewService.aclose`."""


def _count_words(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def _strip_controls(text: str, *, preserve_newlines: bool = False) -> str:
    """Remove C0/DEL/C1 control characters (preserving ``\\n`` when requested)."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\r":
            if not preserve_newlines:
                out.append(" ")
            continue
        if ch == "\n":
            out.append("\n" if preserve_newlines else " ")
            continue
        if ch == "\t":
            out.append("\t" if preserve_newlines else " ")
            continue
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            continue
        out.append(ch)
    return "".join(out)


def _truncate_utf8(value: str, max_bytes: int) -> str:
    raw = str(value or "")
    encoded = raw.encode("utf-8")
    if len(encoded) <= max_bytes:
        return raw
    if max_bytes <= 0:
        return ""
    if max_bytes < 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    # Reserve 3 UTF-8 bytes for the trailing ellipsis '…' (U+2026 = \xe2\x80\xa6).
    cut = encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip()
    return cut + "…"


def _clean_single_line(value: Any, max_bytes: int = _MAX_TEXT_BYTES) -> str:
    text = _strip_controls(str(value or ""), preserve_newlines=False).strip()
    return _truncate_utf8(text, max_bytes)


def _clean_multiline(value: Any, max_bytes: int = _MAX_BODY_BYTES) -> str:
    text = _strip_controls(str(value or ""), preserve_newlines=True)
    return _truncate_utf8(text, max_bytes)


def _sanitize_error(exc: BaseException, *, fallback: str) -> str:
    if isinstance(exc, sqlite3.Error):
        return fallback
    raw = _clean_single_line(str(exc), max_bytes=240)
    if not raw or _SQL_INTERNAL_RE.search(raw):
        return fallback
    return raw


def _coerce_nonneg_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return min(_MAX_COUNT, max(0, parsed))


def _coerce_pos_int(value: Any, default: int = 1) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return min(_MAX_COUNT, max(1, parsed))


def _validate_expected_version(value: Any) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > _MAX_COUNT:
        return None, "expected_version must be a positive integer."
    return value, None


def _normalize_status(value: Any, *, default: str = "draft") -> str:
    raw = str(value or "").strip().lower()
    if raw in WRITING_MUTABLE_STATUSES:
        return raw
    return default


def _entity_kind_from_record_type(record_type: Any) -> str:
    raw = str(record_type or "").strip().lower()
    mapping = {
        "writing_project": "project",
        "writing_manuscript": "manuscript",
        "writing_chapter": "chapter",
        "writing_scene": "scene",
        "project": "project",
        "manuscript": "manuscript",
        "chapter": "chapter",
        "scene": "scene",
    }
    return mapping.get(raw, "scene")


@dataclass(frozen=True)
class WritingProjectSummaryView:
    project_id: str
    title: str
    subtitle: str = ""
    author: str = ""
    genre: str = ""
    status: str = "draft"
    word_count: int = 0
    target_word_count: int = 0
    version: int = 1
    source: str = "local"


@dataclass(frozen=True)
class WritingOutlineRowView:
    row_id: str
    kind: str
    entity_id: str
    parent_id: str = ""
    title: str = ""
    status: str = "draft"
    word_count: int = 0
    depth: int = 0
    version: int = 1
    is_active: bool = False


@dataclass(frozen=True)
class WritingSceneDetailView:
    scene_id: str
    project_id: str
    chapter_id: str = ""
    manuscript_id: str = ""
    title: str = ""
    synopsis: str = ""
    status: str = "draft"
    body_markdown: str = ""
    word_count: int = 0
    version: int = 1
    content_markdown_fidelity: str = "exact"
    updated_at: str = ""


@dataclass(frozen=True)
class WritingVersionRowView:
    version_id: str
    entity_kind: str
    entity_id: str
    version_number: int
    label: str = ""
    word_count: int = 0
    created_at: str = ""


@dataclass(frozen=True)
class WritingTrashRowView:
    trash_id: str
    entity_kind: str
    entity_id: str
    project_id: str
    title: str
    deleted_at: str = ""


@dataclass(frozen=True)
class WritingBibleRowView:
    entry_id: str
    kind: str
    name: str
    summary: str = ""
    status: str = ""
    version: int = 1


@dataclass(frozen=True)
class WritingCapabilityNoticeView:
    operation_id: str
    reason_code: str
    user_message: str


@dataclass(frozen=True)
class WritingCapabilitiesView:
    backend: str = "local"
    can_switch_backend: bool = False
    server_configured: bool = False
    supports_direct_manuscript_scenes: bool = True
    supports_versions: bool = True
    supports_trash_restore: bool = True
    supports_story_bible: bool = True
    notices: tuple[WritingCapabilityNoticeView, ...] = ()


@dataclass(frozen=True)
class WritingOverviewView:
    project_count: int = 0
    manuscript_count: int = 0
    chapter_count: int = 0
    scene_count: int = 0
    total_words: int = 0
    target_words: int = 0
    version_count: int = 0
    trash_count: int = 0
    bible_count: int = 0


@dataclass(frozen=True)
class WritingViewSnapshot:
    revision: int
    backend: str
    mode: str
    section: str
    filter_query: str
    status_filter: str
    selected_project_id: str
    selected_scene_id: str
    selected_outline_row_id: str
    selected_version_number: int | None
    selected_trash_id: str
    selected_bible_kind: str
    selected_bible_id: str
    projects: tuple[WritingProjectSummaryView, ...] = ()
    outline: tuple[WritingOutlineRowView, ...] = ()
    active_scene: WritingSceneDetailView | None = None
    versions: tuple[WritingVersionRowView, ...] = ()
    trash: tuple[WritingTrashRowView, ...] = ()
    bible_entries: tuple[WritingBibleRowView, ...] = ()
    overview: WritingOverviewView = field(default_factory=WritingOverviewView)
    capabilities: WritingCapabilitiesView = field(
        default_factory=WritingCapabilitiesView
    )
    header_line: str = ""
    status_line: str = ""
    warnings: tuple[str, ...] = ()
    error_message: str = ""


@dataclass(frozen=True)
class WritingCommandResult:
    action: str
    accepted: bool
    revision: int
    snapshot: WritingViewSnapshot | None = None
    reason: str | None = None


@dataclass(frozen=True)
class WritingChangeNotification:
    revision: int
    backend: str
    mode: str
    section: str
    selected_project_id: str
    selected_scene_id: str
    scene_count: int
    total_words: int


class WritingViewService:
    """App-free host service for the Writing (``F10``) destination."""

    def __init__(
        self,
        scope_service: WritingScopeService,
        *,
        backend: str = "local",
        mode: str = "workbench",
        section: str = "outline",
        server_configured: bool | None = None,
        owns_service: bool = False,
    ) -> None:
        if backend not in WRITING_BACKENDS:
            raise ValueError(f"Unsupported writing backend: {backend!r}")
        if mode not in WRITING_MODES:
            raise ValueError(f"Unsupported writing mode: {mode!r}")
        if section not in WRITING_SECTIONS:
            raise ValueError(f"Unsupported writing section: {section!r}")

        self._scope = scope_service
        self._owns_service = bool(owns_service)
        self._server_configured = (
            bool(server_configured)
            if server_configured is not None
            else scope_service.server_service is not None
        )
        self._backend: str = (
            backend
            if (backend == "local" or (self._server_configured and scope_service.server_service is not None))
            else "local"
        )
        self._mode: str = mode
        self._section: str = section
        self._filter_query: str = ""
        self._status_filter: str = "all"
        self._selected_project_id: str = ""
        self._selected_scene_id: str = ""
        self._selected_outline_row_id: str = ""
        self._selected_version_number: int | None = None
        self._selected_trash_id: str = ""
        self._selected_bible_kind: str = "character"
        self._selected_bible_id: str = ""
        self._revision: int = 0
        self._closed: bool = False
        self._lock = asyncio.Lock()
        self._subscribers: list[Callable[[WritingChangeNotification], None]] = []
        self._last_snapshot: WritingViewSnapshot | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def revision(self) -> int:
        return self._revision

    def subscribe(
        self, callback: Callable[[WritingChangeNotification], None]
    ) -> Callable[[], None]:
        """Register a push subscriber; returns an idempotent unsubscribe closure."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._subscribers.remove(callback)

        return _unsubscribe

    def _emit_changed(self, snap: WritingViewSnapshot) -> None:
        notification = WritingChangeNotification(
            revision=snap.revision,
            backend=snap.backend,
            mode=snap.mode,
            section=snap.section,
            selected_project_id=snap.selected_project_id,
            selected_scene_id=snap.selected_scene_id,
            scene_count=snap.overview.scene_count,
            total_words=snap.overview.total_words,
        )
        for callback in list(self._subscribers):
            with contextlib.suppress(Exception):
                callback(notification)

    def _ensure_open(self) -> None:
        if self._closed:
            raise WritingServiceClosedError("WritingViewService has been closed.")

    def _can_switch_backend(self) -> bool:
        return bool(
            self._scope.local_service is not None
            and self._server_configured
            and self._scope.server_service is not None
        )

    def _current_mode_enum(self) -> WritingBackend:
        return (
            WritingBackend.SERVER
            if self._backend == "server"
            else WritingBackend.LOCAL
        )

    def _build_capabilities(self) -> WritingCapabilitiesView:
        mode_enum = self._current_mode_enum()
        raw_notices: list[dict[str, Any]] = []
        try:
            raw_notices = list(
                self._scope.list_unsupported_capabilities(mode=mode_enum)
            )
        except Exception:  # noqa: BLE001
            raw_notices = []
        notices = tuple(
            WritingCapabilityNoticeView(
                operation_id=_clean_single_line(item.get("operation_id"), 128)
                or "writing.capability",
                reason_code=_clean_single_line(item.get("reason_code"), 64)
                or "unsupported",
                user_message=_clean_single_line(item.get("user_message"), 256)
                or "Operation unavailable in this backend.",
            )
            for item in raw_notices[:_MAX_CAPABILITY_NOTICES]
            if isinstance(item, Mapping)
        )
        unsupported_ops = {n.operation_id for n in notices}
        is_server = self._backend == "server"
        supports_direct = self._capability_supported(
            action="create",
            entity_kind="scene",
            parent_kind="manuscript",
            default=(
                "writing.scenes.direct_manuscript_level.server" not in unsupported_ops
                if is_server
                else True
            ),
        )
        supports_versions = self._capability_supported(
            action="list",
            entity_kind="version",
            default=not is_server
            or callable(getattr(self._scope.server_service, "list_versions", None)),
        )
        supports_trash = self._capability_supported(
            action="restore",
            entity_kind="trash",
            default=not is_server
            or callable(getattr(self._scope.server_service, "restore_trash", None)),
        )
        supports_bible = not is_server or (
            self._scope.server_service is not None
            and callable(getattr(self._scope.server_service, "list_characters", None))
        )
        return WritingCapabilitiesView(
            backend=self._backend,
            can_switch_backend=self._can_switch_backend(),
            server_configured=self._server_configured,
            supports_direct_manuscript_scenes=supports_direct,
            supports_versions=supports_versions,
            supports_trash_restore=supports_trash,
            supports_story_bible=supports_bible,
            notices=notices,
        )

    def _capability_supported(
        self,
        *,
        action: str,
        entity_kind: str,
        parent_kind: str | None = None,
        default: bool,
    ) -> bool:
        try:
            cap = self._scope.get_capability(
                mode=self._current_mode_enum(),
                action=action,
                entity_kind=entity_kind,
                parent_kind=parent_kind,
            )
        except Exception:  # noqa: BLE001
            return default
        if hasattr(cap, "supported"):
            return bool(cap.supported)
        if isinstance(cap, Mapping) and "supported" in cap:
            return bool(cap["supported"])
        return default

    async def get_snapshot(
        self, *, force_refresh: bool = False
    ) -> WritingViewSnapshot:
        """Return the current immutable Writing view snapshot."""
        async with self._lock:
            self._ensure_open()
            if not force_refresh and self._last_snapshot is not None:
                return self._last_snapshot
            snap = await self._refresh_locked(
                bump_revision=force_refresh or self._revision == 0
            )
            return snap

    async def _refresh_locked(
        self, *, bump_revision: bool = False
    ) -> WritingViewSnapshot:
        if bump_revision or self._revision == 0:
            self._revision += 1
        mode_enum = self._current_mode_enum()
        warnings: list[str] = []
        error_message = ""
        capabilities = self._build_capabilities()

        # 1. Projects
        projects_raw: list[dict[str, Any]] = []
        try:
            projects_raw = list(
                await self._scope.list_projects(mode=mode_enum, limit=_MAX_PROJECTS)
            )
        except Exception as exc:  # noqa: BLE001
            error_message = _sanitize_error(
                exc, fallback="Failed to load writing projects."
            )

        projects = tuple(
            WritingProjectSummaryView(
                project_id=_clean_single_line(p.get("id"), 160),
                title=_clean_single_line(p.get("title"), 256) or "Untitled Project",
                subtitle=_clean_single_line(p.get("subtitle"), 256),
                author=_clean_single_line(p.get("author"), 160),
                genre=_clean_single_line(p.get("genre"), 128),
                status=_normalize_status(p.get("status")),
                word_count=_coerce_nonneg_int(p.get("word_count"), 0),
                target_word_count=_coerce_nonneg_int(p.get("target_word_count"), 0),
                version=_coerce_pos_int(p.get("version"), 1),
                source=(
                    raw_src
                    if (raw_src := _clean_single_line(p.get("source"), 32).lower())
                    in WRITING_BACKENDS
                    else self._backend
                ),
            )
            for p in projects_raw[:_MAX_PROJECTS]
            if isinstance(p, Mapping) and str(p.get("id") or "").strip()
        )

        project_ids = {p.project_id for p in projects}
        if self._selected_project_id not in project_ids:
            self._selected_project_id = projects[0].project_id if projects else ""
            self._selected_scene_id = ""
            self._selected_outline_row_id = ""
            self._selected_version_number = None
            self._selected_bible_id = ""

        selected_project = next(
            (p for p in projects if p.project_id == self._selected_project_id), None
        )

        # 2. Structure & flattened outline for active project
        manuscript_count = 0
        chapter_count = 0
        scene_count = 0
        total_words = 0
        all_outline_rows: list[WritingOutlineRowView] = []
        scene_ids_in_order: list[str] = []

        if self._selected_project_id:
            try:
                structure = await self._scope.get_structure(
                    mode=mode_enum, project_id=self._selected_project_id
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    _sanitize_error(
                        exc, fallback="Failed to load project outline structure."
                    )
                )
                structure = {}

            manuscripts = list(structure.get("manuscripts") or ())
            unassigned = list(structure.get("unassigned_chapters") or ())

            for ms in manuscripts:
                if not isinstance(ms, Mapping):
                    continue
                ms_id = _clean_single_line(ms.get("id"), 160)
                if not ms_id:
                    continue
                manuscript_count += 1
                all_outline_rows.append(
                    WritingOutlineRowView(
                        row_id=f"manuscript:{ms_id}",
                        kind="manuscript",
                        entity_id=ms_id,
                        parent_id=self._selected_project_id,
                        title=_clean_single_line(ms.get("title"), 256)
                        or "Untitled Part",
                        status=_normalize_status(ms.get("status")),
                        word_count=_coerce_nonneg_int(ms.get("word_count"), 0),
                        depth=0,
                        version=_coerce_pos_int(ms.get("version"), 1),
                    )
                )
                for direct_scene in list(ms.get("scenes") or ()):
                    if not isinstance(direct_scene, Mapping):
                        continue
                    sc_id = _clean_single_line(direct_scene.get("id"), 160)
                    if not sc_id:
                        continue
                    sc_words = _coerce_nonneg_int(direct_scene.get("word_count"), 0)
                    scene_count += 1
                    total_words += sc_words
                    scene_ids_in_order.append(sc_id)
                    all_outline_rows.append(
                        WritingOutlineRowView(
                            row_id=f"scene:{sc_id}",
                            kind="scene",
                            entity_id=sc_id,
                            parent_id=ms_id,
                            title=_clean_single_line(direct_scene.get("title"), 256)
                            or "Untitled Scene",
                            status=_normalize_status(direct_scene.get("status")),
                            word_count=sc_words,
                            depth=1,
                            version=_coerce_pos_int(direct_scene.get("version"), 1),
                        )
                    )
                for ch in list(ms.get("chapters") or ()):
                    if not isinstance(ch, Mapping):
                        continue
                    ch_id = _clean_single_line(ch.get("id"), 160)
                    if not ch_id:
                        continue
                    chapter_count += 1
                    all_outline_rows.append(
                        WritingOutlineRowView(
                            row_id=f"chapter:{ch_id}",
                            kind="chapter",
                            entity_id=ch_id,
                            parent_id=ms_id,
                            title=_clean_single_line(ch.get("title"), 256)
                            or "Untitled Chapter",
                            status=_normalize_status(ch.get("status")),
                            word_count=_coerce_nonneg_int(ch.get("word_count"), 0),
                            depth=1,
                            version=_coerce_pos_int(ch.get("version"), 1),
                        )
                    )
                    for sc in list(ch.get("scenes") or ()):
                        if not isinstance(sc, Mapping):
                            continue
                        sc_id = _clean_single_line(sc.get("id"), 160)
                        if not sc_id:
                            continue
                        sc_words = _coerce_nonneg_int(sc.get("word_count"), 0)
                        scene_count += 1
                        total_words += sc_words
                        scene_ids_in_order.append(sc_id)
                        all_outline_rows.append(
                            WritingOutlineRowView(
                                row_id=f"scene:{sc_id}",
                                kind="scene",
                                entity_id=sc_id,
                                parent_id=ch_id,
                                title=_clean_single_line(sc.get("title"), 256)
                                or "Untitled Scene",
                                status=_normalize_status(sc.get("status")),
                                word_count=sc_words,
                                depth=2,
                                version=_coerce_pos_int(sc.get("version"), 1),
                            )
                        )

            if unassigned:
                all_outline_rows.append(
                    WritingOutlineRowView(
                        row_id=f"unassigned:{self._selected_project_id}",
                        kind="unassigned_chapters",
                        entity_id=self._selected_project_id,
                        parent_id=self._selected_project_id,
                        title="Unassigned Chapters",
                        status="draft",
                        word_count=0,
                        depth=0,
                        version=1,
                    )
                )
                for ch in unassigned:
                    if not isinstance(ch, Mapping):
                        continue
                    ch_id = _clean_single_line(ch.get("id"), 160)
                    if not ch_id:
                        continue
                    chapter_count += 1
                    all_outline_rows.append(
                        WritingOutlineRowView(
                            row_id=f"chapter:{ch_id}",
                            kind="chapter",
                            entity_id=ch_id,
                            parent_id=self._selected_project_id,
                            title=_clean_single_line(ch.get("title"), 256)
                            or "Untitled Chapter",
                            status=_normalize_status(ch.get("status")),
                            word_count=_coerce_nonneg_int(ch.get("word_count"), 0),
                            depth=1,
                            version=_coerce_pos_int(ch.get("version"), 1),
                        )
                    )
                    for sc in list(ch.get("scenes") or ()):
                        if not isinstance(sc, Mapping):
                            continue
                        sc_id = _clean_single_line(sc.get("id"), 160)
                        if not sc_id:
                            continue
                        sc_words = _coerce_nonneg_int(sc.get("word_count"), 0)
                        scene_count += 1
                        total_words += sc_words
                        scene_ids_in_order.append(sc_id)
                        all_outline_rows.append(
                            WritingOutlineRowView(
                                row_id=f"scene:{sc_id}",
                                kind="scene",
                                entity_id=sc_id,
                                parent_id=ch_id,
                                title=_clean_single_line(sc.get("title"), 256)
                                or "Untitled Scene",
                                status=_normalize_status(sc.get("status")),
                                word_count=sc_words,
                                depth=2,
                                version=_coerce_pos_int(sc.get("version"), 1),
                            )
                        )

        # Apply query & status filters to outline rows
        query_lower = self._filter_query.strip().lower()
        filtered_outline: list[WritingOutlineRowView] = []
        for row in all_outline_rows:
            if (
                self._status_filter != "all"
                and row.kind == "scene"
                and row.status != self._status_filter
            ):
                continue
            if query_lower and query_lower not in row.title.lower():
                continue
            filtered_outline.append(row)
        filtered_outline = filtered_outline[:_MAX_OUTLINE_ROWS]

        # Reconcile selected scene & outline row in lockstep with visible filtered rows
        filtered_scene_ids = [
            r.entity_id for r in filtered_outline if r.kind == "scene"
        ]
        filter_active = bool(query_lower or self._status_filter != "all")
        if filter_active:
            if self._selected_scene_id not in set(filtered_scene_ids):
                self._selected_scene_id = (
                    filtered_scene_ids[0] if filtered_scene_ids else ""
                )
        elif self._selected_scene_id not in set(scene_ids_in_order):
            self._selected_scene_id = (
                scene_ids_in_order[0] if scene_ids_in_order else ""
            )

        outline_row_ids = {r.row_id for r in filtered_outline}
        if self._selected_outline_row_id not in outline_row_ids:
            preferred_scene_row = (
                f"scene:{self._selected_scene_id}" if self._selected_scene_id else ""
            )
            if preferred_scene_row in outline_row_ids:
                self._selected_outline_row_id = preferred_scene_row
            elif filtered_outline:
                self._selected_outline_row_id = filtered_outline[0].row_id
                if filtered_outline[0].kind == "scene":
                    self._selected_scene_id = filtered_outline[0].entity_id
            else:
                self._selected_outline_row_id = ""

        outline_tuple = tuple(
            WritingOutlineRowView(
                row_id=r.row_id,
                kind=r.kind,
                entity_id=r.entity_id,
                parent_id=r.parent_id,
                title=r.title,
                status=r.status,
                word_count=r.word_count,
                depth=r.depth,
                version=r.version,
                is_active=(
                    r.kind == "scene" and r.entity_id == self._selected_scene_id
                ),
            )
            for r in filtered_outline
        )

        # 3. Hydrate active scene prose
        active_scene: WritingSceneDetailView | None = None
        if self._selected_scene_id:
            try:
                raw_scene = await self._scope.get_scene(
                    mode=mode_enum, scene_id=self._selected_scene_id
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    _sanitize_error(exc, fallback="Failed to load active scene.")
                )
                raw_scene = None
            if isinstance(raw_scene, Mapping):
                body = _clean_multiline(
                    raw_scene.get("content_markdown")
                    or raw_scene.get("body_markdown")
                    or "",
                    _MAX_BODY_BYTES,
                )
                active_scene = WritingSceneDetailView(
                    scene_id=_clean_single_line(raw_scene.get("id"), 160)
                    or self._selected_scene_id,
                    project_id=_clean_single_line(raw_scene.get("project_id"), 160)
                    or self._selected_project_id,
                    chapter_id=_clean_single_line(raw_scene.get("chapter_id"), 160),
                    manuscript_id=_clean_single_line(
                        raw_scene.get("manuscript_id"), 160
                    ),
                    title=_clean_single_line(raw_scene.get("title"), 256)
                    or "Untitled Scene",
                    synopsis=_clean_single_line(raw_scene.get("synopsis"), 512),
                    status=_normalize_status(raw_scene.get("status")),
                    body_markdown=body,
                    word_count=_coerce_nonneg_int(
                        raw_scene.get("word_count"), _count_words(body)
                    ),
                    version=_coerce_pos_int(raw_scene.get("version"), 1),
                    content_markdown_fidelity=_clean_single_line(
                        raw_scene.get("content_markdown_fidelity"), 32
                    )
                    or "exact",
                    updated_at=_clean_single_line(
                        raw_scene.get("last_modified") or raw_scene.get("updated_at"),
                        64,
                    ),
                )

        # 4. Version history for active scene
        versions_list: list[WritingVersionRowView] = []
        if self._selected_scene_id and capabilities.supports_versions:
            try:
                raw_versions = list(
                    await self._scope.list_versions(
                        mode=mode_enum,
                        entity_type="scene",
                        entity_id=self._selected_scene_id,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    _sanitize_error(exc, fallback="Failed to load version history.")
                )
                raw_versions = []
            for v in raw_versions:
                if not isinstance(v, Mapping):
                    continue
                vnum = _coerce_pos_int(v.get("version_number"), 1)
                v_label = _clean_single_line(v.get("label"), 160)
                if (
                    query_lower
                    and query_lower not in v_label.lower()
                    and query_lower not in f"v{vnum}"
                ):
                    continue
                v_payload_raw = v.get("payload")
                v_payload: Mapping[str, Any] = (
                    v_payload_raw if isinstance(v_payload_raw, Mapping) else {}
                )
                body_snap = str(
                    v.get("content_markdown")
                    or v.get("body_markdown")
                    or v_payload.get("content_markdown")
                    or v_payload.get("body_markdown")
                    or ""
                )
                raw_wc = (
                    v.get("word_count")
                    if v.get("word_count") is not None
                    else v_payload.get("word_count")
                )
                versions_list.append(
                    WritingVersionRowView(
                        version_id=_clean_single_line(v.get("id"), 160)
                        or f"v{vnum}",
                        entity_kind="scene",
                        entity_id=self._selected_scene_id,
                        version_number=vnum,
                        label=v_label,
                        word_count=_coerce_nonneg_int(
                            raw_wc, _count_words(body_snap)
                        ),
                        created_at=_clean_single_line(v.get("created_at"), 64),
                    )
                )
                if len(versions_list) >= _MAX_VERSIONS:
                    break
        versions_tuple = tuple(versions_list)
        valid_vnums = {v.version_number for v in versions_tuple}
        if self._selected_version_number not in valid_vnums:
            self._selected_version_number = (
                versions_tuple[0].version_number if versions_tuple else None
            )

        # 5. Trash entries
        trash_list: list[WritingTrashRowView] = []
        if capabilities.supports_trash_restore:
            try:
                raw_trash = list(await self._scope.list_trash(mode=mode_enum))
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    _sanitize_error(exc, fallback="Failed to load trash entries.")
                )
                raw_trash = []
            for t in raw_trash:
                if not isinstance(t, Mapping):
                    continue
                ent_id = _clean_single_line(t.get("id"), 160)
                if not ent_id:
                    continue
                ent_kind = _entity_kind_from_record_type(
                    t.get("record_type") or t.get("entity_type") or t.get("entity_kind")
                )
                title = _clean_single_line(t.get("title"), 256) or "Deleted Item"
                if query_lower and query_lower not in title.lower():
                    continue
                trash_list.append(
                    WritingTrashRowView(
                        trash_id=f"{ent_kind}:{ent_id}",
                        entity_kind=ent_kind,
                        entity_id=ent_id,
                        project_id=_clean_single_line(t.get("project_id"), 160)
                        or (ent_id if ent_kind == "project" else ""),
                        title=title,
                        deleted_at=_clean_single_line(
                            t.get("last_modified") or t.get("deleted_at"), 64
                        ),
                    )
                )
                if len(trash_list) >= _MAX_TRASH:
                    break
        trash_tuple = tuple(trash_list)
        valid_trash_ids = {t.trash_id for t in trash_tuple}
        if self._selected_trash_id not in valid_trash_ids:
            self._selected_trash_id = (
                trash_tuple[0].trash_id if trash_tuple else ""
            )

        # 6. Story Bible entries for selected project + selected_bible_kind
        bible_list: list[WritingBibleRowView] = []
        if self._selected_project_id and capabilities.supports_story_bible:
            try:
                raw_bible = await self._list_bible_raw(
                    mode_enum, self._selected_project_id, self._selected_bible_kind
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    _sanitize_error(exc, fallback="Failed to load Story Bible entries.")
                )
                raw_bible = []
            for b in raw_bible:
                if not isinstance(b, Mapping):
                    continue
                entry_id = _clean_single_line(b.get("id"), 160)
                if not entry_id:
                    continue
                name = (
                    _clean_single_line(b.get("name") or b.get("title"), 256)
                    or "Untitled Entry"
                )
                summary = _clean_single_line(
                    b.get("description")
                    or b.get("notes")
                    or b.get("arc_summary")
                    or b.get("backstory")
                    or b.get("role")
                    or "",
                    512,
                )
                status = _clean_single_line(
                    b.get("status") or b.get("role") or b.get("kind") or "", 64
                )
                if (
                    query_lower
                    and query_lower not in name.lower()
                    and query_lower not in summary.lower()
                ):
                    continue
                bible_list.append(
                    WritingBibleRowView(
                        entry_id=entry_id,
                        kind=self._selected_bible_kind,
                        name=name,
                        summary=summary,
                        status=status,
                        version=_coerce_pos_int(b.get("version"), 1),
                    )
                )
                if len(bible_list) >= _MAX_BIBLE_ENTRIES:
                    break
        bible_tuple = tuple(bible_list)
        valid_bible_ids = {b.entry_id for b in bible_tuple}
        if self._selected_bible_id not in valid_bible_ids:
            self._selected_bible_id = (
                bible_tuple[0].entry_id if bible_tuple else ""
            )

        total_words = min(_MAX_COUNT, total_words)
        target_words = selected_project.target_word_count if selected_project else 0
        overview = WritingOverviewView(
            project_count=len(projects),
            manuscript_count=manuscript_count,
            chapter_count=chapter_count,
            scene_count=scene_count,
            total_words=total_words,
            target_words=target_words,
            version_count=len(versions_tuple),
            trash_count=len(trash_tuple),
            bible_count=len(bible_tuple),
        )

        proj_label = selected_project.title if selected_project else "No Project"
        header_line = _clean_single_line(
            f"Writing [{self._backend} · {self._mode}] — {proj_label} ({total_words:,} words)",
            256,
        )
        scene_label = (
            f"{active_scene.title} (v{active_scene.version}, {active_scene.word_count:,}w)"
            if active_scene is not None
            else "No scene selected"
        )
        status_line = _clean_single_line(
            f"Section: {self._section} · {scene_label} · {scene_count} scenes",
            256,
        )

        snap = WritingViewSnapshot(
            revision=self._revision,
            backend=self._backend,
            mode=self._mode,
            section=self._section,
            filter_query=self._filter_query,
            status_filter=self._status_filter,
            selected_project_id=self._selected_project_id,
            selected_scene_id=self._selected_scene_id,
            selected_outline_row_id=self._selected_outline_row_id,
            selected_version_number=self._selected_version_number,
            selected_trash_id=self._selected_trash_id,
            selected_bible_kind=self._selected_bible_kind,
            selected_bible_id=self._selected_bible_id,
            projects=projects,
            outline=outline_tuple,
            active_scene=active_scene,
            versions=versions_tuple,
            trash=trash_tuple,
            bible_entries=bible_tuple,
            overview=overview,
            capabilities=capabilities,
            header_line=header_line,
            status_line=status_line,
            warnings=tuple(warnings[:_MAX_WARNINGS]),
            error_message=error_message,
        )
        self._last_snapshot = snap
        return snap

    async def _list_bible_raw(
        self, mode_enum: WritingBackend, project_id: str, kind: str
    ) -> list[dict[str, Any]]:
        if kind == "character":
            return list(
                await self._scope.list_characters(mode=mode_enum, project_id=project_id)
            )
        if kind == "world_info":
            return list(
                await self._scope.list_world_info(mode=mode_enum, project_id=project_id)
            )
        if kind == "plot_line":
            return list(
                await self._scope.list_plot_lines(mode=mode_enum, project_id=project_id)
            )
        if kind == "plot_hole":
            return list(
                await self._scope.list_plot_holes(mode=mode_enum, project_id=project_id)
            )
        return []

    async def _dispatch_command(
        self, action: str, **kwargs: Any
    ) -> WritingCommandResult:
        """Internal serialized command execution with monotonic revision + notifications."""
        async with self._lock:
            self._ensure_open()
            if self._last_snapshot is None:
                await self._refresh_locked(bump_revision=False)

            try:
                reason = await self._execute_action_locked(action, **kwargs)
            except WritingServiceClosedError:
                raise
            except Exception as exc:  # noqa: BLE001
                safe = _sanitize_error(exc, fallback=f"Writing action '{action}' failed.")
                return WritingCommandResult(
                    action=action,
                    accepted=False,
                    revision=self._revision,
                    snapshot=self._last_snapshot,
                    reason=safe,
                )

            if reason is not None:
                return WritingCommandResult(
                    action=action,
                    accepted=False,
                    revision=self._revision,
                    snapshot=self._last_snapshot,
                    reason=reason,
                )

            snap = await self._refresh_locked(bump_revision=True)
            self._emit_changed(snap)
            return WritingCommandResult(
                action=action,
                accepted=True,
                revision=snap.revision,
                snapshot=snap,
                reason=None,
            )

    async def _execute_action_locked(self, action: str, **kwargs: Any) -> str | None:
        mode_enum = self._current_mode_enum()

        if action == "refresh":
            return None

        if action == "set_section":
            section = str(kwargs.get("section") or "").strip().lower()
            if section not in WRITING_SECTIONS:
                return f"Unknown writing section: {section!r}"
            self._section = section
            return None

        if action == "set_mode":
            mode = str(kwargs.get("mode") or "").strip().lower()
            if mode not in WRITING_MODES:
                return f"Unknown writing mode: {mode!r}"
            self._mode = mode
            return None

        if action == "switch_backend":
            backend = str(kwargs.get("backend") or "").strip().lower()
            if backend not in WRITING_BACKENDS:
                return f"Unknown writing backend: {backend!r}"
            if backend == "server" and not (
                self._server_configured and self._scope.server_service is not None
            ):
                return "Server writing backend is not configured."
            if backend == "local" and self._scope.local_service is None:
                return "Local writing backend is unavailable."
            if backend != self._backend:
                self._backend = backend
                self._selected_project_id = ""
                self._selected_scene_id = ""
                self._selected_outline_row_id = ""
                self._selected_version_number = None
                self._selected_trash_id = ""
                self._selected_bible_id = ""
            return None

        if action == "set_filter":
            query = kwargs.get("query")
            status_filter = kwargs.get("status_filter")
            if query is not None:
                self._filter_query = _clean_single_line(query, _MAX_QUERY_BYTES)
            if status_filter is not None:
                norm_status = str(status_filter).strip().lower()
                if norm_status not in WRITING_STATUS_FILTERS:
                    return f"Invalid status filter: {norm_status!r}"
                self._status_filter = norm_status
            return None

        if action == "clear_filters":
            self._filter_query = ""
            self._status_filter = "all"
            return None

        if action == "select_project":
            project_id = str(kwargs.get("project_id") or "").strip()
            snap = self._last_snapshot
            if not project_id or snap is None or not any(
                p.project_id == project_id for p in snap.projects
            ):
                return "Requested project was not found."
            if project_id != self._selected_project_id:
                self._selected_project_id = project_id
                self._selected_scene_id = ""
                self._selected_outline_row_id = ""
                self._selected_version_number = None
                self._selected_bible_id = ""
            return None

        if action == "select_outline_row":
            row_id = str(kwargs.get("row_id") or "").strip()
            snap = self._last_snapshot
            if snap is None:
                return "No outline loaded."
            row = next((r for r in snap.outline if r.row_id == row_id), None)
            if row is None:
                return "Requested outline row was not found."
            self._selected_outline_row_id = row.row_id
            if row.kind == "scene":
                self._selected_scene_id = row.entity_id
                self._selected_version_number = None
            return None

        if action == "move_selection":
            delta = kwargs.get("delta")
            if isinstance(delta, bool) or not isinstance(delta, int) or delta == 0:
                return "Selection delta must be a non-zero integer."
            return self._move_selection_in_active_section(delta)

        if action == "select_version":
            vnum = kwargs.get("version_number")
            snap = self._last_snapshot
            if isinstance(vnum, bool) or not isinstance(vnum, int) or vnum < 1:
                return "version_number must be a positive integer."
            if snap is None or not any(v.version_number == vnum for v in snap.versions):
                return "Requested version was not found."
            self._selected_version_number = vnum
            return None

        if action == "select_trash":
            trash_id = str(kwargs.get("trash_id") or "").strip()
            snap = self._last_snapshot
            if not trash_id or snap is None or not any(
                t.trash_id == trash_id for t in snap.trash
            ):
                return "Requested trash entry was not found."
            self._selected_trash_id = trash_id
            return None

        if action == "set_bible_kind":
            kind = str(kwargs.get("bible_kind") or "").strip().lower()
            if kind not in WRITING_BIBLE_KINDS:
                return f"Unknown Story Bible kind: {kind!r}"
            if kind != self._selected_bible_kind:
                self._selected_bible_kind = kind
                self._selected_bible_id = ""
            return None

        if action == "select_bible_entry":
            entry_id = str(kwargs.get("entry_id") or "").strip()
            snap = self._last_snapshot
            if not entry_id or snap is None or not any(
                b.entry_id == entry_id for b in snap.bible_entries
            ):
                return "Requested Story Bible entry was not found."
            self._selected_bible_id = entry_id
            return None

        if action == "apply_nav_context":
            backend_changed = False
            raw_backend = kwargs.get("backend")
            if raw_backend is not None:
                norm_b = str(raw_backend).strip().lower()
                if norm_b in WRITING_BACKENDS and norm_b != self._backend:
                    if norm_b == "local" and self._scope.local_service is not None:
                        self._backend = "local"
                        backend_changed = True
                    elif (
                        norm_b == "server"
                        and self._server_configured
                        and self._scope.server_service is not None
                    ):
                        self._backend = "server"
                        backend_changed = True
            if backend_changed:
                self._selected_project_id = ""
                self._selected_scene_id = ""
                self._selected_outline_row_id = ""
                self._selected_version_number = None
                self._selected_trash_id = ""
                self._selected_bible_id = ""
            raw_mode = kwargs.get("mode")
            if raw_mode is not None:
                norm_m = str(raw_mode).strip().lower()
                if norm_m in WRITING_MODES:
                    self._mode = norm_m
            raw_section = kwargs.get("section")
            if raw_section is not None:
                norm_s = str(raw_section).strip().lower()
                if norm_s in WRITING_SECTIONS:
                    self._section = norm_s
            project_id = str(kwargs.get("project_id") or "").strip()
            if project_id and project_id != self._selected_project_id:
                self._selected_project_id = project_id
                self._selected_scene_id = ""
                self._selected_outline_row_id = ""
                self._selected_version_number = None
                self._selected_bible_id = ""
            scene_id = str(kwargs.get("scene_id") or "").strip()
            if scene_id:
                self._selected_scene_id = scene_id
                self._selected_outline_row_id = f"scene:{scene_id}"
                self._selected_version_number = None
            return None

        if action == "create_project":
            title = _clean_single_line(kwargs.get("title"), 256)
            if not title:
                return "Project title is required."
            extra: dict[str, Any] = {}
            for key in ("subtitle", "author", "genre"):
                val = _clean_single_line(kwargs.get(key), 160)
                if val:
                    extra[key] = val
            target_wc = kwargs.get("target_word_count")
            if target_wc is not None and not isinstance(target_wc, bool):
                extra["target_word_count"] = _coerce_nonneg_int(target_wc, 0)
            created = await self._scope.create_project(
                mode=mode_enum, title=title, **extra
            )
            new_id = _clean_single_line(created.get("id"), 160)
            if new_id:
                self._selected_project_id = new_id
                self._selected_scene_id = ""
                self._selected_outline_row_id = ""
            return None

        if action == "create_manuscript":
            if not self._selected_project_id:
                return "Create or select a project first."
            title = _clean_single_line(kwargs.get("title"), 256)
            if not title:
                return "Manuscript title is required."
            created = await self._scope.create_manuscript(
                mode=mode_enum, project_id=self._selected_project_id, title=title
            )
            new_id = _clean_single_line(created.get("id"), 160)
            if new_id:
                self._selected_outline_row_id = f"manuscript:{new_id}"
            return None

        if action == "create_chapter":
            if not self._selected_project_id:
                return "Create or select a project first."
            title = _clean_single_line(kwargs.get("title"), 256)
            if not title:
                return "Chapter title is required."
            manuscript_id = str(kwargs.get("manuscript_id") or "").strip() or None
            if manuscript_id is None:
                manuscript_id = self._infer_target_manuscript_id()
            created = await self._scope.create_chapter(
                mode=mode_enum,
                project_id=self._selected_project_id,
                title=title,
                manuscript_id=manuscript_id,
            )
            new_id = _clean_single_line(created.get("id"), 160)
            if new_id:
                self._selected_outline_row_id = f"chapter:{new_id}"
            return None

        if action == "create_scene":
            if not self._selected_project_id:
                return "Create or select a project first."
            title = _clean_single_line(kwargs.get("title"), 256)
            if not title:
                return "Scene title is required."
            chapter_id = str(kwargs.get("chapter_id") or "").strip() or None
            manuscript_id = str(kwargs.get("manuscript_id") or "").strip() or None
            if chapter_id is not None and manuscript_id is not None:
                return "Specify either chapter_id or manuscript_id, not both."
            if chapter_id is None and manuscript_id is None:
                chapter_id = self._infer_target_chapter_id()
            if chapter_id is None and manuscript_id is None:
                manuscript_id = self._infer_target_manuscript_id()
            if chapter_id is None and manuscript_id is None:
                return "Create a chapter or manuscript before creating a scene."
            if chapter_id is None and manuscript_id is not None:
                caps = self._build_capabilities()
                if not caps.supports_direct_manuscript_scenes:
                    return "Direct manuscript scenes are unsupported in server mode; select a chapter."
            body = _strip_controls(
                str(kwargs.get("body_markdown") or ""), preserve_newlines=True
            )
            if len(body.encode("utf-8")) > _MAX_BODY_BYTES:
                return f"Scene body exceeds {_MAX_BODY_BYTES} UTF-8 bytes."
            created = await self._scope.create_scene(
                mode=mode_enum,
                chapter_id=chapter_id,
                manuscript_id=manuscript_id,
                title=title,
                content_markdown=body,
            )
            new_id = _clean_single_line(created.get("id"), 160)
            if new_id:
                self._selected_scene_id = new_id
                self._selected_outline_row_id = f"scene:{new_id}"
                self._selected_version_number = None
            return None

        if action == "rename_entity":
            entity_kind = str(kwargs.get("entity_kind") or "").strip().lower()
            entity_id = str(kwargs.get("entity_id") or "").strip()
            title = _clean_single_line(kwargs.get("title"), 256)
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            if entity_kind not in WRITING_ENTITY_KINDS:
                return f"Unsupported entity_kind: {entity_kind!r}"
            if not entity_id:
                return "entity_id is required."
            if not title:
                return "New title is required."
            if entity_kind == "project":
                await self._scope.update_project(
                    mode=mode_enum,
                    project_id=entity_id,
                    expected_version=expected_version,
                    title=title,
                )
            elif entity_kind == "manuscript":
                await self._scope.update_manuscript(
                    mode=mode_enum,
                    manuscript_id=entity_id,
                    expected_version=expected_version,
                    title=title,
                )
            elif entity_kind == "chapter":
                await self._scope.update_chapter(
                    mode=mode_enum,
                    chapter_id=entity_id,
                    expected_version=expected_version,
                    title=title,
                )
            else:
                await self._scope.update_scene(
                    mode=mode_enum,
                    scene_id=entity_id,
                    expected_version=expected_version,
                    title=title,
                )
            return None

        if action == "delete_entity":
            entity_kind = str(kwargs.get("entity_kind") or "").strip().lower()
            entity_id = str(kwargs.get("entity_id") or "").strip()
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            if entity_kind not in WRITING_ENTITY_KINDS:
                return f"Unsupported entity_kind: {entity_kind!r}"
            if not entity_id:
                return "entity_id is required."
            if entity_kind == "project":
                ok = await self._scope.delete_project(
                    mode=mode_enum,
                    project_id=entity_id,
                    expected_version=expected_version,
                )
                if ok and entity_id == self._selected_project_id:
                    self._selected_project_id = ""
                    self._selected_scene_id = ""
                    self._selected_outline_row_id = ""
            elif entity_kind == "manuscript":
                ok = await self._scope.delete_manuscript(
                    mode=mode_enum,
                    manuscript_id=entity_id,
                    expected_version=expected_version,
                )
            elif entity_kind == "chapter":
                ok = await self._scope.delete_chapter(
                    mode=mode_enum,
                    chapter_id=entity_id,
                    expected_version=expected_version,
                )
            else:
                ok = await self._scope.delete_scene(
                    mode=mode_enum,
                    scene_id=entity_id,
                    expected_version=expected_version,
                )
                if ok and entity_id == self._selected_scene_id:
                    self._selected_scene_id = ""
                    self._selected_outline_row_id = ""
            if not ok:
                return f"Could not delete {entity_kind}."
            return None

        if action == "save_scene":
            scene_id = (
                str(kwargs.get("scene_id") or "").strip() or self._selected_scene_id
            )
            if not scene_id:
                return "No scene selected to save."
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            update_fields: dict[str, Any] = {}
            if kwargs.get("body_markdown") is not None:
                body = _strip_controls(
                    str(kwargs["body_markdown"]), preserve_newlines=True
                )
                if len(body.encode("utf-8")) > _MAX_BODY_BYTES:
                    return f"Scene body exceeds {_MAX_BODY_BYTES} UTF-8 bytes."
                update_fields["content_markdown"] = body
            if kwargs.get("title") is not None:
                title = _clean_single_line(kwargs["title"], 256)
                if not title:
                    return "Scene title cannot be empty."
                update_fields["title"] = title
            if kwargs.get("synopsis") is not None:
                update_fields["synopsis"] = _clean_single_line(
                    kwargs["synopsis"], 512
                )
            if kwargs.get("status") is not None:
                st = str(kwargs["status"]).strip().lower()
                if st not in WRITING_MUTABLE_STATUSES:
                    return f"Invalid scene status: {st!r}"
                update_fields["status"] = st
            if not update_fields:
                return "At least one scene field is required to save."
            await self._scope.update_scene(
                mode=mode_enum,
                scene_id=scene_id,
                expected_version=expected_version,
                **update_fields,
            )
            return None

        if action == "set_scene_status":
            scene_id = (
                str(kwargs.get("scene_id") or "").strip() or self._selected_scene_id
            )
            status = str(kwargs.get("status") or "").strip().lower()
            if not scene_id:
                return "No scene selected."
            if status not in WRITING_MUTABLE_STATUSES:
                return f"Invalid scene status: {status!r}"
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            await self._scope.update_scene(
                mode=mode_enum,
                scene_id=scene_id,
                expected_version=expected_version,
                status=status,
            )
            return None

        if action == "create_version":
            if not self._build_capabilities().supports_versions:
                return "Version history is unavailable in the current backend."
            scene_id = (
                str(kwargs.get("scene_id") or "").strip() or self._selected_scene_id
            )
            if not scene_id:
                return "No scene selected for versioning."
            label = _clean_single_line(kwargs.get("label"), 160) or None
            created = await self._scope.create_version(
                mode=mode_enum,
                entity_type="scene",
                entity_id=scene_id,
                label=label,
            )
            vnum = _coerce_pos_int(created.get("version_number"), 1)
            self._selected_version_number = vnum
            return None

        if action == "restore_version":
            if not self._build_capabilities().supports_versions:
                return "Version history is unavailable in the current backend."
            scene_id = (
                str(kwargs.get("scene_id") or "").strip() or self._selected_scene_id
            )
            vnum = kwargs.get("version_number")
            if vnum is None:
                vnum = self._selected_version_number
            if not scene_id:
                return "No scene selected for version restore."
            if isinstance(vnum, bool) or not isinstance(vnum, int) or vnum < 1:
                return "version_number is required."
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            await self._scope.restore_version(
                mode=mode_enum,
                entity_type="scene",
                entity_id=scene_id,
                version_number=vnum,
                expected_version=expected_version,
            )
            return None

        if action == "restore_trash":
            if not self._build_capabilities().supports_trash_restore:
                return "Trash restore is unavailable in the current backend."
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            entity_kind = str(kwargs.get("entity_kind") or "").strip().lower()
            entity_id = str(kwargs.get("entity_id") or "").strip()
            explicit_trash_id = kwargs.get("trash_id")
            if explicit_trash_id is not None:
                raw_tid = str(explicit_trash_id).strip()
                parts = raw_tid.split(":", 1)
                if len(parts) != 2 or parts[0].lower() not in WRITING_ENTITY_KINDS or not parts[1].strip():
                    return "Invalid trash_id format; expected '<entity_kind>:<entity_id>'."
                entity_kind = parts[0].lower()
                entity_id = parts[1].strip()
            elif (not entity_kind or not entity_id) and self._selected_trash_id:
                parts = self._selected_trash_id.split(":", 1)
                if len(parts) == 2:
                    entity_kind = entity_kind or parts[0]
                    entity_id = entity_id or parts[1]
            if entity_kind not in WRITING_ENTITY_KINDS or not entity_id:
                return "Select a valid trash entry to restore."
            await self._scope.restore_trash(
                mode=mode_enum,
                entity_type=entity_kind,
                entity_id=entity_id,
                expected_version=expected_version,
            )
            return None

        if action == "create_bible_entry":
            if not self._build_capabilities().supports_story_bible:
                return "Story Bible is unavailable in the current backend."
            if not self._selected_project_id:
                return "Select a project before adding a Story Bible entry."
            kind = (
                str(kwargs.get("bible_kind") or "").strip().lower()
                or self._selected_bible_kind
            )
            if kind not in WRITING_BIBLE_KINDS:
                return f"Unknown Story Bible kind: {kind!r}"
            name = _clean_single_line(kwargs.get("name"), 256)
            if not name:
                return "Story Bible entry name is required."
            summary = _clean_single_line(kwargs.get("summary"), 512)
            if kind == "character":
                created = await self._scope.create_character(
                    mode=mode_enum,
                    project_id=self._selected_project_id,
                    name=name,
                    notes=summary or None,
                )
            elif kind == "world_info":
                created = await self._scope.create_world_info(
                    mode=mode_enum,
                    project_id=self._selected_project_id,
                    kind=_clean_single_line(kwargs.get("world_kind"), 64) or "location",
                    name=name,
                    description=summary or None,
                )
            elif kind == "plot_line":
                created = await self._scope.create_plot_line(
                    mode=mode_enum,
                    project_id=self._selected_project_id,
                    title=name,
                    description=summary or None,
                )
            else:
                created = await self._scope.create_plot_hole(
                    mode=mode_enum,
                    project_id=self._selected_project_id,
                    title=name,
                    description=summary or None,
                )
            self._selected_bible_kind = kind
            new_id = _clean_single_line(created.get("id"), 160)
            if new_id:
                self._selected_bible_id = new_id
            return None

        if action == "delete_bible_entry":
            if not self._build_capabilities().supports_story_bible:
                return "Story Bible is unavailable in the current backend."
            kind = (
                str(kwargs.get("bible_kind") or "").strip().lower()
                or self._selected_bible_kind
            )
            entry_id = (
                str(kwargs.get("entry_id") or "").strip() or self._selected_bible_id
            )
            expected_version, ev_err = _validate_expected_version(
                kwargs.get("expected_version")
            )
            if ev_err is not None:
                return ev_err
            if kind not in WRITING_BIBLE_KINDS:
                return f"Unknown Story Bible kind: {kind!r}"
            if not entry_id:
                return "No Story Bible entry selected."
            if kind == "character":
                ok = await self._scope.delete_character(
                    mode=mode_enum,
                    character_id=entry_id,
                    expected_version=expected_version,
                )
            elif kind == "world_info":
                ok = await self._scope.delete_world_info(
                    mode=mode_enum,
                    item_id=entry_id,
                    expected_version=expected_version,
                )
            elif kind == "plot_line":
                ok = await self._scope.delete_plot_line(
                    mode=mode_enum,
                    plot_line_id=entry_id,
                    expected_version=expected_version,
                )
            else:
                ok = await self._scope.delete_plot_hole(
                    mode=mode_enum,
                    plot_hole_id=entry_id,
                    expected_version=expected_version,
                )
            if not ok:
                return "Could not delete Story Bible entry."
            if entry_id == self._selected_bible_id:
                self._selected_bible_id = ""
            return None

        return f"Unsupported writing action: {action!r}"

    def _infer_target_manuscript_id(self) -> str | None:
        snap = self._last_snapshot
        if snap is None:
            return None
        row = next(
            (r for r in snap.outline if r.row_id == self._selected_outline_row_id),
            None,
        )
        if row is not None:
            if row.kind == "manuscript":
                return row.entity_id
            if row.kind == "chapter" and row.parent_id and row.parent_id != self._selected_project_id:
                return row.parent_id
        first_ms = next((r.entity_id for r in snap.outline if r.kind == "manuscript"), None)
        return first_ms

    def _infer_target_chapter_id(self) -> str | None:
        snap = self._last_snapshot
        if snap is None:
            return None
        row = next(
            (r for r in snap.outline if r.row_id == self._selected_outline_row_id),
            None,
        )
        if row is not None:
            if row.kind == "chapter":
                return row.entity_id
            if row.kind == "scene" and snap.active_scene is not None and snap.active_scene.chapter_id:
                return snap.active_scene.chapter_id
        first_ch = next((r.entity_id for r in snap.outline if r.kind == "chapter"), None)
        return first_ch

    def _move_selection_in_active_section(self, delta: int) -> str | None:
        snap = self._last_snapshot
        if snap is None:
            return "No snapshot available."
        if self._section == "outline":
            rows = snap.outline
            if not rows:
                return None
            ids = [r.row_id for r in rows]
            idx = ids.index(self._selected_outline_row_id) if self._selected_outline_row_id in ids else 0
            target = rows[max(0, min(len(rows) - 1, idx + delta))]
            self._selected_outline_row_id = target.row_id
            if target.kind == "scene":
                self._selected_scene_id = target.entity_id
                self._selected_version_number = None
            return None
        if self._section == "versions":
            versions = snap.versions
            if not versions:
                return None
            nums = [v.version_number for v in versions]
            idx = nums.index(self._selected_version_number) if self._selected_version_number in nums else 0
            self._selected_version_number = nums[max(0, min(len(nums) - 1, idx + delta))]
            return None
        if self._section == "trash":
            trash = snap.trash
            if not trash:
                return None
            ids = [t.trash_id for t in trash]
            idx = ids.index(self._selected_trash_id) if self._selected_trash_id in ids else 0
            self._selected_trash_id = ids[max(0, min(len(ids) - 1, idx + delta))]
            return None
        if self._section == "story_bible":
            entries = snap.bible_entries
            if not entries:
                return None
            ids = [b.entry_id for b in entries]
            idx = ids.index(self._selected_bible_id) if self._selected_bible_id in ids else 0
            self._selected_bible_id = ids[max(0, min(len(ids) - 1, idx + delta))]
            return None
        return None

    # ------------------------------------------------------------------
    # Public command helpers
    # ------------------------------------------------------------------
    async def execute_command(
        self, action: str, **kwargs: Any
    ) -> WritingCommandResult:
        """Execute a validated Writing command action."""
        return await self._dispatch_command(action, **kwargs)

    async def aclose(self) -> None:
        """Close the service idempotently; releases owned local SQLite handles."""
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            self._subscribers.clear()
            if self._owns_service and self._scope.local_service is not None:
                close_fn = getattr(self._scope.local_service, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(close_fn)
