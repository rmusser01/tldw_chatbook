"""App-free Watchlists view service for ADR-385 Steps 1–2 and ADR-250.

Coordinates ``WatchlistScopeService``, optional ``WatchlistBundleService``,
and optional ``ClientNotificationsDB`` across all seven Watchlists sections
(``items``, ``sources``, ``runs``, ``rules``, ``notifications``, ``artifacts``,
``overview``) and both backends (``local``, ``server``) with zero Textual,
``UI``, or ``TldwCli`` imports so both Textual and external Ratatui shells
share one authoritative domain boundary.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from tldw_chatbook.Constants import (
    WATCHLISTS_NAV_CONTEXT_BACKEND,
    WATCHLISTS_NAV_CONTEXT_BRIEFING_ID,
    WATCHLISTS_NAV_CONTEXT_RUN_ID,
    WATCHLISTS_NAV_CONTEXT_SECTION,
    WATCHLISTS_NAV_CONTEXT_WATCHLIST_ID,
)
from tldw_chatbook.runtime_policy.types import PolicyDeniedError

WatchlistsSection = Literal[
    "items",
    "sources",
    "runs",
    "rules",
    "notifications",
    "artifacts",
    "overview",
]
WATCHLISTS_SECTIONS: tuple[str, ...] = (
    "items",
    "sources",
    "runs",
    "rules",
    "notifications",
    "artifacts",
    "overview",
)
WATCHLISTS_BACKENDS: tuple[str, ...] = ("local", "server")
WATCHLISTS_SCOPE_KINDS: tuple[str, ...] = (
    "all",
    "today",
    "starred",
    "unassigned",
    "watchlist",
    "source",
)
WATCHLISTS_ITEM_STATUS_FILTERS: tuple[str, ...] = (
    "all",
    "unread",
    "reviewed",
    "ingested",
    "ignored",
    "error",
)
WATCHLISTS_MUTABLE_ITEM_STATUSES: tuple[str, ...] = (
    "new",
    "reviewed",
    "ingested",
    "ignored",
)
WATCHLISTS_RULE_CONDITIONS: tuple[str, ...] = (
    "no_items",
    "error_rate_above",
    "items_below",
    "items_above",
    "run_failed",
)
WATCHLISTS_RULE_SEVERITIES: tuple[str, ...] = ("info", "warning", "error", "critical")
WATCHLISTS_SOURCE_TYPES: tuple[str, ...] = (
    "rss",
    "atom",
    "json_feed",
    "podcast",
    "url",
    "url_list",
    "sitemap",
    "api",
    "site",
    "forum",
)

_MAX_WATCHLISTS = 100
_MAX_ITEMS = 150
_MAX_SOURCES = 150
_MAX_RUNS = 100
_MAX_RULES = 100
_MAX_NOTIFICATIONS = 100
_MAX_BRIEFINGS = 50
_MAX_TAGS = 32
_MAX_WARNINGS = 32
_MAX_CAPABILITY_NOTICES = 32
_MAX_QUERY_CHARS = 256
_MAX_ERROR_CHARS = 300
_MAX_BODY_CHARS = 8192

_CANCELLABLE_RUN_STATUSES = frozenset({"queued", "pending", "running", "in_progress"})
_FAILED_RUN_STATUSES = frozenset({"failed", "error", "errored"})

_PATH_TOKEN_RE = re.compile(
    r"(?:(?:/(?:Users|home|var|tmp|private|etc|opt|mnt|Volumes|root|srv|usr|Library|System|app)/[^\s\"']+)|(?:~/[^\s\"']+)|(?:[A-Za-z]:\\[^\s\"']+))"
)
_URL_USERINFO_RE = re.compile(r"://[^\s/?#]+@")
_AUTH_TOKEN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:bearer|basic)\s+[^\s,;\"']+"
    r"|\b(?:authorization|x-api-key|api-key)\s*:\s*(?:(?:bearer|basic|token|digest)\s+)?[^\s,;\"']+"
    r"|(?:[?&]|\b)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|password|passwd|secret|client_secret)\s*=\s*[^\s&;,\"']+"
    r")"
)
_TRACEBACK_RE = re.compile(r"(?is)traceback\s*\(most recent call last\):.*")
_SQL_INTERNAL_RE = re.compile(
    r"(?i)(?:"
    r"\bsqlite3?\b"
    r"|\b(?:FOREIGN KEY|UNIQUE|NOT NULL|CHECK)\s+constraint\s+failed\b"
    r"|\bno such (?:table|column)\b"
    r"|\bSELECT\s+.+\s+FROM\s+[A-Za-z_`\"(\[]"
    r"|\bUPDATE\s+[A-Za-z_`\"\[]+\s+SET\s+"
    r"|\b(?:INSERT\s+INTO|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE|DROP\s+TABLE)\s+[A-Za-z_`\"\[]"
    r")"
)


def _strip_control_chars(text: str, *, allow_newlines: bool = False) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if allow_newlines and ch == "\n":
            out.append(ch)
        elif ch in ("\n", "\r", "\t"):
            out.append(" ")
        elif code < 0x20 or code == 0x7F or (0x80 <= code <= 0x9F):
            continue
        else:
            out.append(ch)
    return "".join(out)


def _redact_text(text: str) -> str:
    redacted = _URL_USERINFO_RE.sub("://<redacted>@", text)
    redacted = _AUTH_TOKEN_RE.sub("<redacted>", redacted)
    redacted = _PATH_TOKEN_RE.sub("<path>", redacted)
    return redacted


def _clean_line(value: Any, *, max_chars: int = 512) -> str:
    if value is None:
        return ""
    cleaned = _strip_control_chars(str(value), allow_newlines=False).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned


def _clean_body(value: Any, *, max_chars: int = _MAX_BODY_CHARS) -> str:
    if value is None:
        return ""
    cleaned = _strip_control_chars(
        str(value).replace("\r\n", "\n").replace("\r", "\n"),
        allow_newlines=True,
    )
    if len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned


def _sanitize_error_message(error: Any) -> str:
    if isinstance(error, sqlite3.Error):
        return "Storage operation failed."
    raw = str(error or "").strip()
    if not raw:
        raw = type(error).__name__ if isinstance(error, BaseException) else "Operation failed."
    tb_match = _TRACEBACK_RE.search(raw)
    if tb_match is not None:
        prefix = raw[: tb_match.start()].strip()
        raw = prefix if prefix else "Operation failed."
    if _SQL_INTERNAL_RE.search(raw):
        return "Storage operation failed."
    cleaned = _clean_line(_redact_text(raw), max_chars=_MAX_ERROR_CHARS)
    return cleaned or "Operation failed."


def _sanitize_run_error_text(value: Any, *, max_chars: int = 512) -> str:
    if value is None:
        return ""
    raw = str(value).strip()
    if not raw:
        return ""
    if _TRACEBACK_RE.search(raw) or _SQL_INTERNAL_RE.search(raw):
        return _sanitize_error_message(raw)[:max_chars]
    return _clean_line(_redact_text(raw), max_chars=max_chars)


def _validate_tags_list(raw_tags: Any) -> list[str]:
    if raw_tags is None:
        return []
    if not isinstance(raw_tags, (list, tuple)):
        raise ValueError("tags must be a list of strings.")
    cleaned_tags: list[str] = []
    for entry in raw_tags[:_MAX_TAGS]:
        if not isinstance(entry, str):
            raise ValueError("Each tag must be a string.")
        tag = _clean_line(entry, max_chars=64)
        if tag:
            cleaned_tags.append(tag)
    return cleaned_tags


class WatchlistsServiceClosedError(RuntimeError):
    """Raised when an operation is attempted on a closed ``WatchlistsViewService``."""


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_opt_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bare_id(value: Any) -> str:
    text = str(value or "").strip()
    if ":" in text:
        return text.rsplit(":", 1)[-1]
    return text


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


@dataclass(frozen=True)
class WatchlistsCapabilityNoticeView:
    operation_id: str
    source: str
    supported: bool
    reason_code: str
    user_message: str


@dataclass(frozen=True)
class WatchlistsCapabilitiesView:
    local_available: bool
    server_available: bool
    server_configured: bool
    can_switch_backend: bool
    supports_items: bool
    supports_bundles: bool
    supports_notifications: bool
    supports_briefings: bool
    create_source_types: tuple[str, ...]
    notices: tuple[WatchlistsCapabilityNoticeView, ...]


@dataclass(frozen=True)
class WatchlistsFilterStateView:
    scope_kind: str = "all"
    watchlist_id: int | None = None
    source_id: int | None = None
    item_status: str = "all"
    query: str = ""
    unread_notifications_only: bool = False


@dataclass(frozen=True)
class WatchlistBundleRowView:
    watchlist_id: int
    name: str
    description: str
    source_count: int
    unread_count: int
    is_active: bool


@dataclass(frozen=True)
class WatchlistItemRowView:
    item_id: str
    numeric_id: int | None
    source_id: int | None
    source_name: str
    title: str
    url: str
    author: str
    status: str
    is_flagged: bool
    published_at: str
    summary: str
    queued_for_briefing: bool
    alert_count: int


@dataclass(frozen=True)
class WatchlistItemDetailView:
    item_id: str
    numeric_id: int | None
    source_id: int | None
    source_name: str
    title: str
    url: str
    author: str
    status: str
    is_flagged: bool
    published_at: str
    content_kind: str
    content_format: str
    content: str
    diff_summary: str
    queued_for_briefing: bool
    alert_count: int
    can_update_status: bool
    can_toggle_star: bool


@dataclass(frozen=True)
class WatchlistSourceRowView:
    item_id: str
    source_id: int | None
    name: str
    url: str
    source_type: str
    active: bool
    paused: bool
    status_summary: str
    tags: tuple[str, ...]
    watchlist_ids: tuple[int, ...]
    unread_count: int
    last_checked_at: str
    description: str


@dataclass(frozen=True)
class WatchlistRunRowView:
    item_id: str
    run_id: str
    source_id: int | None
    source_name: str
    watchlist_names: tuple[str, ...]
    status: str
    started_at: str
    finished_at: str
    duration: str
    found_count: int
    processed_count: int
    filtered_count: int
    error_count: int
    error_msg: str
    next_action: str
    can_cancel: bool


@dataclass(frozen=True)
class WatchlistRunDetailView:
    item_id: str
    run_id: str
    status: str
    source_name: str
    duration: str
    error_msg: str
    next_action: str
    log_text: str
    truncated: bool


@dataclass(frozen=True)
class WatchlistAlertRuleRowView:
    item_id: str
    rule_id: str
    name: str
    condition_type: str
    severity: str
    enabled: bool
    job_id: int | None
    updated_at: str


@dataclass(frozen=True)
class WatchlistNotificationRowView:
    notification_id: int
    title: str
    message: str
    category: str
    severity: str
    is_read: bool
    source_backend: str
    created_at: str


@dataclass(frozen=True)
class WatchlistBriefingRowView:
    briefing_id: int
    watchlist_id: int | None
    watchlist_name: str
    title: str
    status: str
    created_at: str
    summary: str


@dataclass(frozen=True)
class WatchlistsOverviewView:
    total_watchlists: int
    total_sources: int
    active_sources: int
    paused_sources: int
    unread_items: int
    starred_items: int
    total_runs: int
    failed_runs: int
    active_rules: int
    unread_notifications: int
    total_briefings: int
    can_undo_mark_all_read: bool


@dataclass(frozen=True)
class WatchlistsViewSnapshot:
    revision: int
    backend: str
    section: str
    header_line: str
    status_line: str
    partial: bool
    error_message: str
    warnings: tuple[str, ...]
    filters: WatchlistsFilterStateView
    capabilities: WatchlistsCapabilitiesView
    watchlists: tuple[WatchlistBundleRowView, ...]
    items: tuple[WatchlistItemRowView, ...]
    selected_item_id: str
    selected_item: WatchlistItemDetailView | None
    sources: tuple[WatchlistSourceRowView, ...]
    selected_source_id: str
    runs: tuple[WatchlistRunRowView, ...]
    selected_run_id: str
    selected_run_detail: WatchlistRunDetailView | None
    rules: tuple[WatchlistAlertRuleRowView, ...]
    selected_rule_id: str
    notifications: tuple[WatchlistNotificationRowView, ...]
    selected_notification_id: int | None
    briefings: tuple[WatchlistBriefingRowView, ...]
    selected_briefing_id: int | None
    selected_briefing_body: str
    overview: WatchlistsOverviewView
    truncated: bool


@dataclass(frozen=True)
class WatchlistsChangeNotification:
    """Content-free change signal delivered to subscribers."""

    revision: int
    backend: str
    section: str
    unread_items: int
    unread_notifications: int


@dataclass(frozen=True)
class WatchlistsCommandResult:
    action: str
    accepted: bool
    status: Literal["ok", "declined", "error"]
    message: str
    severity: Literal["information", "warning", "error"]
    snapshot: WatchlistsViewSnapshot


class WatchlistsViewService:
    """App-free coordinator for all seven Watchlists sections and local/server backends."""

    def __init__(
        self,
        scope_service: Any,
        *,
        bundle_service: Any | None = None,
        notifications_db: Any | None = None,
        backend: str = "local",
        section: str = "items",
        server_configured: bool = False,
        now_provider: Callable[[], datetime] | None = None,
        owns_service: bool = False,
    ) -> None:
        self._scope = scope_service
        self._bundles = bundle_service
        self._notifications_db = notifications_db
        self._backend: str = backend if backend in WATCHLISTS_BACKENDS else "local"
        self._section: str = section if section in WATCHLISTS_SECTIONS else "items"
        self._server_configured = bool(server_configured)
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))
        self._owns_service = bool(owns_service)
        self._closed = False

        self._filters = WatchlistsFilterStateView()
        self._selected_item_id: str = ""
        self._selected_source_id: str = ""
        self._selected_run_id: str = ""
        self._selected_rule_id: str = ""
        self._selected_notification_id: int | None = None
        self._selected_briefing_id: int | None = None
        self._last_mark_all_read_ids: tuple[int, ...] = ()

        self._revision: int = 0
        self._cached_snapshot: WatchlistsViewSnapshot | None = None
        self._lock = asyncio.Lock()
        self._subscribers: list[Callable[[WatchlistsChangeNotification], None]] = []

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def closed(self) -> bool:
        return self._closed

    def subscribe(
        self, listener: Callable[[WatchlistsChangeNotification], None]
    ) -> Callable[[], None]:
        """Register a content-free change subscriber; returns an idempotent unsubscribe handle."""
        if self._closed:
            return lambda: None
        if listener not in self._subscribers:
            self._subscribers.append(listener)

        def _unsubscribe() -> None:
            if listener in self._subscribers:
                self._subscribers.remove(listener)

        return _unsubscribe

    def _emit_change(self, snap: WatchlistsViewSnapshot) -> None:
        note = WatchlistsChangeNotification(
            revision=snap.revision,
            backend=snap.backend,
            section=snap.section,
            unread_items=snap.overview.unread_items,
            unread_notifications=snap.overview.unread_notifications,
        )
        for listener in tuple(self._subscribers):
            try:
                listener(note)
            except Exception:  # noqa: BLE001 -- subscriber faults must not break service
                continue

    async def aclose(self) -> None:
        """Mark service closed and close owned underlying stores if ``owns_service=True``."""
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            self._subscribers.clear()
            self._cached_snapshot = None
            self._last_mark_all_read_ids = ()
            if not self._owns_service:
                return
            closed_ids: set[int] = set()
            for obj in (
                self._notifications_db,
                self._bundles,
                getattr(self._scope, "local_service", None),
                getattr(self._scope, "server_service", None),
                self._scope,
            ):
                if obj is None:
                    continue
                db_attr = getattr(obj, "_db_instance", None) or getattr(obj, "db", None)
                for target in (obj, db_attr):
                    if target is None or id(target) in closed_ids:
                        continue
                    closed_ids.add(id(target))
                    aclose_fn = getattr(target, "aclose", None)
                    close_fn = getattr(target, "close", None)
                    try:
                        if callable(aclose_fn):
                            await _maybe_await(aclose_fn())
                        elif callable(close_fn):
                            await _maybe_await(close_fn())
                    except Exception:  # noqa: BLE001 -- best-effort teardown
                        continue

    def _check_open(self) -> None:
        if self._closed:
            raise WatchlistsServiceClosedError("WatchlistsViewService is closed.")

    def _reset_backend_scoped_state(self) -> None:
        self._filters = WatchlistsFilterStateView()
        self._selected_item_id = ""
        self._selected_source_id = ""
        self._selected_run_id = ""
        self._selected_rule_id = ""
        self._selected_notification_id = None
        self._selected_briefing_id = None
        self._last_mark_all_read_ids = ()

    def _backend_supports_cancel(self) -> bool:
        svc = getattr(
            self._scope,
            "local_service" if self._backend == "local" else "server_service",
            None,
        )
        return callable(getattr(svc, "cancel_run", None))

    def _subscriptions_db(self) -> Any | None:
        if self._bundles is not None:
            db = getattr(self._bundles, "db", None)
            if db is not None:
                return db
        local = getattr(self._scope, "local_service", None)
        if local is not None:
            existing = getattr(local, "_db_instance", None)
            if existing is not None:
                return existing
            db_fn = getattr(local, "_db", None)
            if callable(db_fn):
                try:
                    return db_fn()
                except Exception:  # noqa: BLE001
                    return None
        return None

    async def get_snapshot(self, *, refresh: bool = False) -> WatchlistsViewSnapshot:
        """Return the latest bounded Watchlists snapshot."""
        self._check_open()
        async with self._lock:
            self._check_open()
            if not refresh and self._cached_snapshot is not None:
                return self._cached_snapshot
            snap = await self._load_snapshot_locked()
            self._cached_snapshot = snap
            return snap

    async def apply_command(
        self, action: str, params: Mapping[str, Any] | None = None
    ) -> WatchlistsCommandResult:
        """Execute one authoritative Watchlists command and return updated snapshot."""
        self._check_open()
        payload = dict(params or {})
        notify_snap: WatchlistsViewSnapshot | None = None
        async with self._lock:
            self._check_open()
            accepted = False
            status: Literal["ok", "declined", "error"] = "ok"
            severity: Literal["information", "warning", "error"] = "information"
            message = ""
            should_refresh = True

            try:
                (
                    accepted,
                    status,
                    severity,
                    message,
                    should_refresh,
                ) = await self._dispatch_locked(action, payload)
            except PolicyDeniedError as exc:
                accepted = False
                status = "declined"
                severity = "warning"
                message = _sanitize_error_message(
                    getattr(exc, "user_message", None) or exc
                )
                should_refresh = False
            except (ValueError, KeyError, LookupError) as exc:
                accepted = False
                status = "declined"
                severity = "warning"
                message = _sanitize_error_message(exc)
                should_refresh = False
            except Exception as exc:  # noqa: BLE001 -- bounded error surface
                accepted = False
                status = "error"
                severity = "error"
                message = _sanitize_error_message(exc)
                should_refresh = True

            if should_refresh or self._cached_snapshot is None:
                snap = await self._load_snapshot_locked()
                self._cached_snapshot = snap
                if accepted or should_refresh:
                    notify_snap = snap
            else:
                snap = self._cached_snapshot

        if notify_snap is not None:
            self._emit_change(notify_snap)

        return WatchlistsCommandResult(
            action=action,
            accepted=accepted,
            status=status,
            message=message,
            severity=severity,
            snapshot=snap,
        )

    async def _dispatch_locked(
        self, action: str, params: dict[str, Any]
    ) -> tuple[
        bool,
        Literal["ok", "declined", "error"],
        Literal["information", "warning", "error"],
        str,
        bool,
    ]:
        if action == "refresh":
            return True, "ok", "information", "Refreshed Watchlists.", True

        if action == "set_section":
            section = str(params.get("section") or "").strip().lower()
            if section not in WATCHLISTS_SECTIONS:
                raise ValueError(f"Unsupported Watchlists section: {section}")
            self._section = section
            return True, "ok", "information", f"Switched to {section}.", True

        if action == "switch_backend":
            target = str(params.get("backend") or "").strip().lower()
            if target not in WATCHLISTS_BACKENDS:
                raise ValueError(f"Unsupported Watchlists backend: {target}")
            if target == "server" and (
                getattr(self._scope, "server_service", None) is None
                or not self._server_configured
            ):
                return (
                    False,
                    "declined",
                    "warning",
                    "Server Watchlists backend is unavailable or not configured.",
                    False,
                )
            if target == "local" and getattr(self._scope, "local_service", None) is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Local Watchlists backend is unavailable.",
                    False,
                )
            if target != self._backend:
                self._backend = target
                self._reset_backend_scoped_state()
            return True, "ok", "information", f"Switched backend to {target}.", True

        if action == "select_scope":
            scope_kind = str(params.get("scope_kind") or "all").strip().lower()
            if scope_kind not in WATCHLISTS_SCOPE_KINDS:
                raise ValueError(f"Unsupported scope kind: {scope_kind}")
            wl_id = _safe_opt_int(params.get("watchlist_id"))
            src_raw = params.get("source_id")
            src_id = _safe_opt_int(_bare_id(src_raw)) if src_raw is not None else None
            if scope_kind == "watchlist" and (wl_id is None or wl_id <= 0):
                raise ValueError("watchlist scope requires a positive watchlist_id.")
            if scope_kind == "source" and (src_id is None or src_id <= 0):
                raise ValueError("source scope requires a positive source_id.")
            self._filters = WatchlistsFilterStateView(
                scope_kind=scope_kind,
                watchlist_id=wl_id if scope_kind == "watchlist" else None,
                source_id=src_id if scope_kind == "source" else None,
                item_status=self._filters.item_status,
                query=self._filters.query,
                unread_notifications_only=self._filters.unread_notifications_only,
            )
            return True, "ok", "information", f"Scope set to {scope_kind}.", True

        if action == "set_filter":
            next_status = self._filters.item_status
            next_query = self._filters.query
            next_unread_notif = self._filters.unread_notifications_only
            if "item_status" in params and params["item_status"] is not None:
                cand_status = str(params["item_status"]).strip().lower()
                if cand_status not in WATCHLISTS_ITEM_STATUS_FILTERS:
                    raise ValueError(f"Unsupported item status filter: {cand_status}")
                next_status = cand_status
            if "query" in params and params["query"] is not None:
                next_query = _clean_line(params["query"], max_chars=_MAX_QUERY_CHARS)
            if (
                "unread_notifications_only" in params
                and params["unread_notifications_only"] is not None
            ):
                if not isinstance(params["unread_notifications_only"], bool):
                    raise ValueError("unread_notifications_only must be a boolean.")
                next_unread_notif = params["unread_notifications_only"]
            self._filters = WatchlistsFilterStateView(
                scope_kind=self._filters.scope_kind,
                watchlist_id=self._filters.watchlist_id,
                source_id=self._filters.source_id,
                item_status=next_status,
                query=next_query,
                unread_notifications_only=next_unread_notif,
            )
            return True, "ok", "information", "Updated Watchlists filter.", True

        if action == "clear_filters":
            self._filters = WatchlistsFilterStateView()
            return True, "ok", "information", "Cleared Watchlists filters.", True

        if action == "move_selection":
            direction = str(params.get("direction") or "").strip().lower()
            if direction not in {"up", "down"}:
                raise ValueError("direction must be 'up' or 'down'.")
            if self._cached_snapshot is None:
                self._cached_snapshot = await self._load_snapshot_locked()
            moved = self._move_active_selection_locked(
                self._cached_snapshot, step=-1 if direction == "up" else 1
            )
            if not moved:
                return True, "ok", "information", "No rows to move selection.", False
            return True, "ok", "information", f"Moved selection {direction}.", True

        if action == "select_row":
            row_id = _clean_line(params.get("row_id"), max_chars=160)
            if not row_id:
                raise ValueError("row_id is required.")
            if self._cached_snapshot is None:
                self._cached_snapshot = await self._load_snapshot_locked()
            matched = self._select_row_locked(self._cached_snapshot, row_id)
            if not matched:
                return (
                    False,
                    "declined",
                    "warning",
                    f"Row not found in {self._section}: {row_id}",
                    False,
                )
            return True, "ok", "information", "Updated selection.", True

        if action == "apply_nav_context":
            section_raw = params.get(WATCHLISTS_NAV_CONTEXT_SECTION)
            backend_raw = params.get(WATCHLISTS_NAV_CONTEXT_BACKEND)
            watchlist_id_raw = params.get(WATCHLISTS_NAV_CONTEXT_WATCHLIST_ID)
            run_id_raw = params.get(WATCHLISTS_NAV_CONTEXT_RUN_ID)
            briefing_id_raw = params.get(WATCHLISTS_NAV_CONTEXT_BRIEFING_ID)

            if isinstance(backend_raw, str) and backend_raw.strip().lower() in WATCHLISTS_BACKENDS:
                cand_backend = backend_raw.strip().lower()
                can_enter = (
                    cand_backend == "local"
                    and getattr(self._scope, "local_service", None) is not None
                ) or (
                    cand_backend == "server"
                    and getattr(self._scope, "server_service", None) is not None
                    and self._server_configured
                )
                if can_enter and cand_backend != self._backend:
                    self._backend = cand_backend
                    self._reset_backend_scoped_state()
            if isinstance(section_raw, str):
                cand_section = section_raw.strip().lower()
                if cand_section == "briefings":
                    cand_section = "artifacts"
                if cand_section in WATCHLISTS_SECTIONS:
                    self._section = cand_section
            wl_id = _safe_opt_int(watchlist_id_raw)
            if wl_id is not None and wl_id > 0:
                self._filters = WatchlistsFilterStateView(
                    scope_kind="watchlist",
                    watchlist_id=wl_id,
                    source_id=None,
                    item_status=self._filters.item_status,
                    query=self._filters.query,
                    unread_notifications_only=self._filters.unread_notifications_only,
                )
            if run_id_raw is not None and str(run_id_raw).strip():
                self._selected_run_id = _clean_line(run_id_raw, max_chars=160)
                if not section_raw:
                    self._section = "runs"
            b_id = _safe_opt_int(briefing_id_raw)
            if b_id is not None and b_id > 0:
                self._selected_briefing_id = b_id
                if not section_raw:
                    self._section = "artifacts"
            return True, "ok", "information", "Applied navigation context.", True

        if action == "set_item_status":
            item_id = _clean_line(params.get("item_id") or self._selected_item_id, max_chars=160)
            target_status = str(params.get("status") or "").strip().lower()
            if not item_id:
                raise ValueError("No item selected.")
            if target_status not in WATCHLISTS_MUTABLE_ITEM_STATUSES:
                raise ValueError(f"Unsupported item status: {target_status}")
            await self._scope.update_item(
                runtime_backend=self._backend,
                item_id=item_id,
                status=target_status,
            )
            return True, "ok", "information", f"Marked item {target_status}.", True

        if action == "toggle_item_star":
            item_id = _clean_line(params.get("item_id") or self._selected_item_id, max_chars=160)
            if not item_id:
                raise ValueError("No item selected.")
            flagged_param = params.get("flagged")
            if flagged_param is not None:
                if not isinstance(flagged_param, bool):
                    raise ValueError("flagged must be a boolean.")
                next_flagged = flagged_param
            else:
                if self._cached_snapshot is None:
                    self._cached_snapshot = await self._load_snapshot_locked()
                bare_item = _bare_id(item_id)
                current = next(
                    (
                        r.is_flagged
                        for r in self._cached_snapshot.items
                        if r.item_id == item_id
                        or (r.numeric_id is not None and str(r.numeric_id) == bare_item)
                    ),
                    False,
                )
                next_flagged = not current
            await self._scope.set_item_flagged(
                runtime_backend=self._backend,
                item_id=item_id,
                flagged=next_flagged,
            )
            label = "Starred" if next_flagged else "Unstarred"
            return True, "ok", "information", f"{label} item.", True

        if action == "mark_all_read":
            kwargs: dict[str, Any] = {"runtime_backend": self._backend}
            if self._filters.scope_kind == "source" and self._filters.source_id:
                kwargs["source_id"] = self._filters.source_id
            elif self._filters.scope_kind == "watchlist" and self._filters.watchlist_id:
                kwargs["watchlist_id"] = self._filters.watchlist_id
            elif self._filters.scope_kind == "unassigned":
                kwargs["unassigned_only"] = True
            changed_ids = await self._scope.mark_all_read(**kwargs)
            self._last_mark_all_read_ids = tuple(int(i) for i in changed_ids)
            return (
                True,
                "ok",
                "information",
                f"Marked {len(self._last_mark_all_read_ids)} item(s) read.",
                True,
            )

        if action == "undo_mark_all_read":
            if not self._last_mark_all_read_ids:
                return (
                    False,
                    "declined",
                    "warning",
                    "No recent mark-all-read batch to undo.",
                    False,
                )
            restored = await self._scope.restore_items_new(
                runtime_backend=self._backend,
                item_ids=list(self._last_mark_all_read_ids),
            )
            self._last_mark_all_read_ids = ()
            return (
                True,
                "ok",
                "information",
                f"Restored {restored} item(s) to unread.",
                True,
            )

        if action == "create_source":
            name = _clean_line(params.get("name"), max_chars=256)
            url = _clean_line(params.get("url"), max_chars=1024)
            source_type = str(params.get("source_type") or "rss").strip().lower()
            if not name:
                raise ValueError("Source name is required.")
            if not url:
                raise ValueError("Source URL is required.")
            if source_type not in WATCHLISTS_SOURCE_TYPES:
                raise ValueError(f"Unsupported source_type: {source_type}")
            tags = _validate_tags_list(params.get("tags"))
            wl_id = _safe_opt_int(params.get("watchlist_id"))
            if (
                wl_id is not None
                and wl_id > 0
                and self._backend == "local"
                and self._bundles is not None
            ):
                known_wls = {
                    _safe_int(w.get("id"))
                    for w in (self._bundles.list_watchlists(limit=_MAX_WATCHLISTS + 1) or [])
                }
                if wl_id not in known_wls:
                    return (
                        False,
                        "declined",
                        "warning",
                        f"Watchlist #{wl_id} not found.",
                        False,
                    )
            create_payload: dict[str, Any] = {
                "name": name,
                "url": url,
                "source_type": source_type,
                "active": True,
                "tags": tags,
            }
            created = await self._scope.create_watch_item(
                runtime_backend=self._backend,
                payload=create_payload,
            )
            created_item_id = _clean_line(created.get("id"), max_chars=160)
            created_source_id = _safe_opt_int(created.get("source_id"))
            if created_item_id:
                self._selected_source_id = created_item_id
            if (
                wl_id is not None
                and wl_id > 0
                and created_source_id is not None
                and self._backend == "local"
                and self._bundles is not None
            ):
                try:
                    self._bundles.add_source(wl_id, created_source_id)
                except sqlite3.IntegrityError:
                    return (
                        False,
                        "declined",
                        "warning",
                        f"Watchlist #{wl_id} not found.",
                        True,
                    )
            return True, "ok", "information", f"Created source '{name}'.", True

        if action == "update_source":
            source_id = _clean_line(
                params.get("source_id") or self._selected_source_id, max_chars=160
            )
            if not source_id:
                raise ValueError("No source selected.")
            update_payload: dict[str, Any] = {}
            if "name" in params and params["name"] is not None:
                clean_name = _clean_line(params["name"], max_chars=256)
                if not clean_name:
                    raise ValueError("Source name cannot be empty.")
                update_payload["name"] = clean_name
            if "url" in params and params["url"] is not None:
                clean_url = _clean_line(params["url"], max_chars=1024)
                if not clean_url:
                    raise ValueError("Source URL cannot be empty.")
                update_payload["url"] = clean_url
            if "active" in params and params["active"] is not None:
                if not isinstance(params["active"], bool):
                    raise ValueError("active must be a boolean.")
                update_payload["active"] = params["active"]
            if "tags" in params and params["tags"] is not None:
                update_payload["tags"] = _validate_tags_list(params["tags"])
            if not update_payload:
                raise ValueError("At least one field to update is required.")
            await self._scope.update_watch_item(
                source_id,
                runtime_backend=self._backend,
                payload=update_payload,
            )
            return True, "ok", "information", "Updated source.", True

        if action == "delete_source":
            source_id = _clean_line(
                params.get("source_id") or self._selected_source_id, max_chars=160
            )
            if not source_id:
                raise ValueError("No source selected.")
            await self._scope.delete_watch_item(
                source_id, runtime_backend=self._backend
            )
            if self._selected_source_id == source_id:
                self._selected_source_id = ""
            deleted_num_id = _safe_opt_int(_bare_id(source_id))
            if (
                self._filters.scope_kind == "source"
                and deleted_num_id is not None
                and self._filters.source_id == deleted_num_id
            ):
                self._filters = WatchlistsFilterStateView(
                    scope_kind="all",
                    watchlist_id=None,
                    source_id=None,
                    item_status=self._filters.item_status,
                    query=self._filters.query,
                    unread_notifications_only=self._filters.unread_notifications_only,
                )
            return True, "ok", "information", "Deleted source.", True

        if action == "check_source_now":
            source_id = _clean_line(
                params.get("source_id") or self._selected_source_id, max_chars=160
            )
            if not source_id:
                raise ValueError("No source selected.")
            if self._backend == "server":
                return (
                    False,
                    "declined",
                    "warning",
                    "Server backend does not support source-level Check Now without a job.",
                    False,
                )
            launched = await self._scope.check_now(
                source_id=source_id, runtime_backend=self._backend
            )
            run_item_id = _clean_line(
                launched.get("id") or launched.get("run_id"), max_chars=160
            )
            if run_item_id:
                self._selected_run_id = run_item_id
            return True, "ok", "information", "Triggered source check.", True

        if action == "create_watchlist":
            if self._backend != "local" or self._bundles is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Watchlist bundles are only available on the local backend.",
                    False,
                )
            name = _clean_line(params.get("name"), max_chars=200)
            if not name:
                raise ValueError("Watchlist name is required.")
            description = (
                _clean_line(params.get("description"), max_chars=512) or None
            )
            created_wl = self._bundles.create(
                name=name, description=description
            )
            return (
                True,
                "ok",
                "information",
                f"Created watchlist '{created_wl.get('name', name)}'.",
                True,
            )

        if action == "rename_watchlist":
            if self._backend != "local" or self._bundles is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Watchlist bundles are only available on the local backend.",
                    False,
                )
            wl_id = _safe_opt_int(params.get("watchlist_id"))
            name = _clean_line(params.get("name"), max_chars=200)
            if wl_id is None or wl_id <= 0:
                raise ValueError("Positive watchlist_id is required.")
            if not name:
                raise ValueError("New watchlist name is required.")
            self._bundles.rename(wl_id, name)
            return True, "ok", "information", f"Renamed watchlist to '{name}'.", True

        if action == "delete_watchlist":
            if self._backend != "local" or self._bundles is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Watchlist bundles are only available on the local backend.",
                    False,
                )
            wl_id = _safe_opt_int(params.get("watchlist_id"))
            if wl_id is None or wl_id <= 0:
                raise ValueError("Positive watchlist_id is required.")
            self._bundles.delete(wl_id)
            if (
                self._filters.scope_kind == "watchlist"
                and self._filters.watchlist_id == wl_id
            ):
                self._filters = WatchlistsFilterStateView(
                    scope_kind="all",
                    watchlist_id=None,
                    source_id=None,
                    item_status=self._filters.item_status,
                    query=self._filters.query,
                    unread_notifications_only=self._filters.unread_notifications_only,
                )
            return True, "ok", "information", "Deleted watchlist.", True

        if action == "assign_source_watchlist":
            if self._backend != "local" or self._bundles is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Watchlist membership is only available on the local backend.",
                    False,
                )
            wl_id = _safe_opt_int(params.get("watchlist_id"))
            src_id = _safe_opt_int(_bare_id(params.get("source_id")))
            assigned = params.get("assigned")
            if wl_id is None or wl_id <= 0:
                raise ValueError("Positive watchlist_id is required.")
            if src_id is None or src_id <= 0:
                raise ValueError("Positive source_id is required.")
            if not isinstance(assigned, bool):
                raise ValueError("assigned must be a boolean.")
            if assigned:
                try:
                    self._bundles.add_source(wl_id, src_id)
                except sqlite3.IntegrityError:
                    return (
                        False,
                        "declined",
                        "warning",
                        f"Watchlist #{wl_id} or source #{src_id} not found.",
                        False,
                    )
                return True, "ok", "information", "Added source to watchlist.", True
            self._bundles.remove_source(wl_id, src_id)
            return True, "ok", "information", "Removed source from watchlist.", True

        if action == "cancel_run":
            run_id = _clean_line(
                params.get("run_id") or self._selected_run_id, max_chars=160
            )
            if not run_id:
                raise ValueError("No run selected.")
            if not self._backend_supports_cancel():
                return (
                    False,
                    "declined",
                    "warning",
                    f"Run cancellation is not supported on the {self._backend} backend.",
                    False,
                )
            await self._scope.cancel_run(
                run_id=run_id, runtime_backend=self._backend
            )
            return True, "ok", "information", "Cancelled run.", True

        if action == "create_rule":
            name = _clean_line(params.get("name"), max_chars=200)
            condition_type = str(params.get("condition_type") or "").strip().lower()
            severity = str(params.get("severity") or "warning").strip().lower()
            if not name:
                raise ValueError("Alert rule name is required.")
            if condition_type not in WATCHLISTS_RULE_CONDITIONS:
                raise ValueError(f"Unsupported condition_type: {condition_type}")
            if severity not in WATCHLISTS_RULE_SEVERITIES:
                raise ValueError(f"Unsupported rule severity: {severity}")
            rule_payload: dict[str, Any] = {
                "name": name,
                "condition_type": condition_type,
                "severity": severity,
            }
            job_id = _safe_opt_int(params.get("job_id"))
            if job_id is not None and job_id > 0:
                rule_payload["job_id"] = job_id
            created_rule = await self._scope.create_alert_rule(
                runtime_backend=self._backend, payload=rule_payload
            )
            created_rule_id = _clean_line(created_rule.get("id"), max_chars=160)
            if created_rule_id:
                self._selected_rule_id = created_rule_id
            return True, "ok", "information", f"Created alert rule '{name}'.", True

        if action == "toggle_rule":
            rule_id = _clean_line(
                params.get("rule_id") or self._selected_rule_id, max_chars=160
            )
            if not rule_id:
                raise ValueError("No alert rule selected.")
            enabled_param = params.get("enabled")
            if enabled_param is not None:
                if not isinstance(enabled_param, bool):
                    raise ValueError("enabled must be a boolean.")
                next_enabled = enabled_param
            else:
                if self._cached_snapshot is None:
                    self._cached_snapshot = await self._load_snapshot_locked()
                current = next(
                    (
                        r.enabled
                        for r in self._cached_snapshot.rules
                        if r.item_id == rule_id or r.rule_id == _bare_id(rule_id)
                    ),
                    True,
                )
                next_enabled = not current
            await self._scope.update_alert_rule(
                rule_id,
                runtime_backend=self._backend,
                payload={"enabled": next_enabled},
            )
            verb = "Enabled" if next_enabled else "Disabled"
            return True, "ok", "information", f"{verb} alert rule.", True

        if action == "delete_rule":
            rule_id = _clean_line(
                params.get("rule_id") or self._selected_rule_id, max_chars=160
            )
            if not rule_id:
                raise ValueError("No alert rule selected.")
            await self._scope.delete_alert_rule(
                rule_id, runtime_backend=self._backend
            )
            if self._selected_rule_id == rule_id:
                self._selected_rule_id = ""
            return True, "ok", "information", "Deleted alert rule.", True

        if action == "mark_notification_read":
            if self._notifications_db is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Notifications inbox is unavailable.",
                    False,
                )
            notif_id = _safe_opt_int(
                params.get("notification_id")
                if params.get("notification_id") is not None
                else self._selected_notification_id
            )
            if notif_id is None or notif_id <= 0:
                raise ValueError("No notification selected.")
            is_read = params.get("is_read")
            if not isinstance(is_read, bool):
                raise ValueError("is_read must be a boolean.")
            updated = bool(self._notifications_db.mark_read(notif_id, is_read=is_read))
            if not updated:
                return (
                    False,
                    "declined",
                    "warning",
                    f"Notification #{notif_id} not found.",
                    False,
                )
            state_lbl = "read" if is_read else "unread"
            return True, "ok", "information", f"Marked notification {state_lbl}.", True

        if action == "dismiss_notification":
            if self._notifications_db is None:
                return (
                    False,
                    "declined",
                    "warning",
                    "Notifications inbox is unavailable.",
                    False,
                )
            notif_id = _safe_opt_int(
                params.get("notification_id")
                if params.get("notification_id") is not None
                else self._selected_notification_id
            )
            if notif_id is None or notif_id <= 0:
                raise ValueError("No notification selected.")
            dismissed = bool(
                self._notifications_db.dismiss_notification(notif_id, is_dismissed=True)
            )
            if not dismissed:
                return (
                    False,
                    "declined",
                    "warning",
                    f"Notification #{notif_id} not found.",
                    False,
                )
            if self._selected_notification_id == notif_id:
                self._selected_notification_id = None
            return True, "ok", "information", "Dismissed notification.", True

        raise ValueError(f"Unknown Watchlists command: {action}")

    def _move_active_selection_locked(
        self, snap: WatchlistsViewSnapshot, *, step: int
    ) -> bool:
        if self._section == "items":
            ids = [r.item_id for r in snap.items]
            if not ids:
                return False
            prev = self._selected_item_id
            cur = ids.index(prev) if prev in ids else 0
            nxt = ids[max(0, min(len(ids) - 1, cur + step))]
            self._selected_item_id = nxt
            return nxt != prev
        if self._section == "sources":
            ids = [r.item_id for r in snap.sources]
            if not ids:
                return False
            prev = self._selected_source_id
            cur = ids.index(prev) if prev in ids else 0
            nxt = ids[max(0, min(len(ids) - 1, cur + step))]
            self._selected_source_id = nxt
            return nxt != prev
        if self._section == "runs":
            ids = [r.item_id for r in snap.runs]
            if not ids:
                return False
            prev = self._selected_run_id
            cur = ids.index(prev) if prev in ids else 0
            nxt = ids[max(0, min(len(ids) - 1, cur + step))]
            self._selected_run_id = nxt
            return nxt != prev
        if self._section == "rules":
            ids = [r.item_id for r in snap.rules]
            if not ids:
                return False
            prev = self._selected_rule_id
            cur = ids.index(prev) if prev in ids else 0
            nxt = ids[max(0, min(len(ids) - 1, cur + step))]
            self._selected_rule_id = nxt
            return nxt != prev
        if self._section == "notifications":
            n_ids = [r.notification_id for r in snap.notifications]
            if not n_ids:
                return False
            prev_n = self._selected_notification_id
            cur = n_ids.index(prev_n) if prev_n in n_ids else 0
            nxt_n = n_ids[max(0, min(len(n_ids) - 1, cur + step))]
            self._selected_notification_id = nxt_n
            return nxt_n != prev_n
        if self._section == "artifacts":
            b_ids = [r.briefing_id for r in snap.briefings]
            if not b_ids:
                return False
            prev_b = self._selected_briefing_id
            cur = b_ids.index(prev_b) if prev_b in b_ids else 0
            nxt_b = b_ids[max(0, min(len(b_ids) - 1, cur + step))]
            self._selected_briefing_id = nxt_b
            return nxt_b != prev_b
        return False

    def _select_row_locked(self, snap: WatchlistsViewSnapshot, row_id: str) -> bool:
        if self._section == "items":
            for r in snap.items:
                if r.item_id == row_id or (
                    r.numeric_id is not None and str(r.numeric_id) == _bare_id(row_id)
                ):
                    self._selected_item_id = r.item_id
                    return True
            return False
        if self._section == "sources":
            for s in snap.sources:
                if s.item_id == row_id or (
                    s.source_id is not None and str(s.source_id) == _bare_id(row_id)
                ):
                    self._selected_source_id = s.item_id
                    return True
            return False
        if self._section == "runs":
            for run in snap.runs:
                if run.item_id == row_id or run.run_id == _bare_id(row_id):
                    self._selected_run_id = run.item_id
                    return True
            return False
        if self._section == "rules":
            for rule in snap.rules:
                if rule.item_id == row_id or rule.rule_id == _bare_id(row_id):
                    self._selected_rule_id = rule.item_id
                    return True
            return False
        if self._section == "notifications":
            parsed = _safe_opt_int(_bare_id(row_id))
            if parsed is not None and any(
                n.notification_id == parsed for n in snap.notifications
            ):
                self._selected_notification_id = parsed
                return True
            return False
        if self._section == "artifacts":
            parsed = _safe_opt_int(_bare_id(row_id))
            if parsed is not None and any(
                b.briefing_id == parsed for b in snap.briefings
            ):
                self._selected_briefing_id = parsed
                return True
            return False
        return False

    async def _load_snapshot_locked(self) -> WatchlistsViewSnapshot:
        warnings: list[str] = []
        partial = False
        error_message = ""
        truncated = False

        local_avail = getattr(self._scope, "local_service", None) is not None
        server_avail = getattr(self._scope, "server_service", None) is not None
        can_switch = (
            (server_avail and self._server_configured)
            if self._backend == "local"
            else local_avail
        )

        try:
            create_types_raw = self._scope.create_form_source_types(
                runtime_backend=self._backend
            )
            create_types = tuple(
                str(t) for t in create_types_raw if str(t) in WATCHLISTS_SOURCE_TYPES
            )
        except Exception:  # noqa: BLE001
            create_types = ("rss", "atom", "url")

        notices: list[WatchlistsCapabilityNoticeView] = []
        try:
            raw_notices = self._scope.list_unsupported_capabilities(
                runtime_backend=self._backend
            )
            for n in list(raw_notices or [])[:_MAX_CAPABILITY_NOTICES]:
                if not isinstance(n, Mapping):
                    continue
                notices.append(
                    WatchlistsCapabilityNoticeView(
                        operation_id=_clean_line(n.get("operation_id"), max_chars=128)
                        or "capability",
                        source=(
                            str(n.get("source"))
                            if str(n.get("source")) in WATCHLISTS_BACKENDS
                            else self._backend
                        ),
                        supported=bool(n.get("supported", False)),
                        reason_code=_clean_line(n.get("reason_code"), max_chars=64),
                        user_message=_clean_line(n.get("user_message"), max_chars=512),
                    )
                )
        except Exception:  # noqa: BLE001
            pass

        # 1. Watchlist bundles (local only)
        watchlists_rows: list[WatchlistBundleRowView] = []
        watchlist_names_by_id: dict[int, str] = {}
        source_watchlist_map: dict[int, list[int]] = {}
        source_unread_counts: dict[int, int] = {}
        starred_count = 0

        if self._backend == "local" and self._bundles is not None:
            try:
                raw_wls = list(
                    self._bundles.list_watchlists(limit=_MAX_WATCHLISTS + 1) or []
                )
                if len(raw_wls) > _MAX_WATCHLISTS:
                    truncated = True
                wl_item_counts = self._bundles.get_watchlist_item_counts()
                raw_src_counts = self._bundles.get_source_item_counts()
                for sid, cnt_map in raw_src_counts.items():
                    source_unread_counts[int(sid)] = _safe_int(
                        cnt_map.get("unread") or cnt_map.get("new")
                    )
                starred_count = _safe_int(self._bundles.get_flagged_items_count())
                visible_wls = [
                    (wl, _safe_int(wl.get("id")))
                    for wl in raw_wls[:_MAX_WATCHLISTS]
                    if _safe_int(wl.get("id")) > 0
                ]
                members_by_wl: dict[int, list[int]] = {}
                bundle_db = getattr(self._bundles, "db", None)
                bundle_conn = getattr(bundle_db, "conn", None) if bundle_db is not None else None
                if visible_wls and bundle_conn is not None:
                    visible_wl_ids = [wid for _, wid in visible_wls]
                    placeholders = ",".join("?" for _ in visible_wl_ids)
                    rows = bundle_conn.execute(
                        f"SELECT watchlist_id, subscription_id FROM watchlist_sources "
                        f"WHERE watchlist_id IN ({placeholders}) "
                        f"ORDER BY added_at, subscription_id",
                        tuple(visible_wl_ids),
                    ).fetchall()
                    for row in rows:
                        members_by_wl.setdefault(int(row[0]), []).append(int(row[1]))
                else:
                    for _, wid in visible_wls:
                        members_by_wl[wid] = [
                            int(s) for s in self._bundles.list_sources(wid)
                        ]
                for wl, wl_id in visible_wls:
                    wl_name = _clean_line(wl.get("name"), max_chars=200) or f"Watchlist #{wl_id}"
                    watchlist_names_by_id[wl_id] = wl_name
                    member_ids = members_by_wl.get(wl_id, [])
                    for sid in member_ids:
                        source_watchlist_map.setdefault(sid, []).append(wl_id)
                    c_map = wl_item_counts.get(wl_id) or {}
                    watchlists_rows.append(
                        WatchlistBundleRowView(
                            watchlist_id=wl_id,
                            name=wl_name,
                            description=_clean_line(wl.get("description"), max_chars=512),
                            source_count=len(member_ids),
                            unread_count=_safe_int(
                                c_map.get("unread") or c_map.get("new")
                            ),
                            is_active=bool(wl.get("is_active", True)),
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                partial = True
                warnings.append(f"Watchlist bundles unavailable: {_sanitize_error_message(exc)}")

        # 2. Sources
        sources_rows: list[WatchlistSourceRowView] = []
        try:
            raw_sources = await self._scope.list_watch_items(
                runtime_backend=self._backend, limit=_MAX_SOURCES + 1, offset=0
            )
            if len(raw_sources) > _MAX_SOURCES:
                truncated = True
            for s in raw_sources[:_MAX_SOURCES]:
                item_id = _clean_line(s.get("id"), max_chars=160)
                src_id = _safe_opt_int(s.get("source_id"))
                if not item_id and src_id is not None:
                    item_id = f"{self._backend}:source:{src_id}"
                if not item_id:
                    continue
                tags = tuple(
                    _clean_line(t, max_chars=64)
                    for t in list(s.get("tags") or [])[:_MAX_TAGS]
                    if _clean_line(t, max_chars=64)
                )
                wl_ids = tuple(
                    sorted(source_watchlist_map.get(src_id, ()))
                    if src_id is not None
                    else ()
                )
                sources_rows.append(
                    WatchlistSourceRowView(
                        item_id=item_id,
                        source_id=src_id,
                        name=_clean_line(
                            s.get("title") or s.get("name"), max_chars=256
                        )
                        or "Untitled source",
                        url=_clean_line(s.get("url"), max_chars=1024),
                        source_type=_clean_line(s.get("source_type"), max_chars=32)
                        or "rss",
                        active=bool(s.get("active", True)),
                        paused=bool(s.get("paused", False)),
                        status_summary=_clean_line(
                            s.get("status_summary"), max_chars=64
                        )
                        or ("active" if s.get("active", True) else "inactive"),
                        tags=tags,
                        watchlist_ids=wl_ids,
                        unread_count=(
                            source_unread_counts.get(src_id, 0)
                            if src_id is not None
                            else 0
                        ),
                        last_checked_at=_clean_line(
                            s.get("last_checked_or_scraped_at"), max_chars=64
                        ),
                        description=_clean_line(s.get("description"), max_chars=512),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            partial = True
            err = _sanitize_error_message(exc)
            error_message = error_message or err
            warnings.append(f"Sources load failed: {err}")

        valid_source_ids = {s.item_id for s in sources_rows}
        if self._selected_source_id not in valid_source_ids:
            self._selected_source_id = sources_rows[0].item_id if sources_rows else ""

        # 3. Items (local-only in current backend contract)
        items_rows: list[WatchlistItemRowView] = []
        selected_item_detail: WatchlistItemDetailView | None = None
        if self._backend == "local":
            try:
                list_kwargs: dict[str, Any] = {
                    "runtime_backend": self._backend,
                    "limit": _MAX_ITEMS + 1,
                    "offset": 0,
                }
                if self._filters.scope_kind == "source" and self._filters.source_id:
                    list_kwargs["source_id"] = self._filters.source_id
                elif (
                    self._filters.scope_kind == "watchlist"
                    and self._filters.watchlist_id
                ):
                    list_kwargs["watchlist_id"] = self._filters.watchlist_id
                elif self._filters.scope_kind == "unassigned":
                    list_kwargs["unassigned_only"] = True
                elif self._filters.scope_kind == "starred":
                    list_kwargs["is_flagged"] = True
                elif self._filters.scope_kind == "today":
                    today_floor = (
                        self._now_provider()
                        .astimezone(timezone.utc)
                        .date()
                        .isoformat()
                    )
                    list_kwargs["since"] = today_floor

                if self._filters.item_status == "unread":
                    list_kwargs["status"] = "new"
                elif self._filters.item_status != "all":
                    list_kwargs["status"] = self._filters.item_status

                if self._filters.query:
                    list_kwargs["search"] = self._filters.query

                raw_items = await self._scope.list_items(**list_kwargs)
                if len(raw_items) > _MAX_ITEMS:
                    truncated = True
                raw_by_id: dict[str, Mapping[str, Any]] = {}
                for it in raw_items[:_MAX_ITEMS]:
                    iid = _clean_line(it.get("id"), max_chars=160)
                    num_id = _safe_opt_int(it.get("item_id"))
                    if not iid and num_id is not None:
                        iid = f"local:watchlist_item:{num_id}"
                    if not iid:
                        continue
                    raw_by_id[iid] = it
                    items_rows.append(
                        WatchlistItemRowView(
                            item_id=iid,
                            numeric_id=num_id,
                            source_id=_safe_opt_int(it.get("source_id")),
                            source_name=_clean_line(
                                it.get("source_name"), max_chars=256
                            ),
                            title=_clean_line(it.get("title"), max_chars=512)
                            or "Untitled item",
                            url=_clean_line(it.get("url"), max_chars=1024),
                            author=_clean_line(it.get("author"), max_chars=160),
                            status=_clean_line(it.get("status"), max_chars=32) or "new",
                            is_flagged=bool(it.get("is_flagged", False)),
                            published_at=_clean_line(
                                it.get("effective_date")
                                or it.get("published_date")
                                or it.get("created_at"),
                                max_chars=64,
                            ),
                            summary=_clean_line(
                                it.get("content_preview") or it.get("diff_summary"),
                                max_chars=512,
                            ),
                            queued_for_briefing=bool(
                                it.get("queued_for_briefing", False)
                            ),
                            alert_count=max(0, _safe_int(it.get("alert_count"))),
                        )
                    )

                valid_item_ids = {r.item_id for r in items_rows}
                if self._selected_item_id not in valid_item_ids:
                    self._selected_item_id = items_rows[0].item_id if items_rows else ""

                if self._selected_item_id:
                    sel_row = next(
                        (r for r in items_rows if r.item_id == self._selected_item_id),
                        None,
                    )
                    sel_raw = raw_by_id.get(self._selected_item_id, {})
                    if sel_row is not None:
                        content_text = sel_raw.get("content")
                        if not content_text:
                            try:
                                content_text = await self._scope.get_item_content(
                                    runtime_backend=self._backend,
                                    item_id=sel_row.item_id,
                                )
                            except Exception:  # noqa: BLE001
                                content_text = None
                        selected_item_detail = WatchlistItemDetailView(
                            item_id=sel_row.item_id,
                            numeric_id=sel_row.numeric_id,
                            source_id=sel_row.source_id,
                            source_name=sel_row.source_name,
                            title=sel_row.title,
                            url=sel_row.url,
                            author=sel_row.author,
                            status=sel_row.status,
                            is_flagged=sel_row.is_flagged,
                            published_at=sel_row.published_at,
                            content_kind=_clean_line(
                                sel_raw.get("content_kind"), max_chars=32
                            )
                            or "article",
                            content_format=_clean_line(
                                sel_raw.get("content_format"), max_chars=32
                            )
                            or "text",
                            content=_clean_body(
                                content_text or sel_row.summary,
                                max_chars=_MAX_BODY_CHARS,
                            ),
                            diff_summary=_clean_body(
                                sel_raw.get("diff_summary"), max_chars=2048
                            ),
                            queued_for_briefing=sel_row.queued_for_briefing,
                            alert_count=sel_row.alert_count,
                            can_update_status=True,
                            can_toggle_star=True,
                        )
            except Exception as exc:  # noqa: BLE001
                partial = True
                warnings.append(f"Items load failed: {_sanitize_error_message(exc)}")
                self._selected_item_id = ""
        else:
            self._selected_item_id = ""

        # 4. Runs
        runs_rows: list[WatchlistRunRowView] = []
        selected_run_detail: WatchlistRunDetailView | None = None
        supports_cancel = self._backend_supports_cancel()
        try:
            raw_runs = await self._scope.list_runs(
                runtime_backend=self._backend, limit=_MAX_RUNS + 1, offset=0
            )
            if len(raw_runs) > _MAX_RUNS:
                truncated = True
            for run in raw_runs[:_MAX_RUNS]:
                rid_item = _clean_line(run.get("id"), max_chars=160)
                run_id = _clean_line(run.get("run_id") or _bare_id(rid_item), max_chars=64)
                if not rid_item and run_id:
                    rid_item = f"{self._backend}:watchlist_run:{run_id}"
                if not rid_item:
                    continue
                st = _clean_line(run.get("status"), max_chars=32) or "unknown"
                runs_rows.append(
                    WatchlistRunRowView(
                        item_id=rid_item,
                        run_id=run_id,
                        source_id=_safe_opt_int(run.get("source_id")),
                        source_name=_clean_line(
                            run.get("source_title"), max_chars=256
                        ),
                        watchlist_names=tuple(
                            _clean_line(n, max_chars=128)
                            for n in list(run.get("watchlist_names") or [])[:16]
                            if _clean_line(n, max_chars=128)
                        ),
                        status=st,
                        started_at=_clean_line(run.get("started_at"), max_chars=64),
                        finished_at=_clean_line(run.get("finished_at"), max_chars=64),
                        duration=_clean_line(run.get("duration"), max_chars=32),
                        found_count=max(0, _safe_int(run.get("found_count"))),
                        processed_count=max(0, _safe_int(run.get("processed_count"))),
                        filtered_count=max(0, _safe_int(run.get("filtered_count"))),
                        error_count=max(0, _safe_int(run.get("error_count"))),
                        error_msg=_sanitize_run_error_text(
                            run.get("error_msg"), max_chars=512
                        ),
                        next_action=_clean_line(run.get("next_action"), max_chars=256),
                        can_cancel=supports_cancel
                        and (st.lower() in _CANCELLABLE_RUN_STATUSES),
                    )
                )
            valid_run_ids = {r.item_id for r in runs_rows}
            if self._selected_run_id not in valid_run_ids:
                # Try matching bare run_id from nav context
                matched_run = next(
                    (
                        r.item_id
                        for r in runs_rows
                        if r.run_id == _bare_id(self._selected_run_id)
                    ),
                    None,
                )
                self._selected_run_id = (
                    matched_run
                    if matched_run is not None
                    else (runs_rows[0].item_id if runs_rows else "")
                )
            if self._selected_run_id:
                sel_run = next(
                    (r for r in runs_rows if r.item_id == self._selected_run_id), None
                )
                if sel_run is not None:
                    log_text = ""
                    run_trunc = False
                    try:
                        obs = await self._scope.observe_run(
                            sel_run.item_id,
                            runtime_backend=self._backend,
                            include_tallies=False,
                        )
                        if isinstance(obs, Mapping):
                            raw_log = obs.get("log_text")
                            log_text = (
                                _clean_body(_redact_text(str(raw_log)), max_chars=4096)
                                if raw_log is not None
                                else ""
                            )
                            run_trunc = bool(obs.get("truncated", False))
                    except Exception:  # noqa: BLE001
                        pass
                    selected_run_detail = WatchlistRunDetailView(
                        item_id=sel_run.item_id,
                        run_id=sel_run.run_id,
                        status=sel_run.status,
                        source_name=sel_run.source_name,
                        duration=sel_run.duration,
                        error_msg=sel_run.error_msg,
                        next_action=sel_run.next_action,
                        log_text=log_text,
                        truncated=run_trunc,
                    )
        except Exception as exc:  # noqa: BLE001
            partial = True
            warnings.append(f"Runs load failed: {_sanitize_error_message(exc)}")
            self._selected_run_id = ""

        # 5. Alert Rules
        rules_rows: list[WatchlistAlertRuleRowView] = []
        try:
            raw_rules = await self._scope.list_alert_rules(
                runtime_backend=self._backend
            )
            if len(raw_rules) > _MAX_RULES:
                truncated = True
            for rule in raw_rules[:_MAX_RULES]:
                item_id = _clean_line(rule.get("id"), max_chars=160)
                rule_id = _clean_line(
                    rule.get("rule_id") or _bare_id(item_id), max_chars=64
                )
                if not item_id and rule_id:
                    item_id = f"{self._backend}:watchlist_alert_rule:{rule_id}"
                if not item_id:
                    continue
                rules_rows.append(
                    WatchlistAlertRuleRowView(
                        item_id=item_id,
                        rule_id=rule_id,
                        name=_clean_line(rule.get("name"), max_chars=200)
                        or "Untitled rule",
                        condition_type=_clean_line(
                            rule.get("condition_type"), max_chars=64
                        )
                        or "run_failed",
                        severity=_clean_line(rule.get("severity"), max_chars=32)
                        or "warning",
                        enabled=bool(rule.get("enabled", True)),
                        job_id=_safe_opt_int(rule.get("job_id")),
                        updated_at=_clean_line(
                            rule.get("updated_at") or rule.get("created_at"),
                            max_chars=64,
                        ),
                    )
                )
            valid_rule_ids = {r.item_id for r in rules_rows}
            if self._selected_rule_id not in valid_rule_ids:
                self._selected_rule_id = rules_rows[0].item_id if rules_rows else ""
        except Exception as exc:  # noqa: BLE001
            partial = True
            warnings.append(f"Alert rules load failed: {_sanitize_error_message(exc)}")
            self._selected_rule_id = ""

        # 6. Notifications inbox
        notif_rows: list[WatchlistNotificationRowView] = []
        unread_notifications_count = 0
        if self._notifications_db is not None:
            try:
                notif_list_kwargs: dict[str, Any] = {
                    "limit": _MAX_NOTIFICATIONS + 1,
                    "include_dismissed": False,
                }
                if self._filters.unread_notifications_only:
                    notif_list_kwargs["is_read"] = False
                filtered_notifs = list(
                    self._notifications_db.list_notifications(**notif_list_kwargs) or []
                )
                if len(filtered_notifs) > _MAX_NOTIFICATIONS:
                    truncated = True
                conn_fn = getattr(self._notifications_db, "connection", None)
                if callable(conn_fn):
                    with conn_fn() as nconn:
                        cnt_row = nconn.execute(
                            "SELECT COUNT(*) FROM client_notifications "
                            "WHERE is_dismissed = 0 AND is_read = 0"
                        ).fetchone()
                    unread_notifications_count = (
                        _safe_int(cnt_row[0]) if cnt_row is not None else 0
                    )
                elif self._filters.unread_notifications_only:
                    unread_notifications_count = len(filtered_notifs)
                else:
                    unread_notifications_count = sum(
                        1 for n in filtered_notifs if not bool(n.get("is_read", False))
                    )
                for n in filtered_notifs[:_MAX_NOTIFICATIONS]:
                    nid = _safe_int(n.get("id"))
                    if nid <= 0:
                        continue
                    notif_rows.append(
                        WatchlistNotificationRowView(
                            notification_id=nid,
                            title=_clean_line(n.get("title"), max_chars=256)
                            or "Notification",
                            message=_clean_line(n.get("message"), max_chars=512),
                            category=_clean_line(n.get("category"), max_chars=64),
                            severity=_clean_line(n.get("severity"), max_chars=32)
                            or "info",
                            is_read=bool(n.get("is_read", False)),
                            source_backend=_clean_line(
                                n.get("source_backend"), max_chars=32
                            )
                            or "local",
                            created_at=_clean_line(n.get("created_at"), max_chars=64),
                        )
                    )
                valid_nids = {n.notification_id for n in notif_rows}
                if self._selected_notification_id not in valid_nids:
                    self._selected_notification_id = (
                        notif_rows[0].notification_id if notif_rows else None
                    )
            except Exception as exc:  # noqa: BLE001
                partial = True
                warnings.append(
                    f"Notifications load failed: {_sanitize_error_message(exc)}"
                )
                self._selected_notification_id = None
        else:
            self._selected_notification_id = None

        # 7. Briefings / Artifacts (local SubscriptionsDB)
        briefing_rows: list[WatchlistBriefingRowView] = []
        selected_briefing_body = ""
        subs_db = self._subscriptions_db() if self._backend == "local" else None
        if subs_db is not None and callable(
            getattr(subs_db, "list_recent_briefings", None)
        ):
            try:
                raw_briefings = list(
                    subs_db.list_recent_briefings(limit=_MAX_BRIEFINGS + 1) or []
                )
                if len(raw_briefings) > _MAX_BRIEFINGS:
                    truncated = True
                body_by_id: dict[int, str] = {}
                for b in raw_briefings[:_MAX_BRIEFINGS]:
                    bid = _safe_int(b.get("briefing_id") or b.get("id"))
                    if bid <= 0:
                        continue
                    b_wl_id = _safe_opt_int(b.get("watchlist_id"))
                    wl_name = _clean_line(
                        b.get("watchlist_name")
                        or (watchlist_names_by_id.get(b_wl_id) if b_wl_id else ""),
                        max_chars=200,
                    )
                    content_md = _clean_body(
                        b.get("body_markdown")
                        or b.get("content_markdown")
                        or b.get("content")
                        or b.get("summary"),
                        max_chars=_MAX_BODY_CHARS,
                    )
                    body_by_id[bid] = content_md
                    first_line = next(
                        (ln.strip() for ln in content_md.splitlines() if ln.strip()),
                        "",
                    )
                    meta_parts: list[str] = []
                    b_item_count = _safe_opt_int(b.get("item_count"))
                    if b_item_count is not None:
                        meta_parts.append(
                            f"{b_item_count} item"
                            if b_item_count == 1
                            else f"{b_item_count} items"
                        )
                    b_model = _clean_line(b.get("model_used"), max_chars=80)
                    if b_model:
                        meta_parts.append(b_model)
                    fallback_summary = " · ".join(meta_parts)
                    briefing_rows.append(
                        WatchlistBriefingRowView(
                            briefing_id=bid,
                            watchlist_id=b_wl_id,
                            watchlist_name=wl_name,
                            title=_clean_line(
                                b.get("title") or wl_name or f"Briefing #{bid}",
                                max_chars=256,
                            ),
                            status=_clean_line(b.get("status"), max_chars=32)
                            or "complete",
                            created_at=_clean_line(
                                b.get("completed_at") or b.get("created_at"),
                                max_chars=64,
                            ),
                            summary=_clean_line(
                                b.get("summary") or first_line or fallback_summary,
                                max_chars=300,
                            ),
                        )
                    )
                valid_bids = {b.briefing_id for b in briefing_rows}
                if self._selected_briefing_id not in valid_bids:
                    self._selected_briefing_id = (
                        briefing_rows[0].briefing_id if briefing_rows else None
                    )
                if self._selected_briefing_id is not None:
                    selected_briefing_body = body_by_id.get(
                        self._selected_briefing_id, ""
                    )
                    if not selected_briefing_body and callable(
                        getattr(subs_db, "get_briefing", None)
                    ):
                        full_briefing = subs_db.get_briefing(
                            self._selected_briefing_id
                        )
                        if isinstance(full_briefing, Mapping):
                            selected_briefing_body = _clean_body(
                                full_briefing.get("body_markdown")
                                or full_briefing.get("content_markdown")
                                or full_briefing.get("content")
                                or full_briefing.get("summary"),
                                max_chars=_MAX_BODY_CHARS,
                            )
            except Exception as exc:  # noqa: BLE001
                partial = True
                warnings.append(
                    f"Briefings load failed: {_sanitize_error_message(exc)}"
                )
                self._selected_briefing_id = None
        else:
            self._selected_briefing_id = None

        unread_items_total = (
            sum(source_unread_counts.values())
            if source_unread_counts
            else sum(1 for it in items_rows if it.status == "new")
        )
        if starred_count == 0 and items_rows:
            starred_count = sum(1 for it in items_rows if it.is_flagged)

        overview = WatchlistsOverviewView(
            total_watchlists=len(watchlists_rows),
            total_sources=len(sources_rows),
            active_sources=sum(1 for s in sources_rows if s.active and not s.paused),
            paused_sources=sum(1 for s in sources_rows if s.paused),
            unread_items=unread_items_total,
            starred_items=starred_count,
            total_runs=len(runs_rows),
            failed_runs=sum(
                1 for r in runs_rows if r.status.lower() in _FAILED_RUN_STATUSES
            ),
            active_rules=sum(1 for r in rules_rows if r.enabled),
            unread_notifications=unread_notifications_count,
            total_briefings=len(briefing_rows),
            can_undo_mark_all_read=bool(self._last_mark_all_read_ids),
        )

        capabilities = WatchlistsCapabilitiesView(
            local_available=local_avail,
            server_available=server_avail,
            server_configured=self._server_configured,
            can_switch_backend=can_switch,
            supports_items=self._backend == "local",
            supports_bundles=self._backend == "local" and self._bundles is not None,
            supports_notifications=self._notifications_db is not None,
            supports_briefings=subs_db is not None,
            create_source_types=create_types,
            notices=tuple(notices),
        )

        self._revision += 1
        backend_lbl = "Local" if self._backend == "local" else "Server"
        section_lbl = self._section.replace("_", " ").title()
        header_line = (
            f"Watchlists · {backend_lbl} · {section_lbl} "
            f"({overview.total_sources} sources, {overview.unread_items} unread)"
        )
        status_line = (
            f"{overview.unread_items} unread · {overview.active_sources}/{overview.total_sources} active "
            f"· {overview.unread_notifications} alerts"
        )

        return WatchlistsViewSnapshot(
            revision=self._revision,
            backend=self._backend,
            section=self._section,
            header_line=header_line,
            status_line=status_line,
            partial=partial,
            error_message=error_message,
            warnings=tuple(warnings[:_MAX_WARNINGS]),
            filters=self._filters,
            capabilities=capabilities,
            watchlists=tuple(watchlists_rows),
            items=tuple(items_rows),
            selected_item_id=self._selected_item_id,
            selected_item=selected_item_detail,
            sources=tuple(sources_rows),
            selected_source_id=self._selected_source_id,
            runs=tuple(runs_rows),
            selected_run_id=self._selected_run_id,
            selected_run_detail=selected_run_detail,
            rules=tuple(rules_rows),
            selected_rule_id=self._selected_rule_id,
            notifications=tuple(notif_rows),
            selected_notification_id=self._selected_notification_id,
            briefings=tuple(briefing_rows),
            selected_briefing_id=self._selected_briefing_id,
            selected_briefing_body=selected_briefing_body,
            overview=overview,
            truncated=truncated,
        )


__all__ = [
    "WATCHLISTS_BACKENDS",
    "WATCHLISTS_ITEM_STATUS_FILTERS",
    "WATCHLISTS_MUTABLE_ITEM_STATUSES",
    "WATCHLISTS_RULE_CONDITIONS",
    "WATCHLISTS_RULE_SEVERITIES",
    "WATCHLISTS_SCOPE_KINDS",
    "WATCHLISTS_SECTIONS",
    "WATCHLISTS_SOURCE_TYPES",
    "WatchlistAlertRuleRowView",
    "WatchlistBriefingRowView",
    "WatchlistBundleRowView",
    "WatchlistItemDetailView",
    "WatchlistItemRowView",
    "WatchlistNotificationRowView",
    "WatchlistRunDetailView",
    "WatchlistRunRowView",
    "WatchlistSourceRowView",
    "WatchlistsCapabilitiesView",
    "WatchlistsCapabilityNoticeView",
    "WatchlistsChangeNotification",
    "WatchlistsCommandResult",
    "WatchlistsFilterStateView",
    "WatchlistsOverviewView",
    "WatchlistsSection",
    "WatchlistsServiceClosedError",
    "WatchlistsViewService",
    "WatchlistsViewSnapshot",
]
