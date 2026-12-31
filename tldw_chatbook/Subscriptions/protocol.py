"""Strict v3 ``watchlists.*`` control protocol models & host handler (ADR-385 Step 2).

Mirrored 1:1 by ``shell-rs/src/watchlists_protocol.rs`` and pinned by shared golden
fixtures under ``Tests/fixtures/protocol/watchlists/``.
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
from tldw_chatbook.Subscriptions.watchlists_view_service import (
    WATCHLISTS_BACKENDS,
    WATCHLISTS_ITEM_STATUS_FILTERS,
    WATCHLISTS_MUTABLE_ITEM_STATUSES,
    WATCHLISTS_RULE_CONDITIONS,
    WATCHLISTS_RULE_SEVERITIES,
    WATCHLISTS_SCOPE_KINDS,
    WATCHLISTS_SECTIONS,
    WATCHLISTS_SOURCE_TYPES,
    WatchlistAlertRuleRowView,
    WatchlistBriefingRowView,
    WatchlistBundleRowView,
    WatchlistItemDetailView,
    WatchlistItemRowView,
    WatchlistNotificationRowView,
    WatchlistRunDetailView,
    WatchlistRunRowView,
    WatchlistsCapabilitiesView,
    WatchlistsCapabilityNoticeView,
    WatchlistsChangeNotification,
    WatchlistsCommandResult,
    WatchlistsFilterStateView,
    WatchlistSourceRowView,
    WatchlistsOverviewView,
    WatchlistsServiceClosedError,
    WatchlistsViewService,
    WatchlistsViewSnapshot,
)

WATCHLISTS_PROTOCOL_SCHEMA_VERSION = 1

MAX_WATCHLISTS_BUNDLES = 100
MAX_WATCHLISTS_ITEMS = 150
MAX_WATCHLISTS_SOURCES = 150
MAX_WATCHLISTS_RUNS = 100
MAX_WATCHLISTS_RULES = 100
MAX_WATCHLISTS_NOTIFICATIONS = 100
MAX_WATCHLISTS_BRIEFINGS = 50
MAX_WATCHLISTS_TAGS = 32
MAX_WATCHLISTS_WARNINGS = 32
MAX_WATCHLISTS_CAPABILITY_NOTICES = 32
MAX_WATCHLISTS_NAMES_PER_RUN = 16
MAX_WATCHLISTS_COUNT = 1_000_000
MAX_WATCHLISTS_ID_BYTES = 160
MAX_WATCHLISTS_QUERY_BYTES = 256
MAX_WATCHLISTS_TEXT_BYTES = 1024
MAX_WATCHLISTS_BODY_BYTES = 8192
_U64_MAX = (1 << 64) - 1
_I64_MAX = (1 << 63) - 1

WATCHLISTS_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "set_section",
        "switch_backend",
        "select_scope",
        "set_filter",
        "clear_filters",
        "move_selection",
        "select_row",
        "apply_nav_context",
        "set_item_status",
        "toggle_item_star",
        "mark_all_read",
        "undo_mark_all_read",
        "create_source",
        "update_source",
        "delete_source",
        "check_source_now",
        "create_watchlist",
        "rename_watchlist",
        "delete_watchlist",
        "assign_source_watchlist",
        "cancel_run",
        "create_rule",
        "toggle_rule",
        "delete_rule",
        "mark_notification_read",
        "dismiss_notification",
    }
)
WATCHLISTS_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})
WATCHLISTS_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})
WATCHLISTS_DIRECTIONS: frozenset[str] = frozenset({"up", "down"})


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _has_forbidden_control_chars(text: str, *, allow_newlines: bool = False) -> bool:
    for ch in text:
        code = ord(ch)
        if allow_newlines and ch == "\n":
            continue
        if code < 0x20 or code == 0x7F or (0x80 <= code <= 0x9F):
            return True
    return False


def _sanitize_single_line(value: Any, *, max_bytes: int = MAX_WATCHLISTS_TEXT_BYTES) -> str:
    raw = "" if value is None else str(value)
    out: list[str] = []
    for ch in raw:
        code = ord(ch)
        if ch in ("\r", "\n", "\t"):
            out.append(" ")
        elif code < 0x20 or code == 0x7F or (0x80 <= code <= 0x9F):
            continue
        else:
            out.append(ch)
    cleaned = "".join(out).strip()
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def _sanitize_multiline(value: Any, *, max_bytes: int = MAX_WATCHLISTS_BODY_BYTES) -> str:
    raw = "" if value is None else str(value)
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for ch in normalized:
        code = ord(ch)
        if ch == "\n":
            out.append(ch)
        elif ch == "\t":
            out.append(" ")
        elif code < 0x20 or code == 0x7F or (0x80 <= code <= 0x9F):
            continue
        else:
            out.append(ch)
    cleaned = "".join(out)
    encoded = cleaned.encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _validate_envelope(message: ControlMessage, expected_type: str) -> Mapping[str, Any]:
    if not isinstance(message, ControlMessage):
        raise ControlProtocolError("invalid_message")
    if message.version != CONTROL_PROTOCOL_VERSION:
        raise ControlProtocolError("unsupported_version")
    if message.message_type != expected_type:
        raise ControlProtocolError("unexpected_message_type")
    if not isinstance(message.payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    return message.payload


def _require_exact_keys(
    data: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    non_object_code: str = "invalid_payload",
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ControlProtocolError(non_object_code)
    keys = frozenset(data.keys())
    if not keys.issubset(required | optional):
        raise ControlProtocolError("unknown_payload_field")
    if not required.issubset(keys):
        raise ControlProtocolError("invalid_payload_field")
    return data


def _validate_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_int(
    value: Any, *, min_value: int = 0, max_value: int = MAX_WATCHLISTS_COUNT
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ControlProtocolError("invalid_payload_field")
    if value < min_value or value > max_value:
        raise ControlProtocolError("invalid_payload_field")
    return value


def _validate_text(
    value: Any,
    *,
    max_bytes: int = MAX_WATCHLISTS_TEXT_BYTES,
    allow_empty: bool = True,
    allow_newlines: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if _has_forbidden_control_chars(value, allow_newlines=allow_newlines):
        raise ControlProtocolError(err_code)
    if not allow_empty and not value.strip():
        raise ControlProtocolError(err_code)
    if len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError(err_code)
    return value


def _validate_id(value: Any, *, allow_empty: bool = False) -> str:
    return _validate_text(
        value,
        max_bytes=MAX_WATCHLISTS_ID_BYTES,
        allow_empty=allow_empty,
    )


def _validate_enum(
    value: Any,
    allowed: tuple[str, ...] | frozenset[str],
    *,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ControlProtocolError(err_code)
    return value


def _validate_string_list(
    value: Any,
    *,
    max_items: int,
    max_bytes: int,
    allow_empty_items: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ControlProtocolError("invalid_payload_field")
    return tuple(
        _validate_text(item, max_bytes=max_bytes, allow_empty=allow_empty_items)
        for item in value
    )


def _validate_positive_int_list(value: Any, *, max_items: int) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ControlProtocolError("invalid_payload_field")
    return tuple(_validate_int(item, min_value=1, max_value=_I64_MAX) for item in value)


@dataclass(frozen=True)
class WatchlistsSnapshotRequest:
    refresh: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {"refresh": self.refresh}

    def to_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "watchlists.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WatchlistsSnapshotRequest:
        data = _require_exact_keys(payload, frozenset(), frozenset({"refresh"}))
        refresh = _validate_bool(data["refresh"]) if "refresh" in data else False
        return cls(refresh=refresh)

    @classmethod
    def from_message(cls, message: ControlMessage) -> WatchlistsSnapshotRequest:
        return cls.from_payload(
            _validate_envelope(message, "watchlists.snapshot.request")
        )


@dataclass(frozen=True)
class WatchlistsChangedEvent:
    revision: int
    backend: str
    section: str
    unread_items: int
    unread_notifications: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "backend": self.backend,
            "section": self.section,
            "unread_items": self.unread_items,
            "unread_notifications": self.unread_notifications,
        }

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "watchlists.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_notification(
        cls, note: WatchlistsChangeNotification
    ) -> WatchlistsChangedEvent:
        return cls(
            revision=_clamp_int(int(note.revision), 0, _U64_MAX),
            backend=note.backend if note.backend in WATCHLISTS_BACKENDS else "local",
            section=note.section if note.section in WATCHLISTS_SECTIONS else "items",
            unread_items=_clamp_int(int(note.unread_items), 0, MAX_WATCHLISTS_COUNT),
            unread_notifications=_clamp_int(
                int(note.unread_notifications), 0, MAX_WATCHLISTS_COUNT
            ),
        )

    @classmethod
    def from_snapshot(cls, snapshot: WatchlistsViewSnapshot) -> WatchlistsChangedEvent:
        return cls(
            revision=_clamp_int(int(snapshot.revision), 0, _U64_MAX),
            backend=(
                snapshot.backend if snapshot.backend in WATCHLISTS_BACKENDS else "local"
            ),
            section=(
                snapshot.section if snapshot.section in WATCHLISTS_SECTIONS else "items"
            ),
            unread_items=_clamp_int(
                int(snapshot.overview.unread_items), 0, MAX_WATCHLISTS_COUNT
            ),
            unread_notifications=_clamp_int(
                int(snapshot.overview.unread_notifications), 0, MAX_WATCHLISTS_COUNT
            ),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WatchlistsChangedEvent:
        data = _require_exact_keys(
            payload,
            frozenset(
                {
                    "revision",
                    "backend",
                    "section",
                    "unread_items",
                    "unread_notifications",
                }
            ),
        )
        return cls(
            revision=_validate_int(data["revision"], min_value=0, max_value=_U64_MAX),
            backend=_validate_enum(
                data["backend"],
                WATCHLISTS_BACKENDS,
                err_code="invalid_watchlists_backend",
            ),
            section=_validate_enum(
                data["section"],
                WATCHLISTS_SECTIONS,
                err_code="invalid_watchlists_section",
            ),
            unread_items=_validate_int(
                data["unread_items"], min_value=0, max_value=MAX_WATCHLISTS_COUNT
            ),
            unread_notifications=_validate_int(
                data["unread_notifications"],
                min_value=0,
                max_value=MAX_WATCHLISTS_COUNT,
            ),
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> WatchlistsChangedEvent:
        return cls.from_payload(_validate_envelope(message, "watchlists.changed"))


@dataclass(frozen=True)
class WatchlistsSnapshotResponse:
    schema_version: int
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

    @classmethod
    def from_view_snapshot(
        cls, snapshot: WatchlistsViewSnapshot
    ) -> WatchlistsSnapshotResponse:
        backend = (
            snapshot.backend if snapshot.backend in WATCHLISTS_BACKENDS else "local"
        )
        section = (
            snapshot.section if snapshot.section in WATCHLISTS_SECTIONS else "items"
        )
        capped_wls_list: list[WatchlistBundleRowView] = []
        valid_wl_ids: set[int] = set()
        for w in snapshot.watchlists[:MAX_WATCHLISTS_BUNDLES]:
            raw_wid = int(w.watchlist_id)
            if raw_wid <= 0:
                continue
            wid = _clamp_int(raw_wid, 1, _I64_MAX)
            if wid in valid_wl_ids:
                continue
            valid_wl_ids.add(wid)
            capped_wls_list.append(
                WatchlistBundleRowView(
                    watchlist_id=wid,
                    name=_sanitize_single_line(w.name, max_bytes=200) or "Watchlist",
                    description=_sanitize_single_line(w.description, max_bytes=512),
                    source_count=_clamp_int(int(w.source_count), 0, MAX_WATCHLISTS_COUNT),
                    unread_count=_clamp_int(int(w.unread_count), 0, MAX_WATCHLISTS_COUNT),
                    is_active=bool(w.is_active),
                )
            )
        capped_wls = tuple(capped_wls_list)

        capped_items: list[WatchlistItemRowView] = []
        valid_item_ids: set[str] = set()
        for it in snapshot.items[:MAX_WATCHLISTS_ITEMS]:
            iid = _sanitize_single_line(it.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES)
            if not iid or iid in valid_item_ids:
                continue
            valid_item_ids.add(iid)
            capped_items.append(
                WatchlistItemRowView(
                    item_id=iid,
                    numeric_id=(
                        _clamp_int(int(it.numeric_id), 1, _I64_MAX)
                        if it.numeric_id is not None and int(it.numeric_id) > 0
                        else None
                    ),
                    source_id=(
                        _clamp_int(int(it.source_id), 1, _I64_MAX)
                        if it.source_id is not None and int(it.source_id) > 0
                        else None
                    ),
                    source_name=_sanitize_single_line(it.source_name, max_bytes=256),
                    title=_sanitize_single_line(it.title, max_bytes=512)
                    or "Untitled item",
                    url=_sanitize_single_line(it.url, max_bytes=1024),
                    author=_sanitize_single_line(it.author, max_bytes=160),
                    status=_sanitize_single_line(it.status, max_bytes=32) or "new",
                    is_flagged=bool(it.is_flagged),
                    published_at=_sanitize_single_line(it.published_at, max_bytes=64),
                    summary=_sanitize_single_line(it.summary, max_bytes=512),
                    queued_for_briefing=bool(it.queued_for_briefing),
                    alert_count=_clamp_int(int(it.alert_count), 0, MAX_WATCHLISTS_COUNT),
                )
            )
        sel_item_id = _sanitize_single_line(
            snapshot.selected_item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES
        )
        if sel_item_id not in valid_item_ids:
            sel_item_id = capped_items[0].item_id if capped_items else ""

        sel_item_detail: WatchlistItemDetailView | None = None
        if snapshot.selected_item is not None and sel_item_id:
            det = snapshot.selected_item
            det_id = _sanitize_single_line(det.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES)
            if det_id == sel_item_id:
                sel_item_detail = WatchlistItemDetailView(
                    item_id=det_id,
                    numeric_id=(
                        _clamp_int(int(det.numeric_id), 1, _I64_MAX)
                        if det.numeric_id is not None and int(det.numeric_id) > 0
                        else None
                    ),
                    source_id=(
                        _clamp_int(int(det.source_id), 1, _I64_MAX)
                        if det.source_id is not None and int(det.source_id) > 0
                        else None
                    ),
                    source_name=_sanitize_single_line(det.source_name, max_bytes=256),
                    title=_sanitize_single_line(det.title, max_bytes=512)
                    or "Untitled item",
                    url=_sanitize_single_line(det.url, max_bytes=1024),
                    author=_sanitize_single_line(det.author, max_bytes=160),
                    status=_sanitize_single_line(det.status, max_bytes=32) or "new",
                    is_flagged=bool(det.is_flagged),
                    published_at=_sanitize_single_line(det.published_at, max_bytes=64),
                    content_kind=_sanitize_single_line(det.content_kind, max_bytes=32)
                    or "article",
                    content_format=_sanitize_single_line(
                        det.content_format, max_bytes=32
                    )
                    or "text",
                    content=_sanitize_multiline(
                        det.content, max_bytes=MAX_WATCHLISTS_BODY_BYTES
                    ),
                    diff_summary=_sanitize_multiline(det.diff_summary, max_bytes=2048),
                    queued_for_briefing=bool(det.queued_for_briefing),
                    alert_count=_clamp_int(
                        int(det.alert_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    can_update_status=bool(det.can_update_status),
                    can_toggle_star=bool(det.can_toggle_star),
                )

        capped_sources: list[WatchlistSourceRowView] = []
        valid_source_ids: set[str] = set()
        for src in snapshot.sources[:MAX_WATCHLISTS_SOURCES]:
            sid = _sanitize_single_line(src.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES)
            if not sid or sid in valid_source_ids:
                continue
            valid_source_ids.add(sid)
            capped_sources.append(
                WatchlistSourceRowView(
                    item_id=sid,
                    source_id=(
                        _clamp_int(int(src.source_id), 1, _I64_MAX)
                        if src.source_id is not None and int(src.source_id) > 0
                        else None
                    ),
                    name=_sanitize_single_line(src.name, max_bytes=256)
                    or "Untitled source",
                    url=_sanitize_single_line(src.url, max_bytes=1024),
                    source_type=_sanitize_single_line(src.source_type, max_bytes=32)
                    or "rss",
                    active=bool(src.active),
                    paused=bool(src.paused),
                    status_summary=_sanitize_single_line(
                        src.status_summary, max_bytes=64
                    )
                    or "active",
                    tags=tuple(
                        t
                        for t in (
                            _sanitize_single_line(tag, max_bytes=64)
                            for tag in src.tags[:MAX_WATCHLISTS_TAGS]
                        )
                        if t
                    ),
                    watchlist_ids=tuple(
                        _clamp_int(int(wid), 1, _I64_MAX)
                        for wid in src.watchlist_ids[:MAX_WATCHLISTS_BUNDLES]
                        if int(wid) > 0
                    ),
                    unread_count=_clamp_int(
                        int(src.unread_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    last_checked_at=_sanitize_single_line(
                        src.last_checked_at, max_bytes=64
                    ),
                    description=_sanitize_single_line(src.description, max_bytes=512),
                )
            )
        sel_source_id = _sanitize_single_line(
            snapshot.selected_source_id, max_bytes=MAX_WATCHLISTS_ID_BYTES
        )
        if sel_source_id not in valid_source_ids:
            sel_source_id = capped_sources[0].item_id if capped_sources else ""

        capped_runs: list[WatchlistRunRowView] = []
        valid_run_ids: set[str] = set()
        for r in snapshot.runs[:MAX_WATCHLISTS_RUNS]:
            rid = _sanitize_single_line(r.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES)
            if not rid or rid in valid_run_ids:
                continue
            valid_run_ids.add(rid)
            capped_runs.append(
                WatchlistRunRowView(
                    item_id=rid,
                    run_id=(
                        _sanitize_single_line(r.run_id, max_bytes=64)
                        or _sanitize_single_line(rid, max_bytes=64)
                        or "run"
                    ),
                    source_id=(
                        _clamp_int(int(r.source_id), 1, _I64_MAX)
                        if r.source_id is not None and int(r.source_id) > 0
                        else None
                    ),
                    source_name=_sanitize_single_line(r.source_name, max_bytes=256),
                    watchlist_names=tuple(
                        n
                        for n in (
                            _sanitize_single_line(nm, max_bytes=128)
                            for nm in r.watchlist_names[:MAX_WATCHLISTS_NAMES_PER_RUN]
                        )
                        if n
                    ),
                    status=_sanitize_single_line(r.status, max_bytes=32) or "unknown",
                    started_at=_sanitize_single_line(r.started_at, max_bytes=64),
                    finished_at=_sanitize_single_line(r.finished_at, max_bytes=64),
                    duration=_sanitize_single_line(r.duration, max_bytes=32),
                    found_count=_clamp_int(
                        int(r.found_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    processed_count=_clamp_int(
                        int(r.processed_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    filtered_count=_clamp_int(
                        int(r.filtered_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    error_count=_clamp_int(
                        int(r.error_count), 0, MAX_WATCHLISTS_COUNT
                    ),
                    error_msg=_sanitize_single_line(r.error_msg, max_bytes=512),
                    next_action=_sanitize_single_line(r.next_action, max_bytes=256),
                    can_cancel=bool(r.can_cancel),
                )
            )
        sel_run_id = _sanitize_single_line(
            snapshot.selected_run_id, max_bytes=MAX_WATCHLISTS_ID_BYTES
        )
        if sel_run_id not in valid_run_ids:
            sel_run_id = capped_runs[0].item_id if capped_runs else ""

        sel_run_detail: WatchlistRunDetailView | None = None
        if snapshot.selected_run_detail is not None and sel_run_id:
            rd = snapshot.selected_run_detail
            rd_id = _sanitize_single_line(rd.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES)
            if rd_id == sel_run_id:
                sel_run_detail = WatchlistRunDetailView(
                    item_id=rd_id,
                    run_id=(
                        _sanitize_single_line(rd.run_id, max_bytes=64)
                        or _sanitize_single_line(rd_id, max_bytes=64)
                        or "run"
                    ),
                    status=_sanitize_single_line(rd.status, max_bytes=32) or "unknown",
                    source_name=_sanitize_single_line(rd.source_name, max_bytes=256),
                    duration=_sanitize_single_line(rd.duration, max_bytes=32),
                    error_msg=_sanitize_single_line(rd.error_msg, max_bytes=512),
                    next_action=_sanitize_single_line(rd.next_action, max_bytes=256),
                    log_text=_sanitize_multiline(rd.log_text, max_bytes=4096),
                    truncated=bool(rd.truncated),
                )

        capped_rules: list[WatchlistAlertRuleRowView] = []
        valid_rule_ids: set[str] = set()
        for rule in snapshot.rules[:MAX_WATCHLISTS_RULES]:
            rl_id = _sanitize_single_line(
                rule.item_id, max_bytes=MAX_WATCHLISTS_ID_BYTES
            )
            if not rl_id or rl_id in valid_rule_ids:
                continue
            valid_rule_ids.add(rl_id)
            capped_rules.append(
                WatchlistAlertRuleRowView(
                    item_id=rl_id,
                    rule_id=(
                        _sanitize_single_line(rule.rule_id, max_bytes=64)
                        or _sanitize_single_line(rl_id, max_bytes=64)
                        or "rule"
                    ),
                    name=_sanitize_single_line(rule.name, max_bytes=200)
                    or "Untitled rule",
                    condition_type=_sanitize_single_line(
                        rule.condition_type, max_bytes=64
                    )
                    or "run_failed",
                    severity=_sanitize_single_line(rule.severity, max_bytes=32)
                    or "warning",
                    enabled=bool(rule.enabled),
                    job_id=(
                        _clamp_int(int(rule.job_id), 1, _I64_MAX)
                        if rule.job_id is not None and int(rule.job_id) > 0
                        else None
                    ),
                    updated_at=_sanitize_single_line(rule.updated_at, max_bytes=64),
                )
            )
        sel_rule_id = _sanitize_single_line(
            snapshot.selected_rule_id, max_bytes=MAX_WATCHLISTS_ID_BYTES
        )
        if sel_rule_id not in valid_rule_ids:
            sel_rule_id = capped_rules[0].item_id if capped_rules else ""

        capped_notifs: list[WatchlistNotificationRowView] = []
        valid_nids: set[int] = set()
        for n in snapshot.notifications[:MAX_WATCHLISTS_NOTIFICATIONS]:
            raw_nid = int(n.notification_id)
            if raw_nid <= 0:
                continue
            nid = _clamp_int(raw_nid, 1, _I64_MAX)
            if nid in valid_nids:
                continue
            valid_nids.add(nid)
            capped_notifs.append(
                WatchlistNotificationRowView(
                    notification_id=nid,
                    title=_sanitize_single_line(n.title, max_bytes=256)
                    or "Notification",
                    message=_sanitize_single_line(n.message, max_bytes=512),
                    category=_sanitize_single_line(n.category, max_bytes=64),
                    severity=_sanitize_single_line(n.severity, max_bytes=32) or "info",
                    is_read=bool(n.is_read),
                    source_backend=_sanitize_single_line(
                        n.source_backend, max_bytes=32
                    )
                    or "local",
                    created_at=_sanitize_single_line(n.created_at, max_bytes=64),
                )
            )
        sel_nid = (
            snapshot.selected_notification_id
            if snapshot.selected_notification_id in valid_nids
            else (capped_notifs[0].notification_id if capped_notifs else None)
        )

        capped_briefings: list[WatchlistBriefingRowView] = []
        valid_bids: set[int] = set()
        for b in snapshot.briefings[:MAX_WATCHLISTS_BRIEFINGS]:
            raw_bid = int(b.briefing_id)
            if raw_bid <= 0:
                continue
            bid = _clamp_int(raw_bid, 1, _I64_MAX)
            if bid in valid_bids:
                continue
            valid_bids.add(bid)
            capped_briefings.append(
                WatchlistBriefingRowView(
                    briefing_id=bid,
                    watchlist_id=(
                        _clamp_int(int(b.watchlist_id), 1, _I64_MAX)
                        if b.watchlist_id is not None and int(b.watchlist_id) > 0
                        else None
                    ),
                    watchlist_name=_sanitize_single_line(
                        b.watchlist_name, max_bytes=200
                    ),
                    title=_sanitize_single_line(b.title, max_bytes=256)
                    or f"Briefing #{bid}",
                    status=_sanitize_single_line(b.status, max_bytes=32) or "complete",
                    created_at=_sanitize_single_line(b.created_at, max_bytes=64),
                    summary=_sanitize_single_line(b.summary, max_bytes=300),
                )
            )
        sel_bid = (
            snapshot.selected_briefing_id
            if snapshot.selected_briefing_id in valid_bids
            else (capped_briefings[0].briefing_id if capped_briefings else None)
        )
        sel_briefing_body = (
            _sanitize_multiline(
                snapshot.selected_briefing_body, max_bytes=MAX_WATCHLISTS_BODY_BYTES
            )
            if sel_bid is not None
            else ""
        )

        filters = WatchlistsFilterStateView(
            scope_kind=(
                snapshot.filters.scope_kind
                if snapshot.filters.scope_kind in WATCHLISTS_SCOPE_KINDS
                else "all"
            ),
            watchlist_id=(
                _clamp_int(int(snapshot.filters.watchlist_id), 1, _I64_MAX)
                if snapshot.filters.watchlist_id is not None
                and int(snapshot.filters.watchlist_id) > 0
                else None
            ),
            source_id=(
                _clamp_int(int(snapshot.filters.source_id), 1, _I64_MAX)
                if snapshot.filters.source_id is not None
                and int(snapshot.filters.source_id) > 0
                else None
            ),
            item_status=(
                snapshot.filters.item_status
                if snapshot.filters.item_status in WATCHLISTS_ITEM_STATUS_FILTERS
                else "all"
            ),
            query=_sanitize_single_line(
                snapshot.filters.query, max_bytes=MAX_WATCHLISTS_QUERY_BYTES
            ),
            unread_notifications_only=bool(snapshot.filters.unread_notifications_only),
        )

        caps = WatchlistsCapabilitiesView(
            local_available=bool(snapshot.capabilities.local_available),
            server_available=bool(snapshot.capabilities.server_available),
            server_configured=bool(snapshot.capabilities.server_configured),
            can_switch_backend=bool(snapshot.capabilities.can_switch_backend),
            supports_items=bool(snapshot.capabilities.supports_items),
            supports_bundles=bool(snapshot.capabilities.supports_bundles),
            supports_notifications=bool(snapshot.capabilities.supports_notifications),
            supports_briefings=bool(snapshot.capabilities.supports_briefings),
            create_source_types=tuple(
                t
                for t in snapshot.capabilities.create_source_types[:16]
                if t in WATCHLISTS_SOURCE_TYPES
            ),
            notices=tuple(
                WatchlistsCapabilityNoticeView(
                    operation_id=_sanitize_single_line(n.operation_id, max_bytes=128)
                    or "capability",
                    source=(
                        n.source if n.source in WATCHLISTS_BACKENDS else backend
                    ),
                    supported=bool(n.supported),
                    reason_code=_sanitize_single_line(n.reason_code, max_bytes=64),
                    user_message=_sanitize_single_line(n.user_message, max_bytes=512),
                )
                for n in snapshot.capabilities.notices[
                    :MAX_WATCHLISTS_CAPABILITY_NOTICES
                ]
            ),
        )

        ov = snapshot.overview
        overview = WatchlistsOverviewView(
            total_watchlists=_clamp_int(
                int(ov.total_watchlists), 0, MAX_WATCHLISTS_COUNT
            ),
            total_sources=_clamp_int(int(ov.total_sources), 0, MAX_WATCHLISTS_COUNT),
            active_sources=_clamp_int(int(ov.active_sources), 0, MAX_WATCHLISTS_COUNT),
            paused_sources=_clamp_int(int(ov.paused_sources), 0, MAX_WATCHLISTS_COUNT),
            unread_items=_clamp_int(int(ov.unread_items), 0, MAX_WATCHLISTS_COUNT),
            starred_items=_clamp_int(int(ov.starred_items), 0, MAX_WATCHLISTS_COUNT),
            total_runs=_clamp_int(int(ov.total_runs), 0, MAX_WATCHLISTS_COUNT),
            failed_runs=_clamp_int(int(ov.failed_runs), 0, MAX_WATCHLISTS_COUNT),
            active_rules=_clamp_int(int(ov.active_rules), 0, MAX_WATCHLISTS_COUNT),
            unread_notifications=_clamp_int(
                int(ov.unread_notifications), 0, MAX_WATCHLISTS_COUNT
            ),
            total_briefings=_clamp_int(
                int(ov.total_briefings), 0, MAX_WATCHLISTS_COUNT
            ),
            can_undo_mark_all_read=bool(ov.can_undo_mark_all_read),
        )

        was_truncated = (
            bool(snapshot.truncated)
            or len(snapshot.watchlists) > MAX_WATCHLISTS_BUNDLES
            or len(snapshot.items) > MAX_WATCHLISTS_ITEMS
            or len(snapshot.sources) > MAX_WATCHLISTS_SOURCES
            or len(snapshot.runs) > MAX_WATCHLISTS_RUNS
            or len(snapshot.rules) > MAX_WATCHLISTS_RULES
            or len(snapshot.notifications) > MAX_WATCHLISTS_NOTIFICATIONS
            or len(snapshot.briefings) > MAX_WATCHLISTS_BRIEFINGS
        )

        return cls(
            schema_version=WATCHLISTS_PROTOCOL_SCHEMA_VERSION,
            revision=_clamp_int(int(snapshot.revision), 0, _U64_MAX),
            backend=backend,
            section=section,
            header_line=_sanitize_single_line(snapshot.header_line, max_bytes=512),
            status_line=_sanitize_single_line(snapshot.status_line, max_bytes=512),
            partial=bool(snapshot.partial),
            error_message=_sanitize_single_line(snapshot.error_message, max_bytes=512),
            warnings=tuple(
                w
                for w in (
                    _sanitize_single_line(msg, max_bytes=512)
                    for msg in snapshot.warnings[:MAX_WATCHLISTS_WARNINGS]
                )
                if w
            ),
            filters=filters,
            capabilities=caps,
            watchlists=capped_wls,
            items=tuple(capped_items),
            selected_item_id=sel_item_id,
            selected_item=sel_item_detail,
            sources=tuple(capped_sources),
            selected_source_id=sel_source_id,
            runs=tuple(capped_runs),
            selected_run_id=sel_run_id,
            selected_run_detail=sel_run_detail,
            rules=tuple(capped_rules),
            selected_rule_id=sel_rule_id,
            notifications=tuple(capped_notifs),
            selected_notification_id=sel_nid,
            briefings=tuple(capped_briefings),
            selected_briefing_id=sel_bid,
            selected_briefing_body=sel_briefing_body,
            overview=overview,
            truncated=was_truncated,
        )

    def to_payload(self) -> dict[str, Any]:
        filters_dict: dict[str, Any] = {
            "scope_kind": self.filters.scope_kind,
            "item_status": self.filters.item_status,
            "query": self.filters.query,
            "unread_notifications_only": self.filters.unread_notifications_only,
        }
        if self.filters.watchlist_id is not None:
            filters_dict["watchlist_id"] = self.filters.watchlist_id
        if self.filters.source_id is not None:
            filters_dict["source_id"] = self.filters.source_id

        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "backend": self.backend,
            "section": self.section,
            "header_line": self.header_line,
            "status_line": self.status_line,
            "partial": self.partial,
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "filters": filters_dict,
            "capabilities": {
                "local_available": self.capabilities.local_available,
                "server_available": self.capabilities.server_available,
                "server_configured": self.capabilities.server_configured,
                "can_switch_backend": self.capabilities.can_switch_backend,
                "supports_items": self.capabilities.supports_items,
                "supports_bundles": self.capabilities.supports_bundles,
                "supports_notifications": self.capabilities.supports_notifications,
                "supports_briefings": self.capabilities.supports_briefings,
                "create_source_types": list(self.capabilities.create_source_types),
                "notices": [
                    {
                        "operation_id": n.operation_id,
                        "source": n.source,
                        "supported": n.supported,
                        "reason_code": n.reason_code,
                        "user_message": n.user_message,
                    }
                    for n in self.capabilities.notices
                ],
            },
            "watchlists": [
                {
                    "watchlist_id": w.watchlist_id,
                    "name": w.name,
                    "description": w.description,
                    "source_count": w.source_count,
                    "unread_count": w.unread_count,
                    "is_active": w.is_active,
                }
                for w in self.watchlists
            ],
            "items": [_item_row_to_dict(r) for r in self.items],
            "selected_item_id": self.selected_item_id,
            "sources": [_source_row_to_dict(s) for s in self.sources],
            "selected_source_id": self.selected_source_id,
            "runs": [_run_row_to_dict(r) for r in self.runs],
            "selected_run_id": self.selected_run_id,
            "rules": [_rule_row_to_dict(r) for r in self.rules],
            "selected_rule_id": self.selected_rule_id,
            "notifications": [
                {
                    "notification_id": n.notification_id,
                    "title": n.title,
                    "message": n.message,
                    "category": n.category,
                    "severity": n.severity,
                    "is_read": n.is_read,
                    "source_backend": n.source_backend,
                    "created_at": n.created_at,
                }
                for n in self.notifications
            ],
            "briefings": [_briefing_row_to_dict(b) for b in self.briefings],
            "selected_briefing_body": self.selected_briefing_body,
            "overview": {
                "total_watchlists": self.overview.total_watchlists,
                "total_sources": self.overview.total_sources,
                "active_sources": self.overview.active_sources,
                "paused_sources": self.overview.paused_sources,
                "unread_items": self.overview.unread_items,
                "starred_items": self.overview.starred_items,
                "total_runs": self.overview.total_runs,
                "failed_runs": self.overview.failed_runs,
                "active_rules": self.overview.active_rules,
                "unread_notifications": self.overview.unread_notifications,
                "total_briefings": self.overview.total_briefings,
                "can_undo_mark_all_read": self.overview.can_undo_mark_all_read,
            },
            "truncated": self.truncated,
        }
        if self.selected_item is not None:
            payload["selected_item"] = _item_detail_to_dict(self.selected_item)
        if self.selected_run_detail is not None:
            payload["selected_run_detail"] = {
                "item_id": self.selected_run_detail.item_id,
                "run_id": self.selected_run_detail.run_id,
                "status": self.selected_run_detail.status,
                "source_name": self.selected_run_detail.source_name,
                "duration": self.selected_run_detail.duration,
                "error_msg": self.selected_run_detail.error_msg,
                "next_action": self.selected_run_detail.next_action,
                "log_text": self.selected_run_detail.log_text,
                "truncated": self.selected_run_detail.truncated,
            }
        if self.selected_notification_id is not None:
            payload["selected_notification_id"] = self.selected_notification_id
        if self.selected_briefing_id is not None:
            payload["selected_briefing_id"] = self.selected_briefing_id
        return payload

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "watchlists.snapshot.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WatchlistsSnapshotResponse:
        d = _require_exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "revision",
                    "backend",
                    "section",
                    "header_line",
                    "status_line",
                    "partial",
                    "error_message",
                    "warnings",
                    "filters",
                    "capabilities",
                    "watchlists",
                    "items",
                    "selected_item_id",
                    "sources",
                    "selected_source_id",
                    "runs",
                    "selected_run_id",
                    "rules",
                    "selected_rule_id",
                    "notifications",
                    "briefings",
                    "selected_briefing_body",
                    "overview",
                    "truncated",
                }
            ),
            frozenset(
                {
                    "selected_item",
                    "selected_run_detail",
                    "selected_notification_id",
                    "selected_briefing_id",
                }
            ),
        )
        schema_version = _validate_int(d["schema_version"], min_value=1, max_value=1)
        revision = _validate_int(d["revision"], min_value=0, max_value=_U64_MAX)
        backend = _validate_enum(
            d["backend"], WATCHLISTS_BACKENDS, err_code="invalid_watchlists_backend"
        )
        section = _validate_enum(
            d["section"], WATCHLISTS_SECTIONS, err_code="invalid_watchlists_section"
        )
        header_line = _validate_text(d["header_line"], max_bytes=512)
        status_line = _validate_text(d["status_line"], max_bytes=512)
        partial = _validate_bool(d["partial"])
        error_message = _validate_text(d["error_message"], max_bytes=512)
        warnings = _validate_string_list(
            d["warnings"], max_items=MAX_WATCHLISTS_WARNINGS, max_bytes=512
        )
        filters = _parse_filters(d["filters"])
        capabilities = _parse_capabilities(d["capabilities"])
        watchlists = _parse_watchlists(d["watchlists"])
        items = _parse_items(d["items"])
        selected_item_id = _validate_id(d["selected_item_id"], allow_empty=True)
        item_ids = {r.item_id for r in items}
        if selected_item_id and selected_item_id not in item_ids:
            raise ControlProtocolError("invalid_payload_field")
        selected_item = (
            _parse_item_detail(d["selected_item"]) if "selected_item" in d else None
        )
        if selected_item is not None and selected_item.item_id != selected_item_id:
            raise ControlProtocolError("invalid_payload_field")

        sources = _parse_sources(d["sources"])
        selected_source_id = _validate_id(d["selected_source_id"], allow_empty=True)
        if selected_source_id and selected_source_id not in {
            s.item_id for s in sources
        }:
            raise ControlProtocolError("invalid_payload_field")

        runs = _parse_runs(d["runs"])
        selected_run_id = _validate_id(d["selected_run_id"], allow_empty=True)
        if selected_run_id and selected_run_id not in {r.item_id for r in runs}:
            raise ControlProtocolError("invalid_payload_field")
        selected_run_detail = (
            _parse_run_detail(d["selected_run_detail"])
            if "selected_run_detail" in d
            else None
        )
        if (
            selected_run_detail is not None
            and selected_run_detail.item_id != selected_run_id
        ):
            raise ControlProtocolError("invalid_payload_field")

        rules = _parse_rules(d["rules"])
        selected_rule_id = _validate_id(d["selected_rule_id"], allow_empty=True)
        if selected_rule_id and selected_rule_id not in {r.item_id for r in rules}:
            raise ControlProtocolError("invalid_payload_field")

        notifications = _parse_notifications(d["notifications"])
        selected_notification_id = (
            _validate_int(d["selected_notification_id"], min_value=1, max_value=_I64_MAX)
            if "selected_notification_id" in d
            else None
        )
        if selected_notification_id is not None and selected_notification_id not in {
            n.notification_id for n in notifications
        }:
            raise ControlProtocolError("invalid_payload_field")

        briefings = _parse_briefings(d["briefings"])
        selected_briefing_id = (
            _validate_int(d["selected_briefing_id"], min_value=1, max_value=_I64_MAX)
            if "selected_briefing_id" in d
            else None
        )
        if selected_briefing_id is not None and selected_briefing_id not in {
            b.briefing_id for b in briefings
        }:
            raise ControlProtocolError("invalid_payload_field")
        selected_briefing_body = _validate_text(
            d["selected_briefing_body"],
            max_bytes=MAX_WATCHLISTS_BODY_BYTES,
            allow_newlines=True,
        )
        if selected_briefing_id is None and selected_briefing_body:
            raise ControlProtocolError("invalid_payload_field")
        overview = _parse_overview(d["overview"])
        truncated = _validate_bool(d["truncated"])

        return cls(
            schema_version=schema_version,
            revision=revision,
            backend=backend,
            section=section,
            header_line=header_line,
            status_line=status_line,
            partial=partial,
            error_message=error_message,
            warnings=warnings,
            filters=filters,
            capabilities=capabilities,
            watchlists=watchlists,
            items=items,
            selected_item_id=selected_item_id,
            selected_item=selected_item,
            sources=sources,
            selected_source_id=selected_source_id,
            runs=runs,
            selected_run_id=selected_run_id,
            selected_run_detail=selected_run_detail,
            rules=rules,
            selected_rule_id=selected_rule_id,
            notifications=notifications,
            selected_notification_id=selected_notification_id,
            briefings=briefings,
            selected_briefing_id=selected_briefing_id,
            selected_briefing_body=selected_briefing_body,
            overview=overview,
            truncated=truncated,
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> WatchlistsSnapshotResponse:
        return cls.from_payload(
            _validate_envelope(message, "watchlists.snapshot.response")
        )


def _item_row_to_dict(r: WatchlistItemRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": r.item_id,
        "source_name": r.source_name,
        "title": r.title,
        "url": r.url,
        "author": r.author,
        "status": r.status,
        "is_flagged": r.is_flagged,
        "published_at": r.published_at,
        "summary": r.summary,
        "queued_for_briefing": r.queued_for_briefing,
        "alert_count": r.alert_count,
    }
    if r.numeric_id is not None:
        out["numeric_id"] = r.numeric_id
    if r.source_id is not None:
        out["source_id"] = r.source_id
    return out


def _item_detail_to_dict(d: WatchlistItemDetailView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": d.item_id,
        "source_name": d.source_name,
        "title": d.title,
        "url": d.url,
        "author": d.author,
        "status": d.status,
        "is_flagged": d.is_flagged,
        "published_at": d.published_at,
        "content_kind": d.content_kind,
        "content_format": d.content_format,
        "content": d.content,
        "diff_summary": d.diff_summary,
        "queued_for_briefing": d.queued_for_briefing,
        "alert_count": d.alert_count,
        "can_update_status": d.can_update_status,
        "can_toggle_star": d.can_toggle_star,
    }
    if d.numeric_id is not None:
        out["numeric_id"] = d.numeric_id
    if d.source_id is not None:
        out["source_id"] = d.source_id
    return out


def _source_row_to_dict(s: WatchlistSourceRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": s.item_id,
        "name": s.name,
        "url": s.url,
        "source_type": s.source_type,
        "active": s.active,
        "paused": s.paused,
        "status_summary": s.status_summary,
        "tags": list(s.tags),
        "watchlist_ids": list(s.watchlist_ids),
        "unread_count": s.unread_count,
        "last_checked_at": s.last_checked_at,
        "description": s.description,
    }
    if s.source_id is not None:
        out["source_id"] = s.source_id
    return out


def _run_row_to_dict(r: WatchlistRunRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": r.item_id,
        "run_id": r.run_id,
        "source_name": r.source_name,
        "watchlist_names": list(r.watchlist_names),
        "status": r.status,
        "started_at": r.started_at,
        "finished_at": r.finished_at,
        "duration": r.duration,
        "found_count": r.found_count,
        "processed_count": r.processed_count,
        "filtered_count": r.filtered_count,
        "error_count": r.error_count,
        "error_msg": r.error_msg,
        "next_action": r.next_action,
        "can_cancel": r.can_cancel,
    }
    if r.source_id is not None:
        out["source_id"] = r.source_id
    return out


def _rule_row_to_dict(r: WatchlistAlertRuleRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": r.item_id,
        "rule_id": r.rule_id,
        "name": r.name,
        "condition_type": r.condition_type,
        "severity": r.severity,
        "enabled": r.enabled,
        "updated_at": r.updated_at,
    }
    if r.job_id is not None:
        out["job_id"] = r.job_id
    return out


def _briefing_row_to_dict(b: WatchlistBriefingRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "briefing_id": b.briefing_id,
        "watchlist_name": b.watchlist_name,
        "title": b.title,
        "status": b.status,
        "created_at": b.created_at,
        "summary": b.summary,
    }
    if b.watchlist_id is not None:
        out["watchlist_id"] = b.watchlist_id
    return out


def _parse_filters(raw: Any) -> WatchlistsFilterStateView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {"scope_kind", "item_status", "query", "unread_notifications_only"}
        ),
        frozenset({"watchlist_id", "source_id"}),
        non_object_code="invalid_payload_field",
    )
    return WatchlistsFilterStateView(
        scope_kind=_validate_enum(d["scope_kind"], WATCHLISTS_SCOPE_KINDS),
        watchlist_id=(
            _validate_int(d["watchlist_id"], min_value=1, max_value=_I64_MAX)
            if "watchlist_id" in d
            else None
        ),
        source_id=(
            _validate_int(d["source_id"], min_value=1, max_value=_I64_MAX)
            if "source_id" in d
            else None
        ),
        item_status=_validate_enum(d["item_status"], WATCHLISTS_ITEM_STATUS_FILTERS),
        query=_validate_text(d["query"], max_bytes=MAX_WATCHLISTS_QUERY_BYTES),
        unread_notifications_only=_validate_bool(d["unread_notifications_only"]),
    )


def _parse_capabilities(raw: Any) -> WatchlistsCapabilitiesView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {
                "local_available",
                "server_available",
                "server_configured",
                "can_switch_backend",
                "supports_items",
                "supports_bundles",
                "supports_notifications",
                "supports_briefings",
                "create_source_types",
                "notices",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    raw_types = d["create_source_types"]
    if not isinstance(raw_types, list) or len(raw_types) > 16:
        raise ControlProtocolError("invalid_payload_field")
    create_types = tuple(
        _validate_enum(t, WATCHLISTS_SOURCE_TYPES) for t in raw_types
    )
    raw_notices = d["notices"]
    if not isinstance(raw_notices, list) or len(raw_notices) > MAX_WATCHLISTS_CAPABILITY_NOTICES:
        raise ControlProtocolError("invalid_payload_field")
    notices: list[WatchlistsCapabilityNoticeView] = []
    for n in raw_notices:
        nd = _require_exact_keys(
            n,
            frozenset(
                {"operation_id", "source", "supported", "reason_code", "user_message"}
            ),
            non_object_code="invalid_payload_field",
        )
        notices.append(
            WatchlistsCapabilityNoticeView(
                operation_id=_validate_text(
                    nd["operation_id"], max_bytes=128, allow_empty=False
                ),
                source=_validate_enum(
                    nd["source"],
                    WATCHLISTS_BACKENDS,
                    err_code="invalid_watchlists_backend",
                ),
                supported=_validate_bool(nd["supported"]),
                reason_code=_validate_text(nd["reason_code"], max_bytes=64),
                user_message=_validate_text(nd["user_message"], max_bytes=512),
            )
        )
    return WatchlistsCapabilitiesView(
        local_available=_validate_bool(d["local_available"]),
        server_available=_validate_bool(d["server_available"]),
        server_configured=_validate_bool(d["server_configured"]),
        can_switch_backend=_validate_bool(d["can_switch_backend"]),
        supports_items=_validate_bool(d["supports_items"]),
        supports_bundles=_validate_bool(d["supports_bundles"]),
        supports_notifications=_validate_bool(d["supports_notifications"]),
        supports_briefings=_validate_bool(d["supports_briefings"]),
        create_source_types=create_types,
        notices=tuple(notices),
    )


def _parse_watchlists(raw: Any) -> tuple[WatchlistBundleRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_BUNDLES:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistBundleRowView] = []
    seen: set[int] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "watchlist_id",
                    "name",
                    "description",
                    "source_count",
                    "unread_count",
                    "is_active",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        wid = _validate_int(d["watchlist_id"], min_value=1, max_value=_I64_MAX)
        if wid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(wid)
        out.append(
            WatchlistBundleRowView(
                watchlist_id=wid,
                name=_validate_text(d["name"], max_bytes=200, allow_empty=False),
                description=_validate_text(d["description"], max_bytes=512),
                source_count=_validate_int(d["source_count"]),
                unread_count=_validate_int(d["unread_count"]),
                is_active=_validate_bool(d["is_active"]),
            )
        )
    return tuple(out)


def _parse_items(raw: Any) -> tuple[WatchlistItemRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_ITEMS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistItemRowView] = []
    seen: set[str] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "item_id",
                    "source_name",
                    "title",
                    "url",
                    "author",
                    "status",
                    "is_flagged",
                    "published_at",
                    "summary",
                    "queued_for_briefing",
                    "alert_count",
                }
            ),
            frozenset({"numeric_id", "source_id"}),
            non_object_code="invalid_payload_field",
        )
        iid = _validate_id(d["item_id"])
        if iid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(iid)
        out.append(
            WatchlistItemRowView(
                item_id=iid,
                numeric_id=(
                    _validate_int(d["numeric_id"], min_value=1, max_value=_I64_MAX)
                    if "numeric_id" in d
                    else None
                ),
                source_id=(
                    _validate_int(d["source_id"], min_value=1, max_value=_I64_MAX)
                    if "source_id" in d
                    else None
                ),
                source_name=_validate_text(d["source_name"], max_bytes=256),
                title=_validate_text(d["title"], max_bytes=512, allow_empty=False),
                url=_validate_text(d["url"], max_bytes=1024),
                author=_validate_text(d["author"], max_bytes=160),
                status=_validate_text(d["status"], max_bytes=32, allow_empty=False),
                is_flagged=_validate_bool(d["is_flagged"]),
                published_at=_validate_text(d["published_at"], max_bytes=64),
                summary=_validate_text(d["summary"], max_bytes=512),
                queued_for_briefing=_validate_bool(d["queued_for_briefing"]),
                alert_count=_validate_int(d["alert_count"]),
            )
        )
    return tuple(out)


def _parse_item_detail(raw: Any) -> WatchlistItemDetailView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {
                "item_id",
                "source_name",
                "title",
                "url",
                "author",
                "status",
                "is_flagged",
                "published_at",
                "content_kind",
                "content_format",
                "content",
                "diff_summary",
                "queued_for_briefing",
                "alert_count",
                "can_update_status",
                "can_toggle_star",
            }
        ),
        frozenset({"numeric_id", "source_id"}),
        non_object_code="invalid_payload_field",
    )
    return WatchlistItemDetailView(
        item_id=_validate_id(d["item_id"]),
        numeric_id=(
            _validate_int(d["numeric_id"], min_value=1, max_value=_I64_MAX)
            if "numeric_id" in d
            else None
        ),
        source_id=(
            _validate_int(d["source_id"], min_value=1, max_value=_I64_MAX)
            if "source_id" in d
            else None
        ),
        source_name=_validate_text(d["source_name"], max_bytes=256),
        title=_validate_text(d["title"], max_bytes=512, allow_empty=False),
        url=_validate_text(d["url"], max_bytes=1024),
        author=_validate_text(d["author"], max_bytes=160),
        status=_validate_text(d["status"], max_bytes=32, allow_empty=False),
        is_flagged=_validate_bool(d["is_flagged"]),
        published_at=_validate_text(d["published_at"], max_bytes=64),
        content_kind=_validate_text(d["content_kind"], max_bytes=32, allow_empty=False),
        content_format=_validate_text(
            d["content_format"], max_bytes=32, allow_empty=False
        ),
        content=_validate_text(
            d["content"], max_bytes=MAX_WATCHLISTS_BODY_BYTES, allow_newlines=True
        ),
        diff_summary=_validate_text(
            d["diff_summary"], max_bytes=2048, allow_newlines=True
        ),
        queued_for_briefing=_validate_bool(d["queued_for_briefing"]),
        alert_count=_validate_int(d["alert_count"]),
        can_update_status=_validate_bool(d["can_update_status"]),
        can_toggle_star=_validate_bool(d["can_toggle_star"]),
    )


def _parse_sources(raw: Any) -> tuple[WatchlistSourceRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_SOURCES:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistSourceRowView] = []
    seen: set[str] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "item_id",
                    "name",
                    "url",
                    "source_type",
                    "active",
                    "paused",
                    "status_summary",
                    "tags",
                    "watchlist_ids",
                    "unread_count",
                    "last_checked_at",
                    "description",
                }
            ),
            frozenset({"source_id"}),
            non_object_code="invalid_payload_field",
        )
        sid = _validate_id(d["item_id"])
        if sid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(sid)
        out.append(
            WatchlistSourceRowView(
                item_id=sid,
                source_id=(
                    _validate_int(d["source_id"], min_value=1, max_value=_I64_MAX)
                    if "source_id" in d
                    else None
                ),
                name=_validate_text(d["name"], max_bytes=256, allow_empty=False),
                url=_validate_text(d["url"], max_bytes=1024),
                source_type=_validate_text(
                    d["source_type"], max_bytes=32, allow_empty=False
                ),
                active=_validate_bool(d["active"]),
                paused=_validate_bool(d["paused"]),
                status_summary=_validate_text(
                    d["status_summary"], max_bytes=64, allow_empty=False
                ),
                tags=_validate_string_list(
                    d["tags"], max_items=MAX_WATCHLISTS_TAGS, max_bytes=64
                ),
                watchlist_ids=_validate_positive_int_list(
                    d["watchlist_ids"], max_items=MAX_WATCHLISTS_BUNDLES
                ),
                unread_count=_validate_int(d["unread_count"]),
                last_checked_at=_validate_text(d["last_checked_at"], max_bytes=64),
                description=_validate_text(d["description"], max_bytes=512),
            )
        )
    return tuple(out)


def _parse_runs(raw: Any) -> tuple[WatchlistRunRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_RUNS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistRunRowView] = []
    seen: set[str] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "item_id",
                    "run_id",
                    "source_name",
                    "watchlist_names",
                    "status",
                    "started_at",
                    "finished_at",
                    "duration",
                    "found_count",
                    "processed_count",
                    "filtered_count",
                    "error_count",
                    "error_msg",
                    "next_action",
                    "can_cancel",
                }
            ),
            frozenset({"source_id"}),
            non_object_code="invalid_payload_field",
        )
        rid = _validate_id(d["item_id"])
        if rid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(rid)
        out.append(
            WatchlistRunRowView(
                item_id=rid,
                run_id=_validate_text(d["run_id"], max_bytes=64, allow_empty=False),
                source_id=(
                    _validate_int(d["source_id"], min_value=1, max_value=_I64_MAX)
                    if "source_id" in d
                    else None
                ),
                source_name=_validate_text(d["source_name"], max_bytes=256),
                watchlist_names=_validate_string_list(
                    d["watchlist_names"],
                    max_items=MAX_WATCHLISTS_NAMES_PER_RUN,
                    max_bytes=128,
                ),
                status=_validate_text(d["status"], max_bytes=32, allow_empty=False),
                started_at=_validate_text(d["started_at"], max_bytes=64),
                finished_at=_validate_text(d["finished_at"], max_bytes=64),
                duration=_validate_text(d["duration"], max_bytes=32),
                found_count=_validate_int(d["found_count"]),
                processed_count=_validate_int(d["processed_count"]),
                filtered_count=_validate_int(d["filtered_count"]),
                error_count=_validate_int(d["error_count"]),
                error_msg=_validate_text(d["error_msg"], max_bytes=512),
                next_action=_validate_text(d["next_action"], max_bytes=256),
                can_cancel=_validate_bool(d["can_cancel"]),
            )
        )
    return tuple(out)


def _parse_run_detail(raw: Any) -> WatchlistRunDetailView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {
                "item_id",
                "run_id",
                "status",
                "source_name",
                "duration",
                "error_msg",
                "next_action",
                "log_text",
                "truncated",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    return WatchlistRunDetailView(
        item_id=_validate_id(d["item_id"]),
        run_id=_validate_text(d["run_id"], max_bytes=64, allow_empty=False),
        status=_validate_text(d["status"], max_bytes=32, allow_empty=False),
        source_name=_validate_text(d["source_name"], max_bytes=256),
        duration=_validate_text(d["duration"], max_bytes=32),
        error_msg=_validate_text(d["error_msg"], max_bytes=512),
        next_action=_validate_text(d["next_action"], max_bytes=256),
        log_text=_validate_text(d["log_text"], max_bytes=4096, allow_newlines=True),
        truncated=_validate_bool(d["truncated"]),
    )


def _parse_rules(raw: Any) -> tuple[WatchlistAlertRuleRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_RULES:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistAlertRuleRowView] = []
    seen: set[str] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "item_id",
                    "rule_id",
                    "name",
                    "condition_type",
                    "severity",
                    "enabled",
                    "updated_at",
                }
            ),
            frozenset({"job_id"}),
            non_object_code="invalid_payload_field",
        )
        rid = _validate_id(d["item_id"])
        if rid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(rid)
        out.append(
            WatchlistAlertRuleRowView(
                item_id=rid,
                rule_id=_validate_text(d["rule_id"], max_bytes=64, allow_empty=False),
                name=_validate_text(d["name"], max_bytes=200, allow_empty=False),
                condition_type=_validate_text(
                    d["condition_type"], max_bytes=64, allow_empty=False
                ),
                severity=_validate_text(d["severity"], max_bytes=32, allow_empty=False),
                enabled=_validate_bool(d["enabled"]),
                job_id=(
                    _validate_int(d["job_id"], min_value=1, max_value=_I64_MAX)
                    if "job_id" in d
                    else None
                ),
                updated_at=_validate_text(d["updated_at"], max_bytes=64),
            )
        )
    return tuple(out)


def _parse_notifications(raw: Any) -> tuple[WatchlistNotificationRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_NOTIFICATIONS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistNotificationRowView] = []
    seen: set[int] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "notification_id",
                    "title",
                    "message",
                    "category",
                    "severity",
                    "is_read",
                    "source_backend",
                    "created_at",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        nid = _validate_int(d["notification_id"], min_value=1, max_value=_I64_MAX)
        if nid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(nid)
        out.append(
            WatchlistNotificationRowView(
                notification_id=nid,
                title=_validate_text(d["title"], max_bytes=256, allow_empty=False),
                message=_validate_text(d["message"], max_bytes=512),
                category=_validate_text(d["category"], max_bytes=64),
                severity=_validate_text(d["severity"], max_bytes=32, allow_empty=False),
                is_read=_validate_bool(d["is_read"]),
                source_backend=_validate_text(
                    d["source_backend"], max_bytes=32, allow_empty=False
                ),
                created_at=_validate_text(d["created_at"], max_bytes=64),
            )
        )
    return tuple(out)


def _parse_briefings(raw: Any) -> tuple[WatchlistBriefingRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_WATCHLISTS_BRIEFINGS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[WatchlistBriefingRowView] = []
    seen: set[int] = set()
    for row in raw:
        d = _require_exact_keys(
            row,
            frozenset(
                {
                    "briefing_id",
                    "watchlist_name",
                    "title",
                    "status",
                    "created_at",
                    "summary",
                }
            ),
            frozenset({"watchlist_id"}),
            non_object_code="invalid_payload_field",
        )
        bid = _validate_int(d["briefing_id"], min_value=1, max_value=_I64_MAX)
        if bid in seen:
            raise ControlProtocolError("invalid_payload_field")
        seen.add(bid)
        out.append(
            WatchlistBriefingRowView(
                briefing_id=bid,
                watchlist_id=(
                    _validate_int(d["watchlist_id"], min_value=1, max_value=_I64_MAX)
                    if "watchlist_id" in d
                    else None
                ),
                watchlist_name=_validate_text(d["watchlist_name"], max_bytes=200),
                title=_validate_text(d["title"], max_bytes=256, allow_empty=False),
                status=_validate_text(d["status"], max_bytes=32, allow_empty=False),
                created_at=_validate_text(d["created_at"], max_bytes=64),
                summary=_validate_text(d["summary"], max_bytes=300),
            )
        )
    return tuple(out)


def _parse_overview(raw: Any) -> WatchlistsOverviewView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {
                "total_watchlists",
                "total_sources",
                "active_sources",
                "paused_sources",
                "unread_items",
                "starred_items",
                "total_runs",
                "failed_runs",
                "active_rules",
                "unread_notifications",
                "total_briefings",
                "can_undo_mark_all_read",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    return WatchlistsOverviewView(
        total_watchlists=_validate_int(d["total_watchlists"]),
        total_sources=_validate_int(d["total_sources"]),
        active_sources=_validate_int(d["active_sources"]),
        paused_sources=_validate_int(d["paused_sources"]),
        unread_items=_validate_int(d["unread_items"]),
        starred_items=_validate_int(d["starred_items"]),
        total_runs=_validate_int(d["total_runs"]),
        failed_runs=_validate_int(d["failed_runs"]),
        active_rules=_validate_int(d["active_rules"]),
        unread_notifications=_validate_int(d["unread_notifications"]),
        total_briefings=_validate_int(d["total_briefings"]),
        can_undo_mark_all_read=_validate_bool(d["can_undo_mark_all_read"]),
    )


@dataclass(frozen=True)
class WatchlistsCommandRequest:
    action: str
    params: Mapping[str, Any]

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.params)
        out["action"] = self.action
        return out

    def to_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "watchlists.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WatchlistsCommandRequest:
        if not isinstance(payload, Mapping) or "action" not in payload:
            raise ControlProtocolError("invalid_payload_field")
        action = _validate_enum(
            payload["action"],
            WATCHLISTS_ACTIONS,
            err_code="invalid_watchlists_action",
        )
        params = _parse_command_params(action, payload)
        return cls(action=action, params=params)

    @classmethod
    def from_message(cls, message: ControlMessage) -> WatchlistsCommandRequest:
        return cls.from_payload(
            _validate_envelope(message, "watchlists.command.request")
        )


def _parse_command_params(action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if action in {"refresh", "clear_filters", "mark_all_read", "undo_mark_all_read"}:
        _require_exact_keys(payload, frozenset({"action"}))
        return {}

    if action == "set_section":
        d = _require_exact_keys(payload, frozenset({"action", "section"}))
        return {
            "section": _validate_enum(
                d["section"],
                WATCHLISTS_SECTIONS,
                err_code="invalid_watchlists_section",
            )
        }

    if action == "switch_backend":
        d = _require_exact_keys(payload, frozenset({"action", "backend"}))
        return {
            "backend": _validate_enum(
                d["backend"],
                WATCHLISTS_BACKENDS,
                err_code="invalid_watchlists_backend",
            )
        }

    if action == "select_scope":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "scope_kind"}),
            frozenset({"watchlist_id", "source_id"}),
        )
        scope_kind = _validate_enum(d["scope_kind"], WATCHLISTS_SCOPE_KINDS)
        out: dict[str, Any] = {"scope_kind": scope_kind}
        if scope_kind == "watchlist":
            if "watchlist_id" not in d or "source_id" in d:
                raise ControlProtocolError("invalid_payload_field")
            out["watchlist_id"] = _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            )
        elif scope_kind == "source":
            if "source_id" not in d or "watchlist_id" in d:
                raise ControlProtocolError("invalid_payload_field")
            out["source_id"] = _validate_id(d["source_id"])
        else:
            if "watchlist_id" in d or "source_id" in d:
                raise ControlProtocolError("invalid_payload_field")
        return out

    if action == "set_filter":
        d = _require_exact_keys(
            payload,
            frozenset({"action"}),
            frozenset({"item_status", "query", "unread_notifications_only"}),
        )
        out = {}
        if "item_status" in d:
            out["item_status"] = _validate_enum(
                d["item_status"], WATCHLISTS_ITEM_STATUS_FILTERS
            )
        if "query" in d:
            out["query"] = _validate_text(
                d["query"], max_bytes=MAX_WATCHLISTS_QUERY_BYTES
            )
        if "unread_notifications_only" in d:
            out["unread_notifications_only"] = _validate_bool(
                d["unread_notifications_only"]
            )
        if not out:
            raise ControlProtocolError("invalid_payload_field")
        return out

    if action == "move_selection":
        d = _require_exact_keys(payload, frozenset({"action", "direction"}))
        return {"direction": _validate_enum(d["direction"], WATCHLISTS_DIRECTIONS)}

    if action == "select_row":
        d = _require_exact_keys(payload, frozenset({"action", "row_id"}))
        return {"row_id": _validate_id(d["row_id"])}

    if action == "apply_nav_context":
        d = _require_exact_keys(
            payload,
            frozenset({"action"}),
            frozenset({"section", "backend", "watchlist_id", "run_id", "briefing_id"}),
        )
        out = {}
        if "section" in d:
            out["section"] = _validate_enum(
                d["section"],
                WATCHLISTS_SECTIONS,
                err_code="invalid_watchlists_section",
            )
        if "backend" in d:
            out["backend"] = _validate_enum(
                d["backend"],
                WATCHLISTS_BACKENDS,
                err_code="invalid_watchlists_backend",
            )
        if "watchlist_id" in d:
            out["watchlist_id"] = _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            )
        if "run_id" in d:
            out["run_id"] = _validate_id(d["run_id"])
        if "briefing_id" in d:
            out["briefing_id"] = _validate_int(
                d["briefing_id"], min_value=1, max_value=_I64_MAX
            )
        return out

    if action == "set_item_status":
        d = _require_exact_keys(
            payload, frozenset({"action", "status"}), frozenset({"item_id"})
        )
        out = {"status": _validate_enum(d["status"], WATCHLISTS_MUTABLE_ITEM_STATUSES)}
        if "item_id" in d:
            out["item_id"] = _validate_id(d["item_id"])
        return out

    if action == "toggle_item_star":
        d = _require_exact_keys(
            payload, frozenset({"action"}), frozenset({"item_id", "flagged"})
        )
        out = {}
        if "item_id" in d:
            out["item_id"] = _validate_id(d["item_id"])
        if "flagged" in d:
            out["flagged"] = _validate_bool(d["flagged"])
        return out

    if action == "create_source":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "name", "url"}),
            frozenset({"source_type", "tags", "watchlist_id"}),
        )
        out = {
            "name": _validate_text(d["name"], max_bytes=256, allow_empty=False),
            "url": _validate_text(d["url"], max_bytes=1024, allow_empty=False),
        }
        if "source_type" in d:
            out["source_type"] = _validate_enum(
                d["source_type"], WATCHLISTS_SOURCE_TYPES
            )
        if "tags" in d:
            out["tags"] = list(
                _validate_string_list(
                    d["tags"], max_items=MAX_WATCHLISTS_TAGS, max_bytes=64
                )
            )
        if "watchlist_id" in d:
            out["watchlist_id"] = _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            )
        return out

    if action == "update_source":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "source_id"}),
            frozenset({"name", "url", "active", "tags"}),
        )
        out = {"source_id": _validate_id(d["source_id"])}
        if "name" in d:
            out["name"] = _validate_text(d["name"], max_bytes=256, allow_empty=False)
        if "url" in d:
            out["url"] = _validate_text(d["url"], max_bytes=1024, allow_empty=False)
        if "active" in d:
            out["active"] = _validate_bool(d["active"])
        if "tags" in d:
            out["tags"] = list(
                _validate_string_list(
                    d["tags"], max_items=MAX_WATCHLISTS_TAGS, max_bytes=64
                )
            )
        if len(out) == 1:
            raise ControlProtocolError("invalid_payload_field")
        return out

    if action in {"delete_source", "check_source_now"}:
        d = _require_exact_keys(
            payload, frozenset({"action"}), frozenset({"source_id"})
        )
        out = {}
        if "source_id" in d:
            out["source_id"] = _validate_id(d["source_id"])
        return out

    if action == "create_watchlist":
        d = _require_exact_keys(
            payload, frozenset({"action", "name"}), frozenset({"description"})
        )
        out = {"name": _validate_text(d["name"], max_bytes=200, allow_empty=False)}
        if "description" in d:
            out["description"] = _validate_text(d["description"], max_bytes=512)
        return out

    if action == "rename_watchlist":
        d = _require_exact_keys(
            payload, frozenset({"action", "watchlist_id", "name"})
        )
        return {
            "watchlist_id": _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            ),
            "name": _validate_text(d["name"], max_bytes=200, allow_empty=False),
        }

    if action == "delete_watchlist":
        d = _require_exact_keys(payload, frozenset({"action", "watchlist_id"}))
        return {
            "watchlist_id": _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            )
        }

    if action == "assign_source_watchlist":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "watchlist_id", "source_id", "assigned"}),
        )
        return {
            "watchlist_id": _validate_int(
                d["watchlist_id"], min_value=1, max_value=_I64_MAX
            ),
            "source_id": _validate_id(d["source_id"]),
            "assigned": _validate_bool(d["assigned"]),
        }

    if action == "cancel_run":
        d = _require_exact_keys(payload, frozenset({"action"}), frozenset({"run_id"}))
        out = {}
        if "run_id" in d:
            out["run_id"] = _validate_id(d["run_id"])
        return out

    if action == "create_rule":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "name", "condition_type"}),
            frozenset({"severity", "job_id"}),
        )
        out = {
            "name": _validate_text(d["name"], max_bytes=200, allow_empty=False),
            "condition_type": _validate_enum(
                d["condition_type"], WATCHLISTS_RULE_CONDITIONS
            ),
        }
        if "severity" in d:
            out["severity"] = _validate_enum(d["severity"], WATCHLISTS_RULE_SEVERITIES)
        if "job_id" in d:
            out["job_id"] = _validate_int(d["job_id"], min_value=1, max_value=_I64_MAX)
        return out

    if action == "toggle_rule":
        d = _require_exact_keys(
            payload, frozenset({"action"}), frozenset({"rule_id", "enabled"})
        )
        out = {}
        if "rule_id" in d:
            out["rule_id"] = _validate_id(d["rule_id"])
        if "enabled" in d:
            out["enabled"] = _validate_bool(d["enabled"])
        return out

    if action == "delete_rule":
        d = _require_exact_keys(payload, frozenset({"action"}), frozenset({"rule_id"}))
        out = {}
        if "rule_id" in d:
            out["rule_id"] = _validate_id(d["rule_id"])
        return out

    if action == "mark_notification_read":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "is_read"}),
            frozenset({"notification_id"}),
        )
        out = {"is_read": _validate_bool(d["is_read"])}
        if "notification_id" in d:
            out["notification_id"] = _validate_int(
                d["notification_id"], min_value=1, max_value=_I64_MAX
            )
        return out

    if action == "dismiss_notification":
        d = _require_exact_keys(
            payload, frozenset({"action"}), frozenset({"notification_id"})
        )
        out = {}
        if "notification_id" in d:
            out["notification_id"] = _validate_int(
                d["notification_id"], min_value=1, max_value=_I64_MAX
            )
        return out

    raise ControlProtocolError("invalid_watchlists_action")


@dataclass(frozen=True)
class WatchlistsCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: WatchlistsSnapshotResponse | None = None
    reason: str | None = None

    @classmethod
    def from_result(cls, result: WatchlistsCommandResult) -> WatchlistsCommandResponse:
        snap = WatchlistsSnapshotResponse.from_view_snapshot(result.snapshot)
        msg = _sanitize_single_line(result.message, max_bytes=512)
        accepted = bool(result.accepted)
        status = (
            "ok"
            if accepted
            else (result.status if result.status in {"declined", "error"} else "error")
        )
        return cls(
            action=result.action,
            accepted=accepted,
            revision=snap.revision,
            status=status,
            message=msg,
            severity=(
                result.severity if result.severity in WATCHLISTS_SEVERITIES else "error"
            ),
            snapshot=snap,
            reason=None if accepted else (msg or "declined"),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": self.accepted,
            "revision": self.revision,
            "status": self.status,
            "message": self.message,
            "severity": self.severity,
        }
        if self.snapshot is not None:
            payload["snapshot"] = self.snapshot.to_payload()
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "watchlists.command.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> WatchlistsCommandResponse:
        d = _require_exact_keys(
            payload,
            frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
            frozenset({"snapshot", "reason"}),
        )
        action = _validate_enum(
            d["action"], WATCHLISTS_ACTIONS, err_code="invalid_watchlists_action"
        )
        accepted = _validate_bool(d["accepted"])
        revision = _validate_int(d["revision"], min_value=0, max_value=_U64_MAX)
        status = _validate_enum(d["status"], WATCHLISTS_STATUSES)
        if accepted and status != "ok":
            raise ControlProtocolError("invalid_payload_field")
        if not accepted and status == "ok":
            raise ControlProtocolError("invalid_payload_field")
        message = _validate_text(d["message"], max_bytes=512)
        severity = _validate_enum(d["severity"], WATCHLISTS_SEVERITIES)
        snapshot: WatchlistsSnapshotResponse | None = None
        if "snapshot" in d:
            if not isinstance(d["snapshot"], Mapping):
                raise ControlProtocolError("invalid_payload_field")
            snapshot = WatchlistsSnapshotResponse.from_payload(d["snapshot"])
            if snapshot.revision != revision:
                raise ControlProtocolError("invalid_payload_field")
        reason = (
            _validate_text(d["reason"], max_bytes=512, allow_empty=False)
            if "reason" in d
            else None
        )
        if accepted and reason is not None:
            raise ControlProtocolError("invalid_payload_field")
        return cls(
            action=action,
            accepted=accepted,
            revision=revision,
            status=status,
            message=message,
            severity=severity,
            snapshot=snapshot,
            reason=reason,
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> WatchlistsCommandResponse:
        return cls.from_payload(
            _validate_envelope(message, "watchlists.command.response")
        )


class WatchlistsProtocolHostHandler:
    """Authoritative Python host handler for v3 ``watchlists.*`` control messages."""

    def __init__(self, service: WatchlistsViewService) -> None:
        self.service = service

    async def handle_snapshot_request(
        self, message: ControlMessage
    ) -> ControlMessage:
        req = WatchlistsSnapshotRequest.from_message(message)
        try:
            snap = await self.service.get_snapshot(refresh=req.refresh)
        except WatchlistsServiceClosedError as exc:
            raise ControlProtocolError("authority_unavailable") from exc
        return WatchlistsSnapshotResponse.from_view_snapshot(snap).to_message(
            message.request_id
        )

    async def handle_command_request(
        self, message: ControlMessage
    ) -> ControlMessage:
        req = WatchlistsCommandRequest.from_message(message)
        try:
            result = await self.service.apply_command(req.action, req.params)
        except WatchlistsServiceClosedError as exc:
            raise ControlProtocolError("authority_unavailable") from exc
        return WatchlistsCommandResponse.from_result(result).to_message(
            message.request_id
        )

    async def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "watchlists.snapshot.request":
            return await self.handle_snapshot_request(message)
        if message.message_type == "watchlists.command.request":
            return await self.handle_command_request(message)
        raise ControlProtocolError("unexpected_message_type")


__all__ = [
    "MAX_WATCHLISTS_BODY_BYTES",
    "MAX_WATCHLISTS_BRIEFINGS",
    "MAX_WATCHLISTS_BUNDLES",
    "MAX_WATCHLISTS_CAPABILITY_NOTICES",
    "MAX_WATCHLISTS_COUNT",
    "MAX_WATCHLISTS_ID_BYTES",
    "MAX_WATCHLISTS_ITEMS",
    "MAX_WATCHLISTS_NAMES_PER_RUN",
    "MAX_WATCHLISTS_NOTIFICATIONS",
    "MAX_WATCHLISTS_QUERY_BYTES",
    "MAX_WATCHLISTS_RULES",
    "MAX_WATCHLISTS_RUNS",
    "MAX_WATCHLISTS_SOURCES",
    "MAX_WATCHLISTS_TAGS",
    "MAX_WATCHLISTS_TEXT_BYTES",
    "MAX_WATCHLISTS_WARNINGS",
    "WATCHLISTS_ACTIONS",
    "WATCHLISTS_DIRECTIONS",
    "WATCHLISTS_PROTOCOL_SCHEMA_VERSION",
    "WATCHLISTS_SEVERITIES",
    "WATCHLISTS_STATUSES",
    "WatchlistsChangedEvent",
    "WatchlistsCommandRequest",
    "WatchlistsCommandResponse",
    "WatchlistsProtocolHostHandler",
    "WatchlistsSnapshotRequest",
    "WatchlistsSnapshotResponse",
]
