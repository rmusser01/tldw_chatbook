"""Strict v3 ``calendar.*`` control protocol models & host handler (ADR-385 Step 2).

Mirrored 1:1 by ``shell-rs/src/calendar_protocol.rs`` and pinned by shared golden
fixtures under ``Tests/fixtures/protocol/calendar/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from tldw_chatbook.Calendar_Interop.calendar_workbench_service import (
    CALENDAR_DELETE_SCOPES,
    CALENDAR_EDIT_SCOPES,
    CALENDAR_ITEM_KINDS,
    CALENDAR_SOURCE_MODES,
    CALENDAR_SYNC_OPS,
    CALENDAR_VIEW_MODES,
    CalendarAnnotationRowView,
    CalendarCapabilitiesView,
    CalendarCapabilityNoticeView,
    CalendarChangeNotification,
    CalendarCommandResult,
    CalendarDayBucketView,
    CalendarExternalAccountRowView,
    CalendarExternalBindingRowView,
    CalendarExternalDiscoveryRowView,
    CalendarFilterStateView,
    CalendarItemDetailView,
    CalendarItemRowView,
    CalendarLinkRowView,
    CalendarNavigationTargetView,
    CalendarSummaryRowView,
    CalendarSyncEventRowView,
    CalendarSyncOverviewView,
    CalendarViewSnapshot,
    CalendarWorkbenchService,
)
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
)

CALENDAR_PROTOCOL_SCHEMA_VERSION = 1

MAX_CALENDAR_ITEMS = 250
MAX_CALENDAR_CALENDARS = 100
MAX_CALENDAR_DAY_BUCKETS = 42
MAX_CALENDAR_ANNOTATIONS = 100
MAX_CALENDAR_LINKS = 50
MAX_CALENDAR_TAGS = 50
MAX_CALENDAR_FREE_SLOTS = 48
MAX_CALENDAR_WARNINGS = 32
MAX_CALENDAR_CAPABILITY_NOTICES = 32
MAX_CALENDAR_SYNC_ACCOUNTS = 50
MAX_CALENDAR_SYNC_BINDINGS = 100
MAX_CALENDAR_SYNC_EVENTS = 100
MAX_CALENDAR_DISCOVERED = 100
MAX_CALENDAR_NAV_CONTEXT_ENTRIES = 16
MAX_CALENDAR_DAY_MINUTES = 1560
MAX_CALENDAR_COUNT = 1_000_000
MAX_CALENDAR_ID_CHARS = 160
MAX_CALENDAR_QUERY_CHARS = 256
MAX_CALENDAR_TEXT_BYTES = 1024
MAX_CALENDAR_BODY_BYTES = 8192
_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1
_I64_MAX = (1 << 63) - 1

CALENDAR_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "set_view",
        "step_window",
        "step_day",
        "jump_today",
        "drill_into_day",
        "select_item",
        "move_selection",
        "set_filter",
        "clear_filters",
        "switch_source",
        "apply_nav_context",
        "create_calendar",
        "create_item",
        "update_item",
        "delete_item",
        "copy_item",
        "add_annotation",
        "update_tags",
        "create_link",
        "delete_link",
        "create_reminder",
        "open_linked",
        "sync_action",
    }
)
CALENDAR_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})
CALENDAR_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})
CALENDAR_DELTAS: frozenset[str] = frozenset({"prev", "next"})
CALENDAR_DIRECTIONS: frozenset[str] = frozenset({"up", "down"})
CALENDAR_SAFE_LINK_TARGETS: frozenset[str] = frozenset(
    {"scheduled_task", "note", "media", "conversation"}
)
CALENDAR_REMINDER_SCHEDULE_KINDS: frozenset[str] = frozenset({"one_time", "recurring"})
CALENDAR_NAV_TARGET_ROUTES: frozenset[str] = frozenset({"schedules", "library"})


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in value)


def _has_disallowed_multiline_control_chars(value: str) -> bool:
    for ch in value:
        code = ord(ch)
        if code in (0x09, 0x0A, 0x0D):
            continue
        if code < 0x20 or 0x7F <= code <= 0x9F:
            return True
    return False


def _clip_utf8_bytes(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded.decode("utf-8")
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _sanitize_single_line(
    value: str, *, max_bytes: int = MAX_CALENDAR_TEXT_BYTES
) -> str:
    cleaned = "".join(
        " " if ch in ("\n", "\r", "\t") else ch
        for ch in value
        if not (ord(ch) < 0x20 and ch not in ("\n", "\r", "\t"))
        and not (0x7F <= ord(ch) <= 0x9F)
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _sanitize_id(
    value: str, *, max_chars: int = MAX_CALENDAR_ID_CHARS, fallback: str = ""
) -> str:
    cleaned = _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]
    return cleaned if cleaned else fallback


def _sanitize_query(
    value: str, *, max_chars: int = MAX_CALENDAR_QUERY_CHARS
) -> str:
    return _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]


def _sanitize_multiline(
    value: str, *, max_bytes: int = MAX_CALENDAR_BODY_BYTES
) -> str:
    cleaned = "".join(
        ch
        for ch in value
        if ch in ("\n", "\r", "\t")
        or (ord(ch) >= 0x20 and not (0x7F <= ord(ch) <= 0x9F))
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _encode_utf8_or_raise(value: str, err_code: str) -> bytes:
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ControlProtocolError(err_code) from exc


def _validate_envelope(
    message: ControlMessage, expected_type: str
) -> Mapping[str, Any]:
    if message.version != CONTROL_PROTOCOL_VERSION:
        raise ControlProtocolError("unsupported_version")
    if message.message_type != expected_type:
        raise ControlProtocolError("unexpected_message_type")
    if not isinstance(message.payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    return message.payload


def _clamp_int(value: int, lo: int, hi: int) -> int:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _sanitize_iso_date(value: str, *, fallback: str = "1970-01-01") -> str:
    cleaned = _sanitize_single_line(value, max_bytes=16).strip()
    if len(cleaned) == 10:
        try:
            parsed = date.fromisoformat(cleaned)
            if parsed.isoformat() == cleaned:
                return cleaned
        except ValueError:
            pass
    return fallback


def _require_exact_keys(
    payload: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    non_object_code: str = "invalid_payload",
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ControlProtocolError(non_object_code)
    keys = frozenset(payload.keys())
    if keys - (required | optional):
        raise ControlProtocolError("unknown_payload_field")
    if not required.issubset(keys):
        raise ControlProtocolError("missing_payload_field")
    return payload


def _validate_bool(value: Any, *, err_code: str = "invalid_payload_field") -> bool:
    if type(value) is not bool:
        raise ControlProtocolError(err_code)
    return value


def _validate_int(
    value: Any,
    *,
    min_value: int = 0,
    max_value: int = _U64_MAX,
    err_code: str = "invalid_payload_field",
) -> int:
    if type(value) is not int or value < min_value or value > max_value:
        raise ControlProtocolError(err_code)
    return value


def _validate_enum(
    value: Any,
    allowed: tuple[str, ...] | frozenset[str],
    *,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    if value not in allowed:
        raise ControlProtocolError(err_code)
    return value


def _validate_id(
    value: Any,
    *,
    allow_empty: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError(err_code)
    _encode_utf8_or_raise(value, err_code)
    if not value:
        if allow_empty:
            return ""
        raise ControlProtocolError(err_code)
    if len(value) > MAX_CALENDAR_ID_CHARS or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_iso_date(value: Any, *, err_code: str = "invalid_calendar_date") -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    _encode_utf8_or_raise(value, err_code)
    if len(value) != 10 or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ControlProtocolError(err_code) from exc
    if parsed.isoformat() != value:
        raise ControlProtocolError(err_code)
    return value


def _validate_text(
    value: Any,
    *,
    max_bytes: int = MAX_CALENDAR_TEXT_BYTES,
    allow_multiline: bool = False,
    allow_empty: bool = True,
    err_code: str = "invalid_payload_field",
) -> str:
    if type(value) is not str:
        raise ControlProtocolError(err_code)
    if not allow_empty and not value:
        raise ControlProtocolError(err_code)
    if len(_encode_utf8_or_raise(value, err_code)) > max_bytes:
        raise ControlProtocolError(err_code)
    if allow_multiline:
        if _has_disallowed_multiline_control_chars(value):
            raise ControlProtocolError(err_code)
    elif _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_query(value: Any) -> str:
    if type(value) is not str:
        raise ControlProtocolError("invalid_payload_field")
    _encode_utf8_or_raise(value, "invalid_calendar_query")
    if len(value) > MAX_CALENDAR_QUERY_CHARS or _has_control_chars(value):
        raise ControlProtocolError("invalid_calendar_query")
    return value


def _validate_string_list(
    value: Any,
    *,
    max_items: int,
    max_bytes: int = MAX_CALENDAR_TEXT_BYTES,
    allow_empty_item: bool = False,
    err_code: str = "invalid_payload_field",
) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ControlProtocolError(err_code)
    out: list[str] = []
    for entry in value:
        out.append(
            _validate_text(
                entry,
                max_bytes=max_bytes,
                allow_empty=allow_empty_item,
                err_code=err_code,
            )
        )
    return tuple(out)


def _validate_positive_int_list(
    value: Any,
    *,
    max_items: int,
    err_code: str = "invalid_payload_field",
) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) > max_items:
        raise ControlProtocolError(err_code)
    out: list[int] = []
    for entry in value:
        out.append(_validate_int(entry, min_value=1, max_value=_I64_MAX, err_code=err_code))
    return tuple(out)


@dataclass(frozen=True)
class CalendarSnapshotRequest:
    refresh: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {"refresh": self.refresh} if self.refresh else {}

    def to_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CalendarSnapshotRequest:
        data = _require_exact_keys(payload, frozenset(), frozenset({"refresh"}))
        refresh = _validate_bool(data["refresh"]) if "refresh" in data else False
        return cls(refresh=refresh)

    @classmethod
    def from_message(cls, message: ControlMessage) -> CalendarSnapshotRequest:
        return cls.from_payload(
            _validate_envelope(message, "calendar.snapshot.request")
        )


@dataclass(frozen=True)
class CalendarChangedEvent:
    revision: int
    view_mode: str
    source_mode: str
    visible_item_count: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "view_mode": self.view_mode,
            "source_mode": self.source_mode,
            "visible_item_count": self.visible_item_count,
        }

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CalendarChangedEvent:
        data = _require_exact_keys(
            payload,
            frozenset({"revision", "view_mode", "source_mode", "visible_item_count"}),
        )
        return cls(
            revision=_validate_int(data["revision"], min_value=0, max_value=_U64_MAX),
            view_mode=_validate_enum(
                data["view_mode"],
                CALENDAR_VIEW_MODES,
                err_code="invalid_calendar_view",
            ),
            source_mode=_validate_enum(
                data["source_mode"],
                CALENDAR_SOURCE_MODES,
                err_code="invalid_calendar_source",
            ),
            visible_item_count=_validate_int(
                data["visible_item_count"], min_value=0, max_value=MAX_CALENDAR_ITEMS
            ),
        )

    @classmethod
    def from_notification(
        cls, note: CalendarChangeNotification
    ) -> CalendarChangedEvent:
        return cls(
            revision=_clamp_int(int(note.revision), 0, _U64_MAX),
            view_mode=(
                note.view_mode if note.view_mode in CALENDAR_VIEW_MODES else "agenda"
            ),
            source_mode=(
                note.source_mode
                if note.source_mode in CALENDAR_SOURCE_MODES
                else "local"
            ),
            visible_item_count=_clamp_int(
                int(note.visible_item_count), 0, MAX_CALENDAR_ITEMS
            ),
        )

    @classmethod
    def from_snapshot(cls, snapshot: CalendarViewSnapshot) -> CalendarChangedEvent:
        return cls(
            revision=_clamp_int(int(snapshot.revision), 0, _U64_MAX),
            view_mode=(
                snapshot.view_mode
                if snapshot.view_mode in CALENDAR_VIEW_MODES
                else "agenda"
            ),
            source_mode=(
                snapshot.source_mode
                if snapshot.source_mode in CALENDAR_SOURCE_MODES
                else "local"
            ),
            visible_item_count=_clamp_int(
                int(snapshot.visible_item_count), 0, MAX_CALENDAR_ITEMS
            ),
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> CalendarChangedEvent:
        return cls.from_payload(_validate_envelope(message, "calendar.changed"))


@dataclass(frozen=True)
class CalendarSnapshotResponse:
    schema_version: int
    revision: int
    source_mode: str
    view_mode: str
    anchor_date: str
    window_start: str
    window_end: str
    timezone: str
    header_line: str
    status_line: str
    route_disabled: bool
    partial: bool
    error_message: str
    warnings: tuple[str, ...]
    filters: CalendarFilterStateView
    capabilities: CalendarCapabilitiesView
    calendars: tuple[CalendarSummaryRowView, ...]
    items: tuple[CalendarItemRowView, ...]
    selected_item_id: str
    selected_item: CalendarItemDetailView | None
    day_buckets: tuple[CalendarDayBucketView, ...]
    sync: CalendarSyncOverviewView
    total_items_in_window: int
    visible_item_count: int
    truncated: bool

    @classmethod
    def from_view_snapshot(
        cls, snapshot: CalendarViewSnapshot
    ) -> CalendarSnapshotResponse:
        capped_calendars = tuple(
            CalendarSummaryRowView(
                calendar_id=_clamp_int(int(cal.calendar_id), 1, _I64_MAX),
                name=_sanitize_single_line(cal.name, max_bytes=256)
                or f"Calendar #{cal.calendar_id}",
                description=_sanitize_single_line(cal.description, max_bytes=512),
                color=_sanitize_single_line(cal.color, max_bytes=64),
                timezone=_sanitize_single_line(cal.timezone, max_bytes=128) or "UTC",
                visibility=_sanitize_single_line(cal.visibility, max_bytes=64)
                or "private",
                item_count=_clamp_int(int(cal.item_count), 0, MAX_CALENDAR_COUNT),
            )
            for cal in snapshot.calendars[:MAX_CALENDAR_CALENDARS]
        )

        capped_items: list[CalendarItemRowView] = []
        valid_item_ids: set[str] = set()
        for row in snapshot.items[:MAX_CALENDAR_ITEMS]:
            iid = _sanitize_id(row.item_id, fallback="item")
            if iid in valid_item_ids:
                continue
            valid_item_ids.add(iid)
            capped_items.append(
                CalendarItemRowView(
                    item_id=iid,
                    calendar_id=(
                        _clamp_int(int(row.calendar_id), 1, _I64_MAX)
                        if row.calendar_id is not None and row.calendar_id > 0
                        else None
                    ),
                    calendar_item_id=(
                        _clamp_int(int(row.calendar_item_id), 1, _I64_MAX)
                        if row.calendar_item_id is not None and row.calendar_item_id > 0
                        else None
                    ),
                    title=_sanitize_single_line(row.title, max_bytes=512)
                    or "(untitled)",
                    kind=(
                        row.kind
                        if row.kind in CALENDAR_ITEM_KINDS
                        else "event"
                    ),
                    source_owner=_sanitize_single_line(row.source_owner, max_bytes=64)
                    or "tldw",
                    ownership_label=_sanitize_single_line(
                        row.ownership_label, max_bytes=64
                    )
                    or "Local",
                    start_at=_sanitize_single_line(row.start_at, max_bytes=128),
                    end_at=_sanitize_single_line(row.end_at, max_bytes=128),
                    due_at=_sanitize_single_line(row.due_at, max_bytes=128),
                    day_key=_sanitize_single_line(row.day_key, max_bytes=32),
                    time_label=_sanitize_single_line(row.time_label, max_bytes=64),
                    all_day=bool(row.all_day),
                    status=_sanitize_single_line(row.status, max_bytes=64)
                    or "confirmed",
                    location=_sanitize_single_line(row.location, max_bytes=256),
                    local_tags=tuple(
                        t
                        for t in (
                            _sanitize_single_line(tag, max_bytes=128)
                            for tag in row.local_tags[:MAX_CALENDAR_TAGS]
                        )
                        if t
                    ),
                    is_editable=bool(row.is_editable),
                    is_recurring=bool(row.is_recurring),
                    occurrence_index=(
                        _clamp_int(int(row.occurrence_index), 0, _U32_MAX)
                        if row.occurrence_index is not None and row.occurrence_index >= 0
                        else None
                    ),
                    read_only_reason=_sanitize_single_line(
                        row.read_only_reason, max_bytes=128
                    ),
                    link_count=_clamp_int(int(row.link_count), 0, MAX_CALENDAR_LINKS),
                    has_internal_link=bool(row.has_internal_link),
                )
            )

        selected_item_id = _sanitize_id(snapshot.selected_item_id)
        if selected_item_id not in valid_item_ids:
            selected_item_id = capped_items[0].item_id if capped_items else ""

        selected_detail: CalendarItemDetailView | None = None
        if snapshot.selected_item is not None and selected_item_id:
            det = snapshot.selected_item
            det_id = _sanitize_id(det.item_id)
            if det_id == selected_item_id:
                clean_links: list[CalendarLinkRowView] = []
                for lnk in det.links[:MAX_CALENDAR_LINKS]:
                    clean_type = _sanitize_single_line(lnk.target_type, max_bytes=100)
                    clean_tid = _sanitize_single_line(lnk.target_id, max_bytes=300)
                    if not clean_type or not clean_tid:
                        continue
                    clean_links.append(
                        CalendarLinkRowView(
                            link_id=_clamp_int(int(lnk.link_id), 0, _I64_MAX),
                            target_type=clean_type,
                            target_id=clean_tid,
                            label=_sanitize_single_line(lnk.label, max_bytes=256),
                            safe_internal=bool(lnk.safe_internal),
                        )
                    )
                clean_route = (
                    det.open_link_target_route
                    if (
                        det.can_open_link
                        and det.open_link_target_route in CALENDAR_NAV_TARGET_ROUTES
                    )
                    else ""
                )
                clean_can_open = bool(clean_route)
                selected_detail = CalendarItemDetailView(
                    item_id=det_id,
                    calendar_id=(
                        _clamp_int(int(det.calendar_id), 1, _I64_MAX)
                        if det.calendar_id is not None and det.calendar_id > 0
                        else None
                    ),
                    calendar_item_id=(
                        _clamp_int(int(det.calendar_item_id), 1, _I64_MAX)
                        if det.calendar_item_id is not None and det.calendar_item_id > 0
                        else None
                    ),
                    calendar_name=_sanitize_single_line(
                        det.calendar_name, max_bytes=256
                    ),
                    title=_sanitize_single_line(det.title, max_bytes=512)
                    or "(untitled)",
                    kind=det.kind if det.kind in CALENDAR_ITEM_KINDS else "event",
                    source_owner=_sanitize_single_line(det.source_owner, max_bytes=64)
                    or "tldw",
                    ownership_label=_sanitize_single_line(
                        det.ownership_label, max_bytes=64
                    )
                    or "Local",
                    description=_sanitize_multiline(
                        det.description, max_bytes=MAX_CALENDAR_BODY_BYTES
                    ),
                    location=_sanitize_single_line(det.location, max_bytes=256),
                    start_at=_sanitize_single_line(det.start_at, max_bytes=128),
                    end_at=_sanitize_single_line(det.end_at, max_bytes=128),
                    due_at=_sanitize_single_line(det.due_at, max_bytes=128),
                    time_label=_sanitize_single_line(det.time_label, max_bytes=64),
                    timezone=_sanitize_single_line(det.timezone, max_bytes=128)
                    or "UTC",
                    all_day=bool(det.all_day),
                    status=_sanitize_single_line(det.status, max_bytes=64)
                    or "confirmed",
                    local_tags=tuple(
                        t
                        for t in (
                            _sanitize_single_line(tag, max_bytes=128)
                            for tag in det.local_tags[:MAX_CALENDAR_TAGS]
                        )
                        if t
                    ),
                    is_editable=bool(det.is_editable),
                    is_recurring=bool(det.is_recurring),
                    occurrence_index=(
                        _clamp_int(int(det.occurrence_index), 0, _U32_MAX)
                        if det.occurrence_index is not None and det.occurrence_index >= 0
                        else None
                    ),
                    read_only_reason=_sanitize_single_line(
                        det.read_only_reason, max_bytes=128
                    ),
                    annotations=tuple(
                        CalendarAnnotationRowView(
                            annotation_id=_clamp_int(
                                int(ann.annotation_id), 1, _I64_MAX
                            ),
                            body=_sanitize_multiline(
                                ann.body, max_bytes=MAX_CALENDAR_BODY_BYTES
                            ),
                            tags=tuple(
                                t
                                for t in (
                                    _sanitize_single_line(tag, max_bytes=128)
                                    for tag in ann.tags[:MAX_CALENDAR_TAGS]
                                )
                                if t
                            ),
                            created_at=_sanitize_single_line(
                                ann.created_at, max_bytes=128
                            ),
                            updated_at=_sanitize_single_line(
                                ann.updated_at, max_bytes=128
                            ),
                        )
                        for ann in det.annotations[:MAX_CALENDAR_ANNOTATIONS]
                    ),
                    links=tuple(clean_links),
                    can_edit=bool(det.can_edit),
                    can_delete=bool(det.can_delete),
                    can_copy_local=bool(det.can_copy_local),
                    can_annotate=bool(det.can_annotate),
                    can_edit_tags=bool(det.can_edit_tags),
                    can_manage_links=bool(det.can_manage_links),
                    can_create_reminder=bool(det.can_create_reminder),
                    can_open_link=clean_can_open,
                    open_link_target_route=clean_route,
                    open_link_label=(
                        _sanitize_single_line(det.open_link_label, max_bytes=256)
                        if clean_can_open
                        else ""
                    ),
                )

        clean_anchor_date = _sanitize_iso_date(snapshot.anchor_date)
        capped_buckets = tuple(
            CalendarDayBucketView(
                day=_sanitize_iso_date(b.day, fallback=clean_anchor_date),
                in_month=bool(b.in_month),
                is_today=bool(b.is_today),
                is_anchor=bool(b.is_anchor),
                item_ids=tuple(
                    iid
                    for iid in (
                        _sanitize_id(raw_id) for raw_id in b.item_ids[:MAX_CALENDAR_ITEMS]
                    )
                    if iid in valid_item_ids
                ),
                busy_minutes=_clamp_int(int(b.busy_minutes), 0, MAX_CALENDAR_DAY_MINUTES),
                free_minutes=_clamp_int(int(b.free_minutes), 0, MAX_CALENDAR_DAY_MINUTES),
                all_day_count=_clamp_int(int(b.all_day_count), 0, MAX_CALENDAR_ITEMS),
                free_slots=tuple(
                    s
                    for s in (
                        _sanitize_single_line(slot, max_bytes=128)
                        for slot in b.free_slots[:MAX_CALENDAR_FREE_SLOTS]
                    )
                    if s
                ),
            )
            for b in snapshot.day_buckets[:MAX_CALENDAR_DAY_BUCKETS]
        )

        capped_accounts = tuple(
            CalendarExternalAccountRowView(
                account_id=_clamp_int(int(a.account_id), 1, _I64_MAX),
                provider=_sanitize_single_line(a.provider, max_bytes=64) or "caldav",
                display_name=_sanitize_single_line(a.display_name, max_bytes=256)
                or f"Account #{a.account_id}",
                status=_sanitize_single_line(a.status, max_bytes=64) or "active",
                server_url=_sanitize_single_line(a.server_url, max_bytes=512),
                username=_sanitize_single_line(a.username, max_bytes=256),
                revoked=bool(a.revoked),
                updated_at=_sanitize_single_line(a.updated_at, max_bytes=128),
            )
            for a in snapshot.sync.accounts[:MAX_CALENDAR_SYNC_ACCOUNTS]
        )
        valid_acct_ids = {a.account_id for a in capped_accounts}
        capped_bindings = tuple(
            CalendarExternalBindingRowView(
                binding_id=_clamp_int(int(b.binding_id), 1, _I64_MAX),
                account_id=_clamp_int(int(b.account_id), 1, _I64_MAX),
                calendar_id=_clamp_int(int(b.calendar_id), 1, _I64_MAX),
                remote_calendar_id=_sanitize_single_line(
                    b.remote_calendar_id, max_bytes=512
                )
                or "remote",
                remote_display_name=_sanitize_single_line(
                    b.remote_display_name, max_bytes=256
                ),
                sync_enabled=bool(b.sync_enabled),
                sync_interval_minutes=(
                    _clamp_int(int(b.sync_interval_minutes), 1, _U32_MAX)
                    if b.sync_interval_minutes is not None
                    else None
                ),
                last_sync_at=_sanitize_single_line(b.last_sync_at, max_bytes=128),
                last_error=_sanitize_single_line(b.last_error, max_bytes=512),
            )
            for b in snapshot.sync.bindings[:MAX_CALENDAR_SYNC_BINDINGS]
        )
        valid_bind_ids = {b.binding_id for b in capped_bindings}
        capped_events = tuple(
            CalendarSyncEventRowView(
                event_id=_clamp_int(int(ev.event_id), 1, _I64_MAX),
                binding_id=(
                    _clamp_int(int(ev.binding_id), 1, _I64_MAX)
                    if ev.binding_id is not None and ev.binding_id > 0
                    else None
                ),
                account_id=(
                    _clamp_int(int(ev.account_id), 1, _I64_MAX)
                    if ev.account_id is not None and ev.account_id > 0
                    else None
                ),
                event_type=_sanitize_single_line(ev.event_type, max_bytes=64)
                or "sync",
                status=_sanitize_single_line(ev.status, max_bytes=64) or "ok",
                items_seen=_clamp_int(int(ev.items_seen), 0, MAX_CALENDAR_COUNT),
                items_upserted=_clamp_int(int(ev.items_upserted), 0, MAX_CALENDAR_COUNT),
                items_tombstoned=_clamp_int(
                    int(ev.items_tombstoned), 0, MAX_CALENDAR_COUNT
                ),
                error_message=_sanitize_single_line(ev.error_message, max_bytes=512),
                timestamp=_sanitize_single_line(ev.timestamp, max_bytes=128),
            )
            for ev in snapshot.sync.sync_events[:MAX_CALENDAR_SYNC_EVENTS]
        )
        capped_discovered = tuple(
            CalendarExternalDiscoveryRowView(
                account_id=_clamp_int(int(d.account_id), 1, _I64_MAX),
                remote_calendar_id=_sanitize_single_line(
                    d.remote_calendar_id, max_bytes=512
                )
                or "remote",
                remote_display_name=_sanitize_single_line(
                    d.remote_display_name, max_bytes=256
                ),
            )
            for d in snapshot.sync.discovered_calendars[:MAX_CALENDAR_DISCOVERED]
        )
        sync_view = CalendarSyncOverviewView(
            accounts=capped_accounts,
            bindings=capped_bindings,
            sync_events=capped_events,
            discovered_calendars=capped_discovered,
            selected_account_id=(
                snapshot.sync.selected_account_id
                if snapshot.sync.selected_account_id in valid_acct_ids
                else (capped_accounts[0].account_id if capped_accounts else None)
            ),
            selected_binding_id=(
                snapshot.sync.selected_binding_id
                if snapshot.sync.selected_binding_id in valid_bind_ids
                else (capped_bindings[0].binding_id if capped_bindings else None)
            ),
        )

        caps = CalendarCapabilitiesView(
            local_available=bool(snapshot.capabilities.local_available),
            server_available=bool(snapshot.capabilities.server_available),
            server_configured=bool(snapshot.capabilities.server_configured),
            supports_occurrence_exceptions=bool(
                snapshot.capabilities.supports_occurrence_exceptions
            ),
            occurrence_exception_notice=_sanitize_single_line(
                snapshot.capabilities.occurrence_exception_notice, max_bytes=512
            ),
            can_switch_source=bool(snapshot.capabilities.can_switch_source),
            auto_sync_on_open=bool(snapshot.capabilities.auto_sync_on_open),
            notices=tuple(
                CalendarCapabilityNoticeView(
                    operation_id=_sanitize_single_line(n.operation_id, max_bytes=128)
                    or "capability",
                    source=(
                        n.source
                        if n.source in CALENDAR_SOURCE_MODES
                        else "local"
                    ),
                    supported=bool(n.supported),
                    reason_code=_sanitize_single_line(n.reason_code, max_bytes=64),
                    user_message=_sanitize_single_line(n.user_message, max_bytes=512),
                )
                for n in snapshot.capabilities.notices[:MAX_CALENDAR_CAPABILITY_NOTICES]
            ),
        )

        filters = CalendarFilterStateView(
            calendar_ids=tuple(
                _clamp_int(int(cid), 1, _I64_MAX)
                for cid in snapshot.filters.calendar_ids[:MAX_CALENDAR_CALENDARS]
                if int(cid) > 0
            ),
            show_local=bool(snapshot.filters.show_local),
            show_provider=bool(snapshot.filters.show_provider),
            show_scheduled=bool(snapshot.filters.show_scheduled),
            show_events=bool(snapshot.filters.show_events),
            show_todos=bool(snapshot.filters.show_todos),
            query=_sanitize_query(snapshot.filters.query),
        )

        visible_count = len(capped_items)
        total_in_window = _clamp_int(
            int(snapshot.total_items_in_window), visible_count, MAX_CALENDAR_COUNT
        )
        return cls(
            schema_version=CALENDAR_PROTOCOL_SCHEMA_VERSION,
            revision=_clamp_int(int(snapshot.revision), 0, _U64_MAX),
            source_mode=(
                snapshot.source_mode
                if snapshot.source_mode in CALENDAR_SOURCE_MODES
                else "local"
            ),
            view_mode=(
                snapshot.view_mode
                if snapshot.view_mode in CALENDAR_VIEW_MODES
                else "agenda"
            ),
            anchor_date=clean_anchor_date,
            window_start=_sanitize_single_line(snapshot.window_start, max_bytes=64),
            window_end=_sanitize_single_line(snapshot.window_end, max_bytes=64),
            timezone=_sanitize_single_line(snapshot.timezone, max_bytes=128) or "UTC",
            header_line=_sanitize_single_line(snapshot.header_line, max_bytes=512),
            status_line=_sanitize_single_line(snapshot.status_line, max_bytes=512),
            route_disabled=bool(snapshot.route_disabled),
            partial=bool(snapshot.partial),
            error_message=_sanitize_single_line(snapshot.error_message, max_bytes=512),
            warnings=tuple(
                w
                for w in (
                    _sanitize_single_line(msg, max_bytes=512)
                    for msg in snapshot.warnings[:MAX_CALENDAR_WARNINGS]
                )
                if w
            ),
            filters=filters,
            capabilities=caps,
            calendars=capped_calendars,
            items=tuple(capped_items),
            selected_item_id=selected_item_id,
            selected_item=selected_detail,
            day_buckets=capped_buckets,
            sync=sync_view,
            total_items_in_window=total_in_window,
            visible_item_count=visible_count,
            truncated=bool(snapshot.truncated) or len(snapshot.items) > MAX_CALENDAR_ITEMS,
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "source_mode": self.source_mode,
            "view_mode": self.view_mode,
            "anchor_date": self.anchor_date,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "timezone": self.timezone,
            "header_line": self.header_line,
            "status_line": self.status_line,
            "route_disabled": self.route_disabled,
            "partial": self.partial,
            "error_message": self.error_message,
            "warnings": list(self.warnings),
            "filters": {
                "calendar_ids": list(self.filters.calendar_ids),
                "show_local": self.filters.show_local,
                "show_provider": self.filters.show_provider,
                "show_scheduled": self.filters.show_scheduled,
                "show_events": self.filters.show_events,
                "show_todos": self.filters.show_todos,
                "query": self.filters.query,
            },
            "capabilities": {
                "local_available": self.capabilities.local_available,
                "server_available": self.capabilities.server_available,
                "server_configured": self.capabilities.server_configured,
                "supports_occurrence_exceptions": self.capabilities.supports_occurrence_exceptions,
                "occurrence_exception_notice": self.capabilities.occurrence_exception_notice,
                "can_switch_source": self.capabilities.can_switch_source,
                "auto_sync_on_open": self.capabilities.auto_sync_on_open,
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
            "calendars": [
                {
                    "calendar_id": c.calendar_id,
                    "name": c.name,
                    "description": c.description,
                    "color": c.color,
                    "timezone": c.timezone,
                    "visibility": c.visibility,
                    "item_count": c.item_count,
                }
                for c in self.calendars
            ],
            "items": [_item_row_to_dict(row) for row in self.items],
            "selected_item_id": self.selected_item_id,
            "day_buckets": [
                {
                    "day": b.day,
                    "in_month": b.in_month,
                    "is_today": b.is_today,
                    "is_anchor": b.is_anchor,
                    "item_ids": list(b.item_ids),
                    "busy_minutes": b.busy_minutes,
                    "free_minutes": b.free_minutes,
                    "all_day_count": b.all_day_count,
                    "free_slots": list(b.free_slots),
                }
                for b in self.day_buckets
            ],
            "sync": _sync_overview_to_dict(self.sync),
            "total_items_in_window": self.total_items_in_window,
            "visible_item_count": self.visible_item_count,
            "truncated": self.truncated,
        }
        if self.selected_item is not None:
            payload["selected_item"] = _item_detail_to_dict(self.selected_item)
        return payload

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.snapshot.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CalendarSnapshotResponse:
        data = _require_exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "revision",
                    "source_mode",
                    "view_mode",
                    "anchor_date",
                    "window_start",
                    "window_end",
                    "timezone",
                    "header_line",
                    "status_line",
                    "route_disabled",
                    "partial",
                    "error_message",
                    "warnings",
                    "filters",
                    "capabilities",
                    "calendars",
                    "items",
                    "selected_item_id",
                    "day_buckets",
                    "sync",
                    "total_items_in_window",
                    "visible_item_count",
                    "truncated",
                }
            ),
            frozenset({"selected_item"}),
        )
        schema_version = _validate_int(
            data["schema_version"], min_value=1, max_value=_U32_MAX
        )
        if schema_version != CALENDAR_PROTOCOL_SCHEMA_VERSION:
            raise ControlProtocolError("unsupported_calendar_schema_version")

        revision = _validate_int(data["revision"], min_value=0, max_value=_U64_MAX)
        source_mode = _validate_enum(
            data["source_mode"],
            CALENDAR_SOURCE_MODES,
            err_code="invalid_calendar_source",
        )
        view_mode = _validate_enum(
            data["view_mode"],
            CALENDAR_VIEW_MODES,
            err_code="invalid_calendar_view",
        )
        anchor_date = _validate_iso_date(data["anchor_date"])
        window_start = _validate_text(data["window_start"], max_bytes=64)
        window_end = _validate_text(data["window_end"], max_bytes=64)
        tz_name = _validate_text(data["timezone"], max_bytes=128, allow_empty=False)
        header_line = _validate_text(data["header_line"], max_bytes=512)
        status_line = _validate_text(data["status_line"], max_bytes=512)
        route_disabled = _validate_bool(data["route_disabled"])
        partial = _validate_bool(data["partial"])
        error_message = _validate_text(data["error_message"], max_bytes=512)
        warnings = _validate_string_list(
            data["warnings"], max_items=MAX_CALENDAR_WARNINGS, max_bytes=512
        )
        filters = _parse_filters(data["filters"])
        capabilities = _parse_capabilities(data["capabilities"])
        calendars = _parse_calendars(data["calendars"])
        items = _parse_items(data["items"])
        item_ids = {row.item_id for row in items}
        selected_item_id = _validate_id(data["selected_item_id"], allow_empty=True)
        if selected_item_id and selected_item_id not in item_ids:
            raise ControlProtocolError("invalid_payload_field")

        selected_item: CalendarItemDetailView | None = None
        if "selected_item" in data:
            selected_item = _parse_item_detail(data["selected_item"])
            if not selected_item_id or selected_item.item_id != selected_item_id:
                raise ControlProtocolError("invalid_payload_field")

        day_buckets = _parse_day_buckets(data["day_buckets"], item_ids)
        sync = _parse_sync_overview(data["sync"])
        total_items_in_window = _validate_int(
            data["total_items_in_window"], min_value=0, max_value=MAX_CALENDAR_COUNT
        )
        visible_item_count = _validate_int(
            data["visible_item_count"], min_value=0, max_value=MAX_CALENDAR_ITEMS
        )
        truncated = _validate_bool(data["truncated"])

        if visible_item_count != len(items):
            raise ControlProtocolError("invalid_payload_field")
        if visible_item_count > total_items_in_window:
            raise ControlProtocolError("invalid_payload_field")

        return cls(
            schema_version=schema_version,
            revision=revision,
            source_mode=source_mode,
            view_mode=view_mode,
            anchor_date=anchor_date,
            window_start=window_start,
            window_end=window_end,
            timezone=tz_name,
            header_line=header_line,
            status_line=status_line,
            route_disabled=route_disabled,
            partial=partial,
            error_message=error_message,
            warnings=warnings,
            filters=filters,
            capabilities=capabilities,
            calendars=calendars,
            items=items,
            selected_item_id=selected_item_id,
            selected_item=selected_item,
            day_buckets=day_buckets,
            sync=sync,
            total_items_in_window=total_items_in_window,
            visible_item_count=visible_item_count,
            truncated=truncated,
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> CalendarSnapshotResponse:
        return cls.from_payload(
            _validate_envelope(message, "calendar.snapshot.response")
        )


def _item_row_to_dict(row: CalendarItemRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": row.item_id,
        "title": row.title,
        "kind": row.kind,
        "source_owner": row.source_owner,
        "ownership_label": row.ownership_label,
        "start_at": row.start_at,
        "end_at": row.end_at,
        "due_at": row.due_at,
        "day_key": row.day_key,
        "time_label": row.time_label,
        "all_day": row.all_day,
        "status": row.status,
        "location": row.location,
        "local_tags": list(row.local_tags),
        "is_editable": row.is_editable,
        "is_recurring": row.is_recurring,
        "read_only_reason": row.read_only_reason,
        "link_count": row.link_count,
        "has_internal_link": row.has_internal_link,
    }
    if row.calendar_id is not None:
        out["calendar_id"] = row.calendar_id
    if row.calendar_item_id is not None:
        out["calendar_item_id"] = row.calendar_item_id
    if row.occurrence_index is not None:
        out["occurrence_index"] = row.occurrence_index
    return out


def _item_detail_to_dict(det: CalendarItemDetailView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": det.item_id,
        "calendar_name": det.calendar_name,
        "title": det.title,
        "kind": det.kind,
        "source_owner": det.source_owner,
        "ownership_label": det.ownership_label,
        "description": det.description,
        "location": det.location,
        "start_at": det.start_at,
        "end_at": det.end_at,
        "due_at": det.due_at,
        "time_label": det.time_label,
        "timezone": det.timezone,
        "all_day": det.all_day,
        "status": det.status,
        "local_tags": list(det.local_tags),
        "is_editable": det.is_editable,
        "is_recurring": det.is_recurring,
        "read_only_reason": det.read_only_reason,
        "annotations": [
            {
                "annotation_id": ann.annotation_id,
                "body": ann.body,
                "tags": list(ann.tags),
                "created_at": ann.created_at,
                "updated_at": ann.updated_at,
            }
            for ann in det.annotations
        ],
        "links": [
            {
                "link_id": lnk.link_id,
                "target_type": lnk.target_type,
                "target_id": lnk.target_id,
                "label": lnk.label,
                "safe_internal": lnk.safe_internal,
            }
            for lnk in det.links
        ],
        "can_edit": det.can_edit,
        "can_delete": det.can_delete,
        "can_copy_local": det.can_copy_local,
        "can_annotate": det.can_annotate,
        "can_edit_tags": det.can_edit_tags,
        "can_manage_links": det.can_manage_links,
        "can_create_reminder": det.can_create_reminder,
        "can_open_link": det.can_open_link,
        "open_link_target_route": det.open_link_target_route,
        "open_link_label": det.open_link_label,
    }
    if det.calendar_id is not None:
        out["calendar_id"] = det.calendar_id
    if det.calendar_item_id is not None:
        out["calendar_item_id"] = det.calendar_item_id
    if det.occurrence_index is not None:
        out["occurrence_index"] = det.occurrence_index
    return out


def _sync_overview_to_dict(sync: CalendarSyncOverviewView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accounts": [
            {
                "account_id": a.account_id,
                "provider": a.provider,
                "display_name": a.display_name,
                "status": a.status,
                "server_url": a.server_url,
                "username": a.username,
                "revoked": a.revoked,
                "updated_at": a.updated_at,
            }
            for a in sync.accounts
        ],
        "bindings": [
            _binding_row_to_dict(b) for b in sync.bindings
        ],
        "sync_events": [
            _sync_event_to_dict(ev) for ev in sync.sync_events
        ],
        "discovered_calendars": [
            {
                "account_id": d.account_id,
                "remote_calendar_id": d.remote_calendar_id,
                "remote_display_name": d.remote_display_name,
            }
            for d in sync.discovered_calendars
        ],
    }
    if sync.selected_account_id is not None:
        out["selected_account_id"] = sync.selected_account_id
    if sync.selected_binding_id is not None:
        out["selected_binding_id"] = sync.selected_binding_id
    return out


def _binding_row_to_dict(b: CalendarExternalBindingRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "binding_id": b.binding_id,
        "account_id": b.account_id,
        "calendar_id": b.calendar_id,
        "remote_calendar_id": b.remote_calendar_id,
        "remote_display_name": b.remote_display_name,
        "sync_enabled": b.sync_enabled,
        "last_sync_at": b.last_sync_at,
        "last_error": b.last_error,
    }
    if b.sync_interval_minutes is not None:
        out["sync_interval_minutes"] = b.sync_interval_minutes
    return out


def _sync_event_to_dict(ev: CalendarSyncEventRowView) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event_id": ev.event_id,
        "event_type": ev.event_type,
        "status": ev.status,
        "items_seen": ev.items_seen,
        "items_upserted": ev.items_upserted,
        "items_tombstoned": ev.items_tombstoned,
        "error_message": ev.error_message,
        "timestamp": ev.timestamp,
    }
    if ev.binding_id is not None:
        out["binding_id"] = ev.binding_id
    if ev.account_id is not None:
        out["account_id"] = ev.account_id
    return out


def _parse_filters(raw: Any) -> CalendarFilterStateView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "calendar_ids",
                "show_local",
                "show_provider",
                "show_scheduled",
                "show_events",
                "show_todos",
                "query",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    return CalendarFilterStateView(
        calendar_ids=_validate_positive_int_list(
            data["calendar_ids"], max_items=MAX_CALENDAR_CALENDARS
        ),
        show_local=_validate_bool(data["show_local"]),
        show_provider=_validate_bool(data["show_provider"]),
        show_scheduled=_validate_bool(data["show_scheduled"]),
        show_events=_validate_bool(data["show_events"]),
        show_todos=_validate_bool(data["show_todos"]),
        query=_validate_query(data["query"]),
    )


def _parse_capabilities(raw: Any) -> CalendarCapabilitiesView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "local_available",
                "server_available",
                "server_configured",
                "supports_occurrence_exceptions",
                "occurrence_exception_notice",
                "can_switch_source",
                "auto_sync_on_open",
                "notices",
            }
        ),
        non_object_code="invalid_payload_field",
    )
    raw_notices = data["notices"]
    if not isinstance(raw_notices, list) or len(raw_notices) > MAX_CALENDAR_CAPABILITY_NOTICES:
        raise ControlProtocolError("invalid_payload_field")
    notices: list[CalendarCapabilityNoticeView] = []
    for entry in raw_notices:
        n = _require_exact_keys(
            entry,
            frozenset(
                {"operation_id", "source", "supported", "reason_code", "user_message"}
            ),
            non_object_code="invalid_payload_field",
        )
        notices.append(
            CalendarCapabilityNoticeView(
                operation_id=_validate_text(
                    n["operation_id"], max_bytes=128, allow_empty=False
                ),
                source=_validate_enum(
                    n["source"],
                    CALENDAR_SOURCE_MODES,
                    err_code="invalid_calendar_source",
                ),
                supported=_validate_bool(n["supported"]),
                reason_code=_validate_text(n["reason_code"], max_bytes=64),
                user_message=_validate_text(n["user_message"], max_bytes=512),
            )
        )
    return CalendarCapabilitiesView(
        local_available=_validate_bool(data["local_available"]),
        server_available=_validate_bool(data["server_available"]),
        server_configured=_validate_bool(data["server_configured"]),
        supports_occurrence_exceptions=_validate_bool(
            data["supports_occurrence_exceptions"]
        ),
        occurrence_exception_notice=_validate_text(
            data["occurrence_exception_notice"], max_bytes=512
        ),
        can_switch_source=_validate_bool(data["can_switch_source"]),
        auto_sync_on_open=_validate_bool(data["auto_sync_on_open"]),
        notices=tuple(notices),
    )


def _parse_calendars(raw: Any) -> tuple[CalendarSummaryRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_CALENDAR_CALENDARS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[CalendarSummaryRowView] = []
    for entry in raw:
        c = _require_exact_keys(
            entry,
            frozenset(
                {
                    "calendar_id",
                    "name",
                    "description",
                    "color",
                    "timezone",
                    "visibility",
                    "item_count",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        out.append(
            CalendarSummaryRowView(
                calendar_id=_validate_int(
                    c["calendar_id"], min_value=1, max_value=_I64_MAX
                ),
                name=_validate_text(c["name"], max_bytes=256, allow_empty=False),
                description=_validate_text(c["description"], max_bytes=512),
                color=_validate_text(c["color"], max_bytes=64),
                timezone=_validate_text(
                    c["timezone"], max_bytes=128, allow_empty=False
                ),
                visibility=_validate_text(
                    c["visibility"], max_bytes=64, allow_empty=False
                ),
                item_count=_validate_int(
                    c["item_count"], min_value=0, max_value=MAX_CALENDAR_COUNT
                ),
            )
        )
    return tuple(out)


def _parse_items(raw: Any) -> tuple[CalendarItemRowView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_CALENDAR_ITEMS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[CalendarItemRowView] = []
    seen_ids: set[str] = set()
    for entry in raw:
        d = _require_exact_keys(
            entry,
            frozenset(
                {
                    "item_id",
                    "title",
                    "kind",
                    "source_owner",
                    "ownership_label",
                    "start_at",
                    "end_at",
                    "due_at",
                    "day_key",
                    "time_label",
                    "all_day",
                    "status",
                    "location",
                    "local_tags",
                    "is_editable",
                    "is_recurring",
                    "read_only_reason",
                    "link_count",
                    "has_internal_link",
                }
            ),
            frozenset({"calendar_id", "calendar_item_id", "occurrence_index"}),
            non_object_code="invalid_payload_field",
        )
        iid = _validate_id(d["item_id"])
        if iid in seen_ids:
            raise ControlProtocolError("invalid_payload_field")
        seen_ids.add(iid)
        out.append(
            CalendarItemRowView(
                item_id=iid,
                calendar_id=(
                    _validate_int(d["calendar_id"], min_value=1, max_value=_I64_MAX)
                    if "calendar_id" in d
                    else None
                ),
                calendar_item_id=(
                    _validate_int(
                        d["calendar_item_id"], min_value=1, max_value=_I64_MAX
                    )
                    if "calendar_item_id" in d
                    else None
                ),
                title=_validate_text(d["title"], max_bytes=512, allow_empty=False),
                kind=_validate_enum(d["kind"], CALENDAR_ITEM_KINDS),
                source_owner=_validate_text(
                    d["source_owner"], max_bytes=64, allow_empty=False
                ),
                ownership_label=_validate_text(
                    d["ownership_label"], max_bytes=64, allow_empty=False
                ),
                start_at=_validate_text(d["start_at"], max_bytes=128),
                end_at=_validate_text(d["end_at"], max_bytes=128),
                due_at=_validate_text(d["due_at"], max_bytes=128),
                day_key=_validate_text(d["day_key"], max_bytes=32),
                time_label=_validate_text(d["time_label"], max_bytes=64),
                all_day=_validate_bool(d["all_day"]),
                status=_validate_text(d["status"], max_bytes=64, allow_empty=False),
                location=_validate_text(d["location"], max_bytes=256),
                local_tags=_validate_string_list(
                    d["local_tags"], max_items=MAX_CALENDAR_TAGS, max_bytes=128
                ),
                is_editable=_validate_bool(d["is_editable"]),
                is_recurring=_validate_bool(d["is_recurring"]),
                occurrence_index=(
                    _validate_int(d["occurrence_index"], min_value=0, max_value=_U32_MAX)
                    if "occurrence_index" in d
                    else None
                ),
                read_only_reason=_validate_text(d["read_only_reason"], max_bytes=128),
                link_count=_validate_int(
                    d["link_count"], min_value=0, max_value=MAX_CALENDAR_LINKS
                ),
                has_internal_link=_validate_bool(d["has_internal_link"]),
            )
        )
    return tuple(out)


def _parse_item_detail(raw: Any) -> CalendarItemDetailView:
    d = _require_exact_keys(
        raw,
        frozenset(
            {
                "item_id",
                "calendar_name",
                "title",
                "kind",
                "source_owner",
                "ownership_label",
                "description",
                "location",
                "start_at",
                "end_at",
                "due_at",
                "time_label",
                "timezone",
                "all_day",
                "status",
                "local_tags",
                "is_editable",
                "is_recurring",
                "read_only_reason",
                "annotations",
                "links",
                "can_edit",
                "can_delete",
                "can_copy_local",
                "can_annotate",
                "can_edit_tags",
                "can_manage_links",
                "can_create_reminder",
                "can_open_link",
                "open_link_target_route",
                "open_link_label",
            }
        ),
        frozenset({"calendar_id", "calendar_item_id", "occurrence_index"}),
        non_object_code="invalid_payload_field",
    )
    raw_anns = d["annotations"]
    if not isinstance(raw_anns, list) or len(raw_anns) > MAX_CALENDAR_ANNOTATIONS:
        raise ControlProtocolError("invalid_payload_field")
    annotations: list[CalendarAnnotationRowView] = []
    for entry in raw_anns:
        a = _require_exact_keys(
            entry,
            frozenset({"annotation_id", "body", "tags", "created_at", "updated_at"}),
            non_object_code="invalid_payload_field",
        )
        annotations.append(
            CalendarAnnotationRowView(
                annotation_id=_validate_int(
                    a["annotation_id"], min_value=1, max_value=_I64_MAX
                ),
                body=_validate_text(
                    a["body"],
                    max_bytes=MAX_CALENDAR_BODY_BYTES,
                    allow_multiline=True,
                ),
                tags=_validate_string_list(
                    a["tags"], max_items=MAX_CALENDAR_TAGS, max_bytes=128
                ),
                created_at=_validate_text(a["created_at"], max_bytes=128),
                updated_at=_validate_text(a["updated_at"], max_bytes=128),
            )
        )

    raw_links = d["links"]
    if not isinstance(raw_links, list) or len(raw_links) > MAX_CALENDAR_LINKS:
        raise ControlProtocolError("invalid_payload_field")
    links: list[CalendarLinkRowView] = []
    for entry in raw_links:
        lnk = _require_exact_keys(
            entry,
            frozenset(
                {"link_id", "target_type", "target_id", "label", "safe_internal"}
            ),
            non_object_code="invalid_payload_field",
        )
        links.append(
            CalendarLinkRowView(
                link_id=_validate_int(lnk["link_id"], min_value=0, max_value=_I64_MAX),
                target_type=_validate_text(
                    lnk["target_type"], max_bytes=100, allow_empty=False
                ),
                target_id=_validate_text(
                    lnk["target_id"], max_bytes=300, allow_empty=False
                ),
                label=_validate_text(lnk["label"], max_bytes=256),
                safe_internal=_validate_bool(lnk["safe_internal"]),
            )
        )

    can_open_link = _validate_bool(d["can_open_link"])
    route = _validate_text(d["open_link_target_route"], max_bytes=64)
    if route and route not in CALENDAR_NAV_TARGET_ROUTES:
        raise ControlProtocolError("invalid_payload_field")
    if can_open_link != bool(route):
        raise ControlProtocolError("invalid_payload_field")

    return CalendarItemDetailView(
        item_id=_validate_id(d["item_id"]),
        calendar_id=(
            _validate_int(d["calendar_id"], min_value=1, max_value=_I64_MAX)
            if "calendar_id" in d
            else None
        ),
        calendar_item_id=(
            _validate_int(d["calendar_item_id"], min_value=1, max_value=_I64_MAX)
            if "calendar_item_id" in d
            else None
        ),
        calendar_name=_validate_text(d["calendar_name"], max_bytes=256),
        title=_validate_text(d["title"], max_bytes=512, allow_empty=False),
        kind=_validate_enum(d["kind"], CALENDAR_ITEM_KINDS),
        source_owner=_validate_text(
            d["source_owner"], max_bytes=64, allow_empty=False
        ),
        ownership_label=_validate_text(
            d["ownership_label"], max_bytes=64, allow_empty=False
        ),
        description=_validate_text(
            d["description"],
            max_bytes=MAX_CALENDAR_BODY_BYTES,
            allow_multiline=True,
        ),
        location=_validate_text(d["location"], max_bytes=256),
        start_at=_validate_text(d["start_at"], max_bytes=128),
        end_at=_validate_text(d["end_at"], max_bytes=128),
        due_at=_validate_text(d["due_at"], max_bytes=128),
        time_label=_validate_text(d["time_label"], max_bytes=64),
        timezone=_validate_text(d["timezone"], max_bytes=128, allow_empty=False),
        all_day=_validate_bool(d["all_day"]),
        status=_validate_text(d["status"], max_bytes=64, allow_empty=False),
        local_tags=_validate_string_list(
            d["local_tags"], max_items=MAX_CALENDAR_TAGS, max_bytes=128
        ),
        is_editable=_validate_bool(d["is_editable"]),
        is_recurring=_validate_bool(d["is_recurring"]),
        occurrence_index=(
            _validate_int(d["occurrence_index"], min_value=0, max_value=_U32_MAX)
            if "occurrence_index" in d
            else None
        ),
        read_only_reason=_validate_text(d["read_only_reason"], max_bytes=128),
        annotations=tuple(annotations),
        links=tuple(links),
        can_edit=_validate_bool(d["can_edit"]),
        can_delete=_validate_bool(d["can_delete"]),
        can_copy_local=_validate_bool(d["can_copy_local"]),
        can_annotate=_validate_bool(d["can_annotate"]),
        can_edit_tags=_validate_bool(d["can_edit_tags"]),
        can_manage_links=_validate_bool(d["can_manage_links"]),
        can_create_reminder=_validate_bool(d["can_create_reminder"]),
        can_open_link=can_open_link,
        open_link_target_route=route,
        open_link_label=_validate_text(d["open_link_label"], max_bytes=256),
    )


def _parse_day_buckets(
    raw: Any, valid_item_ids: set[str]
) -> tuple[CalendarDayBucketView, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_CALENDAR_DAY_BUCKETS:
        raise ControlProtocolError("invalid_payload_field")
    out: list[CalendarDayBucketView] = []
    for entry in raw:
        b = _require_exact_keys(
            entry,
            frozenset(
                {
                    "day",
                    "in_month",
                    "is_today",
                    "is_anchor",
                    "item_ids",
                    "busy_minutes",
                    "free_minutes",
                    "all_day_count",
                    "free_slots",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        day_str = _validate_iso_date(b["day"])
        raw_ids = b["item_ids"]
        if not isinstance(raw_ids, list) or len(raw_ids) > MAX_CALENDAR_ITEMS:
            raise ControlProtocolError("invalid_payload_field")
        ids: list[str] = []
        for raw_id in raw_ids:
            iid = _validate_id(raw_id)
            if iid not in valid_item_ids:
                raise ControlProtocolError("invalid_payload_field")
            ids.append(iid)
        out.append(
            CalendarDayBucketView(
                day=day_str,
                in_month=_validate_bool(b["in_month"]),
                is_today=_validate_bool(b["is_today"]),
                is_anchor=_validate_bool(b["is_anchor"]),
                item_ids=tuple(ids),
                busy_minutes=_validate_int(
                    b["busy_minutes"], min_value=0, max_value=MAX_CALENDAR_DAY_MINUTES
                ),
                free_minutes=_validate_int(
                    b["free_minutes"], min_value=0, max_value=MAX_CALENDAR_DAY_MINUTES
                ),
                all_day_count=_validate_int(
                    b["all_day_count"], min_value=0, max_value=MAX_CALENDAR_ITEMS
                ),
                free_slots=_validate_string_list(
                    b["free_slots"], max_items=MAX_CALENDAR_FREE_SLOTS, max_bytes=128
                ),
            )
        )
    return tuple(out)


def _parse_sync_overview(raw: Any) -> CalendarSyncOverviewView:
    d = _require_exact_keys(
        raw,
        frozenset({"accounts", "bindings", "sync_events", "discovered_calendars"}),
        frozenset({"selected_account_id", "selected_binding_id"}),
        non_object_code="invalid_payload_field",
    )
    raw_accts = d["accounts"]
    if not isinstance(raw_accts, list) or len(raw_accts) > MAX_CALENDAR_SYNC_ACCOUNTS:
        raise ControlProtocolError("invalid_payload_field")
    accounts: list[CalendarExternalAccountRowView] = []
    acct_ids: set[int] = set()
    for entry in raw_accts:
        a = _require_exact_keys(
            entry,
            frozenset(
                {
                    "account_id",
                    "provider",
                    "display_name",
                    "status",
                    "server_url",
                    "username",
                    "revoked",
                    "updated_at",
                }
            ),
            non_object_code="invalid_payload_field",
        )
        aid = _validate_int(a["account_id"], min_value=1, max_value=_I64_MAX)
        acct_ids.add(aid)
        accounts.append(
            CalendarExternalAccountRowView(
                account_id=aid,
                provider=_validate_text(a["provider"], max_bytes=64, allow_empty=False),
                display_name=_validate_text(
                    a["display_name"], max_bytes=256, allow_empty=False
                ),
                status=_validate_text(a["status"], max_bytes=64, allow_empty=False),
                server_url=_validate_text(a["server_url"], max_bytes=512),
                username=_validate_text(a["username"], max_bytes=256),
                revoked=_validate_bool(a["revoked"]),
                updated_at=_validate_text(a["updated_at"], max_bytes=128),
            )
        )

    raw_binds = d["bindings"]
    if not isinstance(raw_binds, list) or len(raw_binds) > MAX_CALENDAR_SYNC_BINDINGS:
        raise ControlProtocolError("invalid_payload_field")
    bindings: list[CalendarExternalBindingRowView] = []
    bind_ids: set[int] = set()
    for entry in raw_binds:
        b = _require_exact_keys(
            entry,
            frozenset(
                {
                    "binding_id",
                    "account_id",
                    "calendar_id",
                    "remote_calendar_id",
                    "remote_display_name",
                    "sync_enabled",
                    "last_sync_at",
                    "last_error",
                }
            ),
            frozenset({"sync_interval_minutes"}),
            non_object_code="invalid_payload_field",
        )
        bid = _validate_int(b["binding_id"], min_value=1, max_value=_I64_MAX)
        bind_ids.add(bid)
        bindings.append(
            CalendarExternalBindingRowView(
                binding_id=bid,
                account_id=_validate_int(
                    b["account_id"], min_value=1, max_value=_I64_MAX
                ),
                calendar_id=_validate_int(
                    b["calendar_id"], min_value=1, max_value=_I64_MAX
                ),
                remote_calendar_id=_validate_text(
                    b["remote_calendar_id"], max_bytes=512, allow_empty=False
                ),
                remote_display_name=_validate_text(
                    b["remote_display_name"], max_bytes=256
                ),
                sync_enabled=_validate_bool(b["sync_enabled"]),
                sync_interval_minutes=(
                    _validate_int(
                        b["sync_interval_minutes"], min_value=1, max_value=_U32_MAX
                    )
                    if "sync_interval_minutes" in b
                    else None
                ),
                last_sync_at=_validate_text(b["last_sync_at"], max_bytes=128),
                last_error=_validate_text(b["last_error"], max_bytes=512),
            )
        )

    raw_evs = d["sync_events"]
    if not isinstance(raw_evs, list) or len(raw_evs) > MAX_CALENDAR_SYNC_EVENTS:
        raise ControlProtocolError("invalid_payload_field")
    sync_events: list[CalendarSyncEventRowView] = []
    for entry in raw_evs:
        ev = _require_exact_keys(
            entry,
            frozenset(
                {
                    "event_id",
                    "event_type",
                    "status",
                    "items_seen",
                    "items_upserted",
                    "items_tombstoned",
                    "error_message",
                    "timestamp",
                }
            ),
            frozenset({"binding_id", "account_id"}),
            non_object_code="invalid_payload_field",
        )
        sync_events.append(
            CalendarSyncEventRowView(
                event_id=_validate_int(ev["event_id"], min_value=1, max_value=_I64_MAX),
                binding_id=(
                    _validate_int(ev["binding_id"], min_value=1, max_value=_I64_MAX)
                    if "binding_id" in ev
                    else None
                ),
                account_id=(
                    _validate_int(ev["account_id"], min_value=1, max_value=_I64_MAX)
                    if "account_id" in ev
                    else None
                ),
                event_type=_validate_text(
                    ev["event_type"], max_bytes=64, allow_empty=False
                ),
                status=_validate_text(ev["status"], max_bytes=64, allow_empty=False),
                items_seen=_validate_int(
                    ev["items_seen"], min_value=0, max_value=MAX_CALENDAR_COUNT
                ),
                items_upserted=_validate_int(
                    ev["items_upserted"], min_value=0, max_value=MAX_CALENDAR_COUNT
                ),
                items_tombstoned=_validate_int(
                    ev["items_tombstoned"], min_value=0, max_value=MAX_CALENDAR_COUNT
                ),
                error_message=_validate_text(ev["error_message"], max_bytes=512),
                timestamp=_validate_text(ev["timestamp"], max_bytes=128),
            )
        )

    raw_disc = d["discovered_calendars"]
    if not isinstance(raw_disc, list) or len(raw_disc) > MAX_CALENDAR_DISCOVERED:
        raise ControlProtocolError("invalid_payload_field")
    discovered: list[CalendarExternalDiscoveryRowView] = []
    for entry in raw_disc:
        disc = _require_exact_keys(
            entry,
            frozenset({"account_id", "remote_calendar_id", "remote_display_name"}),
            non_object_code="invalid_payload_field",
        )
        discovered.append(
            CalendarExternalDiscoveryRowView(
                account_id=_validate_int(
                    disc["account_id"], min_value=1, max_value=_I64_MAX
                ),
                remote_calendar_id=_validate_text(
                    disc["remote_calendar_id"], max_bytes=512, allow_empty=False
                ),
                remote_display_name=_validate_text(
                    disc["remote_display_name"], max_bytes=256
                ),
            )
        )

    sel_acct = (
        _validate_int(d["selected_account_id"], min_value=1, max_value=_I64_MAX)
        if "selected_account_id" in d
        else None
    )
    if sel_acct is not None and sel_acct not in acct_ids:
        raise ControlProtocolError("invalid_payload_field")
    sel_bind = (
        _validate_int(d["selected_binding_id"], min_value=1, max_value=_I64_MAX)
        if "selected_binding_id" in d
        else None
    )
    if sel_bind is not None and sel_bind not in bind_ids:
        raise ControlProtocolError("invalid_payload_field")

    return CalendarSyncOverviewView(
        accounts=tuple(accounts),
        bindings=tuple(bindings),
        sync_events=tuple(sync_events),
        discovered_calendars=tuple(discovered),
        selected_account_id=sel_acct,
        selected_binding_id=sel_bind,
    )


@dataclass(frozen=True)
class CalendarCommandRequest:
    action: str
    params: Mapping[str, Any]

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": self.action}
        payload.update(self.params)
        return payload

    def to_message(
        self, request_id: str, *, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CalendarCommandRequest:
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        if "action" not in payload:
            raise ControlProtocolError("missing_payload_field")
        action = _validate_enum(
            payload["action"],
            CALENDAR_ACTIONS,
            err_code="invalid_calendar_action",
        )
        params = _validate_command_params(action, payload)
        return cls(action=action, params=params)

    @classmethod
    def from_message(cls, message: ControlMessage) -> CalendarCommandRequest:
        return cls.from_payload(
            _validate_envelope(message, "calendar.command.request")
        )


def _validate_command_params(
    action: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    if action in {"refresh", "jump_today", "clear_filters"}:
        _require_exact_keys(payload, frozenset({"action"}))
        return {}

    if action == "set_view":
        d = _require_exact_keys(payload, frozenset({"action", "view_mode"}))
        return {
            "view_mode": _validate_enum(
                d["view_mode"],
                CALENDAR_VIEW_MODES,
                err_code="invalid_calendar_view",
            )
        }

    if action in {"step_window", "step_day"}:
        d = _require_exact_keys(payload, frozenset({"action", "delta"}))
        return {"delta": _validate_enum(d["delta"], CALENDAR_DELTAS)}

    if action == "drill_into_day":
        d = _require_exact_keys(payload, frozenset({"action"}), frozenset({"day"}))
        out: dict[str, Any] = {}
        if "day" in d:
            out["day"] = _validate_iso_date(d["day"])
        return out

    if action == "select_item":
        d = _require_exact_keys(payload, frozenset({"action", "item_id"}))
        return {"item_id": _validate_id(d["item_id"])}

    if action == "move_selection":
        d = _require_exact_keys(payload, frozenset({"action", "direction"}))
        return {"direction": _validate_enum(d["direction"], CALENDAR_DIRECTIONS)}

    if action == "set_filter":
        d = _require_exact_keys(
            payload,
            frozenset({"action"}),
            frozenset(
                {
                    "query",
                    "calendar_ids",
                    "show_local",
                    "show_provider",
                    "show_scheduled",
                    "show_events",
                    "show_todos",
                }
            ),
        )
        out = {}
        if "query" in d:
            out["query"] = _validate_query(d["query"])
        if "calendar_ids" in d:
            out["calendar_ids"] = list(
                _validate_positive_int_list(
                    d["calendar_ids"], max_items=MAX_CALENDAR_CALENDARS
                )
            )
        for key in (
            "show_local",
            "show_provider",
            "show_scheduled",
            "show_events",
            "show_todos",
        ):
            if key in d:
                out[key] = _validate_bool(d[key])
        if not out:
            raise ControlProtocolError("missing_payload_field")
        return out

    if action == "switch_source":
        d = _require_exact_keys(payload, frozenset({"action", "source_mode"}))
        return {
            "source_mode": _validate_enum(
                d["source_mode"],
                CALENDAR_SOURCE_MODES,
                err_code="invalid_calendar_source",
            )
        }

    if action == "apply_nav_context":
        d = _require_exact_keys(
            payload,
            frozenset({"action"}),
            frozenset(
                {
                    "view_mode",
                    "anchor_date",
                    "source_mode",
                    "item_id",
                    "calendar_item_id",
                }
            ),
        )
        out = {}
        if "view_mode" in d:
            out["view_mode"] = _validate_enum(
                d["view_mode"],
                CALENDAR_VIEW_MODES,
                err_code="invalid_calendar_view",
            )
        if "anchor_date" in d:
            out["anchor_date"] = _validate_iso_date(d["anchor_date"])
        if "source_mode" in d:
            out["source_mode"] = _validate_enum(
                d["source_mode"],
                CALENDAR_SOURCE_MODES,
                err_code="invalid_calendar_source",
            )
        if "item_id" in d:
            out["item_id"] = _validate_id(d["item_id"])
        if "calendar_item_id" in d:
            out["calendar_item_id"] = _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            )
        return out

    if action == "create_calendar":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "name"}),
            frozenset({"timezone", "description", "color"}),
        )
        name = _validate_text(d["name"], max_bytes=200, allow_empty=False)
        if not name.strip():
            raise ControlProtocolError("invalid_payload_field")
        out = {"name": name}
        if "timezone" in d:
            out["timezone"] = _validate_text(
                d["timezone"], max_bytes=128, allow_empty=False
            )
        if "description" in d:
            out["description"] = _validate_text(
                d["description"], max_bytes=MAX_CALENDAR_TEXT_BYTES
            )
        if "color" in d:
            out["color"] = _validate_text(d["color"], max_bytes=64)
        return out

    if action == "create_item":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "kind", "title"}),
            frozenset(
                {
                    "calendar_id",
                    "description",
                    "location",
                    "start_at",
                    "end_at",
                    "due_at",
                    "timezone",
                    "all_day",
                    "status",
                    "rrule",
                }
            ),
        )
        title = _validate_text(d["title"], max_bytes=500, allow_empty=False)
        if not title.strip():
            raise ControlProtocolError("invalid_payload_field")
        out = {
            "kind": _validate_enum(d["kind"], CALENDAR_ITEM_KINDS),
            "title": title,
        }
        if "calendar_id" in d:
            out["calendar_id"] = _validate_int(
                d["calendar_id"], min_value=1, max_value=_I64_MAX
            )
        if "description" in d:
            out["description"] = _validate_text(
                d["description"],
                max_bytes=MAX_CALENDAR_BODY_BYTES,
                allow_multiline=True,
            )
        if "location" in d:
            out["location"] = _validate_text(d["location"], max_bytes=256)
        for key in ("start_at", "end_at", "due_at", "timezone"):
            if key in d:
                out[key] = _validate_text(d[key], max_bytes=128, allow_empty=False)
        if "all_day" in d:
            out["all_day"] = _validate_bool(d["all_day"])
        if "status" in d:
            out["status"] = _validate_text(d["status"], max_bytes=64, allow_empty=False)
        if "rrule" in d:
            out["rrule"] = _validate_text(d["rrule"], max_bytes=512, allow_empty=False)
        return out

    if action == "update_item":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id"}),
            frozenset(
                {
                    "scope",
                    "occurrence_start",
                    "title",
                    "description",
                    "location",
                    "start_at",
                    "end_at",
                    "due_at",
                    "timezone",
                    "all_day",
                    "status",
                }
            ),
        )
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            )
        }
        scope = "series"
        if "scope" in d:
            scope = _validate_enum(d["scope"], CALENDAR_EDIT_SCOPES)
            out["scope"] = scope
        if "occurrence_start" in d:
            out["occurrence_start"] = _validate_text(
                d["occurrence_start"], max_bytes=128, allow_empty=False
            )
        if scope in {"single", "following"} and "occurrence_start" not in out:
            raise ControlProtocolError("missing_payload_field")
        has_patch = False
        if "title" in d:
            title = _validate_text(d["title"], max_bytes=500, allow_empty=False)
            if not title.strip():
                raise ControlProtocolError("invalid_payload_field")
            out["title"] = title
            has_patch = True
        if "description" in d:
            out["description"] = _validate_text(
                d["description"],
                max_bytes=MAX_CALENDAR_BODY_BYTES,
                allow_multiline=True,
            )
            has_patch = True
        if "location" in d:
            out["location"] = _validate_text(d["location"], max_bytes=256)
            has_patch = True
        for key in ("start_at", "end_at", "due_at", "timezone"):
            if key in d:
                out[key] = _validate_text(d[key], max_bytes=128, allow_empty=False)
                has_patch = True
        if "all_day" in d:
            out["all_day"] = _validate_bool(d["all_day"])
            has_patch = True
        if "status" in d:
            out["status"] = _validate_text(d["status"], max_bytes=64, allow_empty=False)
            has_patch = True
        if not has_patch:
            raise ControlProtocolError("missing_payload_field")
        return out

    if action == "delete_item":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id"}),
            frozenset({"scope", "occurrence_start"}),
        )
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            )
        }
        scope = "series"
        if "scope" in d:
            scope = _validate_enum(d["scope"], CALENDAR_DELETE_SCOPES)
            out["scope"] = scope
        if "occurrence_start" in d:
            out["occurrence_start"] = _validate_text(
                d["occurrence_start"], max_bytes=128, allow_empty=False
            )
        if scope == "single" and "occurrence_start" not in out:
            raise ControlProtocolError("missing_payload_field")
        return out

    if action == "copy_item":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id"}),
            frozenset({"target_calendar_id", "title"}),
        )
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            )
        }
        if "target_calendar_id" in d:
            out["target_calendar_id"] = _validate_int(
                d["target_calendar_id"], min_value=1, max_value=_I64_MAX
            )
        if "title" in d:
            title = _validate_text(d["title"], max_bytes=500, allow_empty=False)
            if not title.strip():
                raise ControlProtocolError("invalid_payload_field")
            out["title"] = title
        return out

    if action == "add_annotation":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id", "body"}),
            frozenset({"tags"}),
        )
        body = _validate_text(
            d["body"],
            max_bytes=MAX_CALENDAR_BODY_BYTES,
            allow_multiline=True,
            allow_empty=False,
        )
        if not body.strip():
            raise ControlProtocolError("invalid_payload_field")
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            ),
            "body": body,
        }
        if "tags" in d:
            out["tags"] = list(
                _validate_string_list(
                    d["tags"], max_items=MAX_CALENDAR_TAGS, max_bytes=128
                )
            )
        return out

    if action == "update_tags":
        d = _require_exact_keys(
            payload, frozenset({"action", "calendar_item_id", "tags"})
        )
        return {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            ),
            "tags": list(
                _validate_string_list(
                    d["tags"], max_items=MAX_CALENDAR_TAGS, max_bytes=128
                )
            ),
        }

    if action == "create_link":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id", "target_type", "target_id"}),
            frozenset({"label"}),
        )
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            ),
            "target_type": _validate_enum(d["target_type"], CALENDAR_SAFE_LINK_TARGETS),
            "target_id": _validate_text(
                d["target_id"], max_bytes=300, allow_empty=False
            ),
        }
        if "label" in d:
            out["label"] = _validate_text(d["label"], max_bytes=256)
        return out

    if action == "delete_link":
        d = _require_exact_keys(
            payload, frozenset({"action", "calendar_item_id", "link_id"})
        )
        return {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            ),
            "link_id": _validate_int(d["link_id"], min_value=1, max_value=_I64_MAX),
        }

    if action == "create_reminder":
        d = _require_exact_keys(
            payload,
            frozenset({"action", "calendar_item_id", "title"}),
            frozenset({"schedule_kind", "run_at", "cron", "timezone", "body"}),
        )
        title = _validate_text(d["title"], max_bytes=200, allow_empty=False)
        if not title.strip():
            raise ControlProtocolError("invalid_payload_field")
        schedule_kind = (
            _validate_enum(d["schedule_kind"], CALENDAR_REMINDER_SCHEDULE_KINDS)
            if "schedule_kind" in d
            else "one_time"
        )
        out = {
            "calendar_item_id": _validate_int(
                d["calendar_item_id"], min_value=1, max_value=_I64_MAX
            ),
            "title": title,
            "schedule_kind": schedule_kind,
        }
        if "run_at" in d:
            out["run_at"] = _validate_text(d["run_at"], max_bytes=128, allow_empty=False)
        if "cron" in d:
            out["cron"] = _validate_text(d["cron"], max_bytes=128, allow_empty=False)
        if "timezone" in d:
            out["timezone"] = _validate_text(
                d["timezone"], max_bytes=128, allow_empty=False
            )
        if "body" in d:
            out["body"] = _validate_text(
                d["body"], max_bytes=MAX_CALENDAR_BODY_BYTES, allow_multiline=True
            )
        if schedule_kind == "one_time" and "run_at" not in out:
            raise ControlProtocolError("missing_payload_field")
        if schedule_kind == "recurring" and ("cron" not in out or "timezone" not in out):
            raise ControlProtocolError("missing_payload_field")
        return out

    if action == "open_linked":
        d = _require_exact_keys(payload, frozenset({"action"}), frozenset({"item_id"}))
        out = {}
        if "item_id" in d:
            out["item_id"] = _validate_id(d["item_id"])
        return out

    if action == "sync_action":
        if "sync_op" not in payload:
            raise ControlProtocolError("missing_payload_field")
        sync_op = _validate_enum(payload["sync_op"], CALENDAR_SYNC_OPS)
        if sync_op == "toggle_auto_sync":
            d = _require_exact_keys(
                payload, frozenset({"action", "sync_op", "enabled"})
            )
            return {"sync_op": sync_op, "enabled": _validate_bool(d["enabled"])}
        if sync_op in {
            "select_account",
            "verify_account",
            "discover_account",
            "revoke_account",
            "delete_account",
        }:
            d = _require_exact_keys(
                payload, frozenset({"action", "sync_op", "account_id"})
            )
            return {
                "sync_op": sync_op,
                "account_id": _validate_int(
                    d["account_id"], min_value=1, max_value=_I64_MAX
                ),
            }
        if sync_op == "bind_remote":
            d = _require_exact_keys(
                payload,
                frozenset(
                    {
                        "action",
                        "sync_op",
                        "account_id",
                        "calendar_id",
                        "remote_calendar_id",
                    }
                ),
                frozenset({"remote_display_name"}),
            )
            out = {
                "sync_op": sync_op,
                "account_id": _validate_int(
                    d["account_id"], min_value=1, max_value=_I64_MAX
                ),
                "calendar_id": _validate_int(
                    d["calendar_id"], min_value=1, max_value=_I64_MAX
                ),
                "remote_calendar_id": _validate_text(
                    d["remote_calendar_id"], max_bytes=512, allow_empty=False
                ),
            }
            if "remote_display_name" in d:
                out["remote_display_name"] = _validate_text(
                    d["remote_display_name"], max_bytes=256
                )
            return out
        # binding ops
        d = _require_exact_keys(
            payload, frozenset({"action", "sync_op", "binding_id"})
        )
        return {
            "sync_op": sync_op,
            "binding_id": _validate_int(
                d["binding_id"], min_value=1, max_value=_I64_MAX
            ),
        }

    raise ControlProtocolError("invalid_calendar_action")


def _parse_navigation(raw: Any) -> CalendarNavigationTargetView:
    d = _require_exact_keys(
        raw,
        frozenset({"target_route", "screen_context"}),
        non_object_code="invalid_payload_field",
    )
    route = _validate_enum(d["target_route"], CALENDAR_NAV_TARGET_ROUTES)
    raw_ctx = d["screen_context"]
    if not isinstance(raw_ctx, Mapping) or len(raw_ctx) > MAX_CALENDAR_NAV_CONTEXT_ENTRIES:
        raise ControlProtocolError("invalid_payload_field")
    ctx: dict[str, str] = {}
    for k, v in raw_ctx.items():
        key = _validate_text(k, max_bytes=64, allow_empty=False)
        val = _validate_text(v, max_bytes=300, allow_empty=False)
        ctx[key] = val
    return CalendarNavigationTargetView(target_route=route, screen_context=ctx)


@dataclass(frozen=True)
class CalendarCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: CalendarSnapshotResponse | None = None
    navigation: CalendarNavigationTargetView | None = None
    reason: str | None = None

    @classmethod
    def from_result(cls, result: CalendarCommandResult) -> CalendarCommandResponse:
        snap = CalendarSnapshotResponse.from_view_snapshot(result.snapshot)
        msg = _sanitize_single_line(result.message, max_bytes=512)
        nav: CalendarNavigationTargetView | None = None
        if (
            result.navigation is not None
            and result.navigation.target_route in CALENDAR_NAV_TARGET_ROUTES
        ):
            clean_ctx: dict[str, str] = {}
            for k, v in list(result.navigation.screen_context.items())[
                :MAX_CALENDAR_NAV_CONTEXT_ENTRIES
            ]:
                clean_k = _sanitize_single_line(str(k), max_bytes=64).strip()
                clean_v = _sanitize_single_line(str(v), max_bytes=300).strip()
                if clean_k and clean_v:
                    clean_ctx[clean_k] = clean_v
            nav = CalendarNavigationTargetView(
                target_route=result.navigation.target_route,
                screen_context=clean_ctx,
            )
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
                result.severity if result.severity in CALENDAR_SEVERITIES else "error"
            ),
            snapshot=snap,
            navigation=nav,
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
        if self.navigation is not None:
            payload["navigation"] = {
                "target_route": self.navigation.target_route,
                "screen_context": dict(self.navigation.screen_context),
            }
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.command.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CalendarCommandResponse:
        d = _require_exact_keys(
            payload,
            frozenset(
                {"action", "accepted", "revision", "status", "message", "severity"}
            ),
            frozenset({"snapshot", "navigation", "reason"}),
        )
        action = _validate_enum(
            d["action"], CALENDAR_ACTIONS, err_code="invalid_calendar_action"
        )
        accepted = _validate_bool(d["accepted"])
        revision = _validate_int(d["revision"], min_value=0, max_value=_U64_MAX)
        status = _validate_enum(d["status"], CALENDAR_STATUSES)
        message = _validate_text(d["message"], max_bytes=512)
        severity = _validate_enum(d["severity"], CALENDAR_SEVERITIES)
        if accepted and status != "ok":
            raise ControlProtocolError("invalid_payload_field")
        if not accepted and status == "ok":
            raise ControlProtocolError("invalid_payload_field")
        snapshot: CalendarSnapshotResponse | None = None
        if "snapshot" in d:
            if not isinstance(d["snapshot"], Mapping):
                raise ControlProtocolError("invalid_payload_field")
            snapshot = CalendarSnapshotResponse.from_payload(d["snapshot"])
        if snapshot is not None and snapshot.revision != revision:
            raise ControlProtocolError("invalid_payload_field")
        navigation = (
            _parse_navigation(d["navigation"]) if "navigation" in d else None
        )
        reason = (
            _validate_text(d["reason"], max_bytes=512, allow_empty=False)
            if "reason" in d
            else None
        )
        return cls(
            action=action,
            accepted=accepted,
            revision=revision,
            status=status,
            message=message,
            severity=severity,
            snapshot=snapshot,
            navigation=navigation,
            reason=reason,
        )

    @classmethod
    def from_message(cls, message: ControlMessage) -> CalendarCommandResponse:
        return cls.from_payload(
            _validate_envelope(message, "calendar.command.response")
        )


class CalendarProtocolHostHandler:
    """Authoritative Python host handler for v3 ``calendar.*`` control messages."""

    def __init__(self, service: CalendarWorkbenchService) -> None:
        self.service = service

    async def handle_snapshot_request(
        self, message: ControlMessage
    ) -> ControlMessage:
        req = CalendarSnapshotRequest.from_message(message)
        snap = await self.service.get_snapshot(refresh=req.refresh)
        return CalendarSnapshotResponse.from_view_snapshot(snap).to_message(
            message.request_id
        )

    async def handle_command_request(
        self, message: ControlMessage
    ) -> ControlMessage:
        req = CalendarCommandRequest.from_message(message)
        result = await self.service.apply_command(req.action, req.params)
        return CalendarCommandResponse.from_result(result).to_message(
            message.request_id
        )

    async def handle_message(self, message: ControlMessage) -> ControlMessage:
        if message.message_type == "calendar.snapshot.request":
            return await self.handle_snapshot_request(message)
        if message.message_type == "calendar.command.request":
            return await self.handle_command_request(message)
        raise ControlProtocolError("unexpected_message_type")

    @staticmethod
    def build_changed_event(
        *,
        revision: int,
        view_mode: str,
        source_mode: str,
        visible_item_count: int,
        request_id: str,
    ) -> ControlMessage:
        event = CalendarChangedEvent(
            revision=max(0, int(revision)),
            view_mode=(
                view_mode if view_mode in CALENDAR_VIEW_MODES else "agenda"
            ),
            source_mode=(
                source_mode if source_mode in CALENDAR_SOURCE_MODES else "local"
            ),
            visible_item_count=max(
                0, min(MAX_CALENDAR_ITEMS, int(visible_item_count))
            ),
        )
        return event.to_message(request_id)


__all__ = [
    "CALENDAR_ACTIONS",
    "CALENDAR_DELTAS",
    "CALENDAR_DIRECTIONS",
    "CALENDAR_NAV_TARGET_ROUTES",
    "CALENDAR_PROTOCOL_SCHEMA_VERSION",
    "CALENDAR_REMINDER_SCHEDULE_KINDS",
    "CALENDAR_SAFE_LINK_TARGETS",
    "CALENDAR_SEVERITIES",
    "CALENDAR_STATUSES",
    "CalendarChangedEvent",
    "CalendarCommandRequest",
    "CalendarCommandResponse",
    "CalendarProtocolHostHandler",
    "CalendarSnapshotRequest",
    "CalendarSnapshotResponse",
    "MAX_CALENDAR_ANNOTATIONS",
    "MAX_CALENDAR_BODY_BYTES",
    "MAX_CALENDAR_CALENDARS",
    "MAX_CALENDAR_CAPABILITY_NOTICES",
    "MAX_CALENDAR_COUNT",
    "MAX_CALENDAR_DAY_BUCKETS",
    "MAX_CALENDAR_DAY_MINUTES",
    "MAX_CALENDAR_DISCOVERED",
    "MAX_CALENDAR_FREE_SLOTS",
    "MAX_CALENDAR_ID_CHARS",
    "MAX_CALENDAR_ITEMS",
    "MAX_CALENDAR_LINKS",
    "MAX_CALENDAR_NAV_CONTEXT_ENTRIES",
    "MAX_CALENDAR_QUERY_CHARS",
    "MAX_CALENDAR_SYNC_ACCOUNTS",
    "MAX_CALENDAR_SYNC_BINDINGS",
    "MAX_CALENDAR_SYNC_EVENTS",
    "MAX_CALENDAR_TAGS",
    "MAX_CALENDAR_TEXT_BYTES",
    "MAX_CALENDAR_WARNINGS",
]
