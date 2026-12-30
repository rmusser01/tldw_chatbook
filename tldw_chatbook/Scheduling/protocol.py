"""Strict v3 ``schedules.*`` control protocol models & host handler (ADR-385 Step 2).

Mirrored 1:1 by ``shell-rs/src/schedules_protocol.rs`` and pinned by shared golden
fixtures under ``Tests/fixtures/protocol/schedules/``.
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
from tldw_chatbook.Scheduling.schedules_view_service import (
    SCHEDULES_CHIPS,
    SCHEDULES_LIVENESS_STATES,
    SCHEDULES_VIEW_MODES,
    ScheduleConflictDetailView,
    ScheduleConflictRowView,
    ScheduleIncidentSummaryView,
    ScheduleQueueDetailView,
    ScheduleQueueRowView,
    ScheduleResultDetailView,
    ScheduleResultRowView,
    ScheduleRunSummaryView,
    SchedulesCapabilitiesView,
    SchedulesCommandResult,
    SchedulesViewService,
    SchedulesViewSnapshot,
)

SCHEDULES_PROTOCOL_SCHEMA_VERSION = 1

MAX_SCHEDULES_ROWS = 500
MAX_SCHEDULES_CONFLICTS = 200
MAX_SCHEDULES_RUNS = 20
MAX_SCHEDULES_INCIDENTS = 20
MAX_SCHEDULES_REFS = 25
MAX_SCHEDULES_COUNT = 1_000_000
MAX_SCHEDULES_ID_CHARS = 160
MAX_SCHEDULES_QUERY_CHARS = 256
MAX_SCHEDULES_TITLE_CHARS = 300
MAX_SCHEDULES_TEXT_BYTES = 1024
MAX_SCHEDULES_BODY_BYTES = 16_384
_U64_MAX = (1 << 64) - 1

SCHEDULES_ACTIONS: frozenset[str] = frozenset(
    {
        "refresh",
        "set_view",
        "set_chip",
        "set_filter",
        "clear_filters",
        "select_row",
        "move_selection",
        "apply_nav_context",
        "toggle_enabled",
        "run_now",
        "create_reminder",
        "delete_reminder",
        "duplicate_row",
        "review_result",
        "acknowledge_incident",
        "sync_now",
    }
)
SCHEDULES_STATUSES: frozenset[str] = frozenset({"ok", "declined", "error"})
SCHEDULES_SEVERITIES: frozenset[str] = frozenset({"information", "warning", "error"})
SCHEDULES_ROW_KINDS: frozenset[str] = frozenset({"reminder", "definition"})
SCHEDULES_BUCKETS: frozenset[str] = frozenset({"active", "paused", "completed"})
SCHEDULES_REVIEW_STATES: frozenset[str] = frozenset({"unread", "read", "dismissed"})
SCHEDULES_DIRECTIONS: frozenset[str] = frozenset({"up", "down"})
SCHEDULES_KINDS: frozenset[str] = frozenset({"one_time", "recurring"})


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


def _sanitize_single_line(value: str, *, max_bytes: int = MAX_SCHEDULES_TEXT_BYTES) -> str:
    cleaned = "".join(
        " " if ch in ("\n", "\r", "\t") else ch
        for ch in value
        if not (ord(ch) < 0x20 and ch not in ("\n", "\r", "\t"))
        and not (0x7F <= ord(ch) <= 0x9F)
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _sanitize_id(
    value: str, *, max_chars: int = MAX_SCHEDULES_ID_CHARS, fallback: str = ""
) -> str:
    cleaned = _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]
    return cleaned if cleaned else fallback


def _sanitize_query(value: str, *, max_chars: int = MAX_SCHEDULES_QUERY_CHARS) -> str:
    return _sanitize_single_line(value, max_bytes=max_chars * 4)[:max_chars]


def _sanitize_multiline(value: str, *, max_bytes: int = MAX_SCHEDULES_BODY_BYTES) -> str:
    cleaned = "".join(
        ch
        for ch in value
        if ord(ch) in (0x09, 0x0A, 0x0D)
        or (ord(ch) >= 0x20 and not (0x7F <= ord(ch) <= 0x9F))
    )
    return _clip_utf8_bytes(cleaned, max_bytes)


def _clip_utf8_bytes(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    clipped = encoded[:max_bytes]
    while clipped:
        try:
            return clipped.decode("utf-8")
        except UnicodeDecodeError:
            clipped = clipped[:-1]
    return ""


def _require_exact_keys(
    mapping: Any,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    *,
    err_code: str = "invalid_payload_field",
) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ControlProtocolError(err_code)
    keys = set(mapping.keys())
    if not required.issubset(keys):
        raise ControlProtocolError("missing_payload_field")
    if not keys.issubset(required | optional):
        raise ControlProtocolError("unknown_payload_field")
    for key in optional:
        if key in mapping and mapping[key] is None:
            raise ControlProtocolError("invalid_payload_field")
    return mapping


def _validate_bool(value: Any, *, err_code: str = "invalid_payload_field") -> bool:
    if not isinstance(value, bool):
        raise ControlProtocolError(err_code)
    return value


def _validate_int(
    value: Any,
    *,
    min_value: int = 0,
    max_value: int = _U64_MAX,
    err_code: str = "invalid_payload_field",
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ControlProtocolError(err_code)
    if value < min_value or value > max_value:
        raise ControlProtocolError(err_code)
    return value


def _validate_id(
    value: Any,
    *,
    allow_empty: bool = False,
    max_chars: int = MAX_SCHEDULES_ID_CHARS,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if not value:
        if allow_empty:
            return value
        raise ControlProtocolError(err_code)
    if len(value) > max_chars or _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_text(
    value: Any,
    *,
    max_bytes: int = MAX_SCHEDULES_TEXT_BYTES,
    allow_multiline: bool = False,
    err_code: str = "invalid_payload_field",
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError(err_code)
    if len(value.encode("utf-8")) > max_bytes:
        raise ControlProtocolError(err_code)
    if allow_multiline:
        if _has_disallowed_multiline_control_chars(value):
            raise ControlProtocolError(err_code)
    elif _has_control_chars(value):
        raise ControlProtocolError(err_code)
    return value


def _validate_enum(
    value: Any, allowed: frozenset[str], *, err_code: str = "invalid_payload_field"
) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError("invalid_payload_field")
    if value not in allowed:
        raise ControlProtocolError(err_code)
    return value


def _validate_query(value: Any) -> str:
    if not isinstance(value, str):
        raise ControlProtocolError("invalid_payload_field")
    if len(value) > MAX_SCHEDULES_QUERY_CHARS or _has_control_chars(value):
        raise ControlProtocolError("invalid_schedules_filter")
    return value


def _validate_envelope(message: ControlMessage, expected_type: str) -> Mapping[str, Any]:
    if message.version != CONTROL_PROTOCOL_VERSION:
        raise ControlProtocolError("unsupported_protocol_version")
    if message.message_type != expected_type:
        raise ControlProtocolError("unexpected_message_type")
    if not isinstance(message.payload, Mapping):
        raise ControlProtocolError("invalid_payload")
    return message.payload


# -- Wire Payload Builders & Validators --------------------------------------


def _serialize_capabilities(caps: SchedulesCapabilitiesView) -> dict[str, Any]:
    return {
        "has_service": bool(caps.has_service),
        "can_create_reminder": bool(caps.can_create_reminder),
        "can_sync": bool(caps.can_sync),
        "has_scheduler_loop": bool(caps.has_scheduler_loop),
        "has_automation_runner": bool(caps.has_automation_runner),
    }


def _validate_capabilities(raw: Any) -> SchedulesCapabilitiesView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "has_service",
                "can_create_reminder",
                "can_sync",
                "has_scheduler_loop",
                "has_automation_runner",
            }
        ),
    )
    return SchedulesCapabilitiesView(
        has_service=_validate_bool(data["has_service"]),
        can_create_reminder=_validate_bool(data["can_create_reminder"]),
        can_sync=_validate_bool(data["can_sync"]),
        has_scheduler_loop=_validate_bool(data["has_scheduler_loop"]),
        has_automation_runner=_validate_bool(data["has_automation_runner"]),
    )


def _serialize_queue_row(row: ScheduleQueueRowView) -> dict[str, Any]:
    return {
        "row_id": _sanitize_id(row.row_id, fallback="row"),
        "local_id": _sanitize_id(row.local_id, fallback="item"),
        "kind": row.kind if row.kind in SCHEDULES_ROW_KINDS else "reminder",
        "title": _sanitize_single_line(row.title),
        "schedule_summary": _sanitize_single_line(row.schedule_summary),
        "next_run_label": _sanitize_single_line(row.next_run_label),
        "owner_id": _sanitize_id(row.owner_id),
        "owner_label": _sanitize_single_line(row.owner_label),
        "bucket": row.bucket if row.bucket in SCHEDULES_BUCKETS else "active",
        "glyph": _sanitize_single_line(row.glyph, max_bytes=16),
        "status_label": _sanitize_single_line(row.status_label, max_bytes=64),
        "unread_count": min(MAX_SCHEDULES_COUNT, max(0, int(row.unread_count))),
        "transfer_state": _sanitize_single_line(row.transfer_state, max_bytes=64),
        "family": _sanitize_single_line(row.family, max_bytes=64),
    }


def _validate_queue_row(raw: Any) -> ScheduleQueueRowView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "row_id",
                "local_id",
                "kind",
                "title",
                "schedule_summary",
                "next_run_label",
                "owner_id",
                "owner_label",
                "bucket",
                "glyph",
                "status_label",
                "unread_count",
                "transfer_state",
                "family",
            }
        ),
    )
    return ScheduleQueueRowView(
        row_id=_validate_id(data["row_id"]),
        local_id=_validate_id(data["local_id"]),
        kind=_validate_enum(data["kind"], SCHEDULES_ROW_KINDS),
        title=_validate_text(data["title"]),
        schedule_summary=_validate_text(data["schedule_summary"]),
        next_run_label=_validate_text(data["next_run_label"]),
        owner_id=_validate_id(data["owner_id"], allow_empty=True),
        owner_label=_validate_text(data["owner_label"]),
        bucket=_validate_enum(data["bucket"], SCHEDULES_BUCKETS),
        glyph=_validate_text(data["glyph"], max_bytes=16),
        status_label=_validate_text(data["status_label"], max_bytes=64),
        unread_count=_validate_int(data["unread_count"], max_value=MAX_SCHEDULES_COUNT),
        transfer_state=_validate_text(data["transfer_state"], max_bytes=64),
        family=_validate_text(data["family"], max_bytes=64),
    )


def _serialize_run(run: ScheduleRunSummaryView) -> dict[str, Any]:
    return {
        "run_id": _sanitize_id(run.run_id),
        "status": _sanitize_single_line(run.status, max_bytes=64),
        "outcome": _sanitize_single_line(run.outcome, max_bytes=64),
        "trigger_reason": _sanitize_single_line(run.trigger_reason, max_bytes=64),
        "started_at": _sanitize_single_line(run.started_at, max_bytes=128),
        "ended_at": _sanitize_single_line(run.ended_at, max_bytes=128),
        "summary": _sanitize_single_line(run.summary),
    }


def _validate_run(raw: Any) -> ScheduleRunSummaryView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "run_id",
                "status",
                "outcome",
                "trigger_reason",
                "started_at",
                "ended_at",
                "summary",
            }
        ),
    )
    return ScheduleRunSummaryView(
        run_id=_validate_id(data["run_id"], allow_empty=True),
        status=_validate_text(data["status"], max_bytes=64),
        outcome=_validate_text(data["outcome"], max_bytes=64),
        trigger_reason=_validate_text(data["trigger_reason"], max_bytes=64),
        started_at=_validate_text(data["started_at"], max_bytes=128),
        ended_at=_validate_text(data["ended_at"], max_bytes=128),
        summary=_validate_text(data["summary"]),
    )


def _serialize_incident(inc: ScheduleIncidentSummaryView) -> dict[str, Any]:
    return {
        "incident_id": max(0, int(inc.incident_id)),
        "severity": _sanitize_single_line(inc.severity, max_bytes=32),
        "summary": _sanitize_single_line(inc.summary),
        "created_at": _sanitize_single_line(inc.created_at, max_bytes=128),
        "acknowledged": bool(inc.acknowledged),
    }


def _validate_incident(raw: Any) -> ScheduleIncidentSummaryView:
    data = _require_exact_keys(
        raw,
        frozenset({"incident_id", "severity", "summary", "created_at", "acknowledged"}),
    )
    return ScheduleIncidentSummaryView(
        incident_id=_validate_int(data["incident_id"]),
        severity=_validate_text(data["severity"], max_bytes=32),
        summary=_validate_text(data["summary"]),
        created_at=_validate_text(data["created_at"], max_bytes=128),
        acknowledged=_validate_bool(data["acknowledged"]),
    )


def _serialize_queue_detail(detail: ScheduleQueueDetailView) -> dict[str, Any]:
    return {
        "row_id": _sanitize_id(detail.row_id, fallback="row"),
        "local_id": _sanitize_id(detail.local_id, fallback="item"),
        "kind": detail.kind if detail.kind in SCHEDULES_ROW_KINDS else "reminder",
        "title": _sanitize_single_line(detail.title),
        "subtitle": _sanitize_single_line(detail.subtitle),
        "body_text": _sanitize_multiline(detail.body_text),
        "schedule_summary": _sanitize_single_line(detail.schedule_summary),
        "next_run_label": _sanitize_single_line(detail.next_run_label),
        "last_run_label": _sanitize_single_line(detail.last_run_label),
        "owner_id": _sanitize_id(detail.owner_id),
        "owner_label": _sanitize_single_line(detail.owner_label),
        "bucket": detail.bucket if detail.bucket in SCHEDULES_BUCKETS else "active",
        "status_label": _sanitize_single_line(detail.status_label, max_bytes=64),
        "health_label": _sanitize_single_line(detail.health_label, max_bytes=64),
        "family": _sanitize_single_line(detail.family, max_bytes=64),
        "transfer_state": _sanitize_single_line(detail.transfer_state, max_bytes=64),
        "transfer_locked_reason": _sanitize_single_line(detail.transfer_locked_reason),
        "missed_count": min(MAX_SCHEDULES_COUNT, max(0, int(detail.missed_count))),
        "unread_count": min(MAX_SCHEDULES_COUNT, max(0, int(detail.unread_count))),
        "can_toggle": bool(detail.can_toggle),
        "toggle_label": _sanitize_single_line(detail.toggle_label, max_bytes=64),
        "can_run_now": bool(detail.can_run_now),
        "run_now_reason": _sanitize_single_line(detail.run_now_reason),
        "can_delete": bool(detail.can_delete),
        "delete_label": _sanitize_single_line(detail.delete_label, max_bytes=64),
        "can_duplicate": bool(detail.can_duplicate),
        "recent_runs": [
            _serialize_run(r) for r in detail.recent_runs[:MAX_SCHEDULES_RUNS]
        ],
        "open_incidents": [
            _serialize_incident(i)
            for i in detail.open_incidents[:MAX_SCHEDULES_INCIDENTS]
        ],
    }


def _validate_queue_detail(raw: Any) -> ScheduleQueueDetailView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "row_id",
                "local_id",
                "kind",
                "title",
                "subtitle",
                "body_text",
                "schedule_summary",
                "next_run_label",
                "last_run_label",
                "owner_id",
                "owner_label",
                "bucket",
                "status_label",
                "health_label",
                "family",
                "transfer_state",
                "transfer_locked_reason",
                "missed_count",
                "unread_count",
                "can_toggle",
                "toggle_label",
                "can_run_now",
                "run_now_reason",
                "can_delete",
                "delete_label",
                "can_duplicate",
                "recent_runs",
                "open_incidents",
            }
        ),
    )
    runs_raw = data["recent_runs"]
    if not isinstance(runs_raw, list) or len(runs_raw) > MAX_SCHEDULES_RUNS:
        raise ControlProtocolError("invalid_payload_field")
    inc_raw = data["open_incidents"]
    if not isinstance(inc_raw, list) or len(inc_raw) > MAX_SCHEDULES_INCIDENTS:
        raise ControlProtocolError("invalid_payload_field")
    return ScheduleQueueDetailView(
        row_id=_validate_id(data["row_id"]),
        local_id=_validate_id(data["local_id"]),
        kind=_validate_enum(data["kind"], SCHEDULES_ROW_KINDS),
        title=_validate_text(data["title"]),
        subtitle=_validate_text(data["subtitle"]),
        body_text=_validate_text(
            data["body_text"], max_bytes=MAX_SCHEDULES_BODY_BYTES, allow_multiline=True
        ),
        schedule_summary=_validate_text(data["schedule_summary"]),
        next_run_label=_validate_text(data["next_run_label"]),
        last_run_label=_validate_text(data["last_run_label"]),
        owner_id=_validate_id(data["owner_id"], allow_empty=True),
        owner_label=_validate_text(data["owner_label"]),
        bucket=_validate_enum(data["bucket"], SCHEDULES_BUCKETS),
        status_label=_validate_text(data["status_label"], max_bytes=64),
        health_label=_validate_text(data["health_label"], max_bytes=64),
        family=_validate_text(data["family"], max_bytes=64),
        transfer_state=_validate_text(data["transfer_state"], max_bytes=64),
        transfer_locked_reason=_validate_text(data["transfer_locked_reason"]),
        missed_count=_validate_int(data["missed_count"], max_value=MAX_SCHEDULES_COUNT),
        unread_count=_validate_int(data["unread_count"], max_value=MAX_SCHEDULES_COUNT),
        can_toggle=_validate_bool(data["can_toggle"]),
        toggle_label=_validate_text(data["toggle_label"], max_bytes=64),
        can_run_now=_validate_bool(data["can_run_now"]),
        run_now_reason=_validate_text(data["run_now_reason"]),
        can_delete=_validate_bool(data["can_delete"]),
        delete_label=_validate_text(data["delete_label"], max_bytes=64),
        can_duplicate=_validate_bool(data["can_duplicate"]),
        recent_runs=tuple(_validate_run(r) for r in runs_raw),
        open_incidents=tuple(_validate_incident(i) for i in inc_raw),
    )


def _serialize_result_row(row: ScheduleResultRowView) -> dict[str, Any]:
    return {
        "result_id": _sanitize_id(row.result_id, fallback="result"),
        "definition_id": _sanitize_id(row.definition_id),
        "definition_name": _sanitize_single_line(row.definition_name),
        "kind": _sanitize_single_line(row.kind, max_bytes=64),
        "title": _sanitize_single_line(row.title),
        "summary": _sanitize_single_line(row.summary),
        "review_state": row.review_state if row.review_state in SCHEDULES_REVIEW_STATES else "unread",
        "owner_label": _sanitize_single_line(row.owner_label),
        "created_at": _sanitize_single_line(row.created_at, max_bytes=128),
        "source_ref_count": min(MAX_SCHEDULES_COUNT, max(0, int(row.source_ref_count))),
    }


def _validate_result_row(raw: Any) -> ScheduleResultRowView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "result_id",
                "definition_id",
                "definition_name",
                "kind",
                "title",
                "summary",
                "review_state",
                "owner_label",
                "created_at",
                "source_ref_count",
            }
        ),
    )
    return ScheduleResultRowView(
        result_id=_validate_id(data["result_id"]),
        definition_id=_validate_id(data["definition_id"], allow_empty=True),
        definition_name=_validate_text(data["definition_name"]),
        kind=_validate_text(data["kind"], max_bytes=64),
        title=_validate_text(data["title"]),
        summary=_validate_text(data["summary"]),
        review_state=_validate_enum(data["review_state"], SCHEDULES_REVIEW_STATES),
        owner_label=_validate_text(data["owner_label"]),
        created_at=_validate_text(data["created_at"], max_bytes=128),
        source_ref_count=_validate_int(
            data["source_ref_count"], max_value=MAX_SCHEDULES_COUNT
        ),
    )


def _serialize_result_detail(detail: ScheduleResultDetailView) -> dict[str, Any]:
    return {
        "result_id": _sanitize_id(detail.result_id, fallback="result"),
        "definition_id": _sanitize_id(detail.definition_id),
        "definition_name": _sanitize_single_line(detail.definition_name),
        "run_id": _sanitize_id(detail.run_id),
        "kind": _sanitize_single_line(detail.kind, max_bytes=64),
        "title": _sanitize_single_line(detail.title),
        "summary": _sanitize_multiline(detail.summary),
        "answer_text": _sanitize_multiline(detail.answer_text),
        "review_state": detail.review_state if detail.review_state in SCHEDULES_REVIEW_STATES else "unread",
        "review_note": _sanitize_multiline(detail.review_note, max_bytes=MAX_SCHEDULES_TEXT_BYTES),
        "owner_label": _sanitize_single_line(detail.owner_label),
        "created_at": _sanitize_single_line(detail.created_at, max_bytes=128),
        "source_refs": [
            _sanitize_single_line(ref) for ref in detail.source_refs[:MAX_SCHEDULES_REFS]
        ],
    }


def _validate_result_detail(raw: Any) -> ScheduleResultDetailView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "result_id",
                "definition_id",
                "definition_name",
                "run_id",
                "kind",
                "title",
                "summary",
                "answer_text",
                "review_state",
                "review_note",
                "owner_label",
                "created_at",
                "source_refs",
            }
        ),
    )
    refs_raw = data["source_refs"]
    if not isinstance(refs_raw, list) or len(refs_raw) > MAX_SCHEDULES_REFS:
        raise ControlProtocolError("invalid_payload_field")
    return ScheduleResultDetailView(
        result_id=_validate_id(data["result_id"]),
        definition_id=_validate_id(data["definition_id"], allow_empty=True),
        definition_name=_validate_text(data["definition_name"]),
        run_id=_validate_id(data["run_id"], allow_empty=True),
        kind=_validate_text(data["kind"], max_bytes=64),
        title=_validate_text(data["title"]),
        summary=_validate_text(
            data["summary"], max_bytes=MAX_SCHEDULES_BODY_BYTES, allow_multiline=True
        ),
        answer_text=_validate_text(
            data["answer_text"], max_bytes=MAX_SCHEDULES_BODY_BYTES, allow_multiline=True
        ),
        review_state=_validate_enum(data["review_state"], SCHEDULES_REVIEW_STATES),
        review_note=_validate_text(
            data["review_note"], max_bytes=MAX_SCHEDULES_TEXT_BYTES, allow_multiline=True
        ),
        owner_label=_validate_text(data["owner_label"]),
        created_at=_validate_text(data["created_at"], max_bytes=128),
        source_refs=tuple(_validate_text(ref) for ref in refs_raw),
    )


def _serialize_conflict_row(row: ScheduleConflictRowView) -> dict[str, Any]:
    return {
        "conflict_id": _sanitize_id(row.conflict_id, fallback="conflict"),
        "entity_kind": _sanitize_single_line(row.entity_kind, max_bytes=64),
        "entity_id": _sanitize_id(row.entity_id),
        "title": _sanitize_single_line(row.title),
        "owner_label": _sanitize_single_line(row.owner_label),
        "local_updated_at": _sanitize_single_line(row.local_updated_at, max_bytes=128),
        "server_updated_at": _sanitize_single_line(row.server_updated_at, max_bytes=128),
        "summary": _sanitize_single_line(row.summary),
        "retry_count": min(MAX_SCHEDULES_COUNT, max(0, int(row.retry_count))),
    }


def _validate_conflict_row(raw: Any) -> ScheduleConflictRowView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "conflict_id",
                "entity_kind",
                "entity_id",
                "title",
                "owner_label",
                "local_updated_at",
                "server_updated_at",
                "summary",
                "retry_count",
            }
        ),
    )
    return ScheduleConflictRowView(
        conflict_id=_validate_id(data["conflict_id"]),
        entity_kind=_validate_text(data["entity_kind"], max_bytes=64),
        entity_id=_validate_id(data["entity_id"], allow_empty=True),
        title=_validate_text(data["title"]),
        owner_label=_validate_text(data["owner_label"]),
        local_updated_at=_validate_text(data["local_updated_at"], max_bytes=128),
        server_updated_at=_validate_text(data["server_updated_at"], max_bytes=128),
        summary=_validate_text(data["summary"]),
        retry_count=_validate_int(data["retry_count"], max_value=MAX_SCHEDULES_COUNT),
    )


def _serialize_conflict_detail(detail: ScheduleConflictDetailView) -> dict[str, Any]:
    return {
        "conflict_id": _sanitize_id(detail.conflict_id, fallback="conflict"),
        "entity_kind": _sanitize_single_line(detail.entity_kind, max_bytes=64),
        "entity_id": _sanitize_id(detail.entity_id),
        "title": _sanitize_single_line(detail.title),
        "owner_label": _sanitize_single_line(detail.owner_label),
        "local_updated_at": _sanitize_single_line(detail.local_updated_at, max_bytes=128),
        "server_updated_at": _sanitize_single_line(detail.server_updated_at, max_bytes=128),
        "summary": _sanitize_single_line(detail.summary),
        "local_excerpt": _sanitize_multiline(detail.local_excerpt),
        "server_excerpt": _sanitize_multiline(detail.server_excerpt),
        "retry_count": min(MAX_SCHEDULES_COUNT, max(0, int(detail.retry_count))),
    }


def _validate_conflict_detail(raw: Any) -> ScheduleConflictDetailView:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "conflict_id",
                "entity_kind",
                "entity_id",
                "title",
                "owner_label",
                "local_updated_at",
                "server_updated_at",
                "summary",
                "local_excerpt",
                "server_excerpt",
                "retry_count",
            }
        ),
    )
    return ScheduleConflictDetailView(
        conflict_id=_validate_id(data["conflict_id"]),
        entity_kind=_validate_text(data["entity_kind"], max_bytes=64),
        entity_id=_validate_id(data["entity_id"], allow_empty=True),
        title=_validate_text(data["title"]),
        owner_label=_validate_text(data["owner_label"]),
        local_updated_at=_validate_text(data["local_updated_at"], max_bytes=128),
        server_updated_at=_validate_text(data["server_updated_at"], max_bytes=128),
        summary=_validate_text(data["summary"]),
        local_excerpt=_validate_text(
            data["local_excerpt"], max_bytes=MAX_SCHEDULES_BODY_BYTES, allow_multiline=True
        ),
        server_excerpt=_validate_text(
            data["server_excerpt"], max_bytes=MAX_SCHEDULES_BODY_BYTES, allow_multiline=True
        ),
        retry_count=_validate_int(data["retry_count"], max_value=MAX_SCHEDULES_COUNT),
    )


def _serialize_snapshot_payload(snap: SchedulesViewSnapshot) -> dict[str, Any]:
    view = snap.view if snap.view in SCHEDULES_VIEW_MODES else "queue"
    ser_queue = [_serialize_queue_row(r) for r in snap.queue_rows[:MAX_SCHEDULES_ROWS]]
    ser_results = [
        _serialize_result_row(r) for r in snap.result_rows[:MAX_SCHEDULES_ROWS]
    ]
    ser_conflicts = [
        _serialize_conflict_row(r) for r in snap.conflict_rows[:MAX_SCHEDULES_CONFLICTS]
    ]

    selected_id = _sanitize_id(snap.selected_row_id)
    if view == "queue":
        valid_ids = {r["row_id"] for r in ser_queue}
    elif view == "results":
        valid_ids = {r["result_id"] for r in ser_results}
    else:
        valid_ids = {r["conflict_id"] for r in ser_conflicts}

    ser_q_detail = (
        _serialize_queue_detail(snap.selected_queue_detail)
        if snap.selected_queue_detail is not None and view == "queue"
        else None
    )
    ser_r_detail = (
        _serialize_result_detail(snap.selected_result_detail)
        if snap.selected_result_detail is not None and view == "results"
        else None
    )
    ser_c_detail = (
        _serialize_conflict_detail(snap.selected_conflict_detail)
        if snap.selected_conflict_detail is not None and view == "conflicts"
        else None
    )

    if selected_id and selected_id not in valid_ids:
        selected_id = ""
        ser_q_detail = None
        ser_r_detail = None
        ser_c_detail = None

    active_count = min(MAX_SCHEDULES_COUNT, max(0, int(snap.active_count)))
    paused_count = min(MAX_SCHEDULES_COUNT, max(0, int(snap.paused_count)))
    completed_count = min(MAX_SCHEDULES_COUNT, max(0, int(snap.completed_count)))
    bucket_sum = active_count + paused_count + completed_count
    total_queue_count = min(
        MAX_SCHEDULES_COUNT,
        max(len(ser_queue), bucket_sum, int(snap.total_queue_count)),
    )
    if total_queue_count > bucket_sum:
        # Keep cross-field bucket-sum invariant exact if caller passed mismatched counts.
        active_count = min(MAX_SCHEDULES_COUNT, active_count + (total_queue_count - bucket_sum))
        total_queue_count = active_count + paused_count + completed_count

    total_results_count = min(
        MAX_SCHEDULES_COUNT, max(len(ser_results), int(snap.total_results_count))
    )
    unread_results_count = min(
        total_results_count, max(0, int(snap.unread_results_count))
    )
    open_conflicts_count = min(
        MAX_SCHEDULES_COUNT, max(len(ser_conflicts), int(snap.open_conflicts_count))
    )

    payload: dict[str, Any] = {
        "schema_version": SCHEDULES_PROTOCOL_SCHEMA_VERSION,
        "revision": max(0, int(snap.revision)),
        "view": view,
        "chip": snap.chip if snap.chip in SCHEDULES_CHIPS else "all",
        "filter_text": _sanitize_query(snap.filter_text),
        "liveness_state": (
            snap.liveness_state
            if snap.liveness_state in SCHEDULES_LIVENESS_STATES
            else "never_started"
        ),
        "liveness_line": _sanitize_single_line(snap.liveness_line),
        "sync_status_line": _sanitize_single_line(snap.sync_status_line),
        "status_line": _sanitize_single_line(snap.status_line),
        "total_queue_count": total_queue_count,
        "active_count": active_count,
        "paused_count": paused_count,
        "completed_count": completed_count,
        "unread_results_count": unread_results_count,
        "total_results_count": total_results_count,
        "open_conflicts_count": open_conflicts_count,
        "selected_row_id": selected_id,
        "queue_rows": ser_queue,
        "result_rows": ser_results,
        "conflict_rows": ser_conflicts,
        "capabilities": _serialize_capabilities(snap.capabilities),
    }
    if ser_q_detail is not None and ser_q_detail["row_id"] == selected_id:
        payload["selected_queue_detail"] = ser_q_detail
    if ser_r_detail is not None and ser_r_detail["result_id"] == selected_id:
        payload["selected_result_detail"] = ser_r_detail
    if ser_c_detail is not None and ser_c_detail["conflict_id"] == selected_id:
        payload["selected_conflict_detail"] = ser_c_detail
    return payload


def _validate_snapshot_payload(raw: Any) -> SchedulesViewSnapshot:
    data = _require_exact_keys(
        raw,
        frozenset(
            {
                "schema_version",
                "revision",
                "view",
                "chip",
                "filter_text",
                "liveness_state",
                "liveness_line",
                "sync_status_line",
                "status_line",
                "total_queue_count",
                "active_count",
                "paused_count",
                "completed_count",
                "unread_results_count",
                "total_results_count",
                "open_conflicts_count",
                "selected_row_id",
                "queue_rows",
                "result_rows",
                "conflict_rows",
                "capabilities",
            }
        ),
        frozenset(
            {
                "selected_queue_detail",
                "selected_result_detail",
                "selected_conflict_detail",
            }
        ),
    )
    schema_version = _validate_int(data["schema_version"], min_value=0, max_value=0xFFFFFFFF)
    if schema_version != SCHEDULES_PROTOCOL_SCHEMA_VERSION:
        raise ControlProtocolError("unsupported_schema_version")
    revision = _validate_int(data["revision"])
    view = _validate_enum(
        data["view"], SCHEDULES_VIEW_MODES, err_code="invalid_schedules_view"
    )
    chip = _validate_enum(
        data["chip"], SCHEDULES_CHIPS, err_code="invalid_schedules_chip"
    )
    filter_text = _validate_query(data["filter_text"])
    liveness_state = _validate_enum(data["liveness_state"], SCHEDULES_LIVENESS_STATES)
    liveness_line = _validate_text(data["liveness_line"])
    sync_status_line = _validate_text(data["sync_status_line"])
    status_line = _validate_text(data["status_line"])
    total_queue_count = _validate_int(
        data["total_queue_count"], max_value=MAX_SCHEDULES_COUNT
    )
    active_count = _validate_int(data["active_count"], max_value=MAX_SCHEDULES_COUNT)
    paused_count = _validate_int(data["paused_count"], max_value=MAX_SCHEDULES_COUNT)
    completed_count = _validate_int(
        data["completed_count"], max_value=MAX_SCHEDULES_COUNT
    )
    unread_results_count = _validate_int(
        data["unread_results_count"], max_value=MAX_SCHEDULES_COUNT
    )
    total_results_count = _validate_int(
        data["total_results_count"], max_value=MAX_SCHEDULES_COUNT
    )
    open_conflicts_count = _validate_int(
        data["open_conflicts_count"], max_value=MAX_SCHEDULES_COUNT
    )
    selected_row_id = _validate_id(data["selected_row_id"], allow_empty=True)

    q_raw = data["queue_rows"]
    if not isinstance(q_raw, list) or len(q_raw) > MAX_SCHEDULES_ROWS:
        raise ControlProtocolError("invalid_payload_field")
    queue_rows = tuple(_validate_queue_row(r) for r in q_raw)

    r_raw = data["result_rows"]
    if not isinstance(r_raw, list) or len(r_raw) > MAX_SCHEDULES_ROWS:
        raise ControlProtocolError("invalid_payload_field")
    result_rows = tuple(_validate_result_row(r) for r in r_raw)

    c_raw = data["conflict_rows"]
    if not isinstance(c_raw, list) or len(c_raw) > MAX_SCHEDULES_CONFLICTS:
        raise ControlProtocolError("invalid_payload_field")
    conflict_rows = tuple(_validate_conflict_row(c) for c in c_raw)

    capabilities = _validate_capabilities(data["capabilities"])

    # Cross-field snapshot invariants (I5)
    if total_queue_count < len(queue_rows):
        raise ControlProtocolError("invalid_payload_field")
    if active_count + paused_count + completed_count != total_queue_count:
        raise ControlProtocolError("invalid_payload_field")
    if total_results_count < len(result_rows):
        raise ControlProtocolError("invalid_payload_field")
    if unread_results_count > total_results_count:
        raise ControlProtocolError("invalid_payload_field")
    if open_conflicts_count < len(conflict_rows):
        raise ControlProtocolError("invalid_payload_field")

    if selected_row_id:
        if view == "queue":
            active_ids = {r.row_id for r in queue_rows}
        elif view == "results":
            active_ids = {r.result_id for r in result_rows}
        else:
            active_ids = {r.conflict_id for r in conflict_rows}
        if selected_row_id not in active_ids:
            raise ControlProtocolError("invalid_payload_field")

    selected_queue_detail = (
        _validate_queue_detail(data["selected_queue_detail"])
        if "selected_queue_detail" in data
        else None
    )
    selected_result_detail = (
        _validate_result_detail(data["selected_result_detail"])
        if "selected_result_detail" in data
        else None
    )
    selected_conflict_detail = (
        _validate_conflict_detail(data["selected_conflict_detail"])
        if "selected_conflict_detail" in data
        else None
    )

    if selected_queue_detail is not None and (
        view != "queue" or selected_queue_detail.row_id != selected_row_id
    ):
        raise ControlProtocolError("invalid_payload_field")
    if selected_result_detail is not None and (
        view != "results" or selected_result_detail.result_id != selected_row_id
    ):
        raise ControlProtocolError("invalid_payload_field")
    if selected_conflict_detail is not None and (
        view != "conflicts" or selected_conflict_detail.conflict_id != selected_row_id
    ):
        raise ControlProtocolError("invalid_payload_field")

    return SchedulesViewSnapshot(
        revision=revision,
        view=view,
        chip=chip,
        filter_text=filter_text,
        liveness_state=liveness_state,
        liveness_line=liveness_line,
        sync_status_line=sync_status_line,
        status_line=status_line,
        total_queue_count=total_queue_count,
        active_count=active_count,
        paused_count=paused_count,
        completed_count=completed_count,
        unread_results_count=unread_results_count,
        total_results_count=total_results_count,
        open_conflicts_count=open_conflicts_count,
        selected_row_id=selected_row_id,
        queue_rows=queue_rows,
        result_rows=result_rows,
        conflict_rows=conflict_rows,
        selected_queue_detail=selected_queue_detail,
        selected_result_detail=selected_result_detail,
        selected_conflict_detail=selected_conflict_detail,
        capabilities=capabilities,
    )


# -- Protocol Envelope Models ------------------------------------------------


@dataclass(frozen=True)
class SchedulesSnapshotRequest:
    refresh: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {"refresh": self.refresh} if self.refresh else {}

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "schedules.snapshot.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> SchedulesSnapshotRequest:
        payload = _validate_envelope(message, "schedules.snapshot.request")
        data = _require_exact_keys(payload, frozenset(), frozenset({"refresh"}))
        refresh = _validate_bool(data["refresh"]) if "refresh" in data else False
        return cls(refresh=refresh)


@dataclass(frozen=True)
class SchedulesSnapshotResponse:
    snapshot: SchedulesViewSnapshot

    @property
    def revision(self) -> int:
        return self.snapshot.revision

    @property
    def view(self) -> str:
        return self.snapshot.view

    def to_payload(self) -> dict[str, Any]:
        return _serialize_snapshot_payload(self.snapshot)

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "schedules.snapshot.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> SchedulesSnapshotResponse:
        payload = _validate_envelope(message, "schedules.snapshot.response")
        return cls(snapshot=_validate_snapshot_payload(payload))


@dataclass(frozen=True)
class SchedulesCommandRequest:
    action: str
    view: str | None = None
    chip: str | None = None
    filter_text: str | None = None
    row_id: str | None = None
    direction: str | None = None
    task_id: str | None = None
    title: str | None = None
    schedule_kind: str | None = None
    cron: str | None = None
    run_at: str | None = None
    body: str | None = None
    timezone_name: str | None = None
    result_id: str | None = None
    review_state: str | None = None
    review_note: str | None = None
    incident_id: int | None = None

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action}
        for key in (
            "view",
            "chip",
            "filter_text",
            "row_id",
            "direction",
            "task_id",
            "title",
            "schedule_kind",
            "cron",
            "run_at",
            "body",
            "timezone_name",
            "result_id",
            "review_state",
            "review_note",
            "incident_id",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out

    def to_control_message(
        self, request_id: str, deadline_ms: int | None = None
    ) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "schedules.command.request",
            request_id,
            deadline_ms,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> SchedulesCommandRequest:
        payload = _validate_envelope(message, "schedules.command.request")
        if not isinstance(payload, Mapping):
            raise ControlProtocolError("invalid_payload")
        if "action" not in payload:
            raise ControlProtocolError("missing_payload_field")
        action = _validate_enum(
            payload["action"], SCHEDULES_ACTIONS, err_code="invalid_schedules_action"
        )

        if action in {"refresh", "clear_filters", "sync_now"}:
            _require_exact_keys(payload, frozenset({"action"}))
            return cls(action=action)
        if action == "set_view":
            data = _require_exact_keys(payload, frozenset({"action", "view"}))
            return cls(
                action=action,
                view=_validate_enum(
                    data["view"], SCHEDULES_VIEW_MODES, err_code="invalid_schedules_view"
                ),
            )
        if action == "set_chip":
            data = _require_exact_keys(payload, frozenset({"action", "chip"}))
            return cls(
                action=action,
                chip=_validate_enum(
                    data["chip"], SCHEDULES_CHIPS, err_code="invalid_schedules_chip"
                ),
            )
        if action == "set_filter":
            data = _require_exact_keys(payload, frozenset({"action", "filter_text"}))
            return cls(action=action, filter_text=_validate_query(data["filter_text"]))
        if action in {
            "select_row",
            "toggle_enabled",
            "run_now",
            "delete_reminder",
            "duplicate_row",
        }:
            data = _require_exact_keys(payload, frozenset({"action", "row_id"}))
            return cls(action=action, row_id=_validate_id(data["row_id"]))
        if action == "move_selection":
            data = _require_exact_keys(payload, frozenset({"action", "direction"}))
            return cls(
                action=action,
                direction=_validate_enum(data["direction"], SCHEDULES_DIRECTIONS),
            )
        if action == "apply_nav_context":
            data = _require_exact_keys(
                payload, frozenset({"action"}), frozenset({"task_id", "view"})
            )
            task_id = _validate_id(data["task_id"]) if "task_id" in data else None
            view = (
                _validate_enum(
                    data["view"], SCHEDULES_VIEW_MODES, err_code="invalid_schedules_view"
                )
                if "view" in data
                else None
            )
            if task_id is None and view is None:
                raise ControlProtocolError("missing_payload_field")
            return cls(action=action, task_id=task_id, view=view)
        if action == "create_reminder":
            data = _require_exact_keys(
                payload,
                frozenset({"action", "title"}),
                frozenset({"schedule_kind", "cron", "run_at", "body", "timezone_name"}),
            )
            title = _validate_text(data["title"], max_bytes=MAX_SCHEDULES_TITLE_CHARS * 4)
            if not title.strip() or len(title) > MAX_SCHEDULES_TITLE_CHARS:
                raise ControlProtocolError("invalid_payload_field")
            schedule_kind = (
                _validate_enum(data["schedule_kind"], SCHEDULES_KINDS)
                if "schedule_kind" in data
                else None
            )
            cron = (
                _validate_text(data["cron"], max_bytes=128) if "cron" in data else None
            )
            run_at = (
                _validate_text(data["run_at"], max_bytes=128)
                if "run_at" in data
                else None
            )
            body = (
                _validate_text(
                    data["body"],
                    max_bytes=MAX_SCHEDULES_BODY_BYTES,
                    allow_multiline=True,
                )
                if "body" in data
                else None
            )
            tz_name = (
                _validate_text(data["timezone_name"], max_bytes=128)
                if "timezone_name" in data
                else None
            )
            return cls(
                action=action,
                title=title,
                schedule_kind=schedule_kind,
                cron=cron,
                run_at=run_at,
                body=body,
                timezone_name=tz_name,
            )
        if action == "review_result":
            data = _require_exact_keys(
                payload,
                frozenset({"action", "result_id", "review_state"}),
                frozenset({"review_note"}),
            )
            return cls(
                action=action,
                result_id=_validate_id(data["result_id"]),
                review_state=_validate_enum(
                    data["review_state"], SCHEDULES_REVIEW_STATES
                ),
                review_note=(
                    _validate_text(
                        data["review_note"],
                        max_bytes=MAX_SCHEDULES_TEXT_BYTES,
                        allow_multiline=True,
                    )
                    if "review_note" in data
                    else None
                ),
            )
        if action == "acknowledge_incident":
            data = _require_exact_keys(payload, frozenset({"action", "incident_id"}))
            return cls(
                action=action,
                incident_id=_validate_int(data["incident_id"], min_value=1),
            )
        raise ControlProtocolError("invalid_schedules_action")


@dataclass(frozen=True)
class SchedulesCommandResponse:
    action: str
    accepted: bool
    revision: int
    status: str
    message: str
    severity: str
    snapshot: SchedulesViewSnapshot | None = None
    reason: str | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.action,
            "accepted": bool(self.accepted),
            "revision": max(0, int(self.revision)),
            "status": self.status,
            "message": _sanitize_single_line(self.message),
            "severity": self.severity,
        }
        if self.snapshot is not None:
            payload["snapshot"] = _serialize_snapshot_payload(self.snapshot)
        if self.reason is not None:
            payload["reason"] = _sanitize_single_line(self.reason, max_bytes=128)
        return payload

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "schedules.command.response",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> SchedulesCommandResponse:
        payload = _validate_envelope(message, "schedules.command.response")
        data = _require_exact_keys(
            payload,
            frozenset({"action", "accepted", "revision", "status", "message", "severity"}),
            frozenset({"snapshot", "reason"}),
        )
        return cls(
            action=_validate_enum(
                data["action"], SCHEDULES_ACTIONS, err_code="invalid_schedules_action"
            ),
            accepted=_validate_bool(data["accepted"]),
            revision=_validate_int(data["revision"]),
            status=_validate_enum(data["status"], SCHEDULES_STATUSES),
            message=_validate_text(data["message"]),
            severity=_validate_enum(data["severity"], SCHEDULES_SEVERITIES),
            snapshot=(
                _validate_snapshot_payload(data["snapshot"])
                if "snapshot" in data
                else None
            ),
            reason=(
                _validate_text(data["reason"], max_bytes=128)
                if "reason" in data
                else None
            ),
        )


@dataclass(frozen=True)
class SchedulesChangedEvent:
    revision: int
    view: str
    active_count: int
    unread_results_count: int
    open_conflicts_count: int
    liveness_state: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "revision": max(0, int(self.revision)),
            "view": self.view if self.view in SCHEDULES_VIEW_MODES else "queue",
            "active_count": min(MAX_SCHEDULES_COUNT, max(0, int(self.active_count))),
            "unread_results_count": min(
                MAX_SCHEDULES_COUNT, max(0, int(self.unread_results_count))
            ),
            "open_conflicts_count": min(
                MAX_SCHEDULES_COUNT, max(0, int(self.open_conflicts_count))
            ),
            "liveness_state": (
                self.liveness_state
                if self.liveness_state in SCHEDULES_LIVENESS_STATES
                else "never_started"
            ),
        }

    def to_control_message(self, request_id: str) -> ControlMessage:
        return ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "schedules.changed",
            request_id,
            None,
            self.to_payload(),
        )

    @classmethod
    def from_control_message(cls, message: ControlMessage) -> SchedulesChangedEvent:
        payload = _validate_envelope(message, "schedules.changed")
        data = _require_exact_keys(
            payload,
            frozenset(
                {
                    "revision",
                    "view",
                    "active_count",
                    "unread_results_count",
                    "open_conflicts_count",
                    "liveness_state",
                }
            ),
        )
        return cls(
            revision=_validate_int(data["revision"]),
            view=_validate_enum(
                data["view"], SCHEDULES_VIEW_MODES, err_code="invalid_schedules_view"
            ),
            active_count=_validate_int(
                data["active_count"], max_value=MAX_SCHEDULES_COUNT
            ),
            unread_results_count=_validate_int(
                data["unread_results_count"], max_value=MAX_SCHEDULES_COUNT
            ),
            open_conflicts_count=_validate_int(
                data["open_conflicts_count"], max_value=MAX_SCHEDULES_COUNT
            ),
            liveness_state=_validate_enum(
                data["liveness_state"], SCHEDULES_LIVENESS_STATES
            ),
        )


# -- Host Protocol Handler ---------------------------------------------------


class SchedulesProtocolHostHandler:
    """Async control-channel dispatcher for ``schedules.*`` messages."""

    def __init__(self, service: SchedulesViewService) -> None:
        self._service = service

    @property
    def service(self) -> SchedulesViewService:
        return self._service

    @staticmethod
    def changed_event_from_snapshot(
        snapshot: SchedulesViewSnapshot,
    ) -> dict[str, Any]:
        return SchedulesChangedEvent(
            revision=snapshot.revision,
            view=snapshot.view,
            active_count=snapshot.active_count,
            unread_results_count=snapshot.unread_results_count,
            open_conflicts_count=snapshot.open_conflicts_count,
            liveness_state=snapshot.liveness_state,
        ).to_payload()

    async def handle_message(self, request: ControlMessage) -> ControlMessage:
        if request.message_type == "schedules.snapshot.request":
            req = SchedulesSnapshotRequest.from_control_message(request)
            snap = await self._service.snapshot(refresh=req.refresh)
            return SchedulesSnapshotResponse(snapshot=snap).to_control_message(
                request.request_id
            )
        if request.message_type == "schedules.command.request":
            cmd = SchedulesCommandRequest.from_control_message(request)
            result = await self._dispatch_command(cmd)
            return SchedulesCommandResponse(
                action=result.action,
                accepted=result.accepted,
                revision=result.revision,
                status=result.status,
                message=result.message,
                severity=result.severity,
                snapshot=result.snapshot,
                reason=result.reason,
            ).to_control_message(request.request_id)
        raise ControlProtocolError("authority_unavailable")

    async def _dispatch_command(
        self, cmd: SchedulesCommandRequest
    ) -> SchedulesCommandResult:
        action = cmd.action
        if action == "refresh":
            return await self._service.refresh()
        if action == "set_view":
            assert cmd.view is not None
            return await self._service.set_view(cmd.view)
        if action == "set_chip":
            assert cmd.chip is not None
            return await self._service.set_chip(cmd.chip)
        if action == "set_filter":
            assert cmd.filter_text is not None
            return await self._service.set_filter(cmd.filter_text)
        if action == "clear_filters":
            return await self._service.clear_filters()
        if action == "select_row":
            assert cmd.row_id is not None
            return await self._service.select_row(cmd.row_id)
        if action == "move_selection":
            assert cmd.direction is not None
            return await self._service.move_selection(cmd.direction)
        if action == "apply_nav_context":
            return await self._service.apply_nav_context(
                task_id=cmd.task_id, view=cmd.view
            )
        if action == "toggle_enabled":
            assert cmd.row_id is not None
            return await self._service.toggle_enabled(cmd.row_id)
        if action == "run_now":
            assert cmd.row_id is not None
            return await self._service.run_now(cmd.row_id)
        if action == "create_reminder":
            assert cmd.title is not None
            return await self._service.create_reminder(
                title=cmd.title,
                schedule_kind=cmd.schedule_kind or "recurring",
                cron=cmd.cron,
                run_at=cmd.run_at,
                body=cmd.body,
                timezone_name=cmd.timezone_name,
            )
        if action == "delete_reminder":
            assert cmd.row_id is not None
            return await self._service.delete_reminder(cmd.row_id)
        if action == "duplicate_row":
            assert cmd.row_id is not None
            return await self._service.duplicate_row(cmd.row_id)
        if action == "review_result":
            assert cmd.result_id is not None and cmd.review_state is not None
            return await self._service.review_result(
                cmd.result_id, cmd.review_state, review_note=cmd.review_note
            )
        if action == "acknowledge_incident":
            assert cmd.incident_id is not None
            return await self._service.acknowledge_incident(cmd.incident_id)
        if action == "sync_now":
            return await self._service.sync_now()
        raise ControlProtocolError("invalid_schedules_action")
