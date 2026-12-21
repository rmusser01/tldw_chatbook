"""Bounded Pydantic-validated tool execution service for Console calendar_* tools."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    parse_temporal_value,
    resolve_timed_temporal,
    validate_query_window,
    validate_timezone_name,
)
from tldw_chatbook.Utils.timestamps import to_utc_iso, utc_now
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLocalTagsUpdateRequest,
    CalendarRecurrenceRequest,
    CalendarReminderCreateRequest,
)
from tldw_chatbook.tldw_api.exceptions import AuthenticationError

_CALENDAR_TOOLS_ENV_VAR = "TLDW_TOOLS_CALENDAR_TOOLS_ENABLED"
_MAX_ERROR_MESSAGE_CHARS = 2000
_SERVER_GET_ITEM_NOTE = (
    "tldw_server does not expose GET /items/{item_id}; "
    "read item scalar fields from calendar_get_agenda or calendar_get_week."
)

CALENDAR_TOOL_NAMES: tuple[str, ...] = (
    "calendar_list_calendars",
    "calendar_get_agenda",
    "calendar_get_week",
    "calendar_get_item",
    "calendar_create_item",
    "calendar_update_item",
    "calendar_annotate_item",
    "calendar_update_tags",
    "calendar_create_reminder",
)

CALENDAR_READ_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "calendar_list_calendars",
        "calendar_get_agenda",
        "calendar_get_week",
        "calendar_get_item",
    }
)

CALENDAR_WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "calendar_create_item",
        "calendar_update_item",
        "calendar_annotate_item",
        "calendar_update_tags",
        "calendar_create_reminder",
    }
)

MAX_CALENDAR_TOOL_RESULT_BYTES: int = 64 * 1024
MAX_AGENT_AGENDA_WINDOW_DAYS: int = 90


def get_calendar_tools_enabled(*, default: bool = True) -> bool:
    """Return whether Console ``calendar_*`` tools are enabled.

    Precedence:
        1. ``TLDW_TOOLS_CALENDAR_TOOLS_ENABLED`` environment variable (when non-blank).
        2. ``[tools] calendar_tools_enabled`` CLI config setting.
        3. ``default``.
    """
    from tldw_chatbook.config import coerce_bool_setting, get_cli_setting

    raw_cfg = get_cli_setting("tools", "calendar_tools_enabled", default)
    cfg_value = coerce_bool_setting(raw_cfg, default)
    raw_env = os.getenv(_CALENDAR_TOOLS_ENV_VAR)
    if raw_env is not None and raw_env.strip() != "":
        return coerce_bool_setting(raw_env, cfg_value)
    return cfg_value


@dataclass(frozen=True, slots=True)
class CalendarToolExecutionResult:
    """Structured JSON outcome returned by :class:`CalendarToolService`."""

    ok: bool
    payload_json: str | None = None
    error_json: str | None = None


def _validate_item_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            "item_id must be a positive integer calendar_item_id "
            "(do not pass booleans or composite occurrence ID strings)."
        )
    return value


def _validate_optional_timezone(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("Unsupported calendar timezone.")
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("Unsupported calendar timezone.") from exc
    return value


def _validate_optional_temporal(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        parse_temporal_value(value)
    except CalendarValidationError as exc:
        raise ValueError("Invalid ISO date or timestamp.") from exc
    return value


def _validate_optional_date(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("start_date must be a YYYY-MM-DD date string.")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("start_date must be a YYYY-MM-DD date string.") from exc
    return value


def _validate_optional_rrule(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        LocalRecurrenceRule.from_rrule(value, strict=True)
    except (CalendarValidationError, ValueError) as exc:
        raise ValueError("Invalid recurrence rule (rrule).") from exc
    return value


def _validate_optional_cron(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Invalid cron expression.")
    expr = value.strip()
    if len(expr.split()) != 5:
        raise ValueError("Invalid cron expression.")
    from croniter import croniter

    try:
        valid = bool(croniter.is_valid(expr))
    except Exception:  # noqa: BLE001 - never echo raw cron input
        valid = False
    if not valid:
        raise ValueError("Invalid cron expression.")
    return value


_PositiveItemId = Annotated[
    StrictInt,
    Field(..., ge=1, description="Positive integer calendar_item_id."),
    BeforeValidator(_validate_item_id),
]
_OptionalCalendarId = Annotated[
    StrictInt | None,
    Field(default=None, ge=1, description="Optional positive integer calendar ID."),
]


class _CalendarToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalendarListCalendarsArgs(_CalendarToolArgs):
    include_archived: bool = False
    limit: StrictInt = Field(default=50, ge=1, le=200)


class CalendarGetAgendaArgs(_CalendarToolArgs):
    start_at: str | None = None
    end_at: str | None = None
    calendar_id: _OptionalCalendarId = None
    timezone: str | None = None
    limit: StrictInt = Field(default=100, ge=1, le=200)

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str | None) -> str | None:
        return _validate_optional_timezone(value)

    @field_validator("start_at", "end_at")
    @classmethod
    def _check_temporal(cls, value: str | None) -> str | None:
        return _validate_optional_temporal(value)


class CalendarGetWeekArgs(_CalendarToolArgs):
    start_date: str | None = None
    calendar_id: _OptionalCalendarId = None
    timezone: str | None = None
    limit: StrictInt = Field(default=200, ge=1, le=200)

    @field_validator("start_date")
    @classmethod
    def _check_start_date(cls, value: str | None) -> str | None:
        return _validate_optional_date(value)

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str | None) -> str | None:
        return _validate_optional_timezone(value)


class CalendarGetItemArgs(_CalendarToolArgs):
    item_id: _PositiveItemId


class CalendarCreateItemArgs(_CalendarToolArgs):
    title: str = Field(..., min_length=1, max_length=500)
    kind: Literal["event", "todo"] = "event"
    calendar_id: _OptionalCalendarId = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    all_day: bool = False
    timezone: str | None = None
    description: str | None = None
    location: str | None = None
    status: str | None = Field(default=None, min_length=1, max_length=64)
    local_tags: list[str] | None = None
    rrule: str | None = None

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str | None) -> str | None:
        return _validate_optional_timezone(value)

    @field_validator("start_at", "end_at", "due_at")
    @classmethod
    def _check_temporal(cls, value: str | None) -> str | None:
        return _validate_optional_temporal(value)

    @field_validator("rrule")
    @classmethod
    def _check_rrule(cls, value: str | None) -> str | None:
        return _validate_optional_rrule(value)

    @model_validator(mode="after")
    def _validate_item_time(self) -> CalendarCreateItemArgs:
        if self.kind == "event" and not self.start_at:
            raise ValueError("Calendar events require start_at")
        if self.kind == "todo" and not (self.start_at or self.due_at):
            raise ValueError("Calendar todos require due_at or start_at")
        return self


class CalendarUpdateItemArgs(_CalendarToolArgs):
    item_id: _PositiveItemId
    title: str | None = Field(default=None, min_length=1, max_length=500)
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool | None = None
    status: str | None = Field(default=None, min_length=1, max_length=64)
    local_tags: list[str] | None = None

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str | None) -> str | None:
        return _validate_optional_timezone(value)

    @field_validator("start_at", "end_at", "due_at")
    @classmethod
    def _check_temporal(cls, value: str | None) -> str | None:
        return _validate_optional_temporal(value)

    @model_validator(mode="after")
    def _require_patch_field(self) -> CalendarUpdateItemArgs:
        if not (self.model_fields_set - {"item_id"}):
            raise ValueError(
                "At least one field must be provided to update a calendar item."
            )
        return self


class CalendarAnnotateItemArgs(_CalendarToolArgs):
    item_id: _PositiveItemId
    body: str = Field(..., min_length=1, max_length=8000)
    tags: list[str] | None = None


class CalendarUpdateTagsArgs(_CalendarToolArgs):
    item_id: _PositiveItemId
    tags: list[str] = Field(default_factory=list)


class CalendarCreateReminderArgs(_CalendarToolArgs):
    item_id: _PositiveItemId
    title: str = Field(..., min_length=1, max_length=200)
    schedule_kind: Literal["one_time", "recurring"] = "one_time"
    run_at: str | None = None
    cron: str | None = None
    timezone: str | None = None
    body: str | None = None
    enabled: bool = True

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str | None) -> str | None:
        return _validate_optional_timezone(value)

    @field_validator("run_at")
    @classmethod
    def _check_run_at(cls, value: str | None) -> str | None:
        return _validate_optional_temporal(value)

    @field_validator("cron")
    @classmethod
    def _check_cron(cls, value: str | None) -> str | None:
        return _validate_optional_cron(value)

    @model_validator(mode="after")
    def _validate_schedule_fields(self) -> CalendarCreateReminderArgs:
        if self.schedule_kind == "one_time":
            if not self.run_at:
                raise ValueError("run_at is required for one_time schedules")
            if self.cron is not None:
                raise ValueError("cron is not allowed for one_time schedules")
            _, is_date_only = parse_temporal_value(self.run_at)
            if is_date_only:
                raise ValueError("run_at must include a time component for one_time schedules")
            return self
        if self.run_at is not None:
            raise ValueError("run_at is not allowed for recurring schedules")
        if not self.cron:
            raise ValueError("cron is required for recurring schedules")
        if not self.timezone:
            raise ValueError("timezone is required for recurring schedules")
        return self


_TOOL_MODELS: dict[str, type[_CalendarToolArgs]] = {
    "calendar_list_calendars": CalendarListCalendarsArgs,
    "calendar_get_agenda": CalendarGetAgendaArgs,
    "calendar_get_week": CalendarGetWeekArgs,
    "calendar_get_item": CalendarGetItemArgs,
    "calendar_create_item": CalendarCreateItemArgs,
    "calendar_update_item": CalendarUpdateItemArgs,
    "calendar_annotate_item": CalendarAnnotateItemArgs,
    "calendar_update_tags": CalendarUpdateTagsArgs,
    "calendar_create_reminder": CalendarCreateReminderArgs,
}

CALENDAR_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    name: model.model_json_schema() for name, model in _TOOL_MODELS.items()
}

CALENDAR_TOOL_DESCRIPTIONS: dict[str, str] = {
    "calendar_list_calendars": (
        "List available calendars (optionally including archived calendars)."
    ),
    "calendar_get_agenda": (
        "List expanded calendar items and scheduled projections in a date/time "
        "window (default: start of today through +7 days; max 90 days)."
    ),
    "calendar_get_week": (
        "List expanded calendar items and scheduled projections for a 7-day week "
        "(default: Monday of the current week)."
    ),
    "calendar_get_item": (
        "Fetch annotations and links for one calendar item by integer calendar_item_id; "
        "also returns full item fields in local mode."
    ),
    "calendar_create_item": (
        "Create a calendar event or todo. Automatically ensures a default calendar "
        "when calendar_id is omitted."
    ),
    "calendar_update_item": (
        "Apply a sparse update to an editable calendar item by integer "
        "calendar_item_id (provider-owned items are read-only)."
    ),
    "calendar_annotate_item": (
        "Add an authored annotation to a calendar item (works on local and "
        "provider-owned items)."
    ),
    "calendar_update_tags": (
        "Replace actor-local tags on a calendar item (works on local and "
        "provider-owned items)."
    ),
    "calendar_create_reminder": (
        "Create a linked one-time or recurring reminder task for a calendar item."
    ),
}


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors(include_input=False, include_url=False):
        loc = ".".join(str(segment) for segment in err.get("loc", ()))
        msg = str(err.get("msg", "Invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts) if parts else "Invalid calendar tool arguments."
    return summary[:_MAX_ERROR_MESSAGE_CHARS]


def _error_result(code: str, message: str) -> CalendarToolExecutionResult:
    bounded_message = str(message)[:_MAX_ERROR_MESSAGE_CHARS]
    return CalendarToolExecutionResult(
        ok=False,
        error_json=json.dumps(
            {"code": code, "message": bounded_message}, ensure_ascii=False
        ),
    )


def _serialize_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _extract_items(response: Any) -> list[Any]:
    if isinstance(response, Mapping):
        raw = response.get("items", [])
    else:
        raw = getattr(response, "items", [])
    return list(raw) if raw is not None else []


def _extract_total(response: Any, items: list[Any]) -> int:
    raw = (
        response.get("total")
        if isinstance(response, Mapping)
        else getattr(response, "total", None)
    )
    if isinstance(raw, int) and not isinstance(raw, bool):
        return max(raw, len(items))
    return len(items)


def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _json_size(encoded: str) -> int:
    return len(encoded.encode("utf-8"))


def _encode_bounded_json(
    payload: dict[str, Any],
    *,
    list_keys: tuple[str, ...] = (),
) -> str:
    """Serialize ``payload`` to valid UTF-8 JSON capped at 64 KiB."""
    encoded = _json_dumps(payload)
    if _json_size(encoded) <= MAX_CALENDAR_TOOL_RESULT_BYTES:
        return encoded

    bounded = dict(payload)
    bounded["truncated"] = True

    trim_keys = (*reversed(list_keys), "warnings")
    for key in trim_keys:
        raw_list = bounded.get(key)
        if not isinstance(raw_list, list) or not raw_list:
            continue
        empty_candidate = dict(bounded)
        empty_candidate[key] = []
        empty_encoded = _json_dumps(empty_candidate)
        if _json_size(empty_encoded) > MAX_CALENDAR_TOOL_RESULT_BYTES:
            bounded[key] = []
            continue

        lo, hi = 1, len(raw_list) - 1
        best_encoded = empty_encoded
        best_len = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = dict(bounded)
            candidate[key] = raw_list[:mid]
            candidate_encoded = _json_dumps(candidate)
            if _json_size(candidate_encoded) <= MAX_CALENDAR_TOOL_RESULT_BYTES:
                best_len = mid
                best_encoded = candidate_encoded
                lo = mid + 1
            else:
                hi = mid - 1
        bounded[key] = raw_list[:best_len]
        return best_encoded

    final_encoded = _json_dumps(bounded)
    if _json_size(final_encoded) <= MAX_CALENDAR_TOOL_RESULT_BYTES:
        return final_encoded

    fallback: dict[str, Any] = {
        "source": payload.get("source"),
        "truncated": True,
        "note": "Result exceeded 64 KiB limit and was omitted.",
    }

    def _is_int_id(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    item_id = payload.get("item_id")
    if not _is_int_id(item_id):
        item = payload.get("item")
        if isinstance(item, Mapping):
            item_id = item.get("id")
    if _is_int_id(item_id):
        fallback["item_id"] = item_id
    annotation = payload.get("annotation")
    if isinstance(annotation, Mapping) and _is_int_id(annotation.get("id")):
        fallback["annotation_id"] = annotation["id"]
    reminder = payload.get("reminder")
    if isinstance(reminder, Mapping) and _is_int_id(reminder.get("calendar_item_id")):
        fallback["calendar_item_id"] = reminder["calendar_item_id"]
    return _json_dumps(fallback)


def _format_window_bound(dt: datetime, *, prefer_utc_canonical: bool) -> str:
    if prefer_utc_canonical and dt.utcoffset() == timedelta(0):
        return to_utc_iso(dt)
    return dt.isoformat()


class CalendarToolService:
    """Validate and execute the 9 bounded ``calendar_*`` tools via ``CalendarScopeService``."""

    async def execute(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        scope_service: Any,
        mode: str = "local",
    ) -> CalendarToolExecutionResult:
        """Execute one named Calendar tool and return a bounded JSON envelope.

        Args:
            tool_name: Canonical name in :data:`CALENDAR_TOOL_NAMES`.
            args: Raw argument mapping for the tool.
            scope_service: ``CalendarScopeService`` instance (or compatible stub).
            mode: Backend mode (``"local"``, ``"server"``, or ``CalendarBackend``).

        Returns:
            :class:`CalendarToolExecutionResult` containing either bounded
            ``payload_json`` or structured ``error_json``.
        """
        model_cls = _TOOL_MODELS.get(tool_name)
        if model_cls is None:
            return _error_result(
                "validation_error",
                f"Unknown calendar tool: {str(tool_name)[:80]}",
            )

        raw_mode = getattr(mode, "value", mode)
        if raw_mode not in ("local", "server"):
            return _error_result(
                "validation_error",
                "Calendar mode must be 'local' or 'server'.",
            )
        normalized_mode = str(raw_mode)

        if not isinstance(args, Mapping):
            return _error_result(
                "validation_error",
                "Calendar tool arguments must be a JSON object.",
            )

        try:
            parsed = model_cls.model_validate(dict(args))
        except ValidationError as exc:
            return _error_result("validation_error", _format_validation_error(exc))

        if scope_service is None:
            return _error_result(
                "backend_unavailable",
                "Calendar backend service is unavailable.",
            )

        try:
            payload, list_keys = await self._dispatch(
                tool_name,
                parsed,
                scope_service=scope_service,
                mode=normalized_mode,
            )
        except ValidationError as exc:
            return _error_result("validation_error", _format_validation_error(exc))
        except CalendarReadOnlyError as exc:
            return _error_result("item_read_only", str(exc))
        except CalendarRouteDisabledError as exc:
            return _error_result("route_disabled", str(exc))
        except AuthenticationError as exc:
            return _error_result("auth_required", str(exc))
        except CalendarPermissionDenied as exc:
            return _error_result("permission_denied", str(exc))
        except PolicyDeniedError as exc:
            return _error_result("policy_denied", str(exc))
        except (CalendarNotFound, CalendarItemNotFound) as exc:
            return _error_result("not_found", str(exc))
        except CalendarValidationError as exc:
            return _error_result("validation_error", str(exc))
        except ValueError as exc:
            msg = str(exc)
            code = "backend_unavailable" if "unavailable" in msg.lower() else "calendar_error"
            return _error_result(code, msg)
        except CalendarError as exc:
            return _error_result("calendar_error", str(exc))
        except Exception:  # noqa: BLE001 - never leak raw credentials or tracebacks
            return _error_result(
                "calendar_error",
                "Calendar operation failed unexpectedly.",
            )

        return CalendarToolExecutionResult(
            ok=True,
            payload_json=_encode_bounded_json(payload, list_keys=list_keys),
        )

    async def _dispatch(
        self,
        tool_name: str,
        parsed: _CalendarToolArgs,
        *,
        scope_service: Any,
        mode: str,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        if tool_name == "calendar_list_calendars":
            assert isinstance(parsed, CalendarListCalendarsArgs)
            resp = await scope_service.list_calendars(
                include_archived=parsed.include_archived,
                mode=mode,
            )
            all_cals = _extract_items(resp)
            total = _extract_total(resp, all_cals)
            limited = [_serialize_value(c) for c in all_cals[: parsed.limit]]
            truncated = len(limited) < total or len(limited) < len(all_cals)
            return (
                {
                    "source": mode,
                    "total": total,
                    "truncated": truncated,
                    "calendars": limited,
                },
                ("calendars",),
            )

        if tool_name == "calendar_get_agenda":
            assert isinstance(parsed, CalendarGetAgendaArgs)
            tz = (
                validate_timezone_name(parsed.timezone)
                if parsed.timezone is not None
                else timezone.utc
            )
            if parsed.start_at is None:
                today = utc_now().astimezone(tz).date()
                start_dt = datetime.combine(today, time.min, tzinfo=tz)
            else:
                start_dt = resolve_timed_temporal(parsed.start_at, tz)
            end_dt = (
                resolve_timed_temporal(parsed.end_at, tz)
                if parsed.end_at is not None
                else start_dt + timedelta(days=7)
            )
            start_dt, end_dt = validate_query_window(
                start_dt, end_dt, max_days=MAX_AGENT_AGENDA_WINDOW_DAYS
            )
            prefer_utc = parsed.timezone is None
            start_arg = _format_window_bound(start_dt, prefer_utc_canonical=prefer_utc)
            end_arg = _format_window_bound(end_dt, prefer_utc_canonical=prefer_utc)
            calendar_ids = (
                [parsed.calendar_id] if parsed.calendar_id is not None else None
            )
            resp = await scope_service.get_agenda(
                start_at=start_arg,
                end_at=end_arg,
                calendar_ids=calendar_ids,
                mode=mode,
            )
            return (
                self._build_view_payload(resp, mode=mode, limit=parsed.limit),
                ("items",),
            )

        if tool_name == "calendar_get_week":
            assert isinstance(parsed, CalendarGetWeekArgs)
            tz_name = parsed.timezone or "UTC"
            tz = validate_timezone_name(tz_name)
            if parsed.start_date is None:
                today = utc_now().astimezone(tz).date()
                week_start = (today - timedelta(days=today.weekday())).isoformat()
            else:
                week_start = parsed.start_date
            calendar_ids = (
                [parsed.calendar_id] if parsed.calendar_id is not None else None
            )
            resp = await scope_service.get_week(
                week_start=week_start,
                timezone=tz_name,
                calendar_ids=calendar_ids,
                mode=mode,
            )
            return (
                self._build_view_payload(resp, mode=mode, limit=parsed.limit),
                ("items",),
            )

        if tool_name == "calendar_get_item":
            assert isinstance(parsed, CalendarGetItemArgs)
            if mode == "server":
                annotations_resp = await scope_service.list_annotations(
                    parsed.item_id, mode="server"
                )
                links_resp = await scope_service.list_links(
                    parsed.item_id, mode="server"
                )
                return (
                    {
                        "source": "server",
                        "item_id": parsed.item_id,
                        "item": None,
                        "annotations": [
                            _serialize_value(a) for a in _extract_items(annotations_resp)
                        ],
                        "links": [
                            _serialize_value(lnk) for lnk in _extract_items(links_resp)
                        ],
                        "note": _SERVER_GET_ITEM_NOTE,
                    },
                    ("annotations", "links"),
                )

            item = await scope_service.get_item(parsed.item_id, mode="local")
            annotations_resp = await scope_service.list_annotations(
                parsed.item_id, mode="local"
            )
            links_resp = await scope_service.list_links(parsed.item_id, mode="local")
            return (
                {
                    "source": "local",
                    "item": _serialize_value(item),
                    "annotations": [
                        _serialize_value(a) for a in _extract_items(annotations_resp)
                    ],
                    "links": [
                        _serialize_value(lnk) for lnk in _extract_items(links_resp)
                    ],
                },
                ("annotations", "links"),
            )

        if tool_name == "calendar_create_item":
            assert isinstance(parsed, CalendarCreateItemArgs)
            calendar_id = parsed.calendar_id
            if calendar_id is None:
                default_cal = await scope_service.ensure_default_calendar(
                    timezone=parsed.timezone,
                    mode=mode,
                )
                raw_cal_id = _extract_field(default_cal, "id")
                if isinstance(raw_cal_id, bool) or not isinstance(raw_cal_id, int):
                    raise CalendarError("Default calendar did not return an integer ID.")
                calendar_id = raw_cal_id

            req_data: dict[str, Any] = {
                "calendar_id": calendar_id,
                "kind": parsed.kind,
                "title": parsed.title,
                "description": parsed.description,
                "location": parsed.location,
                "start_at": parsed.start_at,
                "end_at": parsed.end_at,
                "due_at": parsed.due_at,
                "timezone": parsed.timezone,
                "all_day": parsed.all_day,
                "local_tags": parsed.local_tags,
            }
            if parsed.status is not None:
                req_data["status"] = parsed.status
            if parsed.rrule is not None:
                req_data["recurrence"] = CalendarRecurrenceRequest(
                    rrule=parsed.rrule,
                    timezone=parsed.timezone,
                )
            req = CalendarItemCreateRequest.model_validate(req_data)
            created = await scope_service.create_item(req, mode=mode)
            return ({"source": mode, "item": _serialize_value(created)}, ())

        if tool_name == "calendar_update_item":
            assert isinstance(parsed, CalendarUpdateItemArgs)
            patch = {
                field_name: getattr(parsed, field_name)
                for field_name in (parsed.model_fields_set - {"item_id"})
            }
            req = CalendarItemUpdateRequest.model_validate(patch)
            updated = await scope_service.update_item(parsed.item_id, req, mode=mode)
            return ({"source": mode, "item": _serialize_value(updated)}, ())

        if tool_name == "calendar_annotate_item":
            assert isinstance(parsed, CalendarAnnotateItemArgs)
            req = CalendarAnnotationCreateRequest(body=parsed.body, tags=parsed.tags)
            created = await scope_service.create_annotation(
                parsed.item_id, req, mode=mode
            )
            return ({"source": mode, "annotation": _serialize_value(created)}, ())

        if tool_name == "calendar_update_tags":
            assert isinstance(parsed, CalendarUpdateTagsArgs)
            req = CalendarLocalTagsUpdateRequest(tags=parsed.tags)
            updated = await scope_service.update_local_tags(
                parsed.item_id, req, mode=mode
            )
            return ({"source": mode, "item": _serialize_value(updated)}, ())

        if tool_name == "calendar_create_reminder":
            assert isinstance(parsed, CalendarCreateReminderArgs)
            req = CalendarReminderCreateRequest(
                calendar_item_id=parsed.item_id,
                title=parsed.title,
                schedule_kind=parsed.schedule_kind,
                run_at=parsed.run_at,
                cron=parsed.cron,
                timezone=parsed.timezone,
                body=parsed.body,
                enabled=parsed.enabled,
            )
            created = await scope_service.create_reminder(req, mode=mode)
            return ({"source": mode, "reminder": _serialize_value(created)}, ())

        raise CalendarValidationError(f"Unsupported calendar tool: {tool_name}")

    @staticmethod
    def _build_view_payload(
        resp: Any, *, mode: str, limit: int
    ) -> dict[str, Any]:
        all_items = _extract_items(resp)
        total = _extract_total(resp, all_items)
        limited = [_serialize_value(item) for item in all_items[:limit]]
        truncated = len(limited) < total or len(limited) < len(all_items)
        warnings = _extract_field(resp, "warnings", []) or []
        return {
            "source": mode,
            "start_at": _extract_field(resp, "start_at"),
            "end_at": _extract_field(resp, "end_at"),
            "total": total,
            "truncated": truncated,
            "partial": bool(_extract_field(resp, "partial", False)),
            "warnings": [str(w) for w in warnings],
            "items": limited,
        }
