"""Local/offline Calendar service with Scheduled Tasks projections and reminder handoff."""

from __future__ import annotations

import asyncio
import inspect
import os
import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    CALENDAR_SOURCE_OWNER_TLDW,
    LOCAL_OWNER_USER_ID,
    LOCAL_TENANT_ID,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarReadOnlyError,
    CalendarValidationError,
)
from tldw_chatbook.Calendar_Interop.local_calendar_db import (
    CalendarAnnotationRow,
    CalendarItemRow,
    CalendarLinkRow,
    CalendarRecurrenceRow,
    CalendarRow,
    LocalCalendarDB,
)
from tldw_chatbook.Calendar_Interop.recurrence import (
    LocalRecurrenceRule,
    parse_temporal_value,
    partition_temporal_list,
    resolve_timed_temporal,
    split_rrule_at,
    timed_overlaps_window,
    validate_query_window,
    validate_timezone_name,
)
from tldw_chatbook.Calendar_Interop.view_service import (
    CalendarViewFilters,
    CalendarViewService,
    _merge_tags,
    _resolve_recurrence_tz_name,
    _sort_key_for_view_item,
)
from tldw_chatbook.Utils.private_paths import lexical_path
from tldw_chatbook.Utils.timestamps import to_utc_iso, utc_now_iso
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarAnnotationListResponse,
    CalendarAnnotationResponse,
    CalendarCreateRequest,
    CalendarItemCopyRequest,
    CalendarItemCreateRequest,
    CalendarItemDeleteResponse,
    CalendarItemResponse,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLinkDeleteResponse,
    CalendarLinkListResponse,
    CalendarLinkResponse,
    CalendarListResponse,
    CalendarLocalTagsUpdateRequest,
    CalendarRecurrenceRequest,
    CalendarRecurrenceResponse,
    CalendarReminderCreateRequest,
    CalendarReminderProjectionResponse,
    CalendarReminderResponse,
    CalendarResponse,
    CalendarScheduledTaskResponse,
    CalendarViewItemResponse,
    CalendarViewLinkResponse,
    CalendarViewResponse,
)

_TModel = TypeVar("_TModel", bound=BaseModel)
_UNSET = object()

_INACTIVE_STATUSES = frozenset(
    {
        "disabled",
        "archived",
        "paused",
        "inactive",
        "deleted",
        "cancelled",
        "canceled",
    }
)
_ACTIVE_AUTOMATION_LIFECYCLES = frozenset({"active", "configured"})
_DORMANT_TRANSFER_STATES = frozenset({"to_server_sent", "from_server_pending"})
_SCALAR_ITEM_UPDATE_FIELDS = (
    "kind",
    "title",
    "description",
    "location",
    "start_at",
    "end_at",
    "due_at",
    "timezone",
    "all_day",
    "status",
    "local_tags",
    "metadata",
)
_INDEX_TO_WEEKDAY: dict[int, str] = {
    0: "MO",
    1: "TU",
    2: "WE",
    3: "TH",
    4: "FR",
    5: "SA",
    6: "SU",
}
_TRANSIENT_VIEW_METADATA_KEYS: tuple[str, ...] = ("item_start_at", "item_due_at")


def _coerce_model(payload: Any, model_cls: type[_TModel]) -> _TModel:
    if isinstance(payload, model_cls):
        return payload
    if isinstance(payload, Mapping):
        try:
            return model_cls.model_validate(dict(payload))
        except ValidationError as exc:
            raise CalendarValidationError(str(exc)) from exc
    raise CalendarValidationError(
        f"Expected {model_cls.__name__} or mapping, got {type(payload).__name__}"
    )


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _to_iso_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _normalize_status_str(value: Any) -> str:
    if value is None:
        return ""
    raw = getattr(value, "value", value)
    return str(raw).strip().lower()


def _normalize_aware_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time(), tzinfo=timezone.utc)
    if isinstance(value, str):
        return resolve_timed_temporal(value, timezone.utc)
    raise CalendarValidationError(f"Invalid temporal value: {value!r}")


def _format_dt_in_tz(dt: datetime, tz_name: str | None) -> str:
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    if tz_name:
        try:
            tz = validate_timezone_name(tz_name)
            return aware.astimezone(tz).isoformat()
        except CalendarValidationError:
            pass
    return aware.astimezone(timezone.utc).isoformat()


def _format_schedule_summary(
    *,
    schedule_kind: str | None = None,
    cron: str | None = None,
    run_at: Any = None,
    schedule: Mapping[str, Any] | None = None,
) -> str | None:
    if schedule is not None:
        kind = str(schedule.get("kind") or "").strip().lower()
        if kind == "one_time":
            return "Once"
        if kind == "interval":
            secs = schedule.get("every_seconds") or schedule.get("seconds")
            return f"Every {secs}s" if secs is not None else "Interval"
        if kind == "daily":
            tod = schedule.get("time_of_day") or schedule.get("at")
            return f"Daily at {tod}" if tod else "Daily"
        if kind == "weekly":
            tod = schedule.get("time_of_day") or schedule.get("at")
            return f"Weekly at {tod}" if tod else "Weekly"
        if kind == "cron":
            expr = schedule.get("cron")
            return f"Cron: {expr}" if expr else "Cron"
        return kind or None

    if schedule_kind == "one_time":
        return "Once"
    if schedule_kind == "recurring":
        return f"Cron: {cron}" if cron else "Recurring"
    if run_at is not None:
        return "Once"
    return None


def _calendar_row_to_response(row: CalendarRow) -> CalendarResponse:
    return CalendarResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        owner_user_id=row.owner_user_id,
        org_id=row.org_id,
        name=row.name,
        description=row.description,
        color=row.color,
        timezone=row.timezone,
        visibility=row.visibility,
        default_reminder_policy=row.default_reminder_policy,
        rbac_policy_ref=row.rbac_policy_ref,
        archived_at=row.archived_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _recurrence_row_to_response(row: CalendarRecurrenceRow) -> CalendarRecurrenceResponse:
    return CalendarRecurrenceResponse(
        id=row.id,
        calendar_item_id=row.calendar_item_id,
        rrule=row.rrule,
        rdate=list(row.rdate) if row.rdate is not None else None,
        exdate=list(row.exdate) if row.exdate is not None else None,
        timezone=row.timezone,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _annotation_row_to_response(row: CalendarAnnotationRow) -> CalendarAnnotationResponse:
    return CalendarAnnotationResponse(
        id=row.id,
        calendar_item_id=row.calendar_item_id,
        author_user_id=row.author_user_id,
        body=row.body,
        tags=list(row.tags),
        deleted_at=row.deleted_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _link_row_to_response(row: CalendarLinkRow) -> CalendarLinkResponse:
    return CalendarLinkResponse(
        id=row.id,
        calendar_item_id=row.calendar_item_id,
        target_type=row.target_type,
        target_id=row.target_id,
        label=row.label,
        url=row.url,
        metadata=dict(row.metadata),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _to_civil_date(raw: str, fallback_tz: tzinfo) -> date:
    parsed, is_date_only = parse_temporal_value(raw)
    if is_date_only:
        assert isinstance(parsed, date)
        return parsed
    assert isinstance(parsed, datetime)
    aware = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=fallback_tz)
    return aware.astimezone(fallback_tz).date()


def _validate_temporal_fields(
    *,
    start_at: str | None,
    end_at: str | None,
    due_at: str | None,
    all_day: bool,
    tz_name: str | None,
) -> None:
    fallback_tz = (
        validate_timezone_name(tz_name) if tz_name is not None else timezone.utc
    )

    for raw in (start_at, end_at, due_at):
        if raw is not None:
            parse_temporal_value(raw)

    if start_at is not None and end_at is not None:
        if all_day:
            s_date = _to_civil_date(start_at, fallback_tz)
            e_date = _to_civil_date(end_at, fallback_tz)
            if e_date < s_date:
                raise CalendarValidationError("Calendar item end_at cannot precede start_at")
        else:
            s_dt = resolve_timed_temporal(start_at, fallback_tz)
            e_dt = resolve_timed_temporal(end_at, fallback_tz)
            if e_dt.astimezone(timezone.utc) < s_dt.astimezone(timezone.utc):
                raise CalendarValidationError("Calendar item end_at cannot precede start_at")


def _validate_recurrence_request(rec: CalendarRecurrenceRequest) -> dict[str, Any]:
    if rec.rrule is not None:
        LocalRecurrenceRule.from_rrule(rec.rrule, strict=True)
    if rec.timezone:
        validate_timezone_name(rec.timezone)
    for raw in [*(rec.rdate or []), *(rec.exdate or [])]:
        parse_temporal_value(raw)
    return {
        "rrule": rec.rrule,
        "rdate": list(rec.rdate) if rec.rdate is not None else None,
        "exdate": list(rec.exdate) if rec.exdate is not None else None,
        "timezone": rec.timezone,
    }


class LocalCalendarService:
    """Async-compatible local Calendar service backed by ``LocalCalendarDB``."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        db: LocalCalendarDB | None = None,
        scheduling_service_provider: Callable[[], Any] | None = None,
        policy_enforcer: Any | None = None,
        author_user_id: int = LOCAL_OWNER_USER_ID,
        caldav_credential_store: Any | None = None,
        caldav_http_client_factory: Callable[[], Any] | None = None,
        caldav_resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        if db is None and db_path is None:
            raise ValueError("Either db_path or db must be provided")
        self._db_lock = threading.Lock()
        self._db: LocalCalendarDB | None = db
        self._caldav_sync_lock = threading.Lock()
        self._caldav_sync: Any | None = None
        self._caldav_credential_store = caldav_credential_store
        self._caldav_http_client_factory = caldav_http_client_factory
        self._caldav_resolver = caldav_resolver
        if db is not None and db_path is None:
            self.db_path: Path = db.db_path
            self.is_memory_db = db.is_memory_db
        else:
            assert db_path is not None
            raw_path = os.fspath(db_path)
            self.is_memory_db = raw_path == ":memory:"
            self.db_path = (
                Path(":memory:") if self.is_memory_db else lexical_path(db_path)
            )
        self.scheduling_service_provider = scheduling_service_provider
        self.policy_enforcer = policy_enforcer
        self.author_user_id = int(author_user_id)

    @property
    def db(self) -> LocalCalendarDB:
        """Lazily open ``LocalCalendarDB`` on first feature access."""
        db = self._db
        if db is not None:
            return db
        with self._db_lock:
            if self._db is None:
                self._db = LocalCalendarDB(self.db_path)
            return self._db

    def close(self) -> None:
        """Close the underlying DB handle if it was opened."""
        with self._db_lock:
            db = self._db
        if db is not None:
            db.close()

    def _enforce(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        require_allowed = getattr(self.policy_enforcer, "require_allowed", None)
        require_ui_action_allowed = getattr(
            self.policy_enforcer, "require_ui_action_allowed", None
        )
        if callable(require_allowed):
            require_allowed(action_id=action_id)
            return
        if callable(require_ui_action_allowed):
            decision = require_ui_action_allowed(action_id=action_id)
            if decision is not None and getattr(decision, "allowed", True) is False:
                raise PolicyDeniedError(
                    action_id=action_id,
                    reason_code=getattr(decision, "reason_code", None)
                    or "authority_denied",
                    user_message=getattr(decision, "user_message", None)
                    or "Local Calendar action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "local",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "local",
                )

    def _get_scheduling_service(self) -> Any | None:
        if self.scheduling_service_provider is None:
            return None
        return self.scheduling_service_provider()

    @staticmethod
    def _build_item_response(
        item: CalendarItemRow,
        rec_row: CalendarRecurrenceRow | None,
        overlays: Sequence[CalendarAnnotationRow],
    ) -> CalendarItemResponse:
        merged_tags = _merge_tags(item.local_tags, overlays)
        return CalendarItemResponse(
            id=item.id,
            calendar_id=item.calendar_id,
            kind=item.kind,
            source_owner=item.source_owner,
            provider_owned=item.provider_owned,
            title=item.title,
            description=item.description,
            location=item.location,
            start_at=item.start_at,
            end_at=item.end_at,
            due_at=item.due_at,
            timezone=item.timezone,
            all_day=item.all_day,
            status=item.status,
            local_tags=merged_tags,
            metadata=dict(item.metadata),
            external_binding_id=item.external_binding_id,
            source_uid=item.source_uid,
            source_etag=item.source_etag,
            source_ctag=item.source_ctag,
            source_updated_at=item.source_updated_at,
            copied_from_item_id=item.copied_from_item_id,
            linked_projection_type=item.linked_projection_type,
            linked_projection_id=item.linked_projection_id,
            deleted_at=item.deleted_at,
            remote_deleted_at=item.remote_deleted_at,
            created_at=item.created_at,
            updated_at=item.updated_at,
            recurrence=_recurrence_row_to_response(rec_row) if rec_row is not None else None,
        )

    def _item_row_to_response(
        self,
        item: CalendarItemRow,
        *,
        recurrence: CalendarRecurrenceRow | None | object = _UNSET,
    ) -> CalendarItemResponse:
        with self.db.connection() as conn:
            rec_row = (
                self.db.get_recurrence_in_tx(conn, item.id)
                if recurrence is _UNSET
                else recurrence  # type: ignore[assignment]
            )
            overlays = self.db.list_tag_overlays_in_tx(
                conn, item.id, self.author_user_id
            )
        return self._build_item_response(item, rec_row, overlays)

    def _item_row_to_response_in_tx(
        self, conn: sqlite3.Connection, item: CalendarItemRow
    ) -> CalendarItemResponse:
        rec_row = self.db.get_recurrence_in_tx(conn, item.id)
        overlays = self.db.list_tag_overlays_in_tx(conn, item.id, self.author_user_id)
        return self._build_item_response(item, rec_row, overlays)

    @staticmethod
    def _ensure_mutable_item(item: CalendarItemRow) -> None:
        if item.provider_owned or item.source_owner != CALENDAR_SOURCE_OWNER_TLDW:
            raise CalendarReadOnlyError(
                f"Calendar item {item.id} is read-only ({item.source_owner})"
            )

    # ------------------------------------------------------------------
    # Calendars
    # ------------------------------------------------------------------

    async def ensure_default_calendar(
        self, timezone: str | None = None
    ) -> CalendarResponse:
        """Return the first active local calendar, creating one if none exists."""
        self._enforce("calendar.calendars.list.local")
        existing = self.db.list_calendars(include_archived=False)
        if existing:
            return _calendar_row_to_response(existing[0])

        self._enforce("calendar.calendars.create.local")
        tz_name = timezone or "UTC"
        validate_timezone_name(tz_name)
        created = self.db.create_calendar(name="Personal", timezone=tz_name)
        return _calendar_row_to_response(created)

    async def create_calendar(
        self, payload: CalendarCreateRequest | Mapping[str, Any]
    ) -> CalendarResponse:
        """Create a local calendar."""
        self._enforce("calendar.calendars.create.local")
        req = _coerce_model(payload, CalendarCreateRequest)
        validate_timezone_name(req.timezone)
        row = self.db.create_calendar(
            name=req.name,
            description=req.description,
            color=req.color,
            timezone=req.timezone,
            org_id=req.org_id,
            visibility=req.visibility,
            default_reminder_policy=req.default_reminder_policy,
            rbac_policy_ref=req.rbac_policy_ref,
        )
        return _calendar_row_to_response(row)

    async def list_calendars(
        self, *, include_archived: bool = False
    ) -> CalendarListResponse:
        """List local calendars."""
        self._enforce("calendar.calendars.list.local")
        rows = self.db.list_calendars(include_archived=include_archived)
        items = [_calendar_row_to_response(row) for row in rows]
        return CalendarListResponse(items=items, total=len(items))

    # ------------------------------------------------------------------
    # Calendar Items
    # ------------------------------------------------------------------

    async def get_item(self, item_id: int) -> CalendarItemResponse:
        """Fetch a single active local calendar item."""
        self._enforce("calendar.items.detail.local")
        with self.db.connection() as conn:
            row = self.db.get_item_in_tx(conn, item_id)
            return self._item_row_to_response_in_tx(conn, row)

    async def create_item(
        self, payload: CalendarItemCreateRequest | Mapping[str, Any]
    ) -> CalendarItemResponse:
        """Create a local calendar item and optional recurrence atomically."""
        self._enforce("calendar.items.create.local")
        req = _coerce_model(payload, CalendarItemCreateRequest)
        cal = self.db.get_calendar(req.calendar_id)
        effective_tz = req.timezone if req.timezone is not None else cal.timezone
        _validate_temporal_fields(
            start_at=req.start_at,
            end_at=req.end_at,
            due_at=req.due_at,
            all_day=req.all_day,
            tz_name=effective_tz,
        )
        rec_payload = (
            _validate_recurrence_request(req.recurrence)
            if req.recurrence is not None
            else None
        )

        item = self.db.create_item(
            calendar_id=req.calendar_id,
            kind=req.kind,
            title=req.title,
            description=req.description,
            location=req.location,
            start_at=req.start_at,
            end_at=req.end_at,
            due_at=req.due_at,
            timezone=effective_tz,
            all_day=req.all_day,
            status=req.status,
            local_tags=req.local_tags,
            metadata=req.metadata,
            source_owner=CALENDAR_SOURCE_OWNER_TLDW,
            provider_owned=False,
            recurrence=rec_payload,
        )
        return self._item_row_to_response(item)

    async def update_item(
        self,
        item_id: int,
        payload: CalendarItemUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        """Apply a sparse patch to a mutable local calendar item atomically."""
        self._enforce("calendar.items.update.local")
        req = _coerce_model(payload, CalendarItemUpdateRequest)
        fields_set = set(req.model_fields_set)
        updates: dict[str, Any] = {}
        for field_name in _SCALAR_ITEM_UPDATE_FIELDS:
            if field_name in fields_set:
                updates[field_name] = getattr(req, field_name)

        rec_action: str | None = None
        rec_payload: dict[str, Any] | None = None
        if "recurrence" in fields_set:
            if req.recurrence is None:
                rec_action = "delete"
            else:
                rec_action = "upsert"
                rec_payload = _validate_recurrence_request(req.recurrence)

        now = utc_now_iso()
        with self.db.transaction() as conn:
            current = self.db.get_item_in_tx(conn, item_id)
            self._ensure_mutable_item(current)

            merged_kind = updates.get("kind", current.kind)
            merged_start = updates.get("start_at", current.start_at)
            merged_end = updates.get("end_at", current.end_at)
            merged_due = updates.get("due_at", current.due_at)
            merged_all_day = updates.get("all_day", current.all_day)
            merged_tz = updates.get("timezone", current.timezone)

            if merged_kind == "event" and not merged_start:
                raise CalendarValidationError("Calendar events require start_at")
            if merged_kind == "todo" and not (merged_start or merged_due):
                raise CalendarValidationError(
                    "Calendar todos require due_at or start_at"
                )

            if merged_tz is not None:
                validate_timezone_name(str(merged_tz))
            else:
                merged_tz = self.db.get_calendar_in_tx(
                    conn, current.calendar_id
                ).timezone

            _validate_temporal_fields(
                start_at=merged_start,
                end_at=merged_end,
                due_at=merged_due,
                all_day=bool(merged_all_day),
                tz_name=merged_tz,
            )

            updated = (
                self.db.update_item_in_tx(conn, item_id, updates, timestamp=now)
                if updates
                else current
            )
            if "local_tags" in updates and self.db.list_tag_overlays_in_tx(
                conn, item_id, self.author_user_id
            ):
                self.db.set_actor_local_tags_in_tx(
                    conn,
                    item_id,
                    self.author_user_id,
                    list(updates["local_tags"] or []),
                    timestamp=now,
                )

            if rec_action == "delete":
                self.db.delete_recurrence_in_tx(conn, item_id)
            elif rec_action == "upsert" and rec_payload is not None:
                self.db.upsert_recurrence_in_tx(
                    conn,
                    item_id,
                    rrule=rec_payload["rrule"],
                    rdate=rec_payload["rdate"],
                    exdate=rec_payload["exdate"],
                    timezone=rec_payload["timezone"],
                    timestamp=now,
                )

            return self._item_row_to_response_in_tx(conn, updated)

    async def delete_item(self, item_id: int) -> CalendarItemDeleteResponse:
        """Soft-delete a mutable local calendar item."""
        self._enforce("calendar.items.delete.local")
        with self.db.transaction() as conn:
            current = self.db.get_item_in_tx(conn, item_id)
            self._ensure_mutable_item(current)
            deleted = self.db.soft_delete_item_in_tx(conn, item_id)
        return CalendarItemDeleteResponse(deleted=deleted)

    @staticmethod
    def _resolve_recurrence_tzs(
        item: CalendarItemRow,
        rec: CalendarRecurrenceRow,
        cal_tz_name: str,
    ) -> tuple[tzinfo, tzinfo]:
        civil_tz_name = rec.timezone or item.timezone or cal_tz_name
        civil_tz = validate_timezone_name(civil_tz_name)
        rec_tz_name = _resolve_recurrence_tz_name(item, rec, cal_tz_name)
        if rec_tz_name is not None:
            return validate_timezone_name(rec_tz_name), civil_tz
        anchor = item.start_at or item.due_at
        if anchor:
            parsed, is_date_only = parse_temporal_value(anchor)
            if not is_date_only and isinstance(parsed, datetime) and parsed.tzinfo is not None:
                return parsed.tzinfo, civil_tz
        return civil_tz, civil_tz

    @staticmethod
    def _normalize_occurrence_start(
        occurrence_start: str,
        *,
        all_day: bool,
        tz: tzinfo,
        civil_tz: tzinfo,
    ) -> tuple[str, date, datetime, datetime]:
        parse_temporal_value(occurrence_start)
        if all_day:
            occ_date = _to_civil_date(occurrence_start, civil_tz)
            occ_dt = datetime.combine(occ_date, time.min, tzinfo=civil_tz)
            occ_utc = occ_dt.astimezone(timezone.utc)
            return occ_date.isoformat(), occ_date, occ_dt, occ_utc
        occ_dt = resolve_timed_temporal(occurrence_start, tz).astimezone(tz)
        occ_utc = occ_dt.astimezone(timezone.utc)
        return occ_utc.isoformat(), occ_dt.date(), occ_dt, occ_utc

    @staticmethod
    def _temporal_matches_occurrence(
        raw: str,
        *,
        occ_date: date,
        occ_utc: datetime,
        all_day: bool,
        tz: tzinfo,
        civil_tz: tzinfo,
        anchor_time: time | None = None,
        is_exdate: bool = False,
    ) -> bool:
        if all_day:
            return _to_civil_date(raw, civil_tz) == occ_date
        parsed, is_date_only = parse_temporal_value(raw)
        if is_date_only:
            assert isinstance(parsed, date)
            if is_exdate:
                return parsed == occ_utc.astimezone(tz).date()
            if anchor_time is not None:
                wall = datetime.combine(parsed, anchor_time, tzinfo=tz)
                return wall.astimezone(timezone.utc) == occ_utc
            return parsed == occ_utc.astimezone(tz).date()
        assert isinstance(parsed, datetime)
        aware = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=tz)
        return aware.astimezone(timezone.utc) == occ_utc

    def _exclude_occurrence_in_tx(
        self,
        conn: sqlite3.Connection,
        current: CalendarItemRow,
        rec: CalendarRecurrenceRow,
        *,
        occ_key: str,
        occ_date: date,
        occ_utc: datetime,
        tz: tzinfo,
        civil_tz: tzinfo,
        now: str,
    ) -> CalendarItemRow:
        anchor_time: time | None = None
        if not current.all_day:
            anchor = current.start_at or current.due_at
            if anchor:
                anchor_time = resolve_timed_temporal(anchor, tz).astimezone(tz).time()

        exdate_list = list(rec.exdate or [])
        already_excluded = any(
            self._temporal_matches_occurrence(
                entry,
                occ_date=occ_date,
                occ_utc=occ_utc,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
                anchor_time=anchor_time,
                is_exdate=True,
            )
            for entry in exdate_list
        )
        if not already_excluded:
            exdate_list.append(occ_key)

        new_rdate: list[str] | None = None
        if rec.rdate is not None:
            filtered_rdate = [
                entry
                for entry in rec.rdate
                if not self._temporal_matches_occurrence(
                    entry,
                    occ_date=occ_date,
                    occ_utc=occ_utc,
                    all_day=current.all_day,
                    tz=tz,
                    civil_tz=civil_tz,
                    anchor_time=anchor_time,
                    is_exdate=False,
                )
            ]
            new_rdate = filtered_rdate or None

        self.db.upsert_recurrence_in_tx(
            conn,
            current.id,
            rrule=rec.rrule,
            rdate=new_rdate,
            exdate=exdate_list,
            timezone=rec.timezone,
            timestamp=now,
        )
        return self.db.touch_item_updated_at_in_tx(conn, current.id, timestamp=now)

    @staticmethod
    def _compute_master_durations(
        current: CalendarItemRow,
        *,
        master_tz: tzinfo,
        master_civil_tz: tzinfo,
    ) -> tuple[timedelta | None, timedelta | None, timedelta | None, timedelta | None]:
        master_duration_days: timedelta | None = None
        master_duration_td: timedelta | None = None
        if current.start_at is not None and current.end_at is not None:
            if current.all_day:
                ms_d = _to_civil_date(current.start_at, master_civil_tz)
                me_d = _to_civil_date(current.end_at, master_civil_tz)
                master_duration_days = max(timedelta(0), me_d - ms_d)
            else:
                ms_dt = resolve_timed_temporal(current.start_at, master_tz)
                me_dt = resolve_timed_temporal(current.end_at, master_tz)
                master_duration_td = max(
                    timedelta(0),
                    me_dt.astimezone(timezone.utc) - ms_dt.astimezone(timezone.utc),
                )

        due_delta_days: timedelta | None = None
        due_delta_td: timedelta | None = None
        if current.start_at is not None and current.due_at is not None:
            if current.all_day:
                ms_d = _to_civil_date(current.start_at, master_civil_tz)
                md_d = _to_civil_date(current.due_at, master_civil_tz)
                due_delta_days = md_d - ms_d
            else:
                ms_dt = resolve_timed_temporal(current.start_at, master_tz)
                md_dt = resolve_timed_temporal(current.due_at, master_tz)
                due_delta_td = (
                    md_dt.astimezone(timezone.utc) - ms_dt.astimezone(timezone.utc)
                )

        return (
            master_duration_days,
            master_duration_td,
            due_delta_days,
            due_delta_td,
        )

    @staticmethod
    def _all_day_delta_from_timed(master_duration_td: timedelta) -> timedelta:
        if master_duration_td > timedelta(0):
            return timedelta(days=max(1, master_duration_td.days))
        return timedelta(0)

    @classmethod
    def _shift_end_at(
        cls,
        new_start_raw: str,
        *,
        merged_all_day: bool,
        effective_tz: tzinfo,
        master_duration_days: timedelta | None,
        master_duration_td: timedelta | None,
    ) -> str:
        if merged_all_day:
            new_start_d = _to_civil_date(new_start_raw, effective_tz)
            if master_duration_days is not None:
                delta = master_duration_days
            else:
                assert master_duration_td is not None
                delta = cls._all_day_delta_from_timed(master_duration_td)
            return (new_start_d + delta).isoformat()

        new_start_dt = resolve_timed_temporal(new_start_raw, effective_tz)
        if (
            isinstance(effective_tz, ZoneInfo)
            and new_start_dt.utcoffset()
            == new_start_dt.astimezone(effective_tz).utcoffset()
        ):
            end_tz: tzinfo = effective_tz
        else:
            end_tz = new_start_dt.tzinfo or effective_tz
        delta = (
            master_duration_td
            if master_duration_td is not None
            else master_duration_days  # type: ignore[assignment]
        )
        assert delta is not None
        return (
            (new_start_dt.astimezone(timezone.utc) + delta)
            .astimezone(end_tz)
            .isoformat()
        )

    @staticmethod
    def _substitute_weekly_byday(
        rule: LocalRecurrenceRule,
        *,
        old_date: date,
        new_anchor_raw: str | None,
        all_day: bool,
        byday_tz: tzinfo,
    ) -> LocalRecurrenceRule:
        if rule.freq != "WEEKLY" or not rule.byday or new_anchor_raw is None:
            return rule
        new_date = (
            _to_civil_date(new_anchor_raw, byday_tz)
            if all_day
            else resolve_timed_temporal(new_anchor_raw, byday_tz)
            .astimezone(byday_tz)
            .date()
        )
        old_weekday = _INDEX_TO_WEEKDAY[old_date.weekday()]
        new_weekday = _INDEX_TO_WEEKDAY[new_date.weekday()]
        if new_weekday == old_weekday:
            return rule
        replaced = [
            new_weekday if day == old_weekday else day for day in rule.byday
        ]
        if new_weekday not in replaced:
            replaced.append(new_weekday)
        return LocalRecurrenceRule(
            freq=rule.freq,
            interval=rule.interval,
            count=rule.count,
            until=rule.until,
            wkst=rule.wkst,
            byday=tuple(dict.fromkeys(replaced)),
        )

    @staticmethod
    def _is_occurrence_past_rule_until(
        rule: LocalRecurrenceRule,
        *,
        occ_date: date,
        occ_dt: datetime,
        occ_utc: datetime,
        all_day: bool,
        tz: tzinfo,
        civil_tz: tzinfo,
    ) -> bool:
        if rule.until is None:
            return False
        if all_day:
            if isinstance(rule.until, datetime):
                aware_u = (
                    rule.until
                    if rule.until.tzinfo is not None
                    else rule.until.replace(tzinfo=tz)
                )
                until_date = aware_u.astimezone(civil_tz).date()
            else:
                until_date = rule.until
            return occ_date > until_date
        if isinstance(rule.until, datetime):
            aware_u = (
                rule.until
                if rule.until.tzinfo is not None
                else rule.until.replace(tzinfo=tz)
            )
            return occ_utc > aware_u.astimezone(timezone.utc)
        return occ_dt.astimezone(tz).date() > rule.until

    @staticmethod
    def _normalize_local_midnight(day: date, tz: tzinfo) -> datetime:
        wall = datetime.combine(day, time.min, tzinfo=tz)
        if isinstance(tz, ZoneInfo):
            return wall.astimezone(timezone.utc).astimezone(tz)
        return wall

    def _build_occurrence_child_fields(
        self,
        conn: sqlite3.Connection,
        current: CalendarItemRow,
        cal_tz_name: str,
        *,
        occ_date: date,
        occ_dt: datetime,
        occ_utc: datetime,
        master_tz: tzinfo,
        master_civil_tz: tzinfo,
        req: CalendarItemUpdateRequest,
    ) -> dict[str, Any]:
        fields_set = set(req.model_fields_set)
        updates: dict[str, Any] = {}
        for field_name in _SCALAR_ITEM_UPDATE_FIELDS:
            if field_name in fields_set:
                updates[field_name] = getattr(req, field_name)

        merged_kind = str(updates.get("kind", current.kind))
        merged_title = str(updates.get("title", current.title))
        merged_description = (
            updates["description"] if "description" in fields_set else current.description
        )
        merged_location = (
            updates["location"] if "location" in fields_set else current.location
        )
        merged_all_day = bool(updates.get("all_day", current.all_day))
        merged_status = str(updates.get("status", current.status))
        merged_tz: str | None = (
            updates["timezone"] if "timezone" in fields_set else current.timezone
        )
        effective_tz_name = str(merged_tz) if merged_tz is not None else cal_tz_name
        effective_tz = validate_timezone_name(effective_tz_name)

        (
            master_duration_days,
            master_duration_td,
            due_delta_days,
            due_delta_td,
        ) = self._compute_master_durations(
            current, master_tz=master_tz, master_civil_tz=master_civil_tz
        )

        if merged_all_day:
            default_anchor_str = (
                occ_date.isoformat()
                if current.all_day
                else occ_dt.astimezone(effective_tz).date().isoformat()
            )
        else:
            default_anchor_str = (
                self._normalize_local_midnight(occ_date, effective_tz).isoformat()
                if current.all_day
                else occ_dt.astimezone(effective_tz).isoformat()
            )

        is_due_only_todo = current.start_at is None and current.due_at is not None
        if is_due_only_todo:
            default_start: str | None = None
            default_end: str | None = None
            default_due: str | None = default_anchor_str
        else:
            default_start = default_anchor_str
            default_end = None
            if master_duration_days is not None:
                if merged_all_day:
                    default_end = (occ_date + master_duration_days).isoformat()
                else:
                    default_end = self._normalize_local_midnight(
                        occ_date + master_duration_days, effective_tz
                    ).isoformat()
            elif master_duration_td is not None:
                if merged_all_day:
                    base_d = occ_dt.astimezone(effective_tz).date()
                    default_end = (
                        base_d + self._all_day_delta_from_timed(master_duration_td)
                    ).isoformat()
                else:
                    default_end = (
                        (occ_utc + master_duration_td).astimezone(effective_tz).isoformat()
                    )

            default_due = None
            if current.due_at is not None:
                if due_delta_days is not None:
                    due_date = occ_date + due_delta_days
                    if merged_all_day:
                        default_due = due_date.isoformat()
                    else:
                        default_due = self._normalize_local_midnight(
                            due_date, effective_tz
                        ).isoformat()
                elif due_delta_td is not None:
                    due_dt = (occ_utc + due_delta_td).astimezone(effective_tz)
                    default_due = (
                        due_dt.date().isoformat()
                        if merged_all_day
                        else due_dt.isoformat()
                    )
                else:
                    default_due = current.due_at

        final_start = updates["start_at"] if "start_at" in fields_set else default_start
        final_due = updates["due_at"] if "due_at" in fields_set else default_due

        if "end_at" in fields_set:
            final_end = updates["end_at"]
        elif (
            "start_at" in fields_set
            and final_start is not None
            and (master_duration_days is not None or master_duration_td is not None)
        ):
            final_end = self._shift_end_at(
                final_start,
                merged_all_day=merged_all_day,
                effective_tz=effective_tz,
                master_duration_days=master_duration_days,
                master_duration_td=master_duration_td,
            )
        elif "start_at" in fields_set and final_start is None:
            final_end = None
        else:
            final_end = default_end

        if merged_kind == "event" and not final_start:
            raise CalendarValidationError("Calendar events require start_at")
        if merged_kind == "todo" and not (final_start or final_due):
            raise CalendarValidationError("Calendar todos require due_at or start_at")

        _validate_temporal_fields(
            start_at=final_start,
            end_at=final_end,
            due_at=final_due,
            all_day=merged_all_day,
            tz_name=effective_tz_name,
        )

        if "local_tags" in fields_set:
            final_tags = list(updates["local_tags"] or [])
        else:
            overlays = self.db.list_tag_overlays_in_tx(
                conn, current.id, self.author_user_id
            )
            final_tags = _merge_tags(current.local_tags, overlays)

        if "metadata" in fields_set:
            final_metadata = dict(updates["metadata"]) if updates["metadata"] else {}
        else:
            final_metadata = dict(current.metadata)
        for transient_key in _TRANSIENT_VIEW_METADATA_KEYS:
            final_metadata.pop(transient_key, None)

        return {
            "kind": merged_kind,
            "title": merged_title,
            "description": merged_description,
            "location": merged_location,
            "start_at": final_start,
            "end_at": final_end,
            "due_at": final_due,
            "timezone": merged_tz,
            "all_day": merged_all_day,
            "status": merged_status,
            "local_tags": final_tags,
            "metadata": final_metadata,
            "effective_tz": effective_tz,
        }

    async def cancel_occurrence(
        self,
        item_id: int,
        occurrence_start: str,
    ) -> CalendarItemResponse:
        """Exclude a single occurrence from a mutable local recurring item atomically."""
        self._enforce("calendar.items.update.local")
        parse_temporal_value(occurrence_start)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            current = self.db.get_item_in_tx(conn, item_id)
            self._ensure_mutable_item(current)
            rec = self.db.get_recurrence_in_tx(conn, item_id)
            if rec is None:
                raise CalendarValidationError(
                    f"Calendar item {item_id} is not recurring"
                )
            cal = self.db.get_calendar_in_tx(conn, current.calendar_id)
            tz, civil_tz = self._resolve_recurrence_tzs(current, rec, cal.timezone)
            occ_key, occ_date, _, occ_utc = self._normalize_occurrence_start(
                occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
            )
            updated = self._exclude_occurrence_in_tx(
                conn,
                current,
                rec,
                occ_key=occ_key,
                occ_date=occ_date,
                occ_utc=occ_utc,
                tz=tz,
                civil_tz=civil_tz,
                now=now,
            )
            return self._item_row_to_response_in_tx(conn, updated)

    async def edit_occurrence_single(
        self,
        item_id: int,
        occurrence_start: str,
        payload: CalendarItemUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        """Detach and edit a single occurrence of a local recurring item atomically."""
        self._enforce("calendar.items.update.local")
        parse_temporal_value(occurrence_start)
        req = _coerce_model(payload, CalendarItemUpdateRequest)
        if "recurrence" in req.model_fields_set and req.recurrence is not None:
            raise CalendarValidationError(
                "Single occurrence edits cannot attach a recurrence rule"
            )
        now = utc_now_iso()
        with self.db.transaction() as conn:
            current = self.db.get_item_in_tx(conn, item_id)
            self._ensure_mutable_item(current)
            rec = self.db.get_recurrence_in_tx(conn, item_id)
            if rec is None:
                raise CalendarValidationError(
                    f"Calendar item {item_id} is not recurring"
                )
            cal = self.db.get_calendar_in_tx(conn, current.calendar_id)
            tz, civil_tz = self._resolve_recurrence_tzs(current, rec, cal.timezone)
            occ_key, occ_date, occ_dt, occ_utc = self._normalize_occurrence_start(
                occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
            )
            child = self._build_occurrence_child_fields(
                conn,
                current,
                cal.timezone,
                occ_date=occ_date,
                occ_dt=occ_dt,
                occ_utc=occ_utc,
                master_tz=tz,
                master_civil_tz=civil_tz,
                req=req,
            )
            self._exclude_occurrence_in_tx(
                conn,
                current,
                rec,
                occ_key=occ_key,
                occ_date=occ_date,
                occ_utc=occ_utc,
                tz=tz,
                civil_tz=civil_tz,
                now=now,
            )
            detached_meta = dict(child["metadata"])
            detached_meta["recurrence_exception_of"] = item_id
            detached_meta["recurrence_original_start"] = occ_key

            created = self.db.create_item_in_tx(
                conn,
                calendar_id=current.calendar_id,
                kind=child["kind"],
                title=child["title"],
                description=child["description"],
                location=child["location"],
                start_at=child["start_at"],
                end_at=child["end_at"],
                due_at=child["due_at"],
                timezone=child["timezone"],
                all_day=child["all_day"],
                status=child["status"],
                local_tags=child["local_tags"],
                metadata=detached_meta,
                source_owner=CALENDAR_SOURCE_OWNER_TLDW,
                provider_owned=False,
                copied_from_item_id=item_id,
                recurrence=None,
                timestamp=now,
            )
            return self._item_row_to_response_in_tx(conn, created)

    async def edit_occurrence_following(
        self,
        item_id: int,
        occurrence_start: str,
        payload: CalendarItemUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        """Split a local recurring series at ``occurrence_start`` and apply edits forward atomically."""
        self._enforce("calendar.items.update.local")
        parse_temporal_value(occurrence_start)
        req = _coerce_model(payload, CalendarItemUpdateRequest)
        fields_set = set(req.model_fields_set)
        now = utc_now_iso()

        with self.db.transaction() as conn:
            current = self.db.get_item_in_tx(conn, item_id)
            self._ensure_mutable_item(current)
            rec = self.db.get_recurrence_in_tx(conn, item_id)
            if rec is None:
                raise CalendarValidationError(
                    f"Calendar item {item_id} is not recurring"
                )
            if rec.rrule is None or not rec.rrule.strip():
                raise CalendarValidationError(
                    "Cannot split a recurrence without an RRULE; edit this occurrence "
                    "or the entire series instead."
                )

            cal = self.db.get_calendar_in_tx(conn, current.calendar_id)
            tz, civil_tz = self._resolve_recurrence_tzs(current, rec, cal.timezone)
            occ_key, occ_date, occ_dt, occ_utc = self._normalize_occurrence_start(
                occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
            )

            master_anchor = (
                current.start_at
                if current.kind == "event"
                else (current.start_at or current.due_at)
            )
            if not master_anchor:
                raise CalendarValidationError(
                    "Cannot split recurrence without a start_at or due_at anchor"
                )

            rule = LocalRecurrenceRule.from_rrule(rec.rrule, strict=False)
            parent_rule, child_rule = split_rrule_at(
                rule,
                anchor_start=master_anchor,
                split_start=occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
            )

            if parent_rule is None:
                # Splitting at or before the series anchor updates the master in place.
                updates: dict[str, Any] = {}
                for field_name in _SCALAR_ITEM_UPDATE_FIELDS:
                    if field_name in fields_set:
                        updates[field_name] = getattr(req, field_name)

                merged_kind = updates.get("kind", current.kind)
                merged_start = updates.get("start_at", current.start_at)
                merged_due = updates.get("due_at", current.due_at)
                merged_all_day = bool(updates.get("all_day", current.all_day))
                merged_tz = (
                    updates["timezone"] if "timezone" in fields_set else current.timezone
                )
                effective_tz_name = (
                    str(merged_tz) if merged_tz is not None else cal.timezone
                )
                effective_tz = validate_timezone_name(effective_tz_name)

                master_duration_days, master_duration_td, _, _ = (
                    self._compute_master_durations(
                        current, master_tz=tz, master_civil_tz=civil_tz
                    )
                )
                if "start_at" in fields_set and "end_at" not in fields_set:
                    if merged_start is None:
                        updates["end_at"] = None
                    elif (
                        master_duration_days is not None
                        or master_duration_td is not None
                    ):
                        updates["end_at"] = self._shift_end_at(
                            merged_start,
                            merged_all_day=merged_all_day,
                            effective_tz=effective_tz,
                            master_duration_days=master_duration_days,
                            master_duration_td=master_duration_td,
                        )
                merged_end = updates.get("end_at", current.end_at)

                if merged_kind == "event" and not merged_start:
                    raise CalendarValidationError("Calendar events require start_at")
                if merged_kind == "todo" and not (merged_start or merged_due):
                    raise CalendarValidationError(
                        "Calendar todos require due_at or start_at"
                    )
                _validate_temporal_fields(
                    start_at=merged_start,
                    end_at=merged_end,
                    due_at=merged_due,
                    all_day=merged_all_day,
                    tz_name=effective_tz_name,
                )

                rec_action: str | None = None
                rec_payload: dict[str, Any] | None = None
                if "recurrence" in fields_set:
                    if req.recurrence is None:
                        rec_action = "delete"
                    else:
                        rec_action = "upsert"
                        rec_payload = _validate_recurrence_request(req.recurrence)
                else:
                    updated_rec_tz = (
                        merged_tz
                        if ("timezone" in fields_set and rec.timezone is not None)
                        else rec.timezone
                    )
                    byday_tz = (
                        validate_timezone_name(str(updated_rec_tz))
                        if updated_rec_tz is not None
                        else effective_tz
                    )
                    adjusted_rule = self._substitute_weekly_byday(
                        rule,
                        old_date=occ_date,
                        new_anchor_raw=merged_start or merged_due,
                        all_day=merged_all_day,
                        byday_tz=byday_tz,
                    )
                    if adjusted_rule != rule or updated_rec_tz != rec.timezone:
                        rec_action = "upsert"
                        rec_payload = {
                            "rrule": adjusted_rule.to_rrule(),
                            "rdate": rec.rdate,
                            "exdate": rec.exdate,
                            "timezone": updated_rec_tz,
                        }

                updated = (
                    self.db.update_item_in_tx(conn, item_id, updates, timestamp=now)
                    if updates
                    else current
                )
                if "local_tags" in updates and self.db.list_tag_overlays_in_tx(
                    conn, item_id, self.author_user_id
                ):
                    self.db.set_actor_local_tags_in_tx(
                        conn,
                        item_id,
                        self.author_user_id,
                        list(updates["local_tags"] or []),
                        timestamp=now,
                    )
                if rec_action == "delete":
                    self.db.delete_recurrence_in_tx(conn, item_id)
                    if not updates:
                        updated = self.db.touch_item_updated_at_in_tx(
                            conn, item_id, timestamp=now
                        )
                elif rec_action == "upsert" and rec_payload is not None:
                    self.db.upsert_recurrence_in_tx(
                        conn,
                        item_id,
                        rrule=rec_payload["rrule"],
                        rdate=rec_payload["rdate"],
                        exdate=rec_payload["exdate"],
                        timezone=rec_payload["timezone"],
                        timestamp=now,
                    )
                    if not updates:
                        updated = self.db.touch_item_updated_at_in_tx(
                            conn, item_id, timestamp=now
                        )
                return self._item_row_to_response_in_tx(conn, updated)

            if self._is_occurrence_past_rule_until(
                rule,
                occ_date=occ_date,
                occ_dt=occ_dt,
                occ_utc=occ_utc,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
            ):
                raise CalendarValidationError(
                    "Cannot split recurrence at an occurrence after the rule's UNTIL "
                    "bound; edit this occurrence only instead."
                )

            child = self._build_occurrence_child_fields(
                conn,
                current,
                cal.timezone,
                occ_date=occ_date,
                occ_dt=occ_dt,
                occ_utc=occ_utc,
                master_tz=tz,
                master_civil_tz=civil_tz,
                req=req,
            )

            before_rdates, after_rdates = partition_temporal_list(
                rec.rdate,
                split_start=occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
                exclude_equal_from_after=True,
            )
            before_exdates, after_exdates = partition_temporal_list(
                rec.exdate,
                split_start=occurrence_start,
                all_day=current.all_day,
                tz=tz,
                civil_tz=civil_tz,
                exclude_equal_from_after=True,
            )

            child_rec_payload: dict[str, Any] | None
            if "recurrence" in fields_set:
                child_rec_payload = (
                    _validate_recurrence_request(req.recurrence)
                    if req.recurrence is not None
                    else None
                )
            else:
                child_rec_tz = (
                    child["timezone"]
                    if ("timezone" in fields_set and rec.timezone is not None)
                    else rec.timezone
                )
                child_byday_tz = (
                    validate_timezone_name(str(child_rec_tz))
                    if child_rec_tz is not None
                    else child["effective_tz"]
                )
                effective_child_rule = self._substitute_weekly_byday(
                    child_rule,
                    old_date=occ_date,
                    new_anchor_raw=child["start_at"] or child["due_at"],
                    all_day=child["all_day"],
                    byday_tz=child_byday_tz,
                )
                child_rec_payload = {
                    "rrule": effective_child_rule.to_rrule(),
                    "rdate": after_rdates or None,
                    "exdate": after_exdates or None,
                    "timezone": child_rec_tz,
                }

            self.db.upsert_recurrence_in_tx(
                conn,
                item_id,
                rrule=parent_rule.to_rrule(),
                rdate=before_rdates or None,
                exdate=before_exdates or None,
                timezone=rec.timezone,
                timestamp=now,
            )
            self.db.touch_item_updated_at_in_tx(conn, item_id, timestamp=now)

            split_meta = dict(child["metadata"])
            split_meta["recurrence_split_from"] = item_id
            split_meta["recurrence_split_at"] = occ_key

            created = self.db.create_item_in_tx(
                conn,
                calendar_id=current.calendar_id,
                kind=child["kind"],
                title=child["title"],
                description=child["description"],
                location=child["location"],
                start_at=child["start_at"],
                end_at=child["end_at"],
                due_at=child["due_at"],
                timezone=child["timezone"],
                all_day=child["all_day"],
                status=child["status"],
                local_tags=child["local_tags"],
                metadata=split_meta,
                source_owner=CALENDAR_SOURCE_OWNER_TLDW,
                provider_owned=False,
                copied_from_item_id=item_id,
                recurrence=child_rec_payload,
                timestamp=now,
            )
            return self._item_row_to_response_in_tx(conn, created)

    async def copy_item(
        self,
        item_id: int,
        payload: CalendarItemCopyRequest | Mapping[str, Any] | None = None,
    ) -> CalendarItemResponse:
        """Clone an existing (local or provider) item into a new editable ``tldw`` item."""
        self._enforce("calendar.items.launch.local")
        req = (
            _coerce_model(payload, CalendarItemCopyRequest)
            if payload is not None
            else CalendarItemCopyRequest()
        )
        source = self.db.get_item(item_id)
        target_calendar_id = (
            req.target_calendar_id
            if req.target_calendar_id is not None
            else source.calendar_id
        )
        self.db.get_calendar(target_calendar_id)

        title = req.title.strip() if req.title is not None else source.title
        if not title:
            raise CalendarValidationError("Calendar item title cannot be empty")

        source_tz = source.timezone
        if source_tz is None and target_calendar_id != source.calendar_id:
            source_tz = self.db.get_calendar(source.calendar_id).timezone

        overlays = self.db.list_tag_overlays_for_items(
            [source.id], self.author_user_id
        ).get(source.id, ())
        merged_tags = _merge_tags(source.local_tags, overlays)

        source_rec = self.db.list_recurrences_for_items([source.id]).get(source.id)
        rec_payload = (
            {
                "rrule": source_rec.rrule,
                "rdate": list(source_rec.rdate) if source_rec.rdate is not None else None,
                "exdate": list(source_rec.exdate) if source_rec.exdate is not None else None,
                "timezone": source_rec.timezone,
            }
            if source_rec is not None
            else None
        )

        copied = self.db.create_item(
            calendar_id=target_calendar_id,
            kind=source.kind,
            title=title,
            description=source.description,
            location=source.location,
            start_at=source.start_at,
            end_at=source.end_at,
            due_at=source.due_at,
            timezone=source_tz,
            all_day=source.all_day,
            status=source.status,
            local_tags=merged_tags,
            metadata=dict(source.metadata),
            source_owner=CALENDAR_SOURCE_OWNER_TLDW,
            provider_owned=False,
            copied_from_item_id=source.id,
            recurrence=rec_payload,
        )
        return self._item_row_to_response(copied)

    # ------------------------------------------------------------------
    # Agenda & Week Views + Scheduled Tasks Projections
    # ------------------------------------------------------------------

    async def get_agenda(
        self,
        start_at: str | date | datetime,
        end_at: str | date | datetime,
        calendar_ids: Sequence[int] | None = None,
        include_scheduled_tasks: bool = True,
        *,
        include_provider_tombstones: bool = False,
    ) -> CalendarViewResponse:
        """Expand the Agenda view over ``[start_at, end_at)``."""
        self._enforce("calendar.views.list.local")
        view_svc = CalendarViewService(
            db=self.db,
            scheduled_tasks_loader=self._load_local_scheduled_projections,
            author_user_id=self.author_user_id,
        )
        return await view_svc.agenda(
            start_at,
            end_at,
            filters=CalendarViewFilters(
                calendar_ids=calendar_ids,
                include_scheduled_tasks=include_scheduled_tasks,
                include_provider_tombstones=include_provider_tombstones,
            ),
        )

    async def peek_agenda(
        self,
        start_at: str | date | datetime,
        end_at: str | date | datetime,
        calendar_ids: Sequence[int] | None = None,
        include_scheduled_tasks: bool = True,
        *,
        include_provider_tombstones: bool = False,
    ) -> CalendarViewResponse:
        """Read-only Agenda expansion that never creates ``tldw_chatbook_calendar.db``."""
        self._enforce("calendar.views.list.local")
        win_start_dt, win_end_dt = validate_query_window(start_at, end_at)
        sort_tz = win_start_dt.tzinfo or timezone.utc

        db_present = self._db is not None or self.is_memory_db
        if not db_present:
            try:
                db_present = bool(self.db_path.exists())
            except OSError:
                db_present = False

        if not db_present:
            items: list[CalendarViewItemResponse] = []
            warnings: list[str] = []
            if include_scheduled_tasks:
                try:
                    proj_items, proj_warnings = (
                        await self._load_local_scheduled_projections(
                            win_start_dt, win_end_dt
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - calendar view must stay resilient
                    warnings.append(f"Scheduled tasks unavailable: {exc}")
                else:
                    items.extend(proj_items)
                    for warning in proj_warnings:
                        if warning and warning not in warnings:
                            warnings.append(warning)
            items.sort(key=lambda item: _sort_key_for_view_item(item, sort_tz))
            return CalendarViewResponse(
                start_at=to_utc_iso(win_start_dt),
                end_at=to_utc_iso(win_end_dt),
                items=items,
                partial=bool(warnings),
                warnings=warnings,
            )

        db_filters = CalendarViewFilters(
            calendar_ids=calendar_ids,
            include_scheduled_tasks=False,
            include_provider_tombstones=include_provider_tombstones,
        )

        if self.is_memory_db:
            view_svc = CalendarViewService(
                db=self.db,
                scheduled_tasks_loader=None,
                author_user_id=self.author_user_id,
            )
            response = await view_svc.agenda(
                win_start_dt,
                win_end_dt,
                filters=db_filters,
            )
        else:
            def _read_db_agenda() -> CalendarViewResponse:
                db = self.db
                try:
                    view_svc = CalendarViewService(
                        db=db,
                        scheduled_tasks_loader=None,
                        author_user_id=self.author_user_id,
                    )
                    return asyncio.run(
                        view_svc.agenda(
                            win_start_dt,
                            win_end_dt,
                            filters=db_filters,
                        )
                    )
                finally:
                    db.close()

            response = await asyncio.to_thread(_read_db_agenda)

        items = list(response.items)
        warnings = list(response.warnings)
        partial = bool(response.partial)

        if include_scheduled_tasks:
            try:
                proj_items, proj_warnings = (
                    await self._load_local_scheduled_projections(
                        win_start_dt, win_end_dt
                    )
                )
            except Exception as exc:  # noqa: BLE001 - calendar view must stay resilient
                partial = True
                warning = f"Scheduled tasks unavailable: {exc}"
                if warning not in warnings:
                    warnings.append(warning)
            else:
                items.extend(proj_items)
                if proj_warnings:
                    partial = True
                    for warning in proj_warnings:
                        if warning and warning not in warnings:
                            warnings.append(warning)

        items.sort(key=lambda item: _sort_key_for_view_item(item, sort_tz))
        return CalendarViewResponse(
            start_at=response.start_at,
            end_at=response.end_at,
            items=items,
            partial=partial,
            warnings=warnings,
        )

    async def get_week(
        self,
        week_start: str | date | datetime,
        timezone: str = "UTC",
        calendar_ids: Sequence[int] | None = None,
        include_scheduled_tasks: bool = True,
        *,
        include_provider_tombstones: bool = False,
    ) -> CalendarViewResponse:
        """Expand the 7-day Week view starting at ``week_start`` in ``timezone``."""
        self._enforce("calendar.views.detail.local")
        view_svc = CalendarViewService(
            db=self.db,
            scheduled_tasks_loader=self._load_local_scheduled_projections,
            author_user_id=self.author_user_id,
        )
        return await view_svc.week(
            week_start,
            timezone=timezone,
            filters=CalendarViewFilters(
                calendar_ids=calendar_ids,
                include_scheduled_tasks=include_scheduled_tasks,
                include_provider_tombstones=include_provider_tombstones,
            ),
        )

    async def _load_local_scheduled_projections(
        self, window_start: datetime, window_end: datetime
    ) -> tuple[list[CalendarViewItemResponse], list[str]]:
        try:
            scheduling_service = self._get_scheduling_service()
        except Exception as exc:  # noqa: BLE001 - calendar view must stay resilient
            return ([], [f"Scheduled tasks unavailable: {exc}"])

        if scheduling_service is None:
            return ([], ["Local scheduled tasks service is unavailable"])

        items: list[CalendarViewItemResponse] = []
        warnings: list[str] = []
        seen_ids: set[str] = set()

        has_projection_attrs = any(
            hasattr(scheduling_service, attr)
            for attr in ("watchlist_projection", "briefing_projection", "dreams_projection")
        )

        # 1. Local reminders (and fallback projections for minimal test stubs)
        try:
            raw_tasks = await _maybe_await(
                scheduling_service.list_tasks(
                    owner_id=LOCAL_TENANT_ID,
                    include_projections=not has_projection_attrs,
                )
            )
        except Exception as exc:  # noqa: BLE001 - degrade to partial view
            warnings.append(f"Scheduled tasks unavailable: {exc}")
        else:
            self._append_projected_tasks(
                raw_tasks, window_start, window_end, items, warnings, seen_ids
            )

        # 1b. Read device-local projections directly so a server-scoped
        # SchedulingService.owner_id never stamps "server:*" onto local jobs.
        if has_projection_attrs:
            for attr_name, label in (
                ("watchlist_projection", "Watchlist"),
                ("briefing_projection", "Briefing"),
                ("dreams_projection", "Dreams"),
            ):
                projection = getattr(scheduling_service, attr_name, None)
                list_jobs = getattr(projection, "list_jobs", None)
                if not callable(list_jobs):
                    continue
                try:
                    raw_jobs = await _maybe_await(list_jobs(owner_id=LOCAL_TENANT_ID))
                except Exception as exc:  # noqa: BLE001 - degrade to partial view
                    warnings.append(f"{label} projections unavailable: {exc}")
                else:
                    self._append_projected_tasks(
                        raw_jobs, window_start, window_end, items, warnings, seen_ids
                    )

        # 2. Local automation definitions from scheduling_service.db
        sched_db = getattr(scheduling_service, "db", None)
        list_automations = getattr(sched_db, "list_automation_definitions", None)
        if callable(list_automations):
            try:
                raw_autos = await _maybe_await(
                    list_automations(owner_id=LOCAL_TENANT_ID)
                )
            except Exception as exc:  # noqa: BLE001 - degrade to partial view
                warnings.append(f"Scheduled automations unavailable: {exc}")
            else:
                for auto in raw_autos or ():
                    try:
                        projected = self._project_automation_row(
                            auto, window_start, window_end
                        )
                    except Exception as exc:  # noqa: BLE001 - isolate bad automation row
                        auto_id = _get_field(auto, "id", "unknown")
                        warnings.append(
                            f"Skipped invalid scheduled automation {auto_id}: {exc}"
                        )
                        continue
                    if projected is not None and projected.id not in seen_ids:
                        seen_ids.add(projected.id)
                        items.append(projected)

        return (items, warnings)

    def _append_projected_tasks(
        self,
        raw_tasks: Any,
        window_start: datetime,
        window_end: datetime,
        items: list[CalendarViewItemResponse],
        warnings: list[str],
        seen_ids: set[str],
    ) -> None:
        for task in raw_tasks or ():
            try:
                projected = self._project_task_row(task, window_start, window_end)
            except Exception as exc:  # noqa: BLE001 - isolate bad projection row
                task_id = _get_field(task, "id", "unknown")
                warnings.append(f"Skipped invalid scheduled task {task_id}: {exc}")
                continue
            if projected is not None and projected.id not in seen_ids:
                seen_ids.add(projected.id)
                items.append(projected)

    @staticmethod
    def _is_local_owner(owner_id: Any) -> bool:
        if owner_id is None:
            return True
        text = str(owner_id).strip()
        if text.startswith("server:"):
            return False
        return text == LOCAL_TENANT_ID

    def _project_task_row(
        self,
        task: Any,
        window_start: datetime,
        window_end: datetime,
    ) -> CalendarViewItemResponse | None:
        if not self._is_local_owner(_get_field(task, "owner_id", LOCAL_TENANT_ID)):
            return None
        if _get_field(task, "enabled", True) is False:
            return None
        if _normalize_status_str(_get_field(task, "transfer_state")) in _DORMANT_TRANSFER_STATES:
            return None

        status_str = _normalize_status_str(_get_field(task, "status"))
        last_status_str = _normalize_status_str(_get_field(task, "last_status"))
        if status_str in _INACTIVE_STATUSES or last_status_str in _INACTIVE_STATUSES:
            return None

        raw_next = _get_field(task, "next_run_at") or _get_field(task, "run_at")
        next_run_dt = _normalize_aware_datetime(raw_next)
        if next_run_dt is None or not timed_overlaps_window(
            next_run_dt, None, window_start, window_end
        ):
            return None

        task_id = str(_get_field(task, "id"))
        title = str(_get_field(task, "title") or f"Scheduled task {task_id}")
        tz_name = _get_field(task, "timezone")
        schedule_kind_raw = _get_field(task, "schedule_kind")
        schedule_kind = (
            str(getattr(schedule_kind_raw, "value", schedule_kind_raw))
            if schedule_kind_raw is not None
            else None
        )
        primitive = str(
            _get_field(task, "type")
            or _get_field(task, "primitive")
            or ("reminder" if schedule_kind is not None else "scheduled_task")
        )
        schedule_label = _get_field(task, "schedule_summary") or _format_schedule_summary(
            schedule_kind=schedule_kind,
            cron=_get_field(task, "cron"),
            run_at=_get_field(task, "run_at"),
        )
        last_run_at = _to_iso_str(_get_field(task, "last_run_at"))
        description = _get_field(task, "body") or _get_field(task, "description")

        metadata: dict[str, Any] = {
            "enabled": bool(_get_field(task, "enabled", True)),
            "timezone": tz_name or "UTC",
            "last_run_at": last_run_at,
            "primitive": primitive,
        }
        if schedule_kind is not None:
            metadata["schedule_kind"] = schedule_kind

        return CalendarViewItemResponse(
            id=f"projection:scheduled_task:{task_id}",
            title=title,
            kind="event",
            source_owner=CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
            start_at=_format_dt_in_tz(next_run_dt, tz_name),
            end_at=None,
            due_at=None,
            calendar_id=None,
            calendar_item_id=None,
            description=description,
            location=None,
            all_day=False,
            status="scheduled",
            local_tags=[],
            read_only_reason="linked_projection",
            recurrence_id=None,
            occurrence_index=None,
            link=CalendarViewLinkResponse(
                target_type="scheduled_task",
                target_id=task_id,
                label=schedule_label,
                url="/schedules",
                metadata={
                    "primitive": primitive,
                    "edit_mode": "managed",
                    "source_ref": task_id,
                },
            ),
            links=[],
            metadata=metadata,
        )

    def _project_automation_row(
        self,
        auto: Any,
        window_start: datetime,
        window_end: datetime,
    ) -> CalendarViewItemResponse | None:
        if not self._is_local_owner(_get_field(auto, "owner_id", LOCAL_TENANT_ID)):
            return None
        if _get_field(auto, "enabled", True) is False:
            return None
        if _get_field(auto, "archived_at") is not None:
            return None
        if _normalize_status_str(_get_field(auto, "transfer_state")) in _DORMANT_TRANSFER_STATES:
            return None

        lifecycle = _normalize_status_str(_get_field(auto, "lifecycle"))
        if lifecycle in _INACTIVE_STATUSES or (
            lifecycle and lifecycle not in _ACTIVE_AUTOMATION_LIFECYCLES
        ):
            return None

        status_str = _normalize_status_str(_get_field(auto, "status"))
        if status_str in _INACTIVE_STATUSES:
            return None

        schedule = _get_field(auto, "schedule")
        schedule_dict = dict(schedule) if isinstance(schedule, Mapping) else None
        next_run_dt = _normalize_aware_datetime(_get_field(auto, "next_run_at"))
        if next_run_dt is None and schedule_dict is not None:
            from tldw_chatbook.Scheduling.schedule_compute import compute_next_run_at

            win_start_utc = window_start.astimezone(timezone.utc)
            anchor_now = max(
                datetime.now(timezone.utc),
                win_start_utc - timedelta(microseconds=1),
            )
            next_run_dt = compute_next_run_at(schedule_dict, now=anchor_now)
            if next_run_dt is None and schedule_dict.get("kind") == "one_time":
                next_run_dt = compute_next_run_at(
                    schedule_dict, now=win_start_utc - timedelta(microseconds=1)
                )

        if next_run_dt is None or not timed_overlaps_window(
            next_run_dt, None, window_start, window_end
        ):
            return None

        auto_id = str(_get_field(auto, "id"))
        title = str(
            _get_field(auto, "name")
            or _get_field(auto, "title")
            or f"Automation {auto_id}"
        )
        tz_name = (
            schedule_dict.get("timezone")
            if schedule_dict is not None
            else None
        ) or _get_field(auto, "timezone")
        schedule_label = _format_schedule_summary(schedule=schedule_dict)
        last_run_at = _to_iso_str(_get_field(auto, "last_run_at"))

        return CalendarViewItemResponse(
            id=f"projection:scheduled_task:{auto_id}",
            title=title,
            kind="event",
            source_owner=CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
            start_at=_format_dt_in_tz(next_run_dt, tz_name),
            end_at=None,
            due_at=None,
            calendar_id=None,
            calendar_item_id=None,
            description=_get_field(auto, "description"),
            location=None,
            all_day=False,
            status="scheduled",
            local_tags=[],
            read_only_reason="linked_projection",
            recurrence_id=None,
            occurrence_index=None,
            link=CalendarViewLinkResponse(
                target_type="scheduled_task",
                target_id=auto_id,
                label=schedule_label,
                url="/schedules",
                metadata={
                    "primitive": "automation",
                    "edit_mode": "managed",
                    "source_ref": auto_id,
                },
            ),
            links=[],
            metadata={
                "enabled": True,
                "timezone": tz_name or "UTC",
                "last_run_at": last_run_at,
                "primitive": "automation",
                "lifecycle": lifecycle or "configured",
            },
        )

    # ------------------------------------------------------------------
    # Annotations, Local Tags & Links (allowed on provider items too)
    # ------------------------------------------------------------------

    async def list_annotations(self, item_id: int) -> CalendarAnnotationListResponse:
        """List authored annotations for a calendar item."""
        self._enforce("calendar.annotations.list.local")
        rows = self.db.list_annotations(item_id, include_tag_overlays=False)
        items = [_annotation_row_to_response(row) for row in rows]
        return CalendarAnnotationListResponse(items=items, total=len(items))

    async def create_annotation(
        self,
        item_id: int,
        payload: CalendarAnnotationCreateRequest | Mapping[str, Any],
    ) -> CalendarAnnotationResponse:
        """Create an authored annotation on a local or provider-owned calendar item."""
        self._enforce("calendar.annotations.create.local")
        req = _coerce_model(payload, CalendarAnnotationCreateRequest)
        row = self.db.create_annotation(
            item_id,
            author_user_id=self.author_user_id,
            body=req.body,
            tags=req.tags,
        )
        return _annotation_row_to_response(row)

    async def update_local_tags(
        self,
        item_id: int,
        payload: CalendarLocalTagsUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        """Update actor-local tags on any calendar item via empty-body overlay atomically."""
        self._enforce("calendar.local_tags.update.local")
        req = _coerce_model(payload, CalendarLocalTagsUpdateRequest)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            item = self.db.get_item_in_tx(conn, item_id)
            self.db.set_actor_local_tags_in_tx(
                conn,
                item_id,
                self.author_user_id,
                req.tags,
                timestamp=now,
            )
            if (
                not item.provider_owned
                and item.source_owner == CALENDAR_SOURCE_OWNER_TLDW
            ):
                item = self.db.update_item_in_tx(
                    conn,
                    item_id,
                    {"local_tags": list(req.tags)},
                    timestamp=now,
                )
            return self._item_row_to_response_in_tx(conn, item)

    async def list_links(self, item_id: int) -> CalendarLinkListResponse:
        """List cross-feature links attached to a calendar item."""
        self._enforce("calendar.links.list.local")
        rows = self.db.list_links(item_id)
        items = [_link_row_to_response(row) for row in rows]
        return CalendarLinkListResponse(items=items, total=len(items))

    async def create_link(
        self,
        item_id: int,
        payload: CalendarLinkCreateRequest | Mapping[str, Any],
    ) -> CalendarLinkResponse:
        """Attach a link to a local or provider-owned calendar item."""
        self._enforce("calendar.links.create.local")
        req = _coerce_model(payload, CalendarLinkCreateRequest)
        row = self.db.create_link(
            item_id,
            target_type=req.target_type,
            target_id=req.target_id,
            label=req.label,
            url=req.url,
            metadata=req.metadata,
        )
        return _link_row_to_response(row)

    async def delete_link(
        self, item_id: int, link_id: int
    ) -> CalendarLinkDeleteResponse:
        """Delete a cross-feature link from a calendar item."""
        self._enforce("calendar.links.delete.local")
        removed = self.db.delete_link(item_id, link_id)
        return CalendarLinkDeleteResponse(removed=removed)

    # ------------------------------------------------------------------
    # Reminder Handoff
    # ------------------------------------------------------------------

    async def create_reminder(
        self, payload: CalendarReminderCreateRequest | Mapping[str, Any]
    ) -> CalendarReminderResponse:
        """Create a linked local reminder in ``SchedulingService`` for a calendar item."""
        self._enforce("calendar.reminders.create.local")
        req = _coerce_model(payload, CalendarReminderCreateRequest)
        item = self.db.get_item(req.calendar_item_id)

        if req.timezone is not None:
            validate_timezone_name(req.timezone)
        if req.run_at is not None:
            parsed_run_at, is_date_only = parse_temporal_value(req.run_at)
            if is_date_only or not isinstance(parsed_run_at, datetime):
                raise CalendarValidationError(
                    "Reminder run_at must be an ISO-8601 datetime timestamp"
                )
        if req.cron is not None:
            from croniter import croniter

            if not croniter.is_valid(req.cron):
                raise CalendarValidationError(f"Invalid reminder cron expression: {req.cron}")

        try:
            scheduling_service = self._get_scheduling_service()
        except Exception as exc:
            raise CalendarError(f"Local scheduling service unavailable: {exc}") from exc
        if scheduling_service is None:
            raise CalendarError("Local scheduling service is unavailable")

        reminder_payload = req.model_dump(
            exclude={"calendar_item_id"},
            exclude_none=True,
        )
        reminder_payload["link_type"] = "calendar_item"
        reminder_payload["link_id"] = str(item.id)

        try:
            created = await _maybe_await(
                scheduling_service.create_reminder(
                    reminder_payload, owner_id=LOCAL_TENANT_ID
                )
            )
        except CalendarError:
            raise
        except (ValidationError, ValueError) as exc:
            raise CalendarValidationError(f"Invalid reminder payload: {exc}") from exc
        except Exception as exc:
            raise CalendarError(f"Failed to create linked reminder: {exc}") from exc

        next_run_iso = _to_iso_str(_get_field(created, "next_run_at"))
        last_run_iso = _to_iso_str(_get_field(created, "last_run_at"))
        raw_status = _get_field(created, "status") or _get_field(created, "last_status")
        enabled = bool(_get_field(created, "enabled", req.enabled))
        status_str = (
            str(getattr(raw_status, "value", raw_status))
            if raw_status is not None
            else ("scheduled" if enabled else "disabled")
        )
        task_id = str(_get_field(created, "id"))
        scheduled_task = CalendarScheduledTaskResponse(
            id=task_id,
            title=str(_get_field(created, "title", req.title)),
            primitive="reminder",
            description=_get_field(created, "body", req.body),
            enabled=enabled,
            next_run_at=next_run_iso,
            last_run_at=last_run_iso,
            timezone=_get_field(created, "timezone", req.timezone),
            status=status_str,
            schedule_summary=_format_schedule_summary(
                schedule_kind=req.schedule_kind,
                cron=req.cron,
                run_at=req.run_at,
            ),
            manage_url="/schedules",
        )
        projection = CalendarReminderProjectionResponse(
            link_id=str(item.id),
            next_run_at=next_run_iso,
        )
        return CalendarReminderResponse(
            calendar_item_id=item.id,
            scheduled_task=scheduled_task,
            projection=projection,
        )

    # ------------------------------------------------------------------
    # External CalDAV Accounts, Bindings & Sync (lazy-loaded)
    # ------------------------------------------------------------------

    def _get_caldav_sync_service(self) -> Any:
        sync = self._caldav_sync
        if sync is not None:
            return sync
        with self._caldav_sync_lock:
            if self._caldav_sync is None:
                from tldw_chatbook.Calendar_Interop.local_caldav_sync import (
                    LocalCalDavSyncService,
                )

                self._caldav_sync = LocalCalDavSyncService(
                    lambda: self.db,
                    credential_store=self._caldav_credential_store,
                    http_client_factory=self._caldav_http_client_factory,
                    resolver=self._caldav_resolver,
                    user_id=self.author_user_id,
                )
            return self._caldav_sync

    async def list_external_calendar_accounts(self) -> Any:
        """List local external CalDAV accounts."""
        self._enforce("calendar.external_accounts.list.local")
        return await self._get_caldav_sync_service().list_external_calendar_accounts()

    async def create_external_calendar_account(
        self, payload: BaseModel | Mapping[str, Any]
    ) -> Any:
        """Create a local external CalDAV account with keyring-backed secret storage."""
        self._enforce("calendar.external_accounts.create.local")
        return await self._get_caldav_sync_service().create_external_calendar_account(
            payload
        )

    async def update_external_calendar_account_credentials(
        self,
        account_id: int,
        payload: BaseModel | Mapping[str, Any],
        *,
        verify: bool = False,
    ) -> Any:
        """Update or rotate credentials for a local external CalDAV account."""
        self._enforce("calendar.external_accounts.update.local")
        return await self._get_caldav_sync_service().update_external_calendar_account_credentials(
            account_id, payload, verify=verify
        )

    async def verify_external_calendar_account(
        self,
        account_id: int,
        payload: BaseModel | Mapping[str, Any] | None = None,
    ) -> Any:
        """Verify connectivity and auth for a local external CalDAV account."""
        self._enforce("calendar.external_accounts.launch.local")
        return await self._get_caldav_sync_service().verify_external_calendar_account(
            account_id, payload
        )

    async def discover_external_calendars(self, account_id: int) -> Any:
        """Discover VEVENT-capable remote calendars for a local CalDAV account."""
        self._enforce("calendar.external_accounts.launch.local")
        return await self._get_caldav_sync_service().discover_external_calendars(
            account_id
        )

    async def revoke_external_calendar_account(self, account_id: int) -> Any:
        """Revoke a local external CalDAV account and delete its keyring secret."""
        self._enforce("calendar.external_accounts.launch.local")
        return await self._get_caldav_sync_service().revoke_external_calendar_account(
            account_id
        )

    async def delete_external_calendar_account(self, account_id: int) -> Any:
        """Delete a local external CalDAV account, its secret, and its bindings."""
        self._enforce("calendar.external_accounts.delete.local")
        return await self._get_caldav_sync_service().delete_external_calendar_account(
            account_id
        )

    async def create_external_calendar_binding(
        self, payload: BaseModel | Mapping[str, Any]
    ) -> Any:
        """Bind a discovered remote CalDAV calendar to a local calendar."""
        self._enforce("calendar.external_bindings.create.local")
        return await self._get_caldav_sync_service().create_external_calendar_binding(
            payload
        )

    async def list_external_calendar_bindings(
        self,
        account_id: int | None = None,
        *,
        calendar_id: int | None = None,
    ) -> Any:
        """List local external CalDAV bindings."""
        self._enforce("calendar.external_bindings.list.local")
        return await self._get_caldav_sync_service().list_external_calendar_bindings(
            account_id, calendar_id=calendar_id
        )

    async def update_external_calendar_binding(
        self,
        binding_id: int,
        payload: BaseModel | Mapping[str, Any],
    ) -> Any:
        """Update settings for a local external CalDAV binding."""
        self._enforce("calendar.external_bindings.update.local")
        return await self._get_caldav_sync_service().update_external_calendar_binding(
            binding_id, payload
        )

    async def enable_external_calendar_binding(self, binding_id: int) -> Any:
        """Enable syncing for a local external CalDAV binding."""
        self._enforce("calendar.external_bindings.update.local")
        return await self._get_caldav_sync_service().enable_external_calendar_binding(
            binding_id
        )

    async def disable_external_calendar_binding(self, binding_id: int) -> Any:
        """Disable syncing for a local external CalDAV binding."""
        self._enforce("calendar.external_bindings.update.local")
        return await self._get_caldav_sync_service().disable_external_calendar_binding(
            binding_id
        )

    async def delete_external_calendar_binding(self, binding_id: int) -> Any:
        """Soft-delete a local external CalDAV binding."""
        self._enforce("calendar.external_bindings.delete.local")
        return await self._get_caldav_sync_service().delete_external_calendar_binding(
            binding_id
        )

    async def get_external_calendar_binding_sync_status(self, binding_id: int) -> Any:
        """Return sync status metadata for a local external CalDAV binding."""
        self._enforce("calendar.external_sync.detail.local")
        return await self._get_caldav_sync_service().get_external_calendar_binding_sync_status(
            binding_id
        )

    async def list_external_calendar_binding_sync_events(
        self,
        binding_id: int,
        *,
        limit: int | None = 50,
        offset: int | None = 0,
    ) -> Any:
        """List recent sync events for a local external CalDAV binding."""
        self._enforce("calendar.external_sync.list.local")
        return await self._get_caldav_sync_service().list_external_calendar_binding_sync_events(
            binding_id, limit=limit, offset=offset
        )

    async def trigger_external_calendar_sync(
        self,
        binding_id: int,
        payload: BaseModel | Mapping[str, Any] | None = None,
    ) -> Any:
        """Run a read-only CalDAV import sync for one local binding."""
        self._enforce("calendar.external_sync.launch.local")
        return await self._get_caldav_sync_service().trigger_external_calendar_sync(
            binding_id, payload
        )

    def sync_due_external_bindings(
        self, reason: str = "auto_sync_on_open"
    ) -> list[Any]:
        """Synchronize all overdue enabled local CalDAV bindings sequentially."""
        self._enforce("calendar.external_sync.launch.local")
        return self._get_caldav_sync_service().sync_due_external_bindings(reason=reason)
