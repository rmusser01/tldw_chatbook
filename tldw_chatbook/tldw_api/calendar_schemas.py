"""Pydantic schemas for the tldw_server /api/v1/calendar surface (PR #3019 parity)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tldw_chatbook.Calendar_Interop.constants import (
    CALENDAR_SOURCE_OWNER_LINKED_PROJECTION,
    DEFAULT_SYNC_INTERVAL_MINUTES,
    MAX_SYNC_INTERVAL_MINUTES,
)
from tldw_chatbook.tldw_api.notifications_reminders_schemas import (
    ReminderTaskCreateRequest,
)

CalendarItemKind = Literal["event", "todo"]
CalendarRole = Literal["owner", "editor", "commenter", "viewer"]
CalendarPrincipalType = Literal["user", "org_role"]
CalendarSourceOwner = Literal["tldw", "provider", "linked_projection"]


def _validate_iso_temporal(value: str) -> None:
    try:
        if "T" in value or "t" in value or " " in value:
            datetime.fromisoformat(value)
        else:
            date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date or timestamp: {value}") from exc


class CalendarCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = None
    color: str | None = Field(default=None, max_length=64)
    timezone: str = Field(default="UTC", min_length=1, max_length=128)
    org_id: int | None = None
    visibility: str = Field(default="private", min_length=1, max_length=64)
    default_reminder_policy: dict[str, Any] | None = None
    rbac_policy_ref: str | None = None

    @model_validator(mode="after")
    def _validate_timezone(self) -> CalendarCreateRequest:
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarResponse(BaseModel):
    id: int
    tenant_id: str
    owner_user_id: int
    org_id: int | None = None
    name: str
    description: str | None = None
    color: str | None = None
    timezone: str
    visibility: str
    default_reminder_policy: dict[str, Any] | None = None
    rbac_policy_ref: str | None = None
    archived_at: str | None = None
    created_at: str
    updated_at: str


class CalendarListResponse(BaseModel):
    items: list[CalendarResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarMembershipCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    principal_type: CalendarPrincipalType
    principal_id: str = Field(..., min_length=1, max_length=200)
    role: CalendarRole


class CalendarMembershipResponse(BaseModel):
    id: int
    calendar_id: int
    principal_type: str
    principal_id: str
    role: str
    created_at: str
    updated_at: str


class CalendarMembershipListResponse(BaseModel):
    items: list[CalendarMembershipResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarMembershipDeleteResponse(BaseModel):
    removed: int = Field(..., ge=0)


class CalendarRecurrenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rrule: str | None = None
    rdate: list[str] | None = None
    exdate: list[str] | None = None
    timezone: str | None = None

    @model_validator(mode="after")
    def _validate_fields(self) -> CalendarRecurrenceRequest:
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported recurrence timezone: {self.timezone}") from exc
        for raw in [*(self.rdate or []), *(self.exdate or [])]:
            _validate_iso_temporal(raw)
        return self


class CalendarRecurrenceResponse(BaseModel):
    id: int
    calendar_item_id: int
    rrule: str | None = None
    rdate: list[str] | None = None
    exdate: list[str] | None = None
    timezone: str | None = None
    created_at: str
    updated_at: str


class CalendarItemCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calendar_id: int
    kind: CalendarItemKind
    title: str = Field(..., min_length=1, max_length=500)
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool = False
    status: str = Field(default="confirmed", min_length=1, max_length=64)
    local_tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    recurrence: CalendarRecurrenceRequest | None = None

    @model_validator(mode="after")
    def _validate_item_time(self) -> CalendarItemCreateRequest:
        if self.kind == "event" and not self.start_at:
            raise ValueError("Calendar events require start_at")
        if self.kind == "todo" and not (self.start_at or self.due_at):
            raise ValueError("Calendar todos require due_at or start_at")
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarItemUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: CalendarItemKind | None = None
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
    metadata: dict[str, Any] | None = None
    recurrence: CalendarRecurrenceRequest | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> CalendarItemUpdateRequest:
        for name in ("kind", "title", "all_day", "status"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"Calendar {name} cannot be null")
        if self.timezone:
            try:
                ZoneInfo(self.timezone)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unsupported calendar timezone: {self.timezone}") from exc
        return self


class CalendarItemDeleteResponse(BaseModel):
    deleted: bool


class CalendarItemResponse(BaseModel):
    id: int
    calendar_id: int
    kind: str
    source_owner: CalendarSourceOwner | str
    provider_owned: bool
    title: str
    description: str | None = None
    location: str | None = None
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    timezone: str | None = None
    all_day: bool
    status: str
    local_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    external_binding_id: int | None = None
    source_uid: str | None = None
    source_etag: str | None = None
    source_ctag: str | None = None
    source_updated_at: str | None = None
    copied_from_item_id: int | None = None
    linked_projection_type: str | None = None
    linked_projection_id: str | None = None
    deleted_at: str | None = None
    remote_deleted_at: str | None = None
    created_at: str
    updated_at: str
    recurrence: CalendarRecurrenceResponse | None = None


class CalendarAnnotationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: str = Field(..., min_length=1)
    tags: list[str] | None = None


class CalendarLocalTagsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)


class CalendarAnnotationResponse(BaseModel):
    id: int
    calendar_item_id: int
    author_user_id: int
    body: str
    tags: list[str] = Field(default_factory=list)
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class CalendarAnnotationListResponse(BaseModel):
    items: list[CalendarAnnotationResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarLinkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_type: str = Field(..., min_length=1, max_length=100)
    target_id: str = Field(..., min_length=1, max_length=300)
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] | None = None


class CalendarLinkResponse(BaseModel):
    id: int
    calendar_item_id: int
    target_type: str
    target_id: str
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class CalendarLinkListResponse(BaseModel):
    items: list[CalendarLinkResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarLinkDeleteResponse(BaseModel):
    removed: int = Field(..., ge=0)


class CalendarItemCopyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_calendar_id: int | None = None
    title: str | None = Field(default=None, min_length=1, max_length=500)


class CalendarViewLinkResponse(BaseModel):
    target_type: str
    target_id: str
    label: str | None = None
    url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalendarViewItemResponse(BaseModel):
    id: str
    title: str
    kind: CalendarItemKind | str
    source_owner: str
    start_at: str | None = None
    end_at: str | None = None
    due_at: str | None = None
    calendar_id: int | None = None
    calendar_item_id: int | None = None
    description: str | None = None
    location: str | None = None
    all_day: bool = False
    status: str | None = None
    local_tags: list[str] = Field(default_factory=list)
    read_only_reason: str | None = None
    recurrence_id: int | None = None
    occurrence_index: int | None = None
    link: CalendarViewLinkResponse | None = None
    links: list[CalendarLinkResponse] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalendarViewResponse(BaseModel):
    start_at: str
    end_at: str
    items: list[CalendarViewItemResponse] = Field(default_factory=list)
    partial: bool = False
    warnings: list[str] = Field(default_factory=list)


class CalendarReminderCreateRequest(ReminderTaskCreateRequest):
    calendar_item_id: int


class CalendarScheduledTaskResponse(BaseModel):
    """Forward-compatible mirror of tldw_server's control-plane ScheduledTask."""

    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    primitive: str | None = None
    description: str | None = None
    enabled: bool = True
    next_run_at: str | None = None
    last_run_at: str | None = None
    timezone: str | None = None
    status: str | None = None
    schedule_summary: str | None = None
    manage_url: str | None = None


class CalendarReminderProjectionResponse(BaseModel):
    source_owner: Literal["linked_projection"] = CALENDAR_SOURCE_OWNER_LINKED_PROJECTION
    link_type: Literal["calendar_item"] = "calendar_item"
    link_id: str
    next_run_at: str | None = None


class CalendarReminderResponse(BaseModel):
    calendar_item_id: int
    scheduled_task: CalendarScheduledTaskResponse
    projection: CalendarReminderProjectionResponse


class ExternalCalendarAccountCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1, max_length=100)
    display_name: str = Field(..., min_length=1, max_length=200)
    server_url: str | None = Field(default=None, max_length=2048)
    username: str | None = Field(default=None, max_length=500)
    password: str | None = Field(default=None, max_length=2000)
    token: str | None = Field(default=None, max_length=4000)
    secret_ref: str | None = None
    account_metadata: dict[str, Any] | None = None
    verify_before_create: bool = False


class CalDavAccountVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server_url: str | None = Field(default=None, max_length=2048)
    username: str | None = Field(default=None, max_length=500)
    password: str | None = Field(default=None, max_length=2000)
    token: str | None = Field(default=None, max_length=4000)


class CalDavAccountVerifyResponse(BaseModel):
    account_id: int
    verified: bool
    status: str | None = None
    error: str | None = None


class CalDavAccountMutationResponse(BaseModel):
    revoked: bool | None = None
    deleted: bool | None = None


class ExternalCalendarAccountResponse(BaseModel):
    id: int
    tenant_id: str
    user_id: int
    provider: str
    display_name: str
    account_metadata: dict[str, Any] | None = None
    status: str
    revoked_at: str | None = None
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class ExternalCalendarAccountListResponse(BaseModel):
    items: list[ExternalCalendarAccountResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class ExternalCalendarDiscoveryItem(BaseModel):
    remote_calendar_id: str
    remote_display_name: str | None = None
    provider_capabilities: dict[str, Any] | None = None


class ExternalCalendarDiscoveryResponse(BaseModel):
    items: list[ExternalCalendarDiscoveryItem] = Field(default_factory=list)


class ExternalCalendarBindingCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    account_id: int
    calendar_id: int
    remote_calendar_id: str = Field(..., min_length=1, max_length=500)
    remote_display_name: str | None = None
    sync_enabled: bool = True
    sync_interval_minutes: int | None = Field(
        default=DEFAULT_SYNC_INTERVAL_MINUTES, ge=1, le=MAX_SYNC_INTERVAL_MINUTES
    )
    lookback_days: int = Field(default=90, ge=0, le=3700)
    lookahead_days: int = Field(default=365, ge=0, le=3700)
    provider_capabilities: dict[str, Any] | None = None


class ExternalCalendarBindingUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_enabled: bool | None = None
    sync_interval_minutes: int | None = Field(
        default=None, ge=1, le=MAX_SYNC_INTERVAL_MINUTES
    )
    lookback_days: int | None = Field(default=None, ge=0, le=3700)
    lookahead_days: int | None = Field(default=None, ge=0, le=3700)
    provider_capabilities: dict[str, Any] | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> ExternalCalendarBindingUpdateRequest:
        for name in ("sync_enabled", "lookback_days", "lookahead_days"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"Calendar binding {name} cannot be null")
        return self


class ExternalCalendarBindingResponse(BaseModel):
    id: int
    account_id: int
    calendar_id: int
    remote_calendar_id: str
    remote_display_name: str | None = None
    sync_enabled: bool
    sync_interval_minutes: int | None = None
    lookback_days: int
    lookahead_days: int
    provider_capabilities: dict[str, Any] | None = None
    sync_cursor: str | None = None
    last_sync_at: str | None = None
    next_scan_at: str | None = None
    last_error: str | None = None
    disabled_at: str | None = None
    deleted_at: str | None = None
    created_at: str
    updated_at: str


class ExternalCalendarBindingListResponse(BaseModel):
    items: list[ExternalCalendarBindingResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarSyncEventResponse(BaseModel):
    id: int
    binding_id: int | None = None
    account_id: int | None = None
    event_type: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    items_seen: int
    items_upserted: int
    items_tombstoned: int
    error_message: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str


class CalendarSyncEventListResponse(BaseModel):
    items: list[CalendarSyncEventResponse] = Field(default_factory=list)
    total: int = Field(..., ge=0)


class CalendarSyncTriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="manual", min_length=1, max_length=64)
    window_start: str | None = Field(default=None, min_length=1, max_length=64)
    window_end: str | None = Field(default=None, min_length=1, max_length=64)


class CalendarSyncTriggerResponse(BaseModel):
    binding_id: int
    queued: bool = False
    status: str
    job_id: int | None = None
    idempotency_key: str | None = None
