"""33-endpoint /api/v1/calendar client mixin for ``TLDWAPIClient`` (PR #3019 parity).

Follows ADR-097 boot-budget discipline: ``calendar_schemas`` is imported under
``if TYPE_CHECKING:`` and lazily inside each method so importing
``TLDWAPIClient`` never eagerly imports the Calendar Pydantic schema module.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from .exceptions import APIRequestError

if TYPE_CHECKING:
    from .calendar_schemas import (
        CalDavAccountMutationResponse,
        CalDavAccountVerifyRequest,
        CalDavAccountVerifyResponse,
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
        CalendarMembershipCreateRequest,
        CalendarMembershipDeleteResponse,
        CalendarMembershipListResponse,
        CalendarMembershipResponse,
        CalendarPrincipalType,
        CalendarReminderCreateRequest,
        CalendarReminderResponse,
        CalendarResponse,
        CalendarSyncEventListResponse,
        CalendarSyncTriggerRequest,
        CalendarSyncTriggerResponse,
        CalendarViewResponse,
        ExternalCalendarAccountCreateRequest,
        ExternalCalendarAccountListResponse,
        ExternalCalendarAccountResponse,
        ExternalCalendarBindingCreateRequest,
        ExternalCalendarBindingListResponse,
        ExternalCalendarBindingResponse,
        ExternalCalendarBindingUpdateRequest,
        ExternalCalendarDiscoveryResponse,
    )


def _validate_calendar_int_id(value: Any, field_name: str) -> int:
    """Validate a positive integer URL path or query identifier."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise APIRequestError(f"{field_name} must be a positive integer")
    return value


def _quote_calendar_path_segment(value: Any, field_name: str) -> str:
    """Validate and percent-encode a string URL path segment safely."""
    if not isinstance(value, str):
        raise APIRequestError(f"{field_name} must be text")
    normalized = value.strip()
    if not normalized or normalized in {".", ".."}:
        raise APIRequestError(f"{field_name} must be a non-empty path segment")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in normalized):
        raise APIRequestError(f"{field_name} contains invalid control characters")
    if len(normalized.encode("utf-8")) > 1024:
        raise APIRequestError(f"{field_name} is too long")
    return quote(normalized, safe="")


def _temporal_param(value: str | date | datetime) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _coerce_calendar_payload(request_data: Any, model_cls: type[Any]) -> Any:
    if isinstance(request_data, model_cls):
        return request_data
    if isinstance(request_data, Mapping):
        return model_cls.model_validate(dict(request_data))
    raise APIRequestError(
        f"Expected {model_cls.__name__} or mapping, got {type(request_data).__name__}"
    )


def _build_view_query_params(
    base_params: list[tuple[str, str]],
    *,
    calendar_ids: Sequence[int] | None,
    include_scheduled_tasks: bool,
    include_provider_tombstones: bool,
) -> list[tuple[str, str]]:
    params = list(base_params)
    params.append(
        ("include_scheduled_tasks", "true" if include_scheduled_tasks else "false")
    )
    if include_provider_tombstones:
        params.append(("include_provider_tombstones", "true"))
    if calendar_ids is not None:
        if isinstance(calendar_ids, (str, bytes)):
            raise APIRequestError("calendar_ids must be a sequence of positive integers")
        for cid in calendar_ids:
            params.append(
                ("calendar_ids", str(_validate_calendar_int_id(cid, "calendar_id")))
            )
    return params


class CalendarClientMixin:
    """Mixin implementing the 33 ``/api/v1/calendar/*`` client endpoints."""

    if TYPE_CHECKING:

        async def _request(
            self,
            method: str,
            endpoint: str,
            data: dict[str, Any] | None = None,
            files: list[tuple[Any, ...]] | None = None,
            json_data: dict[str, Any] | list[Any] | None = None,
            params: Any = None,
            headers: dict[str, str] | None = None,
        ) -> Any: ...

    # ------------------------------------------------------------------
    # Calendars & Memberships (5 endpoints)
    # ------------------------------------------------------------------

    async def create_calendar(
        self, request_data: CalendarCreateRequest | Mapping[str, Any]
    ) -> CalendarResponse:
        from . import calendar_schemas as _schemas

        req = _coerce_calendar_payload(request_data, _schemas.CalendarCreateRequest)
        response = await self._request(
            "POST",
            "/api/v1/calendar/calendars",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarResponse.model_validate(response)

    async def list_calendars(
        self, *, include_archived: bool = False
    ) -> CalendarListResponse:
        from . import calendar_schemas as _schemas

        response = await self._request(
            "GET",
            "/api/v1/calendar/calendars",
            params={"include_archived": include_archived},
        )
        return _schemas.CalendarListResponse.model_validate(response)

    async def add_calendar_membership(
        self,
        calendar_id: int,
        request_data: CalendarMembershipCreateRequest | Mapping[str, Any],
    ) -> CalendarMembershipResponse:
        from . import calendar_schemas as _schemas

        cal_id = _validate_calendar_int_id(calendar_id, "calendar_id")
        req = _coerce_calendar_payload(
            request_data, _schemas.CalendarMembershipCreateRequest
        )
        response = await self._request(
            "POST",
            f"/api/v1/calendar/calendars/{cal_id}/memberships",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarMembershipResponse.model_validate(response)

    async def list_calendar_memberships(
        self, calendar_id: int
    ) -> CalendarMembershipListResponse:
        from . import calendar_schemas as _schemas

        cal_id = _validate_calendar_int_id(calendar_id, "calendar_id")
        response = await self._request(
            "GET", f"/api/v1/calendar/calendars/{cal_id}/memberships"
        )
        return _schemas.CalendarMembershipListResponse.model_validate(response)

    async def remove_calendar_membership(
        self,
        calendar_id: int,
        principal_type: CalendarPrincipalType | str,
        principal_id: str,
    ) -> CalendarMembershipDeleteResponse:
        from . import calendar_schemas as _schemas

        cal_id = _validate_calendar_int_id(calendar_id, "calendar_id")
        ptype = _quote_calendar_path_segment(principal_type, "principal_type")
        pid = _quote_calendar_path_segment(principal_id, "principal_id")
        response = await self._request(
            "DELETE",
            f"/api/v1/calendar/calendars/{cal_id}/memberships/{ptype}/{pid}",
        )
        return _schemas.CalendarMembershipDeleteResponse.model_validate(response)

    # ------------------------------------------------------------------
    # Items & Views (5 endpoints)
    # ------------------------------------------------------------------

    async def create_calendar_item(
        self, request_data: CalendarItemCreateRequest | Mapping[str, Any]
    ) -> CalendarItemResponse:
        from . import calendar_schemas as _schemas

        req = _coerce_calendar_payload(request_data, _schemas.CalendarItemCreateRequest)
        response = await self._request(
            "POST",
            "/api/v1/calendar/items",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarItemResponse.model_validate(response)

    async def update_calendar_item(
        self,
        item_id: int,
        request_data: CalendarItemUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        req = _coerce_calendar_payload(request_data, _schemas.CalendarItemUpdateRequest)
        response = await self._request(
            "PATCH",
            f"/api/v1/calendar/items/{validated_item_id}",
            json_data=req.model_dump(exclude_unset=True, mode="json"),
        )
        return _schemas.CalendarItemResponse.model_validate(response)

    async def delete_calendar_item(self, item_id: int) -> CalendarItemDeleteResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        response = await self._request(
            "DELETE", f"/api/v1/calendar/items/{validated_item_id}"
        )
        return _schemas.CalendarItemDeleteResponse.model_validate(response)

    async def get_calendar_agenda(
        self,
        start_at: str | date | datetime,
        end_at: str | date | datetime,
        calendar_ids: Sequence[int] | None = None,
        include_scheduled_tasks: bool = True,
        *,
        include_provider_tombstones: bool = False,
    ) -> CalendarViewResponse:
        from . import calendar_schemas as _schemas

        params = _build_view_query_params(
            [
                ("start_at", _temporal_param(start_at)),
                ("end_at", _temporal_param(end_at)),
            ],
            calendar_ids=calendar_ids,
            include_scheduled_tasks=include_scheduled_tasks,
            include_provider_tombstones=include_provider_tombstones,
        )
        response = await self._request(
            "GET", "/api/v1/calendar/views/agenda", params=params
        )
        return _schemas.CalendarViewResponse.model_validate(response)

    async def get_calendar_week(
        self,
        week_start: str | date | datetime,
        timezone: str = "UTC",
        calendar_ids: Sequence[int] | None = None,
        include_scheduled_tasks: bool = True,
        *,
        include_provider_tombstones: bool = False,
    ) -> CalendarViewResponse:
        from . import calendar_schemas as _schemas

        params = _build_view_query_params(
            [
                ("week_start", _temporal_param(week_start)),
                ("timezone", str(timezone)),
            ],
            calendar_ids=calendar_ids,
            include_scheduled_tasks=include_scheduled_tasks,
            include_provider_tombstones=include_provider_tombstones,
        )
        response = await self._request(
            "GET", "/api/v1/calendar/views/week", params=params
        )
        return _schemas.CalendarViewResponse.model_validate(response)

    # ------------------------------------------------------------------
    # Annotations, Local Tags, Links, Copy, Reminders (8 endpoints)
    # ------------------------------------------------------------------

    async def list_calendar_annotations(
        self, item_id: int
    ) -> CalendarAnnotationListResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        response = await self._request(
            "GET", f"/api/v1/calendar/items/{validated_item_id}/annotations"
        )
        return _schemas.CalendarAnnotationListResponse.model_validate(response)

    async def create_calendar_annotation(
        self,
        item_id: int,
        request_data: CalendarAnnotationCreateRequest | Mapping[str, Any],
    ) -> CalendarAnnotationResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        req = _coerce_calendar_payload(
            request_data, _schemas.CalendarAnnotationCreateRequest
        )
        response = await self._request(
            "POST",
            f"/api/v1/calendar/items/{validated_item_id}/annotations",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarAnnotationResponse.model_validate(response)

    async def update_calendar_local_tags(
        self,
        item_id: int,
        request_data: CalendarLocalTagsUpdateRequest | Mapping[str, Any],
    ) -> CalendarItemResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        req = _coerce_calendar_payload(
            request_data, _schemas.CalendarLocalTagsUpdateRequest
        )
        response = await self._request(
            "PUT",
            f"/api/v1/calendar/items/{validated_item_id}/local-tags",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarItemResponse.model_validate(response)

    async def create_calendar_link(
        self,
        item_id: int,
        request_data: CalendarLinkCreateRequest | Mapping[str, Any],
    ) -> CalendarLinkResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        req = _coerce_calendar_payload(request_data, _schemas.CalendarLinkCreateRequest)
        response = await self._request(
            "POST",
            f"/api/v1/calendar/items/{validated_item_id}/links",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarLinkResponse.model_validate(response)

    async def list_calendar_links(self, item_id: int) -> CalendarLinkListResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        response = await self._request(
            "GET", f"/api/v1/calendar/items/{validated_item_id}/links"
        )
        return _schemas.CalendarLinkListResponse.model_validate(response)

    async def delete_calendar_link(
        self, item_id: int, link_id: int
    ) -> CalendarLinkDeleteResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        validated_link_id = _validate_calendar_int_id(link_id, "link_id")
        response = await self._request(
            "DELETE",
            f"/api/v1/calendar/items/{validated_item_id}/links/{validated_link_id}",
        )
        return _schemas.CalendarLinkDeleteResponse.model_validate(response)

    async def copy_calendar_item(
        self,
        item_id: int,
        request_data: CalendarItemCopyRequest | Mapping[str, Any] | None = None,
    ) -> CalendarItemResponse:
        from . import calendar_schemas as _schemas

        validated_item_id = _validate_calendar_int_id(item_id, "item_id")
        req = (
            _coerce_calendar_payload(request_data, _schemas.CalendarItemCopyRequest)
            if request_data is not None
            else _schemas.CalendarItemCopyRequest()
        )
        response = await self._request(
            "POST",
            f"/api/v1/calendar/items/{validated_item_id}/copy",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarItemResponse.model_validate(response)

    async def create_calendar_reminder(
        self, request_data: CalendarReminderCreateRequest | Mapping[str, Any]
    ) -> CalendarReminderResponse:
        from . import calendar_schemas as _schemas

        req = _coerce_calendar_payload(
            request_data, _schemas.CalendarReminderCreateRequest
        )
        response = await self._request(
            "POST",
            "/api/v1/calendar/reminders",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarReminderResponse.model_validate(response)

    # ------------------------------------------------------------------
    # External CalDAV Accounts (6 endpoints)
    # ------------------------------------------------------------------

    async def list_external_calendar_accounts(
        self,
    ) -> ExternalCalendarAccountListResponse:
        from . import calendar_schemas as _schemas

        response = await self._request("GET", "/api/v1/calendar/external/accounts")
        return _schemas.ExternalCalendarAccountListResponse.model_validate(response)

    async def create_external_calendar_account(
        self, request_data: ExternalCalendarAccountCreateRequest | Mapping[str, Any]
    ) -> ExternalCalendarAccountResponse:
        from . import calendar_schemas as _schemas

        req = _coerce_calendar_payload(
            request_data, _schemas.ExternalCalendarAccountCreateRequest
        )
        response = await self._request(
            "POST",
            "/api/v1/calendar/external/accounts",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.ExternalCalendarAccountResponse.model_validate(response)

    async def verify_external_calendar_account(
        self,
        account_id: int,
        request_data: CalDavAccountVerifyRequest | Mapping[str, Any] | None = None,
    ) -> CalDavAccountVerifyResponse:
        from . import calendar_schemas as _schemas

        validated_account_id = _validate_calendar_int_id(account_id, "account_id")
        req = (
            _coerce_calendar_payload(request_data, _schemas.CalDavAccountVerifyRequest)
            if request_data is not None
            else _schemas.CalDavAccountVerifyRequest()
        )
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/accounts/{validated_account_id}/verify",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalDavAccountVerifyResponse.model_validate(response)

    async def discover_external_calendars(
        self, account_id: int
    ) -> ExternalCalendarDiscoveryResponse:
        from . import calendar_schemas as _schemas

        validated_account_id = _validate_calendar_int_id(account_id, "account_id")
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/accounts/{validated_account_id}/discover",
        )
        return _schemas.ExternalCalendarDiscoveryResponse.model_validate(response)

    async def revoke_external_calendar_account(
        self, account_id: int
    ) -> CalDavAccountMutationResponse:
        from . import calendar_schemas as _schemas

        validated_account_id = _validate_calendar_int_id(account_id, "account_id")
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/accounts/{validated_account_id}/revoke",
        )
        return _schemas.CalDavAccountMutationResponse.model_validate(response)

    async def delete_external_calendar_account(
        self, account_id: int
    ) -> CalDavAccountMutationResponse:
        from . import calendar_schemas as _schemas

        validated_account_id = _validate_calendar_int_id(account_id, "account_id")
        response = await self._request(
            "DELETE",
            f"/api/v1/calendar/external/accounts/{validated_account_id}",
        )
        return _schemas.CalDavAccountMutationResponse.model_validate(response)

    # ------------------------------------------------------------------
    # External CalDAV Bindings & Sync (9 endpoints)
    # ------------------------------------------------------------------

    async def create_external_calendar_binding(
        self, request_data: ExternalCalendarBindingCreateRequest | Mapping[str, Any]
    ) -> ExternalCalendarBindingResponse:
        from . import calendar_schemas as _schemas

        req = _coerce_calendar_payload(
            request_data, _schemas.ExternalCalendarBindingCreateRequest
        )
        response = await self._request(
            "POST",
            "/api/v1/calendar/external/bindings",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.ExternalCalendarBindingResponse.model_validate(response)

    async def list_external_calendar_bindings(
        self, account_id: int
    ) -> ExternalCalendarBindingListResponse:
        from . import calendar_schemas as _schemas

        validated_account_id = _validate_calendar_int_id(account_id, "account_id")
        response = await self._request(
            "GET",
            f"/api/v1/calendar/external/accounts/{validated_account_id}/bindings",
        )
        return _schemas.ExternalCalendarBindingListResponse.model_validate(response)

    async def update_external_calendar_binding(
        self,
        binding_id: int,
        request_data: ExternalCalendarBindingUpdateRequest | Mapping[str, Any],
    ) -> ExternalCalendarBindingResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        req = _coerce_calendar_payload(
            request_data, _schemas.ExternalCalendarBindingUpdateRequest
        )
        response = await self._request(
            "PATCH",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}",
            json_data=req.model_dump(exclude_unset=True, mode="json"),
        )
        return _schemas.ExternalCalendarBindingResponse.model_validate(response)

    async def enable_external_calendar_binding(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}/enable",
        )
        return _schemas.ExternalCalendarBindingResponse.model_validate(response)

    async def disable_external_calendar_binding(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}/disable",
        )
        return _schemas.ExternalCalendarBindingResponse.model_validate(response)

    async def delete_external_calendar_binding(
        self, binding_id: int
    ) -> CalDavAccountMutationResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        response = await self._request(
            "DELETE",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}",
        )
        return _schemas.CalDavAccountMutationResponse.model_validate(response)

    async def get_external_calendar_binding_sync_status(
        self, binding_id: int
    ) -> ExternalCalendarBindingResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        response = await self._request(
            "GET",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}/sync-status",
        )
        return _schemas.ExternalCalendarBindingResponse.model_validate(response)

    async def list_external_calendar_binding_sync_events(
        self,
        binding_id: int,
        *,
        limit: int | None = None,
        offset: int | None = None,
    ) -> CalendarSyncEventListResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        params: dict[str, Any] = {}
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        response = await self._request(
            "GET",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}/sync-events",
            params=params or None,
        )
        return _schemas.CalendarSyncEventListResponse.model_validate(response)

    async def trigger_external_calendar_sync(
        self,
        binding_id: int,
        request_data: CalendarSyncTriggerRequest | Mapping[str, Any] | None = None,
    ) -> CalendarSyncTriggerResponse:
        from . import calendar_schemas as _schemas

        validated_binding_id = _validate_calendar_int_id(binding_id, "binding_id")
        req = (
            _coerce_calendar_payload(
                request_data, _schemas.CalendarSyncTriggerRequest
            )
            if request_data is not None
            else _schemas.CalendarSyncTriggerRequest()
        )
        response = await self._request(
            "POST",
            f"/api/v1/calendar/external/bindings/{validated_binding_id}/sync",
            json_data=req.model_dump(exclude_none=True, mode="json"),
        )
        return _schemas.CalendarSyncTriggerResponse.model_validate(response)
