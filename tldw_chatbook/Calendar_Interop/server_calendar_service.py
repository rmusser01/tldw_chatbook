"""Policy-gated active-server Calendar service with PR #3019 error mapping."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal, Optional, Protocol

from pydantic import ValidationError

from ..runtime_policy.bootstrap import build_runtime_api_client_provider_from_config
from ..runtime_policy.types import PolicyDeniedError
from ..tldw_api.exceptions import APIRequestError, APIResponseError
from .errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarRateLimitError,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarSyncError,
    CalendarValidationError,
)


@dataclass(frozen=True, slots=True)
class CalendarOperationSpec:
    """Metadata describing one PR #3019 server Calendar operation."""

    action_id: str
    client_method: str
    not_found_kind: Literal["calendar", "item"] = "calendar"
    request_model_name: str | None = None
    request_arg_index: int | None = None
    is_root_route: bool = False
    remote_only: bool = False


@dataclass(frozen=True, slots=True)
class _LocalOnlyCalendarOperationSpec:
    """Calendar operation routed in CALENDAR_OPERATION_SPECS with no server endpoint."""

    action_id: str
    not_found_kind: Literal["calendar", "item"] = "calendar"
    request_model_name: str | None = None
    request_arg_index: int | None = None
    is_root_route: bool = False
    remote_only: bool = False

    @property
    def client_method(self) -> None:
        return None


AnyCalendarOperationSpec = CalendarOperationSpec | _LocalOnlyCalendarOperationSpec


CALENDAR_OPERATION_SPECS: dict[str, AnyCalendarOperationSpec] = {
    # Calendars & Memberships (5)
    "create_calendar": CalendarOperationSpec(
        "calendar.calendars.create.server",
        "create_calendar",
        not_found_kind="calendar",
        request_model_name="CalendarCreateRequest",
        request_arg_index=0,
        is_root_route=True,
    ),
    "list_calendars": CalendarOperationSpec(
        "calendar.calendars.list.server",
        "list_calendars",
        not_found_kind="calendar",
        is_root_route=True,
    ),
    "add_membership": CalendarOperationSpec(
        "calendar.memberships.create.server",
        "add_calendar_membership",
        not_found_kind="calendar",
        request_model_name="CalendarMembershipCreateRequest",
        request_arg_index=1,
    ),
    "list_memberships": CalendarOperationSpec(
        "calendar.memberships.list.server",
        "list_calendar_memberships",
        not_found_kind="calendar",
    ),
    "remove_membership": CalendarOperationSpec(
        "calendar.memberships.delete.server",
        "remove_calendar_membership",
        not_found_kind="calendar",
    ),
    # Items & Views (5)
    "create_item": CalendarOperationSpec(
        "calendar.items.create.server",
        "create_calendar_item",
        not_found_kind="calendar",
        request_model_name="CalendarItemCreateRequest",
        request_arg_index=0,
        is_root_route=True,
    ),
    "update_item": CalendarOperationSpec(
        "calendar.items.update.server",
        "update_calendar_item",
        not_found_kind="item",
        request_model_name="CalendarItemUpdateRequest",
        request_arg_index=1,
    ),
    "delete_item": CalendarOperationSpec(
        "calendar.items.delete.server",
        "delete_calendar_item",
        not_found_kind="item",
    ),
    "get_agenda": CalendarOperationSpec(
        "calendar.views.list.server",
        "get_calendar_agenda",
        not_found_kind="calendar",
        is_root_route=True,
    ),
    "get_week": CalendarOperationSpec(
        "calendar.views.detail.server",
        "get_calendar_week",
        not_found_kind="calendar",
        is_root_route=True,
    ),
    # Annotations, Local Tags, Links, Copy, Reminders (8)
    "list_annotations": CalendarOperationSpec(
        "calendar.annotations.list.server",
        "list_calendar_annotations",
        not_found_kind="item",
    ),
    "create_annotation": CalendarOperationSpec(
        "calendar.annotations.create.server",
        "create_calendar_annotation",
        not_found_kind="item",
        request_model_name="CalendarAnnotationCreateRequest",
        request_arg_index=1,
    ),
    "update_local_tags": CalendarOperationSpec(
        "calendar.local_tags.update.server",
        "update_calendar_local_tags",
        not_found_kind="item",
        request_model_name="CalendarLocalTagsUpdateRequest",
        request_arg_index=1,
    ),
    "create_link": CalendarOperationSpec(
        "calendar.links.create.server",
        "create_calendar_link",
        not_found_kind="item",
        request_model_name="CalendarLinkCreateRequest",
        request_arg_index=1,
    ),
    "list_links": CalendarOperationSpec(
        "calendar.links.list.server",
        "list_calendar_links",
        not_found_kind="item",
    ),
    "delete_link": CalendarOperationSpec(
        "calendar.links.delete.server",
        "delete_calendar_link",
        not_found_kind="item",
    ),
    "copy_item": CalendarOperationSpec(
        "calendar.items.launch.server",
        "copy_calendar_item",
        not_found_kind="item",
        request_model_name="CalendarItemCopyRequest",
        request_arg_index=1,
    ),
    "create_reminder": CalendarOperationSpec(
        "calendar.reminders.create.server",
        "create_calendar_reminder",
        not_found_kind="item",
        request_model_name="CalendarReminderCreateRequest",
        request_arg_index=0,
        is_root_route=True,
    ),
    # External CalDAV Accounts (7)
    "list_external_calendar_accounts": CalendarOperationSpec(
        "calendar.external_accounts.list.server",
        "list_external_calendar_accounts",
        not_found_kind="calendar",
        is_root_route=True,
        remote_only=False,
    ),
    "create_external_calendar_account": CalendarOperationSpec(
        "calendar.external_accounts.create.server",
        "create_external_calendar_account",
        not_found_kind="calendar",
        request_model_name="ExternalCalendarAccountCreateRequest",
        request_arg_index=0,
        is_root_route=True,
        remote_only=False,
    ),
    "update_external_calendar_account_credentials": _LocalOnlyCalendarOperationSpec(
        action_id="calendar.external_accounts.update.server",
        not_found_kind="calendar",
        request_model_name="CalDavAccountVerifyRequest",
        request_arg_index=1,
        remote_only=False,
    ),
    "verify_external_calendar_account": CalendarOperationSpec(
        "calendar.external_accounts.launch.server",
        "verify_external_calendar_account",
        not_found_kind="calendar",
        request_model_name="CalDavAccountVerifyRequest",
        request_arg_index=1,
        remote_only=False,
    ),
    "discover_external_calendars": CalendarOperationSpec(
        "calendar.external_accounts.launch.server",
        "discover_external_calendars",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "revoke_external_calendar_account": CalendarOperationSpec(
        "calendar.external_accounts.launch.server",
        "revoke_external_calendar_account",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "delete_external_calendar_account": CalendarOperationSpec(
        "calendar.external_accounts.delete.server",
        "delete_external_calendar_account",
        not_found_kind="calendar",
        remote_only=False,
    ),
    # External CalDAV Bindings & Sync (9)
    "create_external_calendar_binding": CalendarOperationSpec(
        "calendar.external_bindings.create.server",
        "create_external_calendar_binding",
        not_found_kind="calendar",
        request_model_name="ExternalCalendarBindingCreateRequest",
        request_arg_index=0,
        is_root_route=True,
        remote_only=False,
    ),
    "list_external_calendar_bindings": CalendarOperationSpec(
        "calendar.external_bindings.list.server",
        "list_external_calendar_bindings",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "update_external_calendar_binding": CalendarOperationSpec(
        "calendar.external_bindings.update.server",
        "update_external_calendar_binding",
        not_found_kind="calendar",
        request_model_name="ExternalCalendarBindingUpdateRequest",
        request_arg_index=1,
        remote_only=False,
    ),
    "enable_external_calendar_binding": CalendarOperationSpec(
        "calendar.external_bindings.update.server",
        "enable_external_calendar_binding",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "disable_external_calendar_binding": CalendarOperationSpec(
        "calendar.external_bindings.update.server",
        "disable_external_calendar_binding",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "delete_external_calendar_binding": CalendarOperationSpec(
        "calendar.external_bindings.delete.server",
        "delete_external_calendar_binding",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "get_external_calendar_binding_sync_status": CalendarOperationSpec(
        "calendar.external_sync.detail.server",
        "get_external_calendar_binding_sync_status",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "list_external_calendar_binding_sync_events": CalendarOperationSpec(
        "calendar.external_sync.list.server",
        "list_external_calendar_binding_sync_events",
        not_found_kind="calendar",
        remote_only=False,
    ),
    "trigger_external_calendar_sync": CalendarOperationSpec(
        "calendar.external_sync.launch.server",
        "trigger_external_calendar_sync",
        not_found_kind="calendar",
        request_model_name="CalendarSyncTriggerRequest",
        request_arg_index=1,
        remote_only=False,
    ),
}

CALENDAR_OPERATION_ALIASES: dict[str, str] = {
    "add_calendar_membership": "add_membership",
    "list_calendar_memberships": "list_memberships",
    "remove_calendar_membership": "remove_membership",
    "create_calendar_item": "create_item",
    "update_calendar_item": "update_item",
    "delete_calendar_item": "delete_item",
    "get_calendar_agenda": "get_agenda",
    "get_calendar_week": "get_week",
    "list_calendar_annotations": "list_annotations",
    "create_calendar_annotation": "create_annotation",
    "update_calendar_local_tags": "update_local_tags",
    "create_calendar_link": "create_link",
    "list_calendar_links": "list_links",
    "delete_calendar_link": "delete_link",
    "copy_calendar_item": "copy_item",
    "create_calendar_reminder": "create_reminder",
    "list_external_accounts": "list_external_calendar_accounts",
    "create_external_account": "create_external_calendar_account",
    "verify_external_account": "verify_external_calendar_account",
    "revoke_external_account": "revoke_external_calendar_account",
    "delete_external_account": "delete_external_calendar_account",
    "create_external_binding": "create_external_calendar_binding",
    "list_external_bindings": "list_external_calendar_bindings",
    "update_external_binding": "update_external_calendar_binding",
    "enable_external_binding": "enable_external_calendar_binding",
    "disable_external_binding": "disable_external_calendar_binding",
    "delete_external_binding": "delete_external_calendar_binding",
    "get_external_binding_sync_status": "get_external_calendar_binding_sync_status",
    "list_external_binding_sync_events": "list_external_calendar_binding_sync_events",
    "trigger_external_sync": "trigger_external_calendar_sync",
}


class ServerCalendarClient(Protocol):
    """Client methods called by ``ServerCalendarService``."""

    async def create_calendar(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_calendars(self, *args: Any, **kwargs: Any) -> Any: ...
    async def add_calendar_membership(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_calendar_memberships(self, *args: Any, **kwargs: Any) -> Any: ...
    async def remove_calendar_membership(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_calendar_item(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_calendar_item(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_calendar_item(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_calendar_agenda(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_calendar_week(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_calendar_annotations(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_calendar_annotation(self, *args: Any, **kwargs: Any) -> Any: ...
    async def update_calendar_local_tags(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_calendar_link(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_calendar_links(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_calendar_link(self, *args: Any, **kwargs: Any) -> Any: ...
    async def copy_calendar_item(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_calendar_reminder(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_external_calendar_accounts(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def create_external_calendar_account(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def verify_external_calendar_account(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def discover_external_calendars(self, *args: Any, **kwargs: Any) -> Any: ...
    async def revoke_external_calendar_account(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def delete_external_calendar_account(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def create_external_calendar_binding(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def list_external_calendar_bindings(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def update_external_calendar_binding(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def enable_external_calendar_binding(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def disable_external_calendar_binding(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def delete_external_calendar_binding(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def get_external_calendar_binding_sync_status(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def list_external_calendar_binding_sync_events(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def trigger_external_calendar_sync(self, *args: Any, **kwargs: Any) -> Any: ...


def _extract_error_code_and_message(exc: Exception) -> tuple[str | None, str]:
    response_data = getattr(exc, "response_data", None)
    code: str | None = None
    message: str | None = None
    if isinstance(response_data, Mapping):
        detail = response_data.get("detail")
        if isinstance(detail, Mapping):
            raw_code = detail.get("code")
            raw_msg = detail.get("message") or detail.get("detail")
            code = str(raw_code) if raw_code is not None else None
            message = str(raw_msg) if raw_msg is not None else None
        elif isinstance(detail, str) and detail.strip():
            message = detail
        if code is None and response_data.get("code") is not None:
            code = str(response_data.get("code"))
        if message is None and response_data.get("message") is not None:
            message = str(response_data.get("message"))
    return code, (message or str(exc))


class ServerCalendarService:
    """Execute PR #3019 Calendar operations against the active tldw_server."""

    operations = CALENDAR_OPERATION_SPECS

    def __init__(
        self,
        client: Optional[ServerCalendarClient] = None,
        *,
        client_provider: Any | None = None,
        policy_enforcer: Any | None = None,
    ) -> None:
        self.client = client
        self.client_provider = client_provider
        self.policy_enforcer = policy_enforcer

    @classmethod
    def from_config(
        cls,
        app_config: Mapping[str, Any],
        *,
        policy_enforcer: Any | None = None,
    ) -> "ServerCalendarService":
        return cls(
            client=None,
            client_provider=build_runtime_api_client_provider_from_config(app_config),
            policy_enforcer=policy_enforcer,
        )

    @classmethod
    def from_server_context_provider(
        cls,
        provider: Any,
        *,
        policy_enforcer: Any | None = None,
    ) -> "ServerCalendarService":
        return cls(
            client=None,
            client_provider=provider,
            policy_enforcer=policy_enforcer,
        )

    @classmethod
    def resolve_operation_name(cls, name: str) -> str:
        return CALENDAR_OPERATION_ALIASES.get(name, name)

    def __getattr__(self, name: str) -> Any:
        canonical = self.resolve_operation_name(name)
        if canonical not in self.operations:
            raise AttributeError(name)

        async def _bound_operation(*args: Any, **kwargs: Any) -> Any:
            return await self.invoke(canonical, *args, **kwargs)

        return _bound_operation

    def _require_client(self) -> ServerCalendarClient:
        if self.client is not None:
            return self.client
        if self.client_provider is not None:
            return self.client_provider.build_client()
        raise ValueError("TLDW API client is required for server Calendar operations.")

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
                    or "Server Calendar action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "server",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "server",
                )

    @staticmethod
    def _resolve_request_model(model_name: str) -> type[Any]:
        schemas = import_module("..tldw_api.calendar_schemas", __package__)
        return getattr(schemas, model_name)

    @classmethod
    def _coerce_model(cls, request_data: Any, model_name: str) -> Any:
        model_type = cls._resolve_request_model(model_name)
        if isinstance(request_data, model_type):
            return request_data
        if isinstance(request_data, Mapping):
            try:
                return model_type.model_validate(dict(request_data))
            except ValidationError as exc:
                raise CalendarValidationError(str(exc)) from exc
        raise CalendarValidationError(
            f"Expected {model_name} or mapping, got {type(request_data).__name__}"
        )

    @classmethod
    def _coerce_request_args(
        cls,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        spec: CalendarOperationSpec,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if spec.request_model_name is None or spec.request_arg_index is None:
            return args, kwargs
        if spec.request_arg_index < len(args):
            next_args = list(args)
            if next_args[spec.request_arg_index] is not None:
                next_args[spec.request_arg_index] = cls._coerce_model(
                    next_args[spec.request_arg_index], spec.request_model_name
                )
            return tuple(next_args), kwargs
        next_kwargs = dict(kwargs)
        if "payload" in next_kwargs and "request_data" in next_kwargs:
            raise CalendarValidationError(
                "Pass either 'payload' or 'request_data', not both."
            )
        if "payload" in next_kwargs:
            payload_val = next_kwargs.pop("payload")
            if payload_val is not None:
                next_kwargs["request_data"] = cls._coerce_model(
                    payload_val, spec.request_model_name
                )
            else:
                next_kwargs["request_data"] = None
            return args, next_kwargs
        if "request_data" in next_kwargs and next_kwargs["request_data"] is not None:
            next_kwargs["request_data"] = cls._coerce_model(
                next_kwargs["request_data"], spec.request_model_name
            )
            return args, next_kwargs
        return args, next_kwargs

    @staticmethod
    def _translate_api_error(exc: Exception, spec: CalendarOperationSpec) -> CalendarError:
        code, message = _extract_error_code_and_message(exc)
        if isinstance(exc, APIRequestError):
            return CalendarValidationError(message)

        status_code = getattr(exc, "status_code", None)
        is_external_sync = spec.remote_only or spec.action_id.startswith(
            "calendar.external_"
        )
        if status_code == 409:
            if code == "item_read_only":
                return CalendarReadOnlyError(message)
            if code == "calendar_validation_error":
                return CalendarValidationError(message)
            if is_external_sync:
                return CalendarSyncError(message)
            return CalendarError(message)

        if status_code == 404:
            if code == "calendar_not_found":
                msg_lower = message.lower()
                if "item" in msg_lower or "link" in msg_lower:
                    return CalendarItemNotFound(message)
                if any(
                    token in msg_lower
                    for token in ("calendar", "account", "binding", "membership")
                ):
                    return CalendarNotFound(message)
                if spec.not_found_kind == "item":
                    return CalendarItemNotFound(message)
                return CalendarNotFound(message)
            if spec.is_root_route:
                return CalendarRouteDisabledError(
                    "Calendar API route is disabled on the connected server; "
                    "add `calendar` to `[API-Routes] enable`."
                )
            if spec.not_found_kind == "item":
                return CalendarItemNotFound(message)
            return CalendarNotFound(message)

        if status_code == 403 or code == "calendar_permission_denied":
            return CalendarPermissionDenied(message)

        if status_code in (400, 422) or code == "calendar_validation_error":
            return CalendarValidationError(message)

        if status_code == 429 or code == "rbac_rate_limit":
            return CalendarRateLimitError(message)

        if code == "calendar_sync_error" or (
            is_external_sync and status_code in (502, 503, 504)
        ):
            return CalendarSyncError(message)

        return CalendarError(message)

    async def ensure_default_calendar(self, timezone: str | None = None) -> Any:
        """Return the first active server calendar, creating ``Personal`` if empty."""
        listed = await self.invoke("list_calendars", include_archived=False)
        items = getattr(listed, "items", None) or []
        if items:
            return items[0]
        return await self.invoke(
            "create_calendar",
            {"name": "Personal", "timezone": timezone or "UTC"},
        )

    async def invoke(self, operation_name: str, *args: Any, **kwargs: Any) -> Any:
        canonical = self.resolve_operation_name(operation_name)
        try:
            spec = self.operations[canonical]
        except KeyError as exc:
            raise ValueError(f"Unknown Calendar operation: {operation_name}") from exc

        self._enforce(spec.action_id)
        if not isinstance(spec, CalendarOperationSpec):
            raise CalendarSyncError(
                "Updating CalDAV account credentials is not supported on tldw_server; "
                "delete and re-add the account."
            )
        coerced_args, coerced_kwargs = self._coerce_request_args(
            args, dict(kwargs), spec
        )
        # spec.client_method is a literal in CALENDAR_OPERATION_SPECS, which the
        # client-protocol scan resolves and checks against the Protocol; the same
        # form as server_kanban_service's dispatch (TASK-47690).
        method = getattr(self._require_client(), spec.client_method)
        try:
            return await method(*coerced_args, **coerced_kwargs)
        except (APIRequestError, APIResponseError) as exc:
            raise self._translate_api_error(exc, spec) from exc
