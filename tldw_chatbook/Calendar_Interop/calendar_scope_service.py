"""Source-aware routing for local and server Calendar backends."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from enum import Enum
from typing import Any

from ..runtime_policy.domain_edge_contracts import REQUIRED_UNSUPPORTED_REASON_CODES
from ..runtime_policy.types import PolicyDeniedError
from .errors import (
    CalendarError,
    CalendarPermissionDenied,
    CalendarRouteDisabledError,
    CalendarSyncError,
    CalendarValidationError,
)
from .server_calendar_service import CALENDAR_OPERATION_SPECS, ServerCalendarService


class CalendarBackend(str, Enum):
    LOCAL = "local"
    SERVER = "server"


_LOCAL_UNSUPPORTED_CAPABILITIES: tuple[dict[str, Any], ...] = (
    {
        "operation_id": "calendar.memberships.local",
        "source": "local",
        "supported": False,
        "reason_code": "not_implemented_locally",
        "user_message": (
            "Calendar memberships and sharing are server-only; local calendars "
            "are owned by the local user."
        ),
        "affected_action_ids": [
            "calendar.memberships.list.local",
            "calendar.memberships.create.local",
            "calendar.memberships.delete.local",
        ],
    },
)

_LOCAL_BACKEND_UNAVAILABLE_CAPABILITY: dict[str, Any] = {
    "operation_id": "calendar.local_backend_unavailable",
    "source": "local",
    "supported": False,
    "reason_code": "capability_missing",
    "user_message": "Local Calendar backend is unavailable.",
    "affected_action_ids": [],
}

_SERVER_BACKEND_UNAVAILABLE_CAPABILITY: dict[str, Any] = {
    "operation_id": "calendar.server_backend_unavailable",
    "source": "server",
    "supported": False,
    "reason_code": "server_unavailable",
    "user_message": "Server Calendar backend is unavailable.",
    "affected_action_ids": [],
}


def _clone_reports(items: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    return [
        {
            **item,
            "affected_action_ids": list(item.get("affected_action_ids", [])),
        }
        for item in items
    ]


class CalendarScopeService:
    """Route Calendar operations across local and active-server backends."""

    operations = CALENDAR_OPERATION_SPECS

    def __init__(
        self,
        local_service: Any = None,
        server_service: Any = None,
        *,
        policy_enforcer: Any = None,
        active_source_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.local_service = local_service
        self.server_service = server_service
        self.policy_enforcer = policy_enforcer
        self.active_source_provider = active_source_provider
        self._server_probe_cache: tuple[dict[str, Any], ...] | None = None

    def __getattr__(self, name: str) -> Any:
        canonical = ServerCalendarService.resolve_operation_name(name)
        if canonical not in self.operations:
            raise AttributeError(name)

        async def _bound_operation(
            *args: Any, mode: CalendarBackend | str | None = None, **kwargs: Any
        ) -> Any:
            return await self.invoke(canonical, *args, mode=mode, **kwargs)

        return _bound_operation

    def _normalize_mode(self, mode: CalendarBackend | str | None) -> CalendarBackend:
        if mode is None:
            if self.active_source_provider is None:
                return CalendarBackend.LOCAL
            raw = self.active_source_provider()
            if hasattr(raw, "active_source"):
                raw = raw.active_source
            if raw is None:
                return CalendarBackend.LOCAL
            mode = raw
        if isinstance(mode, CalendarBackend):
            return mode
        try:
            return CalendarBackend(str(mode))
        except ValueError as exc:
            raise ValueError(f"Invalid Calendar backend: {mode}") from exc

    def _require_service(self, mode: CalendarBackend) -> Any:
        if mode == CalendarBackend.LOCAL:
            if self.local_service is None:
                raise ValueError("Local Calendar backend is unavailable.")
            return self.local_service
        if self.server_service is None:
            raise ValueError("Server Calendar backend is unavailable.")
        return self.server_service

    def _enforce_policy(self, action_id: str) -> None:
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
                    or "Calendar action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "local",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "local",
                )

    @staticmethod
    def _source_action_id(
        action_id: str, mode: CalendarBackend, *, remote_only: bool = False
    ) -> str:
        if remote_only:
            return action_id
        if mode == CalendarBackend.LOCAL and action_id.endswith(".server"):
            return f"{action_id[: -len('.server')]}.local"
        return action_id

    @staticmethod
    async def _maybe_await(value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def invalidate_server_capabilities(self) -> None:
        """Clear any cached positive server capability probe verdict."""
        self._server_probe_cache = None

    def get_capabilities(
        self, mode: CalendarBackend | str | None = None
    ) -> list[dict[str, Any]]:
        """Return source-honest capability notices for the resolved backend."""
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode == CalendarBackend.LOCAL:
            items = _clone_reports(_LOCAL_UNSUPPORTED_CAPABILITIES)
            if self.local_service is None:
                items.append(
                    {
                        **_LOCAL_BACKEND_UNAVAILABLE_CAPABILITY,
                        "affected_action_ids": [],
                    }
                )
            return items

        if self.server_service is None:
            return [
                {
                    **_SERVER_BACKEND_UNAVAILABLE_CAPABILITY,
                    "affected_action_ids": [],
                }
            ]
        if self._server_probe_cache is not None:
            return _clone_reports(self._server_probe_cache)
        return []

    def list_unsupported_capabilities(
        self, *, mode: CalendarBackend | str | None = None
    ) -> list[dict[str, Any]]:
        """Alias matching the repository's shared unsupported-capability contract."""
        return self.get_capabilities(mode=mode)

    def supports_occurrence_exceptions(
        self, mode: CalendarBackend | str | None = None
    ) -> bool:
        """Return whether the resolved backend supports per-occurrence recurrence exceptions."""
        normalized_mode = self._normalize_mode(mode)
        return (
            normalized_mode == CalendarBackend.LOCAL
            and self.local_service is not None
        )

    def occurrence_exception_capability(
        self, mode: CalendarBackend | str | None = None
    ) -> dict[str, Any]:
        """Return structured capability metadata for per-occurrence recurrence exceptions."""
        normalized_mode = self._normalize_mode(mode)
        if normalized_mode == CalendarBackend.LOCAL:
            if self.local_service is not None:
                return {
                    "operation_id": "calendar.occurrences.exceptions.local",
                    "source": "local",
                    "supported": True,
                    "reason_code": None,
                    "user_message": (
                        "Local Calendar supports single-occurrence and "
                        "this-and-following recurrence edits."
                    ),
                    "affected_action_ids": [],
                }
            return {
                "operation_id": "calendar.occurrences.exceptions.local",
                "source": "local",
                "supported": False,
                "reason_code": "capability_missing",
                "user_message": "Local Calendar backend is unavailable.",
                "affected_action_ids": ["calendar.items.update.local"],
            }
        return {
            "operation_id": "calendar.occurrences.exceptions.server",
            "source": "server",
            "supported": False,
            "reason_code": "capability_missing",
            "user_message": (
                "Connected server does not support per-occurrence recurrence "
                "exceptions; edits apply to the entire series."
            ),
            "affected_action_ids": ["calendar.items.update.server"],
        }

    @staticmethod
    def _policy_denial_to_reason_code(exc: PolicyDeniedError) -> str:
        raw = str(getattr(exc, "reason_code", "") or "")
        if raw in REQUIRED_UNSUPPORTED_REASON_CODES:
            return raw
        if raw in {"server_auth_required", "server_session_invalid"}:
            return "auth_required"
        if raw in {"server_unreachable", "server_not_configured"}:
            return "server_unavailable"
        if raw in {"authority_denied", "admin_required"}:
            return "permission_denied"
        return "server_unavailable"

    async def probe_server_capabilities(
        self, *, force: bool = False
    ) -> list[dict[str, Any]]:
        """Probe server ``/api/v1/calendar`` availability without caching failures."""
        if force:
            self._server_probe_cache = None
        if self.server_service is None:
            return self.get_capabilities(mode=CalendarBackend.SERVER)
        if not force and self._server_probe_cache is not None:
            return _clone_reports(self._server_probe_cache)

        from ..tldw_api.exceptions import AuthenticationError

        probe_succeeded = False
        try:
            await self._maybe_await(self.server_service.list_calendars())
            probe_succeeded = True
        except CalendarRouteDisabledError as exc:
            # Never cache a failed probe (Docs/Architecture/server-sync.md).
            return [
                {
                    "operation_id": "calendar.route_disabled.server",
                    "source": "server",
                    "supported": False,
                    "reason_code": "capability_missing",
                    "user_message": str(exc),
                    "affected_action_ids": [],
                }
            ]
        except CalendarPermissionDenied as exc:
            return [
                {
                    "operation_id": "calendar.permission_denied.server",
                    "source": "server",
                    "supported": False,
                    "reason_code": "permission_denied",
                    "user_message": str(exc),
                    "affected_action_ids": [],
                }
            ]
        except AuthenticationError as exc:
            return [
                {
                    "operation_id": "calendar.auth_required.server",
                    "source": "server",
                    "supported": False,
                    "reason_code": "auth_required",
                    "user_message": str(exc),
                    "affected_action_ids": [],
                }
            ]
        except PolicyDeniedError as exc:
            return [
                {
                    "operation_id": "calendar.policy_denied.server",
                    "source": "server",
                    "supported": False,
                    "reason_code": self._policy_denial_to_reason_code(exc),
                    "user_message": str(exc),
                    "affected_action_ids": [],
                }
            ]
        except Exception as exc:  # noqa: BLE001 - transient failure must never be cached
            return [
                {
                    "operation_id": "calendar.server_unavailable.server",
                    "source": "server",
                    "supported": False,
                    "reason_code": "server_unavailable",
                    "user_message": str(exc)
                    or "Calendar server availability probe failed.",
                    "affected_action_ids": [],
                }
            ]
        finally:
            if not probe_succeeded:
                self._server_probe_cache = None

        self._server_probe_cache = ()
        return []

    async def ensure_default_calendar(
        self,
        timezone: str | None = None,
        *,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Ensure an active calendar exists on the resolved backend."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.calendars.list.server", normalized_mode)
        )
        service = self._require_service(normalized_mode)
        return await self._maybe_await(
            service.ensure_default_calendar(timezone=timezone)
        )

    async def peek_agenda(
        self,
        start_at: Any,
        end_at: Any,
        calendar_ids: Any = None,
        include_scheduled_tasks: bool = True,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Read-only Agenda expansion that avoids creating the local Calendar DB."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.views.list.server", normalized_mode)
        )
        if normalized_mode == CalendarBackend.LOCAL:
            service = self._require_service(CalendarBackend.LOCAL)
            method = getattr(service, "peek_agenda", None)
            if not callable(method):
                method = getattr(service, "get_agenda", None)
            if not callable(method):
                raise CalendarError(
                    "Local Calendar backend does not implement peek_agenda."
                )
            return await self._maybe_await(
                method(
                    start_at,
                    end_at,
                    calendar_ids=calendar_ids,
                    include_scheduled_tasks=include_scheduled_tasks,
                )
            )

        service = self._require_service(CalendarBackend.SERVER)
        try:
            return await self._maybe_await(
                service.get_agenda(
                    start_at,
                    end_at,
                    calendar_ids=calendar_ids,
                    include_scheduled_tasks=include_scheduled_tasks,
                )
            )
        except Exception:
            self._server_probe_cache = None
            raise

    async def get_item(
        self,
        item_id: int,
        *,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Fetch one item in local mode; PR #3019 exposes no server GET /items/{id}."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.items.detail.server", normalized_mode)
        )
        if normalized_mode == CalendarBackend.SERVER:
            raise CalendarError(
                "Server Calendar backend does not support GET /items/{item_id}; "
                "read items via Agenda or Week views."
            )
        service = self._require_service(CalendarBackend.LOCAL)
        return await self._maybe_await(service.get_item(item_id))

    async def cancel_occurrence(
        self,
        item_id: int,
        occurrence_start: str,
        *,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Cancel a single recurring occurrence in local mode; refused cleanly in server mode."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.items.update.server", normalized_mode)
        )
        if normalized_mode == CalendarBackend.SERVER:
            raise CalendarError(
                "Server Calendar backend does not support per-occurrence recurrence "
                "exceptions; edit or delete the entire series instead."
            )
        service = self._require_service(CalendarBackend.LOCAL)
        return await self._maybe_await(
            service.cancel_occurrence(item_id, occurrence_start)
        )

    async def edit_occurrence_single(
        self,
        item_id: int,
        occurrence_start: str,
        payload: Any,
        *,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Detach and edit a single recurring occurrence in local mode; refused in server mode."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.items.update.server", normalized_mode)
        )
        if normalized_mode == CalendarBackend.SERVER:
            raise CalendarError(
                "Server Calendar backend does not support per-occurrence recurrence "
                "exceptions; edit or delete the entire series instead."
            )
        service = self._require_service(CalendarBackend.LOCAL)
        return await self._maybe_await(
            service.edit_occurrence_single(item_id, occurrence_start, payload)
        )

    async def edit_occurrence_following(
        self,
        item_id: int,
        occurrence_start: str,
        payload: Any,
        *,
        mode: CalendarBackend | str | None = None,
    ) -> Any:
        """Split a recurring series at ``occurrence_start`` in local mode; refused in server mode."""
        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id("calendar.items.update.server", normalized_mode)
        )
        if normalized_mode == CalendarBackend.SERVER:
            raise CalendarError(
                "Server Calendar backend does not support per-occurrence recurrence "
                "exceptions; edit or delete the entire series instead."
            )
        service = self._require_service(CalendarBackend.LOCAL)
        return await self._maybe_await(
            service.edit_occurrence_following(item_id, occurrence_start, payload)
        )

    async def invoke(
        self,
        operation_name: str,
        *args: Any,
        mode: CalendarBackend | str | None = None,
        **kwargs: Any,
    ) -> Any:
        canonical = ServerCalendarService.resolve_operation_name(operation_name)
        try:
            spec = self.operations[canonical]
        except KeyError as exc:
            raise ValueError(f"Unknown Calendar operation: {operation_name}") from exc

        normalized_mode = self._normalize_mode(mode)
        self._enforce_policy(
            self._source_action_id(
                spec.action_id, normalized_mode, remote_only=spec.remote_only
            )
        )

        if normalized_mode == CalendarBackend.LOCAL:
            if spec.remote_only:
                raise CalendarSyncError(
                    "External CalDAV sync requires server mode "
                    "(local CalDAV import is not yet supported)."
                )
            service = self._require_service(CalendarBackend.LOCAL)
            method = getattr(service, canonical, None)
            if not callable(method):
                if canonical in {
                    "add_membership",
                    "list_memberships",
                    "remove_membership",
                }:
                    raise CalendarError(
                        "Calendar memberships require a connected server."
                    )
                raise CalendarError(
                    f"Local Calendar backend does not implement {canonical}."
                )
            local_kwargs = dict(kwargs)
            if spec.request_model_name is not None and "request_data" in local_kwargs:
                if "payload" in local_kwargs:
                    raise CalendarValidationError(
                        "Pass either 'payload' or 'request_data', not both."
                    )
                local_kwargs["payload"] = local_kwargs.pop("request_data")
            return await self._maybe_await(method(*args, **local_kwargs))

        service = self._require_service(CalendarBackend.SERVER)
        try:
            return await self._maybe_await(getattr(service, canonical)(*args, **kwargs))
        except Exception:
            self._server_probe_cache = None
            raise
