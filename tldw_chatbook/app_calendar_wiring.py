"""Lazy Calendar service trio wiring extracted from ``app_service_wiring.py``."""

from __future__ import annotations

import threading
from typing import Any

from . import app_service_wiring as _source_wiring

_CALENDAR_LOCK_INIT = threading.Lock()


class CalendarServiceWiringMixin:
    """Lazy Calendar service trio (server/local/scope) built on first access (ADR-097).

    Keeping slot defaults on the mixin and lazily allocating the per-instance
    lock keeps ``TldwCli.__init__`` and ``app_service_wiring.py`` under their
    size ratchets while preserving zero boot-time DB file creation and zero
    boot-time ``tldw_api.calendar_schemas`` import cost.
    """

    _server_calendar_service: Any = None
    _local_calendar_service: Any = None
    _calendar_scope_service: Any = None
    _calendar_mirror_service: Any = None
    _calendar_mirror_sync_repo: Any = None

    def _get_calendar_services_lock(self) -> threading.Lock:
        lock = self.__dict__.get("_calendar_services_lock")
        if lock is None:
            with _CALENDAR_LOCK_INIT:
                lock = self.__dict__.get("_calendar_services_lock")
                if lock is None:
                    lock = threading.Lock()
                    self._calendar_services_lock = lock
        return lock

    def _build_calendar_services(self) -> None:
        """Construct the Calendar trio on first access (ADR-097)."""
        with self._get_calendar_services_lock():
            if self._calendar_scope_service is not None:
                return
            from tldw_chatbook.Calendar_Interop import (  # noqa: PLC0415
                CalendarScopeService,
                LocalCalendarService,
                ServerCalendarService,
            )

            server_context_provider = getattr(self, "server_context_provider", None)
            try:
                if server_context_provider is not None:
                    server_service = ServerCalendarService.from_server_context_provider(
                        server_context_provider,
                        policy_enforcer=self.service_policy_enforcer,
                    )
                else:
                    server_service = ServerCalendarService.from_config(
                        self.app_config,
                        policy_enforcer=self.service_policy_enforcer,
                    )
            except ValueError:
                server_service = ServerCalendarService(
                    client=None,
                    policy_enforcer=self.service_policy_enforcer,
                )
            local_service = LocalCalendarService(
                db_path=_source_wiring.get_user_data_dir() / "tldw_chatbook_calendar.db",
                scheduling_service_provider=lambda: getattr(
                    self, "scheduling_service", None
                ),
                policy_enforcer=self.service_policy_enforcer,
            )

            def _active_source() -> str:
                runtime_state = getattr(
                    getattr(self, "runtime_policy", None), "state", None
                )
                active = getattr(runtime_state, "active_source", None)
                if active is None:
                    active = getattr(
                        getattr(self, "runtime_source_state", None),
                        "active_source",
                        None,
                    )
                if active is None:
                    getter = getattr(self, "get_authoritative_runtime_source", None)
                    if callable(getter):
                        active = getter()
                normalized = str(active or "local").strip().lower()
                return normalized if normalized in {"local", "server"} else "local"

            self._server_calendar_service = server_service
            self._local_calendar_service = local_service
            self._calendar_scope_service = CalendarScopeService(
                local_service=local_service,
                server_service=server_service,
                policy_enforcer=self.service_policy_enforcer,
                active_source_provider=_active_source,
            )

    @property
    def calendar_scope_service(self) -> Any:
        """The Calendar scope service, built lazily with its trio (ADR-097)."""
        if self._calendar_scope_service is None:
            self._build_calendar_services()
        return self._calendar_scope_service

    @property
    def server_calendar_service(self) -> Any:
        """The server Calendar service, built lazily with its trio (ADR-097)."""
        if self._server_calendar_service is None:
            self._build_calendar_services()
        return self._server_calendar_service

    @property
    def local_calendar_service(self) -> Any:
        """The local Calendar service, built lazily with its trio (ADR-097)."""
        if self._local_calendar_service is None:
            self._build_calendar_services()
        return self._local_calendar_service

    def _resolve_calendar_mirror_scope(self) -> Any:
        """Resolve the current server profile/principal scope for Calendar mirroring."""
        from tldw_chatbook.Calendar_Interop.calendar_mirror_models import (  # noqa: PLC0415
            CalendarMirrorScope,
        )
        from tldw_chatbook.runtime_policy.server_event_scope import (  # noqa: PLC0415
            event_principal_id_from_active_context,
        )

        profile_id: str | None = None
        principal_id: str | None = None

        runtime_state = getattr(getattr(self, "runtime_policy", None), "state", None)
        active_server_id = getattr(runtime_state, "active_server_id", None)
        if not active_server_id:
            active_server_id = getattr(
                getattr(self, "runtime_source_state", None),
                "active_server_id",
                None,
            )
        if active_server_id:
            profile_id = str(active_server_id).strip() or None

        server_context_provider = getattr(self, "server_context_provider", None)
        get_active_context = getattr(server_context_provider, "get_active_context", None)
        if callable(get_active_context):
            try:
                active_ctx = get_active_context()
            except Exception:  # noqa: BLE001 - server context may be unconfigured
                active_ctx = None
            if active_ctx is not None:
                if not profile_id:
                    ctx_server_id = (
                        getattr(active_ctx, "active_server_id", None)
                        or getattr(active_ctx, "server_id", None)
                        or getattr(active_ctx, "server_profile_id", None)
                    )
                    if ctx_server_id:
                        profile_id = str(ctx_server_id).strip() or None
                try:
                    principal_id = event_principal_id_from_active_context(active_ctx)
                except Exception:  # noqa: BLE001 - non-fatal scope fallback
                    principal_id = None

        if not profile_id:
            cfg = getattr(self, "app_config", None)
            if isinstance(cfg, dict):
                raw_cfg_server = cfg.get("active_server_id") or (
                    cfg.get("tldw_api", {}).get("server_profile_id")
                    if isinstance(cfg.get("tldw_api"), dict)
                    else None
                )
                if raw_cfg_server:
                    profile_id = str(raw_cfg_server).strip() or None

        workspace_scope: str | None = None
        workspace_registry = getattr(self, "workspace_registry_service", None)
        if workspace_registry is not None:
            try:
                from tldw_chatbook.DB.base_db import (  # noqa: PLC0415
                    operation_owned_connection,
                )

                registry_db = getattr(workspace_registry, "db", None)
                if registry_db is not None:
                    with operation_owned_connection(registry_db, read_only=True):
                        workspace = workspace_registry.get_active_workspace()
                else:
                    workspace = workspace_registry.get_active_workspace()
                active_ws = getattr(workspace, "workspace_id", None)
                if active_ws:
                    workspace_scope = str(active_ws).strip() or None
            except Exception:  # noqa: BLE001 - non-fatal workspace scope fallback
                workspace_scope = None

        if workspace_scope is None:
            workspace_manager = getattr(self, "workspace_manager", None)
            active_ws = getattr(workspace_manager, "active_workspace_id", None)
            if active_ws:
                workspace_scope = str(active_ws).strip() or None

        return CalendarMirrorScope(
            server_profile_id=profile_id or "default",
            authenticated_principal_id=principal_id,
            workspace_scope=workspace_scope,
            source_authority="server",
        )

    @property
    def calendar_mirror_service(self) -> Any:
        """The Calendar local<->server mirror service, built lazily on first access."""
        if self._calendar_mirror_service is not None:
            return self._calendar_mirror_service

        # Build local/server pair before locking because _build_calendar_services
        # acquires the same non-reentrant per-instance lock.
        local_service = self.local_calendar_service
        server_service = self.server_calendar_service

        with self._get_calendar_services_lock():
            if self._calendar_mirror_service is not None:
                return self._calendar_mirror_service
            from tldw_chatbook.Calendar_Interop.calendar_mirror_service import (  # noqa: PLC0415
                CalendarMirrorService,
            )

            sync_repo = getattr(self, "sync_state_repository", None)
            if sync_repo is None:
                from tldw_chatbook.Sync_Interop.sync_state_repository import (  # noqa: PLC0415
                    SyncStateRepository,
                )

                sync_repo = SyncStateRepository(
                    _source_wiring.get_user_data_dir() / "tldw_chatbook_sync_state.db"
                )
                self._calendar_mirror_sync_repo = sync_repo

            self._calendar_mirror_service = CalendarMirrorService(
                local_service=local_service,
                server_service=server_service,
                sync_state_repo=sync_repo,
                scope_provider=self._resolve_calendar_mirror_scope,
                policy_enforcer=getattr(self, "service_policy_enforcer", None),
            )
            return self._calendar_mirror_service


__all__ = ["CalendarServiceWiringMixin"]
