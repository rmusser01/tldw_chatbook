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

            self._server_calendar_service = server_service
            self._local_calendar_service = local_service
            self._calendar_scope_service = CalendarScopeService(
                local_service=local_service,
                server_service=server_service,
                policy_enforcer=self.service_policy_enforcer,
                active_source_provider=self.get_calendar_active_source,
            )

    def get_calendar_active_source(self) -> str:
        """Resolve active Calendar runtime source ('local' or 'server') without building services."""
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

    def get_existing_calendar_scope_service(self) -> Any | None:
        """Return the Calendar scope service only if already initialized."""
        return self._calendar_scope_service

    def has_local_calendar_db(self) -> bool:
        """Return True when the local Calendar DB is open, in-memory, or exists on disk."""
        local_svc = self._local_calendar_service
        if local_svc is not None:
            if getattr(local_svc, "_db", None) is not None or bool(
                getattr(local_svc, "is_memory_db", False)
            ):
                return True
            db_path = getattr(local_svc, "db_path", None)
            if db_path is not None:
                try:
                    return bool(db_path.exists())
                except OSError:
                    return False
        try:
            return (
                _source_wiring.get_user_data_dir() / "tldw_chatbook_calendar.db"
            ).exists()
        except OSError:
            return False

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
    def opened_calendar_db(self) -> Any:
        """The local Calendar store once opened, else ``None``; opens nothing.

        For the quit-time close (TASK-48344), which must not create the file.
        """
        return getattr(self._local_calendar_service, "_db", None)

    @property
    def local_calendar_service(self) -> Any:
        """The local Calendar service, built lazily with its trio (ADR-097)."""
        if self._local_calendar_service is None:
            self._build_calendar_services()
        return self._local_calendar_service


__all__ = ["CalendarServiceWiringMixin"]
