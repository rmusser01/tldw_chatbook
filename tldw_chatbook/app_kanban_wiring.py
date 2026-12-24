"""Lazy Kanban service and catalog wiring mixed into ``ServiceWiringMixin``.

Extracted from ``tldw_chatbook/app_service_wiring.py`` so Kanban's lazy
properties (TASK-21239, ADR-418) live outside the size-ratcheted wiring file.
"""

from __future__ import annotations

from typing import Any

from . import app_service_wiring as _source_wiring


class KanbanServiceWiringMixin:
    """Lazy Kanban trio and multi-source board catalog properties."""

    def _build_kanban_services(self) -> None:
        """Construct the Kanban trio on first access (TASK-21239, keep path).

        Building the trio drags in ``tldw_api.kanban_schemas`` (76 pydantic
        models, TASK-21107), so imports remain function-local and construction
        stays deferred until first use. Idempotent under the lock; the trio is
        built as ONE unit because the scope service composes the other two.
        """
        with self._kanban_services_lock:
            if self._kanban_scope_service is not None:
                return
            from tldw_chatbook.Kanban_Interop import (  # noqa: PLC0415
                KanbanScopeService,
                LocalKanbanService,
                ServerKanbanService,
            )

            try:
                server_service = ServerKanbanService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            except ValueError:
                server_service = ServerKanbanService(
                    client=None,
                    policy_enforcer=self.service_policy_enforcer,
                )
            local_service = LocalKanbanService(
                db_path=_source_wiring.get_user_data_dir()
                / "tldw_chatbook_kanban.db",
                policy_enforcer=self.service_policy_enforcer,
            )
            self._server_kanban_service = server_service
            self._local_kanban_service = local_service
            self._kanban_scope_service = KanbanScopeService(
                local_service=local_service,
                server_service=server_service,
                policy_enforcer=self.service_policy_enforcer,
            )

    @property
    def kanban_scope_service(self) -> Any:
        """The Kanban scope service, built lazily with its trio (TASK-21239)."""
        if self._kanban_scope_service is None:
            self._build_kanban_services()
        return self._kanban_scope_service

    @property
    def server_kanban_service(self) -> Any:
        """The server Kanban service, built lazily with its trio (TASK-21239)."""
        if self._server_kanban_service is None:
            self._build_kanban_services()
        return self._server_kanban_service

    @property
    def local_kanban_service(self) -> Any:
        """The local Kanban service, built lazily with its trio (TASK-21239).

        First access creates ``tldw_chatbook_kanban.db`` in the user data dir
        -- deliberately: only a consumer that actually touches Kanban pays
        for the store, instead of every profile getting the file at boot.
        """
        if self._local_kanban_service is None:
            self._build_kanban_services()
        return self._local_kanban_service

    @property
    def kanban_board_catalog(self) -> Any:
        """The unified Kanban board catalog, built lazily on first access (ADR-418).

        Never imports ``ServerKanbanService`` or ``tldw_api.kanban_schemas``,
        and never constructs ``local_kanban_service`` or creates
        ``tldw_chatbook_kanban.db`` on disk while callers pass
        ``allow_lazy_local_skip=True``.
        """
        catalog = vars(self).get("_kanban_board_catalog")
        if catalog is None:
            with self._kanban_services_lock:
                catalog = vars(self).get("_kanban_board_catalog")
                if catalog is None:
                    from tldw_chatbook.Kanban_Interop.board_catalog import (  # noqa: PLC0415
                        KanbanBoardCatalog,
                    )

                    def _read_app_config() -> Any:
                        try:
                            return self.app_config
                        except AttributeError:
                            return None

                    def _read_workspace_registry() -> Any:
                        try:
                            return self.workspace_registry_service
                        except AttributeError:
                            return None

                    catalog = KanbanBoardCatalog(
                        local_service=self._local_kanban_service,
                        local_db_path=_source_wiring.get_user_data_dir()
                        / "tldw_chatbook_kanban.db",
                        local_service_getter=lambda: self.local_kanban_service,
                        app_config_getter=_read_app_config,
                        workspace_registry_getter=_read_workspace_registry,
                    )
                    self._kanban_board_catalog = catalog
        return catalog
