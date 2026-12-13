"""Wire the active app storage, account and workspace into manual product sync."""

from __future__ import annotations

from functools import cached_property, partial
from typing import Any

from loguru import logger

from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads
from tldw_chatbook.Sync_Interop import (
    LocalFirstSyncService,
    ManualSyncControlService,
    ServerSyncService,
    SyncRestoreService,
    SyncScopeService,
)


def poll_enrolled_notes_deletions(app: Any) -> None:
    """Poll confirmed deletions, then exchange independently approved libraries."""
    try:
        active = app._notes_deletion_poll_active
    except AttributeError:
        active = False
    if active:
        return
    try:
        service = app.server_sync_service
    except AttributeError:
        service = None
    receive = getattr(service, "reconcile_library_note_purges", None)
    try:
        db = app.chachanotes_db
    except AttributeError:
        db = None
    if db is None or service is None:
        return
    state = getattr(service, "state_repository", None)
    app._notes_deletion_poll_active = True

    async def receive_deletions() -> None:
        if not callable(receive):
            return
        try:
            with automatic_profile_reads(state):
                removed = await receive(db)
            for screen in app.screen_stack:
                refresh = getattr(screen, "on_enrolled_notes_purged", None)
                if refresh is None:
                    notes = getattr(screen, "_notes_controller", None)
                    refresh = getattr(notes, "on_enrolled_notes_purged", None)
                if callable(refresh):
                    refresh(removed)
        except Exception:
            # Durable receipts and confirmed requests survive network and keyring outages.
            # The Library shows progress and actionable errors when the user opens Trash.
            return

    async def poll_libraries() -> None:
        try:
            await receive_deletions()
            try:
                control = app.manual_sync_control_service
            except AttributeError:
                control = None
            if control is None:
                return
            changed = False
            try:
                libraries = app.reading_bookmark_sync
            except AttributeError:
                libraries = None
            for poll in (
                control.poll_automatic_notes,
                control.poll_automatic_chat,
                control.poll_automatic_media,
                getattr(libraries, "poll_automatic_reading", None),
                getattr(libraries, "poll_automatic_collections", None),
                getattr(libraries, "poll_automatic_prompts", None),
                getattr(libraries, "poll_automatic_research", None),
            ):
                if poll is None:
                    continue
                if (
                    app.chachanotes_db is not db
                    or app.server_sync_service is not service
                    or app.manual_sync_control_service is not control
                ):
                    return
                try:
                    with automatic_profile_reads(state):
                        if await poll() is not None:
                            changed = True
                except Exception:
                    # A failed owner must not suppress the other product or future ticks.
                    logger.warning("Background library sync unavailable. Will retry.")
            if changed and app.manual_sync_control_service is control:
                for screen in app.screen_stack:
                    if not getattr(screen, "_manual_sync_run_in_flight", True):
                        screen._refresh_manual_sync_rows()
        finally:
            app._notes_deletion_poll_active = False

    app.run_worker(poll_libraries(), group="notes_deletion_feed", exclusive=True)


class ManualSyncWiringMixin:
    """Own the native sync selection and reactivate capture after startup."""

    @cached_property
    def reading_bookmark_sync(self):
        """Share the library control from the first enrollment or scheduled pass."""
        from .Sync_Interop.reading_control import ReadingSyncControl

        return ReadingSyncControl(self)

    def _manual_notes_workspace_id(self) -> str | None:
        from .DB.base_db import operation_owned_connection

        registry = self.workspace_registry_service
        with operation_owned_connection(registry.db, read_only=True):
            workspace = registry.get_active_workspace()
        return getattr(workspace, "workspace_id", None)

    def _active_manual_sync_server_scope(self) -> dict[str, str | None] | None:
        """Use the same authenticated home and workspace as the active Settings surface."""
        state = self.runtime_policy.state
        if (
            state.active_source != "server"
            or not state.server_configured
            or not state.active_server_id
        ):
            return None
        context = self.server_context_provider.get_active_context()
        principal = event_principal_id_from_active_context(context)
        workspace = self._manual_notes_workspace_id()
        if context.active_server_id != state.active_server_id:
            return None
        return {
            "server_profile_id": state.active_server_id,
            "authenticated_principal_id": principal,
            "workspace_scope": workspace,
        }

    def _manual_notes_scope_is_current(
        self,
        service: Any,
        db: Any,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        *,
        database_attribute: str = "chachanotes_db",
    ) -> bool:
        """Check the live app owners for a manual run or local edit capture."""
        from .Workspaces.models import DEFAULT_WORKSPACE_ID

        state = self.runtime_policy.state
        if (
            db is None
            or db is not getattr(self, database_attribute, None)
            or service is not self.server_sync_service
            or service.state_repository is not self.sync_state_repository
            or service.client_provider is not self.server_context_provider
            or not state.server_configured
            or state.active_server_id != server_profile_id
            or not authenticated_principal_id
            or workspace_scope not in (None, DEFAULT_WORKSPACE_ID)
        ):
            return False
        # The native owner separately proves the credential for capture and
        # requires Server mode for transport. Local edits retain their home.
        try:
            return self._manual_notes_workspace_id() == workspace_scope
        except Exception:
            return False

    def _reattach_manual_database_notes(self) -> None:
        """Restore local edit capture for an already selected library, without contacting its home."""
        from pathlib import Path

        db = getattr(self, "chachanotes_db", None)
        self._manual_notes_pending_workspaces: set[str | None] = set()
        state = self.runtime_policy.state
        if db is None or not state.server_configured or not state.active_server_id:
            return
        service = self.server_sync_service
        try:
            # SyncState creates its schema on first use. An empty installation
            # cannot have selected Notes and needs no new store for this probe.
            if (
                not self.sync_state_repository.is_durable
                or not Path(self.sync_state_repository.db_path).is_file()
            ):
                return
            for profile in self.sync_state_repository.list_sync_v2_profile_states():
                metadata = profile.get("dry_run_metadata") or {}
                if (
                    not (
                        "manual_database_notes" in metadata or "manual_chat" in metadata
                    )
                    or profile["server_profile_id"] != state.active_server_id
                ):
                    continue
                scope = {
                    key: profile[key]
                    for key in (
                        "server_profile_id",
                        "authenticated_principal_id",
                        "workspace_scope",
                    )
                }
                self._manual_notes_pending_workspaces.add(scope["workspace_scope"])
                if service.manual_notes_scope_is_current(db, **scope):
                    attached = True
                    if "manual_chat" in metadata:
                        from .Sync_Interop import manual_chat

                        attached = manual_chat.reattach(service, db, scope)
                    if "manual_database_notes" in metadata:
                        attached = (
                            service.reattach_manual_database_notes(db, **scope)
                            and attached
                        )
                    if attached:
                        self._manual_notes_pending_workspaces.discard(
                            scope["workspace_scope"]
                        )
        except Exception:
            # The owner leaves unverified changes for review and Settings can
            # report the blocked reason using the next local preview.
            logger.warning("Database Notes capture unavailable (source_unavailable).")

    def _manual_notes_workspace_changed(self, workspace_id: str | None) -> None:
        # A selected writer already checks workspace authority on every edit.
        # Only a still-detached library needs a new local admission on entry.
        if workspace_id in getattr(self, "_manual_notes_pending_workspaces", ()):
            self._reattach_manual_database_notes()

    def _wire_manual_sync(self) -> None:
        """Connect the sync controls to the installed service and database owners."""
        self.server_sync_service = ServerSyncService.from_server_context_provider(
            self.server_context_provider,
            policy_enforcer=self.service_policy_enforcer,
            state_repository=self.sync_state_repository,
        )
        self.server_sync_service.manual_notes_scope_is_current = partial(
            self._manual_notes_scope_is_current, self.server_sync_service
        )
        self.server_sync_service.manual_media_scope_is_current = partial(
            self._manual_notes_scope_is_current,
            self.server_sync_service,
            database_attribute="media_db",
        )
        self.sync_scope_service = SyncScopeService(
            server_service=self.server_sync_service,
            policy_enforcer=self.service_policy_enforcer,
            state_repository=self.sync_state_repository,
        )
        self.sync_v2_dataset_keys: dict[str, bytes] = {}
        self.notes_organization_repository = None
        self.notes_organization_sync_service = None
        self.local_first_sync_service = LocalFirstSyncService(
            server_service=self.server_sync_service,
            state_repository=self.sync_state_repository,
            local_store=getattr(self, "sync_v2_local_store", None),
            dataset_keys=self.sync_v2_dataset_keys,
            notes_organization_repository=self.notes_organization_repository,
            personal_context_runtime_loader=(self._load_personal_context_sync_runtime),
            # Final review C-1: the purge guard at the only place content
            # leaves the device, from the ChaChaNotes database.
            note_exists=self._sync_v2_note_ids_present,
        )
        self.sync_restore_service = SyncRestoreService(
            server_service=self.server_sync_service,
            local_store=getattr(self, "sync_v2_local_store", None),
            dataset_keys=self.sync_v2_dataset_keys,
            notes_organization_repository=self.notes_organization_repository,
        )
        self.manual_sync_control_service = ManualSyncControlService(
            state_repository=self.sync_state_repository,
            local_first_sync_service=self.local_first_sync_service,
            dataset_keys=self.sync_v2_dataset_keys,
            notes_database_getter=lambda: getattr(self, "chachanotes_db", None),
            media_database_getter=lambda: getattr(self, "media_db", None),
            notes_scope_getter=self._active_manual_sync_server_scope,
        )
