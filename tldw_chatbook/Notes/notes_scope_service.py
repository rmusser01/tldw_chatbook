"""
Scope-aware routing for local notes, server notes, and workspace notes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from enum import Enum
from typing import Any, NoReturn, Optional

from loguru import logger

from tldw_chatbook.Library.library_content_evidence import LibraryContentEvidence
from tldw_chatbook.Notes.note_folder_models import (
    FolderCapabilityError,
    FolderCapabilityName,
    FolderMutationResult,
    NoteFolder,
    NoteFolderCapability,
    NoteFolderChildPage,
    NoteFolderMembership,
    NoteFolderPage,
    NotePlacementPage,
    RestoredManagedMembershipReview,
    NoteTreeLocation,
    NoteTreeMutationContext,
)
from tldw_chatbook.Utils.input_validation import sanitize_string, validate_text_input

_LANGUAGE_UNSET = object()


class ScopeType(str, Enum):
    LOCAL_NOTE = "local_note"
    SERVER_NOTE = "server_note"
    WORKSPACE = "workspace"


_SERVER_GRAPH_ACTION_IDS = [
    "notes.graph.list.server",
    "notes.graph.detail.server",
    "notes.graph.create.server",
    "notes.graph.delete.server",
]

_LOCAL_GRAPH_UNSUPPORTED_CAPABILITY = {
    "operation_id": "notes.graph.local",
    "source": "local",
    "supported": False,
    "reason_code": "local_contract_missing",
    "user_message": "Local/offline notes graph generation and manual graph links are deferred; graph operations are server-backed today.",
    "affected_action_ids": list(_SERVER_GRAPH_ACTION_IDS),
}

_WORKSPACE_GRAPH_UNSUPPORTED_CAPABILITY = {
    "operation_id": "notes.graph.workspace",
    "source": "workspace",
    "supported": False,
    "reason_code": "scope_not_supported",
    "user_message": "Workspace-scoped notes remain isolated from the global notes graph until sync/graph semantics are designed.",
    "affected_action_ids": list(_SERVER_GRAPH_ACTION_IDS),
}

_NOTE_FOLDER_OPERATIONS: tuple[FolderCapabilityName, ...] = (
    "list",
    "create",
    "rename",
    "move",
    "delete",
    "restore",
    "membership",
)

_NOTE_FOLDER_CAPABILITY_MESSAGES = {
    "local_store_missing": (
        "Local Database Note folders are unavailable because the local note store "
        "is not initialized."
    ),
    "server_contract_missing": (
        "This server does not provide the Database Note folder contract. Upgrade "
        "the server before using folder operations."
    ),
    "scope_not_supported": (
        "Database Note folder operations are not supported for this note scope."
    ),
}

#: TASK-34000.29 (N-29, 8b): Delete forever's refusals, said where the user
#: pressed it. A note a sync folder still holds is refused, not warned about
#: (ruling T8b-c): its file stays on disk, and purging the note under a live
#: binding would leave lasting sync planning against a note that is gone.
#: The sentence names no way out because this release has none (review R0,
#: I-3): Disconnect is blocked (``NotesSyncRuntimeOwner.disconnect_root``),
#: Manage sync folders says "Retarget/Disconnect unavailable", and a
#: deletion review's "Disconnect item" is painted disabled.
PURGE_REFUSED_SYNC_BOUND = (
    "This note is kept in sync with a folder, so it can't be deleted forever here."
)
PURGE_REFUSED_SYNC_UNKNOWN = (
    "Couldn't check whether a sync folder holds this note — nothing was deleted."
)
PURGE_REFUSED_NOT_DELETED = (
    "This note is no longer in Recently deleted — nothing was deleted."
)


class NotePurgeRefusedError(RuntimeError):
    """Delete forever was refused; nothing was written.

    Args:
        reason_code: ``sync_bound``, ``sync_unknown`` or ``not_deleted``.
        user_message: The sentence the Library shows for it.
    """

    def __init__(self, *, reason_code: str, user_message: str) -> None:
        super().__init__(user_message)
        self.reason_code = reason_code
        self.user_message = user_message


class NotesScopeService:
    """Route screen-facing note actions to the correct backing service."""

    def __init__(
        self,
        local_notes_service: Any,
        server_service: Any,
        policy_enforcer: Any = None,
        sync_scope_service: Any = None,
        sync_v2_notes_producer: Any = None,
        folder_repository: Any | None = None,
        organization_sync_service: Any | None = None,
    ):
        self.local_notes_service = local_notes_service
        self.server_service = server_service
        self.policy_enforcer = policy_enforcer
        self.sync_scope_service = sync_scope_service
        self.sync_v2_notes_producer = sync_v2_notes_producer
        self.folder_repository = folder_repository
        self.organization_sync_service = organization_sync_service

    def _normalize_scope(self, scope: ScopeType | str) -> ScopeType:
        if isinstance(scope, ScopeType):
            return scope
        return ScopeType(str(scope))

    def _require_user_id(self, user_id: Optional[str]) -> str:
        if not user_id:
            raise ValueError("user_id is required for local note operations.")
        return user_id

    def _require_workspace_id(self, workspace_id: Optional[str]) -> str:
        if not workspace_id:
            raise ValueError("workspace_id is required for workspace note operations.")
        return workspace_id

    def _require_sync_scope_service(self) -> Any:
        if self.sync_scope_service is None:
            raise ValueError("Sync scope service is unavailable.")
        return self.sync_scope_service

    def _organization_profile_scope(
        self,
        explicit: Optional[Mapping[str, Any]],
        *,
        resolved_profile: Any = None,
    ) -> dict[str, Any] | None:
        if resolved_profile is not None:
            # TASK-34000.116: resolved once, before the caller's transactions
            # (``resolve_local_note_keyword_profile``); nothing is read here.
            if explicit is not None:
                raise ValueError("Pass a Sync v2 profile or a resolved one, not both.")
            scope = resolved_profile.scope
            return None if scope is None else dict(scope)
        if self.organization_sync_service is None:
            return self._sync_v2_profile_scope(explicit)
        normalized = (
            self._sync_v2_profile_scope(explicit) if explicit is not None else None
        )
        if explicit is not None and normalized is None:
            raise ValueError("Invalid Sync v2 profile scope.")
        return self.organization_sync_service.resolve_profile_scope(normalized)

    def _enforce_policy(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        self.policy_enforcer.require_allowed(action_id=action_id)

    def _note_action_id(self, scope: ScopeType, action: str) -> str:
        suffix = {
            ScopeType.LOCAL_NOTE: "local",
            ScopeType.SERVER_NOTE: "server",
            ScopeType.WORKSPACE: "workspace",
        }[scope]
        return f"notes.{action}.{suffix}"

    @staticmethod
    def _graph_action_id(action: str) -> str:
        return f"notes.graph.{action}.server"

    @staticmethod
    def _workspace_action_id(action: str) -> str:
        return f"notes.workspace.{action}.server"

    def _require_server_graph_scope(self, scope: ScopeType | str) -> None:
        if self._normalize_scope(scope) != ScopeType.SERVER_NOTE:
            raise ValueError("Notes graph operations are currently server-backed.")

    def list_unsupported_capabilities(
        self, *, scope: ScopeType | str
    ) -> list[dict[str, Any]]:
        normalized_scope = self._normalize_scope(scope)
        if normalized_scope == ScopeType.LOCAL_NOTE:
            return [dict(_LOCAL_GRAPH_UNSUPPORTED_CAPABILITY)]
        if normalized_scope == ScopeType.WORKSPACE:
            return [dict(_WORKSPACE_GRAPH_UNSUPPORTED_CAPABILITY)]
        return []

    def note_folder_capabilities(
        self, *, scope: ScopeType | str
    ) -> list[NoteFolderCapability]:
        """Return folder-operation availability for one note scope.

        Args:
            scope: Note scope whose folder capabilities should be described.

        Returns:
            One capability record for each supported folder operation.
        """
        normalized_scope = self._normalize_folder_scope(scope)
        if (
            normalized_scope == ScopeType.LOCAL_NOTE
            and self.folder_repository is not None
        ):
            return [
                NoteFolderCapability(operation=operation, supported=True)
                for operation in _NOTE_FOLDER_OPERATIONS
            ]
        if normalized_scope == ScopeType.LOCAL_NOTE:
            reason_code = "local_store_missing"
        elif normalized_scope == ScopeType.SERVER_NOTE:
            reason_code = "server_contract_missing"
        else:
            reason_code = "scope_not_supported"
        return [
            NoteFolderCapability(
                operation=operation,
                supported=False,
                reason_code=reason_code,
                user_message=_NOTE_FOLDER_CAPABILITY_MESSAGES[reason_code],
            )
            for operation in _NOTE_FOLDER_OPERATIONS
        ]

    def _normalize_folder_scope(self, scope: ScopeType | str) -> ScopeType | None:
        try:
            return self._normalize_scope(scope)
        except ValueError:
            return None

    async def list_note_folder_children(
        self,
        *,
        scope: ScopeType | str,
        parent_id: str | None,
        limit: int,
        offset: int,
        user_id: str | None = None,
    ) -> NoteFolderPage:
        """List a bounded page of direct local folder children."""
        repository = self._folder_repository_for_action(
            scope=scope,
            user_id=user_id,
            action="list",
            operation="list",
        )
        return await self._run_folder_repository(
            repository.list_children,
            parent_id=parent_id,
            limit=limit,
            offset=offset,
        )

    async def page_note_folder_children(
        self,
        *,
        scope: ScopeType | str,
        parent_id: str | None,
        limit: int,
        offset: int,
        user_id: str | None = None,
    ) -> NoteFolderChildPage:
        """Page direct child folders through the local repository boundary.

        Args:
            scope: Note scope to query.
            parent_id: Exact parent identifier, or ``None`` for root folders.
            limit: Maximum folders to return.
            offset: Zero-based folder offset.
            user_id: Local database user identifier.

        Returns:
            The repository's exact child-folder page.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.page_child_folders,
            parent_id=parent_id,
            limit=limit,
            offset=offset,
        )

    async def page_note_placements(
        self,
        *,
        scope: ScopeType | str,
        parent_id: str | None,
        limit: int,
        offset: int,
        user_id: str | None = None,
        order: str = "title",
    ) -> NotePlacementPage:
        """Page note placements through the local repository boundary.

        Args:
            scope: Note scope to query.
            parent_id: Exact folder identifier, or ``None`` for Unfiled notes.
            limit: Maximum placements to return.
            offset: Zero-based placement offset.
            user_id: Local database user identifier.
            order: Placement order the caller is browsing in (task-32172).

        Returns:
            The repository's exact placement page.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.page_note_placements,
            parent_id=parent_id,
            limit=limit,
            offset=offset,
            order=order,
        )

    async def locate_note_tree_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        page_size: int,
        user_id: str | None = None,
    ) -> NoteTreeLocation | None:
        """Locate one folder in the exact paged note tree.

        Args:
            scope: Note scope to query.
            folder_id: Exact active folder identifier.
            page_size: Folder page size used by the tree.
            user_id: Local database user identifier.

        Returns:
            The repository's exact tree location, or ``None`` when absent.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.locate_note_tree_folder,
            folder_id=folder_id,
            page_size=page_size,
        )

    async def locate_note_tree_placement(
        self,
        *,
        scope: ScopeType | str,
        note_id: str,
        page_size: int,
        preferred_folder_id: str | None = None,
        preferred_membership_id: str | None = None,
        user_id: str | None = None,
        order: str = "title",
    ) -> NoteTreeLocation | None:
        """Locate one preferred note placement in the exact paged tree.

        Args:
            scope: Note scope to query.
            note_id: Exact active note identifier.
            page_size: Placement page size used by the tree.
            preferred_folder_id: Folder to prefer after exact membership lookup.
            preferred_membership_id: Exact surviving membership to prefer.
            user_id: Local database user identifier.
            order: Placement order the tree is paging in; the returned
                offset is ranked in it (task-32172).

        Returns:
            The repository's exact tree location, or ``None`` when absent.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.locate_note_tree_placement,
            note_id=note_id,
            page_size=page_size,
            preferred_folder_id=preferred_folder_id,
            preferred_membership_id=preferred_membership_id,
            order=order,
        )

    async def load_note_tree_mutation_context(
        self,
        *,
        scope: ScopeType | str,
        folder_ids: Iterable[str] = (),
        note_ids: Iterable[str] = (),
        include_folder_subtrees: bool = False,
        user_id: str | None = None,
    ) -> NoteTreeMutationContext:
        """Load folder branches affected by note-tree mutations.

        Args:
            scope: Note scope to query.
            folder_ids: Active or recently changed folder identifiers.
            note_ids: Notes whose active placement parents are needed.
            include_folder_subtrees: Whether affected subtrees are included.
            user_id: Local database user identifier.

        Returns:
            The repository's exact mutation context.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.load_note_tree_mutation_context,
            folder_ids=folder_ids,
            note_ids=note_ids,
            include_folder_subtrees=include_folder_subtrees,
        )

    async def search_note_tree_placements(
        self,
        *,
        scope: ScopeType | str,
        query: str,
        limit: int,
        offset: int,
        user_id: str | None = None,
    ) -> NotePlacementPage:
        """Search exact paged note placements through the local repository.

        Args:
            scope: Note scope to query.
            query: Plain text matched against notes and folder paths.
            limit: Maximum placements to return.
            offset: Zero-based placement offset.
            user_id: Local database user identifier.

        Returns:
            The repository's exact matching placement page.

        Raises:
            ValueError: If a local user identifier is missing.
            FolderCapabilityError: If the scope cannot list note folders.
            PolicyDeniedError: If runtime policy denies folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.search_note_tree_placements,
            query=query,
            limit=limit,
            offset=offset,
        )

    def _folder_repository_for_action(
        self,
        *,
        scope: ScopeType | str,
        user_id: str | None,
        action: str,
        operation: FolderCapabilityName,
    ) -> Any:
        normalized_scope = self._normalize_folder_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            self._raise_folder_capability_error(
                scope=scope,
                operation=operation,
            )
        self._require_user_id(user_id)
        self._enforce_policy(self._note_action_id(normalized_scope, action))
        if self.folder_repository is None:
            self._raise_folder_capability_error(
                scope=normalized_scope,
                operation=operation,
            )
        return self.folder_repository

    @staticmethod
    async def _run_folder_repository(method: Any, *args: Any, **kwargs: Any) -> Any:
        """Run one synchronous local folder repository operation off-loop."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        return await asyncio.to_thread(run_finite_local_worker, method, *args, **kwargs)

    def _raise_folder_capability_error(
        self,
        *,
        scope: ScopeType | str,
        operation: FolderCapabilityName,
    ) -> NoReturn:
        capability = next(
            item
            for item in self.note_folder_capabilities(scope=scope)
            if item.operation == operation
        )
        raise FolderCapabilityError(
            reason_code=capability.reason_code,
            user_message=capability.user_message,
        )

    async def load_note_folder_tree_batch(
        self,
        *,
        scope: ScopeType | str,
        expanded_folder_ids: Sequence[str],
        note_limit: int,
        note_offset: int = 0,
        folder_limit: int = 500,
        folder_offset: int = 0,
        membership_limit: int = 1000,
        membership_offset: int = 0,
        load_notes: bool = True,
        user_id: str | None = None,
    ) -> NoteFolderPage:
        """Load one bounded local folder-tree page off the event loop.

        Args:
            scope: Note scope to query.
            expanded_folder_ids: Folders whose immediate contents should load.
            note_limit: Maximum notes in the page.
            note_offset: Offset into the note page.
            folder_limit: Maximum child folders in the page.
            folder_offset: Offset into the folder page.
            membership_limit: Maximum memberships in the page.
            membership_offset: Offset into the membership page.
            load_notes: Whether to query notes and memberships for this page.
            user_id: Local database user identifier.

        Returns:
            The normalized bounded folder-tree page.

        Raises:
            FolderCapabilityError: If the scope does not support folder listing.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.load_tree_batch,
            expanded_folder_ids=expanded_folder_ids,
            note_limit=note_limit,
            note_offset=note_offset,
            folder_limit=folder_limit,
            folder_offset=folder_offset,
            membership_limit=membership_limit,
            membership_offset=membership_offset,
            load_notes=load_notes,
        )

    async def page_note_folders(
        self,
        *,
        scope: ScopeType | str,
        query: str,
        limit: int,
        offset: int,
        exclude_subtree_of: str | None = None,
        user_id: str | None = None,
    ) -> NoteFolderChildPage:
        """Page every active folder at any depth, narrowed by a path query.

        TASK-34000.28 (N-23): the seam the Library folder pickers page, so a
        nested folder is offered whether or not the tree has loaded it.

        Args:
            scope: Note scope to query.
            query: Breadcrumb text matched anywhere in a folder's path; empty
                lists every active folder.
            limit: Maximum folders to return.
            offset: Zero-based offset into the path order.
            exclude_subtree_of: A folder offered neither itself nor beneath
                itself (the folder being moved).
            user_id: Local database user identifier.

        Returns:
            The repository's exact page of matching folders.

        Raises:
            FolderCapabilityError: If the scope cannot list note folders.
            FolderValidationError: If the query or a page bound is invalid.
        """
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.page_folders,
            query=query,
            limit=limit,
            offset=offset,
            exclude_subtree_of=exclude_subtree_of,
        )

    async def create_note_folder(
        self,
        *,
        scope: ScopeType | str,
        name: str,
        parent_id: str | None,
        user_id: str | None = None,
        sync_v2_profile: Mapping[str, Any] | None = None,
    ) -> NoteFolder:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="create", operation="create"
        )
        if self.organization_sync_service is not None:
            profile_scope = self._organization_profile_scope(sync_v2_profile)
            if profile_scope is not None:
                return await self._run_folder_repository(
                    self.organization_sync_service.create_folder,
                    folder_repository=repository,
                    name=name,
                    parent_id=parent_id,
                    **profile_scope,
                )
        return await self._run_folder_repository(
            repository.create_folder, name=name, parent_id=parent_id
        )

    async def get_note_folder_by_path_for_sync(
        self,
        *,
        scope: ScopeType | str,
        path_segments: Sequence[str],
        user_id: str | None = None,
    ) -> NoteFolder | None:
        """Read one exact active local folder for lasting-sync recovery."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.get_folder_by_path,
            tuple(path_segments),
        )

    async def get_note_folder_by_id_for_sync(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        include_deleted: bool = True,
        user_id: str | None = None,
    ) -> NoteFolder | None:
        """Read one exact local folder ID, including tombstones when requested."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.get_folder,
            folder_id,
            include_deleted=include_deleted,
        )

    async def has_managed_note_folder_ownership_for_sync(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        user_id: str | None = None,
    ) -> bool:
        """Classify one exact local folder as manual or sync-managed."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.has_managed_folder_ownership,
            folder_id,
        )

    async def create_manual_note_folder_for_sync(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        name: str,
        parent_id: str | None,
        user_id: str | None = None,
    ) -> NoteFolder:
        """Create one caller-identified local manual folder for recovery."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="create", operation="create"
        )
        return await self._run_folder_repository(
            repository.create_folder,
            folder_id=folder_id,
            name=name,
            parent_id=parent_id,
        )

    async def get_manual_note_placement_for_sync(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        note_id: str,
        include_deleted: bool = True,
        user_id: str | None = None,
    ) -> tuple[NoteFolderMembership, bool] | None:
        """Read one exact local manual placement and its deletion state."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="membership"
        )
        return await self._run_folder_repository(
            repository.get_exact_manual_membership,
            folder_id=folder_id,
            note_id=note_id,
            include_deleted=include_deleted,
        )

    async def list_note_placements_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_id: str,
        user_id: str | None = None,
    ) -> tuple[NoteFolderMembership, ...]:
        """Read every active local placement for one conflict-copy note."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="membership"
        )
        return await self._run_folder_repository(
            repository.list_memberships,
            note_ids=(note_id,),
            include_inactive=True,
        )

    async def create_manual_note_placement_for_sync(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        note_id: str,
        expected_note_version: int,
        user_id: str | None = None,
    ) -> NoteFolderMembership:
        """Create one exact active manual placement for lasting-sync recovery."""

        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="membership"
        )
        return await self._run_folder_repository(
            repository.attach_manual,
            folder_id=folder_id,
            note_id=note_id,
            expected_note_version=expected_note_version,
        )

    async def load_note_folder_search(
        self,
        *,
        scope: ScopeType | str,
        note_ids: Sequence[str],
        folder_query: str = "",
        user_id: str | None = None,
    ) -> NoteFolderPage:
        """Load matching placements and ancestors for a bounded note search."""
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="list"
        )
        return await self._run_folder_repository(
            repository.load_tree_search,
            note_ids=tuple(note_ids),
            folder_query=folder_query,
        )

    async def rename_note_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        name: str,
        expected_version: int,
        user_id: str | None = None,
        sync_v2_profile: Mapping[str, Any] | None = None,
    ) -> FolderMutationResult:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="rename"
        )
        return await self._run_organization_folder_mutation(
            repository=repository,
            service_method="rename_folder",
            sync_v2_profile=sync_v2_profile,
            folder_id=folder_id,
            name=name,
            expected_version=expected_version,
        )

    async def move_note_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        parent_id: str | None,
        expected_version: int,
        user_id: str | None = None,
        sync_v2_profile: Mapping[str, Any] | None = None,
    ) -> FolderMutationResult:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="move"
        )
        return await self._run_organization_folder_mutation(
            repository=repository,
            service_method="move_folder",
            sync_v2_profile=sync_v2_profile,
            folder_id=folder_id,
            parent_id=parent_id,
            expected_version=expected_version,
        )

    async def delete_note_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        expected_version: int,
        user_id: str | None = None,
        sync_v2_profile: Mapping[str, Any] | None = None,
    ) -> FolderMutationResult:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="delete", operation="delete"
        )
        return await self._run_organization_folder_mutation(
            repository=repository,
            service_method="delete_folder",
            sync_v2_profile=sync_v2_profile,
            folder_id=folder_id,
            expected_version=expected_version,
        )

    async def restore_note_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        expected_version: int,
        user_id: str | None = None,
        sync_v2_profile: Mapping[str, Any] | None = None,
    ) -> FolderMutationResult:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="restore"
        )
        return await self._run_organization_folder_mutation(
            repository=repository,
            service_method="restore_folder",
            sync_v2_profile=sync_v2_profile,
            folder_id=folder_id,
            expected_version=expected_version,
        )

    async def _run_organization_folder_mutation(
        self,
        *,
        repository: Any,
        service_method: str,
        sync_v2_profile: Mapping[str, Any] | None,
        **arguments: Any,
    ) -> Any:
        if self.organization_sync_service is None:
            repository_method = {
                "rename_folder": "rename_folder",
                "move_folder": "move_folder",
                "delete_folder": "soft_delete_folder",
                "restore_folder": "restore_folder",
            }[service_method]
            return await self._run_folder_repository(
                getattr(repository, repository_method), **arguments
            )
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if profile_scope is None:
            repository_method = {
                "rename_folder": "rename_folder",
                "move_folder": "move_folder",
                "delete_folder": "soft_delete_folder",
                "restore_folder": "restore_folder",
            }[service_method]
            return await self._run_folder_repository(
                getattr(repository, repository_method), **arguments
            )
        return await self._run_folder_repository(
            getattr(self.organization_sync_service, service_method),
            folder_repository=repository,
            **profile_scope,
            **arguments,
        )

    async def attach_note_to_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        note_id: str,
        user_id: str | None = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> NoteFolderMembership:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="membership"
        )
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if self.organization_sync_service is not None and profile_scope is not None:
            return await self._run_folder_repository(
                self.organization_sync_service.attach_folder_link,
                folder_repository=repository,
                folder_id=folder_id,
                note_id=note_id,
                **profile_scope,
            )
        return await self._run_folder_repository(
            repository.attach_manual, folder_id=folder_id, note_id=note_id
        )

    async def detach_note_from_folder(
        self,
        *,
        scope: ScopeType | str,
        folder_id: str,
        note_id: str,
        expected_version: int,
        user_id: str | None = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="membership"
        )
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if self.organization_sync_service is not None and profile_scope is not None:
            return await self._run_folder_repository(
                self.organization_sync_service.detach_folder_link,
                folder_repository=repository,
                folder_id=folder_id,
                note_id=note_id,
                expected_version=expected_version,
                **profile_scope,
            )
        return await self._run_folder_repository(
            repository.detach_manual,
            folder_id=folder_id,
            note_id=note_id,
            expected_version=expected_version,
        )

    async def convert_note_folder_owner_to_manual(
        self,
        *,
        scope: ScopeType | str,
        owner_id: str,
        user_id: str | None = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> int:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="membership"
        )
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if self.organization_sync_service is not None and profile_scope is not None:
            return await self._run_folder_repository(
                self.organization_sync_service.mutate_managed_folder_links,
                folder_repository=repository,
                mutation_method="convert_owner_to_manual",
                owner_id=owner_id,
                **profile_scope,
            )
        return await self._run_folder_repository(
            repository.convert_owner_to_manual, owner_id=owner_id
        )

    async def remove_note_folder_owner_memberships(
        self,
        *,
        scope: ScopeType | str,
        owner_id: str,
        user_id: str | None = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> int:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="update", operation="membership"
        )
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if self.organization_sync_service is not None and profile_scope is not None:
            return await self._run_folder_repository(
                self.organization_sync_service.mutate_managed_folder_links,
                folder_repository=repository,
                mutation_method="remove_owner_memberships",
                owner_id=owner_id,
                **profile_scope,
            )
        return await self._run_folder_repository(
            repository.remove_owner_memberships, owner_id=owner_id
        )

    async def list_note_folder_restore_reviews(
        self,
        *,
        scope: ScopeType | str,
        user_id: str | None = None,
    ) -> tuple[RestoredManagedMembershipReview, ...]:
        repository = self._folder_repository_for_action(
            scope=scope, user_id=user_id, action="list", operation="membership"
        )
        return await self._run_folder_repository(repository.list_restore_reviews)

    async def reconcile_note_folder_owner_memberships(
        self,
        *,
        scope: ScopeType | str,
        owner_id: str,
        desired: Sequence[tuple[str, str]],
        user_id: str | None = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
        return_memberships: bool = True,
    ) -> tuple[NoteFolderMembership, ...]:
        """Converge one owner's placements, optionally returning the active rows."""

        repository = self._folder_repository_for_action(
            scope=scope,
            user_id=user_id,
            action="update",
            operation="membership",
        )
        arguments = {"owner_id": owner_id, "desired": tuple(desired)}
        if not return_memberships:
            arguments["return_memberships"] = False
        profile_scope = self._organization_profile_scope(sync_v2_profile)
        if self.organization_sync_service is not None and profile_scope is not None:
            return await self._run_folder_repository(
                self.organization_sync_service.mutate_managed_folder_links,
                folder_repository=repository,
                mutation_method="reconcile_managed",
                **arguments,
                **profile_scope,
            )
        return await self._run_folder_repository(repository.reconcile_managed, **arguments)

    def record_sync_mirror_report(
        self,
        *,
        scope: ScopeType | str,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_id: str | None = None,
        local_records: list[dict[str, Any]] | None = None,
        remote_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        normalized_scope = self._normalize_scope(scope)
        if normalized_scope == ScopeType.LOCAL_NOTE:
            raise ValueError(
                "Local note mirror reports require a server or workspace scope."
            )
        if normalized_scope == ScopeType.WORKSPACE:
            workspace_id = self._require_workspace_id(workspace_id)
            domain = "workspace_notes"
            entity_type = "workspace_note"
        else:
            domain = "notes"
            entity_type = "note"
            workspace_id = None

        return self._require_sync_scope_service().record_dry_run_mirror_report(
            mode="server",
            domain=domain,
            entity_type=entity_type,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_id,
            local_records=local_records or [],
            remote_records=remote_records or [],
        )

    @staticmethod
    def _normalize_keywords(keywords: Optional[Sequence[str]]) -> list[str]:
        if keywords is None:
            return []
        normalized: list[str] = []
        seen: set[str] = set()
        for item in keywords:
            text = str(item).strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(text)
        return normalized

    def _sync_local_note_keywords(
        self,
        *,
        user_id: str,
        note_id: Any,
        keywords: Optional[Sequence[str]],
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
        cursor: Any = None,
        resolved_profile: Any = None,
    ) -> list[str]:
        normalized_keywords = self._normalize_keywords(keywords)
        profile_scope = self._organization_profile_scope(
            sync_v2_profile, resolved_profile=resolved_profile
        )
        if self.organization_sync_service is not None and profile_scope is not None:
            notes_db_getter = getattr(self.local_notes_service, "notes_db", None)
            notes_db = notes_db_getter(user_id) if callable(notes_db_getter) else None
            resolved: dict[str, Any] = {}
            if resolved_profile is not None:
                resolved["resolved_profile"] = resolved_profile
            result = self.organization_sync_service.sync_subject_keywords(
                subject_type="note",
                subject_id=str(note_id),
                keywords=normalized_keywords,
                notes_db=notes_db,
                cursor=cursor,
                **resolved,
                **profile_scope,
            )
            if result is not None:
                return result
        service = self.local_notes_service
        required_methods = (
            "get_keywords_for_note",
            "get_keyword_by_text",
            "add_keyword",
            "link_note_to_keyword",
            "unlink_note_from_keyword",
        )
        if service is None or not all(
            hasattr(service, name) for name in required_methods
        ):
            return normalized_keywords

        requested_keyword_map = {
            keyword.lower(): keyword for keyword in normalized_keywords
        }
        existing_keyword_rows = service.get_keywords_for_note(user_id, note_id) or []
        existing_keyword_map = {
            str(row.get("keyword", "")).strip().lower(): row.get("id")
            for row in existing_keyword_rows
            if row.get("id") is not None and str(row.get("keyword", "")).strip()
        }

        for keyword_key, keyword_text in requested_keyword_map.items():
            if keyword_key in existing_keyword_map:
                continue
            keyword_row = service.get_keyword_by_text(user_id, keyword_text)
            keyword_id = (
                keyword_row.get("id") if isinstance(keyword_row, dict) else None
            )
            if keyword_id is None:
                keyword_id = service.add_keyword(user_id, keyword_text)
            if keyword_id is not None:
                service.link_note_to_keyword(user_id, note_id, keyword_id)

        for existing_keyword_key, existing_keyword_id in existing_keyword_map.items():
            if existing_keyword_key in requested_keyword_map:
                continue
            service.unlink_note_from_keyword(user_id, note_id, existing_keyword_id)

        return normalized_keywords

    def change_local_note_keyword(
        self,
        *,
        user_id: Optional[str],
        note_id: Any,
        keyword: str,
        remove: bool = False,
        cursor: Any = None,
        resolved_profile: Any = None,
    ) -> bool:
        """Add or remove ONE keyword on one local note, keeping the rest.

        PR #3423 review I-2: the Library's bulk Add/Remove keyword wrote
        plain database links, so on a Sync v2 device the change never left
        it. This applies the note's current keyword set plus or minus
        ``keyword`` through ``_sync_local_note_keywords`` -- the editor's
        own keyword save -- so the change passes the same policy gate and,
        on a ready Sync v2 profile, records the same organization intents (a
        ``notes.keyword`` resource for a new keyword, a
        ``notes.keyword_link`` intent per link).

        Synchronous: it joins the caller's Notes transaction
        (``note_transaction``) through ``cursor``, on the caller's thread.
        Matching ignores case, as the keyword field does.

        Args:
            user_id: Local Notes user identity.
            note_id: The note to change.
            keyword: The one keyword to add or remove.
            remove: Remove ``keyword`` instead of adding it.
            cursor: The open Notes transaction's cursor, when there is one.
            resolved_profile: A ``resolve_local_note_keyword_profile``
                result (TASK-34000.116): the Sync v2 profile is then taken
                from it, with no ``SyncStateRepository`` read. Omitted, it is
                resolved here, as the editor's save resolves it.

        Returns:
            ``True`` when the note's keywords changed; ``False`` when it
            already had (or never had) the keyword.

        Raises:
            PolicyDeniedError: If runtime policy refuses local note updates.
            ValueError: If ``user_id`` or ``keyword`` is missing, or a Sync
                v2 profile's Notes organization group is not ready.
        """
        self._enforce_policy(self._note_action_id(ScopeType.LOCAL_NOTE, "update"))
        local_user_id = self._require_user_id(user_id)
        text = str(keyword or "").strip()
        if not text:
            raise ValueError("A keyword is required.")
        key = text.casefold()
        rows = self.local_notes_service.get_keywords_for_note(
            local_user_id, str(note_id)
        )
        current = [
            str(row.get("keyword") or "").strip()
            for row in rows or ()
            if isinstance(row, Mapping) and str(row.get("keyword") or "").strip()
        ]
        has_keyword = any(existing.casefold() == key for existing in current)
        if remove and not has_keyword:
            return False
        if not remove and has_keyword:
            return False
        self._sync_local_note_keywords(
            user_id=local_user_id,
            note_id=note_id,
            keywords=(
                [existing for existing in current if existing.casefold() != key]
                if remove
                else [*current, text]
            ),
            cursor=cursor,
            resolved_profile=resolved_profile,
        )
        return True

    def resolve_local_note_keyword_profile(self, *, user_id: Optional[str]) -> Any:
        """Resolve the Sync v2 profile once for a run of keyword changes.

        TASK-34000.116 (PR #3423 re-review N-1): the Library's bulk Add or
        Remove keyword calls this before its per-note write transactions,
        outside all of them, and passes the result to every
        ``change_local_note_keyword`` as ``resolved_profile``. Each note then
        makes no ``SyncStateRepository`` read while it holds the ChaChaNotes
        write lock; before, each paid four (about 0.12 s), so the lock was
        held for nearly the whole run.

        The group's readiness is checked here once, so a group that is not
        ready refuses the whole run before any note is written. Each change
        still checks it again inside its own transaction, from the Notes
        database's checkpoint row (no profile read), so a group that stops
        being ready part-way refuses the notes after that point.

        Args:
            user_id: Local Notes user identity.

        Returns:
            The resolution to pass back, or ``None`` when no Notes
            organization sync is wired (a change then reads no profile).

        Raises:
            ValueError: If ``user_id`` is missing, more than one local-first
                profile needs explicit routing, or the Notes organization
                group is not ready.
        """
        organization = self.organization_sync_service
        if organization is None:
            return None
        local_user_id = self._require_user_id(user_id)
        resolved = organization.resolve_profile()
        if resolved.profile is not None:
            notes_db_getter = getattr(self.local_notes_service, "notes_db", None)
            notes_db = (
                notes_db_getter(local_user_id) if callable(notes_db_getter) else None
            )
            owner = (
                organization.for_notes_db(notes_db)
                if notes_db is not None
                else organization
            )
            owner.require_ready(resolved)
        return resolved

    @staticmethod
    def _note_id(note: Mapping[str, Any]) -> str:
        return str(note.get("id") or note.get("uuid") or "")

    @staticmethod
    def _keyword_id(keyword: Mapping[str, Any]) -> str:
        value = keyword.get("id")
        if value is None:
            value = keyword.get("uuid") or keyword.get("keyword") or keyword.get("text")
        return str(value)

    @staticmethod
    def _keyword_label(keyword: Mapping[str, Any]) -> str:
        return str(
            keyword.get("keyword") or keyword.get("text") or keyword.get("name") or ""
        )

    def _build_local_notes_graph(
        self,
        *,
        user_id: str,
        center_note_id: Optional[str] = None,
        edge_types: Optional[Sequence[str]] = None,
        max_nodes: Optional[int] = None,
        max_edges: Optional[int] = None,
        max_degree: Optional[int] = None,
        **_: Any,
    ) -> dict[str, Any]:
        service = self.local_notes_service
        node_limit = max(1, int(max_nodes or 50))
        edge_limit = max(0, int(200 if max_edges is None else max_edges))
        degree_limit = max(1, int(max_degree or 50))
        edge_type_filter = {str(edge_type) for edge_type in edge_types or []}
        include_tag_edges = not edge_type_filter or "tag_membership" in edge_type_filter
        include_manual_edges = not edge_type_filter or "manual" in edge_type_filter

        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[str, dict[str, Any]] = {}
        truncated_by: set[str] = set()

        def add_node(node: dict[str, Any]) -> bool:
            node_id = str(node.get("id") or "")
            if not node_id:
                return False
            if node_id in nodes:
                return True
            if len(nodes) >= node_limit:
                truncated_by.add("max_nodes")
                return False
            nodes[node_id] = node
            return True

        def add_note_node(note: Mapping[str, Any]) -> bool:
            note_id = self._note_id(note)
            return add_node(
                {
                    "id": note_id,
                    "type": "note",
                    "label": str(note.get("title") or note_id),
                    "deleted": bool(note.get("deleted", False)),
                    "degree": 0,
                }
            )

        def ensure_note_node(note_id: str) -> bool:
            if note_id in nodes:
                return True
            note = service.get_note_by_id(user_id, note_id)
            if not isinstance(note, Mapping):
                return False
            return add_note_node(note)

        def add_tag_node(keyword: Mapping[str, Any]) -> str | None:
            keyword_id = self._keyword_id(keyword)
            label = self._keyword_label(keyword)
            if not keyword_id or not label:
                return None
            tag_node_id = f"tag:{keyword_id}"
            added = add_node(
                {
                    "id": tag_node_id,
                    "type": "tag",
                    "label": label,
                    "degree": 0,
                    "tag_count": 0,
                }
            )
            return tag_node_id if added else None

        def add_edge(edge: dict[str, Any]) -> None:
            edge_id = str(edge.get("id") or "")
            if not edge_id or edge_id in edges:
                return
            if len(edges) >= edge_limit:
                truncated_by.add("max_edges")
                return
            edges[edge_id] = edge
            for endpoint in (edge.get("source"), edge.get("target")):
                if endpoint in nodes:
                    nodes[str(endpoint)]["degree"] = (
                        int(nodes[str(endpoint)].get("degree") or 0) + 1
                    )
                    if nodes[str(endpoint)].get("type") == "tag":
                        nodes[str(endpoint)]["tag_count"] = (
                            int(nodes[str(endpoint)].get("tag_count") or 0) + 1
                        )

        if center_note_id:
            center_note = service.get_note_by_id(user_id, center_note_id)
            seed_notes = [center_note] if isinstance(center_note, Mapping) else []
        elif hasattr(service, "list_notes"):
            seed_notes = list(
                service.list_notes(user_id, limit=node_limit, offset=0) or []
            )
        else:
            seed_notes = []

        for note in seed_notes:
            if not isinstance(note, Mapping):
                continue
            note_id = self._note_id(note)
            if not add_note_node(note) or not include_tag_edges:
                continue
            keywords = list(service.get_keywords_for_note(user_id, note_id) or [])
            for keyword in keywords:
                if not isinstance(keyword, Mapping):
                    continue
                keyword_id = self._keyword_id(keyword)
                tag_node_id = add_tag_node(keyword)
                if not tag_node_id:
                    continue
                add_edge(
                    {
                        "id": f"local:tag_membership:{note_id}:{keyword_id}",
                        "source": note_id,
                        "target": tag_node_id,
                        "type": "tag_membership",
                        "directed": False,
                        "weight": 1.0,
                        "label": self._keyword_label(keyword),
                    }
                )
                if not center_note_id or not hasattr(service, "get_notes_for_keyword"):
                    continue
                related_notes = service.get_notes_for_keyword(
                    user_id,
                    keyword.get("id"),
                    limit=degree_limit,
                    offset=0,
                )
                for related_note in list(related_notes or []):
                    if not isinstance(related_note, Mapping):
                        continue
                    related_note_id = self._note_id(related_note)
                    if not add_note_node(related_note):
                        continue
                    add_edge(
                        {
                            "id": f"local:tag_membership:{related_note_id}:{keyword_id}",
                            "source": related_note_id,
                            "target": tag_node_id,
                            "type": "tag_membership",
                            "directed": False,
                            "weight": 1.0,
                            "label": self._keyword_label(keyword),
                        }
                    )

        if include_manual_edges and hasattr(service, "list_note_links"):
            manual_links = service.list_note_links(
                user_id,
                center_note_id=center_note_id,
                limit=edge_limit,
            )
            for manual_link in list(manual_links or []):
                if not isinstance(manual_link, Mapping):
                    continue
                source = str(manual_link.get("source") or "")
                target = str(manual_link.get("target") or "")
                if not source or not target:
                    continue
                if not ensure_note_node(source) or not ensure_note_node(target):
                    continue
                add_edge(
                    {
                        "id": str(
                            manual_link.get("id") or f"local:manual:{source}:{target}"
                        ),
                        "source": source,
                        "target": target,
                        "type": "manual",
                        "directed": bool(manual_link.get("directed", False)),
                        "weight": float(manual_link.get("weight", 1.0)),
                        "label": str(
                            (manual_link.get("metadata") or {}).get("label")
                            or "Manual link"
                        ),
                        "metadata": dict(manual_link.get("metadata") or {}),
                    }
                )

        return {
            "nodes": list(nodes.values()),
            "edges": list(edges.values()),
            "truncated": bool(truncated_by),
            "truncated_by": sorted(truncated_by),
            "has_more": bool(truncated_by),
            "cursor": None,
            "limits": {
                "max_nodes": node_limit,
                "max_edges": edge_limit,
                "max_degree": degree_limit,
            },
            "radius_cap_applied": False,
        }

    async def save_note(
        self,
        *,
        scope: ScopeType | str,
        title: str,
        content: str,
        content_language: Any = _LANGUAGE_UNSET,
        note_id: Any = None,
        version: Optional[int] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        keywords: Optional[Sequence[str]] = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
        create_note_id: Optional[str] = None,
        internal_research_owner_proof: Optional[str] = None,
    ) -> Any:
        normalized_scope = self._normalize_scope(scope)
        language_fields = (
            {}
            if content_language is _LANGUAGE_UNSET
            else {"content_language": content_language}
        )
        if normalized_scope == ScopeType.WORKSPACE and language_fields:
            raise ValueError("Workspace note source language is not supported.")
        if create_note_id is not None:
            if normalized_scope != ScopeType.LOCAL_NOTE or note_id is not None:
                raise ValueError(
                    "create_note_id is only valid for new Local Notes records"
                )
            if not isinstance(create_note_id, str) or not create_note_id.strip():
                raise ValueError("create_note_id must be non-blank text")
            create_note_id = create_note_id.strip()
        if internal_research_owner_proof is not None and (
            normalized_scope != ScopeType.LOCAL_NOTE
            or note_id is not None
            or create_note_id is None
        ):
            raise ValueError(
                "Internal Research ownership is only valid for an explicit Local Note create."
            )
        self._enforce_policy(
            self._note_action_id(
                normalized_scope,
                "update" if note_id else "create",
            )
        )
        if normalized_scope == ScopeType.LOCAL_NOTE:
            local_user_id = self._require_user_id(user_id)
            transaction_factory = getattr(
                self.local_notes_service, "note_transaction", None
            )
            owner_transaction = (
                transaction_factory(local_user_id)
                if callable(transaction_factory)
                else nullcontext()
            )
            if note_id:
                keyword_result: list[str] | None = None
                with owner_transaction as owner_cursor:
                    updated = self.local_notes_service.update_note(
                        local_user_id,
                        note_id,
                        {"title": title, "content": content, **language_fields},
                        version,
                    )
                    captured = (
                        self.local_notes_service.get_note_by_id(local_user_id, note_id)
                        if updated
                        else None
                    )
                    if captured is not None:
                        self._capture_local_note_intent(
                            owner_cursor, captured, sync_v2_profile, version
                        )
                    if updated and keywords is not None:
                        keyword_result = self._sync_local_note_keywords(
                            user_id=local_user_id,
                            note_id=note_id,
                            keywords=keywords,
                            sync_v2_profile=sync_v2_profile,
                            cursor=owner_cursor,
                        )
                if updated:
                    self._enqueue_local_note_upsert(
                        sync_v2_profile=sync_v2_profile,
                        note_id=str(note_id),
                        title=title,
                        content=content,
                        content_language=(
                            captured.get("content_language")
                            if captured is not None
                            else None
                        ),
                        status="active",
                        tag_ids=self._tag_ids_for_sync_v2(keywords),
                        base_version=version,
                        entity_version=(version + 1) if version is not None else None,
                    )
                if keywords is None:
                    return updated
                if not updated:
                    return False
                return {
                    "id": note_id,
                    "version": (version + 1) if version is not None else None,
                    "title": title,
                    "content": content,
                    "keywords": keyword_result or [],
                }
            keyword_result = None
            with owner_transaction as owner_cursor:
                created_note_id = self.local_notes_service.add_note(
                    local_user_id,
                    title,
                    content,
                    note_id=create_note_id,
                    **language_fields,
                )
                captured = (
                    self.local_notes_service.get_note_by_id(
                        local_user_id, created_note_id
                    )
                    if created_note_id
                    else None
                )
                if captured is not None:
                    self._capture_local_note_intent(
                        owner_cursor, captured, sync_v2_profile, None
                    )
                if created_note_id and keywords is not None:
                    keyword_result = self._sync_local_note_keywords(
                        user_id=local_user_id,
                        note_id=created_note_id,
                        keywords=keywords,
                        sync_v2_profile=sync_v2_profile,
                        cursor=owner_cursor,
                    )
                if created_note_id and internal_research_owner_proof is not None:
                    add_private_proof = getattr(
                        self.local_notes_service,
                        "add_internal_research_quick_note_owner_proof",
                        None,
                    )
                    if not callable(add_private_proof):
                        raise ValueError(
                            "Local Notes private Research ownership is unavailable."
                        )
                    if not add_private_proof(
                        local_user_id,
                        str(created_note_id),
                        internal_research_owner_proof,
                    ):
                        raise ValueError(
                            "Local Notes private Research ownership did not settle."
                        )
            if not created_note_id:
                return created_note_id
            self._enqueue_local_note_upsert(
                sync_v2_profile=sync_v2_profile,
                note_id=str(created_note_id),
                title=title,
                content=content,
                content_language=(
                    captured.get("content_language") if captured is not None else None
                ),
                status="active",
                tag_ids=self._tag_ids_for_sync_v2(keywords),
                base_version=None,
                entity_version=1,
            )
            if keywords is None:
                return created_note_id
            return {
                "id": created_note_id,
                "version": 1,
                "title": title,
                "content": content,
                "keywords": keyword_result or [],
            }

        if normalized_scope == ScopeType.SERVER_NOTE:
            return await self.server_service.save_server_note(
                **language_fields,
                note_id=note_id,
                title=title,
                content=content,
                keywords=keywords,
                version=version,
            )

        return await self.server_service.save_workspace_note(
            workspace_id=self._require_workspace_id(workspace_id),
            note_id=note_id,
            title=title,
            content=content,
            keywords=keywords,
            version=version,
        )

    async def get_note_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        user_id: str | None = None,
    ) -> Mapping[str, Any]:
        """Read one local note through the normalized sync authority seam."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise RuntimeError("server_contract_missing")
        self._enforce_policy(self._note_action_id(normalized_scope, "detail"))
        record = self.local_notes_service.get_note_by_id(
            self._require_user_id(user_id),
            note_id,
        )
        if not isinstance(record, Mapping):
            raise RuntimeError("note_missing")
        return dict(record)

    async def get_note_version_states_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_ids: Sequence[Any],
        user_id: str | None = None,
    ) -> Mapping[str, Mapping[str, Any]]:
        """Read only (version, deleted) per note id through the sync seam.

        TASK-23027: one narrow bulk read that lets the lasting-sync observer
        decide which bound notes changed without re-selecting every full row.
        Same scope and policy gate as :meth:`get_note_for_sync`. A backing
        service without the bulk projection is served per-note through
        ``get_note_by_id`` (identical answers, original cost).
        """

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise RuntimeError("server_contract_missing")
        self._enforce_policy(self._note_action_id(normalized_scope, "detail"))
        local_user_id = self._require_user_id(user_id)
        bulk_read = getattr(self.local_notes_service, "get_note_version_states", None)
        if callable(bulk_read):
            states = bulk_read(local_user_id, [str(n) for n in note_ids])
            return {str(key): dict(value) for key, value in states.items()}
        result: dict[str, Mapping[str, Any]] = {}
        for note_id in note_ids:
            record = self.local_notes_service.get_note_by_id(
                local_user_id, str(note_id)
            )
            if isinstance(record, Mapping) and "version" in record:
                result[str(note_id)] = {
                    "version": record["version"],
                    "deleted": bool(record.get("deleted", False)),
                }
        return result

    async def replace_note_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        title: str,
        content: str,
        expected_version: int,
        user_id: str | None = None,
    ) -> Mapping[str, Any]:
        """Optimistically replace one local note and read back its fresh state."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise RuntimeError("server_contract_missing")
        self._enforce_policy(self._note_action_id(normalized_scope, "update"))
        local_user_id = self._require_user_id(user_id)
        updated = self.local_notes_service.update_note(
            local_user_id,
            note_id,
            {"title": title, "content": content},
            expected_version,
        )
        if not updated:
            raise RuntimeError("stale_note")
        record = self.local_notes_service.get_note_by_id(local_user_id, note_id)
        if not isinstance(record, Mapping):
            raise RuntimeError("note_verification_failed")
        return dict(record)

    async def create_note_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        title: str,
        content: str,
        keywords: Sequence[str] = (),
        user_id: str | None = None,
    ) -> Mapping[str, Any]:
        """Create one caller-identified local note and verify its authority.

        Args:
            keywords: Keywords to attach to the new note, through the same
                keyword sync every other note write uses (task-32535).
        """

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise RuntimeError("server_contract_missing")
        self._enforce_policy(self._note_action_id(normalized_scope, "create"))
        local_user_id = self._require_user_id(user_id)
        created = self.local_notes_service.add_note(
            local_user_id,
            title,
            content,
            note_id=note_id,
        )
        if str(created or "") != str(note_id):
            raise RuntimeError("note_identity_changed")
        if keywords:
            self._sync_local_note_keywords(
                user_id=local_user_id, note_id=note_id, keywords=keywords
            )
        record = self.local_notes_service.get_note_by_id(local_user_id, note_id)
        if not isinstance(record, Mapping):
            raise RuntimeError("note_verification_failed")
        return dict(record)

    async def delete_note_for_sync(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        expected_version: int,
        user_id: str | None = None,
    ) -> Mapping[str, Any]:
        """Optimistically soft-delete one local sync note and verify its tombstone."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise RuntimeError("server_contract_missing")
        local_user_id = self._require_user_id(user_id)
        deleted = await self.delete_note(
            scope=normalized_scope,
            note_id=note_id,
            version=expected_version,
            user_id=local_user_id,
        )
        if not deleted:
            raise RuntimeError("stale_note")
        record = self.local_notes_service.get_note_by_id(local_user_id, note_id)
        if record is None:
            return {"id": str(note_id), "deleted": True}
        if not isinstance(record, Mapping) or not record.get("deleted"):
            raise RuntimeError("note_verification_failed")
        return dict(record)

    async def delete_note(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        version: int,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "delete"))
        if normalized_scope == ScopeType.LOCAL_NOTE:
            deleted = self.local_notes_service.soft_delete_note(
                self._require_user_id(user_id),
                note_id,
                version,
            )
            if deleted:
                self._enqueue_local_note_delete(
                    sync_v2_profile=sync_v2_profile,
                    note_id=str(note_id),
                    base_version=version,
                    entity_version=version + 1,
                )
            return deleted
        if normalized_scope == ScopeType.SERVER_NOTE:
            return await self.server_service.delete_server_note(note_id, version)
        # (TASK-32893) ``version`` is deliberately NOT forwarded here: unlike
        # the local and server-note scopes above, the workspace-notes DELETE
        # endpoint has no compare-and-set to forward it to. It used to be
        # passed and silently discarded, which read like a guard that existed.
        return await self.server_service.delete_workspace_note(
            self._require_workspace_id(workspace_id),
            note_id,
        )

    async def restore_note(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        version: int,
        user_id: Optional[str] = None,
        sync_v2_profile: Optional[Mapping[str, Any]] = None,
    ) -> Mapping[str, Any]:
        """Restore one deleted local note and return its fresh active record.

        Restore is deliberately local-only: the Library receipt is backed by
        the local ChaChaNotes tombstone contract. Runtime policy treats the
        undelete as the same local mutation authority as an update rather than
        introducing a parallel restore capability absent from the registry.

        Args:
            scope: Note scope; only ``local_note`` is supported.
            note_id: Stable note identity to restore.
            version: Version of the deleted row being restored.
            user_id: Local Notes user identity.
            sync_v2_profile: Optional sync-v2 routing metadata.

        Returns:
            Fresh active note record, including its restored version and tags.

        Raises:
            ValueError: If the scope is not local or ``user_id`` is missing.
            ConflictError: If the note is missing, active, or stale.
            RuntimeError: If restoration or the required read-back fails.
        """
        normalized_scope = self._normalize_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            raise ValueError(
                "Note restore is currently supported for local notes only."
            )
        self._enforce_policy(self._note_action_id(normalized_scope, "update"))
        local_user_id = self._require_user_id(user_id)
        transaction_factory = getattr(
            self.local_notes_service, "note_transaction", None
        )
        with (
            transaction_factory(local_user_id)
            if callable(transaction_factory)
            else nullcontext()
        ) as owner_cursor:
            restored = self.local_notes_service.restore_note(
                local_user_id, note_id, version
            )
            if restored:
                captured = self.local_notes_service.get_note_by_id(
                    local_user_id, note_id
                )
                if captured is not None:
                    self._capture_local_note_intent(
                        owner_cursor, captured, sync_v2_profile, version
                    )
        if not restored:
            raise RuntimeError("The note could not be restored.")

        detail = self.local_notes_service.get_note_by_id(local_user_id, note_id)
        if not isinstance(detail, Mapping):
            raise RuntimeError("The restored note could not be read back.")
        record = dict(detail)
        keywords = self.local_notes_service.get_keywords_for_note(
            local_user_id, note_id
        )
        record["keywords"] = list(keywords or ())
        entity_version = int(record.get("version") or (version + 1))
        restored_keywords = [
            str(keyword.get("keyword") or keyword.get("text") or "")
            for keyword in record["keywords"]
            if isinstance(keyword, Mapping)
            and (keyword.get("keyword") or keyword.get("text"))
        ]
        self._enqueue_local_note_upsert(
            sync_v2_profile=sync_v2_profile,
            note_id=str(note_id),
            title=str(record.get("title") or ""),
            content=str(record.get("content") or ""),
            content_language=record.get("content_language"),
            status="active",
            tag_ids=self._tag_ids_for_sync_v2(restored_keywords),
            base_version=version,
            entity_version=entity_version,
        )
        return record

    async def purge_note(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        version: int | None,
        user_id: Optional[str] = None,
        sync_runtime: Any = None,
    ) -> bool:
        """Delete one note in Recently deleted for good (TASK-34000.29 8b).

        The owner ruled "yes with confimration" (2026-10-29); the Library's
        confirm comes first. Local only, under the same policy authority as
        a delete. Lasting sync is asked HERE, at purge time, whether a sync
        folder still holds the note -- never from the row the Trash painted
        (ruling T8b-c) -- and a check it cannot answer refuses (fail closed).
        The purge itself is ``CharactersRAGDB.hard_delete_note``, off the
        event loop; the note's semantic-index projection is then removed
        from every store on this device, also off the loop and whatever the
        indexing switch says (``remove_purged_note_projection``).

        Args:
            scope: Note scope; only ``local_note`` is supported.
            note_id: The deleted note to purge.
            version: The tombstone version the user confirmed (``None``
                skips the check).
            user_id: Local Notes user identity.
            sync_runtime: The lasting-sync runtime (``None``: no lasting sync
                in this app, so no folder can hold the note).

        Returns:
            ``True`` when the note was purged; ``False`` when it was already
            gone.

        Raises:
            ValueError: If the scope is not local or ``user_id`` is missing.
            NotePurgeRefusedError: If a sync folder holds the note, lasting
                sync cannot say, or the note is live.
            ConflictError: If the tombstone changed since it was shown.
        """
        normalized_scope = self._normalize_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            raise ValueError("Delete forever is supported for local notes only.")
        self._enforce_policy(self._note_action_id(normalized_scope, "delete"))
        local_user_id = self._require_user_id(user_id)
        key = str(note_id)
        if sync_runtime is not None:
            try:
                bound = await sync_runtime.note_sync_bound(key)
            except Exception as error:
                raise NotePurgeRefusedError(
                    reason_code="sync_unknown",
                    user_message=PURGE_REFUSED_SYNC_UNKNOWN,
                ) from error
            if bound:
                raise NotePurgeRefusedError(
                    reason_code="sync_bound", user_message=PURGE_REFUSED_SYNC_BOUND
                )
        from tldw_chatbook.DB.ChaChaNotes_DB import NoteNotInTrashError

        try:
            purged = bool(
                await self._run_folder_repository(
                    self.local_notes_service.hard_delete_note,
                    local_user_id,
                    key,
                    version,
                )
            )
        except NoteNotInTrashError as error:
            raise NotePurgeRefusedError(
                reason_code="not_deleted", user_message=PURGE_REFUSED_NOT_DELETED
            ) from error
        if purged:
            await self._discard_purged_note_sync_history(key)
            # Function-level so this module never imports RAG at load time.
            # ``ingestion_indexing`` itself is light (the Library screen
            # already imports it); the removal loads the heavy RAG modules
            # only on a device with the embeddings deps, in this worker.
            from tldw_chatbook.RAG_Search import ingestion_indexing

            await self._run_folder_repository(
                ingestion_indexing.remove_purged_note_projection, key
            )
        return purged

    async def _discard_purged_note_sync_history(self, note_id: str) -> None:
        """Drop a purged note's queued Sync v2 upserts (review R0, m-2).

        Its delete envelope stays, so a pending server-side delete still
        propagates; no queued upsert pushes the note's title or text after
        the purge (``SyncStateRepository.discard_sync_v2_note_history``).
        With no Sync v2 producer there is no outbox on this device to touch.
        The purge has already committed, so a failure is logged, not raised.
        """
        producer = self.sync_v2_notes_producer
        if producer is None:
            return
        try:
            # Resolved here, on the loop: a deferred producer wires the Notes
            # Sync services on first use, as every other caller of it does.
            repository = getattr(producer, "state_repository", None)
            discard = getattr(repository, "discard_sync_v2_note_history", None)
            if callable(discard):
                await self._run_folder_repository(discard, note_id)
        except Exception as error:  # noqa: BLE001 - the purge already committed
            logger.warning(
                "Dropping a purged note's queued sync upserts failed: {}",
                type(error).__name__,
            )

    async def deleted_notes_purge_scope(
        self,
        note_ids: Sequence[str],
        *,
        sync_runtime: Any = None,
        sync_state: Any = None,
    ) -> dict[str, tuple[bool, bool]]:
        """What Delete forever would leave elsewhere, per note on a Trash page.

        TASK-34000.29 (review R0, m-9): the confirm says so only where it is
        known cheaply, in the page read that is already off the event loop --
        a disconnected sync folder still has the note's file
        (``notes_with_kept_files``), or a sync server accepted a copy
        (``sync_v2_note_ids_on_server``, asked only while a Sync v2 profile
        is active, so a local-only device never opens its sync store). A
        fact that cannot be read adds no clause; the guide states both cases
        for every note.

        Args:
            note_ids: The page's deleted note ids.
            sync_runtime: The lasting-sync runtime, or ``None``.
            sync_state: The Sync v2 state repository, or ``None``.

        Returns:
            ``{note_id: (kept_file, server_copy)}`` for the notes with either.
        """
        ids = [str(note_id) for note_id in note_ids if note_id]
        if not ids:
            return {}
        kept: set[str] = set()
        ask = getattr(sync_runtime, "notes_with_kept_files", None)
        if callable(ask):
            try:
                kept = set(await ask(ids))
            except Exception:  # noqa: BLE001 - no clause; the guide says it
                kept = set()
        on_server: set[str] = set()
        read = getattr(sync_state, "sync_v2_note_ids_on_server", None)
        if self.sync_v2_notes_producer is not None and callable(read):
            try:
                on_server = set(await self._run_folder_repository(read, ids))
            except Exception:  # noqa: BLE001 - no clause; the guide says it
                on_server = set()
        return {
            note_id: (note_id in kept, note_id in on_server)
            for note_id in ids
            if note_id in kept or note_id in on_server
        }

    async def live_local_note_ids(
        self, note_ids: Sequence[str], *, user_id: Optional[str] = None
    ) -> set[str]:
        """Return which of ``note_ids`` are live local notes (TASK-34000.29, I-1).

        Library semantic search asks this once per result page and drops any
        note hit outside the answer: a note deleted for good, or one in
        Recently deleted. One query, off the event loop.

        Args:
            note_ids: Candidate note ids from one result page.
            user_id: Local Notes user identity.

        Returns:
            The ids whose note exists and is not deleted.

        Raises:
            ValueError: If ``user_id`` is missing.
            CharactersRAGDBError: If the database cannot answer.
        """
        self._enforce_policy(self._note_action_id(ScopeType.LOCAL_NOTE, "list"))
        local_user_id = self._require_user_id(user_id)
        ids = [str(note_id) for note_id in note_ids]
        if not ids:
            return set()
        return set(
            await self._run_folder_repository(
                self.local_notes_service.live_note_ids, local_user_id, ids
            )
        )

    def _capture_local_note_intent(
        self,
        cursor: Any,
        note: Mapping[str, Any],
        sync_v2_profile: Mapping[str, Any] | None,
        base_version: int | None,
    ) -> None:
        scope = self._sync_v2_profile_scope(sync_v2_profile)
        capture = getattr(self.sync_v2_notes_producer, "capture_note_intent", None)
        if scope is not None and cursor is not None and callable(capture):
            capture(cursor=cursor, note=note, base_version=base_version, **scope)

    def _enqueue_local_note_upsert(
        self,
        *,
        sync_v2_profile: Optional[Mapping[str, Any]],
        note_id: str,
        title: str,
        content: str,
        content_language: Any = _LANGUAGE_UNSET,
        status: str,
        tag_ids: Optional[list[str]],
        base_version: Optional[int],
        entity_version: Optional[int],
    ) -> None:
        profile_scope = self._sync_v2_profile_scope(sync_v2_profile)
        if self.sync_v2_notes_producer is None or profile_scope is None:
            return
        try:
            self.sync_v2_notes_producer.enqueue_note_upsert(
                server_profile_id=profile_scope["server_profile_id"],
                authenticated_principal_id=profile_scope["authenticated_principal_id"],
                workspace_scope=profile_scope["workspace_scope"],
                note_id=note_id,
                title=title,
                content=content,
                **(
                    {"content_language": content_language}
                    if content_language is not _LANGUAGE_UNSET
                    else {}
                ),
                status=status,
                tag_ids=tag_ids,
                base_version=base_version,
                entity_version=entity_version,
            )
        except Exception:
            logger.exception(
                "Failed to enqueue Sync v2 note upsert after local mutation",
                server_profile_id=profile_scope["server_profile_id"],
                authenticated_principal_id=profile_scope["authenticated_principal_id"],
                workspace_scope=profile_scope["workspace_scope"],
                note_id=note_id,
                base_version=base_version,
                entity_version=entity_version,
            )

    def _enqueue_local_note_delete(
        self,
        *,
        sync_v2_profile: Optional[Mapping[str, Any]],
        note_id: str,
        base_version: int,
        entity_version: int,
    ) -> None:
        profile_scope = self._sync_v2_profile_scope(sync_v2_profile)
        if self.sync_v2_notes_producer is None or profile_scope is None:
            return
        try:
            self.sync_v2_notes_producer.enqueue_note_delete(
                server_profile_id=profile_scope["server_profile_id"],
                authenticated_principal_id=profile_scope["authenticated_principal_id"],
                workspace_scope=profile_scope["workspace_scope"],
                note_id=note_id,
                base_version=base_version,
                entity_version=entity_version,
            )
        except Exception:
            logger.exception(
                "Failed to enqueue Sync v2 note delete after local mutation",
                server_profile_id=profile_scope["server_profile_id"],
                authenticated_principal_id=profile_scope["authenticated_principal_id"],
                workspace_scope=profile_scope["workspace_scope"],
                note_id=note_id,
                base_version=base_version,
                entity_version=entity_version,
            )

    @staticmethod
    def _sync_v2_profile_scope(
        sync_v2_profile: Optional[Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        if not sync_v2_profile:
            return None
        server_profile_id = NotesScopeService._validated_sync_v2_scope_text(
            sync_v2_profile.get("server_profile_id")
        )
        if not server_profile_id:
            return None
        authenticated_principal_id = NotesScopeService._validated_sync_v2_scope_text(
            sync_v2_profile.get("authenticated_principal_id"),
            allow_none=True,
        )
        workspace_scope = NotesScopeService._validated_sync_v2_scope_text(
            sync_v2_profile.get("workspace_scope"),
            allow_none=True,
        )
        if (
            sync_v2_profile.get("authenticated_principal_id")
            and authenticated_principal_id is None
        ):
            return None
        if sync_v2_profile.get("workspace_scope") and workspace_scope is None:
            return None
        return {
            "server_profile_id": server_profile_id,
            "authenticated_principal_id": authenticated_principal_id,
            "workspace_scope": workspace_scope,
        }

    @staticmethod
    def _validated_sync_v2_scope_text(
        value: Any,
        *,
        allow_none: bool = False,
    ) -> str | None:
        if value is None:
            return None if allow_none else ""
        raw = str(value)
        stripped = raw.strip()
        if not stripped:
            return None if allow_none else ""
        sanitized = sanitize_string(stripped, max_length=200).strip()
        if sanitized != stripped:
            return None if allow_none else ""
        if not validate_text_input(sanitized, max_length=200, allow_html=False):
            return None if allow_none else ""
        return sanitized

    @staticmethod
    def _tag_ids_for_sync_v2(keywords: Optional[Sequence[str]]) -> Optional[list[str]]:
        if keywords is None:
            return None
        return NotesScopeService._normalize_keywords(keywords)

    async def search_notes(
        self,
        *,
        scope: ScopeType | str,
        query: str,
        limit: int = 10,
        offset: int = 0,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        workspace_notes: Optional[Sequence[dict[str, Any]]] = None,
        fts_match_query: Optional[str] = None,
        id_allowlist: Optional[Sequence[str]] = None,
    ) -> Any:
        """Route a notes search to the scope's backing service.

        Args:
            fts_match_query: Optional pre-built FTS5 MATCH string for the
                local-notes seam (e.g. Library keyword search's
                plural/singular-widened query). Ignored for server and
                workspace scopes; when omitted the local backend keeps its
                exact-phrase behavior.
            id_allowlist: Optional note ids to restrict results to
                (rag-scope narrowing, task-6). Only meaningful for the
                local-notes seam -- ignored for server/workspace scopes,
                which are out of scope for conversation-level RAG scoping.
        """
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope == ScopeType.LOCAL_NOTE:
            # Forward only when provided so existing local backends (and
            # test fakes) without the parameter keep working unchanged.
            local_kwargs = (
                {"fts_match_query": fts_match_query}
                if fts_match_query is not None
                else {}
            )
            if id_allowlist is not None:
                local_kwargs["id_allowlist"] = id_allowlist
            return self.local_notes_service.search_notes(
                self._require_user_id(user_id),
                query,
                limit=limit,
                **local_kwargs,
            )
        if normalized_scope == ScopeType.SERVER_NOTE:
            return await self.server_service.search_server_notes(
                query=query,
                limit=limit,
                offset=offset,
            )
        return await self.server_service.search_workspace_notes(
            self._require_workspace_id(workspace_id),
            query,
            notes=workspace_notes,
        )

    async def search_local_notes_page(
        self, *, user_id: str, query: str, limit: int, offset: int
    ) -> dict[str, Any]:
        """Get one page of local note previews using the Library's literal search."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        self._enforce_policy(self._note_action_id(ScopeType.LOCAL_NOTE, "list"))
        service = self.local_notes_service
        user_id = self._require_user_id(user_id)
        options = dict(query=query, limit=limit, offset=offset)
        if getattr(
            getattr(service, "unified_db_template", None), "is_memory_db", False
        ):
            return service.search_library_notes(user_id, **options)
        return await asyncio.to_thread(
            run_finite_local_worker, service.search_library_notes, user_id, **options
        )

    async def list_notes(
        self,
        *,
        scope: ScopeType | str,
        limit: int = 100,
        offset: int = 0,
        user_id: Optional[str] = None,
    ) -> Any:
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope == ScopeType.LOCAL_NOTE:
            from threading import current_thread, main_thread
            from tldw_chatbook.Notes.Notes_Library import NotesInteropService
            from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

            local_user = self._require_user_id(user_id)
            service = self.local_notes_service
            list_notes = service.list_notes
            template = getattr(service, "unified_db_template", None)
            db = None
            try:
                if (
                    type(self) is NotesScopeService
                    and type(service) is NotesInteropService
                    and getattr(list_notes, "__func__", None)
                    is NotesInteropService.list_notes
                    and type(template) is CharactersRAGDB
                    and not template.is_memory_db
                    and current_thread() is not main_thread()
                ):
                    db = service._get_db(local_user)
                return list_notes(local_user, limit=limit, offset=offset)
            finally:
                if type(db) is CharactersRAGDB and not db.is_memory_db:
                    db.close_connection()
        if normalized_scope == ScopeType.SERVER_NOTE:
            return await self.server_service.list_server_notes(
                limit=limit, offset=offset
            )
        raise ValueError("Workspace notes require a selected workspace context.")

    async def list_deleted_notes(
        self,
        *,
        scope: ScopeType | str,
        limit: int = 20,
        offset: int = 0,
        user_id: Optional[str] = None,
    ) -> Mapping[str, Any]:
        """Page the soft-deleted notes the Library Trash view restores from.

        Local-only for the same reason ``restore_note`` is: the Trash view is
        backed by the local ChaChaNotes tombstone contract, and no server or
        workspace backend exposes a deleted-notes seam. Runtime policy treats
        the read as an ordinary local ``list``.

        Args:
            scope: Note scope; only ``local_note`` is supported.
            limit: Maximum rows in the returned page.
            offset: Rows to skip before the page.
            user_id: Local Notes user identity.

        Returns:
            ``{"items": [...], "total": int}`` -- each item carries the note
            id, title, deletion timestamp and its tombstone ``version``.

        Raises:
            ValueError: If the scope is not local or ``user_id`` is missing.
        """
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise ValueError("Deleted notes are only listed for local notes.")
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        return await asyncio.to_thread(
            run_finite_local_worker,
            self.local_notes_service.list_deleted_notes,
            self._require_user_id(user_id),
            limit,
            offset,
        )

    async def list_note_backlinks(
        self,
        *,
        scope: ScopeType | str,
        note_id: str,
        user_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List the notes whose body links to ``note_id`` (task-32145).

        Args:
            scope: The note scope to read; only ``ScopeType.LOCAL_NOTE``
                carries the ``note://`` link form the Obsidian importer
                writes.
            note_id: The linked-to note.
            user_id: The local user whose database to read.
            limit: Maximum rows to return.

        Returns:
            ``{"id", "title"}`` rows for the linking notes, ordered by title.

        Raises:
            ValueError: If the scope is not local -- the same refusal
                ``list_deleted_notes`` gives, and for the same reason. An
                empty list would reach Info as "(0) — no notes link here
                yet", which asserts something this service never checked;
                raising lands in the caller's ``failed`` path, where the
                header honestly reads "couldn't check".
        """
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise ValueError("Backlinks are only listed for local notes.")
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        # TASK-34100.16.1: a bare executor read left its cached connection
        # holding storage, so Create backup after opening a note timed out.
        return await asyncio.to_thread(
            run_finite_local_worker,
            self.local_notes_service.get_notes_linking_to,
            self._require_user_id(user_id),
            note_id,
            limit,
        )

    async def list_note_link_candidates(
        self,
        *,
        scope: ScopeType | str,
        query: str,
        exclude_note_id: str,
        user_id: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """List the notes the ``[[`` picker may link to (TASK-34000.11).

        Args:
            scope: The note scope to read; only ``ScopeType.LOCAL_NOTE``
                carries the ``note://`` link form.
            query: The text typed after ``[[`` (may be empty: the most
                recently modified notes are offered).
            exclude_note_id: The open note, never offered to itself.
            user_id: The local user whose database to read.
            limit: Maximum rows to return.

        Returns:
            ``{"id", "title"}`` rows, best match first.

        Raises:
            ValueError: If the scope is not local -- the same refusal
                ``list_note_backlinks`` gives, for the same reason.
        """
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope is not ScopeType.LOCAL_NOTE:
            raise ValueError("Link candidates are only listed for local notes.")
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        # TASK-34100.16.1 review: the backlinks leak's twin -- a bare executor
        # read kept its connection, so Create backup after [[ timed out.
        return await asyncio.to_thread(
            run_finite_local_worker,
            self.local_notes_service.list_note_link_candidates,
            self._require_user_id(user_id),
            query=query,
            exclude_note_id=exclude_note_id,
            limit=limit,
        )

    async def count_notes(
        self,
        *,
        scope: ScopeType | str,
        user_id: Optional[str] = None,
    ) -> int:
        """Count all non-deleted notes in the given scope.

        Args:
            scope: The note scope to count in; only ``ScopeType.LOCAL_NOTE``
                is supported (see Raises).
            user_id: The local user whose database to count in. Required
                for the local scope.

        Returns:
            The exact number of non-deleted local notes.

        Raises:
            ValueError: For server/workspace scopes (no count-only backend
                seam exists; see the inline comment) or a missing
                ``user_id``.
        """
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        if normalized_scope == ScopeType.LOCAL_NOTE:
            from tldw_chatbook.Notes.Notes_Library import NotesInteropService
            from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

            service = self.local_notes_service
            count = service.count_notes
            local_user = self._require_user_id(user_id)
            template = getattr(service, "unified_db_template", None)
            if (
                type(self) is NotesScopeService
                and type(service) is NotesInteropService
                and getattr(count, "__func__", None) is NotesInteropService.count_notes
                and type(template) is CharactersRAGDB
                and not template.is_memory_db
            ):

                def count_in_worker():
                    db = service._get_db(local_user)
                    try:
                        return count(local_user)
                    finally:
                        if type(db) is CharactersRAGDB and not db.is_memory_db:
                            db.close_connection()

                return await asyncio.to_thread(count_in_worker)
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            return await asyncio.to_thread(run_finite_local_worker, count, local_user)
        # Neither the server nor workspace note backends expose a dedicated
        # count-only seam today: ``server_service.list_server_notes`` only
        # surfaces a total as a side effect of fetching a page of notes
        # (see ``server_notes_workspace_service.list_server_notes``), which
        # would mean issuing a full paginated fetch just to read a number.
        # Rather than inventing that behavior, mirror the existing
        # unsupported-combination contract (e.g. ``list_notes``'s workspace
        # branch above) and make the gap explicit.
        raise ValueError(
            "Server and workspace note counts are not supported; use list_notes for a scoped total."
        )

    async def get_library_user_content_evidence(
        self,
        *,
        scope: ScopeType | str,
        user_id: Optional[str] = None,
    ) -> LibraryContentEvidence:
        """Return tri-state evidence for accessible active user notes.

        Args:
            scope: Notes authority to inspect.
            user_id: Local note owner identifier. Required for local notes.

        Returns:
            Evidence that the selected authority has eligible user notes,
            is authoritatively empty, or cannot be determined.
        """
        normalized_scope = self._normalize_scope(scope)
        if normalized_scope == ScopeType.WORKSPACE:
            return LibraryContentEvidence.UNKNOWN
        if normalized_scope == ScopeType.LOCAL_NOTE:
            total = await self.count_notes(scope=normalized_scope, user_id=user_id)
            return (
                LibraryContentEvidence.HAS_USER_CONTENT
                if total > 0
                else LibraryContentEvidence.EMPTY
            )

        self._enforce_policy(self._note_action_id(normalized_scope, "list"))
        payload = await self.server_service.list_server_notes(limit=1, offset=0)
        if not isinstance(payload, Mapping):
            return LibraryContentEvidence.UNKNOWN
        if payload.get("count_exact") is not True:
            return LibraryContentEvidence.UNKNOWN
        items = payload.get("items")
        total = payload.get("count")
        if (
            type(total) is not int
            or total < 0
            or not isinstance(items, list)
            or len(items) > 1
        ):
            return LibraryContentEvidence.UNKNOWN
        if total == 0:
            return (
                LibraryContentEvidence.EMPTY
                if not items
                else LibraryContentEvidence.UNKNOWN
            )
        if items and isinstance(items[0], Mapping):
            record = items[0]
            if record.get("deleted") or record.get("accessible") is False:
                return (
                    LibraryContentEvidence.EMPTY
                    if total == 1
                    else LibraryContentEvidence.UNKNOWN
                )
        return (
            LibraryContentEvidence.HAS_USER_CONTENT
            if items
            else LibraryContentEvidence.UNKNOWN
        )

    async def list_workspaces(self) -> Any:
        self._enforce_policy(self._workspace_action_id("list"))
        return await self.server_service.list_workspaces()

    async def save_workspace(
        self,
        *,
        workspace_id: Optional[str],
        version: Optional[int] = None,
        **fields: Any,
    ) -> Any:
        self._enforce_policy(
            self._workspace_action_id("update" if version is not None else "create")
        )
        payload = dict(fields)
        if version is not None:
            payload["version"] = version
        return await self.server_service.save_workspace(
            workspace_id=self._require_workspace_id(workspace_id),
            **payload,
        )

    async def delete_workspace(self, *, workspace_id: Optional[str]) -> Any:
        self._enforce_policy(self._workspace_action_id("delete"))
        return await self.server_service.delete_workspace(
            self._require_workspace_id(workspace_id)
        )

    async def list_workspace_sources(self, *, workspace_id: Optional[str]) -> Any:
        self._enforce_policy(self._workspace_action_id("detail"))
        return await self.server_service.list_workspace_sources(
            self._require_workspace_id(workspace_id)
        )

    async def save_workspace_source(
        self,
        *,
        workspace_id: Optional[str],
        source_id: str,
        version: Optional[int] = None,
        **fields: Any,
    ) -> Any:
        self._enforce_policy(self._workspace_action_id("update"))
        payload = dict(fields)
        if version is not None:
            payload["version"] = version
        return await self.server_service.save_workspace_source(
            workspace_id=self._require_workspace_id(workspace_id),
            source_id=source_id,
            **payload,
        )

    async def delete_workspace_source(
        self,
        *,
        workspace_id: Optional[str],
        source_id: str,
    ) -> Any:
        self._enforce_policy(self._workspace_action_id("update"))
        return await self.server_service.delete_workspace_source(
            self._require_workspace_id(workspace_id),
            source_id,
        )

    async def list_workspace_artifacts(self, *, workspace_id: Optional[str]) -> Any:
        self._enforce_policy(self._workspace_action_id("detail"))
        return await self.server_service.list_workspace_artifacts(
            self._require_workspace_id(workspace_id)
        )

    async def save_workspace_artifact(
        self,
        *,
        workspace_id: Optional[str],
        artifact_id: str,
        version: Optional[int] = None,
        **fields: Any,
    ) -> Any:
        self._enforce_policy(self._workspace_action_id("update"))
        payload = dict(fields)
        if version is not None:
            payload["version"] = version
        return await self.server_service.save_workspace_artifact(
            workspace_id=self._require_workspace_id(workspace_id),
            artifact_id=artifact_id,
            **payload,
        )

    async def delete_workspace_artifact(
        self,
        *,
        workspace_id: Optional[str],
        artifact_id: str,
    ) -> Any:
        self._enforce_policy(self._workspace_action_id("update"))
        return await self.server_service.delete_workspace_artifact(
            self._require_workspace_id(workspace_id),
            artifact_id,
        )

    @property
    def research_notes_memory_backed(self) -> bool:
        """Whether this local Notes owner must read on its caller thread."""
        template = getattr(self.local_notes_service, "unified_db_template", None)
        return bool(getattr(template, "is_memory_db", False))

    def research_note_rows(self, *, user_id: str, note_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        """Read Local Research note detail and keywords under the normal policy."""
        self._enforce_policy(self._note_action_id(ScopeType.LOCAL_NOTE, "detail"))
        return self.local_notes_service.research_note_rows(self._require_user_id(user_id), note_ids)

    async def get_note_detail(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        workspace_notes: Optional[Sequence[dict[str, Any]]] = None,
    ) -> Any:
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy(self._note_action_id(normalized_scope, "detail"))
        if normalized_scope == ScopeType.LOCAL_NOTE:
            return self.local_notes_service.get_note_by_id(
                self._require_user_id(user_id),
                note_id,
            )
        if normalized_scope == ScopeType.SERVER_NOTE:
            return await self.server_service.get_server_note(str(note_id))

        resolved_workspace_id = self._require_workspace_id(workspace_id)
        notes = (
            list(workspace_notes)
            if workspace_notes is not None
            else await self.server_service.list_workspace_notes(resolved_workspace_id)
        )
        for note in notes:
            if str(note.get("id")) == str(note_id):
                return note
        return None

    async def get_note_keywords(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        user_id: Optional[str] = None,
        include_internal: bool = False,
    ) -> list[str]:
        """Return canonical Local Note keywords; recovery proofs are not keywords."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            raise ValueError("Direct note keyword reads are Local Notes only.")
        if type(include_internal) is not bool:
            raise TypeError("include_internal must be a bool")
        service = self.local_notes_service
        local_user_id = self._require_user_id(user_id)
        rows = service.get_keywords_for_note(local_user_id, str(note_id))
        if not isinstance(rows, list):
            raise ValueError("Local Notes returned invalid keywords.")
        keywords = [
            str(row.get("keyword") or "").strip()
            for row in rows
            if isinstance(row, Mapping) and str(row.get("keyword") or "").strip()
        ]
        return keywords

    async def has_internal_research_quick_note_owner_proof(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        owner_proof: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Verify exact private Local Note recovery ownership."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            raise ValueError("Private Research ownership is Local Notes only.")
        verify = getattr(
            self.local_notes_service,
            "has_internal_research_quick_note_owner_proof",
            None,
        )
        if not callable(verify):
            raise ValueError("Local Notes private Research ownership is unavailable.")
        return bool(
            verify(
                self._require_user_id(user_id),
                str(note_id),
                owner_proof,
            )
        )

    async def remove_internal_research_quick_note_owner_proof(
        self,
        *,
        scope: ScopeType | str,
        note_id: Any,
        owner_proof: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Remove exact private Local Note recovery ownership."""

        normalized_scope = self._normalize_scope(scope)
        if normalized_scope != ScopeType.LOCAL_NOTE:
            raise ValueError("Private Research ownership is Local Notes only.")
        remove = getattr(
            self.local_notes_service,
            "remove_internal_research_quick_note_owner_proof",
            None,
        )
        if not callable(remove):
            raise ValueError("Local Notes private Research ownership is unavailable.")
        return bool(
            remove(
                self._require_user_id(user_id),
                str(note_id),
                owner_proof,
            )
        )

    async def load_workspace_context(
        self,
        *,
        scope: ScopeType | str,
        workspace_id: Optional[str],
    ) -> Any:
        normalized_scope = self._normalize_scope(scope)
        self._enforce_policy("notes.workspace.detail.server")
        if normalized_scope != ScopeType.WORKSPACE:
            raise ValueError(
                "Workspace context can only be loaded for workspace scope."
            )
        return await self.server_service.load_workspace_context(
            self._require_workspace_id(workspace_id)
        )

    async def get_notes_graph(self, *, scope: ScopeType | str, **kwargs: Any) -> Any:
        self._require_server_graph_scope(scope)
        self._enforce_policy(self._graph_action_id("list"))
        return await self.server_service.get_notes_graph(**kwargs)

    async def get_note_neighbors(
        self, *, scope: ScopeType | str, note_id: str, **kwargs: Any
    ) -> Any:
        self._require_server_graph_scope(scope)
        self._enforce_policy(self._graph_action_id("detail"))
        return await self.server_service.get_note_neighbors(note_id, **kwargs)

    async def create_note_link(
        self, *, scope: ScopeType | str, note_id: str, **kwargs: Any
    ) -> Any:
        self._require_server_graph_scope(scope)
        self._enforce_policy(self._graph_action_id("create"))
        return await self.server_service.create_note_link(note_id, **kwargs)

    async def delete_note_link(
        self,
        *,
        scope: ScopeType | str,
        edge_id: str,
        dataset_id: str | None = None,
        expected_version: int | None = None,
        idempotency_key: str | None = None,
        reason: str | None = None,
    ) -> Any:
        """Delete the selected link with caller-owned version preconditions.

        Args:
            scope: Notes scope; graph deletion requires server_note.
            edge_id: Identifier of the selected Notes graph link.
            dataset_id: Optional dataset containing the selected link.
            expected_version: Version observed when the link was selected; never
                refreshed here.
            idempotency_key: Caller-retained key reused for retries of the same logical
                operation.
            reason: Optional audit reason for deleting the link.

        Returns:
            The server deletion acknowledgement; conflicts are not retried
                automatically.

        Raises:
            ValueError: The requested scope or configured server service is unavailable.
            TLDWAPIError: Authentication, transport, or server rejection prevents
                completion.
                Server 409 and 428 precondition failures remain visible to the caller.
            PolicyDeniedError: The configured runtime policy denies this action.
        """
        self._require_server_graph_scope(scope)
        self._enforce_policy(self._graph_action_id("delete"))
        preconditions = {
            key: value
            for key, value in {
                "dataset_id": dataset_id,
                "expected_version": expected_version,
                "idempotency_key": idempotency_key,
                "reason": reason,
            }.items()
            if value is not None
        }
        return await self.server_service.delete_note_link(edge_id, **preconditions)
