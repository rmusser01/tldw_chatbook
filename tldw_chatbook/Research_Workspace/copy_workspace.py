"""Compose the authority adapters and build the workspace Copy preflight."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

from tldw_chatbook.Utils.timestamps import utc_now_iso
from tldw_chatbook.Workspaces.models import WorkspaceTransferPolicy

from .contracts import (
    CapabilityUnavailableError,
    QualifiedWorkspaceRef,
    WorkspaceDataSource,
)
from .copy_adapters import CopyTextArtifact, LocalCopyNoteOwner, TextArtifactCopyOwner
from .copy_catalog import (
    capture_copy_candidates,
    find_local_link,
    get_local_copy_policy,
)
from .copy_manifest import ResearchCopyCandidate, ResearchCopyPreflightBuilder
from .copy_models import (
    CopyConflictChoice,
    CopyItemKind,
    CopyTreatment,
    ResearchCopyItem,
    ResearchCopyManifest,
)
from .copy_receipts import (
    CopyItemStage,
    CopyReceiptFailure,
    ResearchCopyReceiptStore,
)
from .copy_service import CopyOwnerActionError, ResearchCopyService
from .quick_notes import ResearchQuickNote
from .server_migration_receipts import ServerMigrationReceiptService


class ResearchWorkspaceCopy:
    """Capture one selected Local / Server pair without changing the active view."""

    def __init__(
        self, local_port, server_port, registry, chatbooks, *, policy_enforcer=None
    ) -> None:
        self.local = local_port
        self.server = server_port
        self.registry = registry
        self.policy_enforcer = policy_enforcer
        self.artifacts = (
            TextArtifactCopyOwner(
                registry,
                chatbooks,
                server_port.copy_client,
                policy_enforcer=policy_enforcer,
            )
            if chatbooks is not None
            else None
        )
        self.notes = LocalCopyNoteOwner(server_port, local_port)
        self.service = ResearchCopyService(
            ResearchCopyReceiptStore(registry.db),
            self._owner_for,
            assert_current=self._assert_current,
            migrations=ServerMigrationReceiptService(server_port.copy_client),
            run_scope=self._one_listing,
        )

    def _one_listing(self):
        return self.artifacts.one_listing() if self.artifacts else nullcontext()

    def _assert_current(self, manifest: ResearchCopyManifest) -> None:
        if manifest.destination.data_source is WorkspaceDataSource.SERVER:
            ref = manifest.destination
            if self.policy_enforcer is not None:
                self.policy_enforcer.require_allowed(
                    action_id="notes.workspace.create.server"
                )
                self.policy_enforcer.require_allowed(
                    action_id="notes.workspace.update.server"
                )
        else:
            ref = manifest.source
        try:
            self.server.copy_client(ref)
        except (CapabilityUnavailableError, ValueError) as exc:
            raise CopyOwnerActionError(
                CopyReceiptFailure.AUTHORITY_CHANGED, retryable=True
            ) from exc

    def _owner_for(self, item: ResearchCopyItem, target: QualifiedWorkspaceRef):
        if item.source.kind is CopyItemKind.ARTIFACT:
            if (
                item.conflict is CopyConflictChoice.REPLACE_DESTINATION
                and target.data_source is WorkspaceDataSource.SERVER
            ):
                return None
            if item.treatment is CopyTreatment.CONTENT or (
                item.treatment is CopyTreatment.REFERENCE
                and target.data_source is WorkspaceDataSource.LOCAL
            ):
                return self.artifacts
        if (
            item.source.kind is CopyItemKind.NOTE
            and target.data_source is WorkspaceDataSource.LOCAL
        ):
            if (
                item.treatment is CopyTreatment.CONTENT
                and item.conflict is not CopyConflictChoice.REPLACE_DESTINATION
            ):
                return self.notes
        return None

    async def local_targets(self):
        return await self.local.list_workspaces()

    def new_server_target(self) -> QualifiedWorkspaceRef:
        return self.server.new_copy_workspace()

    async def list_history(self, ref: QualifiedWorkspaceRef):
        return await self.service._off_loop(self.service.receipts.list_history, ref)

    async def candidates(
        self, ref: QualifiedWorkspaceRef
    ) -> tuple[ResearchCopyCandidate, ...]:
        port = (
            self.local if ref.data_source is WorkspaceDataSource.LOCAL else self.server
        )
        return await capture_copy_candidates(port, ref)

    async def preflight_copy(
        self,
        source: QualifiedWorkspaceRef,
        destination: QualifiedWorkspaceRef,
        candidates: tuple[ResearchCopyCandidate, ...] | None = None,
        *,
        target_name: str = "",
    ) -> ResearchCopyManifest:
        """Freeze what a Copy would do with each item, without writing anything."""
        with self._one_listing():
            return await self._preflight(source, destination, candidates, target_name)

    async def _preflight(
        self, source, destination, candidates, target_name
    ) -> ResearchCopyManifest:
        if source.data_source is destination.data_source:
            raise ValueError("Copy requires workspaces in different authorities")
        server_ref = (
            destination
            if destination.data_source is WorkspaceDataSource.SERVER
            else source
        )
        self.server.copy_client(server_ref)
        available = {}
        replacements = frozenset()
        if self.artifacts is not None:
            available[CopyItemKind.ARTIFACT] = frozenset({CopyTreatment.CONTENT})
        if destination.data_source is WorkspaceDataSource.LOCAL:
            workspace = await self.local.get_workspace(destination)
            if not workspace or workspace.archived:
                raise ValueError("Choose an active Local workspace as the destination")
            capabilities = await self.local.capabilities(destination)
            if (capability := capabilities.get("save_note")) and capability.available:
                available[CopyItemKind.NOTE] = frozenset({CopyTreatment.CONTENT})
            if self.artifacts is not None:
                replacements = frozenset({CopyItemKind.ARTIFACT})
                available[CopyItemKind.ARTIFACT] = frozenset(
                    {CopyTreatment.CONTENT, CopyTreatment.REFERENCE}
                )
        rows = await self.candidates(source) if candidates is None else candidates
        verified, unfinished = (
            await self.service._off_loop(
                self.service.receipts.earlier_items, source, destination
            )
            if candidates is None
            and destination.data_source is WorkspaceDataSource.LOCAL
            else ({}, {})
        )
        projected = []
        for candidate in rows:
            owner = (
                self.artifacts
                if candidate.source.kind is CopyItemKind.ARTIFACT
                else self.notes
            )
            if candidate.source.workspace != source:
                raise ValueError("The selected item belongs to another workspace")
            identity = (candidate.source.kind, candidate.source.owner_id)
            removed = None
            for earlier in (unfinished.get(identity), *verified.get(identity, ())):
                if earlier is None or candidate.source.kind not in available:
                    continue
                finished = earlier.stage is CopyItemStage.VERIFIED
                target = await owner.current_local_destination(
                    earlier.destination, require_link=finished
                )
                if target.version is None:
                    if finished:
                        removed = removed or target
                    continue
                # Copy itself finishes or remakes an item that an earlier transfer
                # left behind. Only one the user has edited since needs a choice.
                if finished or target.version != earlier.destination.version:
                    candidate = replace(candidate, destination=target)
                    break
            if source.data_source is WorkspaceDataSource.LOCAL:
                candidate = replace(
                    candidate,
                    transfer_policy=await get_local_copy_policy(
                        self.registry, candidate
                    ),
                )
                if not candidate.title:
                    link = await find_local_link(self.registry, candidate.source)
                    candidate = replace(candidate, title=link.title if link else "")
            if (
                candidate.source.kind is CopyItemKind.ARTIFACT
                and candidate.destination is not None
                and self.artifacts is not None
            ):
                candidate = replace(
                    candidate,
                    replacement_available=await self.artifacts.can_replace(
                        candidate.destination
                    ),
                )
            if (
                candidate.source.kind in available
                and candidate.transfer_policy is not WorkspaceTransferPolicy.LOCAL_ONLY
            ):
                try:
                    snapshot = await owner.inspect_source(candidate.source)
                except CopyOwnerActionError:
                    candidate = replace(
                        candidate,
                        source=replace(
                            candidate.source, version=None, snapshot_hash=""
                        ),
                    )
                else:
                    body = snapshot.body
                    size = (
                        len(body.content.encode("utf-8"))
                        if isinstance(body, (ResearchQuickNote, CopyTextArtifact))
                        else 0
                    )
                    candidate = replace(
                        candidate,
                        source=snapshot.owner,
                        estimated_bytes=size,
                        title=getattr(body, "title", "") or candidate.title,
                    )
            if (
                removed is not None
                and candidate.destination is None
                and candidate.source.has_revision
            ):
                # Nothing is left to choose about. Naming the removed copy keeps this
                # Copy apart from the finished transfer that made it.
                candidate = replace(
                    candidate,
                    destination=removed,
                    conflict=CopyConflictChoice.COPY_AS_NEW,
                )
            projected.append(candidate)
        self.server.copy_client(server_ref)
        return ResearchCopyPreflightBuilder().build(
            source,
            destination,
            tuple(projected),
            available=available,
            versioned_replacements=replacements,
            created_at=utc_now_iso(),
            target_name=target_name,
        )
