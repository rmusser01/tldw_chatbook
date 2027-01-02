"""Read the scoped catalog and transfer policy for workspace publication."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
from tldw_chatbook.Workspaces.models import WorkspaceTransferPolicy

from .contracts import (
    MAX_RESEARCH_SELECTION_IDS,
    CapabilityUnavailableError,
    QualifiedWorkspaceRef,
)
from .copy_manifest import ResearchCopyCandidate
from .copy_models import CopyItemKind, CopyOwnerRef
from .quick_notes import ResearchNotePageRequest
from .studio_models import StudioOwnerKind


async def _page_items(fetch: Callable, *, sparse: bool = False) -> tuple:
    """Read every page. A sparse page omits rows but still counts them."""
    items = []
    offset = 0
    while True:
        page = await fetch(offset)
        items.extend(page.items)
        offset += page.limit if sparse else len(page.items)
        if len(items) > MAX_RESEARCH_SELECTION_IDS or (
            page.has_more
            and (offset >= MAX_RESEARCH_SELECTION_IDS or not (sparse or page.items))
        ):
            raise ValueError("Copy inspection exceeded the workspace page limit")
        if not page.has_more:
            break
    if sparse and page.total is not None and len(items) < page.total:
        raise ValueError(
            f"This app version cannot read {page.total - len(items)} saved Studio "
            "output(s) here, so a Copy or export would leave them out."
        )
    return tuple(items)


async def capture_copy_candidates(
    port, ref: QualifiedWorkspaceRef
) -> tuple[ResearchCopyCandidate, ...]:
    """Enumerate the exact native items associated with one workspace."""
    candidates = {}
    for source in await _page_items(
        lambda offset: port.list_sources(ref, limit=100, offset=offset)
    ):
        owner = CopyOwnerRef(
            ref,
            CopyItemKind.MEDIA,
            source.catalog_item_id,
            source.catalog_item_version,
        )
        candidates[owner.kind, owner.owner_id] = ResearchCopyCandidate(
            owner, membership_id=source.source_id, title=source.title
        )
    try:
        notes = await _page_items(
            lambda offset: port.list_notes(
                ref, ResearchNotePageRequest(limit=100, offset=offset)
            )
        )
    except CapabilityUnavailableError:
        notes = ()
    for note in notes:
        owner = CopyOwnerRef(ref, CopyItemKind.NOTE, note.note_id, note.version)
        candidates[owner.kind, owner.owner_id] = ResearchCopyCandidate(
            owner,
            estimated_bytes=len(note.content.encode("utf-8")),
            title=note.title,
        )
    records = {}
    list_records = getattr(port, "list_output_records", None)

    async def output_page(offset):
        if not callable(list_records):
            return await port.list_outputs(ref, limit=100, offset=offset)
        page, rows = await list_records(ref, limit=100, offset=offset)
        records.update(rows)
        return page

    try:
        outputs = await _page_items(output_page, sparse=True)
    except CapabilityUnavailableError:
        outputs = ()
    for output in outputs:
        if output.workspace != ref:
            raise ValueError("The output list returned a different workspace")
        if output.owner_kind in {
            StudioOwnerKind.LOCAL_STUDY_DECK,
            StudioOwnerKind.SERVER_STUDY_DECK,
        }:
            kind = CopyItemKind.STUDY_DECK
        elif output.owner_kind in {
            StudioOwnerKind.LOCAL_QUIZ,
            StudioOwnerKind.SERVER_QUIZ,
        }:
            kind = CopyItemKind.QUIZ
        elif output.owner_kind is StudioOwnerKind.LOCAL_AUDIO:
            # Speech history has its own ID sequence, which overlaps Chatbook IDs.
            kind = CopyItemKind.AUDIO
        else:
            kind = CopyItemKind.ARTIFACT
        owner = CopyOwnerRef(ref, kind, output.owner_id, output.owner_version)
        record = records.get(output) or {}
        candidates[kind, owner.owner_id] = ResearchCopyCandidate(
            owner, title=str(record.get("title") or record.get("name") or "")
        )
    return tuple(candidates.values())


_MEMBERSHIPS = {
    CopyItemKind.MEDIA: ("media", "source"),
    CopyItemKind.NOTE: ("note", "note"),
    CopyItemKind.ARTIFACT: ("chatbook", "output"),
    CopyItemKind.STUDY_DECK: ("study_deck", "output"),
    CopyItemKind.QUIZ: ("study_quiz", "output"),
    CopyItemKind.AUDIO: ("tts_audio", "output"),
}


async def find_local_link(registry, ref: CopyOwnerRef):
    """Return the membership that puts this item in its workspace, if any."""
    item_type, role = _MEMBERSHIPS[ref.kind]
    links = await asyncio.to_thread(
        run_finite_local_worker, registry.get_item_memberships, item_type, ref.owner_id
    )
    return next(
        (
            link
            for link in links
            if link.workspace_id == ref.workspace.workspace_id and link.role == role
        ),
        None,
    )


async def get_local_copy_policy(
    registry, candidate: ResearchCopyCandidate, *, require_membership: bool = False
) -> WorkspaceTransferPolicy:
    """Apply the outbound policy on the exact workspace membership."""
    if candidate.source.kind not in _MEMBERSHIPS:
        return candidate.transfer_policy
    match = await find_local_link(registry, candidate.source)
    if match is None and require_membership:
        raise ValueError(
            "A workspace membership changed. Review the selection and try again."
        )
    requested = WorkspaceTransferPolicy(candidate.transfer_policy)
    if requested is WorkspaceTransferPolicy.LOCAL_ONLY or match is None:
        return requested
    stored = WorkspaceTransferPolicy(match.transfer_policy)
    return requested if stored is WorkspaceTransferPolicy.COPY else stored
