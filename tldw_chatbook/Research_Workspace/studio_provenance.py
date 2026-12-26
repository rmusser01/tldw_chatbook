"""Project Studio provenance without carrying the output or source text."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from tldw_chatbook.Workspaces.output_membership import output_membership_metadata

from .chat_models import ResearchSourceVersionRef
from .studio_mapping import STUDIO_OUTPUT_MAPPINGS
from .studio_models import (
    ResearchOutputKind,
    ResearchStudioRequest,
    WorkspaceOutputRef,
    same_source_version,
)


def generation_metadata(
    request: ResearchStudioRequest, supersedes: WorkspaceOutputRef | None = None
):
    sources = []
    for source in request.source_snapshot:
        fields = asdict(source)
        del fields["ref"]
        sources.append(fields)
    route = json.dumps(asdict(request.processing_route), sort_keys=True)
    return output_membership_metadata(
        {
            "research_generation": {
                "operation_id": request.operation_id,
                "output_kind": request.output_kind.value,
                "source_snapshot": sources,
                "settings_fingerprint": request.generation.fingerprint,
                "processing_route_fingerprint": sha256(route.encode()).hexdigest(),
                "provider": request.processing_route.provider,
                "model": request.processing_route.model,
                "status": "complete",
                "supersedes_owner_id": supersedes.owner_id if supersedes else None,
                "research_run_ref": request.research_run_ref.provenance()
                if request.research_run_ref
                else None,
            }
        },
        "output",
    )


def output_reference(
    ref, owner_id, owner_kind, version, provenance
) -> WorkspaceOutputRef:
    return WorkspaceOutputRef(
        ref,
        provenance["output_kind"],
        owner_kind,
        owner_id,
        version,
        tuple(
            ResearchSourceVersionRef(ref=ref, **source)
            for source in provenance["source_snapshot"]
        ),
        provenance["settings_fingerprint"],
        provenance["status"],
    )


async def current_source_versions(
    port, ref, outputs, selected
) -> dict[str, ResearchSourceVersionRef]:
    """Read the sources these outputs used that are still attached to the workspace.

    ``selected`` is already captured. The others are read from their owner, so
    clearing a source's checkbox does not count as a change.
    """
    current = {source.source_id: source for source in selected}
    wanted = {
        source.source_id for output in outputs for source in output.source_snapshot
    }.difference(current)
    offset = 0
    while wanted:
        page = await port.list_sources(ref, limit=100, offset=offset)
        found = tuple(row for row in page.items if row.source_id in wanted)
        if found:
            readiness = {
                row.source_id: row
                for row in await port.get_readiness(
                    ref, source_ids=tuple(row.source_id for row in found)
                )
            }
            for row in found:
                current[row.source_id] = ResearchSourceVersionRef.capture(
                    row, readiness.get(row.source_id)
                )
                wanted.discard(row.source_id)
        if not page.has_more:
            break
        offset += page.limit
    return current


def sources_changed(output: WorkspaceOutputRef, current, selected) -> bool:
    """Compare the versions an output was made from with the attached ones."""
    chosen = {source.source_id for source in selected}
    for source in output.source_snapshot:
        now = current.get(source.source_id)
        if now is not None and source.source_id not in chosen:
            # A Server may raise this version when the selection itself changes.
            now = replace(now, association_version=source.association_version)
        if now is None or not same_source_version(source, now):
            return True
    return False


def server_copy_artifact_id(workspace_id: str, item_key: str) -> str:
    """Derive the Server artifact identity from the existing Copy owner proof."""
    return str(uuid5(NAMESPACE_URL, f"tldw:research-copy:{workspace_id}:{item_key}"))


def copied_output_reference(
    ref, owner_id, version, artifact_type, proof
) -> WorkspaceOutputRef:
    kind = ResearchOutputKind(artifact_type)
    owner = STUDIO_OUTPUT_MAPPINGS[ref.data_source, kind]
    return WorkspaceOutputRef(
        ref, kind, owner.owner_kind, owner_id, version, (), None, "complete", proof
    )


def citation_references(generated, markers):
    return [
        {
            "marker": citation.marker,
            "source_id": citation.source.source_id,
            "catalog_item_id": citation.source.catalog_item_id,
        }
        for citation in generated.citations
        if citation.marker in markers
    ]
