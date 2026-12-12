"""An ordered set of enrolled Media associations in one named workspace."""

from ..Utils.sync_record_digest import fingerprint as fingerprint
from .reading_contract import portable_id

FEATURE = "research_workspace_sources_v1"
ROUTE = "/api/v1/sync/research-workspace-sources"
MAX_SOURCES = 4096


def validate_record(record: dict) -> dict:
    """Reject an incomplete graph before either owner replaces any memberships."""
    if (
        not isinstance(record, dict)
        or record.keys() != {"v", "sources", "selection"}
        or type(record["v"]) is not int
        or record["v"] != 1
    ):
        raise ValueError("Invalid Research source record")
    sources = record["sources"]
    if not isinstance(sources, list) or len(sources) > MAX_SOURCES:
        raise ValueError("Invalid Research source list")
    associations = []
    media = set()
    for source in sources:
        if not isinstance(source, dict) or source.keys() != {"id", "media_id"}:
            raise ValueError("Invalid Research source reference")
        associations.append(portable_id(source["id"]))
        media.add(portable_id(source["media_id"]))
    if len(set(associations)) != len(sources) or len(media) != len(sources):
        raise ValueError("Duplicate Research source identity")
    selected = record["selection"]
    if selected is not None:
        if not isinstance(selected, list) or len(selected) > len(sources):
            raise ValueError("Invalid Research source selection")
        chosen = {portable_id(uid) for uid in selected}
        if selected != [uid for uid in associations if uid in chosen]:
            raise ValueError(
                "Research selection must follow the workspace source order"
            )
    return record
