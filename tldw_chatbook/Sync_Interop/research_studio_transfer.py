"""Exchange original Studio bytes separately from paginated snapshots."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Callable
from typing import TYPE_CHECKING

from .reading_contract import ReadingBookmarkHold
from .research_studio_contract import (
    file_manifest,
    fingerprint as fingerprint,
    originals,
    validate_record as validate_snapshot,
)
from .research_studio_files import CHUNK_BYTES, FEATURE as FEATURE, ROUTE, verify_file

if TYPE_CHECKING:
    from ..Workspaces.research_studio_sync import ResearchStudioSync
    from .reading_exchange import ReadingTransport


def validate_record(record: dict) -> dict:
    """Accept both text and file snapshots on the separately selected route."""
    return validate_snapshot(record, files=True)


async def upload_files(
    owner: ResearchStudioSync,
    transport: ReadingTransport,
    scope: dict,
    request: dict,
    check: Callable[[], None],
) -> None:
    """Stage only the immutable pending version, including after a lost reply."""
    record = validate_record(request["record"])
    if record["deleted"] or record["v"] == 1:
        return
    artifact = record["artifact"]
    slot = dict(
        scope,
        workspace_id=record["workspace_id"],
        id=request["id"],
        mutation_id=request["mutation_id"],
        expected_head=request["expected_head"],
        descriptor=file_manifest(record),
    )
    index = 0
    for position, descriptor in enumerate(
        originals(artifact, record.get("history", []))
    ):
        check()
        data = (
            owner.outgoing_files(request, digest=descriptor["sha256"])
            if position
            else owner.outgoing_files(request)
        )
        verify_file(artifact["artifact_type"], descriptor, data)
        for offset in range(0, len(data), CHUNK_BYTES):
            check()
            encoded = b64encode(data[offset : offset + CHUNK_BYTES]).decode("ascii")
            reply = await transport.request(
                "POST",
                ROUTE + "/upload",
                json=dict(slot, index=index, data_base64=encoded),
            )
            check()
            if not isinstance(reply, dict) or reply.get("ok") is not True:
                raise ReadingBookmarkHold(
                    "Studio upload declined", portable_id=request["id"]
                )
            index += 1


async def download_files(
    transport: ReadingTransport,
    scope: dict,
    obj: str,
    head: str,
    record: dict,
    check: Callable[[], None],
) -> bytes | dict[str, bytes] | None:
    """Bind every chunk to one home revision and verify before local apply."""
    validate_record(record)
    if record["deleted"] or record["v"] == 1:
        return None
    artifact = record["artifact"]
    slot = dict(scope, workspace_id=record["workspace_id"], id=obj, head=head)
    start = 0
    result = {}
    for descriptor in originals(artifact, record.get("history", [])):
        original = await _download_original(
            transport, slot, artifact["artifact_type"], descriptor, start, check
        )
        result[descriptor["sha256"]] = original
        start += (len(original) + CHUNK_BYTES - 1) // CHUNK_BYTES
    return next(iter(result.values())) if len(result) == 1 else result


async def _download_original(transport, slot, kind, descriptor, start, check):
    obj = slot["id"]
    size = descriptor["size_bytes"]
    data = bytearray()
    for index, offset in enumerate(range(0, size, CHUNK_BYTES)):
        check()
        reply = await transport.request(
            "POST", ROUTE + "/download", json=dict(slot, index=start + index)
        )
        check()
        chunk = reply.get("data_base64") if isinstance(reply, dict) else None
        length = min(CHUNK_BYTES, size - offset)
        if not isinstance(chunk, str) or len(chunk) != 4 * ((length + 2) // 3):
            raise ReadingBookmarkHold("Invalid Studio chunk size", portable_id=obj)
        try:
            part = b64decode(chunk, validate=True)
        except ValueError:
            raise ReadingBookmarkHold(
                "Invalid Studio file chunk", portable_id=obj
            ) from None
        if len(part) != length:
            raise ReadingBookmarkHold("Truncated Studio file chunk", portable_id=obj)
        data.extend(part)
    original = bytes(data)
    try:
        verify_file(kind, descriptor, original)
    except ValueError:
        raise ReadingBookmarkHold(
            "Studio file failed verification", portable_id=obj
        ) from None
    return original
