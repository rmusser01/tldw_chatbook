"""Bounded file exchange for separately enrolled Research workspace Chat."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Callable
from typing import TYPE_CHECKING

from .chat_attachments import verify_bytes
from .reading_contract import ReadingBookmarkHold
from .research_chat_contract import (
    CHUNK_BYTES,
    DETAILS_FEATURE,
    DETAILS_ROUTE as ROUTE,
    fingerprint as fingerprint,
    portable_id,
    validate_record as validate_graph,
)


if TYPE_CHECKING:
    from ..Workspaces.research_chat_sync import ResearchChatSync
    from .reading_exchange import ReadingTransport

FEATURE = DETAILS_FEATURE


def validate_record(record: dict) -> dict:
    return validate_graph(record, details=True)


def _slots(scope, record):
    parent = dict(
        scope, workspace_id=record["workspace_id"], conversation_id=record["id"]
    )
    for message in record["messages"]:
        for position, descriptor in enumerate(message.get("attachments", ())):
            yield dict(parent, message_id=message["id"], position=position), descriptor


def _chunks(size):
    for offset in range(0, max(1, size), CHUNK_BYTES):
        yield offset // CHUNK_BYTES, offset, min(size - offset, CHUNK_BYTES)


async def upload_files(
    owner: ResearchChatSync,
    transport: ReadingTransport,
    scope: dict,
    request: dict,
    check: Callable[[], None],
) -> None:
    """Retries submit the same mutation and slot, including zero-length originals."""
    record = validate_record(request["record"])
    if not any("attachments" in m for m in record["messages"]):
        return
    files = owner.outgoing_files(request)
    for slot, descriptor in _slots(scope, record):
        data = files[slot["message_id"]][slot["position"]]
        for index, offset, length in _chunks(len(data)):
            check()
            reply = await transport.request(
                "POST",
                ROUTE + "/upload",
                json=dict(
                    slot,
                    descriptor=descriptor,
                    mutation_id=request["mutation_id"],
                    expected_head=request["expected_head"],
                    index=index,
                    data_base64=b64encode(data[offset : offset + length]).decode(
                        "ascii"
                    ),
                ),
            )
            check()
            if not isinstance(reply, dict) or reply.get("ok") is not True:
                raise ReadingBookmarkHold(
                    "Research Chat upload was not accepted", portable_id=request["id"]
                )


async def download_files(
    transport: ReadingTransport,
    scope: dict,
    obj: str,
    head: str,
    record: dict,
    check: Callable[[], None],
) -> dict[str, tuple[bytes, ...]]:
    """Fetch one graph at a time outside the native transaction. Verify again on install."""
    if portable_id(validate_record(record)["id"]) != obj:
        raise ValueError("Research Chat download identity changed")
    files = {}
    for slot, descriptor in _slots(scope, record):
        parts = []
        for index, _, length in _chunks(descriptor["size_bytes"]):
            check()
            reply = await transport.request(
                "POST", ROUTE + "/download", json=dict(slot, head=head, index=index)
            )
            check()
            chunk = reply.get("data_base64") if isinstance(reply, dict) else None
            if not isinstance(chunk, str) or len(chunk) != 4 * ((length + 2) // 3):
                raise ReadingBookmarkHold("Research Chat chunk has the wrong length")
            try:
                part = b64decode(chunk, validate=True)
            except ValueError:
                raise ReadingBookmarkHold("Invalid Research Chat chunk") from None
            if len(part) != length:
                raise ReadingBookmarkHold("Truncated Research Chat chunk")
            parts.append(part)
        data = b"".join(parts)
        try:
            verify_bytes([descriptor], (data,))
        except ValueError:
            raise ReadingBookmarkHold(
                "Research Chat attachment failed verification"
            ) from None
        files.setdefault(slot["message_id"], []).append(data)
    return {mid: tuple(items) for mid, items in files.items()}
