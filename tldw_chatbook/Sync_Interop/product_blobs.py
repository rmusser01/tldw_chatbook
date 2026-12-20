"""Transfer private product-owned files through the enrolled home's resumable M2 store."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from hashlib import sha256
import json
import re
from typing import BinaryIO
from urllib.parse import quote

from tldw_chatbook.tldw_api import TLDWAPIClient

DEFAULT_CHUNK_SIZE = 1024 * 1024
_MAX_CHUNK_SIZE = 4 * DEFAULT_CHUNK_SIZE


def _digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _check_identity(size: int, digest: str, chunk_size: int) -> None:
    if (
        type(size) is not int
        or size < 0
        or not isinstance(digest, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise ValueError("Invalid product file size or SHA-256")
    if type(chunk_size) is not int or not 1 <= chunk_size <= _MAX_CHUNK_SIZE:
        raise ValueError("Invalid product file chunk size")


def _path_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
    ):
        raise ValueError("Invalid product file identity")
    return quote(value, safe="")


def _matches(body: dict, **expected) -> None:
    if not isinstance(body, dict) or any(
        type(body.get(k)) is not type(v) or body[k] != v for k, v in expected.items()
    ):
        raise ValueError("The home returned inconsistent product file metadata")


def _verify_source(source: BinaryIO, size: int, digest: str, chunk_size: int) -> None:
    source.seek(0)
    hasher = sha256()
    remaining = size
    while remaining:
        block = source.read(min(remaining, chunk_size))
        if not block:
            break
        hasher.update(block)
        remaining -= len(block)
    if remaining or source.read(1) or "sha256:" + hasher.hexdigest() != digest:
        raise ValueError("The managed original does not match its saved identity")
    source.seek(0)


async def upload_blob(
    client: TLDWAPIClient,
    *,
    dataset_id: str,
    device_id: str,
    domain: str,
    object_id: str,
    attachment_id: str,
    content_type: str,
    size_bytes: int,
    payload_hash: str,
    source: BinaryIO,
    check: Callable[[], None],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Send the missing chunks of a frozen owner file and return its verified upload ID."""
    _check_identity(size_bytes, payload_hash, chunk_size)
    _path_id(attachment_id)
    count = max(1, (size_bytes + chunk_size - 1) // chunk_size)
    body = dict(
        dataset_id=dataset_id,
        device_id=device_id,
        domain=domain,
        object_id=object_id,
        attachment_id=attachment_id,
        content_type=content_type,
        size_bytes=size_bytes,
        payload_hash=payload_hash,
        chunk_size=chunk_size,
        chunk_count=count,
    )
    body["idempotency_key"] = sha256(
        json.dumps(body, sort_keys=True).encode()
    ).hexdigest()
    await asyncio.to_thread(check)
    # A damaged local copy must not reserve quota or poison a resumable remote session.
    await asyncio.to_thread(
        _verify_source, source, size_bytes, payload_hash, chunk_size
    )
    await asyncio.to_thread(check)
    session = await client.request_product_sync("POST", "/api/v1/sync/blob-uploads", json_data=body)
    _matches(
        session,
        dataset_id=dataset_id,
        attachment_id=attachment_id,
        chunk_count=count,
        chunk_size=chunk_size,
    )
    if session.get("status") not in {"created", "uploading", "complete"}:
        raise ValueError("The home cannot resume this file upload")
    upload = _path_id(session.get("upload_id"))
    endpoint = f"/api/v1/sync/blob-uploads/{upload}"
    missing = session.get("missing_chunks")
    present = session.get("uploaded_chunks")
    if (
        not isinstance(missing, list)
        or not isinstance(present, list)
        or len(missing) + len(present) != count
        or any(
            type(i) is not int or i < 0 or i >= count
            for group in (missing, present)
            for i in group
        )
        or len(set(missing).union(present)) != count
    ):
        raise ValueError("Invalid upload progress from the home")
    needed = set(missing)
    await asyncio.to_thread(source.seek, 0)
    hasher = sha256()
    for index in range(count):
        await asyncio.to_thread(check)
        offset = index * chunk_size
        expected = min(chunk_size, size_bytes - offset)
        block = await asyncio.to_thread(source.read, expected)
        if len(block) != expected:
            raise ValueError("The managed original changed during upload")
        hasher.update(block)
        if index in needed:
            checksum = _digest(block)
            result = await client.request_product_sync(
                "PUT",
                f"{endpoint}/chunks/{index}",
                raw_content=block,
                headers={"Content-Type": "application/octet-stream"},
                params={
                    "dataset_id": dataset_id,
                    "offset_bytes": offset,
                    "chunk_hash": checksum,
                },
            )
            _matches(
                result,
                upload_id=session["upload_id"],
                accepted=True,
                chunk_index=index,
                size_bytes=len(block),
                chunk_hash=checksum,
            )
    if (
        await asyncio.to_thread(source.read, 1)
        or "sha256:" + hasher.hexdigest() != payload_hash
    ):
        raise ValueError("The managed original changed during upload")
    await asyncio.to_thread(check)
    result = await client.request_product_sync(
        "POST", f"{endpoint}/complete", params={"dataset_id": dataset_id}
    )
    _matches(
        result,
        upload_id=session["upload_id"],
        dataset_id=dataset_id,
        attachment_id=attachment_id,
        stored=True,
        status="available",
        size_bytes=size_bytes,
        payload_hash=payload_hash,
    )
    await asyncio.to_thread(check)
    return session["upload_id"]


async def download_blob(
    client: TLDWAPIClient,
    *,
    dataset_id: str,
    attachment_id: str,
    content_type: str,
    size_bytes: int,
    payload_hash: str,
    destination: BinaryIO,
    check: Callable[[], None],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> None:
    """Resume a private staging file and rewind it only after the complete owner digest verifies."""
    _check_identity(size_bytes, payload_hash, chunk_size)
    await asyncio.to_thread(check)
    manifest = await client.request_product_sync(
        "GET",
        f"/api/v1/sync/attachments/{_path_id(attachment_id)}/manifest",
        params={"dataset_id": dataset_id, "chunk_size": chunk_size},
    )
    _matches(
        manifest,
        dataset_id=dataset_id,
        attachment_id=attachment_id,
        content_type=content_type,
        size_bytes=size_bytes,
        payload_hash=payload_hash,
        availability="available",
    )
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("The home supplied no file chunk manifest")
    hasher = sha256()
    offset = 0
    for index, chunk in enumerate(chunks):
        _matches(chunk, chunk_index=index, offset_bytes=offset)
        length = chunk.get("size_bytes")
        if type(length) is not int or not 0 < length <= min(
            chunk_size, size_bytes - offset
        ):
            raise ValueError("Invalid file chunk length")
        _check_identity(length, chunk.get("chunk_hash", ""), chunk_size)
        await asyncio.to_thread(check)
        await asyncio.to_thread(destination.seek, offset)
        block = await asyncio.to_thread(destination.read, length)
        if len(block) != length or _digest(block) != chunk["chunk_hash"]:
            await asyncio.to_thread(destination.truncate, offset)
            block = await client.read_sync_blob_chunk(
                attachment_id, dataset_id=dataset_id, offset=offset, size=length
            )
            if len(block) != length or _digest(block) != chunk["chunk_hash"]:
                raise ValueError("File chunk failed SHA-256 verification")
            await asyncio.to_thread(check)
            await asyncio.to_thread(destination.seek, offset)
            await asyncio.to_thread(destination.write, block)
        hasher.update(block)
        offset += length
    if offset != size_bytes or "sha256:" + hasher.hexdigest() != payload_hash:
        raise ValueError("Complete product file failed verification")
    await asyncio.to_thread(check)
    await asyncio.to_thread(destination.truncate, size_bytes)
    await asyncio.to_thread(destination.seek, 0)
