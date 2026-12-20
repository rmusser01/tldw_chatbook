"""Verified transfers between native Reading List archives on the selected home."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256

from tldw_chatbook.Library.collections_capture_models import CollectionsCaptureError
from tldw_chatbook.tldw_api.exceptions import (
    APIConnectionError,
    APIRequestError,
    APIResponseError,
)

from .product_blobs import DEFAULT_CHUNK_SIZE
from .reading_contract import ROUTE, ReadingBookmarkHold, check_scope, portable_id


class ReadingCopyChanged(ReadingBookmarkHold):
    """The native reader verified a newer file than the historical accepted descriptor."""


def _endpoint(obj: str) -> str:
    return f"{ROUTE}/content/items/{portable_id(obj)}/bytes"


@contextmanager
def _transfer(owner, obj, record):
    try:
        store = owner.copy_store
        identity = owner.copy_identity(record["bookmark"])
        if store is None or identity is None:
            raise ReadingBookmarkHold("reading_copy_unavailable", portable_id=obj)
        yield store, identity
    except APIResponseError as error:
        if error.status_code in (404, 409, 413, 422, 507):
            raise ReadingBookmarkHold(
                "reading_copy_unavailable", portable_id=obj
            ) from error
        raise
    except APIRequestError as error:
        raise ReadingBookmarkHold("reading_copy_unverified", portable_id=obj) from error
    except APIConnectionError as error:
        raise ReadingBookmarkHold(
            "reading_copy_interrupted", portable_id=obj
        ) from error
    except CollectionsCaptureError as error:
        raise ReadingBookmarkHold(error.reason, portable_id=obj) from error


async def upload_kept_copy(owner, client, scope, obj, head, record, check) -> None:
    """Upload only the bytes of the owner's queued descriptor and check the final receipt."""
    check()
    with _transfer(owner, obj, record) as (store, identity):
        payload = store.open_copy(identity)
        if (
            len(payload) != record["size"]
            or "sha256:" + sha256(payload).hexdigest() != record["digest"]
        ):
            raise ReadingCopyChanged("reading_copy_changed", portable_id=obj)

        async def blocks():
            for offset in range(0, len(payload), DEFAULT_CHUNK_SIZE):
                check()
                yield payload[offset : offset + DEFAULT_CHUNK_SIZE]

        check()
        reply = await client.request_product_sync(
            "PUT",
            _endpoint(obj),
            params={**scope, "head": head},
            raw_content=blocks(),
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
            },
        )
    check()
    check_scope(reply, scope)
    if (
        reply.get("stored") is not True
        or reply.get("id") != obj
        or reply.get("head") != head
        or type(reply.get("size")) is not int
        or reply["size"] != record["size"]
        or reply.get("digest") != record["digest"]
    ):
        raise ReadingBookmarkHold("reading_copy_unverified", portable_id=obj)


async def receive_kept_copy(owner, client, scope, obj, head, record, check) -> str:
    """Verify the bounded response before switching the native file and receipt together."""
    check()
    with _transfer(owner, obj, record) as (store, identity):
        if record["size"] > store.max_copy_bytes:
            raise ReadingBookmarkHold("offline_copy_too_large", portable_id=obj)
        try:
            payload = await client._read_sync_bytes(
                _endpoint(obj),
                params={**scope, "head": head},
                size=record["size"],
                check=check,
            )
        except ValueError as error:
            check()
            raise ReadingBookmarkHold(
                "reading_copy_unverified", portable_id=obj
            ) from error
        check()
        with store.stage_verified_copy(identity, record, payload) as candidate:
            check()
            return owner.apply(obj, head, record, staged_copy=candidate)
