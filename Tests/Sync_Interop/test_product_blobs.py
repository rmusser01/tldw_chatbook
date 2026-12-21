"""Verify binary transfer at the SDK's actual HTTP boundary."""

from hashlib import sha256
from io import BytesIO
import json

import httpx
import pytest

from tldw_chatbook.tldw_api import TLDWAPIClient


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, endpoint",
    [
        ("DELETE", "/api/v1/sync/blob-uploads"),
        ("POST", "/api/v1/sync-other/blob-uploads"),
        ("GET", "https://elsewhere.invalid/api/v1/sync/attachments"),
    ],
)
async def test_product_sync_rejects_unrelated_operations_before_transport(method, endpoint):
    api = TLDWAPIClient("https://home.test")
    with pytest.raises(ValueError, match="Unknown library sync operation"):
        await api.exchange_sync_library(method, endpoint)


def digest(data):
    return "sha256:" + sha256(data).hexdigest()


def manifest(data, step):
    return {
        "dataset_id": "ds",
        "attachment_id": "file",
        "availability": "available",
        "content_type": "application/octet-stream",
        "size_bytes": len(data),
        "payload_hash": digest(data),
        "blob_id": "stored",
        "chunks": [
            {
                "chunk_index": i,
                "offset_bytes": start,
                "size_bytes": len(part),
                "chunk_hash": digest(part),
                "download_url": "https://elsewhere.invalid/private",
            }
            for i, start in enumerate(range(0, len(data), step))
            for part in [data[start : start + step]]
        ],
    }


def arguments(data):
    return dict(
        dataset_id="ds",
        attachment_id="file",
        content_type="application/octet-stream",
        size_bytes=len(data),
        payload_hash=digest(data),
        check=lambda: None,
        chunk_size=4,
    )


@pytest.mark.asyncio
async def test_attachment_negotiation_verifies_the_registered_owner_and_device():
    requests = []

    def serve(request):
        requests.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "device_id": "desktop",
                "user_id": "another owner",
                "status": "active",
                "capabilities": {
                    "supported_adapter_versions": {"chat.message": [1, 2]}
                },
            },
        )

    api = TLDWAPIClient("https://home.test")
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        for device in ("..", "../another", "desktop"):
            with pytest.raises(ValueError):
                await api.enable_sync_v2_chat_attachment_version(
                    device_id=device, server_owner_user_id="owner"
                )
    assert requests == ["/api/v1/sync/devices/desktop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_home", ["selected", "other"])
async def test_attachment_approval_pins_the_current_account_device_and_personal_home(reply_home):
    def serve(request):
        assert request.method == "POST" and request.url.path == "/api/v1/sync/profile/bootstrap"
        body = json.loads(request.content)
        assert body["requested_domains"] == ["chat.conversation", "chat.message"]
        assert body["supported_adapter_versions"]["chat.message"] == [1, 2]
        assert body["client_instance"]["manual_product_dataset_id"] == "selected"
        return httpx.Response(200, json={
            "user_id": "owner", "active_dataset_id": reply_home, "profile_bootstrapped": True,
            "device": {"device_id": "desktop", "registered": True, "client_type": "chatbook"},
            "dataset": {"dataset_id": reply_home, "default_personal": True, "client_family": "chatbook",
                        "encryption_policy": "server_trusted_v1"},
        })

    api = TLDWAPIClient("https://home.test")
    async with httpx.AsyncClient(base_url=api.base_url, transport=httpx.MockTransport(serve)) as api._client:
        approval = api.enable_sync_v2_chat_attachment_version(
            device_id="desktop", server_owner_user_id="owner", dataset_id="selected",
        )
        if reply_home == "selected":
            await approval
        else:
            with pytest.raises(ValueError, match="Chat attachment enrollment"):
                await approval


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"short", b"oversize"])
async def test_raw_range_rejects_every_length_except_the_requested_length(content):
    def serve(request):
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, content=content)

    api = TLDWAPIClient("https://home.test")
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        with pytest.raises(ValueError):
            await api.read_sync_blob_chunk("file", dataset_id="ds", offset=5, size=6)


@pytest.mark.asyncio
async def test_interrupted_download_reuses_verified_chunks_and_rejects_corruption():
    from tldw_chatbook.Sync_Interop.product_blobs import download_blob

    data = b"\x00abc\xffdefghi"
    offsets = []
    corrupt = True

    def serve(request):
        assert request.url.host == "home.test"
        if request.url.path.endswith("/manifest"):
            return httpx.Response(200, json=manifest(data, 4))
        off, size = int(request.url.params["offset"]), int(request.url.params["size"])
        offsets.append(off)
        return httpx.Response(
            200, content=b"oops" if corrupt and off == 4 else data[off : off + size]
        )

    api = TLDWAPIClient("https://home.test")
    stage = BytesIO()
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        with pytest.raises(ValueError):
            await download_blob(api, destination=stage, **arguments(data))
        assert stage.getvalue() == data[:4]
        corrupt = False
        await download_blob(api, destination=stage, **arguments(data))
    assert offsets == [0, 4, 4, 8]
    assert stage.tell() == 0 and stage.read() == data


@pytest.mark.asyncio
async def test_upload_resumes_only_missing_chunks_and_checks_full_owner_bytes():
    from tldw_chatbook.Sync_Interop.product_blobs import upload_blob

    data = b"\xf0abc\x00efg!"
    sent, starts, completes = [], [], []

    def serve(request):
        if request.url.path.endswith("/blob-uploads"):
            body = json.loads(request.content)
            assert (body["domain"], body["object_id"], body["device_id"]) == (
                "chat.message",
                "message",
                "desktop",
            )
            starts.append(body["idempotency_key"])
            return httpx.Response(
                200,
                json={
                    "upload_id": "up",
                    "dataset_id": "ds",
                    "attachment_id": "file",
                    "chunk_size": 4,
                    "chunk_count": 3,
                    "uploaded_chunks": [0],
                    "missing_chunks": [1, 2],
                    "status": "uploading",
                },
            )
        if request.url.path.endswith("/complete"):
            completes.append(True)
            return httpx.Response(
                200,
                json={
                    "stored": True,
                    "status": "available",
                    "dataset_id": "ds",
                    "attachment_id": "file",
                    "upload_id": "up",
                    "size_bytes": len(data),
                    "payload_hash": digest(data),
                },
            )
        index = int(request.url.path.rsplit("/", 1)[1])
        chunk = request.content
        assert int(request.url.params["offset_bytes"]) == index * 4
        assert request.url.params["chunk_hash"] == digest(chunk)
        sent.append((index, chunk))
        return httpx.Response(
            200,
            json={
                "accepted": True,
                "chunk_index": index,
                "upload_id": "up",
                "size_bytes": len(chunk),
                "chunk_hash": digest(chunk),
            },
        )

    api = TLDWAPIClient("https://home.test")
    options = dict(
        **arguments(data),
        device_id="desktop",
        domain="chat.message",
        object_id="message",
    )
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        assert await upload_blob(api, source=BytesIO(data), **options) == "up"
        with pytest.raises(ValueError):
            await upload_blob(api, source=BytesIO(b"bad!" + data[4:]), **options)
    assert sent == [(1, data[4:8]), (2, data[8:])]
    assert len(set(starts)) == 1 and completes == [True]
