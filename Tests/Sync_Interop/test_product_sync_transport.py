"""Observe native sync operations at the authenticated HTTP boundary."""

import json
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from tldw_chatbook.Sync_Interop.media_originals import FEATURE, probe_media_originals
from tldw_chatbook.Sync_Interop.reading_exchange import (
    ReadingConflict,
    ReadingTransport,
)
from tldw_chatbook.tldw_api import TLDWAPIClient


@asynccontextmanager
async def _home(serve):
    api = TLDWAPIClient("https://home.test")
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        yield api


@pytest.mark.asyncio
async def test_library_exchange_preserves_conditional_conflicts_and_refuses_other_routes():
    uid = str(uuid4())
    scope = {"device_id": "desktop", "dataset_id": "personal"}
    calls = []

    def serve(request):
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            assert dict(request.url.params) == scope
            return httpx.Response(200, json={"selected": True})
        assert json.loads(request.content) == scope
        if request.method == "PUT":
            return httpx.Response(409, json={"detail": "changed"})
        return httpx.Response(200, json={"items": []})

    root = "/api/v1/sync"
    async with _home(serve) as api:
        transport = ReadingTransport(api)
        assert await transport.request(
            "GET", f"{root}/reading/readiness", params=scope
        ) == {"selected": True}
        assert await transport.request(
            "POST", f"{root}/reading/content/scan", json=scope
        ) == {"items": []}
        with pytest.raises(ReadingConflict):
            await transport.request("PUT", f"{root}/prompts/items/{uid}", json=scope)
        for method, path in [
            ("POST", "/api/v1/notes"),
            ("GET", f"{root}/reading/enable"),
            ("POST", f"{root}/reading/../devices"),
            ("POST", f"{root}/blob-uploads"),
        ]:
            with pytest.raises(ValueError, match="library sync operation"):
                await transport.request(method, path, json=scope)
    assert calls == [
        ("GET", f"{root}/reading/readiness"),
        ("POST", f"{root}/reading/content/scan"),
        ("PUT", f"{root}/prompts/items/{uid}"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["chat-details", "studio-files"])
async def test_research_file_protocol_uses_both_metadata_and_chunk_routes(resource):
    root = f"/api/v1/sync/research-workspace-{resource}"
    calls = []

    def serve(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(200, json={"ok": True})

    async with _home(serve) as api:
        transport = ReadingTransport(api)
        await transport.request("GET", f"{root}/readiness")
        await transport.request("POST", f"{root}/scan", json={})
        await transport.request("POST", f"{root}/upload", json={"index": 0})
        await transport.request("POST", f"{root}/download", json={"index": 0})
    assert calls == [
        ("GET", f"{root}/readiness"),
        ("POST", f"{root}/scan"),
        ("POST", f"{root}/upload"),
        ("POST", f"{root}/download"),
    ]


@pytest.mark.asyncio
async def test_reading_copy_streams_at_selected_head_and_declared_size():
    uid = str(uuid4())
    params = {"dataset_id": "personal", "head": "selected"}
    data = b"kept copy"

    async def blocks():
        yield data[:4]
        yield data[4:]

    def serve(request):
        assert request.url.path == f"/api/v1/sync/reading/content/items/{uid}/bytes"
        assert dict(request.url.params) == params
        if request.method == "PUT":
            assert request.content == data
            assert request.headers["Content-Length"] == str(len(data))
            assert request.headers["Content-Type"] == "application/octet-stream"
            return httpx.Response(200, json={"stored": True})
        assert request.method == "GET"
        return httpx.Response(200, content=data)

    async with _home(serve) as api:
        assert await api.upload_sync_reading_copy(
            uid, params=params, content=blocks(), size=len(data)
        ) == {"stored": True}
        assert (
            await api.read_sync_reading_copy(
                uid, params=params, size=len(data), check=lambda: None
            )
            == data
        )


@pytest.mark.asyncio
async def test_media_inventory_probe_only_records_explicit_consent():
    scope = {"device_id": "desktop", "dataset_id": "personal"}
    route = "/api/v1/sync/media/originals"

    def serve(request):
        enabling = request.method == "POST"
        if enabling:
            assert request.url.path == f"{route}/enable"
            assert json.loads(request.content) == scope
        else:
            assert request.method == "GET"
            assert request.url.path == f"{route}/readiness"
            assert dict(request.url.params) == scope
        return httpx.Response(
            200, json={**scope, "feature": FEATURE, "selected": enabling}
        )

    async with _home(serve) as api:
        assert not await probe_media_originals(api, **scope)
        assert await probe_media_originals(api, **scope, enabling=True)


@pytest.mark.asyncio
async def test_media_inventory_and_versioned_transfers_use_the_enrolled_scope():
    uid = str(uuid4())
    scope = {"device_id": "desktop", "dataset_id": "personal"}
    route = "/api/v1/sync/media/originals"
    head = {**scope, "media_uuid": uid, "head": "selected"}
    mutation = {**scope, "expected_head": "selected", "upload_id": "upload"}

    def serve(request):
        if request.method == "GET":
            assert request.url.path == route
            assert dict(request.url.params) == {**scope, "after": "3", "limit": "50"}
            return httpx.Response(200, json={"items": [head]})
        if request.method == "POST":
            assert request.url.path == f"{route}/capture"
            assert json.loads(request.content) == head
            return httpx.Response(200, json=head)
        assert request.method == "PUT"
        assert request.url.path == f"{route}/{uid}"
        assert json.loads(request.content) == mutation
        return httpx.Response(200, json={"head": "next"})

    async with _home(serve) as api:
        page = await api.list_sync_media_originals(scope, after=3, limit=50)
        assert page["items"] == [head]
        assert await api.capture_sync_media_original(head) == head
        assert await api.put_sync_media_original(uid, mutation) == {"head": "next"}


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [-1, True, "1/complete", 1.5])
async def test_invalid_chunk_index_never_reaches_transport(index):
    def unexpected_request(request):
        pytest.fail("invalid index reached the transport")

    async with _home(unexpected_request) as api:
        with pytest.raises(ValueError, match="chunk index"):
            await api.put_sync_blob_chunk(
                "upload",
                index,
                b"x",
                dataset_id="personal",
                offset_bytes=0,
                chunk_hash="hash",
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("upload_id", ["", ".", "..", "a/b", "a\\b"])
async def test_invalid_upload_id_never_reaches_transport(upload_id):
    def unexpected_request(request):
        pytest.fail("invalid upload ID reached the transport")

    async with _home(unexpected_request) as api:
        with pytest.raises(ValueError, match="upload ID"):
            await api.put_sync_blob_chunk(
                upload_id, 0, b"x", dataset_id="personal", offset_bytes=0, chunk_hash="hash"
            )
        with pytest.raises(ValueError, match="upload ID"):
            await api.complete_sync_blob_upload(upload_id, dataset_id="personal")
