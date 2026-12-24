from types import SimpleNamespace
from uuid import uuid4
from hashlib import sha256

import pytest

from tldw_chatbook.Sync_Interop.reading_exchange import ReadingConflict, exchange


@pytest.mark.asyncio
async def test_native_copy_replaced_after_metadata_acceptance_publishes_new_version(
    tmp_path,
):
    from Tests.Library.test_reading_content_owner import library
    from tldw_chatbook.Library.collections_offline_store import CollectionsOfflineStore
    from tldw_chatbook.Library.reading_content_owner import ReadingContentOwner

    with library(tmp_path / "reading.db") as (repo, selected):
        store = CollectionsOfflineStore(
            repo, data_root=tmp_path, authority_fingerprint="native-reader"
        )
        owner = ReadingContentOwner(
            selected.bookmarks, selected.selection_key, copy_store=store
        )
        parent = str(uuid4())
        selected.bookmarks.apply(parent, "article", BOOK)
        capture = owner.copy_identity(parent)
        store.save_copy(capture, b"previous", "text/plain")
        accepted, uploaded = [], []

        async def metadata(method, path, **params):
            if method == "POST":
                return {**SCOPE, "items": [accepted[-1]], "held": 0, "next": None}
            request = params["json"]
            assert request["expected_head"] == (None if not accepted else "file-1")
            if not accepted:
                store.delete_copy(capture)
                store.save_copy(capture, b"replacement", "text/plain")
            item = dict(
                id=path.rsplit("/", 1)[1],
                head=f"file-{len(accepted) + 1}",
                record=request["record"],
            )
            accepted.append(item)
            return {**SCOPE, **item}

        async def upload(item_id, *, params, content, size):
            data = b"".join([chunk async for chunk in content])
            assert item_id == accepted[-1]["id"]
            assert size == len(data)
            uploaded.append(data)
            return {
                **SCOPE,
                "id": accepted[-1]["id"],
                "head": params["head"],
                "stored": True,
                "digest": "sha256:" + sha256(data).hexdigest(),
                "size": len(data),
            }

        transport = SimpleNamespace(
            request=metadata, client=SimpleNamespace(upload_sync_reading_copy=upload)
        )
        first = await exchange(
            owner, transport, **SCOPE, check=lambda: None, content=True
        )
        assert (first.sent, first.held, owner.reviews()) == (0, 1, [])
        second = await exchange(
            owner, transport, **SCOPE, check=lambda: None, content=True
        )
        assert (second.sent, second.held, uploaded) == (1, 0, [b"replacement"])


SCOPE = dict(dataset_id="personal", device_id="chatbook", owner_epoch=str(uuid4()))
BOOK = dict(
    url="https://example.org/",
    canonical_url="https://example.org/",
    title="A",
    summary=None,
    note="",
    tags=["History"],
    created_at="2026-12-10",
    published_at=None,
    read_at=None,
    status="saved",
    favorite=False,
)


@pytest.mark.asyncio
async def test_lost_permission_after_response_never_commits_locally():
    obj = str(uuid4())
    rows = []
    active = True

    def check():
        if not active:
            raise RuntimeError("target changed")

    async def request(*args, **kwargs):
        nonlocal active
        active = False
        return {
            **SCOPE,
            "items": [{"id": obj, "head": "h", "record": BOOK}],
            "held": 0,
            "next": None,
        }

    owner = SimpleNamespace(
        local_page=lambda *_: [], apply=lambda *args: rows.append(args)
    )
    with pytest.raises(RuntimeError, match="target changed"):
        await exchange(owner, SimpleNamespace(request=request), **SCOPE, check=check)
    assert not rows


@pytest.mark.asyncio
async def test_conflicted_push_preserves_copy_and_allows_other_bookmarks():
    conflict, clean = str(uuid4()), str(uuid4())
    prepared = {
        "id": conflict,
        "mutation_id": str(uuid4()),
        "expected_head": None,
        "record": BOOK,
    }
    received = []
    owner = SimpleNamespace(
        local_page=lambda after, limit: [] if after else ["local"],
        outgoing=lambda _: prepared,
        apply=lambda *item: received.append(item[0]) or "applied",
    )

    async def request(method, path, **kwargs):
        if method == "PUT":
            raise ReadingConflict()
        if method == "GET":
            return {**SCOPE, "selected": True}
        return {
            **SCOPE,
            "items": [
                {"id": conflict, "head": "h", "record": BOOK},
                {"id": clean, "head": "h", "record": BOOK},
            ],
            "held": 0,
            "next": None,
        }

    result = await exchange(
        owner, SimpleNamespace(request=request), **SCOPE, check=lambda: None
    )
    assert received == [clean]
    assert (result.sent, result.received, result.held) == (0, 1, 1)


@pytest.mark.asyncio
async def test_mismatched_ack_cannot_consume_frozen_request():
    obj = str(uuid4())
    prepared = {
        "id": obj,
        "mutation_id": str(uuid4()),
        "expected_head": None,
        "record": BOOK,
    }
    committed = []
    owner = SimpleNamespace(
        local_page=lambda *_: ["a"],
        outgoing=lambda _: prepared,
        acknowledge=lambda *args: committed.append(args),
    )

    async def request(*args, **kwargs):
        return {**SCOPE, "id": obj, "head": "h", "record": {**BOOK, "note": "changed"}}

    with pytest.raises(ValueError):
        await exchange(
            owner, SimpleNamespace(request=request), **SCOPE, check=lambda: None
        )
    assert committed == []


@pytest.mark.asyncio
async def test_conflict_does_not_hide_a_retirement_from_the_local_owner():
    obj = str(uuid4())
    request_data = {
        "id": obj,
        "expected_head": "before",
        "mutation_id": str(uuid4()),
        "record": BOOK,
    }
    retirements = []
    owner = SimpleNamespace(
        local_page=lambda after, _: ["local"] if not after else [],
        outgoing=lambda _: request_data,
        apply=lambda *item: retirements.append(item) or "held",
    )

    async def request(method, path, **kwargs):
        if method == "PUT":
            raise ReadingConflict()
        if method == "GET":
            return {**SCOPE, "selected": True}
        return {
            **SCOPE,
            "items": [{"id": obj, "head": "retired", "record": None}],
            "held": 0,
            "next": None,
        }

    result = await exchange(
        owner, SimpleNamespace(request=request), **SCOPE, check=lambda: None
    )
    assert retirements == [(obj, "retired", None)]
    assert result.held == 1


@pytest.mark.asyncio
async def test_locally_retired_bookmark_counts_once_when_the_home_copy_survives():
    from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold

    obj = str(uuid4())

    def outgoing(_):
        raise ReadingBookmarkHold("reading_native_deleted", portable_id=obj)

    owner = SimpleNamespace(
        local_page=lambda after, _: [] if after else ["local"], outgoing=outgoing
    )

    async def request(method, path, **kwargs):
        assert method == "POST"
        return {
            **SCOPE,
            "items": [{"id": obj, "head": "h", "record": BOOK}],
            "held": 0,
            "next": None,
        }

    result = await exchange(
        owner, SimpleNamespace(request=request), **SCOPE, check=lambda: None
    )
    assert result.held == 1 and result.sent == result.received == 0


@pytest.mark.asyncio
async def test_reading_transport_limits_requests_to_product_sync_and_maps_conflict():
    import httpx

    from tldw_chatbook.Sync_Interop.reading_exchange import ReadingTransport
    from tldw_chatbook.tldw_api import TLDWAPIClient

    calls = []

    def serve(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(409, json={"detail": "changed"})

    api = TLDWAPIClient("https://home.test")
    transport = ReadingTransport(api)
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        with pytest.raises(ReadingConflict):
            await transport.request("POST", "/api/v1/sync/reading/scan", json=SCOPE)
        for method, path in (
            ("DELETE", "/api/v1/sync/reading/scan"),
            ("POST", "/api/v1/devices"),
            ("GET", "https://elsewhere.invalid/api/v1/sync/reading/readiness"),
        ):
            with pytest.raises(ValueError):
                await transport.request(method, path)
    assert calls == [("POST", "/api/v1/sync/reading/scan")]
