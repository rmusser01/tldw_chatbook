"""Opt-in stress checks against a disposable authenticated home and two local stores."""

import asyncio
from contextlib import contextmanager
from hashlib import sha256, shake_256
import os
from threading import Barrier
import wave

import httpx
import pytest

from Tests.Sync_Interop import test_automatic_files_live as files
from Tests.Sync_Interop import test_automatic_libraries_live as libraries
from Tests.Sync_Interop import test_prompt_artifacts_live as prompts
from tldw_chatbook.DB import private_sqlite_process
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Sync_Interop.sync_state_repository import automatic_profile_reads

pytestmark = [
    *libraries.pytestmark,
    pytest.mark.skipif(
        os.environ.get("TLDW_SYNC_STRESS") != "1",
        reason="Opt in to multi-device stress tests",
    ),
]
reading_home = libraries.reading_home
isolated_replica_keys = libraries.isolated_replica_keys


@pytest.fixture(autouse=True)
def app_sqlite_helper(monkeypatch):
    """Match the POSIX application's private file validation for sustained work."""
    if os.name != "posix":
        yield
        return
    monkeypatch.setattr(private_sqlite_process, "_SHARE_PREPARE_HELPER", True)
    try:
        yield
    finally:
        assert private_sqlite_process.SHARED_PREPARE_HELPER.retire()


async def enroll_pair(first, second):
    a = await first.enroll()
    b = await second.enroll()
    assert a["dataset_id"] == b["dataset_id"]
    assert a["device_id"] != b["device_id"]
    return a, b


@pytest.mark.timeout(1200)
async def test_concurrent_prompt_edits_need_review_and_independent_edits_converge(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(libraries.notes, "COMPANION_URL", url)
    async with (
        libraries.installation(tmp_path / "a", url, key) as (a, _, left),
        libraries.installation(tmp_path / "b", url, key) as (b, _, right),
    ):
        await enroll_pair(a.device, b.device)
        for lib in (a, b):
            await libraries.research.enable(lib.device, "prompts")
            assert "is on" in await lib.run("automatic-prompts")
        poll_a = a.device.app.reading_bookmark_sync.poll_automatic_prompts
        poll_b = b.device.app.reading_bookmark_sync.poll_automatic_prompts
        seed = (
            home.post(prompts.PROMPTS, json=prompts.server_recipe())
            .raise_for_status()
            .json()
        )
        uid = seed["uuid"]
        await asyncio.gather(poll_a(), poll_b())
        for editor in (left, right):
            prompts.assert_native_copies(home, editor, seed)

        # Both installations must submit changes against exactly the same head.
        # Synchronize at dispatch so neither can observe the other's edit first.
        barrier = Barrier(2, timeout=45)
        send = httpx.AsyncHTTPTransport.handle_async_request
        replies = []

        async def race(transport, request):
            if (
                request.method == "PUT"
                and request.url.path == f"/api/v1/sync/prompts/items/{uid}"
            ):
                await asyncio.to_thread(barrier.wait)
                response = await send(transport, request)
                replies.append(response.status_code)
                return response
            return await send(transport, request)

        left.update_prompt(uid, {"details": "Device A"})
        right.update_prompt(uid, {"details": "Device B"})
        with monkeypatch.context() as patch:
            patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", race)
            await asyncio.gather(poll_a(), poll_b())
        assert sorted(replies) == [200, 409]
        saved = prompts.home_prompt(home, uid)
        assert saved["details"] in {"Device A", "Device B"}
        for lib, editor, label in ((a, left, "Device A"), (b, right, "Device B")):
            assert editor.get_prompt(uid)["details"] == label
            reviews = await prompts.exchange(lib.device, review=True)
            if saved["details"] == label:
                assert reviews == []
            else:
                [conflict] = reviews
                assert conflict["local"]["details"] == label
                assert conflict["record"]["details"] == saved["details"]
                await prompts.exchange(
                    lib.device, review=True, decision=(conflict, "home")
                )

        originals = [
            editor.create_prompt(dict(name=name, user_prompt="First"))
            for editor, name in ((left, "From A"), (right, "From B"))
        ]
        for i in range(3):
            edits = [
                editor.update_prompt(
                    row["uuid"], {"user_prompt": f"Round {i} from {row['name']}"}
                )
                for editor, row in zip((left, right), originals, strict=True)
            ]
            await asyncio.gather(poll_a(), poll_b())
            # A device may scan before its peer has published.
            await asyncio.gather(poll_a(), poll_b())
            for editor in (left, right):
                for row in (saved, *edits):
                    prompts.assert_native_copies(home, editor, row)
        for lib in (a, b):
            assert await prompts.exchange(lib.device, review=True) == []


CHUNK = 65536
BREAK_AT = 4 * CHUNK
CLIPS = 251
PAGE_SIZE = 40


def original(reader, directory, name, size):
    """Remove the selected source after ingestion so only managed bytes can travel."""
    path = directory / (name + ".wav")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(shake_256(name.encode()).digest(size))
    digest = sha256(path.read_bytes()).hexdigest()
    result = reader.add_media(media_type="audio", file_paths=[str(path)], title=name)
    assert result["status"] == "success", result
    path.unlink()
    return digest


def inventory(fetch):
    """Walk the native reader's full inventory and reject duplicate titles or rows."""
    rows, total = fetch(0)
    for offset in range(PAGE_SIZE, total, PAGE_SIZE):
        more, current = fetch(offset)
        assert current == total
        rows.extend(more)
    index = {row["title"]: row["id"] for row in rows}
    assert len(index) == len(rows) == total
    return index


def local_index(device):
    reader = LocalMediaReadingService(device.app.media_db)

    def fetch(offset):
        page = reader.search_media(limit=PAGE_SIZE, offset=offset)
        return page["items"], page["total"]

    return inventory(fetch)


def server_index(home):
    def fetch(offset):
        params = {"page": 1 + offset // PAGE_SIZE, "results_per_page": PAGE_SIZE}
        page = home.get("/api/v1/media/", params=params).raise_for_status().json()
        return page["items"], page["pagination"]["total_items"]

    return inventory(fetch)


def check_originals(home, a, b, expected):
    server = server_index(home)
    assert server.keys() == expected.keys()
    identities = {}
    for name, mid in server.items():
        path = f"/api/v1/media/{mid}"
        identities[name] = home.get(path).raise_for_status().json()["uuid"]
        assert (
            sha256(home.get(path + "/file").raise_for_status().content).hexdigest()
            == expected[name]
        )
    assert len(set(identities.values())) == len(expected)
    for device in (a, b):
        local = local_index(device)
        assert local.keys() == expected.keys()
        reader = LocalMediaReadingService(device.app.media_db)
        for name, mid in local.items():
            assert device.app.media_db.get_media_by_id(mid)["uuid"] == identities[name]
            data = reader.download_media_file(mid)["content"]
            assert sha256(data).hexdigest() == expected[name]
    return identities


async def media_pass(device):
    with automatic_profile_reads(device.app.sync_state_repository):
        return await device.app.manual_sync_control_service.poll_automatic_media()


@contextmanager
def network(monkeypatch, *, interrupt=False, offline=False):
    """Let the first four chunks through, then fail every retry at the transport."""
    send = httpx.AsyncHTTPTransport.handle_async_request
    offsets = {"up": [], "down": []}
    attempts = []

    async def dispatch(transport, request):
        path = request.url.path
        if offline:
            attempts.append(request.method)
            raise httpx.ConnectError("offline", request=request)
        if (
            request.method == "PUT"
            and "/sync/blob-uploads/" in path
            and "/chunks/" in path
        ):
            direction, offset = "up", int(request.url.params["offset_bytes"])
        elif (
            request.method == "GET"
            and "/sync/attachments/" in path
            and "offset" in request.url.params
        ):
            direction, offset = "down", int(request.url.params["offset"])
        else:
            return await send(transport, request)
        offsets[direction].append(offset)
        if interrupt and offset >= BREAK_AT:
            raise httpx.ReadError("interrupted chunk", request=request)
        return await send(transport, request)

    with monkeypatch.context() as patch:
        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", dispatch)
        yield offsets
    if offline:
        assert attempts


async def lose_receipt(home, device, monkeypatch):
    """Drop successful publication replies, including any in-request retries."""
    send = httpx.AsyncHTTPTransport.handle_async_request
    receipts = []

    async def drop(transport, request):
        response = await send(transport, request)
        if request.method == "PUT" and "/sync/media/originals/" in request.url.path:
            await response.aread()
            assert response.status_code == 200
            receipts.append(response.json()["head"])
            raise httpx.ReadError("lost publication receipt", request=request)
        return response

    with monkeypatch.context() as patch:
        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", drop)
        await media_pass(device)
    assert len(set(receipts)) == 1
    published = server_index(home)
    assert "Lost reply" in published
    with network(monkeypatch) as replay:
        assert await media_pass(device) == "Media files sent 1, received 0."
    assert not replay["up"]
    assert server_index(home) == published


@pytest.mark.parametrize("reading_home", ["large_media"], indirect=True)
@pytest.mark.timeout(2700)
async def test_media_resume_offline_reopen_and_large_inventory(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    remote = b"Home library document.\n" * 190000
    files.server_original(home, "From home", remote)
    expected = {"From home": sha256(remote).hexdigest()}

    def installation(name):
        return files.pair.chatbook(tmp_path / name, url, key, monkeypatch)

    async with installation("left") as (a, _, _), installation("right") as (b, _, _):
        ids = await enroll_pair(a, b)
        for device in (a, b):
            await files.settings(
                device, "#settings-manual-sync-media", "Enable Media file sync"
            )
            await files.settings(device, files.MEDIA, "Start automatic Media sync")
        expected["Left"] = original(
            LocalMediaReadingService(a.app.media_db), tmp_path, "Left", 8 * 1024 * 1024
        )
        with network(monkeypatch, interrupt=True) as interrupted:
            await asyncio.gather(media_pass(a), media_pass(b))
        for offsets in interrupted.values():
            assert offsets[:5] == list(range(0, BREAK_AT + 1, CHUNK))
        assert set(server_index(home)) == {"From home"}
        assert local_index(b) == {}
        assert set(local_index(a)) == {"Left"}

    async with installation("left") as (a, _, _), installation("right") as (b, _, _):
        left = LocalMediaReadingService(a.app.media_db)
        right = LocalMediaReadingService(b.app.media_db)
        for device, enrollment in zip((a, b), ids, strict=True):
            current = device.app.sync_state_repository.get_sync_v2_profile_state(
                **device.scope
            )
            assert current["device_id"] == enrollment["device_id"]
            with network(monkeypatch, offline=True):
                await files.startup(device)
                if device is b:
                    assert local_index(b) == {}
                    expected["Right"] = original(
                        right, tmp_path, "Right", 2 * 1024 * 1024
                    )
        assert set(server_index(home)) == {"From home"}
        with network(monkeypatch) as resumed:
            await files.startup(b)
        assert resumed["down"] == list(range(BREAK_AT, len(remote), CHUNK))
        with network(monkeypatch) as resumed:
            await files.startup(a)
        assert resumed["up"] == list(range(BREAK_AT, 8 * 1024 * 1024 + 44, CHUNK))
        expected["Lost reply"] = original(left, tmp_path, "Lost reply", 3 * CHUNK)
        await lose_receipt(home, a, monkeypatch)
        await media_pass(b)
        initial = check_originals(home, a, b, expected)
        for index in range(CLIPS):
            name = f"Clip {index:03d}"
            expected[name] = original(left, tmp_path, name, 48 * 1024)
        assert await media_pass(a) == f"Media files sent {CLIPS}, received 0."
        assert await media_pass(b) == f"Media files sent 0, received {CLIPS}."
        identities = check_originals(home, a, b, expected)
        assert initial.items() <= identities.items()
        with network(monkeypatch) as replay:
            results = await asyncio.gather(media_pass(a), media_pass(b))
        assert results == ["Media files sent 0, received 0."] * 2
        assert not any(replay.values())
        assert check_originals(home, a, b, expected) == identities
