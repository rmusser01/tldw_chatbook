"""Exercise the application timer against a real, authenticated Reading List home."""

import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_automatic_database_notes_live as automatic_notes
from Tests.Sync_Interop import test_settings_binary_companion as companion
from Tests.Sync_Interop import test_settings_database_notes_companion as notes
from Tests.Sync_Interop.test_reading_content_live import (
    NATIVE,
    Library,
    children,
    home_item,
)
from tldw_chatbook.Library.collections_capture_models import (
    CaptureHighlightDraft,
    CapturePageRequest,
    CaptureSaveRequest,
    ExternalMediaReference,
    ExternalNoteReference,
)
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
from tldw_chatbook.Sync_Interop import notes_purge_sync

binary_home = companion.binary_home
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.timeout(1800),
]


class TimedReading(automatic_notes.TimedChatbook):
    """Use the production startup and minute callbacks with Settings closed."""

    def __init__(self, device):
        super().__init__(device)
        self.reading_bookmark_sync = device.app.reading_bookmark_sync

    async def exchange_result(self):
        await asyncio.wait_for(self.finished.get(), timeout=420)
        status = self.reading_bookmark_sync.last_automatic_reading
        assert status is not None
        assert "retry" not in status[1], status[1]
        return status[1]


@asynccontextmanager
async def installation(path, url, key):
    library = Library(path, url, key)
    try:
        yield library
    finally:
        library.device.app.local_workspace_db.close()
        await library.close()


async def toggle(library):
    await companion.settings(
        library.device,
        "#settings-automatic-reading",
        "Automatic Reading List sync…",
        allow_hold=True,
    )


@pytest.fixture(autouse=True)
def isolated_replica_keys(monkeypatch):
    """Keep this home and all its enrollment proofs off the OS keychain."""
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )


async def test_automatic_reading_both_ways_and_after_restart(binary_home, tmp_path):
    home, url, key = binary_home
    desktop = tmp_path / "desktop"
    articles = NATIVE + "/items"
    searches = NATIVE + "/saved-searches"
    peer = home_item(home, "Peer journal", "peer", content="a coastal note")
    peer_path = f"{articles}/{peer}"
    original = b"Desktop\x00\xffarchive\r\nwith exact bytes"
    async with installation(desktop, url, key) as lib:
        repo = lib.repo
        local = repo.save_capture(
            CaptureSaveRequest(
                repo.authority_key,
                "https://example.org/local",
                title="Local journal",
                text_content="a coastal note",
            )
        ).capture.identity
        repo.save_highlight(
            local,
            CaptureHighlightDraft(
                "coastal",
                "Desktop annotation 🪶",
                json.dumps({"strategy": "exact_offset", "start": 2, "end": 9}),
                color="green",
            ),
        )
        lib.copies.save_copy(local, original, "application/octet-stream")
        saved = repo.create_saved_search(
            "Desktop search", CapturePageRequest(repo.authority_key, search="journal")
        )
        home.post(
            peer_path + "/highlight",
            json=dict(
                quote="coastal",
                note="Home annotation",
                anchor_strategy="exact_offset",
                start_offset=2,
                end_offset=9,
                color="yellow",
            ),
        ).raise_for_status()
        home.post(
            searches,
            json=dict(name="Home search", query={"q": "coastal"}, sort="created_desc"),
        ).raise_for_status()
        kept = (
            home.post(
                peer_path + "/archive",
                json={"format": "md", "source": "text", "retention_days": 0},
            )
            .raise_for_status()
            .json()
        )
        home_bytes = home.get(kept["download_url"]).raise_for_status().content
        assert b"coastal" in home_bytes

        # The only manual product actions enroll. No manual exchange follows.
        await lib.enroll()
        await toggle(lib)
        assert home.get(articles).raise_for_status().json()["total"] == 1
        app = TimedReading(lib.device)
        async with app.run_test():
            assert "Sent 1, received 1" in await app.exchange_result()
        [sent] = [
            row
            for row in home.get(articles).raise_for_status().json()["items"]
            if row["title"] == "Local journal"
        ]
        path = f"{articles}/{sent['id']}"
        remote = lib.item("Peer journal")
        assert children(home, sent["id"], "highlights") == []
        assert not repo.list_highlights(remote).items
        assert home.get(searches).raise_for_status().json()["total"] == 1

        local_note = lib.device.db.add_note("Desktop Note", "Desktop body")
        home_note = (
            home.post(
                "/api/v1/notes/", json=dict(title="Home Note", content="Home body")
            )
            .raise_for_status()
            .json()["id"]
        )
        repo.link_note(local, ExternalNoteReference(repo.authority_key, local_note))
        home.post(
            peer_path + "/links/note", json={"note_id": home_note}
        ).raise_for_status()
        await notes._enable(lib.device, [])
        assert (await automatic_notes.toggle(lib.device))[
            "Automatic Notes sync"
        ] == "On"
        assert "enabled" in await lib.run("content")
        control = lib.device.app.reading_bookmark_sync
        assert not control.capture_automatic_reading().active
        await toggle(lib)
        assert control.capture_automatic_reading().grant is None
        await toggle(lib)
        assert control.capture_automatic_reading().active
        app = TimedReading(lib.device)
        async with app.run_test():
            assert "Reading List content sent" in await app.exchange_result()
            [annotation] = children(home, sent["id"], "highlights")
            assert annotation["note"] == "Desktop annotation 🪶"
            [received] = repo.list_highlights(remote).items
            assert received.note == "Home annotation"
            assert [
                row.note_reference.note_id for row in repo.list_note_links(remote).items
            ] == [home_note]
            assert [
                row["note_id"] for row in children(home, sent["id"], "links")["links"]
            ] == [local_note]
            assert lib.copies.open_copy(remote) == home_bytes
            out = (
                home.get(path)
                .raise_for_status()
                .json()["metadata"]["archive_output_id"]
            )
            assert (
                home.get(f"/api/v1/outputs/{out}/download").raise_for_status().content
                == original
            )
            assert {
                row.name: row.request.search
                for row in repo.list_saved_searches(page=1).items
            } == {
                "Desktop search": "journal",
                "Home search": "coastal",
            }
            [search] = [
                row
                for row in home.get(searches).raise_for_status().json()["items"]
                if row["name"] == "Desktop search"
            ]
            assert search["query"]["q"] == "journal"

            # Wait for the next real minute tick, including a conflicting child.
            home.patch(path, json={"title": "Edited on home"}).raise_for_status()
            repo.update_capture(
                remote,
                expected_revision=repo.get_detail(remote).revision,
                changes={"title": "Edited on desktop"},
            )
            home.patch(
                f"{searches}/{search['id']}", json={"name": "Home edit"}
            ).raise_for_status()
            repo.update_saved_search(
                saved.search_id,
                expected_revision=saved.revision,
                name="Desktop edit",
                request=saved.request,
            )
            assert "Held on this device 1" in await app.exchange_result()
            assert repo.get_detail(local).title == "Edited on home"
            assert (
                home.get(peer_path).raise_for_status().json()["title"]
                == "Edited on desktop"
            )

    home.patch(path, json={"title": "Home while offline"}).raise_for_status()
    async with installation(desktop, url, key) as lib:
        assert lib.copies.open_copy(lib.item("Edited on desktop")) == home_bytes
        app = TimedReading(lib.device)
        async with app.run_test():
            await app.exchange_result()
        assert lib.repo.get_detail(local).title == "Home while offline"
        [conflict] = [
            r
            for r in await lib.run("review")
            if r["record"].get("kind") == "saved_search"
        ]
        assert (conflict["local"]["name"], conflict["record"]["name"]) == (
            "Desktop edit",
            "Home edit",
        )
        await toggle(lib)
        assert lib.device.app.reading_bookmark_sync.capture_content().selected
        home.patch(path, json={"title": "Wait on home"}).raise_for_status()
        lib.repo.update_capture(
            remote,
            expected_revision=lib.repo.get_detail(remote).revision,
            changes={"title": "Wait on desktop"},
        )
        app = TimedReading(lib.device)
        async with app.run_test():
            await app.tick()
        assert lib.repo.get_detail(local).title == "Home while offline"
        assert (
            home.get(peer_path).raise_for_status().json()["title"]
            == "Edited on desktop"
        )


async def enable_automatic_media(lib):
    await companion.settings(
        lib.device, "#settings-manual-sync-media", "Enable Media file sync"
    )
    rows = await companion.settings(
        lib.device, "#settings-automatic-media", "Start automatic Media sync"
    )
    assert rows["Automatic Media sync"] == "On"


async def test_automatic_reading_media_links_wait_for_separate_media_approval(
    binary_home, tmp_path
):
    home, url, key = binary_home
    original = b"Coastal reading source\r\n"
    source = tmp_path / "source.txt"
    source.write_bytes(original)
    async with installation(tmp_path / "writer", url, key) as writer:
        media = writer.device.app.media_db
        added = LocalMediaReadingService(media).add_media(
            media_type="document", file_paths=[str(source)], title="Coastal source"
        )
        media_id = added["items"][0]["media_id"]
        media_uuid = media.get_media_by_id(media_id)["uuid"]
        row = writer.repo.save_capture(
            CaptureSaveRequest(
                writer.repo.authority_key,
                "https://example.org/field",
                title="Field log",
            )
        ).capture
        writer.repo.update_capture(
            row.identity,
            expected_revision=row.revision,
            changes={
                "media_reference": ExternalMediaReference(
                    writer.repo.authority_key, str(media_id)
                )
            },
        )
        await writer.enroll()
        assert "enabled" in await writer.run("content")
        await enable_automatic_media(writer)
        await toggle(writer)
        app = TimedReading(writer.device)
        async with app.run_test():
            await app.exchange_result()
        [sent] = home.get(NATIVE + "/items").raise_for_status().json()["items"]
        path = f"{NATIVE}/items/{sent['id']}"
        assert home.get(path).raise_for_status().json()["media_uuid"] == media_uuid

    async with installation(tmp_path / "reader", url, key) as reader:
        await reader.enroll()
        assert "enabled" in await reader.run("content")
        await toggle(reader)
        app = TimedReading(reader.device)
        async with app.run_test():
            await app.exchange_result()
        item = reader.item("Field log")
        assert reader.repo.get_detail(item).media_reference is None
        media = reader.device.app.media_db
        library = LocalMediaReadingService(media)
        assert library.search_media(limit=10, offset=0)["total"] == 0
        await enable_automatic_media(reader)
        app = TimedReading(reader.device)
        async with app.run_test():
            await app.exchange_result()
        linked = reader.repo.get_detail(item).media_reference
        assert linked.authority_key == reader.repo.authority_key
        assert media.get_media_by_id(int(linked.item_id))["uuid"] == media_uuid
        assert library.download_media_file(int(linked.item_id))["content"] == original
