"""Exercise Reading List consent, startup, periodic exchange and stop over HTTP."""

from functools import partial
import json

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_reading_content_live as reading
from Tests.Sync_Interop import test_reading_live_interop as live
from Tests.Sync_Interop.test_automatic_chat_live import startup
from Tests.Sync_Interop.test_automatic_database_notes_live import TimedChatbook, toggle
from Tests.Sync_Interop.test_settings_binary_companion import settings
from tldw_chatbook.Library.collections_capture_models import (
    CaptureHighlightDraft,
    CapturePageRequest,
    CaptureSaveRequest,
    ExternalNoteReference,
)
from tldw_chatbook.Sync_Interop import notes_purge_sync

pytestmark = reading.pytestmark
reading_home = live.reading_home
NATIVE = reading.NATIVE


@pytest.mark.parametrize("reading_home", ["automatic_reading"], indirect=True)
@pytest.mark.timeout(1500)
async def test_background_reading_exchange_without_sync_now(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(reading.notes, "COMPANION_URL", url)
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    directory = tmp_path / "reader"
    desktop = reading.Library(directory, url, key)

    def titles():
        items = home.get(NATIVE + "/items").raise_for_status().json()["items"]
        return {item["title"]: item["id"] for item in items}

    def save(title, slug):
        return desktop.repo.save_capture(
            CaptureSaveRequest(
                desktop.repo.authority_key,
                f"https://example.org/{slug}",
                title=title,
                text_content="a coastal note",
            )
        ).capture.identity

    async def switch():
        await settings(
            desktop.device,
            "#settings-reading-automatic",
            "Automatic Reading List sync…",
            allow_hold=True,
        )

    try:
        local = save("Desktop diary", "diary")
        peer = reading.home_item(
            home, "Server journal", "journal", content="a coastal note"
        )
        await desktop.device.enroll()
        await settings(
            desktop.device,
            "#settings-reading-bookmarks",
            "Reading List bookmarks…",
            allow_hold=True,
        )
        await reading.notes._enable(desktop.device, [])
        assert (await toggle(desktop.device))["Automatic Notes sync"] == "On"
        await switch()
        # Enabling richer content later must leave the earlier timer bookmark-only.
        await settings(
            desktop.device,
            "#settings-reading-content",
            "Reading List content…",
            allow_hold=True,
        )
        desktop.repo.create_saved_search(
            "Desktop search",
            CapturePageRequest(
                desktop.repo.authority_key, search="diary", favorite=True
            ),
        )
        home.post(
            NATIVE + "/saved-searches",
            json={
                "name": "Home search",
                "query": {"q": "journal"},
                "sort": "created_desc",
            },
        ).raise_for_status()
        assert titles() == {"Server journal": peer}
        assert (
            desktop.repo.list_page(CapturePageRequest(desktop.repo.authority_key)).total
            == 1
        )

        await startup(desktop.device)
        assert set(titles()) == {"Server journal", "Desktop diary"}
        desktop.item("Server journal")
        assert desktop.repo.list_saved_searches(page=1).total == 1
        searches_url = NATIVE + "/saved-searches"
        assert home.get(searches_url).raise_for_status().json()["total"] == 1

        # Only fresh consent can expand the scope.
        await switch()
        await switch()
        app = TimedChatbook(desktop.device)
        async with app.run_test():
            await app.tick()
            assert desktop.repo.list_saved_searches(page=1).total == 2
            assert home.get(searches_url).raise_for_status().json()["total"] == 2
            remote = desktop.item("Server journal")
            sent = titles()["Desktop diary"]
            local_note = desktop.device.db.add_note("Desktop Note", "original content")
            home_note = (
                home.post(
                    "/api/v1/notes/",
                    json={"title": "Home Note", "content": "home original"},
                )
                .raise_for_status()
                .json()["id"]
            )
            desktop.repo.link_note(
                local, ExternalNoteReference(desktop.repo.authority_key, local_note)
            )
            home.post(
                f"{NATIVE}/items/{peer}/links/note", json={"note_id": home_note}
            ).raise_for_status()
            desktop.repo.save_highlight(
                local,
                CaptureHighlightDraft(
                    "coastal",
                    "Diary 🍃",
                    json.dumps({"strategy": "exact_offset", "start": 2, "end": 9}),
                    color="green",
                ),
            )
            home.post(
                f"{NATIVE}/items/{peer}/highlight",
                json={
                    "quote": "coastal",
                    "note": "Journal",
                    "anchor_strategy": "exact_offset",
                    "start_offset": 2,
                    "end_offset": 9,
                    "color": "yellow",
                },
            ).raise_for_status()
            original = b"Desktop\x00\xffarchive\r\nwith exact bytes"
            desktop.copies.save_copy(local, original, "application/octet-stream")
            archive = (
                home.post(
                    f"{NATIVE}/items/{peer}/archive",
                    json={"format": "md", "source": "text", "retention_days": 0},
                )
                .raise_for_status()
                .json()
            )
            kept = home.get(archive["download_url"]).raise_for_status().content
            assert b"coastal" in kept
            await app.tick()
            [uploaded] = reading.children(home, sent, "highlights")
            [received] = desktop.repo.list_highlights(remote).items
            assert (uploaded["quote"], uploaded["note"], uploaded["color"]) == (
                "coastal",
                "Diary 🍃",
                "green",
            )
            assert (received.quote, received.note, received.color) == (
                "coastal",
                "Journal",
                "yellow",
            )
            assert (
                home.get(f"/api/v1/notes/{local_note}")
                .raise_for_status()
                .json()["content"]
                == "original content"
            )
            assert (
                desktop.device.db.get_note_by_id(home_note)["content"]
                == "home original"
            )
            assert [
                r["note_id"] for r in reading.children(home, sent, "links")["links"]
            ] == [local_note]
            assert [
                r.note_reference.note_id
                for r in desktop.repo.list_note_links(remote).items
            ] == [home_note]
            searches = (
                home.get(NATIVE + "/saved-searches").raise_for_status().json()["items"]
            )
            [query] = [r["query"] for r in searches if r["name"] == "Desktop search"]
            assert query["q"] == "diary" and query["favorite"] is True
            assert {
                r.name: r.request.search
                for r in desktop.repo.list_saved_searches(page=1).items
            } == {"Desktop search": "diary", "Home search": "journal"}
            assert desktop.copies.open_copy(remote) == kept
            detail = home.get(f"{NATIVE}/items/{sent}").raise_for_status().json()
            out = detail["metadata"]["archive_output_id"]
            assert (
                home.get(f"/api/v1/outputs/{out}/download").raise_for_status().content
                == original
            )

        await desktop.close()
        reading.home_item(home, "While away", "offline")
        desktop = reading.Library(directory, url, key)
        await startup(desktop.device)
        desktop.item("While away")
        assert desktop.copies.open_copy(desktop.item("Server journal")) == kept
        await switch()
        reading.home_item(home, "Server private", "server-private")
        save("Desktop private", "desktop-private")
        await startup(desktop.device)
        assert "Desktop private" not in titles()
        assert not desktop.repo.list_page(
            CapturePageRequest(desktop.repo.authority_key, search="Server private")
        ).items
    finally:
        await desktop.close()
