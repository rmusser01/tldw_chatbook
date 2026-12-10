"""Verify the Settings worker against the companion HTTP API and ordinary product readers."""

import asyncio
from functools import partial
from hashlib import sha256
import json
from uuid import uuid4

import pytest

from Tests.Sync_Interop import test_settings_database_notes_companion as notes
from Tests.Sync_Interop import test_settings_binary_companion as companion
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_models import (
    CaptureHighlightDraft,
    CapturePageRequest,
    CaptureSaveRequest,
    ExternalNoteReference,
)
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.collections_offline_store import CollectionsOfflineStore
from tldw_chatbook.Sync_Interop.reading_content_contract import ROUTE
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.timeout(480),
]
NATIVE = "/api/v1/reading"
binary_home = companion.binary_home


class Library:
    def __init__(self, directory, url, key, *, quota=5 * 1024 * 1024):
        self.device = companion.new_device(directory, url, key)
        self.db = LibraryCollectionsDB(directory / "reading.db")
        self.repo = CollectionsCaptureRepository(
            self.db, authority_key="local:" + directory.name
        )
        self.copies = CollectionsOfflineStore(
            self.repo,
            data_root=directory,
            authority_fingerprint=sha256(directory.name.encode()).hexdigest(),
            max_copy_bytes=quota,
            max_authority_bytes=quota,
        )
        self.device.app.collections_capture_repository = self.repo
        self.device.app.collections_offline_store = self.copies
        self.screen = SettingsScreen(self.device.app)

    async def run(self, purpose="content", decision=None):
        action = await asyncio.to_thread(_capture, self.screen, purpose)
        return await asyncio.to_thread(_run, self.screen, action, decision)

    async def enroll(self):
        await self.device.enroll()
        assert "enabled" in await self.run("bookmarks")

    def item(self, title):
        [item] = self.repo.list_page(
            CapturePageRequest(self.repo.authority_key, search=title)
        ).items
        return item.identity

    async def close(self):
        self.db.close()
        self.device.app.media_db.close_connection()
        await self.device.app.server_context_provider.close_cached_client()
        await self.device.close()


def home_item(home, title, slug, **fields):
    return (
        home.post(
            NATIVE + "/save",
            json=dict(
                title=title,
                url=f"https://example.org/{slug}",
                archive_mode="never",
                **fields,
            ),
        )
        .raise_for_status()
        .json()["id"]
    )


def children(home, item, resource):
    return home.get(f"{NATIVE}/items/{item}/{resource}").raise_for_status().json()


async def test_explicit_selection_restores_the_actual_earlier_archive(
    binary_home, tmp_path
):
    home, url, key = binary_home
    library = Library(tmp_path / "archive-reader", url, key)
    try:
        item = home_item(
            home, "Field diary", "diary", content="A line from the original article."
        )
        path = f"{NATIVE}/items/{item}"
        created = home.get(path).raise_for_status().json()["created_at"]
        archives = []
        for title in ("First edition", "Second edition"):
            result = (
                home.post(
                    path + "/archive",
                    json={"format": "md", "title": title, "retention_days": 0},
                )
                .raise_for_status()
                .json()
            )
            archives.append(
                (result, home.get(result["download_url"]).raise_for_status().content)
            )
        (earlier, old_bytes), (_, new_bytes) = archives
        assert old_bytes != new_bytes
        await library.enroll()
        await library.run()
        await library.run()
        capture = library.item("Field diary")
        assert library.copies.open_copy(capture) == new_bytes
        selected = (
            home.post(
                path + "/archive/select",
                json={
                    "output_id": earlier["output_id"],
                    "expected_item_created_at": created,
                },
            )
            .raise_for_status()
            .json()
        )
        assert (
            selected["output_id"] == earlier["output_id"]
            and selected["digest"] == "sha256:" + sha256(old_bytes).hexdigest()
        )
        await library.run()
        assert library.copies.open_copy(capture) == old_bytes
    finally:
        await library.close()


async def test_annotations_searches_and_verified_kept_copies_both_ways(
    binary_home, tmp_path
):
    home, url, key = binary_home
    desktop, laptop = (
        Library(tmp_path / "desktop", url, key),
        Library(tmp_path / "laptop", url, key, quota=8),
    )
    try:
        local = desktop.repo.save_capture(
            CaptureSaveRequest(
                desktop.repo.authority_key,
                "https://example.org/local",
                title="Local journal",
                text_content="a coastal note",
            )
        ).capture.identity
        peer = home_item(home, "Peer journal", "peer", content="a coastal note")
        query = CapturePageRequest(
            desktop.repo.authority_key,
            search="journal",
            statuses=("saved",),
            favorite=True,
            tags=("Coast",),
            domain="example.org",
            sort="saved_desc",
        )
        desktop.repo.create_saved_search("Desktop search", query)
        note = "  exact 🪶\r\n e\u0301  "
        desktop.repo.save_highlight(
            local,
            CaptureHighlightDraft(
                "coastal",
                note,
                json.dumps({"strategy": "exact_offset", "start": 2, "end": 9}),
                color="green",
            ),
        )
        original = b"Desktop\x00\xffarchive\r\nwith exact bytes"
        desktop.copies.save_copy(local, original, "application/octet-stream")
        home.post(
            f"{NATIVE}/items/{peer}/highlight",
            json=dict(
                quote="coastal",
                note=note + "home",
                anchor_strategy="exact_offset",
                start_offset=2,
                end_offset=9,
                color="yellow",
            ),
        ).raise_for_status()
        home.post(
            NATIVE + "/saved-searches",
            json=dict(name="Home search", query={"q": "coastal"}, sort="created_desc"),
        ).raise_for_status()
        kept = (
            home.post(
                f"{NATIVE}/items/{peer}/archive",
                json={"format": "md", "source": "text", "retention_days": 0},
            )
            .raise_for_status()
            .json()
        )
        home_bytes = home.get(kept["download_url"]).raise_for_status().content
        assert b"coastal" in home_bytes

        await desktop.enroll()
        await companion.settings(
            desktop.device,
            "#settings-reading-content",
            "Reading List content…",
            allow_hold=True,
        )
        assert desktop.device.app.reading_bookmark_sync.capture_content().selected
        assert (
            home.get(NATIVE + "/saved-searches").raise_for_status().json()["total"] == 1
        )
        await companion.settings(
            desktop.device,
            "#settings-reading-content",
            "Reading List content…",
            allow_hold=True,
        )
        [home_local] = [
            r
            for r in home.get(NATIVE + "/items").raise_for_status().json()["items"]
            if r["title"] == "Local journal"
        ]
        [sent] = children(home, home_local["id"], "highlights")
        assert (sent["quote"], sent["note"], sent["color"]) == (
            "coastal",
            note,
            "green",
        )
        [received] = desktop.repo.list_highlights(desktop.item("Peer journal")).items
        assert (received.quote, received.note, received.color) == (
            "coastal",
            note + "home",
            "yellow",
        )
        assert json.loads(received.anchor_json)["start"] == 2
        searches = {
            r["name"]: r
            for r in home.get(NATIVE + "/saved-searches")
            .raise_for_status()
            .json()["items"]
        }
        assert searches["Desktop search"]["query"]["q"] == "journal"
        assert searches["Desktop search"]["query"]["favorite"] is True
        assert {
            row.name: row.request.search
            for row in desktop.repo.list_saved_searches(page=1).items
        } == {"Desktop search": "journal", "Home search": "coastal"}
        assert desktop.copies.open_copy(desktop.item("Peer journal")) == home_bytes
        detail = (
            home.get(f"{NATIVE}/items/{home_local['id']}").raise_for_status().json()
        )
        out = detail["metadata"]["archive_output_id"]
        assert (
            home.get(f"/api/v1/outputs/{out}/download").raise_for_status().content
            == original
        )
        assert "content sent 0, received 0" in await desktop.run()

        await laptop.enroll()
        await laptop.run("bookmarks")
        assert laptop.repo.list_saved_searches(page=1).total == 0
        assert not laptop.repo.get_detail(laptop.item("Local journal")).offline_copy
        target = laptop.device.app.reading_bookmark_sync.capture().selected
        scope = dict(
            dataset_id=target["dataset"],
            device_id=target["device"],
            owner_epoch=target["owner_epoch"],
        )
        assert (
            home.get(
                ROUTE + "/readiness",
                params={k: v for k, v in scope.items() if k != "owner_epoch"},
            )
            .raise_for_status()
            .json()["selected"]
            is False
        )
        assert home.post(ROUTE + "/scan", json=scope).status_code == 403
        await laptop.run()
        await laptop.run()
        assert laptop.repo.list_saved_searches(page=1).total == 2
        assert not laptop.repo.get_detail(laptop.item("Local journal")).offline_copy
        await laptop.close()
        laptop = Library(tmp_path / "laptop", url, key)
        assert laptop.device.app.reading_bookmark_sync.capture_content().selected
        await laptop.run()
        assert laptop.copies.open_copy(laptop.item("Local journal")) == original
        assert laptop.copies.open_copy(laptop.item("Peer journal")) == home_bytes

        # A client can lose its connection after metadata is accepted. Both
        # ordinary readers keep their older verified file during recovery.
        selected = desktop.device.app.reading_bookmark_sync.capture().selected
        scope = dict(
            dataset_id=selected["dataset"],
            device_id=selected["device"],
            owner_epoch=selected["owner_epoch"],
        )
        page = home.post(ROUTE + "/scan", json=scope).raise_for_status().json()
        [descriptor] = [
            x
            for x in page["items"]
            if (x["record"] or {}).get("digest")
            == "sha256:" + sha256(original).hexdigest()
        ]
        new_bytes = b"updated archive\r\n\x00\xff"
        proposed = {
            **descriptor["record"],
            "size": len(new_bytes),
            "digest": "sha256:" + sha256(new_bytes).hexdigest(),
        }
        item_path = ROUTE + "/items/" + descriptor["id"]
        change = {
            **scope,
            "expected_head": descriptor["head"],
            "mutation_id": str(uuid4()),
            "record": proposed,
        }
        response = home.put(item_path, json=change).raise_for_status().json()
        params = {**scope, "head": response["head"]}
        for invalid in (new_bytes[:-1], b"x" * len(new_bytes)):
            assert (
                home.put(
                    item_path + "/bytes", params=params, content=invalid
                ).status_code
                == 422
            )
        await laptop.run()
        assert laptop.copies.open_copy(laptop.item("Local journal")) == original
        assert (
            home.get(f"/api/v1/outputs/{out}/download").raise_for_status().content
            == original
        )
        assert home.put(item_path, json=change).raise_for_status().json() == response
        assert (
            home.put(item_path + "/bytes", params=params, content=new_bytes)
            .raise_for_status()
            .json()["stored"]
            is True
        )
        await laptop.run()
        assert laptop.copies.open_copy(laptop.item("Local journal")) == new_bytes
        # Ordinary retirement on the home keeps a previously enrolled reader's
        # verified archive and annotations when it returns.
        home.delete(
            f"{NATIVE}/items/{home_local['id']}", params={"hard": True}
        ).raise_for_status()
        await laptop.run()
        surviving = laptop.item("Local journal")
        assert laptop.copies.open_copy(surviving) == new_bytes
        assert [h.note for h in laptop.repo.list_highlights(surviving).items] == [note]
        assert home.get(f"{NATIVE}/items/{home_local['id']}").status_code == 404
    finally:
        await laptop.close()
        await desktop.close()


async def test_linked_notes_wait_for_same_dataset_target_and_survive_restart(
    binary_home, tmp_path, monkeypatch
):
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Sync_Interop import notes_purge_sync

    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    home, url, key = binary_home
    first, offline = (
        Library(tmp_path / "first", url, key),
        Library(tmp_path / "offline", url, key),
    )
    try:
        local_note = first.device.db.add_note("Desktop Note", "original content")
        home_note = (
            home.post(
                "/api/v1/notes/", json=dict(title="Home Note", content="home original")
            )
            .raise_for_status()
            .json()["id"]
        )
        peer = home_item(home, "Links", "links")
        home.post(
            f"{NATIVE}/items/{peer}/links/note", json={"note_id": home_note}
        ).raise_for_status()
        await first.enroll()
        await first.run()
        await notes._enable(first.device, [])
        await notes._run(first.device)
        await first.run()
        capture = first.item("Links")
        assert [
            x.note_reference.note_id for x in first.repo.list_note_links(capture).items
        ] == [home_note]
        first.repo.link_note(
            capture, ExternalNoteReference(first.repo.authority_key, local_note)
        )
        await first.run()
        assert {x["note_id"] for x in children(home, peer, "links")["links"]} == {
            local_note,
            home_note,
        }
        await offline.enroll()
        await offline.run()
        await offline.run()
        assert offline.device.db.get_note_by_id(home_note) is None
        assert offline.repo.list_note_links(offline.item("Links")).total == 0
        assert (
            len(
                [
                    row
                    for row in await offline.run("review")
                    if row["record"]["kind"] == "note_link"
                ]
            )
            == 2
        )
        await offline.close()
        offline = Library(tmp_path / "offline", url, key)
        await notes._enable(offline.device, [])
        await notes._run(offline.device)
        await offline.run()
        assert {
            x.note_reference.note_id
            for x in offline.repo.list_note_links(offline.item("Links")).items
        } == {local_note, home_note}
        assert offline.device.db.get_note_by_id(home_note)["content"] == "home original"
    finally:
        await offline.close()
        await first.close()


async def test_populated_library_adoption_concurrent_edit_and_future_clauses(
    binary_home, tmp_path
):
    from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable

    home, url, key = binary_home
    library = Library(tmp_path / "populated", url, key)
    try:
        item = home_item(home, "Server version", "shared")
        local = library.repo.save_capture(
            CaptureSaveRequest(
                library.repo.authority_key,
                "https://example.org/shared",
                title="Desktop version",
            )
        ).capture
        library.repo.save_highlight(
            local.identity, CaptureHighlightDraft("the local quote")
        )
        saved = library.repo.create_saved_search(
            "Before edits", CapturePageRequest(library.repo.authority_key)
        )
        await library.enroll()
        await library.run()
        await library.run()
        assert children(home, item, "highlights") == []
        [parent] = [r for r in await library.run("review") if r["domain"] == "bookmark"]
        assert (parent["local"]["title"], parent["record"]["title"]) == (
            "Desktop version",
            "Server version",
        )
        await library.run("review", (parent, "home"))
        await library.run()
        assert library.repo.get_detail(local.identity).title == "Server version"
        assert [h["quote"] for h in children(home, item, "highlights")] == [
            "the local quote"
        ]

        [search] = (
            home.get(NATIVE + "/saved-searches").raise_for_status().json()["items"]
        )
        path = f"{NATIVE}/saved-searches/{search['id']}"
        home.patch(path, json={"name": "Home edit"}).raise_for_status()
        library.repo.update_saved_search(
            saved.search_id,
            expected_revision=saved.revision,
            name="Desktop edit",
            request=saved.request,
        )
        await library.run()
        [conflict] = [
            r
            for r in await library.run("review")
            if r["record"].get("kind") == "saved_search"
        ]
        assert (
            conflict["local"]["name"] == "Desktop edit"
            and conflict["record"]["name"] == "Home edit"
        )
        home.patch(path, json={"name": "Later home edit"}).raise_for_status()
        with pytest.raises(ReadingUnavailable):
            await library.run("review", (conflict, "local"))
        assert library.repo.list_saved_searches(page=1).items[0].name == "Desktop edit"
        await library.run()
        [updated] = [
            r
            for r in await library.run("review")
            if r["record"].get("kind") == "saved_search"
        ]
        await library.run("review", (updated, "local"))
        await library.run()
        assert (
            home.get(NATIVE + "/saved-searches")
            .raise_for_status()
            .json()["items"][0]["name"]
            == "Desktop edit"
        )

        # A future connector can supply a well-formed definition that neither native query editor runs.
        selected = library.device.app.reading_bookmark_sync.capture().selected
        scope = dict(
            dataset_id=selected["dataset"],
            device_id=selected["device"],
            owner_epoch=selected["owner_epoch"],
        )
        uid = str(uuid4())
        future = dict(
            v=1,
            kind="saved_search",
            name="Future definition",
            created_at="2026-12-10T00:00:00Z",
            query={
                "v": 7,
                "predicate": {"any": [{"shape": "coast"}]},
                "order_by": ["unpublished_rank"],
            },
        )
        home.put(
            ROUTE + "/items/" + uid,
            json={
                **scope,
                "expected_head": None,
                "mutation_id": str(uuid4()),
                "record": future,
            },
        ).raise_for_status()
        await library.run()
        [pending] = [r for r in await library.run("review") if r["id"] == uid]
        assert pending["record"] == future and pending["actionable"] is False
        assert library.repo.list_saved_searches(page=1).total == 1
        assert (
            home.get(NATIVE + "/saved-searches").raise_for_status().json()["total"] == 1
        )
        anchor = {"strategy": "edition_paragraph", "edition": 3, "span": [4, 8]}
        library.repo.save_highlight(
            local.identity,
            CaptureHighlightDraft("future quote", "keep this note", json.dumps(anchor)),
        )
        await library.run()
        rows = home.post(ROUTE + "/scan", json=scope).raise_for_status().json()["items"]
        [held_anchor] = [
            entry["record"]
            for entry in rows
            if (entry["record"] or {}).get("quote") == "future quote"
        ]
        assert (
            held_anchor["anchor"] == anchor and held_anchor["note"] == "keep this note"
        )
        assert [entry["quote"] for entry in children(home, item, "highlights")] == [
            "the local quote"
        ]
    finally:
        await library.close()
