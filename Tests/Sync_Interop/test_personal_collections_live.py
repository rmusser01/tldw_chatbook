"""Exercise editable personal collections through Settings, native libraries and a real home."""

from contextlib import closing
from functools import partial
from pathlib import Path
import json
import sqlite3
from uuid import uuid4

import pytest

from Tests.Sync_Interop.test_reading_content_live import Library
from Tests.Sync_Interop import test_settings_binary_companion as companion
from Tests.Sync_Interop import test_settings_database_notes_companion as notes
from tldw_chatbook.Library.collections_legacy_recovery import LegacyCollectionsRecovery
from tldw_chatbook.Library.personal_collections import (
    PersonalCollectionChanged,
    PersonalCollections,
    personal_collections_for_app,
)
from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    ROUTE,
    new_member,
    new_record,
)
from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.timeout(480),
]
binary_home = companion.binary_home
PRODUCT = "/api/v1/personal-collections"
PURPOSE = "personal-collections"
REVIEW = "personal-collections-review"


def home_get(home, uid):
    return home.get(f"{PRODUCT}/{uid}").raise_for_status().json()


def home_edit(home, current, **fields):
    return (
        home.put(
            f"{PRODUCT}/{current['id']}",
            json={
                "expected_revision": current["revision"],
                "record": {**current["record"], **fields},
            },
        )
        .raise_for_status()
        .json()
    )


async def test_mounted_settings_edits_from_both_products_and_offline_restart(
    binary_home, tmp_path
):
    home, url, key = binary_home
    desktop = Library(tmp_path / "desktop", url, key)
    laptop = Library(tmp_path / "laptop", url, key)
    try:
        local = PersonalCollections(desktop.repo)
        labels = [
            new_member("other", "Oral history"),
            new_member("note", "Notes from the coast"),
        ]
        record = {**new_record("Coastal diary", "Desktop 🪶\r\n"), "members": labels}
        own = local.create(record)
        separate = (
            home.post(PRODUCT, json={"record": new_record("Coastal diary", "Home")})
            .raise_for_status()
            .json()
        )
        assert separate["id"] != own["id"]
        await desktop.device.enroll()
        await companion.settings(
            desktop.device,
            "#settings-personal-collections",
            "Personal collections…",
            allow_hold=True,
        )
        assert home.get(PRODUCT).raise_for_status().json()["total"] == 1
        assert local.list_page()["total"] == 1
        action = desktop.device.app.reading_bookmark_sync.capture_personal_collections().enrollment
        scope = {"dataset_id": action.selected["dataset"], "device_id": action.device}
        assert (
            home.get("/api/v1/sync/reading/readiness", params=scope)
            .raise_for_status()
            .json()["selected"]
            is False
        )
        await companion.settings(
            desktop.device,
            "#settings-personal-collections",
            "Personal collections…",
            allow_hold=True,
        )
        assert local.get(separate["id"])["record"] == separate["record"]
        assert home_get(home, own["id"])["record"] == record
        assert local.list_page()["total"] == 2
        assert home.get(PRODUCT).raise_for_status().json()["total"] == 2
        assert "sent 0, received 0" in await desktop.run(PURPOSE)

        await laptop.device.enroll()
        await laptop.run(PURPOSE)
        await laptop.run(PURPOSE)
        assert PersonalCollections(laptop.repo).get(own["id"])["record"] == record
        await laptop.close()
        # The home edits a received collection while Chatbook edits the other one.
        expected = home_edit(
            home,
            home_get(home, own["id"]),
            members=list(reversed(labels)),
            archived=True,
        )
        received = local.get(separate["id"])
        changed = local.replace(
            received["id"],
            received["revision"],
            {**received["record"], "description": "Revised on desktop"},
        )
        await desktop.run(PURPOSE)
        assert home_get(home, separate["id"])["record"] == changed["record"]
        assert local.get(own["id"])["record"] == expected["record"]
        laptop = Library(tmp_path / "laptop", url, key)
        await laptop.run(PURPOSE)
        returning = PersonalCollections(laptop.repo)
        archived = returning.get(own["id"])
        assert archived["record"] == expected["record"]
        assert returning.get(separate["id"])["record"] == changed["record"]
        restored = returning.replace(
            own["id"],
            archived["revision"],
            {**archived["record"], "archived": False, "members": labels[:1]},
        )
        await laptop.run(PURPOSE)
        assert home_get(home, own["id"])["record"] == restored["record"]
        assert home.get("/api/v1/reading/items").raise_for_status().json()["total"] == 0
    finally:
        await laptop.close()
        await desktop.close()


async def test_reviewed_legacy_import_is_stable_and_conflicting_changes_need_current_versions(
    binary_home, tmp_path
):
    home, url, key = binary_home
    library = Library(tmp_path / "original", url, key)
    try:
        owner = PersonalCollections(library.repo)
        fixture = json.loads(
            (
                Path(__file__).with_name("fixtures")
                / "legacy_collections_export_v1.json"
            ).read_text()
        )
        with library.db.transaction() as conn:
            conn.executemany(
                "INSERT INTO library_collections VALUES (:collection_id,:name,:description,:created_at,:updated_at,:deleted_at)",
                fixture["collections"],
            )
            conn.executemany(
                "INSERT INTO library_collection_items VALUES (:membership_id,:collection_id,:source_type,:source_id,:title,:created_at)",
                fixture["memberships"],
            )
        recovery = LegacyCollectionsRecovery(
            library.db, clock=lambda: fixture["exported_at"]
        )
        original = recovery.export_json(
            tmp_path / "before.json", overwrite_identity=None
        ).read_bytes()
        preview = owner.preview_legacy()
        assert owner.list_page()["total"] == 0
        assert len(preview["collections"]) == 2
        outcome = owner.import_legacy(preview["witness"])
        assert outcome["imported"] == 2
        assert (
            owner.import_legacy(owner.preview_legacy()["witness"])["already_imported"]
            == 2
        )
        assert (
            recovery.export_json(
                tmp_path / "after.json", overwrite_identity=None
            ).read_bytes()
            == original
        )
        await library.device.enroll()
        await library.run(PURPOSE)
        await library.run(PURPOSE)
        remote = {
            x["record"]["name"]: x
            for x in home.get(PRODUCT).raise_for_status().json()["items"]
        }
        assert set(remote) == {"Active", "Retired"}
        assert remote["Retired"]["record"]["archived"] is True
        assert remote["Retired"]["record"]["members"][0]["source_type"] == "other"
        members = remote["Active"]["record"]["members"]
        assert [m["title"] for m in members] == [
            "Stored Note title",
            "Stored Media title",
        ]
        assert all(m["target"] is None for m in members)
        assert "unknown-item" not in json.dumps(remote)
        assert "note-absent" not in json.dumps(remote)
        uid = remote["Active"]["id"]
        mine = owner.get(uid)
        owner.replace(
            uid, mine["revision"], {**mine["record"], "name": "Chatbook edit"}
        )
        theirs = home_edit(home, remote["Active"], name="Home edit")
        await library.run(PURPOSE)
        [review] = await library.run(REVIEW)
        assert review["local"]["name"] == "Chatbook edit"
        assert review["record"]["name"] == "Home edit"
        home_edit(home, theirs, name="Newest home edit")
        with pytest.raises(ReadingUnavailable):
            await library.run(REVIEW, (review, "local"))
        assert owner.get(uid)["record"]["name"] == "Chatbook edit"
        await library.run(PURPOSE)
        [fresh] = await library.run(REVIEW)
        await library.run(REVIEW, (fresh, "local"))
        await library.run(PURPOSE)
        assert home_get(home, uid)["record"]["name"] == "Chatbook edit"
        assert (
            owner.import_legacy(owner.preview_legacy()["witness"])["already_imported"]
            == 2
        )
        assert owner.get(uid)["record"]["name"] == "Chatbook edit"
        assert (
            recovery.export_json(
                tmp_path / "edited.json", overwrite_identity=None
            ).read_bytes()
            == original
        )
    finally:
        await library.close()


async def test_first_link_uuid_collision_and_lost_write_reply_survive_restart(
    binary_home, tmp_path, monkeypatch
):
    from tldw_chatbook.Sync_Interop.reading_exchange import ReadingTransport

    home, url, key = binary_home
    library = Library(tmp_path / "replay", url, key)
    try:
        owner = PersonalCollections(library.repo)
        created = owner.create(new_record("Independent local copy"))
        uid = created["id"]
        await library.device.enroll()
        await library.run(PURPOSE)
        selected = library.device.app.reading_bookmark_sync.capture_personal_collections().enrollment.selected
        scope = {
            "dataset_id": selected["dataset"],
            "device_id": selected["device"],
            "owner_epoch": selected["owner_epoch"],
        }
        scan = home.post(ROUTE + "/scan", json={**scope, "owner_epoch": str(uuid4())})
        assert scan.status_code == 412
        other = new_record("Independent home copy")
        home.put(
            f"{ROUTE}/items/{uid}",
            json={
                **scope,
                "expected_head": None,
                "mutation_id": str(uuid4()),
                "record": other,
            },
        ).raise_for_status()
        await library.run(PURPOSE)
        assert (
            owner.get(uid)["record"] == created["record"]
            and home_get(home, uid)["record"] == other
        )
        [review] = await library.run(REVIEW)
        await library.run(REVIEW, (review, "home"))
        assert owner.get(uid)["record"] == other

        current = owner.get(uid)
        offline = owner.replace(
            uid,
            current["revision"],
            {**current["record"], "description": "Pending at restart"},
        )
        request = ReadingTransport.request

        async def lose_reply(transport, method, path, **kwargs):
            result = await request(transport, method, path, **kwargs)
            if method == "PUT" and path == f"{ROUTE}/items/{uid}":
                raise ConnectionError("simulated after the home commit")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", lose_reply)
            with pytest.raises(ConnectionError, match="after the home commit"):
                await library.run(PURPOSE)
        accepted = home_get(home, uid)
        assert accepted["record"] == offline["record"]
        await library.close()
        library = Library(tmp_path / "replay", url, key)
        restarted = PersonalCollections(library.repo)
        restarted.replace(
            uid,
            restarted.get(uid)["revision"],
            {**offline["record"], "description": "Newer offline change"},
        )
        await library.run(PURPOSE)
        assert home_get(home, uid)["revision"] == accepted["revision"]
        await library.run(PURPOSE)
        assert home_get(home, uid)["record"]["description"] == "Newer offline change"
        assert await library.run(REVIEW) == []
    finally:
        await library.close()


async def test_review_links_a_previously_unmapped_note_in_the_selected_home(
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
    desktop = Library(tmp_path / "original", url, key)
    laptop = Library(tmp_path / "peer", url, key)
    try:
        note = desktop.device.db.add_note("Field notes", "Original text")
        stamp = "2026-12-01T09:30:00Z"
        with desktop.db.transaction() as conn:
            conn.execute(
                "INSERT INTO library_collections VALUES (?,?,?,?,?,NULL)",
                ("legacy", "Fieldwork", "", stamp, stamp),
            )
            conn.execute(
                "INSERT INTO library_collection_items VALUES (?,?,?,?,?,?)",
                ("member", "legacy", "note", note, "Original label", stamp),
            )
        owner = personal_collections_for_app(desktop.device.app)
        assert owner.import_legacy(owner.preview_legacy()["witness"])["imported"] == 1
        [initial] = owner.list_page()["items"]
        uid = initial["id"]
        assert initial["record"]["members"][0]["target"] is None
        await desktop.device.enroll()
        await desktop.run(PURPOSE)
        await desktop.run(PURPOSE)
        assert home_get(home, uid)["record"]["members"][0]["target"] is None
        assert owner.preview_legacy()["collections"][0]["linkable"] == 0

        await notes._enable(desktop.device, [])
        await notes._run(desktop.device)
        preview = owner.preview_legacy()
        assert preview["collections"][0]["linkable"] == 1
        # A new collection edit after preview must survive stale confirmation.
        owner.replace(
            uid, initial["revision"], {**initial["record"], "name": "Revised fieldwork"}
        )
        with pytest.raises(PersonalCollectionChanged):
            owner.import_legacy(preview["witness"])
        assert owner.get(uid)["record"]["members"][0]["target"] is None
        fresh = owner.preview_legacy()
        target = {"domain": "notes.note", "object": note}
        assert fresh["collections"][0]["members"][0]["target"] == target
        assert owner.import_legacy(fresh["witness"])["linked"] == 1
        assert owner.import_legacy(fresh["witness"])["linked"] == 0
        await desktop.run(PURPOSE)
        remote = home_get(home, uid)
        assert remote["record"]["name"] == "Revised fieldwork"
        assert remote["record"]["members"][0]["target"] == target
        await laptop.device.enroll()
        await laptop.run(PURPOSE)
        await laptop.run(PURPOSE)
        assert PersonalCollections(laptop.repo).get(uid)["record"] == remote["record"]

        home_edit(home, remote, members=[])
        await desktop.run(PURPOSE)
        assert owner.get(uid)["record"]["members"] == []
        assert owner.preview_legacy()["collections"][0]["linkable"] == 0
        assert (
            home.get(f"/api/v1/notes/{note}").raise_for_status().json()["content"]
            == "Original text"
        )
        with desktop.db.transaction() as conn:
            assert (
                conn.execute(
                    "SELECT source_id FROM library_collection_items WHERE membership_id=?",
                    ("member",),
                ).fetchone()[0]
                == note
            )
    finally:
        await laptop.close()
        await desktop.close()


async def test_a_restored_home_surfaces_earlier_and_missing_collections_without_losing_edits(
    binary_home, tmp_path
):
    home, url, key = binary_home
    desktop = Library(tmp_path / "desktop", url, key)
    try:
        owner = PersonalCollections(desktop.repo)
        earlier = owner.create(new_record("Early name"))
        forked = owner.create(new_record("Early branch"))
        uid = earlier["id"]
        await desktop.device.enroll()
        await desktop.run(PURPOSE)
        await desktop.run(PURPOSE)
        [db_path] = (tmp_path / "users").rglob("Media_DB_v2.db")
        backup = tmp_path / "prior-home.sqlite"
        with (
            closing(sqlite3.connect(db_path)) as source,
            closing(sqlite3.connect(backup)) as dest,
        ):
            source.backup(dest)

        current = owner.replace(
            uid, earlier["revision"], {**earlier["record"], "name": "Revised name"}
        )
        added = owner.create(new_record("Recorded after backup"))
        survivor = owner.replace(
            forked["id"],
            forked["revision"],
            {
                **forked["record"],
                "description": "Only the offline device still has this",
            },
        )
        await desktop.run(PURPOSE)
        assert home_get(home, uid)["record"] == current["record"]
        assert home_get(home, added["id"])["record"] == added["record"]
        # Restore only this synthetic home database. Its recorded epoch and device enrollment survive.
        with (
            closing(sqlite3.connect(backup)) as source,
            closing(sqlite3.connect(db_path)) as dest,
        ):
            source.backup(dest)
        assert home_get(home, uid)["record"] == earlier["record"]
        assert home.get(f"{PRODUCT}/{added['id']}").status_code == 404
        # The restored branch can advance past the device's revision on its own.
        branch = home_edit(
            home, home_get(home, forked["id"]), name="Renamed after restore"
        )
        newer = home_edit(home, branch, archived=True)
        assert newer["revision"] > survivor["revision"]
        assert "held for review 3" in await desktop.run(PURPOSE)
        reviews = {r["id"]: r for r in await desktop.run(REVIEW)}
        assert reviews[uid]["reason"] == "restored_home"
        assert reviews[uid]["local"] == current["record"]
        assert reviews[forked["id"]]["local"] == survivor["record"]
        assert reviews[forked["id"]]["record"] == newer["record"]
        missing = reviews[added["id"]]
        assert missing["reason"] == "missing_from_home"
        assert missing["record"] is None and missing["local"] == added["record"]
        with pytest.raises(ReadingUnavailable):
            await desktop.run(REVIEW, (missing, "home"))
        await desktop.run(REVIEW, (reviews[uid], "local"))
        await desktop.run(REVIEW, (missing, "local"))
        await desktop.run(REVIEW, (reviews[forked["id"]], "local"))
        await desktop.run(PURPOSE)
        assert home_get(home, uid)["record"] == current["record"]
        assert home_get(home, added["id"])["record"] == added["record"]
        assert home_get(home, forked["id"])["record"] == survivor["record"]
        assert await desktop.run(REVIEW) == []
    finally:
        await desktop.close()
