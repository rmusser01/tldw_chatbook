"""Drive editable collections through the app timer against an authenticated home."""

import pytest

from Tests.Sync_Interop import test_automatic_reading_live as reading
from Tests.Sync_Interop import test_reading_live_interop as pair
from Tests.Sync_Interop import test_settings_binary_companion as companion
from Tests.Sync_Interop import test_settings_database_notes_companion as devices
from Tests.Sync_Interop.test_personal_collections_live import (
    PRODUCT,
    REVIEW,
    home_edit,
    home_get,
)
from tldw_chatbook.Library.personal_collections import PersonalCollections
from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    new_member,
    new_record,
)

pytestmark = reading.pytestmark
reading_home = pair.reading_home
isolated_replica_keys = reading.isolated_replica_keys


async def toggle(device):
    await companion.settings(
        device,
        "#settings-automatic-personal-collections",
        "Automatic personal collection sync…",
        allow_hold=True,
    )


def edit(owner, uid, **changes):
    row = owner.get(uid)
    return owner.replace(uid, row["revision"], {**row["record"], **changes})


@pytest.mark.parametrize("reading_home", ["personal_collections"], indirect=True)
async def test_personal_collections_timer_both_ways_restart_review_and_stop(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(devices, "COMPANION_URL", url)
    folder = tmp_path / "desktop"
    members = [
        new_member("note", "Field notes", {"domain": "notes.note", "object": "note-1"}),
        new_member("other", "Interview"),
        new_member("bookmark", "Reading"),
    ]
    async with reading.installation(folder, url, key) as lib:
        local = PersonalCollections(lib.repo)
        a = local.create({**new_record("Fieldwork", "Desktop 🪶"), "members": members})
        b = (
            home.post(PRODUCT, json={"record": new_record("Fieldwork", "Home")})
            .raise_for_status()
            .json()
        )
        first, second = a["id"], b["id"]
        assert first != second
        stamp = "2026-12-01T09:30:00Z"
        with lib.db.transaction() as conn:
            conn.execute(
                "INSERT INTO library_collections VALUES (?,?,?,?,?,NULL)",
                ("legacy", "Private legacy", "", stamp, stamp),
            )
        await lib.device.enroll()
        await companion.settings(
            lib.device,
            "#settings-personal-collections",
            "Personal collections…",
            allow_hold=True,
        )
        await toggle(lib.device)
        assert (
            local.list_page()["total"]
            == home.get(PRODUCT).raise_for_status().json()["total"]
            == 1
        )
        c = lib.device.app.reading_bookmark_sync
        assert c.capture_automatic_collections().active
        assert c.capture().selected is None
        app = reading.TimedReading(lib.device)
        async with app.run_test():
            await app.tick()
            assert home_get(home, first)["record"] == a["record"]
            assert local.get(second)["record"] == b["record"]
            assert (
                local.list_page()["total"]
                == home.get(PRODUCT).raise_for_status().json()["total"]
                == 2
            )
            assert c.last_automatic_reading is None
            assert "sent 1, received 1" in c.last_automatic_collections[1]
            remote = home_edit(
                home, home_get(home, first), archived=True, members=members[::-1]
            )
            desktop = edit(
                local,
                second,
                name="Edited locally",
                members=[new_member("media", "Recording")],
            )
            # Wait for the real minute interval with no Settings screen mounted.
            await app.tick()
            assert local.get(first)["record"] == remote["record"]
            assert home_get(home, second)["record"] == desktop["record"]
        edit(local, first, archived=False, members=members[:2])
        edit(local, second, description="Offline choice")

    home_edit(home, home_get(home, second), description="Independent home choice")
    async with reading.installation(folder, url, key) as lib:
        local = PersonalCollections(lib.repo)
        app = reading.TimedReading(lib.device)
        async with app.run_test():
            await app.tick()
        restored = home_get(home, first)
        assert restored["record"] == local.get(first)["record"]
        assert (
            restored["record"]["members"] == members[:2]
            and not restored["record"]["archived"]
        )
        [conflict] = await lib.run(REVIEW)
        assert conflict["local"]["description"] == "Offline choice"
        assert conflict["record"]["description"] == "Independent home choice"
        # A server-only change is still pulled while the other collection is held.
        home_edit(home, restored, description="Server only")
        app = reading.TimedReading(lib.device)
        async with app.run_test():
            await app.tick()
        assert local.get(first)["record"]["description"] == "Server only"
        assert (
            home_get(home, second)["record"]["description"] == "Independent home choice"
        )
        assert local.get(second)["record"]["description"] == "Offline choice"
        await toggle(lib.device)
        c = lib.device.app.reading_bookmark_sync
        assert c.capture_automatic_collections().grant is None
        assert c.capture_personal_collections().selected
        local.create(new_record("Local after stop"))
        home_edit(home, home_get(home, first), name="Home after stop")
        app = reading.TimedReading(lib.device)
        async with app.run_test():
            await app.tick()
        assert local.get(first)["record"]["name"] == restored["record"]["name"]
        assert c.last_automatic_collections is None
        assert home_get(home, first)["record"]["name"] == "Home after stop"
        assert home.get("/api/v1/reading/items").raise_for_status().json()["total"] == 0
        assert home.get("/api/v1/notes/note-1").status_code == 404
        assert home.get(PRODUCT).raise_for_status().json()["total"] == 2
        with lib.db.read_transaction() as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM personal_collection_import_receipts"
                ).fetchone()[0]
                == 0
            )
