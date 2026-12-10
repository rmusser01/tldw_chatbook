"""Qualify a retained Media relationship between two native libraries and an authenticated home."""

from Tests.Sync_Interop import test_reading_content_live as reading
from Tests.Sync_Interop.test_settings_binary_companion import settings
from tldw_chatbook.Library.collections_capture_models import (
    CaptureSaveRequest,
    ExternalMediaReference,
)
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService

binary_home = reading.binary_home
pytestmark = reading.pytestmark


async def enable_media(library):
    control = "#settings-manual-sync-media"
    await settings(library.device, control, "Enable Media file sync")
    await settings(library.device, control, "Sync Media files now")


async def test_live_media_relationship_waits_for_the_scoped_object_then_opens_its_native_file(
    binary_home, tmp_path
):
    home, url, key = binary_home
    desktop = reading.Library(tmp_path / "desktop", url, key)
    laptop = reading.Library(tmp_path / "laptop", url, key)
    title = "Same display title"
    original = b"Media on the first device\r\n"
    unrelated = b"Same title, other native object\r\n"
    try:
        reader = LocalMediaReadingService(desktop.device.app.media_db)
        source_file = tmp_path / "source.txt"
        source_file.write_bytes(original)
        source = reader.add_media(
            media_type="document", file_paths=[str(source_file)], title=title
        )
        local_id = source["items"][0]["media_id"]
        media_uuid = desktop.device.app.media_db.get_media_by_id(local_id)["uuid"]
        capture = desktop.repo.save_capture(
            CaptureSaveRequest(
                desktop.repo.authority_key,
                "https://example.org/provenance",
                title="Field observation",
                text_content="A local abstract",
            )
        ).capture
        desktop.repo.update_capture(
            capture.identity,
            expected_revision=capture.revision,
            changes={
                "media_reference": ExternalMediaReference(
                    desktop.repo.authority_key, str(local_id)
                ),
            },
        )

        await desktop.enroll()
        await desktop.run()
        await desktop.run()
        [bookmark] = (
            home.get(reading.NATIVE + "/items").raise_for_status().json()["items"]
        )
        path = f"{reading.NATIVE}/items/{bookmark['id']}"
        assert home.get(path).raise_for_status().json()["media_id"] is None
        await enable_media(desktop)
        await desktop.run()
        item = home.get(path).raise_for_status().json()
        assert item["media_uuid"] == media_uuid
        assert (
            home.get(f"/api/v1/media/{item['media_id']}/file")
            .raise_for_status()
            .content
            == original
        )

        # An unrelated Media row occupies the sender's numeric ID on this installation.
        decoy_file = tmp_path / "decoy.txt"
        decoy_file.write_bytes(unrelated)
        reader = LocalMediaReadingService(laptop.device.app.media_db)
        decoy = reader.add_media(
            media_type="document", file_paths=[str(decoy_file)], title=title
        )
        decoy_id = decoy["items"][0]["media_id"]
        assert decoy_id == local_id
        assert (
            laptop.device.app.media_db.get_media_by_id(decoy_id)["uuid"] != media_uuid
        )
        await laptop.enroll()
        await laptop.run()
        await laptop.run()
        parent = laptop.item("Field observation")
        assert laptop.repo.get_detail(parent).media_reference is None
        [review] = [
            r
            for r in await laptop.run("review")
            if r["record"]["kind"] == "media_source"
        ]
        assert review["reason"] == "missing_target"
        assert review["record"]["target"] == {
            "domain": "media.item",
            "object": media_uuid,
        }
        assert reader.search_media(limit=10, offset=0)["total"] == 1

        await laptop.close()
        laptop = reading.Library(tmp_path / "laptop", url, key)
        [reopened] = [
            r
            for r in await laptop.run("review")
            if r["record"]["kind"] == "media_source"
        ]
        assert (
            reopened["record"] == review["record"]
            and reopened["head"] == review["head"]
        )
        await enable_media(laptop)
        await laptop.run()
        linked = laptop.repo.get_detail(parent).media_reference
        assert (
            linked.authority_key == laptop.repo.authority_key
            and linked.item_id != str(decoy_id)
        )
        reader = LocalMediaReadingService(laptop.device.app.media_db)
        assert (
            laptop.device.app.media_db.get_media_by_id(int(linked.item_id))["uuid"]
            == media_uuid
        )
        assert reader.download_media_file(int(linked.item_id))["content"] == original
        assert reader.download_media_file(decoy_id)["content"] == unrelated
        assert not [
            r
            for r in await laptop.run("review")
            if r["record"]["kind"] == "media_source"
        ]
    finally:
        await laptop.close()
        await desktop.close()
