"""Exercise actual Slides output links and Chatbook media edits on one enrolled home."""

import asyncio
import base64
import hashlib
import json

import pytest

from Tests.Sync_Interop import test_research_studio_files_live as files
from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

sources = files.sources
studio = files.studio
pytestmark = files.pytestmark
reading_home = files.reading_home


def samples(seed):
    originals = files.originals(seed)
    deck = json.loads(originals["slides"][1])
    deck["slides"].append(
        dict(
            order=2,
            layout="title",
            title="Map",
            content="The trail",
            speaker_notes="Describe map",
        )
    )
    originals["slides"] = "Walk.json", json.dumps(deck).encode()
    return originals


def assert_originals(data, picture, narration, spoken_slide):
    """Independently decode and hash the bytes behind each link, including shared images."""
    assert all(
        marker not in data
        for marker in (b"output:", b"private-", b"Owner-only", b"storage_path")
    )
    deck = json.loads(data)
    assert len(deck["assets"]) == 2
    image = "sha256:" + hashlib.sha256(picture).hexdigest()
    audio = "sha256:" + hashlib.sha256(narration).hexdigest()
    for ref, mime, original in (
        (image, "image/png", picture),
        (audio, "audio/wav", narration),
    ):
        entry = deck["assets"][ref]
        assert entry["mime"] == mime
        assert base64.b64decode(entry["data_b64"], validate=True) == original
    assert [s["title"] for s in deck["slides"]] == ["Field survey", "Map"]
    for i, slide in enumerate(deck["slides"]):
        [link] = slide["metadata"]["images"]
        assert link["asset_ref"] == image
        voice = slide["metadata"].get("studio", {}).get("audio")
        if i == spoken_slide:
            assert voice["asset_ref"] == audio
        else:
            assert voice is None
    assert deck["slides"][1]["speaker_notes"] == "Describe map"
    return deck


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("reading_home", ["research_studio_files"], indirect=True)
async def test_linked_images_and_audio_between_native_studio_readers(
    reading_home, tmp_path, monkeypatch
):
    home, url, key, write_native = reading_home
    desktop = tmp_path / "desktop"
    local, remote, edited = samples(4), samples(5), samples(6)
    local_image, local_audio = local["infographic"][1], local["audio_overview"][1]
    home_image, home_audio = remote["infographic"][1], remote["audio_overview"][1]
    sources.create_home_media(home, "separate.txt", b"Independent source", "Other")

    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        store = ResearchStudioStore(registry)
        with sources.local_research(device) as research:
            ref = (await research.create_workspace(name="Trail survey")).ref
            wid = ref.workspace_id
            mid = sources.create_local_media(
                device, desktop, "trail.txt", b"Explore the trail.", "Trail"
            )
            sid = await sources.attach(research, ref, mid)
            local_row = store.create(
                wid,
                artifact_type="slides",
                title="From Chatbook",
                source_ids=(sid,),
                file_name="walk.json",
                file_bytes=local["slides"][1],
            )
            for number in range(2):
                local_row = DeckMedia(store, wid, local_row).link(
                    number, file_name="map.png", file_bytes=local_image
                )
            local_row = DeckMedia(store, wid, local_row).link(
                0, file_name="walk.wav", file_bytes=local_audio
            )
        await sources.enroll_workspaces(device)
        await sources.settings(
            device, "#settings-manual-sync-media", "Enable Media file sync"
        )
        await sources.sync_media(device)
        await sources.exchange(device)
        await sources.exchange(device)
        workspace = sources.workspaces.home_rows(home)["Trail survey"]["id"]
        root = f"{sources.WORKSPACES}/{workspace}"
        [(_, source)] = sources.originals(home, root + "/sources")
        assert source["id"] != sid and source["media_id"] != int(mid)
        path = root + "/artifacts"
        drafts = await asyncio.to_thread(
            write_native,
            workspace,
            source,
            {"slides": studio._generated("slides", source, workspace)},
            remote,
        )
        server_row = home.post(path, json=drafts["slides"]).raise_for_status().json()

        def rows():
            return {
                row["title"]: row for row in home.get(path).raise_for_status().json()
            }

        def read(row):
            return (
                home.get(f"{path}/{row['id']}/file", params={"version": row["version"]})
                .raise_for_status()
                .content
            )

        def replace(row, data):
            return home.put(
                f"{path}/{row['id']}/file",
                params={"version": row["version"], "filename": "updated.json"},
                headers={"Content-Type": "application/octet-stream"},
                content=data,
            )

        native = read(server_row)
        exported = assert_originals(native, home_image, home_audio, 1)
        assert exported["slides"][0]["metadata"]["images"][0]["alt"] == "Trail map"
        timing = exported["slides"][1]["metadata"]["studio"]
        assert (
            timing["manual_duration_ms"] == 7500
            and timing["audio"]["duration_ms"] == 6122
        )

        await studio.exchange(device)
        await sources.settings(
            device,
            "#settings-research-studio-files",
            "Research Studio files…",
            allow_hold=True,
        )
        assert len(rows()) == store.list(wid)[1] == 1
        result = await studio.exchange(device)
        there = rows()
        here = {row.title: row for row in store.list(wid)[0]}
        assert len(there) == len(here) == 2, result
        uploaded = there[local_row.title]
        received = here[server_row["title"]]
        assert received.source_ids == (sid,)
        assert uploaded["source_lineage"]["sources"][0]["sourceId"] == source["id"]
        assert (
            store.read_file(wid, received.id, expected_version=received.version)
            == native
        )
        outgoing = read(uploaded)
        assert outgoing == store.read_file(
            wid, local_row.id, expected_version=local_row.version
        )
        assert_originals(outgoing, local_image, local_audio, 0)
        viewer = DeckMedia(store, wid, received)
        assert viewer.read(0, 0) == viewer.read(1, 0) == home_image
        assert viewer.read(1, 1) == home_audio

        # A forged link must not advance the saved server revision.
        exported["slides"][0]["metadata"]["images"][0]["asset_ref"] = "output:1"
        assert replace(uploaded, json.dumps(exported).encode()).status_code == 422
        assert read(uploaded) == outgoing
        # Edit the copy in the other product and propagate the new revision back.
        replace(uploaded, native).raise_for_status()
        voice = edited["audio_overview"][1]
        newer = viewer.link(1, file_name="new.wav", file_bytes=voice)
        await studio.exchange(device)
        after = rows()
        update = read(after[server_row["title"]])
        assert update == store.read_file(wid, newer.id, expected_version=newer.version)
        updated = assert_originals(update, home_image, voice, 1)
        assert updated["slides"][1]["metadata"]["studio"]["manual_duration_ms"] == 7500
        assert "duration_ms" not in updated["slides"][1]["metadata"]["studio"]["audio"]
        replaced = json.loads(read(after[local_row.title]))
        history = replaced.pop("history")
        assert replaced == json.loads(native)
        assert history["versions"][-1]["slides"] == json.loads(outgoing)["slides"]
        assert len(history["assets"]) == 2
        await studio.exchange(device)
        assert after == rows() and await studio.exchange(device, review=True) == []

    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        _,
        registry,
        _,
    ):
        reopened = ResearchStudioStore(registry)
        entries, count = reopened.list(wid)
        assert count == 2
        for item in entries:
            deck = DeckMedia(reopened, wid, item)
            assert deck.read(0, 0) == deck.read(1, 0) == home_image
            assert deck.read(1, 1) == (home_audio if item.id == local_row.id else voice)
